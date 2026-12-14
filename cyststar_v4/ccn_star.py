"""CystStarNet on the 2-class CCN data (cyst CCN / FEMALE-CCN), two ways, compared on valid only.

User decision (2026-11-10): build both and compare on valid.

A  'merged + colour': the frozen V2 detector and V3 prior refiner, trained exactly as in V3, on one merged class.
   The frozen V2 reader accepts exactly one class named CCN, so ``make_merged_dataset`` writes that view; the
   original 2-class labels stay untouched and every score is computed against them. Each detection is then
   classified by its illumination-corrected colour (``cyststar_v4.ccn_colour``, fitted on train GT masks).
B  'two-class heatmap': the V2 network with one centre heatmap channel per class (offset, ray and foreground heads
   shared and class-agnostic), trained by ``fit_base_mc`` - the V2 base loop with per-class targets and loss.
   Its masks are refined by A's prior refiner: refiner patches are class-agnostic, and the frozen V3 trainer only
   accepts a one-class V2 base.

Both use the same photos, split, 640 crops, epochs and optimizer. Inference: whole photo ('full', as V3) or V2
tiles ('tiled': 640 px, 25 % overlap, a proposal kept by the tile that owns its centre). Scores: whole-photo
2-class COCO segm/bbox AP from ``cyststar_v4.tiling``, the evaluator of the YOLO rows; selection on valid only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cyststar_v2.config import resolve_config as resolve_base_config
from cyststar_v2.data import RASTERIZER, _image_paths, _rasterize, _safe_crop, _augment, _target_from_masks, _split_paths
from cyststar_v2.geometry import _polygon_crop, mask_geometry
from cyststar_v2.model import CystStarNetV2, _block, pack_images
from cyststar_v2.predict import mask_nms, tile_starts, _owned_interval
from cyststar_v2.proposals import decode_candidates
from cyststar_v2.targets import _draw_gaussian

from . import tiling as tl

CLASS_NAMES = ['CCN', 'FEMALE-CCN']
MERGED_NAME = 'CCN'                    # the only class name the frozen V2 reader accepts
MC_SCHEMA = 'cyststar_v4.ccn_star.base_mc.v1'
RULES = ('hard', 'soft', 'dual')       # A: class from colour; score s, s*max(p, 1-p), or both classes s*p / s*(1-p)
MAX_DETS_PER_PHOTO = 300               # protocol rule 4: 300 candidates per image, maxDets 100, floor 0.001
SPLITS = ('train', 'valid', 'test')
IMAGE_EXTENSIONS = tl.IMAGE_EXTENSIONS
# V3 notebook settings (as cyststar_v4.oof) with the CCN epoch budget; A and B share every base setting.
BASE_DEFAULTS = {'batch_size': 2, 'crop_size': 640, 'inference_mode': 'full', 'proposal_min_score': .001,
                 'ap_min_score': 0., 'candidate_max_dets': 300, 'base_epochs': 100, 'seed': 42}
V3_DEFAULTS = {'refiner_epochs': 40, 'quality_epochs': 20, 'patch_batch_size': 32, 'patch_size': 128,
               'crop_context': 1.5, 'refiner_width': 16, 'lr': 3e-4, 'boundary_weight': 1., 'boundary_width': 2,
               'amp': True, 'eval_every': 5, 'seed': 42}
RUNTIME_KEYS = {'data_dir', 'out_dir', 'device', 'num_workers', 'live_plot', 'base_resume_path',
                'verifier_resume_path', 'refiner_resume_path', 'quality_resume_path'}
# Arm B2 (2026-11-13, after the valid miss diagnosis): the B network and loss, more and cyst-balanced training crops.
# All three off reproduce arm B exactly (V2 ``_safe_crop``, one crop per photo per epoch).
B2_TRAINING = {'crops_per_image': 4, 'crop_class_balance': True, 'scale_range': [.75, 1.333], 'base_epochs': 50}
# Arm BAG (2026-11-14, user request): arm B plus attention gates in the neck; data, loss and schedule are arm B's.
AG_TRAINING = {'attention_gate': True}
# Particle class (2026-11-16, user request): a third centre-heatmap channel trained on the look-alike debris the
# user marked in the train photos. Only the first ``decode_classes`` channels are decoded, so the detections, the
# 300-candidate cap and the evaluation stay those of the two-class model; the extra channel is a training target.
PARTICLE_NAME = 'PARTICLE'
PARTICLE_TRAINING = {'decode_classes': 2}
# Copy-paste (Ghiasi et al., CVPR 2021): cyst instances of another train photo of the same day are pasted into
# half of the training crops (1-3 per crop), clear of the labelled objects. Off unless ``copy_paste_prob`` > 0.
COPY_PASTE_TRAINING = {'copy_paste_prob': .5, 'copy_paste_max': 3, 'copy_paste_classes': [0], 'copy_paste_gap': 3}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- data

def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def make_merged_dataset(full_root, out_root):
    """One-class view of a 2-class YOLO-seg dataset for the frozen V2/V3 code (arm A).

    Images are linked (or copied); every label row keeps its polygon verbatim and only its class becomes 0, named
    'CCN' in data.yaml because that is what the frozen reader accepts. The source labels are not modified.
    """
    full_root, out_root = Path(full_root), Path(out_root)
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f'{out_root} is not empty; choose a new folder')
    counts = {}
    for split in SPLITS:
        src_images, src_labels = full_root / split / 'images', full_root / split / 'labels'
        if not src_images.is_dir():
            continue
        (out_root / split / 'images').mkdir(parents=True, exist_ok=True)
        (out_root / split / 'labels').mkdir(parents=True, exist_ok=True)
        per_class, n_images = Counter(), 0
        for image in sorted(p for p in src_images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            label = src_labels / f'{image.stem}.txt'
            if not label.is_file():
                raise FileNotFoundError(f'missing label file {label} (an empty file marks a negative image)')
            rows = []
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                parts = line.split()
                if not parts:
                    continue
                per_class[int(parts[0])] += 1
                rows.append(' '.join(['0'] + parts[1:]))
            _link_or_copy(image, out_root / split / 'images' / image.name)
            (out_root / split / 'labels' / label.name).write_text(''.join(r + '\n' for r in rows), encoding='utf-8')
            n_images += 1
        counts[split] = {'images': n_images,
                         'objects_by_source_class': {CLASS_NAMES[k] if k < len(CLASS_NAMES) else str(k): v
                                                     for k, v in sorted(per_class.items())}}
    (out_root / 'data.yaml').write_text(
        f"train: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['{MERGED_NAME}']\n", encoding='utf-8')
    manifest = {'schema': 'cyststar_v4.ccn_star.merged.v1', 'source': str(full_root),
                'mapping': {str(k): 0 for k in range(len(CLASS_NAMES))}, 'source_class_names': CLASS_NAMES,
                'merged_name': MERGED_NAME, 'polygons': 'unchanged', 'counts': counts}
    (out_root / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    return manifest


def make_label_variant(full_root, out_root, train_labels, class_names):
    """A data root with the photos of ``full_root`` and other TRAIN labels (round 2 of the label review, or the
    three-class set with particles); valid keeps the labels of ``full_root``. Photos are hard links (or copies).

    ``train_labels`` must hold one .txt per train photo; ``class_names`` go to data.yaml. Returns ``out_root``.
    """
    full_root, out_root, train_labels = Path(full_root), Path(out_root), Path(train_labels)
    images = sorted(p for p in (full_root / 'train' / 'images').iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    missing = [p.name for p in images if not (train_labels / f'{p.stem}.txt').is_file()]
    extra = sorted({p.stem for p in train_labels.glob('*.txt')} - {p.stem for p in images})
    if missing or extra:
        raise ValueError(f'{train_labels}: no label file for {missing[:5]}, files without a photo {extra[:5]}')
    for split in ('train', 'valid'):
        for kind in ('images', 'labels'):
            (out_root / split / kind).mkdir(parents=True, exist_ok=True)
        for image in sorted((full_root / split / 'images').iterdir()):
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if not (out_root / split / 'images' / image.name).exists():
                _link_or_copy(image, out_root / split / 'images' / image.name)
            source = (train_labels if split == 'train' else full_root / split / 'labels') / f'{image.stem}.txt'
            target = out_root / split / 'labels' / source.name
            if target.exists():
                target.unlink()
            shutil.copyfile(source, target)
    (out_root / 'data.yaml').write_text(f'train: train/images\nval: valid/images\nnc: {len(class_names)}\n'
                                        f'names: {json.dumps(list(class_names))}\n', encoding='utf-8')
    return out_root


def read_polygons_mc(path, n_classes):
    """(normalised polygons, classes) with the checks of the frozen V2 reader, for classes 0..n_classes-1."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing label file: {path}. Use an explicitly empty .txt for a negative image.')
    polygons, classes = [], []
    for line_number, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        where = f'{path}:{line_number}'
        if len(parts) < 7 or (len(parts) - 1) % 2:
            raise ValueError(f'Invalid segmentation label at {where}: expected class plus >=3 (x,y) pairs')
        cls = float(parts[0])
        values = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        if not math.isfinite(cls) or not cls.is_integer() or not 0 <= int(cls) < n_classes:
            raise ValueError(f'Unsupported class {parts[0]!r} at {where}')
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f'Polygon coordinates outside normalized [0,1] or not finite at {where}')
        polygon = values.reshape(-1, 2)
        if len(np.unique(polygon, axis=0)) < 3:
            raise ValueError(f'Polygon has fewer than 3 distinct vertices at {where}')
        area2 = abs(float(np.dot(polygon[:, 0], np.roll(polygon[:, 1], 1)) - np.dot(polygon[:, 1], np.roll(polygon[:, 0], 1))))
        if area2 <= 1e-14:
            raise ValueError(f'Degenerate or self-cancelling polygon at {where}')
        polygons.append(polygon)
        classes.append(int(cls))
    return polygons, classes


def _yaml_names(root):
    import yaml
    path = next((p for p in (root / 'data.yaml', root / 'data.yml') if p.is_file()), None)
    if path is None:
        return None
    names = (yaml.safe_load(path.read_text(encoding='utf-8')) or {}).get('names')
    if isinstance(names, dict):
        names = [name for _, name in sorted(names.items(), key=lambda kv: int(kv[0]))]
    return names


def balanced_scaled_crop(rgb, coded, cfg):
    """Training crop of arm B2: V2 ``_safe_crop`` plus two options; ``coded`` masks hold class + 1.

    ``crop_class_balance``: a positive crop is centred on an object drawn class-balanced (one of the classes present
    in the photo uniformly, then one of its objects) instead of uniformly over objects, so the rarer cysts are
    centred about as often as females. ``scale_range`` [lo, hi]: the window side is ``crop_size / s`` with ``s``
    log-uniform in [lo, hi], resized back to ``crop_size`` (area/bilinear image, nearest masks), so objects appear at
    lo..hi times their photo size. Visibility rule, retries and the whole-photo fallback are V2's; masks that vanish
    in the resize are dropped.
    """
    import random
    import cv2
    height, width = rgb.shape[:2]
    size = int(cfg.get('crop_size', 640))
    lo, hi = (float(v) for v in (cfg.get('scale_range') or (1., 1.)))
    minimum = float(cfg.get('min_visible_fraction', .5))
    positive_prob = float(cfg.get('positive_crop_prob', .7))
    balance = bool(cfg.get('crop_class_balance', False))
    original_area = (coded > 0).sum(axis=(1, 2), dtype=np.int64)
    labels = coded.reshape(len(coded), -1).max(1) if len(coded) else np.zeros(0, coded.dtype)
    for _ in range(max(1, int(cfg.get('crop_retries', 12)))):
        scale = math.exp(random.uniform(math.log(lo), math.log(hi)))
        side = max(1, int(round(size / scale)))
        crop_h, crop_w = min(side, height), min(side, width)
        if len(coded) and random.random() < positive_prob:
            if balance:
                present = sorted({int(v) for v in labels})
                pool = np.flatnonzero(labels == present[random.randrange(len(present))])
                k = int(pool[random.randrange(len(pool))])
            else:
                k = random.randrange(len(coded))
            ys, xs = np.nonzero(coded[k])
            pixel = random.randrange(len(xs))
            cx, cy = int(xs[pixel]), int(ys[pixel])
            left = random.randint(max(0, cx - crop_w + 1), min(cx, width - crop_w))
            top = random.randint(max(0, cy - crop_h + 1), min(cy, height - crop_h))
        else:
            left = random.randint(0, width - crop_w)
            top = random.randint(0, height - crop_h)
        cut = coded[:, top:top + crop_h, left:left + crop_w]
        visible_area = (cut > 0).sum(axis=(1, 2), dtype=np.int64)
        visible = visible_area > 0
        if np.any(visible & (visible_area / np.maximum(original_area, 1) < minimum)):
            continue
        image, cut = rgb[top:top + crop_h, left:left + crop_w], cut[visible]
        out_h, out_w = max(1, int(round(crop_h * scale))), max(1, int(round(crop_w * scale)))
        if (out_h, out_w) != (crop_h, crop_w):
            image = cv2.resize(np.ascontiguousarray(image), (out_w, out_h),
                               interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            cut = (np.stack([cv2.resize(np.ascontiguousarray(m), (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                             for m in cut]) if len(cut) else np.zeros((0, out_h, out_w), coded.dtype))
            cut = cut[(cut > 0).any(axis=(1, 2))]
        return image, cut
    return rgb, coded


def paste_instances(rgb, coded, source_rgb, instances, cfg):
    """Copy-paste augmentation of one training crop; ``coded`` masks hold class + 1.

    ``instances``: [(class, polygon in pixels of ``source_rgb``)]. Between 1 and ``copy_paste_max`` of them are cut
    out with their mask (edge feathered by a 5x5 Gaussian), mirrored / quarter-turned at random, and placed where
    the mask touches no labelled object of the crop grown by ``copy_paste_gap`` px (20 tries, else skipped), so no
    existing label is occluded. Size and colour are left as they are: both are class cues here. Returns the new
    crop and the masks with the pasted ones appended.
    """
    import random
    import cv2
    rgb = np.array(rgb, copy=True)
    height, width = rgb.shape[:2]
    gap = int(cfg.get('copy_paste_gap', 3))
    occupied = (coded > 0).any(axis=0) if len(coded) else np.zeros((height, width), bool)
    if gap > 0 and occupied.any():
        occupied = cv2.dilate(occupied.astype(np.uint8), np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)) > 0
    occupied = occupied.copy()
    count = random.randint(1, max(1, int(cfg.get('copy_paste_max', 3))))
    source_h, source_w = source_rgb.shape[:2]
    layers = []
    for cls, polygon in random.sample(list(instances), min(count, len(instances))):
        polygon = np.asarray(polygon, dtype=np.float64)
        x0, y0 = np.maximum(np.floor(polygon.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(polygon.max(0)).astype(int) + 3, [source_w, source_h])
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round(polygon - [x0, y0]).astype(np.int32)], 1)
        patch = source_rgb[y0:y1, x0:x1]
        if random.random() < .5:
            patch, mask = patch[:, ::-1], mask[:, ::-1]
        turns = random.randrange(4)
        patch, mask = np.ascontiguousarray(np.rot90(patch, turns)), np.ascontiguousarray(np.rot90(mask, turns))
        ph, pw = mask.shape
        if ph > height or pw > width or not mask.any():
            continue
        for _ in range(20):
            top, left = random.randint(0, height - ph), random.randint(0, width - pw)
            if not (occupied[top:top + ph, left:left + pw] & (mask > 0)).any():
                break
        else:
            continue
        alpha = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 1.)[..., None]
        under = rgb[top:top + ph, left:left + pw].astype(np.float32)
        rgb[top:top + ph, left:left + pw] = np.clip(np.rint(alpha * patch.astype(np.float32) + (1. - alpha) * under),
                                                    0, 255).astype(np.uint8)
        layer = np.zeros((height, width), coded.dtype if len(coded) else np.uint8)
        layer[top:top + ph, left:left + pw] = mask * (int(cls) + 1)
        layers.append(layer)
        occupied[max(top - gap, 0):top + ph + gap, max(left - gap, 0):left + pw + gap] = True
    if not layers:
        return rgb, coded
    pasted = np.stack(layers)
    return rgb, (np.concatenate([coded, pasted.astype(coded.dtype)]) if len(coded) else pasted)


class MultiClassCystDataset(torch.utils.data.Dataset):
    """``cyststar_v2.data.CystDataset`` for n classes (arm B): same records, rasterizer, crops and augmentation.

    Training items run the frozen V2 ``_safe_crop`` and ``_augment`` on masks whose values are class + 1; both only
    slice, flip and rotate masks, so every surviving mask keeps its class. Targets carry labels = class + 1.
    Arm B2 options (training only, all off by default): ``crops_per_image`` independent crops of each photo per
    epoch, and ``crop_class_balance`` / ``scale_range`` (``balanced_scaled_crop`` instead of ``_safe_crop``).
    ``copy_paste_prob`` > 0 (training only): ``paste_instances`` on that share of the crops, with instances of
    ``copy_paste_classes`` from another photo whose name starts with the same date.
    """

    def __init__(self, root, split, training=False, cfg=None, class_names=CLASS_NAMES):
        self.root = Path(root).expanduser().resolve()
        self.split = 'valid' if split == 'val' else split
        self.training = bool(training)
        if self.training and self.split != 'train':
            raise ValueError('Training augmentation is allowed only on the train split.')
        self.cfg = dict(cfg or {})
        self.repeats = int(self.cfg.get('crops_per_image', 1)) if self.training else 1
        if self.repeats < 1:
            raise ValueError('crops_per_image must be a positive integer')
        scale_range = self.cfg.get('scale_range')
        if scale_range is not None and not (len(scale_range) == 2 and 0 < float(scale_range[0]) <= float(scale_range[1])):
            raise ValueError('scale_range must be [lo, hi] with 0 < lo <= hi')
        self.b2_crop = bool(self.cfg.get('crop_class_balance')) or scale_range is not None
        self.class_names = list(class_names)
        names = _yaml_names(self.root)
        if names is not None and list(names) != self.class_names:
            raise ValueError(f'{self.root}: classes {names} differ from {self.class_names}')
        self.image_dir, self.label_dir = _split_paths(self.root, self.split, {})
        images = _image_paths(self.image_dir)
        if not images:
            raise ValueError(f'No supported images in {self.image_dir}')
        self.records, self._polygons, self._classes = [], [], []
        from PIL import Image
        for image_id, image_path in enumerate(images, 1):
            label_path = self.label_dir / f'{image_path.stem}.txt'
            polygons, classes = read_polygons_mc(label_path, len(self.class_names))
            with Image.open(image_path) as image:
                width, height = image.size
            self.records.append({'image_id': image_id, 'file_name': image_path.name, 'image_path': str(image_path),
                                 'label_path': str(label_path), 'width': width, 'height': height})
            self._polygons.append(polygons)
            self._classes.append(classes)
        self._fingerprint = None
        self.copy_paste = float(self.cfg.get('copy_paste_prob', 0.)) if self.training else 0.
        if not 0. <= self.copy_paste <= 1.:
            raise ValueError('copy_paste_prob must be in [0, 1]')
        self._paste_classes = {int(c) for c in self.cfg.get('copy_paste_classes', [0])}
        self._paste_pool = {}
        if self.copy_paste:
            for k, record in enumerate(self.records):
                if any(c in self._paste_classes for c in self._classes[k]):
                    self._paste_pool.setdefault(self._day(record['file_name']), []).append(k)
            if not self._paste_pool:
                raise ValueError('copy_paste_prob > 0 but no train photo holds an instance of copy_paste_classes')

    def __len__(self):
        return len(self.records) * self.repeats

    @staticmethod
    def _day(file_name):
        """Capture date of a photo named YYYYMMDD_...; '' when the name does not start with eight digits."""
        return file_name[:8] if file_name[:8].isdigit() else ''

    def _copy_paste(self, index, rgb, coded):
        import random
        day = self._day(self.records[index]['file_name'])
        pool = self._paste_pool.get(day) or [k for members in self._paste_pool.values() for k in members]
        pool = [k for k in pool if k != index] or pool
        source = pool[random.randrange(len(pool))]
        record = self.records[source]
        scale = np.asarray([record['width'], record['height']], dtype=np.float64)
        instances = [(c, polygon * scale) for c, polygon in zip(self._classes[source], self._polygons[source])
                     if c in self._paste_classes]
        return paste_instances(rgb, coded, self.read_rgb(source), instances, self.cfg)

    @property
    def fingerprint(self):
        if self._fingerprint is None:
            manifest = {'schema': 'cyststar_v4.ccn_star.data.v1', 'split': self.split, 'rasterizer': RASTERIZER,
                        'class_mapping': {str(k): name for k, name in enumerate(self.class_names)},
                        'records': [{'image_id': r['image_id'], 'file_name': r['file_name'],
                                     'image_sha256': _sha256(r['image_path']), 'label_sha256': _sha256(r['label_path'])}
                                    for r in self.records]}
            payload = json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
            self._fingerprint = hashlib.sha256(payload).hexdigest()
        return self._fingerprint

    @property
    def file_names(self):
        return [r['file_name'] for r in self.records]

    def read_rgb(self, index):
        from PIL import Image
        with Image.open(self.records[index]['image_path']) as image:
            return np.asarray(image.convert('RGB'), dtype=np.uint8).copy()

    def read_raw(self, index):
        record = self.records[index]
        return self.read_rgb(index), _rasterize(self._polygons[index], record['height'], record['width'])

    def classes(self, index):
        return np.asarray(self._classes[index], dtype=np.int64)

    def gt_polygons(self, index):
        """[(class, pixel polygon)] for whole-photo scoring (``tiling.coco_evaluate``)."""
        record = self.records[index]
        scale = np.asarray([record['width'], record['height']], dtype=np.float64)
        return [(c, p * scale) for c, p in zip(self._classes[index], self._polygons[index])]

    def __getitem__(self, index):
        index = index % len(self.records)
        rgb, masks = self.read_raw(index)
        classes = self.classes(index)
        if self.training:
            coded = masks * (classes + 1).astype(np.uint8)[:, None, None]
            rgb, coded = (balanced_scaled_crop if self.b2_crop else _safe_crop)(rgb, coded, self.cfg)
            if self.copy_paste:
                import random
                if random.random() < self.copy_paste:
                    rgb, coded = self._copy_paste(index, rgb, coded)
            rgb, coded = _augment(rgb, coded, self.cfg)
            classes = (coded.reshape(len(coded), -1).max(1).astype(np.int64) - 1 if len(coded)
                       else np.zeros(0, np.int64))
            masks = (coded > 0).astype(np.uint8)
        image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255.)
        target = _target_from_masks(masks, self.records[index]['image_id'])
        target['labels'] = torch.from_numpy(np.ascontiguousarray(classes + 1))
        return image, target


# ---------------------------------------------------------------- arm B model, targets, loss

class AttentionGate(nn.Module):
    """Additive attention gate of Attention U-Net (Oktay et al., 2018, arXiv:1804.03999): ``x * alpha`` with
    ``alpha = sigmoid(psi(relu(Wx x + Wg g)))``, one value per position of ``x``.

    ``g`` is the coarser gating signal: it is projected, then resized to ``x``, so alpha has the resolution of ``x``
    (the paper computes alpha on the coarse grid and resizes it; these objects are a few cells wide). ``psi`` starts
    with zero weights and bias ``OPEN_BIAS``: every gate starts open and uniform, alpha = sigmoid(2) = 0.88, so
    training starts from the ungated features. No normalisation layer: the base loop trains with batches of two.
    """
    OPEN_BIAS = 2.

    def __init__(self, x_channels, g_channels, inter_channels=None):
        super().__init__()
        inter_channels = int(inter_channels or x_channels)
        self.wx = nn.Conv2d(x_channels, inter_channels, 1, bias=False)
        self.wg = nn.Conv2d(g_channels, inter_channels, 1)
        self.psi = nn.Conv2d(inter_channels, 1, 1)
        nn.init.zeros_(self.psi.weight)
        nn.init.constant_(self.psi.bias, self.OPEN_BIAS)

    def forward(self, x, g):
        g = F.interpolate(self.wg(g), size=x.shape[-2:], mode='bilinear', align_corners=False)
        alpha = self.psi(F.relu(self.wx(x) + g)).sigmoid()
        return x * alpha, alpha


class CystStarNetMC(CystStarNetV2):
    """V2 CystStarNet with ``n_classes`` centre heatmap channels; everything else is the V2 network.

    ``cfg['attention_gate']`` (arm BAG) adds one ``AttentionGate`` to each backbone branch but the coarsest, gated by
    the next coarser branch, before the V2 fusion (resize, concatenate, 1x1 conv). Without it this is arm B
    unchanged: no extra parameters, and the forward pass is V2's.
    """

    def __init__(self, cfg=None, pretrained=True, backbone=None, n_classes=2):
        super().__init__(cfg, pretrained=pretrained, backbone=backbone)
        channels = self.cfg['feature_channels']
        self.n_classes = int(n_classes)
        self.heatmap = nn.Sequential(_block(channels, channels), nn.Conv2d(channels, self.n_classes, 1))
        nn.init.constant_(self.heatmap[-1].bias, -2.19)
        # Created last, so the layers of arm B draw the same initial weights with and without gates.
        widths = list(self.backbone.feature_info.channels())
        self.gates = (nn.ModuleList(AttentionGate(x, g) for x, g in zip(widths[:-1], widths[1:]))
                      if self.cfg.get('attention_gate') else None)

    def gate_branches(self, branches):
        """(gated branches, [alpha per gated branch]); the coarsest branch passes unchanged. The gating signal is
        the next coarser branch as the backbone gives it, not its gated version, so no gate depends on another."""
        gated, alphas = [], []
        for gate, x, g in zip(self.gates, branches[:-1], branches[1:]):
            x, alpha = gate(x, g)
            gated.append(x)
            alphas.append(alpha)
        return gated + [branches[-1]], alphas

    def attention_maps(self, batch):
        """[alpha, B x 1 x h x w] of each gate, finest branch first (inspection only)."""
        return self.gate_branches(self.backbone((batch - self.image_mean) / self.image_std))[1]

    def forward(self, batch):
        if self.gates is None:
            return super().forward(batch)
        # ``CystStarNetV2.forward`` with the gated branches in place of the backbone's (the frozen V2 file cannot
        # take a hook-free insertion point); tests_v4 checks that open gates give the V2 result.
        if batch.ndim != 4 or batch.shape[1] != 3:
            raise ValueError('Expected BCHW RGB batch')
        branches, _ = self.gate_branches(self.backbone((batch - self.image_mean) / self.image_std))
        output_size = (math.ceil(batch.shape[-2] / self.cfg['stride']), math.ceil(batch.shape[-1] / self.cfg['stride']))
        features = self.fuse(torch.cat([F.interpolate(f, size=output_size, mode='bilinear', align_corners=False)
                                        for f in branches], 1))
        rays = (F.softplus(self.ray_head(features).float()) * 16.).clamp(max=self.cfg['max_ray_pixels'])
        return {'features': features, 'heatmap_logits': self.heatmap(features),
                'offset': .5 * self.offset_head(features).tanh(), 'rays': rays,
                'foreground_logits': self.foreground(features)}


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def build_numpy_targets_mc(targets, image_sizes, output_hw, cfg, n_classes):
    """``cyststar_v2.targets._build_numpy_targets`` with one heatmap channel per class (labels 1..n_classes).

    Valid, foreground and the regression rows (offset, rays, collision rule) are the class-agnostic V2 targets;
    only the Gaussian of each instance goes to the channel of its class. With one class it equals V2 exactly.
    """
    batch_size = len(targets)
    if len(image_sizes) != batch_size:
        raise ValueError('targets and image_sizes must have identical lengths.')
    hf, wf = map(int, output_hw)
    stride, n_rays = int(cfg.get('stride', 4)), int(cfg.get('n_rays', 32))
    heatmap = np.zeros((batch_size, n_classes, hf, wf), dtype=np.float32)
    valid = np.zeros((batch_size, 1, hf, wf), dtype=np.float32)
    foreground = np.zeros_like(valid)
    rows, offsets, ray_targets = [], [], []
    diagnostics = {'n_instances': 0, 'n_regression_instances': 0, 'n_collisions': 0, 'collision_details': [],
                   'n_capped_rays': 0, 'n_instances_with_capped_rays': 0, 'per_image': [], 'stride': stride,
                   'coordinate_convention': 'pixel centers x+.5,y+.5',
                   'foreground_policy': 'per-cell foreground fraction over real image pixels'}
    for batch_index, (target, shape) in enumerate(zip(targets, image_sizes)):
        height, width = map(int, shape)
        if height <= 0 or width <= 0 or hf * stride < height or wf * stride < width:
            raise ValueError(f'Output grid {output_hw} with stride {stride} cannot cover image {shape}.')
        masks = _numpy(target['masks'])
        if masks.ndim != 3 or masks.shape[1:] != (height, width):
            raise ValueError(f'Masks must have shape (N,{height},{width}), got {masks.shape}.')
        labels = _numpy(target['labels']).astype(np.int64) if 'labels' in target else np.ones(len(masks), np.int64)
        if len(labels) != len(masks) or ((labels < 1) | (labels > n_classes)).any():
            raise ValueError(f'labels must be 1..{n_classes}, one per mask')
        masks = masks.astype(bool, copy=False)
        real_hf, real_wf = math.ceil(height / stride), math.ceil(width / stride)
        valid[batch_index, 0, :real_hf, :real_wf] = 1.
        union = masks.any(axis=0) if len(masks) else np.zeros((height, width), bool)
        padded_fg = np.zeros((hf * stride, wf * stride), np.float32)
        padded_real = np.zeros_like(padded_fg)
        padded_fg[:height, :width], padded_real[:height, :width] = union, 1.
        counts = padded_fg.reshape(hf, stride, wf, stride).sum(axis=(1, 3))
        denominator = padded_real.reshape(hf, stride, wf, stride).sum(axis=(1, 3))
        np.divide(counts, denominator, out=foreground[batch_index, 0], where=denominator > 0)
        selected, per_cell = {}, {}
        for instance_id, (mask, label) in enumerate(zip(masks, labels)):
            geometry = mask_geometry(mask, cfg)
            center = geometry['center']
            ix, iy = np.floor(center / stride).astype(np.int64)
            offset = center / stride - np.array([ix + .5, iy + .5], np.float32)
            if not np.all((offset >= -.5) & (offset <= .5)):
                raise RuntimeError('Center offset outside the supported cell interval.')
            geometry['offset'] = offset.astype(np.float32)
            sigma = float(np.clip(geometry['interior_radius'] / stride, 1., 3.))
            _draw_gaussian(heatmap[batch_index, int(label) - 1], int(iy), int(ix), sigma)
            cell = (int(iy), int(ix))
            per_cell.setdefault(cell, []).append(instance_id)
            old = selected.get(cell)
            rank = (geometry['interior_radius'], geometry['area'], -instance_id)
            if old is None or rank > (old[1]['interior_radius'], old[1]['area'], -old[0]):
                selected[cell] = (instance_id, geometry)
            diagnostics['n_capped_rays'] += int(geometry['ray_capped'].sum())
            diagnostics['n_instances_with_capped_rays'] += int(geometry['ray_capped'].any())
        collisions = len(masks) - len(selected)
        for (iy, ix), (instance_id, geometry) in sorted(selected.items()):
            rows.append([batch_index, iy, ix])
            offsets.append(geometry['offset'])
            ray_targets.append(geometry['rays'])
            if len(per_cell[(iy, ix)]) > 1:
                diagnostics['collision_details'].append({'batch_index': batch_index, 'cell_yx': [iy, ix],
                                                         'instance_indices': per_cell[(iy, ix)],
                                                         'retained_regression_index': instance_id})
        diagnostics['n_instances'] += len(masks)
        diagnostics['n_collisions'] += collisions
        diagnostics['per_image'].append({'n_instances': len(masks), 'n_regression_instances': len(selected),
                                         'n_collisions': collisions})
    heatmap *= valid
    diagnostics['n_regression_instances'] = len(rows)
    return {'heatmap': heatmap, 'valid': valid, 'foreground': foreground,
            'indices': np.asarray(rows, dtype=np.int64).reshape(-1, 3),
            'offsets': np.asarray(offsets, dtype=np.float32).reshape(-1, 2),
            'rays': np.asarray(ray_targets, dtype=np.float32).reshape(-1, n_rays), 'diagnostics': diagnostics}


def build_targets_mc(targets, image_sizes, output_hw, cfg, device, n_classes):
    result = build_numpy_targets_mc(targets, image_sizes, output_hw, cfg, n_classes)
    return {key: (torch.as_tensor(value, device=device) if isinstance(value, np.ndarray) else value)
            for key, value in result.items()}


def detection_loss_mc(outputs, targets, cfg):
    """``cyststar_v2.losses.detection_loss`` with a B x C heatmap; valid (B x 1) broadcasts over classes.

    The focal heatmap loss is normalised by the peak count over all classes; offset, ray and foreground terms are
    the V2 formulas unchanged. With one class it equals V2 exactly.
    """
    heat_logits = outputs['heatmap_logits'].float()
    heat_gt = targets['heatmap'].to(device=heat_logits.device, dtype=torch.float32)
    valid = targets['valid'].to(device=heat_logits.device, dtype=torch.float32)
    fg_gt = targets['foreground'].to(device=heat_logits.device, dtype=torch.float32)
    if heat_logits.shape != heat_gt.shape or valid.shape != (heat_gt.shape[0], 1, *heat_gt.shape[2:]):
        raise ValueError('Heatmap outputs/targets must share BCHW shape and valid must be B1HW.')
    valid_c = valid.expand_as(heat_gt)
    positive = (heat_gt == 1).float() * valid_c
    negative = (heat_gt < 1).float() * valid_c
    probability = heat_logits.sigmoid()
    positive_loss = -F.logsigmoid(heat_logits) * (1. - probability).square() * positive
    negative_loss = -F.logsigmoid(-heat_logits) * probability.square() * (1. - heat_gt).pow(4) * negative
    n_positive = positive.sum()
    normalizer = torch.where(n_positive > 0, n_positive, valid_c.sum().clamp_min(1.))
    heatmap = (positive_loss.sum() + negative_loss.sum()) / normalizer

    fg_logits = outputs['foreground_logits'].float()
    if fg_logits.shape != fg_gt.shape:
        raise ValueError('Foreground logits and targets must share B1HW shape.')
    foreground_bce = (F.binary_cross_entropy_with_logits(fg_logits, fg_gt, reduction='none') * valid).sum()
    foreground_bce = foreground_bce / valid.sum().clamp_min(1.)
    fg_probability = fg_logits.sigmoid()
    intersection = (fg_probability * fg_gt * valid).sum(dim=(1, 2, 3))
    denominator = ((fg_probability + fg_gt) * valid).sum(dim=(1, 2, 3))
    dice_per_image = 1. - (2. * intersection + 1.) / (denominator + 1.)
    has_valid = (valid.sum(dim=(1, 2, 3)) > 0).float()
    foreground_dice = (dice_per_image * has_valid).sum() / has_valid.sum().clamp_min(1.)

    indices = targets['indices'].to(device=heat_logits.device, dtype=torch.long)
    if len(indices):
        b, y, x = indices.unbind(dim=1)
        reg_valid = valid[b, 0, y, x]
        offsets = outputs['offset'].float().permute(0, 2, 3, 1)[b, y, x]
        rays = outputs['rays'].float().permute(0, 2, 3, 1)[b, y, x]
        target_offsets = targets['offsets'].to(device=heat_logits.device, dtype=torch.float32)
        target_rays = targets['rays'].to(device=heat_logits.device, dtype=torch.float32)
        if offsets.shape != target_offsets.shape or rays.shape != target_rays.shape:
            raise ValueError('Sparse offset/ray prediction and target dimensions differ.')
        offset_elements = F.smooth_l1_loss(offsets, target_offsets, reduction='none',
                                           beta=float(cfg.get('offset_smooth_l1_beta', .1))).mean(dim=1)
        ray_elements = F.smooth_l1_loss(torch.log1p(rays.clamp_min(0)), torch.log1p(target_rays.clamp_min(0)),
                                        reduction='none', beta=float(cfg.get('ray_smooth_l1_beta', .1))).mean(dim=1)
        offset = (offset_elements * reg_valid).sum() / reg_valid.sum().clamp_min(1.)
        ray = (ray_elements * reg_valid).sum() / reg_valid.sum().clamp_min(1.)
    else:
        offset = outputs['offset'].float().sum() * 0.
        ray = outputs['rays'].float().sum() * 0.
    foreground = foreground_bce + foreground_dice
    total = (float(cfg.get('loss_heatmap_weight', 1.)) * heatmap + float(cfg.get('loss_offset_weight', 1.)) * offset
             + float(cfg.get('loss_ray_weight', 1.)) * ray + float(cfg.get('loss_foreground_weight', 1.)) * foreground)
    return {'loss': total, 'heatmap': heatmap, 'offset': offset, 'ray': ray, 'foreground': foreground,
            'foreground_bce': foreground_bce, 'foreground_dice': foreground_dice}


# ---------------------------------------------------------------- candidates (both arms, full or tiled)

def crop_rle(crop, box, image_shape):
    """COCO RLE, as ``cyststar_v3.predict.encode_rle`` writes it, of the photo-sized mask that equals ``crop`` inside
    ``box`` (x0, y0, x1, y1) and is empty elsewhere, without building that mask.

    The run lengths are counted from the crop's own pixels in COCO's column order, so the result is identical to
    encoding the full canvas (tests_v4). The full canvas cost 8 ms per candidate on a 3-megapixel photo, 600
    candidates per photo: most of a validation pass.
    """
    from pycocotools import mask as mask_utils
    height, width = map(int, image_shape)
    x0, y0, x1, y1 = map(int, box)
    crop = np.asarray(crop)
    if crop.shape != (y1 - y0, x1 - x0) or (crop.size and not (0 <= x0 and x1 <= width and 0 <= y0 and y1 <= height)):
        raise ValueError('crop must fill a box inside the image')   # an empty crop may sit anywhere: nothing is set
    columns, rows = np.nonzero(crop.T)                     # ordered by column, then row: the order COCO counts in
    if len(rows):
        position = (columns.astype(np.int64) + x0) * height + rows + y0
        gap = np.flatnonzero(np.diff(position) != 1)
        first = np.concatenate((position[:1], position[gap + 1]))      # each run of ones: first and last pixel
        last = np.concatenate((position[gap], position[-1:]))
        counts = np.empty(2 * len(first) + 1, np.int64)                 # zeros, ones, zeros, ... as rleEncode
        counts[0], counts[1::2], counts[2:-1:2] = first[0], last - first + 1, first[1:] - last[:-1] - 1
        counts[-1] = height * width - 1 - last[-1]
        counts = counts[:len(counts) - int(counts[-1] == 0)].tolist()   # no empty run after a final one
    else:
        counts = [height * width]
    encoded = mask_utils.frPyObjects({'size': [height, width], 'counts': counts}, height, width)
    encoded['counts'] = encoded['counts'].decode('ascii')
    return encoded


def collect_candidates_any(model, rgb, cfg, image_id=0, inference_mode='full'):
    """Base candidates of a 1- or n-class CystStarNet, whole photo or V2 tiles, as V3 candidate dicts.

    Full mode with a one-class model reproduces ``cyststar_v3.predict.collect_candidates`` exactly (same decode,
    rasterizer and base-score mask NMS/cap; masks are encoded by ``crop_rle``, which gives the same RLE as V3's
    full canvas). Tiled mode follows ``cyststar_v2.predict.predict_dataset``: a
    proposal survives only in the tile owning its centre and its coarse mask is clipped to that tile. Classes go
    to ``category_id`` (1..n); NMS suppresses within a class only; at most ``candidate_max_dets`` per photo.
    ``cfg['decode_classes']`` = k decodes the first k heatmap channels only (a model trained with extra
    training-only classes, e.g. particles, then yields the candidates of a k-class model).
    """
    from cyststar_v3.predict import _evaluating, _validate_rgb
    from pycocotools import mask as mask_utils
    _validate_rgb(rgb)
    if inference_mode not in ('full', 'tiled'):
        raise ValueError('inference_mode must be full or tiled')
    if float(cfg.get('ap_min_score', 0.)) != 0.:
        raise ValueError('Shared candidate inference requires ap_min_score=0.')
    cap = int(cfg.get('candidate_max_dets', 300))
    size, overlap = int(cfg.get('tile_size', 640)), float(cfg.get('tile_overlap', .25))
    device = next(model.parameters()).device
    height, width = rgb.shape[:2]
    full = inference_mode == 'full'
    xs = [0] if full else tile_starts(width, size, overlap)
    ys = [0] if full else tile_starts(height, size, overlap)
    candidates = []
    with _evaluating(model), torch.inference_mode():
        for yi, y0 in enumerate(ys):
            for xi, x0 in enumerate(xs):
                tile = rgb if full else rgb[y0:y0 + size, x0:x0 + size]
                th, tw = tile.shape[:2]
                tensor = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1))).to(device=device, dtype=torch.float32) / 255.0
                batch, image_sizes = pack_images([tensor])
                amp = torch.autocast('cuda', enabled=True) if device.type == 'cuda' and cfg.get('amp', True) else nullcontext()
                with amp:
                    output = model(batch)
                logits = output['heatmap_logits']
                xlo, xhi = _owned_interval(xs, xi, size, width)
                ylo, yhi = _owned_interval(ys, yi, size, height)
                for c in range(min(int(cfg.get('decode_classes') or logits.shape[1]), logits.shape[1])):
                    view = {'heatmap_logits': logits[:, c:c + 1], 'offset': output['offset'], 'rays': output['rays']}
                    proposals = decode_candidates(view, image_sizes, cfg)[0]
                    centers = proposals['center'].cpu().numpy()
                    radii = proposals['rays'].cpu().numpy()
                    scores = proposals['scores'].float().cpu().numpy()
                    for center, rays, score in zip(centers, radii, scores):
                        if not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
                            raise ValueError('Base confidence must be a finite probability.')
                        cx, cy = float(center[0]) + x0, float(center[1]) + y0
                        if not full and not (xlo <= cx < xhi and ylo <= cy < yhi):
                            continue
                        crop, (left, top, right, bottom) = _polygon_crop(center, rays, (th, tw))
                        if not crop.any():
                            continue
                        encoded = crop_rle(crop, (left + x0, top + y0, right + x0, bottom + y0), (height, width))
                        candidates.append({'image_id': int(image_id), 'category_id': c + 1, 'segmentation': encoded,
                                           'bbox': mask_utils.toBbox(encoded).tolist(), 'score': float(score),
                                           'base_score': float(score),
                                           'center': [cx, cy] if not full else center.astype(float).tolist(),
                                           'rays': rays.astype(float).tolist()})
                del output, batch, tensor
    candidates = mask_nms(candidates, float(cfg.get('mask_nms_iou', .5)), cap)
    for index, candidate in enumerate(candidates):
        candidate['candidate_id'] = f'{int(image_id)}:{index}'
    return candidates


# Test-time augmentation (2026-11-13). The base loop trains with flips and quarter turns, so all eight views of a
# photo are in distribution. Only the centre heatmap is averaged: it gives the score and the peak positions.
# Offsets, rays and foreground come from the unchanged view, so the masks need no angle bookkeeping.
DIHEDRAL_VIEWS = tuple((turns, flip) for flip in (False, True) for turns in range(4))    # quarter turns, then mirror


class ViewAveraged(nn.Module):
    """``model`` whose heatmap is the mean class probability over ``views`` of the input (the first is unchanged).

    Drop-in for the model argument of ``collect_candidates_any``. One view returns the model's output untouched.
    """

    def __init__(self, model, views=DIHEDRAL_VIEWS):
        super().__init__()
        views = tuple((int(turns) % 4, bool(flip)) for turns, flip in views)
        if not views or views[0] != (0, False) or len(set(views)) != len(views):
            raise ValueError('views must be distinct and start with the unchanged photo (0, False)')
        self.model, self.views = model, views

    def forward(self, batch):
        output = self.model(batch)
        if len(self.views) == 1:
            return output
        logits = output['heatmap_logits']
        if any(side % cells for side, cells in zip(batch.shape[-2:], logits.shape[-2:])):
            raise ValueError('views only line up when the padded input is a whole number of output cells')
        probability = logits.float().sigmoid()
        for turns, flip in self.views[1:]:
            view = torch.rot90(batch, turns, dims=(-2, -1))
            p = self.model(view.flip(-1) if flip else view)['heatmap_logits'].float().sigmoid()
            probability = probability + torch.rot90(p.flip(-1) if flip else p, -turns, dims=(-2, -1))
        probability = (probability / len(self.views)).clamp(1e-6, 1 - 1e-6)
        return {**output, 'heatmap_logits': torch.logit(probability)}


def assign_classes(candidates, p_cyst, rule):
    """Two-class detections of a merged-class detector (arm A): class 0 (cyst) when P(cyst) >= 0.5.

    'hard' keeps the detector score; 'soft' multiplies it by the colour confidence; 'dual' emits both classes with
    s*P and s*(1-P) (cut back to the 300 best per photo). The rule is chosen on valid.
    """
    if rule not in RULES:
        raise ValueError(f'rule must be one of {RULES}')
    dets = []
    for candidate, p in zip(candidates, p_cyst):
        s, p = float(candidate['score']), float(p)
        if rule == 'dual':
            dets.append({'cls': 0, 'score': s * p, 'rle': candidate['segmentation'], 'p_cyst': p})
            dets.append({'cls': 1, 'score': s * (1 - p), 'rle': candidate['segmentation'], 'p_cyst': p})
        else:
            dets.append({'cls': 0 if p >= .5 else 1, 'score': s if rule == 'hard' else s * max(p, 1 - p),
                         'rle': candidate['segmentation'], 'p_cyst': p})
    return sorted(dets, key=lambda d: -d['score'])[:MAX_DETS_PER_PHOTO]


def class_detections(candidates):
    """Two-class detections of the two-class head (arm B): class from the heatmap channel, base score."""
    return [{'cls': int(c['category_id']) - 1, 'score': float(c['score']), 'rle': c['segmentation']}
            for c in candidates][:MAX_DETS_PER_PHOTO]


# ---------------------------------------------------------------- arm B training (V2 base loop, per-class targets)

def validate_mc(model, valid_ds, cfg, class_names=CLASS_NAMES):
    """Whole-photo COCO mask AP of the coarse candidates (full mode) on the validation split, over ``class_names``
    (the classes of the validation set; a model with training-only classes decodes just these)."""
    decoded = cfg.get('decode_classes')
    if decoded and int(decoded) != len(class_names):
        raise ValueError(f'decode_classes = {decoded} but the validation set has {len(class_names)} classes')
    images = []
    for index in range(len(valid_ds)):
        record = valid_ds.records[index]
        candidates = collect_candidates_any(model, valid_ds.read_rgb(index), cfg, record['image_id'], 'full')
        images.append({'id': record['image_id'], 'width': record['width'], 'height': record['height'],
                       'gt': valid_ds.gt_polygons(index), 'dets': class_detections(candidates)})
    report = tl.coco_evaluate(images, class_names)
    segm = report['segm']
    row = {'base_mask_AP50': segm['mAP50'], 'base_mask_AP75': segm['mAP75'], 'base_mask_AP50_95': segm['mAP50_95']}
    row.update({f'ap50_{name}': segm['per_class'][name]['AP50'] for name in class_names})
    return row


def _mc_metadata(cfg, train_ds, valid_ds, device, n_classes):
    from cyststar_v2.engine import versions
    return {'stage': 'base', 'schema': MC_SCHEMA, 'n_classes': int(n_classes), 'class_names': list(train_ds.class_names),
            'model': 'CystStarNetMC: V2 HRNet centre/offset/ray/foreground network, one centre heatmap per class'
                     + (', attention gates (Oktay et al. 2018) on all backbone branches but the coarsest'
                        if cfg.get('attention_gate') else ''),
            'attention_gate': bool(cfg.get('attention_gate')),
            'selection_split': 'valid', 'selection_metric': 'whole-photo 2-class COCO mask AP50 (mean of classes, full mode)',
            'data_fingerprints': {'train': str(train_ds.fingerprint), 'valid': str(valid_ds.fingerprint)},
            'data_sizes': {'train': len(train_ds.records), 'valid': len(valid_ds.records)},
            'training_crops': {k: train_ds.cfg.get(k) for k in ('crops_per_image', 'crop_class_balance', 'scale_range')},
            'copy_paste': {k: train_ds.cfg.get(k) for k in ('copy_paste_prob', 'copy_paste_max', 'copy_paste_classes',
                                                            'copy_paste_gap')},
            'decode_classes': cfg.get('decode_classes'), 'validation_class_names': list(valid_ds.class_names),
            'source_ccn_star_sha256': _sha256(__file__), 'versions': versions(),
            'amp_enabled': bool(cfg['amp'] and device.type == 'cuda'),
            'schedule': {'type': 'epoch_cosine', 'warmup_epochs': 0, 'epochs': cfg['base_epochs'],
                         'min_lr_ratio': cfg.get('min_lr_ratio', .01)}}


def _check_resume(previous, cfg, metadata):
    for key in ('optimizer_state', 'scheduler_state', 'scaler_state', 'rng_state', 'history', 'model_state'):
        if key not in previous:
            raise ValueError(f'Checkpoint cannot resume: missing {key}')
    old = previous['metadata']
    for key in ('stage', 'n_classes', 'data_fingerprints', 'amp_enabled', 'schedule'):
        if old.get(key) != metadata.get(key):
            raise ValueError(f'Resume {key} mismatch; start a separate run')
    for key in ('torch', 'timm'):
        if old.get('versions', {}).get(key) != metadata['versions'].get(key):
            raise ValueError(f'Resume requires the recorded {key} version')
    changed = [k for k in set(previous['config']) | set(cfg)
               if k not in RUNTIME_KEYS and previous['config'].get(k) != cfg.get(k)]
    if changed:
        raise ValueError(f'Resume configuration mismatch: {sorted(changed)}')
    if not 0 <= int(previous['epoch']) <= metadata['schedule']['epochs']:
        raise ValueError('Checkpoint epoch outside the configured schedule')


def fit_base_mc(cfg, train_ds, valid_ds, n_classes=2, log=print):
    """Train arm B like ``cyststar_v2.engine.fit_base`` (same optimizer groups, cosine schedule, AMP, clipping,
    augmentation, epoch-seeded loader, valid every ``eval_every`` epochs, best by valid mask AP50); resumable from
    ``base_resume_path``. Writes base_best.pt, base_last.pt, base_history.csv and base_curves.png in ``out_dir``."""
    from tqdm.auto import tqdm
    from cyststar_v2.engine import (_device, _history, _loader, _optimizer_step, _plain, _read, _restore_rng, _rng,
                                    _schedule, atomic_save, configure_base_training, seed_all)
    cfg = _plain(resolve_base_config(cfg))
    if not len(train_ds) or not len(valid_ds):
        raise ValueError('Training and validation splits must be nonempty')
    if not getattr(train_ds, 'training', False) or getattr(valid_ds, 'training', False):
        raise ValueError('Use training=True for train and training=False for validation')
    directory, device = Path(cfg['out_dir']), _device(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    best_path, last_path = directory / 'base_best.pt', directory / 'base_last.pt'
    resume = cfg.get('base_resume_path')
    if not resume and (best_path.exists() or last_path.exists()):
        raise FileExistsError('Base checkpoints exist; set base_resume_path or use a new experiment directory')
    seed_all(cfg['seed'])
    metadata = _mc_metadata(cfg, train_ds, valid_ds, device, n_classes)
    previous = _read(resume, MC_SCHEMA) if resume else None
    if previous is not None:
        _check_resume(previous, cfg, metadata)
    model = CystStarNetMC(cfg, pretrained=previous is None, n_classes=n_classes).to(device)
    configure_base_training(model, cfg)
    backbone, heads = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith(('backbone.', 'encoder.')) else heads).append(parameter)
    optimizer = torch.optim.AdamW([
        {'params': backbone, 'lr': cfg['lr'] * cfg['backbone_lr_factor'], 'name': 'backbone'},
        {'params': heads, 'lr': cfg['lr'], 'name': 'detector'}], weight_decay=cfg['weight_decay'])
    scheduler = _schedule(optimizer, cfg['base_epochs'], cfg)
    use_amp = metadata['amp_enabled']
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    history, start, best_score, best_epoch = [], 1, -1.0, None
    if previous is not None:
        model.load_state_dict(previous['model_state'], strict=True)
        optimizer.load_state_dict(previous['optimizer_state'])
        scheduler.load_state_dict(previous['scheduler_state'])
        scaler.load_state_dict(previous['scaler_state'])
        history, start = previous['history'], int(previous['epoch']) + 1
        best_score, best_epoch = float(previous['best_ap50']), previous['best_epoch']
        best = _read(best_path, MC_SCHEMA)
        if int(best['epoch']) != best_epoch:
            raise ValueError('base_best.pt does not match the resume checkpoint')
        del best
        _restore_rng(previous['rng_state'])
        del previous
    (directory / 'base_config.json').write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
    (directory / 'base_metadata.json').write_text(json.dumps(_plain(metadata), indent=2) + '\n', encoding='utf-8')
    loader, generator = _loader(cfg, train_ds)
    for epoch in range(start, cfg['base_epochs'] + 1):
        configure_base_training(model, cfg)
        generator.manual_seed(cfg['seed'] + epoch)
        totals, n_images, steps, skipped = {}, 0, 0, 0
        target_counts = Counter()
        started, lr = time.monotonic(), optimizer.param_groups[-1]['lr']
        for images, targets in tqdm(loader, desc=f'Base-MC {epoch}/{cfg["base_epochs"]}', leave=False):
            batch, sizes = pack_images([image.to(device, non_blocking=True) for image in images])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(batch)
                labels = build_targets_mc(targets, sizes, outputs['heatmap_logits'].shape[-2:], cfg, device, n_classes)
                losses = detection_loss_mc(outputs, labels, cfg)
            for key in ('n_instances', 'n_regression_instances', 'n_collisions'):
                target_counts[key] += int(labels['diagnostics'].get(key, 0))
            successful = _optimizer_step(losses['loss'], model, optimizer, scaler, use_amp, cfg)
            steps += int(successful)
            skipped += int(not successful)
            n_images += len(images)
            for key, value in losses.items():
                if torch.is_tensor(value) and value.numel() == 1:
                    totals[key] = totals.get(key, 0.0) + float(value.detach()) * len(images)
            del outputs, labels, losses, batch
        if steps == 0:
            raise FloatingPointError('All base optimizer steps overflowed; inspect inputs or disable AMP')
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {'epoch': epoch, 'lr': lr, **{k: v / n_images for k, v in totals.items()}, 'training_images': n_images,
               **{'target_' + k: v for k, v in target_counts.items()}, 'optimizer_steps': steps,
               'amp_skipped_steps': skipped, 'train_seconds': round(time.monotonic() - started, 2)}
        improved = False
        if epoch == 1 or epoch % cfg['eval_every'] == 0 or epoch == cfg['base_epochs']:
            row.update(validate_mc(model, valid_ds, cfg, list(valid_ds.class_names)))
            if row['base_mask_AP50'] > best_score:
                best_score, best_epoch, improved = row['base_mask_AP50'], epoch, True
        history.append(row)
        state = {'schema': MC_SCHEMA, 'config': cfg, 'metadata': _plain(metadata), 'epoch': epoch,
                 'optimizer_state': optimizer.state_dict(), 'scheduler_state': scheduler.state_dict(),
                 'scaler_state': scaler.state_dict(), 'rng_state': _rng(), 'history': history,
                 'model_state': model.state_dict(), 'best_ap50': best_score, 'best_epoch': best_epoch}
        if improved:
            atomic_save(state, best_path)
        atomic_save(state, last_path)
        _history(history, directory, 'base', cfg.get('live_plot', True))
        log(f'Base-MC epoch {epoch}: loss={row["loss"]:.4f}; best AP50={best_score:.4f} (epoch {best_epoch})')
        del state
    best = _read(best_path, MC_SCHEMA)
    model.load_state_dict(best['model_state'], strict=True)
    return model.eval(), history


def load_mc(path, device='cpu'):
    """(model, base_cfg, checkpoint metadata) of a ``fit_base_mc`` checkpoint."""
    from cyststar_v2.engine import _read
    checkpoint = _read(path, MC_SCHEMA)
    cfg = checkpoint['config']
    model = CystStarNetMC(cfg, pretrained=False, n_classes=int(checkpoint['metadata']['n_classes']))
    model.load_state_dict(checkpoint['model_state'], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    info = {'epoch': int(checkpoint['epoch']), 'best_epoch': checkpoint.get('best_epoch'),
            'best_ap50': checkpoint.get('best_ap50'), 'sha256': _sha256(path), 'metadata': checkpoint['metadata']}
    return model.to(device).eval(), cfg, info


# ---------------------------------------------------------------- whole-photo evaluation of every configuration

def predict_split(arms, full_root, split, system=None, refine_cfg=None, classifier=None, modes=('full', 'tiled'),
                  limit=None, log=print):
    """Whole-photo 2-class detections of every CystStarNet configuration on ``full_root/split``.

    ``arms``: {name: (model, base_cfg, kind)} with kind 'merged' (classes from ``classifier``) or 'twoclass'.
    Configurations: arm x mode (full/tiled) x geometry (coarse; refined when ``system`` is given) x rule (merged
    only). Returns ({configuration: [photo entry with 'gt' and 'dets']}, seconds per arm/mode/stage, photos).
    Merged-arm detections also carry the colour model's ``p_cyst``.
    """
    from cyststar_v3.predict import refine_candidates
    from . import ccn_colour as cc
    ds = MultiClassCystDataset(full_root, split)
    n = len(ds) if not limit else min(limit, len(ds))
    configs, seconds = defaultdict(list), Counter()
    for index in range(n):
        record = ds.records[index]
        rgb = ds.read_rgb(index)
        height, width = rgb.shape[:2]
        entry = {'id': record['image_id'], 'file': record['file_name'], 'width': width, 'height': height,
                 'gt': ds.gt_polygons(index)}
        for arm, (model, base_cfg, kind) in arms.items():
            for mode in modes:
                started = time.time()
                coarse = collect_candidates_any(model, rgb, base_cfg, record['image_id'], mode)
                seconds[f'{arm}_{mode}_coarse'] += time.time() - started
                geometries = {'coarse': coarse}
                if system is not None:
                    started = time.time()
                    geometries['refined'] = refine_candidates(system, rgb, coarse, refine_cfg, refiner='prior')
                    seconds[f'{arm}_{mode}_refine'] += time.time() - started
                if kind == 'merged':
                    started = time.time()
                    union = cc.union_of_rles([c['segmentation'] for c in coarse
                                              if c['base_score'] >= cc.OBJECT_SCORE_FOR_PAPER], height, width)
                    context = cc.photo_reference(rgb, union)
                    for geometry, items in geometries.items():
                        features = []
                        for item in items:
                            crop = cc.rle_crop(item['segmentation'])
                            features.append(None if crop is None else cc.object_features(context, *crop))
                        p_cyst = classifier.p_cyst(features)
                        for rule in RULES:
                            configs[f'{arm}_{mode}_{geometry}_{rule}'].append({**entry, 'dets': assign_classes(items, p_cyst, rule)})
                    seconds[f'{arm}_{mode}_colour'] += time.time() - started
                elif kind == 'twoclass':
                    for geometry, items in geometries.items():
                        configs[f'{arm}_{mode}_{geometry}'].append({**entry, 'dets': class_detections(items)})
                else:
                    raise ValueError(f'unknown arm kind {kind!r}')
        if log and (index + 1) % 5 == 0:
            log(f'{split}: {index + 1}/{n} photos')
    return configs, seconds, n


def evaluate_split(arms, full_root, split, system=None, refine_cfg=None, classifier=None, modes=('full', 'tiled'),
                   thresholds=None, limit=None, log=print):
    """Whole-photo 2-class scores of every configuration of ``predict_split``.

    Each configuration gets COCO segm/bbox AP (2-class), class-agnostic AP (``tiling.merge_classes``) and per-class
    count MAE; count thresholds are chosen on this split when ``thresholds`` is None (valid) and must be passed for
    test.
    """
    configs, seconds, n = predict_split(arms, full_root, split, system, refine_cfg, classifier, modes, limit, log)
    return score_configs(configs, seconds, n, split, thresholds)


def score_configs(configs, seconds, n, split, thresholds=None):
    """The scores of ``evaluate_split`` for predictions already made by ``predict_split`` (so they can be saved too)."""
    chosen_here = thresholds is None
    thresholds = dict(thresholds or {})
    reports = {}
    for name, images in configs.items():
        report = tl.coco_evaluate(images, CLASS_NAMES, max_dets=100)
        report['agnostic'] = tl.coco_evaluate(tl.merge_classes(images), ['object'], max_dets=100)
        if chosen_here:
            thresholds[name] = tl.count_thresholds(images, CLASS_NAMES)
        report['counts'] = tl.count_errors(images, CLASS_NAMES, thresholds[name])
        report['count_thresholds_chosen_on_this_split'] = chosen_here
        arm, mode, geometry = name.split('_')[:3]
        per_photo = seconds[f'{arm}_{mode}_coarse'] + (seconds[f'{arm}_{mode}_refine'] if geometry == 'refined' else 0)
        per_photo += seconds[f'{arm}_{mode}_colour']
        report.update(split=split, config=name, n_photos=n, seconds_per_photo=round(per_photo / max(n, 1), 3))
        reports[name] = report
    return reports, thresholds


def summary_rows(reports):
    """Flat table rows (sorted by mask mAP50-95) for printing and CSV."""
    rows = []
    for name, r in reports.items():
        segm, bbox, agn = r['segm'], r['bbox'], r['agnostic']['segm']
        rows.append({'config': name, 'mask_mAP50': segm['mAP50'], 'mask_mAP75': segm['mAP75'],
                     'mask_mAP50_95': segm['mAP50_95'], 'box_mAP50': bbox['mAP50'], 'box_mAP50_95': bbox['mAP50_95'],
                     'CCN_mask_AP50': segm['per_class']['CCN']['AP50'],
                     'FEMALE_mask_AP50': segm['per_class']['FEMALE-CCN']['AP50'],
                     'agnostic_mask_mAP50': agn['mAP50'], 'agnostic_mask_mAP50_95': agn['mAP50_95'],
                     'CCN_count_MAE': r['counts']['CCN']['MAE'], 'FEMALE_count_MAE': r['counts']['FEMALE-CCN']['MAE'],
                     'seconds_per_photo': r['seconds_per_photo']})
    return sorted(rows, key=lambda row: -row['mask_mAP50_95'])
