"""Single-class YOLO polygon input with safe crops and reproducible COCO masks."""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
RASTERIZER = 'cv2.fillPoly-normalized_xy_times_wh-float32-int32-v1'
SPLITS = ('train', 'valid', 'test')


def _read_yaml(root: Path) -> dict:
    path = next((p for p in (root / 'data.yaml', root / 'data.yml') if p.is_file()), None)
    if path is None:
        return {}
    metadata = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(metadata, dict):
        raise ValueError(f'Dataset YAML must contain a mapping: {path}')
    names = metadata.get('names')
    if names is not None:
        if isinstance(names, dict):
            names = [name for _, name in sorted(names.items(), key=lambda kv: int(kv[0]))]
        if not isinstance(names, list) or len(names) != 1 or str(names[0]).upper() != 'CCN':
            raise ValueError(f'Unsupported classes {names!r} in {path}; expected only class 0: CCN. '
                             'Explicit multiclass/ignore support is required for other classes.')
    if 'nc' in metadata and int(metadata['nc']) != 1:
        raise ValueError(f"Unsupported nc={metadata['nc']} in {path}; only class 0: CCN is supported.")
    return metadata


def _split_paths(root: Path, split: str, metadata: dict) -> tuple[Path, Path]:
    split = 'valid' if split == 'val' else split
    if split not in SPLITS:
        raise ValueError(f'Unknown split {split!r}; choose train, valid (or val), test.')
    # Roboflow exports often use broken '../train/images' paths in root/data.yaml.
    for name in ([split, 'val'] if split == 'valid' else [split]):
        image_dir = root / name / 'images'
        if image_dir.is_dir():
            return image_dir, root / name / 'labels'
    spec = metadata.get('val' if split == 'valid' else split)
    if isinstance(spec, str):
        image_dir = (root / spec).resolve()
        if image_dir.is_dir() and image_dir.name == 'images':
            return image_dir, image_dir.parent / 'labels'
    raise FileNotFoundError(f'No image directory for {split!r} under {root}.')


def _image_paths(image_dir: Path) -> list[Path]:
    return sorted((p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                  key=lambda p: p.name)


def _read_polygons(path: Path) -> list[np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing label file: {path}. Use an explicitly empty .txt for a negative image.')
    polygons = []
    for line_number, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not raw.strip():
            continue
        parts = raw.split()
        where = f'{path}:{line_number}'
        if len(parts) < 7 or (len(parts) - 1) % 2:
            raise ValueError(f'Invalid segmentation label at {where}: expected class plus >=3 (x,y) pairs. '
                             'YOLO bounding-box annotations are not supported.')
        try:
            cls = float(parts[0])
            values = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f'Non-numeric annotation at {where}') from exc
        if not np.isfinite(cls) or not cls.is_integer() or int(cls) != 0:
            raise ValueError(f'Unsupported class {parts[0]!r} at {where}; only class 0: CCN is supported.')
        if not np.isfinite(values).all():
            raise ValueError(f'NaN/Inf polygon coordinate at {where}')
        if (values < 0).any() or (values > 1).any():
            raise ValueError(f'Polygon coordinates outside normalized [0,1] at {where}')
        polygon = values.reshape(-1, 2)
        if len(np.unique(polygon, axis=0)) < 3:
            raise ValueError(f'Polygon has fewer than 3 distinct vertices at {where}')
        area2 = abs(float(np.dot(polygon[:, 0], np.roll(polygon[:, 1], 1))
                          - np.dot(polygon[:, 1], np.roll(polygon[:, 0], 1))))
        if area2 <= 1e-14:
            raise ValueError(f'Degenerate or self-cancelling polygon at {where}')
        polygons.append(polygon)
    return polygons


def _rasterize(polygons: list[np.ndarray], height: int, width: int) -> np.ndarray:
    # Matches CystStarNet read_label: float64 multiply -> float32 pixel coordinates -> int32.
    masks = np.zeros((len(polygons), height, width), dtype=np.uint8)
    for i, polygon in enumerate(polygons):
        xy = (polygon * np.asarray([width, height], dtype=np.float64)).astype(np.float32).astype(np.int32)
        cv2.fillPoly(masks[i], [xy], 1)
        if not masks[i].any():
            raise ValueError(f'Annotation {i} rasterizes to an empty mask at {width}x{height}.')
    return masks


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(records: list[dict], split: str) -> str:
    manifest = {'schema': 'cystmask-data-v1', 'split': split, 'rasterizer': RASTERIZER,
                'class_mapping': {'0': 'CCN'}, 'records': []}
    for record in records:
        manifest['records'].append({'image_id': record['image_id'], 'file_name': record['file_name'],
                                    'image_sha256': _sha256_file(Path(record['image_path'])),
                                    'label_sha256': _sha256_file(Path(record['label_path']))})
    payload = json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _safe_crop(rgb: np.ndarray, masks: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Reject crops with small visible fragments; never erase a surviving label."""
    height, width = rgb.shape[:2]
    size = int(cfg.get('crop_size', 640))
    if size <= 0:
        return rgb, masks
    crop_h, crop_w = min(size, height), min(size, width)
    if (crop_h, crop_w) == (height, width):
        return rgb, masks
    minimum = float(cfg.get('min_visible_fraction', 0.5))
    positive_prob = float(cfg.get('positive_crop_prob', 0.7))
    if not 0 <= minimum <= 1 or not 0 <= positive_prob <= 1:
        raise ValueError('min_visible_fraction and positive_crop_prob must lie in [0,1].')
    original_area = masks.sum(axis=(1, 2), dtype=np.int64)
    for _ in range(max(1, int(cfg.get('crop_retries', 12)))):
        if len(masks) and random.random() < positive_prob:
            ys, xs = np.nonzero(masks[random.randrange(len(masks))])
            pixel = random.randrange(len(xs))
            cx, cy = int(xs[pixel]), int(ys[pixel])
            left = random.randint(max(0, cx - crop_w + 1), min(cx, width - crop_w))
            top = random.randint(max(0, cy - crop_h + 1), min(cy, height - crop_h))
        else:
            left = random.randint(0, width - crop_w)
            top = random.randint(0, height - crop_h)
        cut_masks = masks[:, top:top + crop_h, left:left + crop_w]
        visible_area = cut_masks.sum(axis=(1, 2), dtype=np.int64)
        visible = visible_area > 0
        if np.any(visible & (visible_area / np.maximum(original_area, 1) < minimum)):
            continue
        return rgb[top:top + crop_h, left:left + crop_w], cut_masks[visible]
    return rgb, masks


def _augment(rgb: np.ndarray, masks: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    if not cfg.get('augment', True):
        return rgb, masks
    if random.random() < float(cfg.get('hflip_prob', 0.5)):
        rgb, masks = rgb[:, ::-1], masks[:, :, ::-1]
    if random.random() < float(cfg.get('vflip_prob', 0.5)):
        rgb, masks = rgb[::-1], masks[:, ::-1, :]
    if cfg.get('rotate90', True):
        k = random.randrange(4)
        rgb, masks = np.rot90(rgb, k, axes=(0, 1)), np.rot90(masks, k, axes=(1, 2))
    rgb = rgb.astype(np.float32)
    brightness, contrast, saturation = [float(cfg.get(k, default)) for k, default in
                                       [('brightness', .15), ('contrast', .15), ('saturation', .1)]]
    if min(brightness, contrast, saturation) < 0:
        raise ValueError('Photometric augmentation magnitudes must be nonnegative.')
    rgb *= random.uniform(max(0., 1. - brightness), 1. + brightness)
    mean = rgb.mean(axis=(0, 1), keepdims=True)
    rgb = (rgb - mean) * random.uniform(max(0., 1. - contrast), 1. + contrast) + mean
    gray = (rgb * np.array([.299, .587, .114], dtype=np.float32)).sum(axis=2, keepdims=True)
    rgb = gray + (rgb - gray) * random.uniform(max(0., 1. - saturation), 1. + saturation)
    return np.clip(rgb, 0, 255).astype(np.uint8), masks


def _target_from_masks(masks: np.ndarray, image_id: int) -> dict[str, torch.Tensor]:
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    for i, mask in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError('Empty instance survived target generation.')
        boxes[i] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return {'boxes': torch.from_numpy(boxes), 'labels': torch.ones(len(masks), dtype=torch.int64),
            'masks': torch.from_numpy(np.ascontiguousarray(masks, dtype=np.uint8)),
            'image_id': torch.tensor([image_id], dtype=torch.int64),
            'area': torch.from_numpy(masks.sum(axis=(1, 2), dtype=np.int64).astype(np.float32)),
            'iscrowd': torch.zeros(len(masks), dtype=torch.int64)}


class CystDataset(Dataset):
    def __init__(self, root: str | Path, split: str, training: bool = False, cfg: dict | None = None):
        self.root = Path(root).expanduser().resolve()
        self.split = 'valid' if split == 'val' else split
        self.training = bool(training)
        if self.training and self.split != 'train':
            raise ValueError('Training augmentation is allowed only on the train split.')
        self.cfg = dict(cfg or {})
        self.metadata = _read_yaml(self.root)
        self.image_dir, self.label_dir = _split_paths(self.root, self.split, self.metadata)
        images = _image_paths(self.image_dir)
        if not images:
            raise ValueError(f'No supported images in {self.image_dir}')
        stems = [p.stem for p in images]
        duplicates = [s for s, n in Counter(stems).items() if n > 1]
        if duplicates:
            raise ValueError(f'Ambiguous image stems in {self.image_dir}: {duplicates[:5]}')
        self.records: list[dict] = []
        self._polygons: list[list[np.ndarray]] = []  # small polygon cache; no dense mask caching
        for image_id, image_path in enumerate(images, 1):
            label_path = self.label_dir / f'{image_path.stem}.txt'
            polygons = _read_polygons(label_path)
            with Image.open(image_path) as img:
                width, height = img.size
            self.records.append({'image_id': image_id, 'file_name': image_path.name,
                                 'image_path': str(image_path), 'label_path': str(label_path),
                                 'width': width, 'height': height})
            self._polygons.append(polygons)
        stem_set = set(stems)
        orphan_labels = sorted(p.name for p in self.label_dir.glob('*.txt') if p.stem not in stem_set)
        if orphan_labels:
            raise ValueError(f'Orphan label files without images in {self.label_dir}: {orphan_labels[:5]}')
        self._fingerprint_cache: str | None = None

    def __len__(self) -> int:
        return len(self.records)

    @property
    def fingerprint(self) -> str:
        """Hash bytes lazily once; reconstruct the dataset if source files change."""
        if self._fingerprint_cache is None:
            self._fingerprint_cache = _fingerprint(self.records, self.split)
        return self._fingerprint_cache

    def read_raw(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        record = self.records[index]
        with Image.open(record['image_path']) as img:
            rgb = np.asarray(img.convert('RGB'), dtype=np.uint8).copy()
        return rgb, _rasterize(self._polygons[index], record['height'], record['width'])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rgb, masks = self.read_raw(index)
        if self.training:
            rgb, masks = _safe_crop(rgb, masks, self.cfg)
            rgb, masks = _augment(rgb, masks, self.cfg)
        image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255.)
        return image, _target_from_masks(masks, self.records[index]['image_id'])

    def to_coco(self) -> dict:
        from pycocotools import mask as mask_utils
        images, annotations = [], []
        next_id = 1
        for index, record in enumerate(self.records):
            images.append({k: record[k] for k in ('file_name', 'width', 'height')})
            images[-1]['id'] = record['image_id']
            masks = _rasterize(self._polygons[index], record['height'], record['width'])
            for mask in masks:
                rle = mask_utils.encode(np.asfortranarray(mask))
                area = float(mask_utils.area(rle))
                bbox = mask_utils.toBbox(rle).astype(float).tolist()
                rle = {'size': list(rle['size']), 'counts': rle['counts'].decode('ascii')}
                annotations.append({'id': next_id, 'image_id': record['image_id'], 'category_id': 1,
                                    'segmentation': rle, 'area': area, 'bbox': bbox, 'iscrowd': 0})
                next_id += 1
        return {'info': {'description': 'CCN mask benchmark', 'version': '1.0'}, 'licenses': [],
                'images': images, 'annotations': annotations,
                'categories': [{'id': 1, 'name': 'CCN', 'supercategory': 'cyst'}],
                'metadata': {'dataset_fingerprint': self.fingerprint, 'split': self.split,
                             'rasterizer': RASTERIZER, 'annotation_policy': 'all class-0 GT; no confidence/focus exclusion'}}


def collate_fn(batch):
    return tuple(zip(*batch))


def audit_dataset(root: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Read-only inspection; record missing/malformed labels and split overlap."""
    root, out_dir = Path(root).expanduser().resolve(), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {'root': str(root), 'rasterizer': RASTERIZER, 'splits': {}, 'errors': [],
                              'warnings': [], 'duplicate_images_cross_splits': [],
                              'possible_source_overlap_cross_splits': []}
    hashes, source_names = defaultdict(list), defaultdict(list)
    try:
        metadata = _read_yaml(root)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        metadata = {}
        report['errors'].append(str(exc))
    for split in SPLITS:
        try:
            image_dir, label_dir = _split_paths(root, split, metadata)
        except (ValueError, FileNotFoundError) as exc:
            report['errors'].append(str(exc))
            continue
        images = _image_paths(image_dir)
        stats: dict[str, Any] = {'n_images': len(images), 'n_annotations': 0, 'n_empty_labels': 0,
                                 'missing_labels': [], 'orphan_labels': [], 'invalid_files': [],
                                 'image_sizes': {}, 'duplicate_stems': []}
        sizes = Counter()
        stems = [p.stem for p in images]
        stem_set = set(stems)
        stats['duplicate_stems'] = [k for k, n in Counter(stems).items() if n > 1]
        stats['orphan_labels'] = sorted(p.name for p in label_dir.glob('*.txt') if p.stem not in stem_set)
        if not images:
            report['errors'].append(f'{split}: no supported image files')
        if stats['duplicate_stems']:
            report['errors'].append(f"{split}: ambiguous image stems {stats['duplicate_stems']}")
        if stats['orphan_labels']:
            report['errors'].append(f"{split}: {len(stats['orphan_labels'])} orphan label files")
        records = []
        for image_id, path in enumerate(images, 1):
            label_path = label_dir / f'{path.stem}.txt'
            try:
                with Image.open(path) as img:
                    img.load()
                    width, height = img.size
                sizes[f'{width}x{height}'] += 1
                item = {'split': split, 'file_name': path.name}
                hashes[_sha256_file(path)].append(item)
                source_names[re.sub(r'\.rf\.[^.]+$', '', path.stem)].append(item)
                if not label_path.exists():
                    stats['missing_labels'].append(label_path.name)
                    raise FileNotFoundError(f'Missing label file: {label_path}')
                polygons = _read_polygons(label_path)
                masks = _rasterize(polygons, height, width)
                stats['n_annotations'] += len(masks)
                stats['n_empty_labels'] += int(len(masks) == 0)
                records.append({'image_id': image_id, 'file_name': path.name, 'image_path': str(path),
                                'label_path': str(label_path), 'width': width, 'height': height})
            except (ValueError, OSError) as exc:
                stats['invalid_files'].append({'file_name': path.name, 'error': str(exc)})
                report['errors'].append(f'{split}: {exc}')
        stats['image_sizes'] = dict(sizes)
        if len(records) == len(images) and images and not stats['duplicate_stems'] and not stats['orphan_labels']:
            stats['dataset_fingerprint'] = _fingerprint(records, split)
        report['splits'][split] = stats
    for digest, items in hashes.items():
        if len({item['split'] for item in items}) > 1:
            report['duplicate_images_cross_splits'].append({'sha256': digest, 'files': items})
    for source, items in source_names.items():
        if len({item['split'] for item in items}) > 1:
            report['possible_source_overlap_cross_splits'].append({'source_stem': source, 'files': items})
    if report['duplicate_images_cross_splits']:
        report['errors'].append('Exact image bytes occur across splits; resolve split leakage before benchmarking.')
    if report['possible_source_overlap_cross_splits']:
        report['warnings'].append('Potential same-source Roboflow filenames occur across splits; review original-image groups.')
    report['warnings'].append('Byte hashes and filenames cannot rule out distinct views/crops of the same specimen across splits.')
    report['ok'] = not report['errors']
    (out_dir / 'dataset_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report
