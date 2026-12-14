"""Step 3: score models on fixed candidates (protocol Step 3; table rows C, C-pre, D, D-pre, D-dino, D', E).

Candidates, refined masks and base scores never change: OOF rows train, the frozen V3 valid pool selects, and the
frozen test pool is scored once at the very end. Only the score is learned:

* residual (D, D-pre, E, E-pre, D-align, D-pre-align): ``s = sigmoid(logit(s_base) + g(x))``. The last layer of g
  starts at zero, so before training ``s == s_base`` and AP equals row A exactly (checked on every run);
* multiplicative (C, C-pre): ``s = s_base * sigmoid(q(x))``, V3's own combination and training loss;
* logistic (D', D-dino): ``s = sigmoid(w . z + b)`` with ``logit(s_base)`` among the standardized features z.

x is the V3 crop (``candidate_box`` + ``extract_patch``: 128 px, 1.5x context) with the refined mask sampled into
it, plus logit(base), log area, coarse-refined IoU and the Lab mean/std inside the refined mask.
Labels use the refined mask: GT IoU >= 0.5 positive, <= 0.1 negative, in between ignored (policy a) or negative
(policy b, row E). Training records follow V3's quality-cache rule (``cyststar_v3.patches._select_quality``, 64
per image). The ``-align`` rows map each fold model's base scores onto the V3 score scale by quantile matching on
the valid images (no labels), because fold models score positives lower than the full-train detector (Step 2).
Selection uses valid AP50 only; within 0.003 the simpler model wins; then the max-F1 threshold on valid.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = 'cyststar_v4.step3.v1'
CROP_CFG = {'patch_size': 128, 'crop_context': 1.5, 'min_crop_side': 24}   # cyststar_v3.config.DEFAULTS geometry
RAW_SCALARS = ('base_score', 'area_refined', 'iou_coarse_refined',
               'lab_L_mean', 'lab_a_mean', 'lab_b_mean', 'lab_L_std', 'lab_a_std', 'lab_b_std')
FEATURES = ('logit_base', 'log_area', 'iou_coarse_refined',
            'lab_L_mean', 'lab_a_mean', 'lab_b_mean', 'lab_L_std', 'lab_a_std', 'lab_b_std')
TRAIN = {'epochs': 20, 'eval_epochs': (1, 5, 10, 15, 20), 'batch_size': 32, 'lr': 3e-4, 'weight_decay': 1e-4,
         'grad_clip': 5., 'backbone_lr_scale': .1, 'hidden': 64, 'amp': True, 'num_workers': 2, 'seed': 42,
         'cap_per_image': 64, 'eval_batch_size': 256}   # V3 quality stage: 20 epochs, batch 32, AdamW 3e-4/1e-4
LOGISTIC_C = (.01, .1, 1.)
POSITIVE_IOU, NEGATIVE_IOU = .5, .1
SELECTION_TOLERANCE, ADOPTION_MARGIN = .003, .01
LOGIT_EPS = 1e-6
RESNET = 'resnet18.a1_in1k'
DINO_MODELS = ('vit_small_patch16_dinov3.lvd1689m', 'vit_small_patch14_dinov2.lvd142m')
DINO_SIZE = 224
VARIANTS = {
    'C':           {'kind': 'multiplicative', 'encoder': 'v3', 'train': 'oof', 'policy': 'a', 'align': False},
    'C-pre':       {'kind': 'multiplicative', 'encoder': 'resnet18', 'train': 'v3cache', 'policy': 'a', 'align': False},
    'D':           {'kind': 'residual', 'encoder': 'v3', 'train': 'oof', 'policy': 'a', 'align': False},
    'D-pre':       {'kind': 'residual', 'encoder': 'resnet18', 'train': 'oof', 'policy': 'a', 'align': False},
    'E':           {'kind': 'residual', 'encoder': 'v3', 'train': 'oof', 'policy': 'b', 'align': False},
    'E-pre':       {'kind': 'residual', 'encoder': 'resnet18', 'train': 'oof', 'policy': 'b', 'align': False},
    'D-align':     {'kind': 'residual', 'encoder': 'v3', 'train': 'oof', 'policy': 'a', 'align': True},
    'D-pre-align': {'kind': 'residual', 'encoder': 'resnet18', 'train': 'oof', 'policy': 'a', 'align': True},
    "D'":          {'kind': 'logistic', 'features': 'handcrafted', 'train': 'oof', 'policy': 'a', 'align': False},
    'D-dino':      {'kind': 'logistic', 'features': 'dino', 'train': 'oof', 'policy': 'a', 'align': False},
}
FIXED_ROWS = ('A', 'B')
# Simpler first (tie-break within SELECTION_TOLERANCE): no model < linear < ~20k-parameter V3-size heads
# < ResNet18 (11M) < frozen ViT-S (21M) + linear.
COMPLEXITY = {'A': 0, "D'": 1, 'B': 2, 'C': 2, 'D': 2, 'E': 2, 'D-align': 2,
              'C-pre': 3, 'D-pre': 3, 'E-pre': 3, 'D-pre-align': 3, 'D-dino': 4}
SLIM_KEYS = ('fold', 'seed', 'image_id', 'file_name', 'candidate_id', 'base_score', 'center', 'rays', 'refined_rle',
             'refinement_box', 'area_refined', 'iou_coarse_refined', 'gt_iou_coarse', 'gt_iou_refined',
             'v3_score_refined_verified')
IMAGE_MEAN, IMAGE_STD = (.485, .456, .406), (.229, .224, .225)


# ----------------------------------------------------------------------------------------------- small helpers
def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(_plain(value), indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def logit(p):
    p = np.clip(np.asarray(p, np.float64), LOGIT_EPS, 1 - LOGIT_EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    z = np.asarray(z, np.float64)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1. / (1. + np.exp(-z[positive]))
    e = np.exp(z[~positive])
    out[~positive] = e / (1. + e)
    return out


def label_from_iou(iou, policy='a'):
    """Refined-mask label: >= 0.5 positive; <= 0.1 negative; in between ignored (a) or negative (b)."""
    if iou >= POSITIVE_IOU:
        return 1
    if policy == 'b' or iou <= NEGATIVE_IOU:
        return 0
    return -1


def _candidate_index(row):
    return int(str(row['candidate_id']).rsplit(':', 1)[-1])


def slim(row):
    return {key: row[key] for key in SLIM_KEYS if key in row}


# ------------------------------------------------------------------------------------- training-record selection
def select_training(rows, policy='a', cap=TRAIN['cap_per_image'], seed=TRAIN['seed']):
    """Indices of ``rows`` V3's quality-cache rule keeps (cyststar_v3.patches._select_quality) and their labels.

    Policy a uses V3's labels in both geometries to decide what is informative/positive and supervises with the
    refined label (-1 = ignored), exactly like V3's refined quality head. Policy b labels by the refined mask only
    with GT IoU 0.1-0.5 counted as negative (row E).
    """
    from cyststar_v3.patches import _select_quality
    rng = np.random.default_rng(int(seed))
    by_image = defaultdict(list)
    for index, row in enumerate(rows):
        by_image[int(row['image_id'])].append(index)
    chosen, labels = [], []
    for image_id in sorted(by_image):
        indices = sorted(by_image[image_id], key=lambda i: _candidate_index(rows[i]))
        if policy == 'a':
            entries = [{'label_coarse': label_from_iou(rows[i]['gt_iou_coarse']),
                        'label_refined': label_from_iou(rows[i]['gt_iou_refined'])} for i in indices]
        elif policy == 'b':
            entries = [dict.fromkeys(('label_coarse', 'label_refined'), label_from_iou(rows[i]['gt_iou_refined'], 'b'))
                       for i in indices]
        else:
            raise ValueError(f'unknown label policy {policy!r}')
        for position in _select_quality(entries, int(cap), rng):
            chosen.append(indices[position])
            labels.append(entries[position]['label_refined'])
    return np.asarray(chosen, dtype=np.int64), np.asarray(labels, dtype=np.int64)


# ----------------------------------------------------------------------------------------------------- crops
_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])
_D65_WHITE = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(rgb):
    """CIE Lab (D65) of sRGB uint8 pixels, shape (N, 3)."""
    c = np.asarray(rgb, np.float64).reshape(-1, 3) / 255.
    linear = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    xyz = linear @ _SRGB_TO_XYZ.T / _D65_WHITE
    delta = 6. / 29.
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4. / 29.)
    return np.stack([116. * f[:, 1] - 16., 500. * (f[:, 0] - f[:, 1]), 200. * (f[:, 1] - f[:, 2])], axis=1)


def _read_rgb(record):
    from PIL import Image
    with Image.open(record['image_path']) as image:
        return np.asarray(image.convert('RGB'), dtype=np.uint8).copy()   # same decoding as CystDataset.read_raw


class CropStore:
    """Memory-mapped crops of a list of candidates, in that list's order (built once, reused by digest)."""
    LAYOUT = {'rgb': (np.uint8, (3,)), 'refined': (np.uint8, ()), 'valid': (np.uint8, ()), 'center': (np.float16, ())}

    def __init__(self, directory):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory / 'meta.json').read_text(encoding='utf-8'))
        if self.meta.get('schema') != SCHEMA or not self.meta.get('complete'):
            raise ValueError(f'incomplete crop store {self.directory}')
        self.size = int(self.meta['patch_size'])
        self.scalars = np.load(self.directory / 'scalars.npy')
        self.labels = np.load(self.directory / 'labels.npy') if (self.directory / 'labels.npy').exists() else None
        self._arrays = None

    def __len__(self):
        return int(self.meta['n'])

    def arrays(self):
        if self._arrays is None:
            self._arrays = {key: np.load(self.directory / f'{key}.npy', mmap_mode='r') for key in self.LAYOUT}
        return self._arrays

    def sample(self, index):
        arrays = self.arrays()
        return {'rgb': np.array(arrays['rgb'][index]), 'refined': np.array(arrays['refined'][index]),
                'valid': np.array(arrays['valid'][index]), 'center': np.array(arrays['center'][index], np.float32)}


def _open_store(directory, n, size):
    directory.mkdir(parents=True, exist_ok=True)
    return {key: np.lib.format.open_memmap(directory / f'{key}.npy', mode='w+', dtype=dtype, shape=(n, size, size, *tail))
            for key, (dtype, tail) in CropStore.LAYOUT.items()}


def _finish_store(directory, arrays, scalars, meta, labels=None):
    for array in arrays.values():
        array.flush()
    arrays.clear()                                   # drop the writable maps (Windows keeps open files locked)
    np.save(directory / 'scalars.npy', scalars)
    if labels is not None:
        np.save(directory / 'labels.npy', labels)
    _write_json(directory / 'meta.json', {**meta, 'schema': SCHEMA, 'complete': True})
    return CropStore(directory)


def _store_is(directory, digest):
    path = Path(directory) / 'meta.json'
    if not path.is_file():
        return False
    meta = json.loads(path.read_text(encoding='utf-8'))
    return meta.get('schema') == SCHEMA and meta.get('complete') is True and meta.get('digest') == digest


def build_crop_store(rows, ds, directory, crop_cfg=None, label=''):
    """Crops, refined-mask samples and scalar features for ``rows`` from the images of dataset ``ds``.

    The crop box is recomputed with V3's ``candidate_box`` and must equal the ``refinement_box`` V3 used for the
    same candidate, so the crop is exactly what V3's refiner and verifier saw.
    """
    from cyststar_v3.geometry import candidate_box, extract_patch, sample_mask
    from cyststar_v3.predict import decode_rle
    crop_cfg = dict(CROP_CFG, **(crop_cfg or {}))
    directory = Path(directory)
    keys = [f"{row['fold']}|{row['candidate_id']}" for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('crop store rows must be unique (fold, candidate_id)')
    digest = _digest({'keys': keys, 'crop_cfg': crop_cfg, 'dataset': ds.fingerprint, 'schema': SCHEMA})
    if _store_is(directory, digest):
        return CropStore(directory)
    size = int(crop_cfg['patch_size'])
    arrays = _open_store(directory, len(rows), size)
    scalars = np.zeros((len(rows), len(RAW_SCALARS)), np.float32)
    record_of = {int(record['image_id']): record for record in ds.records}
    by_image = defaultdict(list)
    for position, row in enumerate(rows):
        by_image[int(row['image_id'])].append(position)
    started = time.monotonic()
    for image_id in sorted(by_image):
        record = record_of[image_id]
        rgb = _read_rgb(record)
        shape = rgb.shape[:2]
        empty = np.zeros(shape, np.uint8)
        for position in by_image[image_id]:
            row = rows[position]
            if row.get('file_name') not in (None, record['file_name']):
                raise ValueError(f"{row['candidate_id']}: row file {row['file_name']} is not image {record['file_name']}")
            box = candidate_box(row['center'], row['rays'], shape, crop_cfg)
            if row.get('refinement_box') is not None and not np.allclose(box, row['refinement_box'], atol=1e-3):
                raise ValueError(f"{row['candidate_id']}: crop box differs from the box V3 refined in")
            patch = extract_patch(rgb, empty, row['center'], box, crop_cfg)
            native = decode_rle(row['refined_rle'], shape)
            pixels = rgb[native > 0]
            lab = rgb_to_lab(pixels) if len(pixels) else np.zeros((1, 3))
            arrays['rgb'][position] = patch['rgb']
            arrays['refined'][position] = sample_mask(native, box, size)
            arrays['valid'][position] = patch['valid'] > .5
            arrays['center'][position] = patch['center'].astype(np.float16)
            scalars[position] = [row['base_score'], row['area_refined'], row['iou_coarse_refined'],
                                 *lab.mean(axis=0), *lab.std(axis=0)]
    meta = {'n': len(rows), 'digest': digest, 'patch_size': size, 'crop_cfg': crop_cfg, 'label': label,
            'dataset_fingerprint': ds.fingerprint, 'n_images': len(by_image),
            'build_seconds': round(time.monotonic() - started, 1)}
    return _finish_store(directory, arrays, scalars, meta)


def build_v3_cache_store(v3_run_dir, directory, workers=8):
    """The exact patches the V3 quality heads were trained on (``cache_quality``; in-sample, for row C-pre)."""
    source = Path(v3_run_dir) / 'cache_quality'
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    records = manifest['records']
    digest = _digest({'records': [(r['file'], r.get('sha256')) for r in records], 'schema': SCHEMA})
    if _store_is(directory, digest):
        return CropStore(directory)

    def read(record):
        data = (source / record['file']).read_bytes()
        if record.get('sha256') and hashlib.sha256(data).hexdigest() != record['sha256']:
            raise ValueError(f"V3 quality patch {record['file']} does not match its manifest SHA256")
        with np.load(io.BytesIO(data), allow_pickle=False) as stored:
            return {key: stored[key] for key in ('rgb', 'refined', 'valid', 'center', 'labels_refined')}

    directory = Path(directory)
    first = read(records[0])
    size = int(first['rgb'].shape[0])
    arrays = _open_store(directory, len(records), size)
    scalars = np.zeros((len(records), len(RAW_SCALARS)), np.float32)
    labels = np.zeros(len(records), np.int64)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for position, (record, patch) in enumerate(zip(records, pool.map(read, records))):
            arrays['rgb'][position] = patch['rgb']
            arrays['refined'][position] = np.asarray(patch['refined']) > .5
            arrays['valid'][position] = np.asarray(patch['valid']) > .5
            arrays['center'][position] = np.asarray(patch['center'], np.float16)
            labels[position] = int(patch['labels_refined'])
            scalars[position, 0] = float(record['base_score'])
    meta = {'n': len(records), 'digest': digest, 'patch_size': size, 'label': 'v3_quality_cache',
            'source': str(source), 'build_seconds': round(time.monotonic() - started, 1)}
    return _finish_store(directory, arrays, scalars, meta, labels)


# ------------------------------------------------------------------------------------------ scalar features
def scalar_features(raw, base_scores):
    """FEATURES from stored RAW_SCALARS, with the (possibly aligned) base score supplied separately."""
    raw = np.asarray(raw, np.float64)
    out = np.empty((len(raw), len(FEATURES)), np.float64)
    out[:, 0] = logit(base_scores)
    out[:, 1] = np.log1p(np.maximum(raw[:, 1], 0.))
    out[:, 2:] = raw[:, 2:]
    return out


def standardizer(features):
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    return mean, np.where(std > 1e-8, std, 1.)


# ----------------------------------------------------------------------------- score-scale alignment (fold -> V3)
def fit_alignment(fold_scores, reference_scores, n_knots=1001):
    """Quantile maps from each fold model's valid-image score distribution to the V3 one (same images, no labels)."""
    q = np.linspace(0., 1., int(n_knots))
    return {'quantiles': q.tolist(), 'reference': np.quantile(np.asarray(reference_scores, np.float64), q).tolist(),
            'folds': {str(k): np.quantile(np.asarray(v, np.float64), q).tolist() for k, v in fold_scores.items()},
            'n_reference': len(reference_scores), 'n_fold': {str(k): len(v) for k, v in fold_scores.items()}}


def align_scores(scores, folds, alignment):
    """Monotone per-fold map onto the V3 scale; within a fold the ranking is unchanged."""
    scores = np.asarray(scores, np.float64)
    out = np.empty_like(scores)
    reference = np.asarray(alignment['reference'], np.float64)
    folds = np.asarray([str(f) for f in folds])
    for fold in np.unique(folds):
        source = np.asarray(alignment['folds'][fold], np.float64)
        keep = np.concatenate([[True], np.diff(source) > 0])          # np.interp needs increasing knots
        chosen = folds == fold
        out[chosen] = np.interp(scores[chosen], source[keep], reference[keep])
    return np.clip(out, LOGIT_EPS, 1 - LOGIT_EPS)


def fold_base_scores(ds, base_path, device='cuda'):
    """Base scores of every candidate one fold detector proposes on ``ds`` (valid images; labels unused)."""
    from cyststar_v3.engine import _load_base
    from cyststar_v3.predict import collect_candidates
    base, base_cfg, _ = _load_base(base_path, torch.device(device))
    scores = []
    for index, record in enumerate(ds.records):
        candidates = collect_candidates(base, _read_rgb(record), base_cfg, image_id=int(record['image_id']))
        scores.extend(float(c['base_score']) for c in candidates)
    del base
    return scores


# ------------------------------------------------------------------------------------------------- models
def model_input(batch, channels, device):
    """V3 verifier input (6 ch: colour*valid, mask*valid, centre*valid, valid) or RGB + mask (4 ch)."""
    rgb = batch['rgb'].to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.)
    valid = batch['valid'].to(device, non_blocking=True).float().unsqueeze(1)
    mask = batch['refined'].to(device, non_blocking=True).float().unsqueeze(1) * valid
    mean = torch.tensor(IMAGE_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGE_STD, device=device).view(1, 3, 1, 1)
    color = (rgb - mean) / std * valid
    if channels == 6:
        center = batch['center'].to(device, non_blocking=True).float().unsqueeze(1) * valid
        return torch.cat([color, mask, center, valid], 1)
    if channels == 4:
        return torch.cat([color, mask], 1)
    raise ValueError(channels)


class V3Pooled(nn.Module):
    """LocalMaskVerifier's encoder and valid/mask/ring pooling (96 features at width 16), without its score MLP."""
    channels = 6

    def __init__(self, width=16):
        super().__init__()
        from cyststar_v3.model import LocalMaskVerifier
        self.encoder = LocalMaskVerifier(width).encoder
        self.out_dim = width * 6

    def forward(self, x):
        features = self.encoder(x)
        mask, valid = x[:, 3:4].clamp(0, 1), x[:, 5:6].clamp(0, 1)
        ring = (F.max_pool2d(mask, 5, stride=1, padding=2) - mask).clamp_min(0) * valid
        weights = [F.adaptive_avg_pool2d(w, features.shape[-2:]) for w in (valid, mask * valid, ring)]
        return torch.cat([(features * w).sum((2, 3)) / w.sum((2, 3)).clamp_min(1e-6) for w in weights], 1)


class ResNetEncoder(nn.Module):
    """timm ResNet18 (ImageNet); conv1 takes RGB + mask with the RGB weights kept and the mask weights at zero."""
    channels = 4

    def __init__(self, name=RESNET, pretrained=True):
        super().__init__()
        import timm
        net = timm.create_model(name, pretrained=pretrained, num_classes=0)
        old = net.conv1
        conv = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, :3].copy_(old.weight)
            if old.bias is not None:
                conv.bias.copy_(old.bias)
        net.conv1 = conv
        self.net, self.out_dim, self.name, self.pretrained = net, net.num_features, name, bool(pretrained)

    def forward(self, x):
        return self.net(x)


class ResidualScorer(nn.Module):
    """g(x): encoder features + standardized scalars -> MLP; the last layer is zero so g = 0 before training."""

    def __init__(self, encoder, n_scalars=len(FEATURES), hidden=TRAIN['hidden']):
        super().__init__()
        self.encoder, self.channels = encoder, encoder.channels
        self.head = nn.Sequential(nn.Linear(encoder.out_dim + n_scalars, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, scalars):
        return self.head(torch.cat([self.encoder(x), scalars], 1)).squeeze(1)


class V3Verifier(nn.Module):
    """Row C: cyststar_v3.model.LocalMaskVerifier unchanged (quality logit q)."""
    channels = 6

    def __init__(self, width=16):
        super().__init__()
        from cyststar_v3.model import LocalMaskVerifier
        self.verifier = LocalMaskVerifier(width)

    def forward(self, x, scalars=None):
        return self.verifier(x)


class PretrainedVerifier(nn.Module):
    """Row C-pre: ResNet18 encoder + MLP quality logit q, combined like V3 (s = base * sigmoid(q))."""

    def __init__(self, encoder, hidden=TRAIN['hidden']):
        super().__init__()
        self.encoder, self.channels = encoder, encoder.channels
        self.head = nn.Sequential(nn.Linear(encoder.out_dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x, scalars=None):
        return self.head(self.encoder(x)).squeeze(1)


def build_model(spec, pretrained=True):
    if spec['kind'] == 'residual':
        encoder = V3Pooled() if spec['encoder'] == 'v3' else ResNetEncoder(pretrained=pretrained)
        return ResidualScorer(encoder)
    if spec['kind'] == 'multiplicative':
        return V3Verifier() if spec['encoder'] == 'v3' else PretrainedVerifier(ResNetEncoder(pretrained=pretrained))
    raise ValueError(f"{spec['kind']} is not a neural variant")


def combine(kind, base_scores, outputs):
    """Final score in float64 (residual: exactly the base score while the output is zero)."""
    base = np.asarray(base_scores, np.float64)
    outputs = np.asarray(outputs, np.float64)
    if kind == 'residual':
        return sigmoid(logit(base) + outputs)
    if kind == 'multiplicative':
        return base * sigmoid(outputs)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------- data loading
class CropDataset(torch.utils.data.Dataset):
    def __init__(self, store_dir, positions, labels=None, scalars=None, base_logits=None, augment=False):
        self.store_dir = Path(store_dir)
        self.positions = np.asarray(positions, np.int64)
        n = len(self.positions)
        self.labels = np.full(n, -1, np.int64) if labels is None else np.asarray(labels, np.int64)
        self.scalars = np.zeros((n, len(FEATURES)), np.float32) if scalars is None else np.asarray(scalars, np.float32)
        self.base_logits = np.zeros(n, np.float32) if base_logits is None else np.asarray(base_logits, np.float32)
        self.augment = bool(augment)
        self._store = None

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, item):
        if self._store is None:                      # opened lazily in each DataLoader worker
            self._store = CropStore(self.store_dir)
        sample = self._store.sample(int(self.positions[item]))
        if self.augment:                             # V3 quality-stage augmentation: flips, rot90, +-10% light
            from cyststar_v3.patches import _augment_patch
            sample = _augment_patch(sample)
        out = {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in sample.items()}
        out.update(scalars=torch.from_numpy(self.scalars[item]), base_logit=torch.tensor(self.base_logits[item]),
                   label=torch.tensor(self.labels[item]), item=torch.tensor(item))
        return out


def _loader(dataset, batch_size, shuffle, num_workers, seed=0):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                       pin_memory=torch.cuda.is_available(), generator=generator,
                                       persistent_workers=False)


@torch.no_grad()
def model_outputs(model, store_dir, positions, scalars, device, batch_size=TRAIN['eval_batch_size'], num_workers=0):
    """Raw network outputs (g or q) for ``positions`` of a crop store, plus seconds spent."""
    model.eval()
    dataset = CropDataset(store_dir, positions, scalars=scalars)
    out = np.zeros(len(dataset), np.float64)
    started = time.monotonic()
    amp = device.type == 'cuda'
    for batch in _loader(dataset, batch_size, False, num_workers):
        x = model_input(batch, model.channels, device)
        with torch.autocast(device_type=device.type, enabled=amp):
            values = model(x, batch['scalars'].to(device, non_blocking=True))
        out[batch['item'].numpy()] = values.float().cpu().numpy()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return out, time.monotonic() - started


# ------------------------------------------------------------------------------------------------ evaluation
def pool_detections(rows, scores):
    return [{'image_id': int(row['image_id']), 'category_id': 1, 'segmentation': row['refined_rle'],
             'score': float(score)} for row, score in zip(rows, scores)]


def ap50(truth, rows, scores, score_config):
    from .v3_reference import evaluate_detections
    return evaluate_detections(truth, pool_detections(rows, scores), score_config, .5)['mask_AP50']


def operating_breakdown(truth, rows, scores, threshold, recalls=(.7, .8)):
    """FP composition at the operating threshold (background / localization / duplicate, by refined-mask GT IoU),
    background FPs scoring >= 0.9, and FP per image at fixed recalls (score-greedy one-to-one match at IoU 0.5)."""
    from cyststar_v2.metrics import _cache_matches, _prepare
    detections = pool_detections(rows, scores)
    dataset, normalized, _ = _prepare(truth, detections)
    cache = _cache_matches(dataset, normalized)
    by_image = defaultdict(list)
    for row, detection in zip(rows, normalized):
        by_image[int(detection['image_id'])].append((row, float(detection['score'])))
    counts, points = Counter(), []
    for item in cache:
        ordered = sorted(by_image.get(int(item['image_id']), []), key=lambda pair: -pair[1])   # = _cache_matches order
        if len(ordered) != len(item['scores']):
            raise ValueError('prediction bookkeeping disagrees with the evaluator')
        for (row, score), tp, ignored in zip(ordered, item['tp'], item['ignored']):
            if ignored:
                continue
            points.append((score, bool(tp)))
            if score >= threshold and not tp:
                iou = float(row['gt_iou_refined'])
                kind = 'duplicate' if iou >= POSITIVE_IOU else 'localization' if iou >= NEGATIVE_IOU else 'background'
                counts[f'fp_{kind}'] += 1
                if kind == 'background' and score >= .9:
                    counts['fp_background_score_ge_0.9'] += 1
    n_gt, n_images = sum(item['n_gt'] for item in cache), len(cache)
    points.sort(key=lambda point: -point[0])
    fp_at, tp_total, fp_total = {}, 0, 0
    for score, tp in points:
        tp_total, fp_total = tp_total + tp, fp_total + (not tp)
        for recall in recalls:
            if recall not in fp_at and n_gt and tp_total / n_gt >= recall:
                fp_at[recall] = fp_total / n_images
    result = {key: int(counts.get(key, 0)) for key in ('fp_background', 'fp_localization', 'fp_duplicate',
                                                        'fp_background_score_ge_0.9')}
    result.update({f'fp_per_image_at_recall_{r:g}': fp_at.get(r) for r in recalls})
    return result


def threshold_candidates(scores):
    """The V3 notebook's operating-threshold candidates: 0, 1 and up to 501 score quantiles."""
    scores = np.asarray(scores, np.float64)
    if not len(scores):
        return [0., 1.]
    return np.unique(np.r_[0., 1., np.quantile(scores, np.linspace(0, 1, min(501, len(scores))))])


def evaluate_row(truth, rows, scores, score_config, threshold=None):
    """AP (threshold-free), the max-F1 operating threshold chosen like V3 (or a frozen one), P/R/F1/MAE, FP breakdown."""
    from cyststar_v2.metrics import select_threshold
    from .v3_reference import evaluate_detections
    detections = pool_detections(rows, scores)
    source = 'frozen_from_valid'
    if threshold is None:
        threshold, _ = select_threshold(truth, detections, thresholds=threshold_candidates(scores))
        source = 'max_F1_on_this_split (V3 candidate rule)'
    summary = evaluate_detections(truth, detections, score_config, threshold)
    summary.pop('protocol', None)
    summary.update(operating_breakdown(truth, rows, scores, threshold), threshold_source=source)
    return summary


# ------------------------------------------------------------------------------------------------ training
def _cosine(epochs):
    return lambda e: .01 + .99 * (1 + math.cos(math.pi * min(e, epochs) / epochs)) / 2   # V3 _fit_stage schedule


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_neural(name, spec, train_set, valid, out_dir, device, cfg=None, pretrained=True, log=print):
    """Train one neural row; select the epoch by valid AP50 (V3 cadence); return its result dict.

    ``train_set``: dict(store_dir, positions, labels, scalars, base_logits). ``valid``: dict(store_dir, positions,
    scalars, base_scores, rows, truth, score_config, a_ap50).
    """
    from cyststar_v3.losses import quality_loss
    cfg = {**TRAIN, **(cfg or {})}
    device = torch.device(device)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(int(cfg['seed']))
    model = build_model(spec, pretrained=pretrained).to(device)
    encoder_params = list(model.encoder.parameters()) if hasattr(model, 'encoder') else []
    encoder_ids = {id(p) for p in encoder_params}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    backbone_scale = cfg['backbone_lr_scale'] if spec.get('encoder') == 'resnet18' else 1.
    groups = [{'params': head_params, 'lr': cfg['lr']}]
    if encoder_params:
        groups.append({'params': encoder_params, 'lr': cfg['lr'] * backbone_scale})
    optimizer = torch.optim.AdamW(groups, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _cosine(cfg['epochs']))
    use_amp = bool(cfg['amp']) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    dataset = CropDataset(train_set['store_dir'], train_set['positions'], train_set['labels'], train_set.get('scalars'),
                          train_set.get('base_logits'), augment=True)

    def valid_scores():
        outputs, seconds = model_outputs(model, valid['store_dir'], valid['positions'], valid.get('scalars'), device,
                                         cfg['eval_batch_size'])
        return combine(spec['kind'], valid['base_scores'], outputs), seconds

    history, best = [], {'ap50': -1., 'epoch': None}
    if spec['kind'] == 'residual':                  # g starts at zero: the untrained model must reproduce row A
        scores, _ = valid_scores()
        initial = ap50(valid['truth'], valid['rows'], scores, valid['score_config'])
        if valid.get('a_ap50') is not None and abs(initial - valid['a_ap50']) > 1e-12:
            raise AssertionError(f'{name}: untrained residual model gives valid AP50 {initial}, row A {valid["a_ap50"]}')
        history.append({'epoch': 0, 'valid_AP50': initial})
    for epoch in range(1, int(cfg['epochs']) + 1):
        model.train()
        started, total, seen, positives = time.monotonic(), 0., 0, 0
        for batch in _loader(dataset, cfg['batch_size'], True, cfg['num_workers'], seed=int(cfg['seed']) * 1000 + epoch):
            x = model_input(batch, model.channels, device)
            labels = batch['label'].to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                output = model(x, batch['scalars'].to(device, non_blocking=True))
            with torch.autocast(device_type=device.type, enabled=False):
                if spec['kind'] == 'residual':
                    keep = labels >= 0
                    if not bool(keep.any()):
                        continue
                    final = batch['base_logit'].to(device).float() + output.float()
                    loss = F.binary_cross_entropy_with_logits(final[keep], labels[keep].float())
                else:                               # V3 quality_loss: class-balanced BCE on q, -1 ignored
                    if not bool((labels >= 0).any()):
                        continue
                    loss = quality_loss(output.float(), labels.float())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
            n = int((labels >= 0).sum())
            total, seen, positives = total + loss.item() * n, seen + n, positives + int((labels == 1).sum())
        scheduler.step()
        row = {'epoch': epoch, 'loss': total / max(seen, 1), 'supervised': seen, 'positives': positives,
               'train_seconds': round(time.monotonic() - started, 2)}
        if epoch in cfg['eval_epochs'] or epoch == cfg['epochs']:
            scores, seconds = valid_scores()
            row['valid_AP50'] = ap50(valid['truth'], valid['rows'], scores, valid['score_config'])
            row['valid_score_seconds'] = round(seconds, 2)
            if row['valid_AP50'] > best['ap50']:
                best = {'ap50': row['valid_AP50'], 'epoch': epoch}
                torch.save({'schema': SCHEMA, 'name': name, 'spec': spec, 'epoch': epoch, 'valid_AP50': row['valid_AP50'],
                            'state_dict': model.state_dict(), 'scalar_mean': train_set.get('scalar_mean'),
                            'scalar_std': train_set.get('scalar_std'), 'cfg': _plain(cfg),
                            'resnet': RESNET if spec.get('encoder') == 'resnet18' else None},
                           out_dir / 'best.pt')
        history.append(row)
        _write_history(out_dir / 'history.csv', history)          # every epoch, for colab_sync status/watch
        log(f"{name} epoch {epoch}: loss {row['loss']:.4f}" + (f", valid AP50 {row['valid_AP50']:.4f}"
                                                               if 'valid_AP50' in row else ''))
    checkpoint = torch.load(out_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    outputs, seconds = model_outputs(model, valid['store_dir'], valid['positions'], valid.get('scalars'), device,
                                     cfg['eval_batch_size'])
    del model, optimizer, checkpoint
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {'best_epoch': best['epoch'], 'valid_outputs': outputs,
            'valid_scores': combine(spec['kind'], valid['base_scores'], outputs),
            'score_seconds_per_image': seconds / max(1, len({int(r['image_id']) for r in valid['rows']})),
            'history': history}


def _write_history(path, history):
    names = list(dict.fromkeys(key for row in history for key in row))
    with open(path, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(history)


# ---------------------------------------------------------------------------------------- logistic rows
def fit_logistic(train_x, train_y, valid_x, choose, grid=LOGISTIC_C):
    """Standardized sklearn logistic regression; C chosen by ``choose(valid_scores)`` (valid AP50), ties -> smaller C."""
    from sklearn.linear_model import LogisticRegression
    mean, std = standardizer(train_x)
    best = None
    for c in sorted(grid):
        model = LogisticRegression(C=c, max_iter=5000)
        model.fit((train_x - mean) / std, train_y)
        z = ((valid_x - mean) / std) @ model.coef_[0] + model.intercept_[0]
        scores = sigmoid(z)
        value = choose(scores)
        if best is None or value > best['valid_AP50'] + 1e-12:
            best = {'C': c, 'valid_AP50': value, 'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]),
                    'mean': mean.tolist(), 'std': std.tolist(), 'valid_scores': scores}
    return best


def logistic_scores(params, x):
    return sigmoid(((np.asarray(x, np.float64) - np.asarray(params['mean'])) / np.asarray(params['std']))
                   @ np.asarray(params['coef']) + params['intercept'])


def load_dino(names=DINO_MODELS, device='cuda', log=print):
    """First loadable frozen DINO backbone (DINOv3 ViT-S/16, else DINOv2 ViT-S/14); records any failures."""
    import timm
    failures = []
    for name in names:
        try:
            model = timm.create_model(name, pretrained=True, num_classes=0, img_size=DINO_SIZE)
        except Exception as error:                   # gated or unreachable weights: fall back, keep the reason
            failures.append({'model': name, 'error': f'{type(error).__name__}: {error}'[:300]})
            log(f'D-dino: {name} unavailable ({type(error).__name__}); trying the next backbone')
            continue
        model.eval().requires_grad_(False).to(device)
        config = timm.data.resolve_model_data_config(model)
        return model, {'model': name, 'mean': list(config['mean']), 'std': list(config['std']),
                       'license': getattr(model.pretrained_cfg, 'get', lambda *_: None)('license'),
                       'failures': failures}
    raise RuntimeError(f'no DINO backbone could be loaded: {failures}')


@torch.no_grad()
def dino_features(model, info, store_dir, positions, device, batch_size=128, num_workers=0):
    """[CLS token, refined-mask-weighted mean of patch tokens] of each crop resized to DINO_SIZE."""
    device = torch.device(device)
    dataset = CropDataset(store_dir, positions)
    mean = torch.tensor(info['mean'], device=device).view(1, 3, 1, 1)
    std = torch.tensor(info['std'], device=device).view(1, 3, 1, 1)
    prefix = int(getattr(model, 'num_prefix_tokens', 1))
    out = None
    for batch in _loader(dataset, batch_size, False, num_workers):
        rgb = batch['rgb'].to(device).permute(0, 3, 1, 2).float().div_(255.)
        valid = batch['valid'].to(device).float().unsqueeze(1)
        mask = batch['refined'].to(device).float().unsqueeze(1) * valid
        x = F.interpolate((rgb - mean) / std * valid, size=(DINO_SIZE, DINO_SIZE), mode='bilinear', align_corners=False,
                          antialias=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            tokens = model.forward_features(x)
        tokens = tokens.float()
        cls, patches = tokens[:, 0], tokens[:, prefix:]
        side = int(round(math.sqrt(patches.shape[1])))
        grid = patches.transpose(1, 2).reshape(len(x), -1, side, side)
        weights = F.adaptive_avg_pool2d(mask, (side, side))
        pooled = (grid * weights).sum((2, 3)) / weights.sum((2, 3)).clamp_min(1e-6)
        features = torch.cat([cls, pooled], 1).cpu().numpy()
        if out is None:
            out = np.zeros((len(dataset), features.shape[1]), np.float32)
        out[batch['item'].numpy()] = features
    return out


# --------------------------------------------------------------------------------------------- orchestration
def load_step3_data(data_dir, run_root, v3_run_dir, seed=42, n_folds=3):
    """OOF rows (training), the frozen V3 valid pool (selection) and the valid GT; test is not read here."""
    from cyststar_v2.data import CystDataset
    from .oof import load_cache
    run_root = Path(run_root)
    oof_rows = []
    for fold in range(int(n_folds)):
        _, rows = load_cache(run_root / 'oof' / f'seed{int(seed)}' / f'fold{fold}' / 'oof_candidates')
        oof_rows += [slim(row) for row in rows]
    manifest, valid_rows = load_cache(run_root / 'fixed_v3' / 'valid')
    train_ds, valid_ds = CystDataset(data_dir, 'train'), CystDataset(data_dir, 'valid')
    deps = manifest['dependencies']
    if valid_ds.fingerprint != deps['dataset_fingerprint']:
        raise ValueError('valid images differ from the ones the fixed V3 pool was built on')
    return {'seed': int(seed), 'n_folds': int(n_folds), 'data_dir': str(data_dir), 'run_root': str(run_root),
            'v3_run_dir': str(v3_run_dir), 'oof_rows': oof_rows, 'valid_rows': [slim(r) for r in valid_rows],
            'train_ds': train_ds, 'valid_ds': valid_ds, 'valid_truth': valid_ds.to_coco(),
            'score_config': deps['score_config'], 'v3_thresholds': deps.get('v3_operating_thresholds')}


def fit_or_load_alignment(data, path, device='cuda', log=print):
    """Per-fold quantile maps (fold detector -> V3 detector) from both models' candidates on the valid images."""
    path = Path(path)
    run_root = Path(data['run_root'])
    from cyststar_v3.engine import sha256_file
    checkpoints = {str(k): run_root / 'oof' / f"seed{data['seed']}" / f'fold{k}' / 'base' / 'base_best.pt'
                   for k in range(data['n_folds'])}
    hashes = {k: sha256_file(p) for k, p in checkpoints.items()}
    if path.is_file():
        stored = json.loads(path.read_text(encoding='utf-8'))
        if stored.get('checkpoint_sha256') == hashes:
            return stored
    fold_scores = {}
    for fold, checkpoint in checkpoints.items():
        log(f'alignment: fold {fold} detector on {len(data["valid_ds"])} valid images')
        fold_scores[fold] = fold_base_scores(data['valid_ds'], checkpoint, device)
    reference = [row['base_score'] for row in data['valid_rows']]
    alignment = {**fit_alignment(fold_scores, reference), 'checkpoint_sha256': hashes,
                 'reference_source': 'fixed V3 valid pool base scores', 'labels_used': False}
    _write_json(path, alignment)
    return alignment


def prepare(data, crop_dir, log=print):
    """Training selections (policies a/b), crop stores for OOF / valid / V3 quality cache."""
    crop_dir = Path(crop_dir)
    rows = data['oof_rows']
    selections = {policy: select_training(rows, policy, TRAIN['cap_per_image'], data['seed']) for policy in ('a', 'b')}
    union = np.unique(np.concatenate([indices for indices, _ in selections.values()]))
    position_of = {int(index): position for position, index in enumerate(union)}
    log(f'crops: OOF {len(union)} (policy a {len(selections["a"][0])}, b {len(selections["b"][0])}), '
        f'valid {len(data["valid_rows"])}')
    oof_store = build_crop_store([rows[i] for i in union], data['train_ds'], crop_dir / 'oof', label='oof')
    valid_store = build_crop_store(data['valid_rows'], data['valid_ds'], crop_dir / 'valid', label='valid')
    v3_store = build_v3_cache_store(data['v3_run_dir'], crop_dir / 'v3cache')
    return {'oof': oof_store, 'valid': valid_store, 'v3cache': v3_store, 'oof_rows_index': union,
            'selections': {policy: (np.asarray([position_of[int(i)] for i in indices]), labels, indices)
                           for policy, (indices, labels) in selections.items()}}


def _training_inputs(data, prepared, spec, alignment):
    """Positions, labels, standardized features and base logits for an OOF-trained row."""
    store = prepared['oof']
    positions, labels, row_indices = prepared['selections'][spec['policy']]
    keep = labels >= 0
    rows = data['oof_rows']
    base = np.asarray([rows[i]['base_score'] for i in row_indices], np.float64)
    if spec.get('align'):
        base = align_scores(base, [rows[i]['fold'] for i in row_indices], alignment)
    features = scalar_features(store.scalars[positions], base)
    mean, std = standardizer(features[keep])
    return {'store_dir': store.directory, 'positions': positions, 'labels': labels, 'base': base,
            'features': features, 'scalars': ((features - mean) / std).astype(np.float32),
            'base_logits': logit(base).astype(np.float32), 'scalar_mean': mean.tolist(), 'scalar_std': std.tolist()}


def _valid_inputs(data, prepared, train_inputs=None):
    store = prepared['valid']
    base = np.asarray([row['base_score'] for row in data['valid_rows']], np.float64)
    features = scalar_features(store.scalars, base)
    scalars = None
    if train_inputs is not None:
        scalars = ((features - np.asarray(train_inputs['scalar_mean'])) / np.asarray(train_inputs['scalar_std']))
        scalars = scalars.astype(np.float32)
    return {'store_dir': store.directory, 'positions': np.arange(len(store)), 'scalars': scalars, 'features': features,
            'base_scores': base, 'rows': data['valid_rows'], 'truth': data['valid_truth'],
            'score_config': data['score_config']}


def run_variant(name, data, prepared, alignment, step3_dir, device='cuda', cfg=None, pretrained=True, dino=None,
                log=print):
    """Train one table row (skip when its result exists) and save its valid scores and evaluation."""
    spec = VARIANTS[name]
    out_dir = Path(step3_dir) / name
    result_path = out_dir / 'result.json'
    signature = _digest({'spec': spec, 'train': {**TRAIN, **(cfg or {})}, 'store': prepared['oof'].meta['digest'],
                         'valid': prepared['valid'].meta['digest'], 'alignment': alignment.get('checkpoint_sha256')
                         if spec.get('align') else None, 'pretrained': pretrained})
    if result_path.is_file():
        stored = json.loads(result_path.read_text(encoding='utf-8'))
        if stored.get('signature') == signature and (out_dir / 'valid_scores.npy').is_file():
            log(f'{name}: done, skipping')
            return stored
    out_dir.mkdir(parents=True, exist_ok=True)
    a_scores = np.asarray([row['base_score'] for row in data['valid_rows']], np.float64)
    a_ap50 = ap50(data['valid_truth'], data['valid_rows'], a_scores, data['score_config'])
    started = time.monotonic()
    extra = {}
    if spec['kind'] in ('residual', 'multiplicative'):
        if spec['train'] == 'v3cache':
            store = prepared['v3cache']
            train_set = {'store_dir': store.directory, 'positions': np.arange(len(store)), 'labels': store.labels}
            valid = _valid_inputs(data, prepared)
        else:
            inputs = _training_inputs(data, prepared, spec, alignment)
            train_set = {key: inputs[key] for key in ('store_dir', 'positions', 'labels', 'base_logits', 'scalar_mean',
                                                      'scalar_std')}
            train_set['scalars'] = inputs['scalars'] if spec['kind'] == 'residual' else None
            valid = _valid_inputs(data, prepared, inputs if spec['kind'] == 'residual' else None)
        valid['a_ap50'] = a_ap50
        trained = train_neural(name, spec, train_set, valid, out_dir, device, cfg, pretrained, log)
        scores = trained['valid_scores']
        labels = np.asarray(train_set['labels'])
        extra = {'best_epoch': trained['best_epoch'], 'score_seconds_per_image': trained['score_seconds_per_image'],
                 'n_train': int((labels >= 0).sum()), 'n_train_positive': int((labels == 1).sum()),
                 'resnet': RESNET if spec.get('encoder') == 'resnet18' else None}
    else:
        inputs = _training_inputs(data, prepared, spec, alignment)
        keep = inputs['labels'] >= 0
        valid = _valid_inputs(data, prepared)
        train_x, valid_x = inputs['features'], valid['features']
        if spec['features'] == 'dino':
            if dino is None:
                dino = load_dino(device=device, log=log)
            model, info = dino
            started_features = time.monotonic()
            train_x = np.concatenate([dino_features(model, info, prepared['oof'].directory, inputs['positions'], device),
                                      train_x], 1)
            valid_x = np.concatenate([dino_features(model, info, prepared['valid'].directory,
                                                    np.arange(len(prepared['valid'])), device), valid_x], 1)
            extra['dino'] = {key: info[key] for key in ('model', 'license', 'failures')}
            extra['feature_seconds_per_image'] = (time.monotonic() - started_features) / (
                len({int(r['image_id']) for r in data['oof_rows']}) + len(data['valid_ds']))

        def choose(scores):
            return ap50(data['valid_truth'], data['valid_rows'], scores, data['score_config'])

        fitted = fit_logistic(train_x[keep], inputs['labels'][keep], valid_x, choose)
        scores = fitted.pop('valid_scores')
        _write_json(out_dir / 'logistic.json', {**fitted, 'features': (['dino'] if spec['features'] == 'dino' else [])
                                                + list(FEATURES), 'dino': extra.get('dino')})
        extra.update(C=fitted['C'], n_train=int(keep.sum()), n_train_positive=int((inputs['labels'] == 1).sum()))
    np.save(out_dir / 'valid_scores.npy', np.asarray(scores, np.float64))
    evaluation = evaluate_row(data['valid_truth'], data['valid_rows'], scores, data['score_config'])
    result = {'schema': SCHEMA, 'name': name, 'spec': spec, 'signature': signature, 'valid': evaluation,
              'train_minutes': round((time.monotonic() - started) / 60, 2), **extra}
    _write_json(result_path, result)
    log(f"{name}: valid AP50 {evaluation['mask_AP50']:.4f} (A {a_ap50:.4f})")
    return result


def fixed_rows(data):
    """Rows A (V3 refined + base score) and B (+ V3 refined quality head) on the valid pool."""
    out = {}
    for name, key in (('A', 'base_score'), ('B', 'v3_score_refined_verified')):
        scores = np.asarray([row[key] for row in data['valid_rows']], np.float64)
        out[name] = {'name': name, 'valid': evaluate_row(data['valid_truth'], data['valid_rows'], scores,
                                                         data['score_config'])}
    return out


def select_row(results, tolerance=SELECTION_TOLERANCE):
    """Highest valid AP50; among rows within ``tolerance`` of it, the simplest (protocol Step 3)."""
    values = {name: result['valid']['mask_AP50'] for name, result in results.items()}
    best = max(values.values())
    eligible = [name for name, value in values.items() if value >= best - tolerance - 1e-12]
    return min(eligible, key=lambda name: (COMPLEXITY.get(name, 99), -values[name], name)), best


def valid_report(data, step3_dir, results_dir, log=print):
    """Collect every row's valid evaluation, select, and freeze the selection (test is not touched)."""
    step3_dir, results_dir = Path(step3_dir), Path(results_dir)
    results = fixed_rows(data)
    for name in VARIANTS:
        path = step3_dir / name / 'result.json'
        if path.is_file():
            results[name] = json.loads(path.read_text(encoding='utf-8'))
    selected, best = select_row(results)
    a = results['A']['valid']['mask_AP50']
    learned = {n: r['valid']['mask_AP50'] for n, r in results.items() if n not in FIXED_ROWS}
    best_learned = max(learned, key=learned.get) if learned else None
    report = {'schema': SCHEMA, 'seed': data['seed'], 'split': 'valid', 'rows': results, 'selected': selected,
              'selected_valid_AP50': results[selected]['valid']['mask_AP50'], 'best_valid_AP50': best,
              'A_valid_AP50': a, 'selection_rule': f'max valid AP50; within {SELECTION_TOLERANCE} the simpler row',
              'complexity_order': COMPLEXITY,
              'adoption_valid_condition': results[selected]['valid']['mask_AP50'] >= a + ADOPTION_MARGIN,
              'best_learned_row': best_learned,
              'step5_condition_best_below_A_plus_0.01': (learned[best_learned] < a + ADOPTION_MARGIN) if learned else None,
              'v3_thresholds_recorded': data.get('v3_thresholds'),
              'frozen_thresholds': {n: r['valid']['operating_threshold'] for n, r in results.items()},
              'missing_rows': [n for n in VARIANTS if n not in results], 'test_evaluated': False}
    results_dir.mkdir(parents=True, exist_ok=True)
    _write_json(results_dir / 'step3_valid_report.json', report)
    _write_table(results_dir / 'step3_valid_table.csv', report_table(report))
    for name in VARIANTS:
        history = step3_dir / name / 'history.csv'
        if history.is_file():
            (results_dir / f'{name}_history.csv').write_bytes(history.read_bytes())
    log(f"selected {selected}: valid AP50 {report['selected_valid_AP50']:.4f} (A {a:.4f})")
    return report


def report_table(report):
    rows = []
    for name, result in report['rows'].items():
        split = report.get('split', 'valid')
        metrics = result.get(split) or result['valid']
        rows.append({'row': name, 'AP50': metrics['mask_AP50'], 'AP75': metrics['mask_AP75'],
                     'AP50_95': metrics['mask_AP50_95'], 'threshold': metrics['operating_threshold'],
                     'F1': metrics['F1'], 'MAE': metrics['MAE'],
                     'FP/img@R0.7': metrics.get('fp_per_image_at_recall_0.7'),
                     'FP/img@R0.8': metrics.get('fp_per_image_at_recall_0.8'),
                     'FP background': metrics.get('fp_background'), 'FP localization': metrics.get('fp_localization'),
                     'FP duplicate': metrics.get('fp_duplicate'),
                     'background FP >=0.9': metrics.get('fp_background_score_ge_0.9'),
                     'best_epoch': result.get('best_epoch'), 'C': result.get('C'),
                     'score_s/img': result.get('score_seconds_per_image'),
                     'selected': name == report.get('selected')})
    return sorted(rows, key=lambda r: -r['AP50'])


def _write_table(path, rows):
    if not rows:
        return
    with open(path, 'w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------------------------- the one test
def load_neural(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint['spec'], pretrained=False).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint


def test_once(data_dir, run_root, step3_dir, results_dir, crop_dir, device='cuda', log=print):
    """Score the frozen test pool with every row's valid-selected model and threshold, exactly once.

    Refuses to run before the valid report exists or after a test result was written (protocol rule 1).
    """
    from cyststar_v2.data import CystDataset
    from .oof import load_cache
    results_dir, step3_dir = Path(results_dir), Path(step3_dir)
    lock = results_dir / 'step3_test_report.json'
    valid_path = results_dir / 'step3_valid_report.json'
    if lock.exists():
        raise RuntimeError(f'test was already evaluated ({lock}); the protocol allows one test evaluation per row')
    if not valid_path.is_file():
        raise RuntimeError('freeze the valid selection (valid_report) before the test evaluation')
    valid_report_ = json.loads(valid_path.read_text(encoding='utf-8'))
    manifest, rows = load_cache(Path(run_root) / 'fixed_v3' / 'test')
    rows = [slim(row) for row in rows]
    ds = CystDataset(data_dir, 'test')
    if ds.fingerprint != manifest['dependencies']['dataset_fingerprint']:
        raise ValueError('test images differ from the ones the fixed V3 pool was built on')
    truth, score_config = ds.to_coco(), manifest['dependencies']['score_config']
    store = build_crop_store(rows, ds, Path(crop_dir) / 'test', label='test')
    base = np.asarray([row['base_score'] for row in rows], np.float64)
    features = scalar_features(store.scalars, base)
    device = torch.device(device)
    dino = None
    out = {}
    for name, result in valid_report_['rows'].items():
        if name == 'A':
            scores = base
        elif name == 'B':
            scores = np.asarray([row['v3_score_refined_verified'] for row in rows], np.float64)
        elif VARIANTS[name]['kind'] == 'logistic':
            params = json.loads((step3_dir / name / 'logistic.json').read_text(encoding='utf-8'))
            x = features
            if VARIANTS[name]['features'] == 'dino':
                if dino is None:
                    dino = load_dino((params['dino']['model'],), device=device, log=log)
                x = np.concatenate([dino_features(dino[0], dino[1], store.directory, np.arange(len(store)), device), x], 1)
            scores = logistic_scores(params, x)
        else:
            model, checkpoint = load_neural(step3_dir / name / 'best.pt', device)
            scalars = None
            if checkpoint.get('scalar_mean') is not None and VARIANTS[name]['kind'] == 'residual':
                scalars = ((features - np.asarray(checkpoint['scalar_mean'])) / np.asarray(checkpoint['scalar_std']))
                scalars = scalars.astype(np.float32)
            outputs, _ = model_outputs(model, store.directory, np.arange(len(store)), scalars, device)
            scores = combine(VARIANTS[name]['kind'], base, outputs)
        threshold = valid_report_['frozen_thresholds'][name]
        out[name] = {'name': name, 'test': evaluate_row(truth, rows, scores, score_config, threshold=threshold)}
        log(f"{name}: test AP50 {out[name]['test']['mask_AP50']:.4f}")
    a = out['A']['test']['mask_AP50']
    selected = valid_report_['selected']
    report = {'schema': SCHEMA, 'split': 'test', 'rows': out, 'selected': selected,
              'selected_test_AP50': out[selected]['test']['mask_AP50'], 'A_test_AP50': a,
              'adoption_test_condition_not_below_A': out[selected]['test']['mask_AP50'] >= a,
              'adoption': bool(valid_report_['adoption_valid_condition']) and out[selected]['test']['mask_AP50'] >= a,
              'evaluated_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'thresholds': 'frozen from valid'}
    _write_table(results_dir / 'step3_test_table.csv', report_table(report))
    _write_json(lock, report)
    return report
