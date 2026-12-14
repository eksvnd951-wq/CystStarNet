"""Tiny synthetic YOLO-polygon dataset, a download-free V2 detector, and a replayed V3 run for V4 tests."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from cyststar_v2.model import CystStarNetV2


class _FeatureInfo:
    def channels(self):
        return [8, 16, 24, 32]


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_info = _FeatureInfo()
        self.layers = nn.ModuleList([nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.Conv2d(8, 16, 3, stride=2, padding=1),
                                     nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.Conv2d(24, 32, 3, stride=2, padding=1)])

    def forward(self, image):
        result = []
        for layer in self.layers:
            image = torch.relu(layer(image))
            result.append(image)
        return result


def tiny_factory(cfg, pretrained=False):
    return CystStarNetV2(cfg, pretrained=False, backbone=TinyEncoder())


@contextmanager
def tiny_model():
    """V2 fit_base and both V2/V3 loaders construct the detector through this name."""
    with patch('cyststar_v2.engine.CystStarNetV2', side_effect=tiny_factory):
        yield


TINY_BASE_CFG = {'feature_channels': 16, 'verifier_hidden': 8, 'n_rays': 8, 'roi_sample_points': 8, 'roi_grid_size': 3,
                 'base_epochs': 1, 'verifier_epochs': 1, 'amp': False, 'live_plot': False, 'num_workers': 0,
                 'batch_size': 2, 'crop_size': 96, 'eval_every': 1, 'inference_mode': 'full',
                 'proposal_min_score': .001, 'ap_min_score': 0., 'candidate_max_dets': 300}
TINY_V3_CFG = {'patch_size': 32, 'refiner_width': 8, 'refiner_epochs': 1, 'quality_epochs': 1, 'patch_batch_size': 8,
               'amp': False, 'live_plot': False, 'num_workers': 0, 'eval_every': 1, 'device': 'cpu',
               'train_candidates_per_image': 16, 'inference_chunk_size': 16}
V3_MODES = ('base', 'verified', 'refined', 'refined_verified', 'plain_refined')
SIM_THRESHOLDS = {'base': .3, 'verified': .35, 'refined': .4, 'refined_verified': .45, 'plain_refined': .5}


def _circle_polygon(cx, cy, radius, size, n=24):
    points = []
    for k in range(n):
        angle = 2 * math.pi * k / n
        points.append(((cx + radius * math.cos(angle)) / size, (cy + radius * math.sin(angle)) / size))
    return points


def write_synthetic_dataset(root, names_by_split, size=96, seed=0):
    """Dark background with bright circular 'cysts' (radius 9-11) and a few dim distractors."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (root / 'data.yaml').write_text("nc: 1\nnames: ['CCN']\n", encoding='utf-8')
    for split, names in names_by_split.items():
        (root / split / 'images').mkdir(parents=True, exist_ok=True)
        (root / split / 'labels').mkdir(parents=True, exist_ok=True)
        for name in names:
            rgb = np.full((size, size, 3), 40, dtype=np.uint8) + rng.integers(0, 12, (size, size, 3), dtype=np.uint8)
            yy, xx = np.mgrid[:size, :size]
            lines = []
            for _ in range(int(rng.integers(2, 4))):
                cx, cy = rng.uniform(18, size - 18, 2)
                radius = float(rng.uniform(9, 11))
                disk = (xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2 <= radius ** 2
                rgb[disk] = [220, 150, 60]
                lines.append('0 ' + ' '.join(f'{x:.6f} {y:.6f}' for x, y in _circle_polygon(cx, cy, radius, size)))
            for _ in range(2):
                cx, cy = rng.uniform(8, size - 8, 2)
                disk = (xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2 <= 4 ** 2
                rgb[disk] = [90, 90, 90]
            Image.fromarray(rgb).save(root / split / 'images' / name)
            (root / split / 'labels' / f'{Path(name).stem}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return root


CYST_RGB, FEMALE_RGB, PAPER_RGB = (175, 95, 40), (252, 250, 238), (232, 229, 222)


def write_two_class_dataset(root, names_by_split, size=128, seed=0):
    """CCN-like photos: paper under a left-to-right illumination gradient, orange-brown cysts (class 0) and
    white females (class 1), radius 8-11 px, never overlapping. data.yaml names CCN / FEMALE-CCN."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (root / 'data.yaml').write_text("nc: 2\nnames: ['CCN', 'FEMALE-CCN']\n", encoding='utf-8')
    yy, xx = np.mgrid[:size, :size]
    light = .7 + .3 * (xx + .5) / size
    for split, names in names_by_split.items():
        (root / split / 'images').mkdir(parents=True, exist_ok=True)
        (root / split / 'labels').mkdir(parents=True, exist_ok=True)
        for name in names:
            rgb = np.asarray(PAPER_RGB, np.float64)[None, None] * light[..., None]
            lines, placed = [], []
            for k in range(int(rng.integers(3, 5))):
                for _ in range(50):
                    cx, cy = rng.uniform(16, size - 16, 2)
                    if all((cx - px) ** 2 + (cy - py) ** 2 > 26 ** 2 for px, py in placed):
                        break
                placed.append((cx, cy))
                radius, cls = float(rng.uniform(8, 11)), k % 2
                disk = (xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2 <= radius ** 2
                rgb[disk] = np.asarray(CYST_RGB if cls == 0 else FEMALE_RGB, np.float64) * light[disk][:, None]
                lines.append(f'{cls} ' + ' '.join(f'{x:.6f} {y:.6f}' for x, y in _circle_polygon(cx, cy, radius, size)))
            rgb = np.clip(rgb + rng.normal(0, 2.5, rgb.shape), 0, 255).astype(np.uint8)
            Image.fromarray(rgb).save(root / split / 'images' / name)
            (root / split / 'labels' / f'{Path(name).stem}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return root


def session_names(prefix_day='20260820', sessions=3, per_session=2, start_hour=10):
    """Time-named files forming ``sessions`` groups separated by more than two minutes."""
    names = []
    for s in range(sessions):
        for i in range(per_session):
            minute = s * 10
            names.append(f'{prefix_day}_{start_hour:02d}{minute:02d}{i * 30:02d}.png')
    return names


SYNTHETIC_SPLITS = {'valid': ['20260821_100000.png', '20260821_100030.png'], 'test': ['20260822_100000.png']}


def write_quality_heads(run_dir, seed=0):
    """Seeded (untrained) V3 quality heads linked exactly like fit_quality links them."""
    from cyststar_v3.engine import QUALITY_HEAD_SCHEMA, atomic_save, sha256_file
    from cyststar_v3.model import RefinementSystem
    run_dir = Path(run_dir)
    prior = torch.load(run_dir / 'refiner_prior_best.pt', map_location='cpu', weights_only=True)
    refiner_hashes = {mode: sha256_file(run_dir / f'refiner_{mode}_best.pt') for mode in ('plain', 'prior')}
    torch.manual_seed(seed)
    system = RefinementSystem(prior['config'])
    for mode in ('coarse', 'refined'):
        atomic_save({'schema': QUALITY_HEAD_SCHEMA, 'mode': mode, 'config': prior['config'],
                     'base_config': prior['base_config'],
                     'metadata': {**prior['metadata'], 'stage': 'quality', 'refiner_hashes': refiner_hashes},
                     'epoch': 1, 'base_sha256': prior['base_sha256'], 'selection_metric': 'mask_AP50', 'best_metric': .5,
                     'module_state': system.verifiers[mode].state_dict()}, run_dir / f'quality_{mode}_best.pt')


def write_v3_saved_predictions(run_dir, data_dir, thresholds=SIM_THRESHOLDS):
    """Replay V3 notebook cells 15/17: predict_all on valid/test, saved through score_predictions."""
    from cyststar_v2.benchmark import score_predictions
    from cyststar_v2.data import CystDataset
    from cyststar_v3.engine import load_experiment
    from cyststar_v3.predict import predict_all
    from cyststar_v4.v3_reference import v3_digest
    run_dir = Path(run_dir)
    with tiny_model():
        base, system, base_cfg, cfg, meta = load_experiment(run_dir / 'base' / 'base_best.pt', run_dir, device='cpu',
                                                            require_quality=True)
    eval_cfg = {**base_cfg, 'ap_min_score': 0., 'mask_threshold': cfg['mask_threshold']}
    for split in ('valid', 'test'):
        ds = CystDataset(data_dir, split, cfg=base_cfg)
        predictions = predict_all(base, system, ds, base_cfg, cfg, modes=V3_MODES)
        for mode in V3_MODES:
            folder, prefix = (run_dir / 'validation', f'valid_{mode}') if split == 'valid' else (run_dir / 'test' / mode, 'test')
            score_predictions(ds, predictions[mode], eval_cfg, 'CystStarNetV3-' + mode, folder, prefix=prefix,
                              operating_threshold=thresholds[mode],
                              inference={'variant': mode, 'checkpoint_hashes': meta['checkpoint_hashes'],
                                         'predictions_sha256': v3_digest(predictions[mode])})
    (run_dir / 'frozen_protocol.json').write_text(json.dumps(
        {'checkpoint_hashes': meta['checkpoint_hashes'],
         'selected': {mode: {'operating_threshold': value} for mode, value in thresholds.items()}}), encoding='utf-8')
    return meta


def build_tiny_v3_run(root, seed=3):
    """Synthetic data plus a full-train tiny 'V3 run' with saved valid/test predictions."""
    from cyststar_v2.data import CystDataset
    from cyststar_v4.oof import resolve_configs, train_fold_models
    root = Path(root)
    data = write_synthetic_dataset(root / 'data', {'train': session_names(sessions=3, per_session=2), **SYNTHETIC_SPLITS})
    base_cfg, v3_cfg = resolve_configs(seed, 'cpu', TINY_BASE_CFG, TINY_V3_CFG)
    train = CystDataset(data, 'train', training=True, cfg=base_cfg)
    valid = CystDataset(data, 'valid', cfg=base_cfg)
    run = root / 'v3run'
    with tiny_model():
        train_fold_models(train, valid, run, base_cfg, v3_cfg)
    write_quality_heads(run)
    write_v3_saved_predictions(run, data)
    return data, run
