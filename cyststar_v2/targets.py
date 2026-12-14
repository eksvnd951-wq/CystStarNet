"""Interior-center supervision for CystStarNet V2.

Input-image coordinates are continuous pixel-center coordinates: pixel (y,x)
occupies [x,x+1) x [y,y+1), and its center is (x+.5,y+.5). Ray targets stop at
the FIRST foreground-to-background grid crossing, including an image edge.
They never jump across a hole or concavity to a later foreground intersection.
"""
from __future__ import annotations

import math
import numpy as np
from .geometry import interior_center, raycast_first_exit, mask_geometry, instance_geometry


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, 'detach') else np.asarray(value)


def _draw_gaussian(heatmap: np.ndarray, iy: int, ix: int, sigma: float):
    radius = int(math.ceil(3. * sigma))
    y0, y1 = max(0, iy - radius), min(heatmap.shape[0], iy + radius + 1)
    x0, x1 = max(0, ix - radius), min(heatmap.shape[1], ix + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    patch = np.exp(-((yy - iy) ** 2 + (xx - ix) ** 2) / (2. * sigma ** 2))
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], patch)
    heatmap[iy, ix] = 1.


def _build_numpy_targets(targets, image_sizes, output_hw, cfg: dict) -> dict:
    """Pure NumPy/SciPy implementation, also used by dependency-free checks."""
    batch_size = len(targets)
    if len(image_sizes) != batch_size:
        raise ValueError('targets and image_sizes must have identical lengths.')
    hf, wf = map(int, output_hw)
    stride = int(cfg.get('stride', 4))
    n_rays = int(cfg.get('n_rays', 32))
    if stride <= 0 or hf <= 0 or wf <= 0:
        raise ValueError('Output dimensions and stride must be positive.')
    heatmap = np.zeros((batch_size, 1, hf, wf), dtype=np.float32)
    foreground, valid = np.zeros_like(heatmap), np.zeros_like(heatmap)
    rows, offsets, ray_targets = [], [], []
    diagnostics = {'n_instances': 0, 'n_regression_instances': 0, 'n_collisions': 0,
                   'collision_details': [], 'n_capped_rays': 0, 'n_instances_with_capped_rays': 0,
                   'per_image': [], 'stride': stride, 'coordinate_convention': 'pixel centers x+.5,y+.5',
                   'foreground_policy': 'per-cell foreground fraction over real image pixels'}
    for batch_index, (target, shape) in enumerate(zip(targets, image_sizes)):
        height, width = map(int, shape)
        if height <= 0 or width <= 0 or hf * stride < height or wf * stride < width:
            raise ValueError(f'Output grid {output_hw} with stride {stride} cannot cover image {shape}.')
        masks = _numpy(target['masks'])
        if masks.ndim != 3 or masks.shape[1:] != (height, width):
            raise ValueError(f'Masks must have shape (N,{height},{width}), got {masks.shape}.')
        if 'labels' in target and np.any(_numpy(target['labels']) != 1):
            raise ValueError('CystStarNet V2 supports foreground CCN label 1 only.')
        masks = masks.astype(bool, copy=False)
        real_hf, real_wf = math.ceil(height / stride), math.ceil(width / stride)
        valid[batch_index, 0, :real_hf, :real_wf] = 1.
        # Occupancy keeps partial edge cells correctly supervised without sampling
        # a nonexistent feature-cell center outside the unpadded image.
        union = masks.any(axis=0) if len(masks) else np.zeros((height, width), bool)
        padded_fg = np.zeros((hf * stride, wf * stride), np.float32)
        padded_real = np.zeros_like(padded_fg)
        padded_fg[:height, :width], padded_real[:height, :width] = union, 1.
        counts = padded_fg.reshape(hf, stride, wf, stride).sum(axis=(1, 3))
        denominator = padded_real.reshape(hf, stride, wf, stride).sum(axis=(1, 3))
        np.divide(counts, denominator, out=foreground[batch_index, 0], where=denominator > 0)
        selected: dict[tuple[int, int], tuple[int, dict]] = {}
        per_cell: dict[tuple[int, int], list[int]] = {}
        for instance_id, mask in enumerate(masks):
            geometry = mask_geometry(mask, cfg)
            center = geometry['center']
            ix, iy = np.floor(center / stride).astype(np.int64)
            offset = center / stride - np.array([ix + .5, iy + .5], np.float32)
            if not np.all((offset >= -.5) & (offset <= .5)):
                raise RuntimeError('Center offset outside the supported cell interval.')
            geometry['offset'] = offset.astype(np.float32)
            sigma = float(np.clip(geometry['interior_radius'] / stride, 1., 3.))
            _draw_gaussian(heatmap[batch_index, 0], int(iy), int(ix), sigma)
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
                    'instance_indices': per_cell[(iy, ix)], 'retained_regression_index': instance_id})
        diagnostics['n_instances'] += len(masks)
        diagnostics['n_collisions'] += collisions
        diagnostics['per_image'].append({'n_instances': len(masks), 'n_regression_instances': len(selected),
                                          'n_collisions': collisions})
    heatmap *= valid
    diagnostics['n_regression_instances'] = len(rows)
    return {'heatmap': heatmap, 'valid': valid, 'foreground': foreground,
            'indices': np.asarray(rows, dtype=np.int64).reshape(-1, 3),
            'offsets': np.asarray(offsets, dtype=np.float32).reshape(-1, 2),
            'rays': np.asarray(ray_targets, dtype=np.float32).reshape(-1, n_rays),
            'diagnostics': diagnostics}


def build_targets(targets, image_sizes, output_hw, cfg: dict, device) -> dict:
    import torch
    result = _build_numpy_targets(targets, image_sizes, output_hw, cfg)
    return {key: (torch.as_tensor(value, device=device) if isinstance(value, np.ndarray) else value)
            for key, value in result.items()}


def representation_audit(ds, cfg: dict, max_images: int | None = None) -> dict:
    """Compare every GT with its own EDT-center, first-exit radial reconstruction.

    This is an oracle geometry diagnostic for the specified center/rasterizer,
    NOT detector AP or a proof of the best attainable segmentation accuracy.
    No model, predicted confidence, split selection, or annotation deletion is used.
    """
    from .geometry import polygon_mask
    limit = len(ds) if max_images is None else min(len(ds), max(0, int(max_images)))
    instances, all_ious = [], []
    capped_instances = 0
    for index in range(limit):
        rgb, masks = ds.read_raw(index)
        height, width = rgb.shape[:2]
        record = ds.records[index]
        for instance_id, mask in enumerate(masks):
            geometry = mask_geometry(mask, cfg)
            reconstructed = polygon_mask(geometry['center'], geometry['rays'], (height, width)).astype(bool)
            gt = mask.astype(bool)
            intersection = int(np.logical_and(gt, reconstructed).sum())
            union = int(np.logical_or(gt, reconstructed).sum())
            iou = intersection / union if union else 0.
            all_ious.append(iou)
            capped_instances += int(geometry['ray_capped'].any())
            instances.append({'file_name': record['file_name'], 'image_id': record['image_id'],
                              'instance_index': instance_id, 'area': geometry['area'], 'IoU': iou,
                              'center_xy': geometry['center'].tolist(),
                              'n_capped_rays': int(geometry['ray_capped'].sum())})
    values = np.asarray(all_ious, dtype=np.float64)
    return {'n_images': limit, 'n_instances': len(instances), 'n_rays': int(cfg.get('n_rays', 32)),
            'max_ray_pixels': float(cfg.get('max_ray_pixels', 512.)), 'dataset_fingerprint': ds.fingerprint,
            'interpretation': 'Instancewise oracle geometry at fixed EDT center; not AP or a formal performance bound.',
            'rasterizer': 'shared proposals.polygon_mask; exact continuous pixel-center inclusion',
            'mean_IoU': float(values.mean()) if len(values) else None,
            'median_IoU': float(np.median(values)) if len(values) else None,
            'min_IoU': float(values.min()) if len(values) else None,
            'p05_IoU': float(np.quantile(values, .05)) if len(values) else None,
            'fraction_IoU_ge': {str(t): float((values >= t).mean()) if len(values) else None
                               for t in (.5, .75, .9, .95)},
            'n_instances_with_capped_rays': capped_instances, 'instances': instances}
