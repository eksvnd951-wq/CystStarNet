"""Native-to-patch geometry; NumPy/SciPy only, with explicit pixel centers.

Native pixel (y,x) has center (x+.5,y+.5). Patch pixel (j,i) maps to
box_low + ((i+.5),(j+.5))*box_span/S. Boxes are never shifted at image edges.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import map_coordinates
from cyststar_v2.geometry import polygon_vertices


def _box(box):
    box = np.asarray(box, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('box must be finite xyxy with strictly positive width and height.')
    return box


def _grid(box, size):
    box = _box(box)
    size = int(size)
    if size < 1:
        raise ValueError('Patch size must be positive.')
    xs = box[0] + (np.arange(size, dtype=np.float64) + .5) * (box[2] - box[0]) / size
    ys = box[1] + (np.arange(size, dtype=np.float64) + .5) * (box[3] - box[1]) / size
    return np.meshgrid(xs, ys)


def candidate_box(center, rays, image_shape, cfg):
    """Square context box around the coarse polygon bbox, retaining outside extent."""
    height, width = map(int, image_shape)
    if height < 1 or width < 1:
        raise ValueError('Image dimensions must be positive.')
    vertices = polygon_vertices(center, rays)
    context = float(cfg.get('crop_context', 1.5))
    minimum = float(cfg.get('min_crop_side', 24))
    if not np.isfinite(context) or context <= 0 or not np.isfinite(minimum) or minimum <= 0:
        raise ValueError('crop_context and min_crop_side must be finite and positive.')
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    midpoint = (low + high) / 2.
    side = max(minimum, float((high - low).max()) * context)
    return np.concatenate((midpoint - side / 2., midpoint + side / 2.)).astype(np.float32)


def sample_mask(mask, box, size):
    """Nearest native pixel-center sample; points outside the native image are 0."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError('mask must be a 2-D native-resolution array.')
    xx, yy = _grid(box, size)
    ix, iy = np.floor(xx).astype(np.int64), np.floor(yy).astype(np.int64)
    inside = (ix >= 0) & (ix < mask.shape[1]) & (iy >= 0) & (iy < mask.shape[0])
    output = np.zeros(xx.shape, dtype=np.uint8)
    output[inside] = (mask[iy[inside], ix[inside]] > 0).astype(np.uint8)
    return output


def extract_patch(rgb, coarse_mask, center, box, cfg):
    rgb = np.asarray(rgb)
    coarse_mask = np.asarray(coarse_mask)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or coarse_mask.shape != rgb.shape[:2]:
        raise ValueError('Expected RGB HxWx3 and coarse mask at the same HxW native size.')
    if rgb.dtype != np.uint8:
        raise ValueError('RGB patches require uint8 native RGB inputs.')
    size = int(cfg.get('patch_size', 128))
    xx, yy = _grid(box, size)
    box = _box(box)
    valid = ((xx >= 0) & (xx < rgb.shape[1]) & (yy >= 0) & (yy < rgb.shape[0])).astype(np.float32)
    # Convert only the bilinear source ROI, not three full-resolution planes
    # per candidate. Clamped bounds + one high-side neighbor preserve nearest
    # border behavior even when the entire requested crop is outside the image.
    source_x = np.clip(xx - .5, 0., rgb.shape[1] - 1.)
    source_y = np.clip(yy - .5, 0., rgb.shape[0] - 1.)
    x0, y0 = int(np.floor(source_x.min())), int(np.floor(source_y.min()))
    x1 = min(rgb.shape[1], int(np.floor(source_x.max())) + 2)
    y1 = min(rgb.shape[0], int(np.floor(source_y.max())) + 2)
    source = rgb[y0:y1, x0:x1].astype(np.float32)
    channels = [map_coordinates(source[:, :, channel], [yy - .5 - y0, xx - .5 - x0],
                                order=1, mode='nearest', prefilter=False) for channel in range(3)]
    sampled = np.stack(channels, axis=-1) * valid[:, :, None]
    sampled = np.clip(np.rint(sampled), 0, 255).astype(np.uint8)
    center = np.asarray(center, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('center must contain two finite native coordinates.')
    dx = (xx - center[0]) * size / (box[2] - box[0])
    dy = (yy - center[1]) * size / (box[3] - box[1])
    sigma = max(1., size / 16.)
    center_map = (np.exp(-(dx * dx + dy * dy) / (2. * sigma * sigma)) * valid).astype(np.float32)
    return {'rgb': sampled, 'coarse': sample_mask(coarse_mask, box, size).astype(np.float32),
            'center': center_map, 'valid': valid}


def paste_probability(prob, box, image_shape, threshold=.5):
    """Inverse bilinear sampling at native pixel centers, then one mask threshold."""
    probability = np.asarray(prob, dtype=np.float32)
    if probability.ndim == 3 and probability.shape[0] == 1:
        probability = probability[0]
    if probability.ndim != 2 or min(probability.shape) < 1 or not np.isfinite(probability).all():
        raise ValueError('prob must be a finite 2-D probability grid.')
    box = _box(box)
    height, width = map(int, image_shape)
    if height < 1 or width < 1 or not 0 <= float(threshold) <= 1:
        raise ValueError('Image dimensions and probability threshold are invalid.')
    # Exclusive high edge matches native sampling domain [low,high).
    x0 = max(0, int(np.ceil(box[0] - .5)))
    y0 = max(0, int(np.ceil(box[1] - .5)))
    x1 = min(width, int(np.ceil(box[2] - .5)))
    y1 = min(height, int(np.ceil(box[3] - .5)))
    result = np.zeros((height, width), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return result
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sx = (xx + .5 - box[0]) * probability.shape[1] / (box[2] - box[0]) - .5
    sy = (yy + .5 - box[1]) * probability.shape[0] / (box[3] - box[1]) - .5
    native = map_coordinates(probability, [sy, sx], order=1, mode='nearest', prefilter=False)
    result[y0:y1, x0:x1] = (native >= float(threshold)).astype(np.uint8)
    return result


def native_mask_ious(mask, gt_masks, gt_areas=None):
    """Exact original-image mask IoU, with cropped intersection computation."""
    mask = np.asarray(mask, dtype=bool)
    gt = np.asarray(gt_masks, dtype=bool)
    if mask.ndim != 2 or gt.ndim != 3 or gt.shape[1:] != mask.shape:
        raise ValueError('Native prediction HxW and GT NxHxW shapes must agree.')
    if not len(gt):
        return np.empty(0, np.float64)
    areas = gt.sum(axis=(1, 2), dtype=np.int64) if gt_areas is None else np.asarray(gt_areas)
    if areas.shape != (len(gt),):
        raise ValueError('gt_areas must contain one native area per GT mask.')
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros(len(gt), np.float64)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    intersection = (gt[:, y0:y1, x0:x1] & mask[None, y0:y1, x0:x1]).sum(axis=(1, 2), dtype=np.int64)
    union = len(xs) + areas - intersection
    return np.divide(intersection, union, out=np.zeros(len(gt), np.float64), where=union > 0)


def gt_crop_coverage(mask, box):
    """Fraction of GT foreground pixel centers supported by an unshifted box."""
    box = _box(box)
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if not len(xs):
        return 0.
    inside = ((xs + .5 >= box[0]) & (xs + .5 < box[2]) &
              (ys + .5 >= box[1]) & (ys + .5 < box[3]))
    return float(inside.mean())


def assign_target(coarse, center, box, gt_masks, cfg):
    """Training-only assignment: center containment or IoU, then native coverage."""
    coarse = np.asarray(coarse, dtype=bool)
    gt = np.asarray(gt_masks, dtype=bool)
    if gt.ndim != 3 or coarse.shape != gt.shape[1:]:
        raise ValueError('Assignment requires native coarse HxW and GT NxHxW.')
    center = np.asarray(center, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('center must contain two finite native coordinates.')
    diagnostics = {'accepted': False, 'reason': 'no_gt', 'assignment_method': None,
                   'matched_iou': 0., 'best_iou': 0., 'gt_coverage': 0., 'gt_index': -1}
    if not len(gt):
        return -1, diagnostics
    ious = native_mask_ious(coarse, gt)
    diagnostics['best_iou'] = float(ious.max())
    x, y = np.floor(center).astype(np.int64)
    containing = np.zeros(len(gt), bool)
    if 0 <= x < coarse.shape[1] and 0 <= y < coarse.shape[0]:
        containing = gt[:, y, x]
    pool = np.flatnonzero(containing)
    if len(pool):
        selected = int(pool[np.argmax(ious[pool])])
        method = 'center_inside_gt'
    else:
        selected = int(np.argmax(ious))
        if ious[selected] < float(cfg.get('refine_match_iou', .1)):
            diagnostics['reason'] = 'no_geometric_match'
            return -1, diagnostics
        method = 'coarse_iou'
    coverage = gt_crop_coverage(gt[selected], box)
    diagnostics.update(assignment_method=method, matched_iou=float(ious[selected]),
                       gt_coverage=coverage, gt_index=selected)
    if coverage < float(cfg.get('min_gt_coverage', .95)):
        diagnostics['reason'] = 'insufficient_gt_coverage'
        return -1, diagnostics
    diagnostics.update(accepted=True, reason='matched')
    return selected, diagnostics
