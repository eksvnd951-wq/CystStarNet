"""Pure NumPy/SciPy geometry shared by targets, proposals and oracle audits.

Pixel (y,x) has center (x+.5,y+.5). Rays stop at the first foreground exit.
Polygon masks test continuous pixel-center inclusion without vertex rounding.
This module deliberately has no torch, cv2, timm or pycocotools dependency.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.ndimage import distance_transform_edt


def interior_center(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Maximal EDT pixel; equal maxima choose nearest centroid, then row-major."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError('interior_center requires a nonempty 2-D instance mask.')
    all_y, all_x = np.nonzero(mask)
    y0, y1, x0, x1 = all_y.min(), all_y.max() + 1, all_x.min(), all_x.max() + 1
    # Tight ROI is mathematically equivalent to full-mask EDT, and avoids an
    # expensive HxW transform for every small cyst. Padding defines image edges.
    cropped = mask[y0:y1, x0:x1]
    distance = distance_transform_edt(np.pad(cropped, 1, constant_values=False))[1:-1, 1:-1]
    radius = float(distance.max())
    ys, xs = np.nonzero(distance == radius)
    ys, xs = ys + y0, xs + x0
    squared = (xs - float(all_x.mean())) ** 2 + (ys - float(all_y.mean())) ** 2
    best = int(np.argmin(squared))
    return np.array([xs[best] + .5, ys[best] + .5], dtype=np.float64), radius



def raycast_first_exit(mask: np.ndarray, center_xy, n_rays: int = 32,
                      max_ray_pixels: float = 512.) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized grid traversal returning exact first-exit distances and cap flags.

    All rays advance together to their next x/y grid boundary. This DDA traversal
    has no sampling step that could skip a narrow hole. Simultaneous crossings
    advance both coordinates; a corner-touching pixel with zero ray length does
    not count as an interval of foreground. Distances are input-image pixels.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('raycast_first_exit requires a 2-D mask.')
    center = np.asarray(center_xy, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('center_xy must contain two finite coordinates.')
    n_rays = int(n_rays)
    max_ray_pixels = float(max_ray_pixels)
    if n_rays < 3 or not np.isfinite(max_ray_pixels) or max_ray_pixels <= 0:
        raise ValueError('n_rays must be >=3 and max_ray_pixels must be finite and positive.')
    height, width = mask.shape
    x0, y0 = np.floor(center).astype(np.int64)
    if not (0 <= x0 < width and 0 <= y0 < height and mask[y0, x0]):
        raise ValueError('Ray center is outside foreground or outside the image.')
    theta = 2. * np.pi * np.arange(n_rays, dtype=np.float64) / n_rays
    dx, dy = np.cos(theta), np.sin(theta)
    dx[np.abs(dx) < 1e-12] = 0.
    dy[np.abs(dy) < 1e-12] = 0.
    sx, sy = np.sign(dx).astype(np.int64), np.sign(dy).astype(np.int64)
    x, y = np.full(n_rays, x0, np.int64), np.full(n_rays, y0, np.int64)
    delta_x, delta_y = np.full(n_rays, np.inf), np.full(n_rays, np.inf)
    np.divide(1., np.abs(dx), out=delta_x, where=dx != 0)
    np.divide(1., np.abs(dy), out=delta_y, where=dy != 0)
    next_x, next_y = np.full(n_rays, np.inf), np.full(n_rays, np.inf)
    bx = np.where(dx > 0, x0 + 1., float(x0))
    by = np.where(dy > 0, y0 + 1., float(y0))
    np.divide(bx - center[0], dx, out=next_x, where=dx != 0)
    np.divide(by - center[1], dy, out=next_y, where=dy != 0)
    distances = np.full(n_rays, max_ray_pixels, dtype=np.float64)
    capped = np.zeros(n_rays, dtype=bool)
    active = np.ones(n_rays, dtype=bool)
    # Number of crossed grid lines is <= distance*(abs(dx)+abs(dy))+2.
    max_steps = int(math.ceil(max_ray_pixels * math.sqrt(2.))) + 4
    for _ in range(max_steps):
        if not active.any():
            break
        crossing = np.minimum(next_x, next_y)
        too_far = active & (crossing > max_ray_pixels)
        capped[too_far] = True
        active[too_far] = False
        if not active.any():
            break
        cross_x = active & (next_x <= next_y + 1e-10)
        cross_y = active & (next_y <= next_x + 1e-10)
        x[cross_x] += sx[cross_x]
        y[cross_y] += sy[cross_y]
        inside = active & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        remains_fg = np.zeros(n_rays, dtype=bool)
        remains_fg[inside] = mask[y[inside], x[inside]]
        exits = active & ~remains_fg
        distances[exits] = np.maximum(crossing[exits], 0.)
        active[exits] = False
        next_x[cross_x] += delta_x[cross_x]
        next_y[cross_y] += delta_y[cross_y]
    if active.any():
        raise RuntimeError('Ray traversal exceeded its geometric step bound.')
    return distances.astype(np.float32), capped



def mask_geometry(mask: np.ndarray, cfg: dict) -> dict:
    mask = np.asarray(mask, dtype=bool)
    center, radius = interior_center(mask)
    rays, capped = raycast_first_exit(mask, center, int(cfg.get('n_rays', 32)),
                                     float(cfg.get('max_ray_pixels', 512.)))
    return {'center': center.astype(np.float32), 'rays': rays, 'area': int(mask.sum()),
            'interior_radius': radius, 'ray_capped': capped}



def instance_geometry(mask: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    geometry = mask_geometry(mask, cfg)
    return geometry['center'], geometry['rays']



def polygon_vertices(center_xy, rays):
    """Return Rx2 continuous xy vertices, preserving the shared ray convention."""
    center = np.asarray(center_xy, dtype=np.float64)
    radii = np.asarray(rays, dtype=np.float64)
    if center.shape != (2,) or radii.ndim != 1 or len(radii) < 3:
        raise ValueError("Expected center shape (2,) and at least three ray lengths.")
    if not np.isfinite(center).all() or not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("Polygon center/rays must be finite, with nonnegative rays.")
    angles = np.arange(len(radii), dtype=np.float64) * (2 * np.pi / len(radii))
    return center[None] + radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))



def _polygon_crop(center_xy, rays, image_shape):
    """Return tight raster mask and native (x0,y0,x1,y1), without a full canvas."""
    height, width = map(int, image_shape)
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive.")
    vertices = polygon_vertices(center_xy, rays)
    radii = np.asarray(rays, dtype=np.float64)
    center = np.asarray(center_xy, dtype=np.float64)
    epsilon = 1e-7 * max(1.0, float(radii.max()))
    # Pixel centers (x+.5,y+.5), including polygon boundary within numerical
    # tolerance. Axis bounds are computed before allocating any pixel grid.
    x0 = max(0, int(np.ceil(vertices[:, 0].min() - 0.5 - epsilon)))
    y0 = max(0, int(np.ceil(vertices[:, 1].min() - 0.5 - epsilon)))
    x1 = min(width, int(np.floor(vertices[:, 0].max() - 0.5 + epsilon)) + 1)
    y1 = min(height, int(np.floor(vertices[:, 1].max() - 0.5 + epsilon)) + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), dtype=np.uint8), (x0, y0, x0, y0)
    py, px = np.mgrid[y0:y1, x0:x1]
    dx, dy = px.astype(np.float64) + 0.5 - center[0], py.astype(np.float64) + 0.5 - center[1]
    theta = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    step = 2 * np.pi / len(radii)
    sector = np.minimum(np.floor(theta / step).astype(np.int64), len(radii) - 1)
    delta = np.clip(theta - sector * step, 0, step)
    first, second = radii[sector], radii[(sector + 1) % len(radii)]
    denominator = second * np.sin(step - delta) + first * np.sin(delta)
    limit = np.divide(first * second * np.sin(step), denominator,
                      out=np.zeros_like(denominator), where=denominator > 1e-15)
    crop = (np.hypot(dx, dy) <= limit + epsilon).astype(np.uint8)
    return crop, (x0, y0, x1, y1)



def polygon_mask(center_xy, rays, image_shape):
    """Rasterize one radial instance into a uint8 HxW native-coordinate mask."""
    crop, (x0, y0, x1, y1) = _polygon_crop(center_xy, rays, image_shape)
    canvas = np.zeros(tuple(map(int, image_shape)), dtype=np.uint8)
    if crop.size:
        canvas[y0:y1, x0:x1] = crop
    return canvas

