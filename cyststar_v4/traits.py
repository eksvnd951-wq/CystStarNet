"""Per-instance phenotypes from instance masks: paper-referenced colour, a continuous colour gradient,
and morphometrics (size, elongation, lemon shape).

Colour. Every shot contains the white filter paper. Its clean, brightest pixels give the camera white
point (removes white balance and exposure); the paper luminance just around a body removes the
eyepiece vignetting. Body colour is the median CIELAB of the slightly eroded mask without specular
highlights. HSV hue is not used: dark, low-chroma cysts have an unstable hue, and the brown -> black
part of the series is a lightness/chroma change rather than a hue change.

Gradient. A piecewise-linear path through CIELAB from the lightest stage (white/pale-yellow female)
to the darkest (brown-black cyst). Each body is projected onto the path: ``t`` in [0, 1] plus its
distance from the path (large = colour off the female -> cyst axis). Anchors come from reference
specimens of named stages (``Gradient.from_references``) or, before references exist, from the data
(``Gradient.from_data``: per-lightness-quantile medians, provisional names Q1..Qk).

Morphology. From the binary mask in native pixels (or um with ``um_per_px``): area, smoothed
perimeter, Feret length and the width perpendicular to it, L/W, moment-ellipse axes, circularity,
solidity, ellipse IoU, pole protrusion beyond the moment ellipse (neck + vulval cone: lemon index),
pole asymmetry, and normalised elliptic Fourier descriptors (Kuhl & Giardina 1982). Bodies touching
the field-of-view edge or another body are flagged; exclude them from shape statistics. Photographs
are 2-D projections, so report distributions rather than per-object certainty.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

PAPER_TARGET = .80          # linear reflectance assigned to clean paper (L* about 91.7)
SPECULAR_L = 85.            # normalised body pixels brighter than this are glare
VALID_LUMINANCE = .08       # darker pixels: letterbox bars and the unlit surround of the field
LUMA = np.array([.2126, .7152, .0722], np.float32)
SCHEMA = 'cyststar_v4.traits.v1'


def srgb_to_linear(rgb):
    x = np.asarray(rgb, np.float32) / 255.
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_lab(lin):
    lin = np.asarray(lin, np.float32)
    flat = np.clip(lin.reshape(-1, 3), 0, 1)
    srgb = np.where(flat <= .0031308, flat * 12.92, 1.055 * np.power(flat, 1 / 2.4) - .055).astype(np.float32)
    return cv2.cvtColor(srgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(lin.shape)


def lab_to_srgb8(lab):
    lab = np.asarray(lab, np.float32).reshape(-1, 1, 3)
    return np.clip(np.rint(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).reshape(-1, 3) * 255), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------- colour
def paper_white(lin):
    """Camera white point: median linear RGB of the brightest quartile of illuminated pixels (clean paper)."""
    lum = lin @ LUMA
    valid = lum > VALID_LUMINANCE
    if int(valid.sum()) < 100:
        raise ValueError('Too few illuminated pixels to estimate the paper white point')
    values, lums = lin[valid], lum[valid]
    return np.median(values[lums >= np.quantile(lums, .75)], axis=0).astype(np.float32)


def field_of_view(lin, white, fraction=.25, sigma=None):
    """Illuminated field (eyepiece circle or whole frame, minus letterbox bars) as a convex region.

    Dense dark debris must not carve notches into the field, so the lit area is smoothed at ~3 % of
    the image size and replaced by the convex hull of its largest component.
    """
    lum = lin @ LUMA
    sigma = sigma or max(8., .03 * min(lum.shape))
    smooth = cv2.GaussianBlur(lum, (0, 0), sigma)
    field = (smooth > fraction * float(white @ LUMA)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(field, connectivity=8)
    if n <= 1:
        return np.zeros(lum.shape, bool)
    region = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(contours))
    filled = np.zeros_like(region)
    cv2.fillConvexPoly(filled, hull, 1)
    return filled.astype(bool)


def _local_paper_luminance(lum, ring, dy, dx, fallback, sectors=8):
    """Paper luminance at the body: paper is the brightest material in each direction (stains and debris
    are darker), and the median over directions cancels a smooth vignetting gradient across the ring."""
    if int(ring.sum()) < 30:
        return fallback
    angle = (np.arctan2(dy, dx)[ring] + np.pi) / (2 * np.pi) * sectors
    values = lum[ring]
    per_sector = [float(np.quantile(values[np.floor(angle) == s], .75)) for s in range(sectors)
                  if int((np.floor(angle) == s).sum()) >= 5]
    return float(np.median(per_sector)) if len(per_sector) >= sectors // 2 else float(np.quantile(values, .9))


def body_color(lin, mask, white, blocked=None):
    """Median paper-normalised CIELAB of the body (eroded mask, glare removed)."""
    mask = np.asarray(mask, bool)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('Empty instance mask')
    radius = math.sqrt(len(xs) / math.pi)
    cy, cx = ys.mean(), xs.mean()
    h, w = mask.shape
    r_in, r_out = 1.6 * radius + 2, 4. * radius + 10
    y0, y1 = max(0, int(cy - r_out)), min(h, int(cy + r_out) + 1)
    x0, x1 = max(0, int(cx - r_out)), min(w, int(cx + r_out) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(yy + .5 - (cy + .5), xx + .5 - (cx + .5))
    lum = lin[y0:y1, x0:x1] @ LUMA
    ring = (distance >= r_in) & (distance <= r_out) & (lum > VALID_LUMINANCE)
    if blocked is not None:
        ring &= ~np.asarray(blocked, bool)[y0:y1, x0:x1]
    white_y = float(white @ LUMA)
    local_y = _local_paper_luminance(lum, ring, yy - cy, xx - cx, white_y)
    local_white = white * (local_y / white_y)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if int(inner.sum()) < 8:
        inner = mask
    lab = linear_to_lab(lin[inner] / local_white * PAPER_TARGET)
    glare = lab[:, 0] > SPECULAR_L
    body = lab[~glare] if int((~glare).sum()) >= 5 else lab
    L, a, b = (float(v) for v in np.median(body, axis=0))
    return {'L': L, 'a': a, 'b': b, 'chroma': math.hypot(a, b), 'hue_deg': math.degrees(math.atan2(b, a)) % 360,
            'L_p10': float(np.percentile(body[:, 0], 10)), 'L_p90': float(np.percentile(body[:, 0], 90)),
            'specular_fraction': float(glare.mean()), 'local_paper_relative': local_y / white_y,
            'n_color_pixels': int(len(body))}


# --------------------------------------------------------------------------------------- gradient
class Gradient:
    """Piecewise-linear colour path in CIELAB, ordered light (t=0) -> dark (t=1)."""

    def __init__(self, names, anchors, source='custom'):
        self.names = [str(name) for name in names]
        self.anchors = np.asarray(anchors, np.float64)
        self.source = str(source)
        if self.anchors.ndim != 2 or self.anchors.shape[1] != 3 or len(self.anchors) < 2:
            raise ValueError('A gradient needs at least two CIELAB anchors')
        if len(self.names) != len(self.anchors):
            raise ValueError('One name per anchor is required')
        self._lengths = np.linalg.norm(np.diff(self.anchors, axis=0), axis=1)
        if (self._lengths <= 1e-9).any():
            raise ValueError('Consecutive anchors must differ')
        self._cumulative = np.concatenate([[0.], np.cumsum(self._lengths)])
        self.positions = self._cumulative / self._cumulative[-1]

    def project(self, lab):
        """(t, distance): position along the path in [0, 1] and CIELAB distance (dE76) from it."""
        lab = np.atleast_2d(np.asarray(lab, np.float64))
        best_t, best_d = np.zeros(len(lab)), np.full(len(lab), np.inf)
        for i, (start, stop, length) in enumerate(zip(self.anchors[:-1], self.anchors[1:], self._lengths)):
            direction = stop - start
            s = np.clip((lab - start) @ direction / length ** 2, 0, 1)
            d = np.linalg.norm(lab - (start + s[:, None] * direction), axis=1)
            better = d < best_d
            best_d[better] = d[better]
            best_t[better] = (self._cumulative[i] + s[better] * length) / self._cumulative[-1]
        return best_t, best_d

    def stage_index(self, t):
        """Nearest anchor along the path; boundaries lie halfway between anchor positions."""
        t = np.atleast_1d(np.asarray(t, np.float64))
        return np.argmin(np.abs(t[:, None] - self.positions[None]), axis=1)

    def boundaries(self):
        return ((self.positions[:-1] + self.positions[1:]) / 2).tolist()

    def describe(self, lab):
        t, d = self.project(lab)
        index = self.stage_index(t)
        return [{'gradient_t': float(ti), 'gradient_distance': float(di), 'stage_index': int(k),
                 'stage_name': self.names[int(k)]} for ti, di, k in zip(t, d, index)]

    def colors(self, n=256):
        """sRGB colours along the path (paper-normalised), for colour bars."""
        t = np.linspace(0, 1, n) * self._cumulative[-1]
        segment = np.clip(np.searchsorted(self._cumulative, t, side='right') - 1, 0, len(self._lengths) - 1)
        s = (t - self._cumulative[segment]) / self._lengths[segment]
        lab = self.anchors[segment] + s[:, None] * (self.anchors[segment + 1] - self.anchors[segment])
        return lab_to_srgb8(lab)

    def to_json(self):
        return {'schema': 'cyststar_v4.gradient.v1', 'names': self.names, 'anchors_lab': self.anchors.tolist(),
                'positions': self.positions.tolist(), 'boundaries': self.boundaries(), 'source': self.source,
                'space': 'CIELAB (D65), paper-normalised; distance = dE76'}

    @classmethod
    def from_json(cls, data):
        if data.get('schema') != 'cyststar_v4.gradient.v1':
            raise ValueError('Unsupported gradient file')
        return cls(data['names'], data['anchors_lab'], data.get('source', 'file'))

    @classmethod
    def from_references(cls, labs, stages, names):
        """Anchors = median colour of reference bodies per named stage (``names`` ordered light -> dark)."""
        labs, stages = np.asarray(labs, np.float64), np.asarray(stages)
        anchors = []
        for name in names:
            members = labs[stages == name]
            if not len(members):
                raise ValueError(f'No reference bodies for stage {name!r}')
            anchors.append(np.median(members, axis=0))
        return cls(names, anchors, source=f'references (n={len(labs)})')

    @classmethod
    def from_data(cls, labs, n_anchors=5):
        """Provisional path: medians of the bodies in equal-count lightness bins, light -> dark."""
        labs = np.asarray(labs, np.float64)
        if len(labs) < 2 * n_anchors:
            raise ValueError('Too few bodies for a data-derived gradient')
        ordered = labs[np.argsort(-labs[:, 0], kind='stable')]
        anchors = [np.median(part, axis=0) for part in np.array_split(ordered, n_anchors)]
        return cls([f'Q{k + 1}' for k in range(n_anchors)], anchors, source=f'data quantiles (n={len(labs)}, provisional)')


# ------------------------------------------------------------------------------------- morphology
def _largest_contour(mask):
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('Empty instance mask')
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)


def _smooth_closed(points, window=5):
    if len(points) < 2 * window:
        return points
    half = window // 2
    padded = np.concatenate([points[-half:], points, points[:half]])
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, k], kernel, mode='valid') for k in range(2)], axis=1)


def _corner_hull(contour):
    """Convex hull of the boundary pixels' corners: exact outer extent of the pixel set."""
    offsets = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    corners = (contour[:, None, :] + .5 + offsets[None]).reshape(-1, 2)
    return cv2.convexHull(corners.astype(np.float32))[:, 0, :].astype(np.float64)


def elliptic_fourier(contour, order=10, normalize=True):
    """Elliptic Fourier coefficients (order x [a, b, c, d]) of a closed contour (Kuhl & Giardina 1982)."""
    points = np.asarray(contour, np.float64)
    steps = np.diff(np.vstack([points, points[:1]]), axis=0)
    dt = np.hypot(steps[:, 0], steps[:, 1])
    keep = dt > 0
    steps, dt = steps[keep], dt[keep]
    t = np.concatenate([[0.], np.cumsum(dt)])
    period = t[-1]
    phi = 2 * np.pi * t / period
    coeffs = np.zeros((order, 4))
    for n in range(1, order + 1):
        const = period / (2 * n * n * np.pi * np.pi)
        dcos = np.cos(n * phi[1:]) - np.cos(n * phi[:-1])
        dsin = np.sin(n * phi[1:]) - np.sin(n * phi[:-1])
        coeffs[n - 1] = const * np.array([np.sum(steps[:, 0] / dt * dcos), np.sum(steps[:, 0] / dt * dsin),
                                          np.sum(steps[:, 1] / dt * dcos), np.sum(steps[:, 1] / dt * dsin)])
    return _normalize_efd(coeffs) if normalize else coeffs


def _normalize_efd(coeffs):
    """Starting-point, rotation and size normalisation (as in pyefd.normalize_efd)."""
    a1, b1, c1, d1 = coeffs[0]
    theta = .5 * np.arctan2(2 * (a1 * b1 + c1 * d1), a1 ** 2 - b1 ** 2 + c1 ** 2 - d1 ** 2)
    out = np.zeros_like(coeffs)
    for n in range(1, len(coeffs) + 1):
        rotation = np.array([[np.cos(n * theta), -np.sin(n * theta)], [np.sin(n * theta), np.cos(n * theta)]])
        out[n - 1] = (coeffs[n - 1].reshape(2, 2) @ rotation).ravel()
    psi = np.arctan2(out[0, 2], out[0, 0])
    rotation = np.array([[np.cos(psi), np.sin(psi)], [-np.sin(psi), np.cos(psi)]])
    for n in range(len(out)):
        out[n] = (rotation @ out[n].reshape(2, 2)).ravel()
    return out / abs(out[0, 0])


def morphometrics(mask, um_per_px=None, efd_order=10):
    """Shape and size of one body; lengths in px (or um when ``um_per_px`` is given)."""
    mask = np.asarray(mask, bool)
    area = int(mask.sum())
    if area < 5:
        raise ValueError('Mask too small for morphometrics')
    contour = _largest_contour(mask)
    smooth = _smooth_closed(contour)
    perimeter = float(np.sum(np.hypot(*np.diff(np.vstack([smooth, smooth[:1]]), axis=0).T)))
    # Circularity from one polygon (area and perimeter of the same smoothed outline): a disc gives ~1.
    outline_area = float(cv2.contourArea(smooth.astype(np.float32)))
    hull = _corner_hull(contour)
    gaps = hull[:, None, :] - hull[None, :, :]
    distances = np.hypot(gaps[..., 0], gaps[..., 1])
    i, j = np.unravel_index(int(np.argmax(distances)), distances.shape)
    length = float(distances[i, j])
    axis = (hull[j] - hull[i]) / length
    normal = np.array([-axis[1], axis[0]])
    width = float(np.ptp(hull @ normal))
    edges = np.roll(hull, -1, axis=0) - hull
    edge_norms = np.hypot(edges[:, 0], edges[:, 1])
    min_feret = min(float(np.ptp(hull @ (np.array([-e[1], e[0]]) / n))) for e, n in zip(edges, edge_norms) if n > 0)
    ys, xs = np.nonzero(mask)
    centers = np.stack([xs + .5, ys + .5], axis=1)
    centroid = centers.mean(axis=0)
    covariance = np.cov(centers.T, bias=True) + np.eye(2) / 12.          # pixel-area correction
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major_axis = eigenvectors[:, 1]
    a, b = 2 * math.sqrt(eigenvalues[1]), 2 * math.sqrt(max(eigenvalues[0], 1e-9))
    x0 = min(int(math.floor(centroid[0] - a - 2)), int(xs.min()))
    y0 = min(int(math.floor(centroid[1] - a - 2)), int(ys.min()))
    x1 = max(int(math.ceil(centroid[0] + a + 2)), int(xs.max()) + 1)
    y1 = max(int(math.ceil(centroid[1] + a + 2)), int(ys.max()) + 1)
    gy, gx = np.mgrid[y0:y1, x0:x1]
    offset = np.stack([gx + .5 - centroid[0], gy + .5 - centroid[1]], axis=-1)
    inside = ((offset @ major_axis) / a) ** 2 + ((offset @ np.array([-major_axis[1], major_axis[0]])) / b) ** 2 <= 1
    padded = np.zeros(inside.shape, bool)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(mask.shape[0], y1), min(mask.shape[1], x1)
    padded[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    union = int((inside | padded).sum())
    ellipse_iou = float((inside & padded).sum()) / union if union else 0.
    projection = (hull - centroid) @ major_axis
    extent_plus, extent_minus = float(projection.max()), float(-projection.min())
    scale = float(um_per_px) if um_per_px else 1.
    return {'units': 'um' if um_per_px else 'px', 'area': area * scale ** 2, 'perimeter': perimeter * scale,
            'equivalent_diameter': 2 * math.sqrt(area / math.pi) * scale, 'length_feret': length * scale,
            'width_perpendicular': width * scale, 'width_min_feret': min_feret * scale,
            'length_width_ratio': length / width if width > 0 else float('nan'),
            'ellipse_major': 2 * a * scale, 'ellipse_minor': 2 * b * scale, 'ellipse_iou': ellipse_iou,
            'pole_protrusion': (extent_plus + extent_minus) / (2 * a) - 1,
            'pole_asymmetry': abs(extent_plus - extent_minus) / (extent_plus + extent_minus),
            'circularity': 4 * math.pi * outline_area / perimeter ** 2 if perimeter > 0 else float('nan'),
            'solidity': area / max(float(cv2.contourArea(hull.astype(np.float32))), 1e-9),
            'orientation_deg': math.degrees(math.atan2(major_axis[1], major_axis[0])) % 180,
            'efd': elliptic_fourier(contour, efd_order).tolist()}


def instance_flags(masks, fov=None, margin=2):
    """Per body: touches the image border, the field-of-view edge, or another body (shape unreliable)."""
    masks = np.asarray(masks, bool)
    h, w = masks.shape[1:]
    kernel = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
    boxes = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        boxes.append((max(0, xs.min() - margin), max(0, ys.min() - margin),
                      min(w, xs.max() + margin + 1), min(h, ys.max() + margin + 1)))
    flags = []
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        mask = masks[k]
        grown = cv2.dilate(mask[y0:y1, x0:x1].astype(np.uint8), kernel).astype(bool)   # window includes the margin
        border = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        edge = border or (fov is not None and bool((grown & ~fov[y0:y1, x0:x1]).any()))
        touching = any(bx0 < x1 and x0 < bx1 and by0 < y1 and y0 < by1 and bool((grown & masks[j][y0:y1, x0:x1]).any())
                       for j, (bx0, by0, bx1, by1) in enumerate(boxes) if j != k)
        flags.append({'touches_image_border': border, 'touches_field_edge': edge, 'touches_other_body': touching,
                      'shape_reliable': not (edge or touching)})
    return flags


def measure_instances(rgb, masks, classes=None, gradient=None, um_per_px=None, efd_order=10):
    """Colour, gradient position, morphometrics and reliability flags for every body in one image."""
    rgb = np.asarray(rgb)
    masks = np.asarray(masks, bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or (len(masks) and masks.shape[1:] != rgb.shape[:2]):
        raise ValueError('Expected HxWx3 RGB and NxHxW masks of the same size')
    lin = srgb_to_linear(rgb)
    white = paper_white(lin)
    fov = field_of_view(lin, white)
    union = masks.any(axis=0) if len(masks) else np.zeros(rgb.shape[:2], bool)
    blocked = cv2.dilate(union.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    flags = instance_flags(masks, fov) if len(masks) else []
    rows = []
    for k, mask in enumerate(masks):
        row = {'index': k, 'class': None if classes is None else classes[k]}
        row.update(body_color(lin, mask, white, blocked))
        row.update(flags[k])
        try:
            shape = morphometrics(mask, um_per_px, efd_order)
            row.update({f'shape_{key}': value for key, value in shape.items()})
            row['shape_error'] = None
        except ValueError as error:          # e.g. a few-pixel annotation: keep the body, skip its shape
            row.update(shape_error=str(error), shape_reliable=False)
        if gradient is not None:
            row.update(gradient.describe([[row['L'], row['a'], row['b']]])[0])
        rows.append(row)
    image = {'paper_white_linear': white.tolist(), 'paper_lab_uncorrected': linear_to_lab(white[None])[0].tolist(),
             'field_of_view_fraction': float(fov.mean()), 'n_bodies': len(rows)}
    return rows, image


# --------------------------------------------------------------------------------- dataset report
CSV_EXCLUDE = {'shape_efd'}


def write_rows(rows, path):
    columns = list(dict.fromkeys(key for row in rows for key in row if key not in CSV_EXCLUDE))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def gradient_strip(crops, gradient, path, n=60, cell=64):
    """Bodies ordered by gradient position under a colour bar of the path (paper-normalised colours)."""
    from PIL import Image, ImageDraw
    ordered = sorted(crops, key=lambda item: item[0])
    picks = [ordered[int(i)] for i in np.linspace(0, len(ordered) - 1, min(n, len(ordered)))]
    columns = 15
    rows_n = math.ceil(len(picks) / columns)
    width = columns * cell
    canvas = Image.new('RGB', (width, 70 + rows_n * (cell + 14)), 'white')
    bar = np.repeat(gradient.colors(width)[None], 24, axis=0)
    canvas.paste(Image.fromarray(bar), (0, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f'gradient ({gradient.source}); t = 0 light -> 1 dark', fill='black')
    for name, position in zip(gradient.names, gradient.positions):
        x = int(position * (width - 1))
        draw.line([(x, 46), (x, 52)], fill='black')
        draw.text((min(max(0, x - 8), width - 30), 52), name, fill='black')
    for k, (t, crop) in enumerate(picks):
        tile = Image.fromarray(crop)
        tile.thumbnail((cell, cell))
        x, y = (k % columns) * cell, 70 + (k // columns) * (cell + 14)
        canvas.paste(tile, (x, y))
        draw.text((x + 2, y + cell), f't={t:.2f}', fill='black')
    canvas.save(path)


def _crop(rgb, mask, pad_ratio=.6):
    ys, xs = np.nonzero(mask)
    pad = int(pad_ratio * max(np.ptp(xs), np.ptp(ys))) + 6
    y0, y1 = max(0, ys.min() - pad), min(rgb.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(rgb.shape[1], xs.max() + pad + 1)
    return rgb[y0:y1, x0:x1].copy()


def summarize(rows, key):
    values = np.array([row[key] for row in rows if row.get(key) is not None and np.isfinite(row[key])], np.float64)
    if not len(values):
        return None
    return {f'p{q}': float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95)} | {'n': int(len(values))}


def measure_dataset(data_dir, out_dir, splits=('train', 'valid', 'test'), gradient=None, um_per_px=None,
                    class_names=None, n_anchors=5):
    """Measure every annotated body of a YOLO-polygon dataset; fit a provisional gradient if none is given."""
    from cyststar_v2.data import CystDataset
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, images, crops = [], [], []
    for split in splits:
        ds = CystDataset(data_dir, split)
        for index, record in enumerate(ds.records):
            rgb, masks = ds.read_raw(index)
            names = [class_names[0] if class_names else 'cyst'] * len(masks)
            image_rows, image = measure_instances(rgb, masks, names, None, um_per_px)
            images.append({'split': split, 'file_name': record['file_name'], **image})
            for row, mask in zip(image_rows, masks):
                rows.append({'split': split, 'file_name': record['file_name'], 'image_id': int(record['image_id']), **row})
                crops.append(_crop(rgb, mask))
    labs = np.array([[row['L'], row['a'], row['b']] for row in rows])
    if gradient is None:
        gradient = Gradient.from_data(labs, n_anchors)
    for row, described in zip(rows, gradient.describe(labs)):
        row.update(described)
    write_rows(rows, out_dir / 'traits.csv')
    (out_dir / 'gradient.json').write_text(json.dumps(gradient.to_json(), indent=2) + '\n', encoding='utf-8')
    (out_dir / 'efd.json').write_text(json.dumps([{'file_name': r['file_name'], 'index': r['index'],
                                                    'efd': r.get('shape_efd')} for r in rows]) + '\n', encoding='utf-8')
    gradient_strip([(row['gradient_t'], crop) for row, crop in zip(rows, crops)], gradient, out_dir / 'gradient_strip.png')
    reliable = [row for row in rows if row['shape_reliable']]
    summary = {'schema': SCHEMA, 'data_dir': str(Path(data_dir).resolve()), 'splits': list(splits), 'n_bodies': len(rows),
               'n_shape_reliable': len(reliable), 'units': 'um' if um_per_px else 'px', 'gradient': gradient.to_json(),
               'colour': {key: summarize(rows, key) for key in ('L', 'chroma', 'hue_deg', 'specular_fraction', 'gradient_t',
                                                                'gradient_distance')},
               'stage_counts': {name: sum(row['stage_name'] == name for row in rows) for name in gradient.names},
               'shape_reliable_bodies': {key: summarize(reliable, f'shape_{key}') for key in
                                         ('equivalent_diameter', 'length_feret', 'width_perpendicular', 'length_width_ratio',
                                          'ellipse_iou', 'pole_protrusion', 'pole_asymmetry', 'circularity', 'solidity')},
               'paper_lab_uncorrected': {axis: summarize([{'v': image['paper_lab_uncorrected'][k]} for image in images], 'v')
                                         for k, axis in enumerate(('L', 'a', 'b'))},
               'flags': {key: sum(bool(row[key]) for row in rows) for key in
                         ('touches_image_border', 'touches_field_edge', 'touches_other_body')} |
                        {'shape_error': sum(row.get('shape_error') is not None for row in rows)}}
    reliable_t = np.array([row['gradient_t'] for row in reliable])
    reliable_size = np.array([row['shape_equivalent_diameter'] for row in reliable])
    reliable_lw = np.array([row['shape_length_width_ratio'] for row in reliable])
    if len(reliable) > 10:
        from scipy.stats import spearmanr
        summary['associations_spearman'] = {
            'gradient_t_vs_equivalent_diameter': float(spearmanr(reliable_t, reliable_size).statistic),
            'gradient_t_vs_length_width_ratio': float(spearmanr(reliable_t, reliable_lw).statistic)}
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description='Measure colour gradient and morphometrics of annotated bodies.')
    parser.add_argument('--data', required=True, help='YOLO polygon dataset root (train/valid/test)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'valid', 'test'])
    parser.add_argument('--gradient', default=None, help='gradient.json from reference specimens (default: provisional from data)')
    parser.add_argument('--um-per-px', type=float, default=None, help='stage-micrometer calibration at the imaging zoom')
    parser.add_argument('--anchors', type=int, default=5)
    args = parser.parse_args(argv)
    gradient = Gradient.from_json(json.loads(Path(args.gradient).read_text(encoding='utf-8'))) if args.gradient else None
    summary = measure_dataset(args.data, args.out, args.splits, gradient, args.um_per_px, n_anchors=args.anchors)
    print(json.dumps({key: summary[key] for key in ('n_bodies', 'n_shape_reliable', 'stage_counts', 'flags')}, ensure_ascii=False))
    return summary


if __name__ == '__main__':
    main()
