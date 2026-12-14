"""Illumination-corrected object colour for the 2-class CCN data (cyst CCN: orange..dark brown, FEMALE-CCN: white..
yellow), used to classify the detections of a one-class (merged) detector.

Measurement as in ``tools/ccn_colour_spectrum.py`` (the feasibility study, AUC 0.956 for the polar index alone):
per object the median RGB of its mask with specular glints (brightest 5 % of the mask) dropped; the paper white field
of the photo from 64 px blocks (median colour of the brightest 10 % of non-object pixels, gaps filled from the
nearest block, then median + Gaussian smoothed); colour / paper * 0.9 -> CIE Lab ("flat-field Lab"). The raw Lab of
the same median colour is kept too, so the classifier sees 6 numbers. A logistic regression on standardised features
gives P(cyst).

The classifier is fitted on train-split GT masks only and applied to detected masks without reading any label.
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter

FEATURES = ('L_ff', 'a_ff', 'b_ff', 'L_raw', 'a_raw', 'b_raw')
OBJECT_SCORE_FOR_PAPER = .3      # detections at or above this base score are excluded from the paper estimate


def srgb_to_lab(rgb):
    """sRGB in [0, 1] (no upper clip: flat-field values may exceed 1) -> CIE Lab (D65)."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0, None)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def paper_field(a, objects, content, block=64):
    """Smooth estimate of the white paper colour at every pixel (H x W x 3, same scale as ``a``)."""
    height, width = a.shape[:2]
    gh, gw = -(-height // block), -(-width // block)
    field = np.full((gh, gw, 3), np.nan)
    usable = content & ~objects & (a.max(2) < .985)
    for i in range(gh):
        for j in range(gw):
            ok = usable[i * block:(i + 1) * block, j * block:(j + 1) * block]
            if ok.sum() < .1 * block * block:
                continue
            pixels = a[i * block:(i + 1) * block, j * block:(j + 1) * block][ok]
            value = pixels.max(1)
            field[i, j] = np.median(pixels[value >= np.percentile(value, 90)], axis=0)
    missing = np.isnan(field[..., 0])
    if missing.all():
        field[:] = 1.
    elif missing.any():
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        field = field[tuple(nearest)]
    field = np.stack([gaussian_filter(median_filter(field[..., k], size=3), 1.0) for k in range(3)], -1)
    return np.stack([np.asarray(Image.fromarray(field[..., k].astype(np.float32)).resize((gw * block, gh * block),
                                                                                         Image.BILINEAR))[:height, :width]
                     for k in range(3)], -1)


def content_mask(a):
    """False on black letterbox borders (rows/columns >= 90 % near-black); camera originals have none."""
    background = (a <= 12 / 255).all(2)
    rows, cols = np.where(background.mean(1) < .9)[0], np.where(background.mean(0) < .9)[0]
    content = np.zeros(background.shape, bool)
    if len(rows) and len(cols):
        content[rows.min():rows.max() + 1, cols.min():cols.max() + 1] = True
    return content


def photo_reference(rgb, objects):
    """Per-photo context for :func:`object_features`: (a, paper field, clipped pixels).

    ``objects`` is the union of object masks (GT on train, confident detections at inference); it is grown by
    ~6 px at 1280 width (the feasibility study's 13 px filter) so object rims do not leak into the paper estimate.
    """
    a = np.asarray(rgb, dtype=np.float32) / 255
    width = a.shape[1]
    side = 2 * int(round(6 * width / 1280)) + 1
    grown = cv2.dilate(np.asarray(objects, np.uint8), np.ones((side, side), np.uint8)) > 0
    field = paper_field(a, grown, content_mask(a))
    clipped = (a >= .98).all(2) | (a <= .02).all(2)
    return a, field, clipped


def min_pixels(width):
    """Smallest usable object area: 5 px at 640 width, scaled with the photo (the study's rule)."""
    return 5 * (width / 640) ** 2


def object_features(context, mask_crop, box):
    """6 colour numbers of one object, or None when too few unsaturated pixels remain.

    ``mask_crop`` is the boolean mask inside ``box`` = (x0, y0, x1, y1) in photo pixels.
    """
    a, field, clipped = context
    x0, y0, x1, y1 = (int(v) for v in box)
    inner = np.asarray(mask_crop, bool) & ~clipped[y0:y1, x0:x1]
    if inner.sum() < min_pixels(a.shape[1]):
        return None
    pixels = a[y0:y1, x0:x1][inner]
    value = pixels.max(1)
    pixels = pixels[value <= np.percentile(value, 95)]              # drop specular glints
    colour = np.median(pixels, axis=0)
    paper = np.median(field[y0:y1, x0:x1][inner], axis=0)
    return np.concatenate([srgb_to_lab(colour / np.maximum(paper, 1e-3) * .9), srgb_to_lab(colour)])


def polygon_crop(polygon, width, height):
    """(mask_crop, box) of one polygon given in photo pixels; None when it covers no pixel."""
    polygon = np.asarray(polygon, dtype=np.float64)
    x0, y0 = np.maximum(np.floor(polygon.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(polygon.max(0)).astype(int) + 1, [width, height])
    if x1 <= x0 or y1 <= y0:
        return None
    crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(crop, [np.round(polygon - [x0, y0]).astype(np.int32)], 1)
    return (crop > 0, (x0, y0, x1, y1)) if crop.any() else None


def rle_crop(rle):
    """(mask_crop, box) of one COCO RLE; None when empty."""
    from pycocotools import mask as mask_utils
    encoded = dict(rle)
    if isinstance(encoded['counts'], str):
        encoded['counts'] = encoded['counts'].encode('ascii')
    x, y, w, h = mask_utils.toBbox(encoded)
    if w <= 0 or h <= 0:
        return None
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    x1, y1 = int(math.ceil(x + w)), int(math.ceil(y + h))
    mask = mask_utils.decode(encoded)
    return mask[y0:y1, x0:x1] > 0, (x0, y0, x1, y1)


def union_of_rles(rles, height, width):
    union = np.zeros((height, width), bool)
    for rle in rles:
        crop = rle_crop(rle)
        if crop is not None:
            mask, (x0, y0, x1, y1) = crop
            union[y0:y1, x0:x1] |= mask
    return union


class ColourClassifier:
    """Standardised 6-feature logistic regression; P(class 0 = cyst). JSON round trip for the result bundle."""

    def __init__(self, mean, scale, coef, intercept, prior, report=None):
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.coef, self.intercept = np.asarray(coef, float), float(intercept)
        self.prior = float(prior)
        self.report = dict(report or {})

    @classmethod
    def fit(cls, features, is_cyst, groups=None, folds=5, seed=0):
        """Fit on all rows; also report a grouped (by photo) cross-validated AUC as a sanity check."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        x = np.asarray(features, float)
        y = np.asarray(is_cyst, int)
        mean, scale = x.mean(0), x.std(0) + 1e-9
        z = (x - mean) / scale
        model = LogisticRegression(max_iter=2000).fit(z, y)
        report = {'n': int(len(y)), 'n_cyst': int(y.sum()), 'features': list(FEATURES)}
        if groups is not None and len(set(groups)) >= folds and 0 < y.sum() < len(y):
            from sklearn.model_selection import GroupKFold
            out = np.zeros(len(y))
            for train, test in GroupKFold(n_splits=folds).split(z, y, groups):
                part = LogisticRegression(max_iter=2000).fit(z[train], y[train])
                out[test] = part.predict_proba(z[test])[:, 1]
            report['cv_auc_grouped_by_photo'] = float(roc_auc_score(y, out))
        report['train_auc'] = float(roc_auc_score(y, model.predict_proba(z)[:, 1])) if 0 < y.sum() < len(y) else None
        return cls(mean, scale, model.coef_[0], model.intercept_[0], y.mean(), report)

    def p_cyst(self, features):
        """P(cyst) per row; rows that are None (unmeasurable objects) get the train prior."""
        rows = list(features)
        out = np.full(len(rows), self.prior)
        known = [k for k, f in enumerate(rows) if f is not None]
        if known:
            z = (np.asarray([rows[k] for k in known], float) - self.mean) / self.scale
            out[known] = 1 / (1 + np.exp(-(z @ self.coef + self.intercept)))
        return out

    def to_json(self):
        return {'mean': self.mean.tolist(), 'scale': self.scale.tolist(), 'coef': self.coef.tolist(),
                'intercept': self.intercept, 'prior': self.prior, 'features': list(FEATURES), 'report': self.report}

    @classmethod
    def from_json(cls, data):
        if isinstance(data, str):
            data = json.loads(data)
        return cls(data['mean'], data['scale'], data['coef'], data['intercept'], data['prior'], data.get('report'))


def gt_colour_table(full_root, split='train', limit=None):
    """Colour features of every GT object of one split: (features, is_cyst, photo index, skipped count).

    Reads the original 2-class labels; nothing is changed.
    """
    from pathlib import Path
    from . import tiling as tl
    root = Path(full_root)
    paths = sorted(p for p in (root / split / 'images').iterdir() if p.suffix.lower() in tl.IMAGE_EXTENSIONS)
    if limit:
        paths = paths[:limit]
    features, is_cyst, groups, skipped = [], [], [], 0
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        height, width = rgb.shape[:2]
        objects = tl.read_yolo_polygons(root / split / 'labels' / f'{path.stem}.txt', width, height)
        crops = [polygon_crop(polygon, width, height) for _, polygon in objects]
        union = np.zeros((height, width), bool)
        for crop in crops:
            if crop is not None:
                mask, (x0, y0, x1, y1) = crop
                union[y0:y1, x0:x1] |= mask
        context = photo_reference(rgb, union)
        for (cls, _), crop in zip(objects, crops):
            value = None if crop is None else object_features(context, *crop)
            if value is None:
                skipped += 1
                continue
            features.append(value)
            is_cyst.append(int(cls == 0))
            groups.append(index)
    return np.asarray(features), np.asarray(is_cyst), np.asarray(groups), skipped
