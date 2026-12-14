"""Statistics behind the CCN figures: photo-bootstrap COCO AP, count agreement, outcomes and recall by size.

COCO AP by photo: ``per_image_terms`` repeats pycocotools' segm matching for each photo and class (detections sorted
by score with a stable sort and cut to maxDets, each matched to the unmatched label of highest IoU >= t), and
``precision_curves`` repeats ``COCOeval.accumulate`` (101-point interpolated precision). On all photos this
reproduces ``tiling.coco_evaluate`` exactly; on a resample of photos (with replacement) it gives the AP of that
resample, which is what the photo bootstrap needs. Valid photos are the unit of resampling because objects within
a photo share lighting, density and annotator.
"""
import numpy as np
from pycocotools import mask as mask_utils

from . import tiling as tl

IOU_THRESHOLDS = np.linspace(.5, .95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


def per_image_terms(images, n_classes, max_dets=100, iou_thresholds=IOU_THRESHOLDS):
    """terms[c][i] = (scores [D], true positive [T, D], labels) of class c in photo i."""
    terms = [[None] * len(images) for _ in range(n_classes)]
    for i, im in enumerate(images):
        h, w = im['height'], im['width']
        gts, dts = [[] for _ in range(n_classes)], [[] for _ in range(n_classes)]
        for cls, poly in im['gt']:
            if len(poly) < 3:
                continue
            r = tl.polygon_rle(poly, h, w)
            if float(mask_utils.area(r)) > 0:
                gts[int(cls)].append(r)
        for d in im['dets']:
            r = tl.det_rle(d, h, w)
            if r is not None and float(mask_utils.area(r)) > 0:
                dts[int(d['cls'])].append((float(d['score']), r))
        for c in range(n_classes):
            order = np.argsort([-s for s, _ in dts[c]], kind='mergesort')[:max_dets]
            scores = np.array([dts[c][k][0] for k in order], float)
            labels = gts[c]
            tp = np.zeros((len(iou_thresholds), len(order)), bool)
            if len(order) and labels:
                ious = np.asarray(mask_utils.iou([dts[c][k][1] for k in order], labels, [0] * len(labels)),
                                  float).reshape(len(order), len(labels))
                for t, threshold in enumerate(iou_thresholds):
                    taken = np.zeros(len(labels), bool)
                    for d in range(len(order)):
                        best, m = min(threshold, 1 - 1e-10), -1
                        for j in range(len(labels)):
                            if taken[j] or ious[d, j] < best:
                                continue
                            best, m = ious[d, j], j
                        if m >= 0:
                            taken[m], tp[t, d] = True, True
            terms[c][i] = (scores, tp, len(labels))
    return terms


def precision_curves(class_terms, photos):
    """Interpolated precision [T, 101] of one class over the given photo indices (repeats allowed); None if no label."""
    parts = [class_terms[i] for i in photos]
    n_labels = sum(p[2] for p in parts)
    if n_labels == 0:
        return None
    scores = np.concatenate([p[0] for p in parts])
    tp = np.concatenate([p[1] for p in parts], axis=1)
    order = np.argsort(-scores, kind='mergesort')
    tp = tp[:, order]
    tps = np.cumsum(tp, axis=1, dtype=float)
    fps = np.cumsum(~tp, axis=1, dtype=float)
    recall = tps / n_labels
    precision = tps / (tps + fps + np.spacing(1))
    precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    out = np.zeros((tp.shape[0], len(RECALL_POINTS)))
    for t in range(tp.shape[0]):
        index = np.searchsorted(recall[t], RECALL_POINTS, side='left')
        ok = index < recall.shape[1]
        out[t, ok] = precision[t, index[ok]]
    return out


def summary(terms, photos, class_names):
    """mAP50, mAP75, mAP50_95 and per-class AP50 / AP50_95 over the given photos (COCO definitions)."""
    curves = [precision_curves(class_terms, photos) for class_terms in terms]
    present = [c for c in curves if c is not None]
    if not present:
        return None
    stack = np.stack(present)                                   # [K, T, R]
    out = {'mAP50': float(stack[:, 0].mean()), 'mAP75': float(stack[:, 5].mean()), 'mAP50_95': float(stack.mean())}
    for name, c in zip(class_names, curves):
        out[f'{name}_AP50'] = float('nan') if c is None else float(c[0].mean())
        out[f'{name}_AP50_95'] = float('nan') if c is None else float(c.mean())
    return out


def bootstrap(terms_by_model, n_photos, class_names, n_boot=2000, seed=0):
    """Photo bootstrap with the same resamples for every model: {model: {metric: array [n_boot]}}."""
    rng = np.random.default_rng(seed)
    resamples = rng.integers(0, n_photos, size=(n_boot, n_photos))
    out = {}
    for model, terms in terms_by_model.items():
        rows = [summary(terms, photos, class_names) for photos in resamples]
        out[model] = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    return out


def interval(values, level=.95):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    lo, hi = np.percentile(values, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def paired_difference(boot_a, boot_b, point_a, point_b):
    """A - B from paired resamples: estimate, 95% percentile CI and the share of resamples with A <= B."""
    diff = np.asarray(boot_a) - np.asarray(boot_b)
    lo, hi = interval(diff)
    return {'difference': float(point_a - point_b), 'ci95': [lo, hi], 'share_not_above_zero': float(np.mean(diff <= 0))}


# ---------------------------------------------------------------- counts

def photo_counts(images, thresholds, class_names):
    """[(labels per class), (counted detections per class)] per photo at the per-class count thresholds."""
    rows = []
    for im in images:
        labels = [sum(int(c) == k for c, _ in im['gt']) for k in range(len(class_names))]
        counted = [sum(int(d['cls']) == k and d['score'] >= thresholds[name] for d in im['dets'])
                   for k, name in enumerate(class_names)]
        rows.append((labels, counted))
    return rows


def count_agreement(manual, predicted):
    """Agreement of per-photo counts: OLS of predicted on manual, r, Lin's CCC, errors and Bland-Altman limits."""
    from scipy import stats
    x, y = np.asarray(manual, float), np.asarray(predicted, float)
    n = len(x)
    diff = y - x
    nan = float('nan')
    denominator = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    ccc = 2 * np.cov(x, y, bias=True)[0, 1] / denominator if denominator > 0 else nan
    sd = diff.std(ddof=1) if n > 1 else nan
    out = {'pearson_r': nan, 'r2': nan, 'p_value': nan, 'spearman_rho': nan, 'spearman_p': nan, 'slope': nan,
           'slope_ci95': [nan, nan], 'intercept': nan, 'intercept_ci95': [nan, nan], 'deming_slope': nan,
           'deming_intercept': nan, 'deming_slope_ci95': [nan, nan], 'deming_intercept_ci95': [nan, nan]}
    if n > 2 and x.std() > 0 and y.std() > 0:                       # regression undefined for constant counts
        fit = stats.linregress(x, y)
        t = stats.t.ppf(.975, n - 2)
        rho, rho_p = stats.spearmanr(x, y)
        out = {'pearson_r': float(fit.rvalue), 'r2': float(fit.rvalue ** 2), 'p_value': float(fit.pvalue),
               'spearman_rho': float(rho), 'spearman_p': float(rho_p), 'slope': float(fit.slope),
               'slope_ci95': [float(fit.slope - t * fit.stderr), float(fit.slope + t * fit.stderr)],
               'intercept': float(fit.intercept),
               'intercept_ci95': [float(fit.intercept - t * fit.intercept_stderr),
                                  float(fit.intercept + t * fit.intercept_stderr)], **deming_bootstrap(x, y)}
    return {'n_photos': n, 'manual_total': int(x.sum()), 'predicted_total': int(y.sum()),
            'manual_mean': float(x.mean()), 'predicted_mean': float(y.mean()), **out,
            'mae': float(np.abs(diff).mean()), 'rmse': float(np.sqrt((diff ** 2).mean())),
            'rrmse': float(np.sqrt((diff ** 2).mean()) / x.mean()) if x.mean() else float('nan'),
            'ccc': float(ccc), 'bias': float(diff.mean()),
            'loa95': [float(diff.mean() - 1.96 * sd), float(diff.mean() + 1.96 * sd)]}


def deming(x, y, ratio=1.):
    """Deming regression of y on x (error-variance ratio var(y error) / var(x error) = ``ratio``): slope, intercept."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sxx, syy = x.var(ddof=1), y.var(ddof=1)
    sxy = np.cov(x, y, ddof=1)[0, 1]
    if sxy == 0:
        return float('nan'), float('nan')
    slope = (syy - ratio * sxx + np.sqrt((syy - ratio * sxx) ** 2 + 4 * ratio * sxy ** 2)) / (2 * sxy)
    return float(slope), float(y.mean() - slope * x.mean())


def deming_bootstrap(x, y, n_boot=2000, seed=0):
    """Deming slope and intercept with 95% photo-bootstrap percentile intervals."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, intercept = deming(x, y)
    rng = np.random.default_rng(seed)
    draws = np.array([deming(x[s], y[s]) for s in rng.integers(0, len(x), size=(n_boot, len(x)))])
    ok = np.isfinite(draws).all(1)
    return {'deming_slope': slope, 'deming_intercept': intercept,
            'deming_slope_ci95': list(interval(draws[ok, 0])) if ok.any() else [float('nan')] * 2,
            'deming_intercept_ci95': list(interval(draws[ok, 1])) if ok.any() else [float('nan')] * 2}


def holm(p_values):
    """Holm-adjusted p-values (same order as given)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1., running)
    return adjusted.tolist()


def wilcoxon_abs_errors(errors_a, errors_b):
    """Paired two-sided Wilcoxon signed-rank test on per-photo absolute count errors (zero differences dropped)."""
    from scipy import stats
    a, b = np.asarray(errors_a, float), np.asarray(errors_b, float)
    if np.all(a == b):
        return {'statistic': None, 'p_value': 1.0, 'n_nonzero': 0}
    result = stats.wilcoxon(a, b, zero_method='wilcox')
    return {'statistic': float(result.statistic), 'p_value': float(result.pvalue), 'n_nonzero': int(np.sum(a != b))}


# ---------------------------------------------------------------- outcomes at the operating point

def label_outcomes(images, thresholds, class_names):
    """One row per label: class, sqrt(area) px, found (IoU >= 0.5 by a counted detection), found with its class.

    Plus the confusion counts {(label class or 'background', predicted class or 'missed'): n}.
    """
    from collections import Counter
    from .ccn_gallery import counted, match
    rows, confusion = [], Counter()
    for im in images:
        h, w = im['height'], im['width']
        matched, missed = match(counted(im['dets'], thresholds), im['gt'], h, w)
        by_label = {r['label']: r for r in matched if r['label'] is not None}
        for g, (cls, poly) in enumerate(im['gt']):
            if len(poly) < 3:
                continue
            area = float(mask_utils.area(tl.polygon_rle(poly, h, w)))
            if area <= 0:
                continue
            hit = by_label.get(g)
            rows.append({'photo': im['file'], 'cls': int(cls), 'size_px': float(np.sqrt(area)),
                         'found': hit is not None, 'found_right_class': hit is not None and int(hit['cls']) == int(cls),
                         'p_cyst': None if hit is None else hit.get('p_cyst')})
            confusion[(class_names[int(cls)], 'missed' if hit is None else class_names[int(hit['cls'])])] += 1
        for r in matched:
            if r['label'] is None:
                confusion[('background', class_names[int(r['cls'])])] += 1
    return rows, dict(confusion)


def wilson(successes, n, z=1.96):
    """Wilson score interval of a proportion."""
    if n == 0:
        return float('nan'), float('nan')
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)
