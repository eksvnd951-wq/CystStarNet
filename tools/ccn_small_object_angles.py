"""Exploratory look: in which respects do the models differ on these small objects? (valid only, saved predictions)

NOTHING IS SELECTED HERE: no model, threshold or label changes, and the test split is not read. The split is valid,
the selection split, so every number is optimistic and most of all for the adopted model. The purpose is to see which
angles are worth fixing in advance for a sample the models have not been chosen on.

Bins come from the labels, never from a model's outcome:
- size: terciles of sqrt(label area) over the TRAIN labels of both classes;
- crowding: distance from a label to the nearest other label of the same photo: touching (at most ``TOUCH_PX`` empty
  pixels between them), close (within half the median train size), isolated (the rest).
Count thresholds are those of the valid report.

1. object sizes in pixels, at the photo size and at width 1280 (the YOLO input);
2. AP at each IoU threshold 0.50 ... 0.95 (same matching as the report, ``ccn_stats``), paired photo bootstrap;
3. AP by size tercile (pycocotools area ranges; point estimates only);
4. at the count thresholds, per label: found with its class, by size and by crowding; found with IoU >= 0.5 / 0.75 /
   0.85 / 0.9. These condition on the labels, so missing labels do not move them;
5. on the labels every model found (any class): mask IoU, boundary distance, and what one would measure from the
   mask (area, long and short axis, colour) against the same measurement on the label polygon;
6. per-photo count agreement and how the count error moves with the threshold;
7. how well the score tells whether a detection is right (calibration; precision-side, so label-dependent).

    python tools/ccn_small_object_angles.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198 \
        --out results_v4/ccn_small_object_angles
"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mu
from scipy.ndimage import binary_erosion, distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v4 import ccn_colour as cc                             # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402

NAMES = list(cs.CLASS_NAMES)
MODELS = ['BR2_full_refined', 'BR2_full_coarse', 'BR3_full_refined', 'yolov8s_full1280', 'yolo11s_full1280',
          'yolo26s_full1280']
PRIMARY = MODELS[0]
SPLIT = 'valid'                                                      # the only split this tool reads predictions of
STRICT = (.5, .75, .85, .9)
TOUCH_PX = 2
SIZE_BINS = ('small third', 'middle third', 'large third')
CROWD_BINS = ('touching', 'close', 'isolated')
PAIR_KEYS = ('iou', 'assd_px', 'hd95_px', 'abs_area_err', 'area_err', 'abs_long_err_px', 'abs_short_err_px', 'delta_e')
SCORE_FLOOR_FOR_CALIBRATION = .05


def outline_filled(d, h, w):
    """A detection stored as its outline (pixel indices from ``cv2.findContours``, as Ultralytics ``masks.xy`` gives
    with retina masks) as the mask the outline was traced from: the outline pixels belong to the mask.

    ``tiling.polygon_rle`` reads the same vertices as corner coordinates, which drops about one row and one column of
    the mask (``--outline evaluator``, what the reports use). Detections that carry a mask are returned unchanged.
    """
    if 'rle' in d or len(d['polygon']) < 3:
        return d
    points = np.asarray(d['polygon'], float)
    if not np.array_equal(points, np.round(points)):
        raise SystemExit('outline vertices are not pixel indices; filling them would not give back the mask')
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], 1)
    rle = mu.encode(np.asfortranarray(mask))
    return {**{k: v for k, v in d.items() if k != 'polygon'}, 'rle': {'size': rle['size'], 'counts': rle['counts'].decode('ascii')}}


def gt_rles(labels, h, w):
    """[(index, class, rle, area)] of the labels with area, as every score here sees them."""
    out = []
    for g, (cls, poly) in enumerate(labels):
        if len(poly) < 3:
            continue
        r = tl.polygon_rle(poly, h, w)
        area = float(mu.area(r))
        if area > 0:
            out.append((g, int(cls), r, area))
    return out


def split_sizes(ds):
    """[class, area px^2, photo width] of every label with area in a split."""
    rows = []
    for i, rec in enumerate(ds.records):
        rows += [(cls, area, rec['width']) for _, cls, _, area in gt_rles(ds.gt_polygons(i), rec['height'], rec['width'])]
    return np.asarray(rows, float)


def size_facts(rows):
    out = {}
    for k, name in enumerate(NAMES):
        area, width = rows[rows[:, 0] == k, 1], rows[rows[:, 0] == k, 2]
        at_1280 = area * (1280 / width) ** 2
        out[name] = {'n': int(len(area)),
                     'sqrt_area_px_p10_p50_p90': np.percentile(np.sqrt(area), [10, 50, 90]).round(1).tolist(),
                     'sqrt_area_px_at_1280_p10_p50_p90': np.percentile(np.sqrt(at_1280), [10, 50, 90]).round(1).tolist(),
                     'share_under_32x32_at_photo_size': float(np.mean(area < 32 ** 2)),
                     'share_under_32x32_at_1280': float(np.mean(at_1280 < 32 ** 2))}
    return out


def coco_precision(images, area_edges):
    """pycocotools segm precision [T, R, K, A, M], A = all / small / medium / large by ``area_edges`` (px^2).

    The labels and detections are built exactly as in ``tiling.coco_evaluate``."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = {'images': [], 'annotations': [], 'categories': [{'id': c, 'name': n} for c, n in enumerate(NAMES)]}
    dt, aid = [], 1
    for im in images:
        h, w = im['height'], im['width']
        gt['images'].append({'id': im['id'], 'width': w, 'height': h})
        for _, cls, r, area in gt_rles(im['gt'], h, w):
            box = mu.toBbox(r).tolist()
            gt['annotations'].append({'id': aid, 'image_id': im['id'], 'category_id': cls, 'area': area, 'bbox': box,
                                      'segmentation': {'size': r['size'], 'counts': r['counts'].decode('ascii')}, 'iscrowd': 0})
            aid += 1
        for d in im['dets']:
            r = tl.det_rle(d, h, w)
            if r is None or float(mu.area(r)) <= 0:
                continue
            dt.append({'image_id': im['id'], 'category_id': int(d['cls']), 'bbox': mu.toBbox(r).tolist(), 'score': float(d['score']),
                       'segmentation': {'size': r['size'], 'counts': r['counts'] if isinstance(r['counts'], str) else r['counts'].decode('ascii')}})
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(dt), 'segm')
        ev.params.maxDets = [1, 10, 100]
        ev.params.areaRng = [[0, 1e10], [0, area_edges[0]], [area_edges[0], area_edges[1]], [area_edges[1], 1e10]]
        ev.params.areaRngLbl = ['all', 'small', 'medium', 'large']
        ev.evaluate()
        ev.accumulate()
    return ev.eval['precision']


def ap(precision, t, k, a):
    p = precision[t, :, k, a, -1]
    p = p[p > -1]
    return float(p.mean()) if p.size else float('nan')


def neighbour_distance(canvas, number, box, reach):
    """Pixels from label ``number`` to the nearest other label in ``canvas`` (1 = adjacent); inf beyond ``reach``."""
    x0, y0, x1, y1 = box
    window = canvas[max(y0 - reach, 0):y1 + reach, max(x0 - reach, 0):x1 + reach]
    others = (window != 0) & (window != number)
    if not others.any():
        return float('inf')
    return float(distance_transform_edt(window != number)[others].min())


def axes(mask):
    """Long and short axis (px) of the ellipse with the second moments of the mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return float('nan'), float('nan')
    small, large = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)) + np.eye(2) / 12)
    return 4 * float(np.sqrt(large)), 4 * float(np.sqrt(max(small, 0.)))


def boundary_distances(a, b):
    """Average symmetric boundary distance and its 95th percentile (px) between two masks on one grid."""
    ea, eb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    to_b, to_a = distance_transform_edt(~eb)[ea], distance_transform_edt(~ea)[eb]
    return (float((to_b.sum() + to_a.sum()) / (len(to_b) + len(to_a))),
            float(max(np.percentile(to_b, 95), np.percentile(to_a, 95))))


def on_one_grid(crop_a, crop_b, pad=2):
    (ma, ba), (mb, bb) = crop_a, crop_b
    x0, y0 = min(ba[0], bb[0]) - pad, min(ba[1], bb[1]) - pad
    x1, y1 = max(ba[2], bb[2]) + pad, max(ba[3], bb[3]) + pad
    a, b = np.zeros((y1 - y0, x1 - x0), bool), np.zeros((y1 - y0, x1 - x0), bool)
    a[ba[1] - y0:ba[3] - y0, ba[0] - x0:ba[2] - x0] = ma
    b[bb[1] - y0:bb[3] - y0, bb[0] - x0:bb[2] - x0] = mb
    return a, b


def pair_metrics(label, det_crop, context):
    """What the matched detection's mask says against the label polygon's mask."""
    a, b = on_one_grid(label['crop'], det_crop)
    assd, hd95 = boundary_distances(a, b)
    area = float(b.sum())
    long_axis, short_axis = axes(b)
    colour = cc.object_features(context, *det_crop)
    delta_e = float('nan') if colour is None or label['lab'] is None else float(np.linalg.norm(colour[:3] - label['lab']))
    return {'assd_px': assd, 'hd95_px': hd95, 'area_err': area / label['area'] - 1, 'abs_area_err': abs(area / label['area'] - 1),
            'abs_long_err_px': abs(long_axis - label['axes'][0]), 'abs_short_err_px': abs(short_axis - label['axes'][1]),
            'delta_e': delta_e}


def mean_difference(a, b, photo, resamples):
    """mean(a - b) over paired objects with a 95% photo-bootstrap interval (photos are the resampled unit)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    ok = np.isfinite(d)
    n_photos = resamples.max() + 1 if resamples.size else 0
    sums = np.bincount(photo[ok], weights=d[ok], minlength=n_photos)
    counts = np.bincount(photo[ok], minlength=n_photos).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        boot = sums[resamples].sum(1) / counts[resamples].sum(1)
    if not ok.any():
        return {'difference': float('nan'), 'ci95': [float('nan')] * 2, 'n': 0}
    return {'difference': float(d[ok].mean()), 'ci95': list(st.interval(boot)), 'n': int(ok.sum())}


def calibration(images, bins=10):
    """Expected calibration error and Brier score of the scores >= floor against "right class on a label, IoU >= 0.5"."""
    scores, right = [], []
    for im in images:
        dets = [d for d in im['dets'] if d['score'] >= SCORE_FLOOR_FOR_CALIBRATION and int(d['cls']) < len(NAMES)]
        rows, _ = cg.match(dets, im['gt'], im['height'], im['width'])
        scores += [float(r['score']) for r in rows]
        right += [r['outcome'] == 'correct' for r in rows]
    scores, right = np.asarray(scores), np.asarray(right, float)
    index = np.minimum((scores * bins).astype(int), bins - 1)
    ece = sum(np.mean(index == b) * abs(right[index == b].mean() - scores[index == b].mean()) for b in range(bins) if (index == b).any())
    return {'n': int(len(scores)), 'ece': float(ece), 'brier': float(np.mean((scores - right) ** 2)),
            'mean_score': float(scores.mean()), 'share_right': float(right.mean())}


def count_curve(images, k, chosen, grid=np.round(np.arange(.05, .96, .01), 2)):
    """Count MAE along the threshold: at the chosen one, the minimum, 0.10 either side, and how wide the flat part is."""
    scores = [np.array([d['score'] for d in im['dets'] if int(d['cls']) == k]) for im in images]
    labels = [sum(int(c) == k for c, _ in im['gt']) for im in images]
    mae = lambda t: float(np.mean([abs(int((s >= t).sum()) - n) for s, n in zip(scores, labels)]))    # noqa: E731
    curve = np.array([mae(t) for t in grid])
    return {'threshold': chosen, 'mae': mae(chosen), 'mae_min': float(curve.min()), 'mae_at_minus_0.10': mae(chosen - .1),
            'mae_at_plus_0.10': mae(chosen + .1), 'threshold_width_within_0.25_of_min': float(np.sum(curve <= curve.min() + .25) * .01)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--boot', type=int, default=2000)
    parser.add_argument('--outline', choices=('evaluator', 'filled'), default='evaluator',
                        help='how a detection stored as an outline becomes a mask: as the reports do, or outline pixels included')
    args = parser.parse_args(argv)
    report = json.loads((args.bundle / 'reports' / f'final_{SPLIT}.json').read_text(encoding='utf-8'))
    thresholds = {m: report['count_thresholds'][m] for m in MODELS}
    ds = cs.MultiClassCystDataset(args.data, SPLIT)
    key = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    models, as_in_report = {}, set()
    for m in MODELS:
        images = cg.load_predictions(args.bundle / 'predictions' / f'{m}_{SPLIT}.json.gz')[1]
        if args.outline == 'evaluator' or all('rle' in d for im in images for d in im['dets']):
            as_in_report.add(m)
        else:
            images = [{**im, 'dets': [outline_filled(d, im['height'], im['width']) for d in im['dets']]} for im in images]
        models[m] = sorted(({**im, 'gt': key[im['file']]} for im in images), key=lambda im: im['file'])
        print('loaded', m, 'as in the report' if m in as_in_report else 'outlines filled', flush=True)
    files = [im['file'] for im in models[PRIMARY]]
    if any([im['file'] for im in images] != files for images in models.values()):
        raise SystemExit('the models were not run on the same photos')
    n_photos = len(files)
    resamples = np.random.default_rng(0).integers(0, n_photos, size=(args.boot, n_photos))

    # ---- 1. sizes; the bins come from the train labels
    train_rows, valid_rows = split_sizes(cs.MultiClassCystDataset(args.data, 'train')), split_sizes(ds)
    edges = np.percentile(np.sqrt(train_rows[:, 1]), [100 / 3, 200 / 3])
    close_px = .5 * float(np.median(np.sqrt(train_rows[:, 1])))
    sizes = {'train': size_facts(train_rows), SPLIT: size_facts(valid_rows), 'tercile_edges_sqrt_area_px': edges.round(2).tolist(),
             'close_px': close_px, 'touch_px': TOUCH_PX}
    print('sizes', json.dumps(sizes))

    # ---- 2. AP at each IoU threshold
    terms = {m: st.per_image_terms(images, len(NAMES)) for m, images in models.items()}

    def ap_by_iou(model, photos):                                    # [K + 1, T]: classes, then their mean
        curves = [st.precision_curves(class_terms, photos) for class_terms in terms[model]]
        per_class = np.stack([np.full(len(st.IOU_THRESHOLDS), np.nan) if c is None else c.mean(1) for c in curves])
        return np.concatenate([per_class, np.nanmean(per_class, 0, keepdims=True)])
    points = {m: ap_by_iou(m, range(n_photos)) for m in MODELS}
    boots = {m: np.stack([ap_by_iou(m, photos) for photos in resamples]) for m in MODELS}
    for m in sorted(as_in_report):                                   # the report's own numbers, or stop
        told = next(row for row in report['rows'] if row['config'] == m)
        if abs(points[m][-1, 0] - told['mask_mAP50']) > 5e-5 or abs(points[m][-1].mean() - told['mask_mAP50_95']) > 5e-5:
            raise SystemExit(f'{m}: AP here differs from the valid report')
    rows_of = NAMES + ['mean']
    iou_profile = {m: {rows_of[k]: points[m][k].tolist() for k in range(len(rows_of))} for m in MODELS}
    iou_paired = {f'{PRIMARY} - {m}': {rows_of[k]: [{'iou': float(t), 'difference': float(points[PRIMARY][k, i] - points[m][k, i]),
                                                     'ci95': list(st.interval(boots[PRIMARY][:, k, i] - boots[m][:, k, i]))}
                                                    for i, t in enumerate(st.IOU_THRESHOLDS)] for k in range(len(rows_of))}
                  for m in MODELS if m != PRIMARY}

    # ---- 3. AP by size tercile
    size_ap = {}
    for m, images in models.items():
        precision = coco_precision(images, (edges ** 2).tolist())
        if abs(np.mean([ap(precision, slice(None), k, 0) for k in range(len(NAMES))]) - points[m][-1].mean()) > 5e-5:
            raise SystemExit(f'{m}: the size evaluation does not reproduce mAP50-95')
        size_ap[m] = {label: {'mAP50': float(np.mean([ap(precision, slice(0, 1), k, a) for k in range(len(NAMES))])),
                              'mAP50_95': float(np.mean([ap(precision, slice(None), k, a) for k in range(len(NAMES))])),
                              **{f'{NAMES[k]}_AP50': ap(precision, slice(0, 1), k, a) for k in range(len(NAMES))},
                              **{f'{NAMES[k]}_AP50_95': ap(precision, slice(None), k, a) for k in range(len(NAMES))}}
                      for a, label in enumerate(('all',) + SIZE_BINS)}

    # ---- 4, 5. per label at the count thresholds
    labels, per_model = [], {m: [] for m in MODELS}
    for p, file in enumerate(files):
        im0 = models[PRIMARY][p]
        h, w = im0['height'], im0['width']
        usable = gt_rles(im0['gt'], h, w)
        canvas, crops = np.zeros((h, w), np.int32), []
        for n, (_, _, r, _) in enumerate(usable):
            mask, box = cc.rle_crop(r)
            crops.append((mask, box))
            canvas[box[1]:box[3], box[0]:box[2]][mask] = n + 1
        context = cc.photo_reference(np.asarray(Image.open(args.data / SPLIT / 'images' / file).convert('RGB')), canvas > 0)
        here = {}
        for n, (g, cls, _, area) in enumerate(usable):
            mask, box = crops[n]
            colour = cc.object_features(context, mask, box)
            distance = neighbour_distance(canvas, n + 1, box, int(np.ceil(close_px)) + 2)
            here[g] = {'photo': p, 'cls': cls, 'area': area, 'crop': (mask, box), 'axes': axes(mask),
                       'lab': None if colour is None else colour[:3], 'size_bin': int(np.searchsorted(edges, np.sqrt(area))),
                       'crowd_bin': 0 if distance <= TOUCH_PX + 1 else 1 if distance <= close_px else 2}
        labels += [here[g] for g, *_ in usable]
        for m in MODELS:
            im = models[m][p]
            dets = cg.counted([d for d in im['dets'] if int(d['cls']) < len(NAMES)], thresholds[m])
            matched, _ = cg.match(dets, im['gt'], h, w)
            by_label = {r['label']: r for r in matched if r['label'] is not None}
            for g, *_ in usable:
                hit, row = by_label.get(g), {k: float('nan') for k in PAIR_KEYS}
                row.update(found=hit is not None, right=hit is not None and int(hit['cls']) == here[g]['cls'])
                if hit is not None:
                    row.update(pair_metrics(here[g], cc.rle_crop(tl.det_rle(hit, h, w)), context), iou=hit['iou'])
                per_model[m].append(row)
        print(f'photo {p + 1}/{n_photos}', flush=True)
    photo = np.array([lb['photo'] for lb in labels])
    cls = np.array([lb['cls'] for lb in labels])
    size_bin, crowd_bin = np.array([lb['size_bin'] for lb in labels]), np.array([lb['crowd_bin'] for lb in labels])
    table = {m: {k: np.array([row[k] for row in rows], float) for k in PAIR_KEYS + ('found', 'right')} for m, rows in per_model.items()}

    groups = {'all': np.ones(len(labels), bool)}
    groups.update({f'size: {name}': size_bin == b for b, name in enumerate(SIZE_BINS)})
    groups.update({f'crowding: {name}': crowd_bin == b for b, name in enumerate(CROWD_BINS)})
    recall = {}
    for k, class_name in list(enumerate(NAMES)) + [(None, 'both classes')]:
        of_class = np.ones(len(labels), bool) if k is None else cls == k
        recall[class_name] = {}
        for group, inside in groups.items():
            pick = of_class & inside
            entry = {'n_labels': int(pick.sum())}
            for m in MODELS:
                entry[m] = {'found_with_its_class': float(table[m]['right'][pick].mean()) if pick.any() else float('nan'),
                            'found_any_class': float(table[m]['found'][pick].mean()) if pick.any() else float('nan'),
                            **{f'found_iou_{t}': float(np.mean(table[m]['found'][pick].astype(bool) & (np.nan_to_num(table[m]['iou'][pick]) >= t)))
                               if pick.any() else float('nan') for t in STRICT}}
                if m != PRIMARY and pick.any():
                    entry[m]['primary_minus_this'] = {
                        'found_with_its_class': mean_difference(table[PRIMARY]['right'][pick], table[m]['right'][pick], photo[pick], resamples),
                        **{f'found_iou_{t}': mean_difference(
                            table[PRIMARY]['found'][pick].astype(bool) & (np.nan_to_num(table[PRIMARY]['iou'][pick]) >= t),
                            table[m]['found'][pick].astype(bool) & (np.nan_to_num(table[m]['iou'][pick]) >= t), photo[pick], resamples)
                           for t in STRICT[1:]}}
            recall[class_name][group] = entry

    common = np.all([table[m]['found'].astype(bool) for m in MODELS], axis=0)
    pairs = {'n_labels_every_model_found': int(common.sum()), 'n_labels': int(len(labels))}
    for group, inside in groups.items():
        pick = common & inside
        entry = {'n': int(pick.sum())}
        for m in MODELS:
            v = {k: table[m][k][pick] for k in PAIR_KEYS}
            entry[m] = {'iou_mean': float(np.mean(v['iou'])), 'iou_median': float(np.median(v['iou'])),
                        'boundary_distance_px_mean': float(np.mean(v['assd_px'])), 'boundary_distance_95_px_mean': float(np.mean(v['hd95_px'])),
                        'abs_area_error_median': float(np.median(v['abs_area_err'])), 'abs_area_error_p90': float(np.percentile(v['abs_area_err'], 90)),
                        'area_error_mean_signed': float(np.mean(v['area_err'])),
                        'abs_long_axis_error_px_median': float(np.nanmedian(v['abs_long_err_px'])),
                        'abs_short_axis_error_px_median': float(np.nanmedian(v['abs_short_err_px'])),
                        'colour_delta_e_median': float(np.nanmedian(v['delta_e'])), 'colour_delta_e_p90': float(np.nanpercentile(v['delta_e'], 90))}
            if m != PRIMARY:
                entry[m]['primary_minus_this'] = {k: mean_difference(table[PRIMARY][k][pick], table[m][k][pick], photo[pick], resamples)
                                                  for k in ('iou', 'assd_px', 'abs_area_err', 'abs_long_err_px', 'abs_short_err_px', 'delta_e')}
        pairs[group] = entry

    # ---- 6, 7. counts and scores
    counts, scores = {}, {}
    for m, images in models.items():
        per_photo = st.photo_counts(images, thresholds[m], NAMES)
        counts[m] = {}
        for k, name in enumerate(NAMES):
            agreement = st.count_agreement([row[0][k] for row in per_photo], [row[1][k] for row in per_photo])
            counts[m][name] = {**{key: agreement[key] for key in ('manual_total', 'predicted_total', 'mae', 'rmse', 'bias', 'loa95', 'r2', 'ccc', 'slope')},
                               'threshold_curve': count_curve(images, k, thresholds[m][name])}
        scores[m] = calibration(images)

    out = {'schema': 'ccn.small_object_angles.v1', 'split': SPLIT, 'outline': args.outline,
           'models_scored_as_in_the_report': sorted(as_in_report),
           'note': 'Exploratory, on the selection split, one seed. Nothing was chosen from these numbers; the test split was not read.',
           'models': MODELS, 'count_thresholds': thresholds, 'n_photos': n_photos, 'n_boot': args.boot, 'sizes': sizes,
           'ap_by_iou_threshold': {'iou': st.IOU_THRESHOLDS.tolist(), 'ap': iou_profile, 'paired_photo_bootstrap': iou_paired},
           'ap_by_size_tercile': size_ap, 'labels_found_at_count_thresholds': recall, 'matched_masks_on_labels_every_model_found': pairs,
           'counts': counts, 'score_calibration': {'floor': SCORE_FLOOR_FOR_CALIBRATION, **scores}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'angles.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('wrote', args.out / 'angles.json')


if __name__ == '__main__':
    main()
