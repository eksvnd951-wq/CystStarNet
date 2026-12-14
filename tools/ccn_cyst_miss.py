"""Why are labelled cysts missed? Valid split only, from saved predictions; nothing is changed or retrained.

For every labelled cyst (class CCN) and every model: what happened at the model's count threshold (counted
detections, greedy one-to-one at mask IoU 0.5 as ``ccn_gallery.match``) and, when the cyst was missed, why:

  found_C    a counted cyst detection matched it
  found_F    a counted female detection matched it (class swap)
  taken      a counted detection with IoU >= .5 exists but the greedy match gave it to another label
  low_C      no counted match; the best cyst detection with IoU >= .5 scored below the cyst threshold
  low_F      no counted match; only female detections with IoU >= .5, all below the female threshold
  poor_mask  no detection reaches IoU .5; the best one is in [.1, .5)
  absent     no detection with IoU >= .1 among the 300 kept for the photo

Label facts: area, equivalent diameter, colour P(cyst) of the label mask (the run's colour classifier), labels and
cysts in the photo, gap to the nearest other label and its overlap.

    python tools/ccn_cyst_miss.py --data ../CCN-4-full --out results_v4/ccn_cyst_miss
"""
import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v4 import ccn_colour as cc                             # noqa: E402
from cyststar_v4 import ccn_figures as cf                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402

REASONS = ('found_C', 'found_F', 'taken', 'low_C', 'low_F', 'poor_mask', 'absent')
KEYS = ('B', 'Bc', 'A', 'Y', 'T')


def label_facts(rgb, gt, classifier):
    """Per label: area px, colour P(cyst) of its mask, nearest-other-label gap (px) and max IoU with another label."""
    h, w = rgb.shape[:2]
    from pycocotools import mask as mask_utils
    crops = [cc.polygon_crop(np.asarray(p, float), w, h) if len(p) >= 3 else None for _, p in gt]
    union = np.zeros((h, w), bool)
    for crop in crops:
        if crop is not None:
            m, (x0, y0, x1, y1) = crop
            union[y0:y1, x0:x1] |= m
    context = cc.photo_reference(rgb, union)
    feats = [None if c is None else cc.object_features(context, *c) for c in crops]
    p = classifier.p_cyst(feats)
    rles = [tl.polygon_rle(poly, h, w) if len(poly) >= 3 else None for _, poly in gt]
    ok = [k for k, r in enumerate(rles) if r is not None]
    ious = np.zeros((len(gt), len(gt)))
    if ok:
        sub = np.asarray(mask_utils.iou([rles[k] for k in ok], [rles[k] for k in ok], [0] * len(ok)), float)
        sub = sub.reshape(len(ok), len(ok))
        for a, i in enumerate(ok):
            for b, j in enumerate(ok):
                ious[i, j] = sub[a, b]
    np.fill_diagonal(ious, 0)
    # gap to the nearest other label: distance transform of the other labels' union, read inside this label
    gaps = []
    for k, crop in enumerate(crops):
        if crop is None:
            gaps.append(np.nan)
            continue
        m, (x0, y0, x1, y1) = crop
        pad = 200
        X0, Y0, X1, Y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w), min(y1 + pad, h)
        others = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        for j, c2 in enumerate(crops):
            if j == k or c2 is None:
                continue
            m2, (a0, b0, a1, b1) = c2
            ix0, iy0, ix1, iy1 = max(a0, X0), max(b0, Y0), min(a1, X1), min(b1, Y1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            others[iy0 - Y0:iy1 - Y0, ix0 - X0:ix1 - X0] |= m2[iy0 - b0:iy1 - b0, ix0 - a0:ix1 - a0].astype(np.uint8)
        if not others.any():
            gaps.append(float(pad))
            continue
        dist = cv2.distanceTransform((1 - others).astype(np.uint8), cv2.DIST_L2, 5)
        inside = dist[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0][m]
        gaps.append(float(inside.min()) if inside.size else np.nan)
    areas = [float(mask_utils.area(r)) if r is not None else 0. for r in rles]
    return areas, p, gaps, ious.max(1) if len(gt) else np.zeros(0)


def diagnose(images, thresholds, facts):
    """One row per labelled cyst of one model (see the module docstring)."""
    from pycocotools import mask as mask_utils
    rows = []
    for im in images:
        h, w, gt = im['height'], im['width'], im['gt']
        counted = cg.counted(im['dets'], thresholds)
        matched, missed = cg.match(counted, gt, h, w)
        hit = {r['label']: r for r in matched if r['label'] is not None}
        rles = [tl.det_rle(d, h, w) for d in im['dets']]
        keep = [k for k, r in enumerate(rles) if r is not None]
        areas, p_label, gaps, overlap = facts[im['file']]
        n_cyst = sum(int(c) == 0 for c, _ in gt)
        for g, (cls, poly) in enumerate(gt):
            if int(cls) != 0 or len(poly) < 3 or areas[g] <= 0:
                continue
            gt_rle = tl.polygon_rle(poly, h, w)
            iou = np.zeros(len(im['dets']))
            if keep:
                iou[keep] = np.asarray(mask_utils.iou([rles[k] for k in keep], [gt_rle], [0]), float).ravel()
            best = float(iou.max()) if len(iou) else 0.
            cyst = [k for k in range(len(iou)) if iou[k] >= .5 and im['dets'][k]['cls'] == 0]
            fem = [k for k in range(len(iou)) if iou[k] >= .5 and im['dets'][k]['cls'] == 1]
            best_c = max((im['dets'][k]['score'] for k in cyst), default=np.nan)
            best_f = max((im['dets'][k]['score'] for k in fem), default=np.nan)
            if g in hit:
                reason = 'found_C' if int(hit[g]['cls']) == 0 else 'found_F'
            elif any(iou[k] >= .5 for k, d in enumerate(im['dets']) if d['score'] >= thresholds[cf.NAMES[d['cls']]]):
                reason = 'taken'
            elif cyst:
                reason = 'low_C'
            elif fem:
                reason = 'low_F'
            elif best >= .1:
                reason = 'poor_mask'
            else:
                reason = 'absent'
            rows.append({'photo': im['file'], 'label': g, 'reason': reason, 'best_iou': round(best, 3),
                         'best_cyst_score_iou50': None if np.isnan(best_c) else round(float(best_c), 4),
                         'best_female_score_iou50': None if np.isnan(best_f) else round(float(best_f), 4),
                         'area_px': round(areas[g]), 'diameter_px': round(float(np.sqrt(4 * areas[g] / np.pi)), 1),
                         'label_p_cyst': round(float(p_label[g]), 3), 'gap_px': round(float(gaps[g]), 1),
                         'max_iou_other_label': round(float(overlap[g]), 3), 'n_labels_photo': len(gt),
                         'n_cysts_photo': n_cyst})
    return rows


def summarise(rows):
    out = {'n': len(rows), 'reasons': dict(Counter(r['reason'] for r in rows))}
    found = lambda rs: sum(r['reason'] == 'found_C' for r in rs)  # noqa: E731
    bins = {'p_cyst<0.5 (looks female-coloured)': lambda r: r['label_p_cyst'] < .5,
            'p_cyst>=0.5': lambda r: r['label_p_cyst'] >= .5,
            'touching (gap<=2px)': lambda r: r['gap_px'] <= 2,
            'isolated (gap>2px)': lambda r: r['gap_px'] > 2,
            'photo >=10 cysts': lambda r: r['n_cysts_photo'] >= 10,
            'photo <10 cysts': lambda r: r['n_cysts_photo'] < 10}
    out['recall_by_group'] = {}
    for name, test in bins.items():
        sub = [r for r in rows if test(r)]
        out['recall_by_group'][name] = {'n': len(sub), 'found_C': found(sub),
                                        'recall': round(found(sub) / len(sub), 3) if sub else None,
                                        'reasons': dict(Counter(r['reason'] for r in sub))}
    d = np.array([r['diameter_px'] for r in rows])
    edges = np.quantile(d, [0, .25, .5, .75, 1.]) if len(d) else []
    out['recall_by_diameter_quartile'] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r['diameter_px'] <= hi]
        out['recall_by_diameter_quartile'].append({'diameter_px': [round(float(lo), 1), round(float(hi), 1)],
                                                   'n': len(sub), 'recall': round(found(sub) / len(sub), 3)})
    low = [r['best_cyst_score_iou50'] for r in rows if r['reason'] == 'low_C']
    out['low_C_scores'] = {'n': len(low), 'quartiles': [round(float(q), 3) for q in np.quantile(low, [.25, .5, .75])]
                           if low else []}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--workspace', type=Path, default=Path('.'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--star-report', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/valid_report.json'))
    parser.add_argument('--yolo-report', type=Path, default=Path('results_v4/colab_ccn/7363083f0f9b/reports/valid_report.json'))
    parser.add_argument('--colour', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/colour_classifier.json'))
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_cyst_miss'))
    args = parser.parse_args(argv)
    reports = {'star': json.loads(args.star_report.read_text(encoding='utf-8')),
               'yolo': json.loads(args.yolo_report.read_text(encoding='utf-8'))}
    entries = [e for e in cf.MODELS + cf.ABLATION if e[0] in KEYS]
    data = cf.load(args.workspace, entries, reports, args.data, 'valid')
    classifier = cc.ColourClassifier.from_json(args.colour.read_text(encoding='utf-8'))
    image_dir = args.data / 'valid' / 'images'
    facts = {}
    for im in data['B']['images']:
        with Image.open(image_dir / im['file']) as image:
            rgb = np.asarray(image.convert('RGB'))
        facts[im['file']] = label_facts(rgb, im['gt'], classifier)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {'split': 'valid', 'note': 'valid was also used for selection; diagnosis only', 'models': {}}
    for key in KEYS:
        rows = diagnose(data[key]['images'], data[key]['thresholds'], facts)
        with open(args.out / f'cysts_{key}.csv', 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary['models'][key] = {'label': data[key]['label'], 'thresholds': data[key]['thresholds'], **summarise(rows)}
        print(key, data[key]['label'], summary['models'][key]['reasons'])
    # per photo: labelled cysts vs found by each model
    photos = defaultdict(dict)
    for key in KEYS:
        for r in csv.DictReader(open(args.out / f'cysts_{key}.csv', encoding='utf-8')):
            p = photos[r['photo']]
            p.setdefault('n_cysts', int(r['n_cysts_photo']))
            p[key] = p.get(key, 0) + (r['reason'] == 'found_C')
    summary['per_photo_found'] = dict(sorted(photos.items(), key=lambda kv: -kv[1]['n_cysts']))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
