"""A new CystStarNet arm (B2, or BAG = B plus attention gates) against B on valid, from the predictions the Colab
run saved; nothing is retrained and test is not read.

1. Scores: the Colab report is reproduced from the saved predictions, then photo-bootstrap intervals and paired
   differences new - B (same resamples), refined and coarse.
2. Missed labels: per class, how many labels each model finds at its count threshold (``ccn_gallery.match``);
   for cysts the diagnosis of ``tools/ccn_cyst_miss.py``, and the score each labelled cyst got from the two
   models (best cyst detection with mask IoU >= 0.5).
3. What-if for label omissions: the valid omission candidates (``tools/ccn_omission_candidates.py``; unlabelled
   places where B or YOLOv8s is confident) become ignore regions, class-agnostic, as COCO treats ignored labels:
   a detection that matches no label but matches an ignore region (IoU >= t, one detection per region) is neither
   right nor wrong. This is a sensitivity analysis, not a result: the regions come from B and YOLOv8s, so those two
   models benefit by construction, and nobody has confirmed the candidates.

    python tools/ccn_b2_compare.py --data ../CCN-4-full --out results_v4/ccn_b2_compare
    python tools/ccn_b2_compare.py --data ../CCN-4-full --new BAG --bundle results_v4/colab_ccn_star/<sha12> \
        --out results_v4/ccn_bag_compare
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_colour as cc                             # noqa: E402
from cyststar_v4 import ccn_figures as cf                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_cyst_miss as miss                                         # noqa: E402
import ccn_omission_candidates as oc                                 # noqa: E402

NAMES = cf.NAMES
BUNDLE = 'results_v4/colab_ccn_star/8392e04125b5'


def entries(bundle, new='B2'):
    star = [('B', 'CystStarNet B', 'B_full_refined'), (new, f'CystStarNet {new}', f'{new}_full_refined'),
            ('Bc', 'CystStarNet B, coarse', 'B_full_coarse'),
            (new + 'c', f'CystStarNet {new}, coarse', f'{new}_full_coarse')]
    out = [(key, label, f'{bundle}/predictions/{config}_valid.json.gz', ('star', config)) for key, label, config in star]
    return out + [e for e in cf.MODELS if e[0] in ('Y', 'A', 'T')]


def terms_with_ignore(images, ignore, threshold, max_dets=100):
    """``ccn_stats.per_image_terms`` at one IoU threshold with ignore regions ({file: [rle]}, any class).

    COCO order: detections by score, cut to ``max_dets``; each takes the free label of highest IoU >= t; one without
    a label takes the free ignore region of highest IoU >= t and is then dropped from the precision curve.
    Returns (terms, n_dropped per class).
    """
    from pycocotools import mask as mask_utils
    terms = [[None] * len(images) for _ in NAMES]
    dropped = [0] * len(NAMES)
    for i, im in enumerate(images):
        h, w = im['height'], im['width']
        regions = ignore.get(im['file'], [])
        for c in range(len(NAMES)):
            labels = [tl.polygon_rle(p, h, w) for k, p in im['gt'] if int(k) == c and len(p) >= 3]
            labels = [r for r in labels if float(mask_utils.area(r)) > 0]
            dets = [(float(d['score']), tl.det_rle(d, h, w)) for d in im['dets'] if int(d['cls']) == c]
            dets = [(s, r) for s, r in dets if r is not None and float(mask_utils.area(r)) > 0]
            order = np.argsort([-s for s, _ in dets], kind='mergesort')[:max_dets]
            rles = [dets[k][1] for k in order]
            targets = labels + regions
            iou = np.zeros((len(rles), len(targets)))
            if rles and targets:
                iou = np.asarray(mask_utils.iou(rles, targets, [0] * len(targets)), float).reshape(iou.shape)
            taken = np.zeros(len(targets), bool)
            tp, keep = np.zeros(len(rles), bool), np.ones(len(rles), bool)
            for d in range(len(rles)):
                for lo, hi, is_label in ((0, len(labels), True), (len(labels), len(targets), False)):
                    best, m = min(threshold, 1 - 1e-10), -1
                    for j in range(lo, hi):
                        if not taken[j] and iou[d, j] >= best:
                            best, m = iou[d, j], j
                    if m >= 0:
                        taken[m] = True
                        tp[d], keep[d] = is_label, is_label
                        break
            dropped[c] += int((~keep).sum())
            scores = np.array([dets[k][0] for k in order], float)
            terms[c][i] = (scores[keep], tp[keep][None], len(labels))
    return terms, dropped


def ap_with_ignore(images, ignore, thresholds=st.IOU_THRESHOLDS):
    """{'CCN_AP50', 'FEMALE-CCN_AP50', 'mAP50', 'mAP50_95', 'dropped_at_50'} with the ignore regions applied."""
    photos = range(len(images))
    per_class = np.zeros((len(NAMES), len(thresholds)))
    dropped_50 = None
    for t, threshold in enumerate(thresholds):
        terms, dropped = terms_with_ignore(images, ignore, float(threshold))
        if t == 0:
            dropped_50 = dropped
        for c in range(len(NAMES)):
            per_class[c, t] = float(st.precision_curves(terms[c], photos)[0].mean())
    out = {f'{name}_AP50': float(per_class[c, 0]) for c, name in enumerate(NAMES)}
    out.update({'mAP50': float(per_class[:, 0].mean()), 'mAP50_95': float(per_class.mean()),
                'dropped_at_50': {name: dropped_50[c] for c, name in enumerate(NAMES)}})
    return out


def omission_regions(data, star_old, yolo, both_only):
    """Valid omission candidates as {file: [rle]}, made exactly as the review list was (B of the 11-12 run, YOLOv8s)."""
    ds = oc.cs.MultiClassCystDataset(data, 'valid')
    labels = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    valid = {}
    for key, (path, _) in oc.SAVED_VALID.items():
        _, images = oc.cg.load_predictions(path)
        for im in images:
            im['gt'] = labels[im['file']]
        valid[key] = images
    thresholds = {'B': star_old['count_thresholds'][oc.SAVED_VALID['B'][1]],
                  'Y': yolo[oc.SAVED_VALID['Y'][1]]['count_thresholds']}
    regions, n = {}, {name: 0 for name in NAMES}
    for item in oc.candidates('valid', valid, thresholds):
        if both_only and not item['agree']:
            continue
        regions.setdefault(item['photo'], []).append(item['rle'])
        n[NAMES[item['cls']]] += 1
    return regions, n


def labels_found(images, thresholds):
    """Per class: labels, and how many a counted detection matched (greedy one-to-one at mask IoU 0.5, as the
    galleries): with the right class, with the other class, or not at all. ``extra_detections`` are the counted
    detections of the class that matched no label, so more labels found by counting more can be told apart."""
    out = {name: {'labels': 0, 'found': 0, 'found_as_other_class': 0, 'missed': 0, 'extra_detections': 0}
           for name in NAMES}
    for im in images:
        matched, missed = cg.match(cg.counted(im['dets'], thresholds), im['gt'], im['height'], im['width'])
        for row in matched:
            if row['label'] is None:
                out[NAMES[int(row['cls'])]]['extra_detections'] += 1
            else:
                kind = 'found' if row['outcome'] == 'correct' else 'found_as_other_class'
                out[NAMES[row['label_cls']]][kind] += 1
        for g in missed:
            out[NAMES[int(im['gt'][g][0])]]['missed'] += 1
    for block in out.values():
        block['labels'] = block['found'] + block['found_as_other_class'] + block['missed']
        block['share_found'] = round(block['found'] / block['labels'], 4) if block['labels'] else None
    return out


def paired_scores(rows_a, rows_b):
    """Per labelled cyst: best cyst score at IoU >= .5 from two models (0 when there is none)."""
    key = lambda r: (r['photo'], r['label'])  # noqa: E731
    b = {key(r): r for r in rows_b}
    out = []
    for r in rows_a:
        other = b[key(r)]
        out.append({'photo': r['photo'], 'label': r['label'], 'diameter_px': r['diameter_px'],
                    'score_a': r['best_cyst_score_iou50'] or 0., 'score_b': other['best_cyst_score_iou50'] or 0.,
                    'reason_a': r['reason'], 'reason_b': other['reason']})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, default=Path(BUNDLE))
    parser.add_argument('--new', default='B2', help='arm compared with B: B2 or BAG')
    parser.add_argument('--star-old', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/valid_report.json'))
    parser.add_argument('--yolo-report', type=Path, default=Path('results_v4/colab_ccn/7363083f0f9b/reports/valid_report.json'))
    parser.add_argument('--colour', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/colour_classifier.json'))
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_b2_compare'))
    parser.add_argument('--boot', type=int, default=2000)
    args = parser.parse_args(argv)
    report = next(path for path in (args.bundle / 'reports' / 'valid_report_star.json',
                                    args.bundle / 'reports' / 'valid_report_b2.json') if path.is_file())
    new = json.loads(report.read_text(encoding='utf-8'))
    arm = args.new
    if arm == 'BAG' and new.get('bag_same_data_as_b') is not True:
        raise SystemExit('the Colab report does not say that BAG and B were trained on the same photos and labels')
    pairs_spec = [(arm, 'B', f'{arm} - B, refined masks'), (arm + 'c', 'Bc', f'{arm} - B, coarse masks')]
    old = json.loads(args.star_old.read_text(encoding='utf-8'))
    yolo = json.loads(args.yolo_report.read_text(encoding='utf-8'))
    merged = {**old, 'count_thresholds': {**old['count_thresholds'], **new['count_thresholds']}}
    data = cf.load('.', entries(args.bundle.as_posix(), arm), {'star': merged, 'yolo': yolo}, args.data, 'valid')
    summary = {'split': 'valid', 'bundle': str(args.bundle), 'new_arm': arm,
               'note': 'valid only; test not read; seed 42, one run each'}

    # 1. scores
    stats = cf.statistics(data, n_boot=args.boot)
    colab = {row['config']: row for row in new['rows']}
    summary['scores'] = {}
    for key in ('B', arm, 'Bc', arm + 'c', 'Y', 'A', 'T'):
        m = stats['models'][key]
        row = {'config': m['config'], **{k: m['point'][k] for k in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50',
                                                                    'CCN_AP50_95', 'agnostic_mAP50', 'agnostic_mAP50_95')},
               'ci95': {k: m['ci95'][k] for k in ('mAP50', 'mAP50_95', 'CCN_AP50')},
               'count_MAE': {name: float(np.mean(m['abs_count_errors'][name])) for name in NAMES},
               'thresholds': m['thresholds']}
        if m['config'] in colab:
            row['colab_mAP50_95'] = colab[m['config']]['mask_mAP50_95']
            if abs(row['colab_mAP50_95'] - row['mAP50_95']) > 1e-9:
                raise SystemExit(f"{key}: saved predictions give {row['mAP50_95']}, Colab reported {row['colab_mAP50_95']}")
        summary['scores'][key] = row
    summary['paired'] = cf.comparisons(stats, pairs_spec, metrics=('mAP50_95', 'mAP50', 'CCN_AP50', 'FEMALE-CCN_AP50',
                                                             'agnostic_mAP50_95'))

    # 2. missed labels of both classes, then the cyst diagnosis
    summary['labels_found'] = {key: labels_found(data[key]['images'], data[key]['thresholds'])
                               for key in ('B', arm, 'Y')}
    classifier = cc.ColourClassifier.from_json(args.colour.read_text(encoding='utf-8'))
    facts = {}
    for im in data['B']['images']:
        with Image.open(args.data / 'valid' / 'images' / im['file']) as image:
            facts[im['file']] = miss.label_facts(np.asarray(image.convert('RGB')), im['gt'], classifier)
    rows = {key: miss.diagnose(data[key]['images'], data[key]['thresholds'], facts)
            for key in ('B', arm, 'Bc', arm + 'c')}
    args.out.mkdir(parents=True, exist_ok=True)
    summary['missed_cysts'] = {key: miss.summarise(r) for key, r in rows.items()}
    pairs = paired_scores(rows[arm], rows['B'])
    with open(args.out / f'cyst_scores_{arm}_vs_B.csv', 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    a, b = np.array([p['score_a'] for p in pairs]), np.array([p['score_b'] for p in pairs])
    small = np.array([p['diameter_px'] for p in pairs]) <= np.quantile([p['diameter_px'] for p in pairs], .25)
    summary['cyst_scores_new_vs_B'] = {
        'n': len(pairs), 'median_new': float(np.median(a)), 'median_B': float(np.median(b)),
        'mean_difference': float(np.mean(a - b)), 'share_new_higher': float(np.mean(a > b)),
        'smallest_quartile': {'n': int(small.sum()), 'median_new': float(np.median(a[small])),
                              'median_B': float(np.median(b[small])), 'mean_difference': float(np.mean(a[small] - b[small]))},
        'found_by_B_only': sum(p['reason_b'] == 'found_C' and p['reason_a'] != 'found_C' for p in pairs),
        'found_by_new_only': sum(p['reason_a'] == 'found_C' and p['reason_b'] != 'found_C' for p in pairs)}

    # 3. what-if: omission candidates as ignore regions
    summary['omission_whatif'] = {'note': 'sensitivity analysis; regions come from B (11-12 run) and YOLOv8s detections '
                                          'that nobody has confirmed, so B and Y benefit by construction'}
    for name, both_only in (('both_models', True), ('all_candidates', False)):
        regions, n = omission_regions(args.data, old, yolo, both_only)
        block = {'n_regions': n, 'models': {}}
        for key in ('B', arm, 'Y', 'A', 'T'):
            images = data[key]['images']
            plain = ap_with_ignore(images, {})
            point = stats['models'][key]['point']
            if abs(plain['mAP50_95'] - point['mAP50_95']) > 1e-9 or abs(plain['CCN_AP50'] - point['CCN_AP50']) > 1e-9:
                raise SystemExit(f'{key}: ignore-aware AP without regions differs from ccn_stats')
            block['models'][key] = {'labels_as_is': {k: plain[k] for k in ('CCN_AP50', 'FEMALE-CCN_AP50', 'mAP50', 'mAP50_95')},
                                    'with_ignore': ap_with_ignore(images, regions)}
        summary['omission_whatif'][name] = block
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1, default=float) + '\n', encoding='utf-8')

    f = lambda v: f'{v:.4f}'  # noqa: E731
    for key, row in summary['scores'].items():
        print(key, row['config'], 'mAP50', f(row['mAP50']), 'mAP50-95', f(row['mAP50_95']), 'cyst AP50', f(row['CCN_AP50']),
              'female AP50', f(row['FEMALE-CCN_AP50']), 'CI mAP50-95', [round(v, 3) for v in row['ci95']['mAP50_95']])
    for r in summary['paired']:
        if 'ci95' in r:
            print(r['comparison'], r['metric'], f"{r['difference']:+.4f}", [round(v, 4) for v in r['ci95']],
                  'P(<=0)', round(r['share_not_above_zero'], 3))
    for key, m in summary['missed_cysts'].items():
        print(key, m['reasons'], [(q['diameter_px'], q['recall']) for q in m['recall_by_diameter_quartile']], m['low_C_scores'])
    for key, block in summary['labels_found'].items():
        print(key, 'labels found at the count threshold:',
              {name: f"{v['found']}/{v['labels']} (as other class {v['found_as_other_class']}, missed {v['missed']})"
               for name, v in block.items()})
    print(json.dumps(summary['cyst_scores_new_vs_B']))
    for name in ('both_models', 'all_candidates'):
        block = summary['omission_whatif'][name]
        print(name, block['n_regions'])
        for key, m in block['models'].items():
            print(' ', key, {k: f(v) for k, v in m['labels_as_is'].items()}, '->',
                  {k: (f(v) if isinstance(v, float) else v) for k, v in m['with_ignore'].items()})


if __name__ == '__main__':
    main()
