"""Erratum to the final round: the saved predictions scored again with the YOLO masks as YOLO predicted them.

Why: the bundles hold the YOLO detections as outlines (pixel indices from Ultralytics ``masks.xy``) and the
CystStarNet detections as masks. ``tiling.polygon_rle`` reads an outline as corner coordinates, which removes about a
row and a column of every YOLO mask, so the mask scores of YOLO in ``reports/final_<split>.json`` (mAP75, mAP50-95)
are those of slightly smaller masks than YOLO predicted (``tools/ccn_small_object_angles.py::outline_filled``).

Three ways of scoring the same saved detections (no inference, no training; scores, classes, order, count thresholds
and answer keys are those of the report):
  report         as the report did. Must reproduce the report's rows, or it stops.
  as_predicted   every outline turned back into the mask it was traced from; CystStarNet masks unchanged.
                 THE CORRECTION: these replace the report's YOLO mask scores.
  constant_rule  every model's masks changed by the constant rule that was picked for it on VALID (leave-one-photo-out,
                 ``tools/ccn_boundary_offset_check.py``, 2026-11-18; the same rule in all 34 folds): ``RULES`` below.
                 SENSITIVITY: is a difference in strict-IoU AP more than a constant size bias of one model's masks?
                 Only the five models of the main table; the coarse rows have no picked rule.

Fixed before this re-score was run (PROGRESS_V4.md, 2026-11-18; the test split itself had been scored once in the
final round and looked at after that, so this is a post-hoc correction of a known error, not a first look): the three
ways, ``RULES``, the metrics (those of the report; the per-class AP50-95 written here are descriptive only), the
comparisons (BR2 minus BR3 and minus each YOLO, paired photo bootstrap, 2,000 resamples, seed 0) and the reading
rule: on the reviewed labels and for BR2 minus YOLOv8s (the primary comparison of the final round), a mask-boundary
advantage of BR2 is claimed only if the 95% intervals of both mask mAP50-95 and mask mAP75 are above zero under
``constant_rule``. Nothing is chosen from the split that is scored. The tool stops when its output already exists.

    python tools/ccn_test_rescore.py --split valid --data ../CCN-5-reviewed5 \
        --bundle results_v4/colab_ccn_star/7940a118c198 --out results_v4/ccn_test_rescore
    python tools/ccn_test_rescore.py --split test --data ../CCN-5-reviewed5 --original ../CCN-5-reviewed4 \
        --bundle results_v4/colab_ccn_star/7940a118c198 --out results_v4/ccn_test_rescore
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_colour as cc                             # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_boundary_offset_check as bo                               # noqa: E402
import ccn_small_object_angles as so                                 # noqa: E402

NAMES = list(cs.CLASS_NAMES)
MAIN = ['BR2_full_refined', 'BR3_full_refined', 'yolov8s_full1280', 'yolo11s_full1280', 'yolo26s_full1280']
COARSE = ['BR2_full_coarse', 'BR3_full_coarse']
PRIMARY = MAIN[0]
RULES = {'BR2_full_refined': 'rowcol', 'BR3_full_refined': 'rowcol', 'yolov8s_full1280': 'shrink8',
         'yolo11s_full1280': 'shrink8', 'yolo26s_full1280': 'shrink8'}          # picked on valid, see the docstring
WAYS = ('report', 'as_predicted', 'constant_rule')
METRICS = ('mAP50', 'mAP75', 'mAP50_95', 'CCN_AP50', 'CCN_AP50_95', 'FEMALE-CCN_AP50', 'FEMALE-CCN_AP50_95')
IN_REPORT = {'mAP50': 'mask_mAP50', 'mAP75': 'mask_mAP75', 'mAP50_95': 'mask_mAP50_95', 'CCN_AP50': 'CCN_mask_AP50',
             'FEMALE-CCN_AP50': 'FEMALE_mask_AP50'}
PAD = 3


def with_rule(d, rule, h, w):
    """One detection that carries a mask, with the mask changed by a constant rule (whole-photo RLE again)."""
    crop = cc.rle_crop(tl.det_rle(d, h, w))
    if rule == 'none' or crop is None:
        return d
    mask, (x0, y0, _, _) = crop
    padded = np.zeros((mask.shape[0] + 2 * PAD, mask.shape[1] + 2 * PAD), bool)
    padded[PAD:-PAD, PAD:-PAD] = mask
    ys, xs = np.nonzero(bo.apply(rule, padded))
    ys, xs = ys + y0 - PAD, xs + x0 - PAD
    inside = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
    full = np.zeros((h, w), np.uint8)
    full[ys[inside], xs[inside]] = 1
    rle = mu.encode(np.asfortranarray(full))
    return {**{k: v for k, v in d.items() if k != 'rle'}, 'rle': {'size': rle['size'], 'counts': rle['counts'].decode('ascii')}}


def answer_key(root, split):
    ds = cs.MultiClassCystDataset(root, split)
    return {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}


def label_counts(key):
    return {name: sum(int(c) == k for labels in key.values() for c, _ in labels) for k, name in enumerate(NAMES)}


def score(detections, key, thresholds, n_boot, models):
    """Rows, photo-bootstrap intervals and paired differences of ``models`` on one answer key."""
    images = {m: [{**im, 'gt': key[im['file']]} for im in detections[m]] for m in models}
    n = len(next(iter(images.values())))
    terms = {m: st.per_image_terms(ims, len(NAMES)) for m, ims in images.items()}
    points = {m: st.summary(t, range(n), NAMES) for m, t in terms.items()}
    rows = {}
    for m in models:
        counts = tl.count_errors(images[m], NAMES, thresholds[m])
        rows[m] = {**{k: points[m][k] for k in METRICS}, 'CCN_count_MAE': counts['CCN']['MAE'], 'FEMALE_count_MAE': counts['FEMALE-CCN']['MAE']}
    out = {'rows': rows}
    if n_boot and PRIMARY in models:
        boot = st.bootstrap({m: terms[m] for m in models if m in MAIN}, n, NAMES, n_boot=n_boot)
        out['photo_bootstrap_ci95'] = {m: {k: list(st.interval(boot[m][k])) for k in METRICS} for m in boot}
        out['paired_photo_bootstrap'] = {f'{PRIMARY} - {m}': {k: st.paired_difference(boot[PRIMARY][k], boot[m][k], points[PRIMARY][k], points[m][k])
                                                              for k in METRICS} for m in boot if m != PRIMARY}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--split', choices=('valid', 'test'), required=True)
    parser.add_argument('--data', type=Path, required=True, help='labels the report scored as its (primary) answer key')
    parser.add_argument('--original', type=Path, default=None, help='test only: dataset holding the original test labels')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--boot', type=int, default=2000)
    args = parser.parse_args(argv)
    target = args.out / f'rescore_{args.split}.json'
    if target.exists():
        raise SystemExit(f'{target} exists: a split is scored once')
    report = json.loads((args.bundle / 'reports' / f'final_{args.split}.json').read_text(encoding='utf-8'))
    told = report['reviewed_labels'] if args.split == 'test' else report
    thresholds = (report['key'] if args.split == 'test' else report)['count_thresholds']
    keys = {'reviewed_labels' if args.split == 'test' else 'labels': answer_key(args.data, args.split)}
    told_by_key = {next(iter(keys)): told}
    if args.split == 'test':
        if args.original is None:
            raise SystemExit('--original is needed for test: the report scored the original test labels alongside')
        keys['original_labels'] = answer_key(args.original, 'test')
        told_by_key['original_labels'] = report['original_labels']

    stored = {}
    for m in MAIN + COARSE:
        path = args.bundle / 'predictions' / f'{m}_{args.split}.json.gz'
        stored[m] = sorted(cg.load_predictions(path)[1], key=lambda im: im['file'])
    files = [im['file'] for im in stored[PRIMARY]]
    for key in keys.values():
        if sorted(key) != files or any([im['file'] for im in ims] != files for ims in stored.values()):
            raise SystemExit('photos of the predictions and of the answer key differ')
    detections = {'report': stored, 'as_predicted': {}, 'constant_rule': {}}
    for m in MAIN + COARSE:
        detections['as_predicted'][m] = [{**im, 'dets': [so.outline_filled(d, im['height'], im['width']) for d in im['dets']]} for im in stored[m]]
        print('as predicted:', m, flush=True)
    for m in MAIN:
        detections['constant_rule'][m] = [{**im, 'dets': [with_rule(d, RULES[m], im['height'], im['width']) for d in im['dets']]}
                                          for im in detections['as_predicted'][m]]
        print('constant rule:', m, RULES[m], flush=True)

    out = {'schema': 'ccn.test_rescore.v1', 'split': args.split, 'n_photos': len(files), 'n_boot': args.boot,
           'note': 'Erratum to the final round: the same saved detections, YOLO outlines turned back into masks (as_predicted) and '
                   'every model with the constant boundary rule picked on valid (constant_rule). The report itself is not changed.',
           'bundle': json.loads((args.bundle / 'FETCHED.json').read_text(encoding='utf-8'))['sha256'], 'rules_picked_on_valid': RULES,
           'report_sha256': hashlib.sha256((args.bundle / 'reports' / f'final_{args.split}.json').read_bytes()).hexdigest(),
           'count_thresholds': {m: thresholds[m] for m in MAIN + COARSE}, 'answer_keys': {}}
    for name, key in keys.items():
        entry = {'label_counts': label_counts(key)}
        for way in WAYS:
            models = MAIN + COARSE if way != 'constant_rule' else MAIN
            entry[way] = score(detections[way], key, thresholds, args.boot, models)
            print(name, way, 'scored', flush=True)
        rows = {row['config']: row for row in told_by_key[name]['rows']}
        for m in MAIN + COARSE:                                      # the report's own numbers, or stop
            for mine, theirs in list(IN_REPORT.items()) + [('CCN_count_MAE', 'CCN_count_MAE'), ('FEMALE_count_MAE', 'FEMALE_count_MAE')]:
                if abs(entry['report']['rows'][m][mine] - rows[m][theirs]) > 5e-5:
                    raise SystemExit(f"{name} {m} {mine}: {entry['report']['rows'][m][mine]} here, {rows[m][theirs]} in the report")
        entry['report']['paired_in_the_report'] = {pair: {k: v[k] for k in ('mAP50_95', 'mAP50') if k in v}
                                                   for pair, v in told_by_key[name]['paired_photo_bootstrap'].items()}
        out['answer_keys'][name] = entry
    args.out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1), encoding='utf-8')

    for name, entry in out['answer_keys'].items():
        print(f'== {args.split} | {name} | labels {entry["label_counts"]}')
        for way in WAYS:
            print(f'  -- {way}')
            for m, r in entry[way]['rows'].items():
                print(f"   {m:18s} mAP50 {r['mAP50']:.4f} mAP75 {r['mAP75']:.4f} mAP50-95 {r['mAP50_95']:.4f} | cyst AP50 {r['CCN_AP50']:.4f} "
                      f"female AP50 {r['FEMALE-CCN_AP50']:.4f} | count MAE {r['CCN_count_MAE']:.2f} / {r['FEMALE_count_MAE']:.2f}")
            for pair, q in entry[way].get('paired_photo_bootstrap', {}).items():
                print(f'   {pair}: ' + ', '.join(f"{k} {q[k]['difference']:+.4f} [{q[k]['ci95'][0]:+.4f}, {q[k]['ci95'][1]:+.4f}]"
                                                for k in ('mAP50_95', 'mAP75', 'mAP50', 'CCN_AP50')))
    print('wrote', target)


if __name__ == '__main__':
    main()
