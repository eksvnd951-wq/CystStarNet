"""The two sensitivity analyses of the small models, repeated for the YOLO nano models (post hoc, 2026-11-23).

Until now the nano models (added after the main test evaluation) had neither analysis, and the figures said so
("not corrected", "not reviewed"). Both are run here with the procedures of the small models; nothing is chosen from
the test split.

1. Morphological size correction. On VALID, for the detections each nano model counts (its count thresholds), matched
   to the labels at IoU >= 0.5 with the unadjusted masks, the matched mask is changed by each rule of
   ``ccn_boundary_offset_check.RULES`` and its IoU with the label is taken again. The rule with the highest mean IoU
   on the other photos is taken for each photo (leave-one-photo-out); the run stops unless one rule wins in every
   fold. That rule is applied to every TEST mask of the model, and the test set is scored with the size-corrected
   CystStarNet masks of the final round in the same bootstrap (2,000 resamples of photos, seed 0).
2. Labels plus the objects confirmed by the annotator (``tools/ccn_test_posthoc_score.py``: 110 cysts, 16 white
   females). The nano detections were not in the reviewed pool. Their counted cyst detections that touch no label are
   looked up in the pool: a detection on a reviewed place gets its verdict; detections on places that were never
   reviewed are reported as such and count as false positives in the scores, which is a bias AGAINST the nano models.
   AP at IoU 0.5 and the count errors on the enlarged answer key, with paired differences CystStarNet - model.

    python tools/ccn_nano_extra.py --data ../CCN-5-reviewed5
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_colour as cc                             # noqa: E402
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_boundary_offset_check as bo                               # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_particle_candidates as pc                                 # noqa: E402
import ccn_small_object_angles as so                                 # noqa: E402
import ccn_test_posthoc_candidates as cand                           # noqa: E402
import ccn_test_posthoc_score as ps                                  # noqa: E402
import ccn_test_rescore as rs                                        # noqa: E402

FINAL = Path('results_v4/colab_ccn_star/7940a118c198')
NANO = Path('results_v4/colab_ccn_star/2a24ce4a492b')
POOL = Path('results_v4/ccn_test_posthoc/pool-1')
NANO_MODELS = [('Y8n', 'YOLOv8n-seg', 'yolov8n_full1280'), ('Y11n', 'YOLO11n-seg', 'yolo11n_full1280'),
               ('Y26n', 'YOLO26n-seg', 'yolo26n_full1280')]
NAMES = list(cs.CLASS_NAMES)
STAR = 'BR2_full_refined'


def pick_rules(data, thresholds):
    """{config: rule} chosen on valid by leave-one-photo-out mean IoU, and the per-rule mean IoU of each model."""
    ds = cs.MultiClassCystDataset(data, 'valid')
    key = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    chosen, told = {}, {}
    for _, _, config in NANO_MODELS:
        images = cg.load_predictions(ff.prepare(NANO, 'valid', 'as_predicted', config))[1]
        images = sorted(({**im, 'gt': key[im['file']]} for im in images), key=lambda im: im['file'])
        photo, iou = [], {rule: [] for rule in bo.RULES}
        for p, im in enumerate(images):
            h, w = im['height'], im['width']
            usable = so.gt_rles(im['gt'], h, w)
            crops = {g: cc.rle_crop(r) for g, _, r, _ in usable}
            dets = cg.counted([d for d in im['dets'] if int(d['cls']) < len(NAMES)], thresholds[config])
            matched, _ = cg.match(dets, im['gt'], h, w)
            by_label = {r['label']: r for r in matched if r['label'] is not None}
            for g, _, _, _ in usable:
                hit = by_label.get(g)
                if hit is None:
                    continue
                label, det = so.on_one_grid(crops[g], cc.rle_crop(tl.det_rle(hit, h, w)), pad=3)
                photo.append(p)
                for rule in bo.RULES:
                    changed = bo.apply(rule, det)
                    union = int((label | changed).sum())
                    iou[rule].append(float((label & changed).sum()) / union if union else 0.)
        photo = np.array(photo)
        iou = {rule: np.array(v) for rule, v in iou.items()}
        folds = [max(bo.RULES, key=lambda rule: iou[rule][photo != p].mean()) for p in range(len(images))]
        if len(set(folds)) != 1:
            raise SystemExit(f'{config}: the rule differs between folds: {sorted(set(folds))}')
        chosen[config] = folds[0]
        told[config] = {'rule': folds[0], 'folds': len(folds), 'matched_labels': int(len(photo)),
                        'mean_iou_by_rule': {rule: round(float(v.mean()), 4) for rule, v in iou.items()}}
        print('valid', config, told[config], flush=True)
    return chosen, told


def size_corrected(data, out, rules, thresholds, n_boot):
    final_thr = json.loads((FINAL / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    entries = ff.entries(FINAL, 'test', 'constant_rule', [ff.DRAWN[0]], final_thr)
    for key, label, config in NANO_MODELS:
        path = out / 'predictions' / f'{config}_test_{rules[config]}.json.gz'
        if not path.is_file():
            payload, images = cg.load_predictions(ff.prepare(NANO, 'test', 'as_predicted', config))
            for im in images:
                im['dets'] = [rs.with_rule(d, rules[config], im['height'], im['width']) for d in im['dets']]
            path.parent.mkdir(parents=True, exist_ok=True)
            cg.save_predictions(path, config, images, extra={'split': 'test', 'masks': 'constant_rule', 'rule': rules[config]})
        entries.append((key, label, path, thresholds[config]))
    stats = fg.statistics(fg.load_models(entries, data, 'test'), n_boot=n_boot)
    saved = json.loads(Path('paper/figures_final/test_constant_rule/statistics.json').read_text(encoding='utf-8'))['models']['BR2']
    for metric in ('mAP50', 'mAP75', 'mAP50_95', 'agnostic_mAP50_95'):
        if abs(stats['models']['BR2']['point'][metric] - saved['point'][metric]) > 1e-9:
            raise SystemExit(f'BR2 {metric}: differs from test_constant_rule/statistics.json')
    pairs = [('BR2', key, f'CystStarNet − {label}') for key, label, _ in NANO_MODELS]
    stats['comparisons'] = fg.comparisons(stats, pairs, metrics=('mAP50_95', 'mAP50', 'mAP75', 'agnostic_mAP50_95'))
    public = fg._public(stats)
    for key, _, _ in NANO_MODELS:
        p, c = public['models'][key]['point'], public['models'][key]['ci95']
        print('test size-corrected', key, {m: (round(p[m], 3), [round(x, 3) for x in c[m]]) for m in ('mAP50', 'mAP75', 'mAP50_95', 'agnostic_mAP50_95')}, flush=True)
    for row in public['comparisons']:
        if 'ci95' in row:
            print('  ', row['comparison'], row['metric'], round(row['difference'], 3), [round(x, 3) for x in row['ci95']], flush=True)
    return public


def confirmed(data, thresholds, n_boot):
    items = json.loads((POOL / 'items.json').read_text(encoding='utf-8'))
    verdicts = json.loads((POOL / 'answers.json').read_text(encoding='utf-8'))['verdicts']
    for it in items:
        it['verdict'] = verdicts[str(it['no'])]
    ds = cs.MultiClassCystDataset(data, 'test')
    key = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    sizes = {r['file_name']: (r['height'], r['width']) for r in ds.records}
    plus = {photo: list(labels) for photo, labels in key.items()}
    by_photo = {}
    for it in items:
        by_photo.setdefault(it['photo'], []).append(it)
        if it['verdict'] in ps.ADDED_CLASS:
            plus[it['photo']].append((ps.ADDED_CLASS[it['verdict']], ps.polygon_of(pc.as_rle(it['rle']))))
    final_thr = json.loads((FINAL / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    models = {STAR: cg.load_predictions(FINAL / 'predictions' / f'{STAR}_test.json.gz')[1]}
    thr = {STAR: final_thr[STAR]}
    for _, _, config in NANO_MODELS:
        models[config] = cg.load_predictions(NANO / 'predictions' / f'{config}_test.json.gz')[1]
        thr[config] = thresholds[config]

    places = {}
    for name, images in models.items():
        if name == STAR:
            continue
        n = {v: 0 for v in ps.VERDICTS}
        n['not in the reviewed pool'] = 0
        for im in images:
            h, w = im['height'], im['width']
            dets = [d for d in im['dets'] if int(d['cls']) < len(NAMES)]
            matched, _ = cg.match(cg.counted(dets, thr[name]), key[im['file']], h, w)
            for r in matched:
                if int(r['cls']) != 0 or r['outcome'] != 'extra' or r['iou'] >= cand.TOUCH:
                    continue
                here = by_photo.get(im['file'], [])
                ious = [float(mu.iou([tl.det_rle(r, h, w)], [pc.as_rle(it['rle'])], [0])[0][0]) for it in here]
                if not ious or max(ious) < cand.SAME:
                    n['not in the reviewed pool'] += 1
                else:
                    n[here[int(np.argmax(ious))]['verdict']] += 1
        places[name] = n
        print('test cyst detections touching no label', name, n, flush=True)
    rows, tally, paired = ps.score(models, plus, thr, n_boot)
    saved = json.loads((POOL / 'posthoc_report.json').read_text(encoding='utf-8'))['reviewed_plus_confirmed']['rows'][STAR]
    for metric, value in saved.items():
        if abs(rows[STAR][metric] - value) > 1e-9:
            raise SystemExit(f'{STAR} {metric}: differs from the post hoc report')
    for name, row in rows.items():
        print('test labels + confirmed', name, {k: round(v, 3) for k, v in row.items()}, flush=True)
    for name, row in paired.items():
        print('  ', name, {m: (round(v['difference'], 3), [round(x, 3) for x in v['ci95']]) for m, v in row.items()}, flush=True)
    return {'cyst_detections_touching_no_label_by_verdict': places, 'rows': rows, 'counted_cyst_detections': tally,
            'paired_photo_bootstrap': paired, 'n_boot': n_boot,
            'answer_key': {name: sum(c == i for labels in plus.values() for c, _ in labels) for i, name in enumerate(NAMES)}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_nano_extra'))
    ap.add_argument('--boot', type=int, default=2000)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    nano_thr = json.loads((NANO / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
    thresholds = {config: nano_thr[config.split('_')[0]] for _, _, config in NANO_MODELS}
    report = {'protocol': __doc__.split('    python')[0].strip(), 'count_thresholds': thresholds}
    rules, report['rules_picked_on_valid'] = pick_rules(args.data, thresholds)
    (args.out / 'nano_extra.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    report['size_corrected_test'] = size_corrected(args.data, args.out, rules, thresholds, args.boot)
    (args.out / 'nano_extra.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    report['labels_plus_confirmed_test'] = confirmed(args.data, thresholds, args.boot)
    (args.out / 'nano_extra.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    print('saved', args.out / 'nano_extra.json')


if __name__ == '__main__':
    main()
