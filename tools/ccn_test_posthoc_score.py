"""After the single test evaluation: what the "cyst detections on no label" were, by the user's review of the pool.

AFTER-THE-FACT ANALYSIS (plan fixed in PROGRESS_V4.md before the answers). ``reports/final_test.json`` and the test
label files are not changed. Two results, for the five models of the test table at the count thresholds fixed on valid:
1. every counted cyst detection that touches no label, by the user's verdict of its place
   (cyst / female / no object / cannot tell);
2. sensitivity: the scores when the places the user called cyst or female are added to the answer key
   ("cannot tell" is not added). Only AP at IoU 0.5 and the count errors are reported: the added outline is one model's
   mask, so stricter IoU levels would favour that model.
The scores on the unchanged answer key are computed first and must equal the test report (same code path), or it stops.

    python tools/ccn_test_posthoc_score.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198 \
        --pool results_v4/ccn_test_posthoc/pool-1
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
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_particle_candidates as pc                                 # noqa: E402
import ccn_test_posthoc_candidates as cand                           # noqa: E402

NAMES = list(cs.CLASS_NAMES)
MODELS = cand.MODELS
PRIMARY = MODELS[0]
VERDICTS = ('cyst', 'female', 'particle', 'skip')                    # particle = "no object" in the pool window
ADDED_CLASS = {'cyst': 0, 'female': 1}
AP50 = ('mAP50', 'CCN_AP50', 'FEMALE-CCN_AP50')
REPORT_KEYS = {'mAP50': 'mask_mAP50', 'CCN_AP50': 'CCN_mask_AP50', 'FEMALE-CCN_AP50': 'FEMALE_mask_AP50'}


def polygon_of(rle):
    """The largest closed outline of a mask, as the pixel polygon an answer key holds."""
    def area(p):
        x, y = np.asarray(p, float).T
        return abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))) / 2
    return np.asarray(max(cg.outline(rle), key=area), float)


def score(models, key, thresholds, n_boot):
    """AP at IoU 0.5, count errors and the counted-cyst tally of every model on the answer key ``key``."""
    rows, tally, loaded = {}, {}, {}
    for name, images in models.items():
        images = sorted(({**im, 'gt': key[im['file']]} for im in images), key=lambda im: im['file'])
        segm = tl.coco_evaluate(images, NAMES, max_dets=100)['segm']
        counts = tl.count_errors(images, NAMES, thresholds[name])
        rows[name] = {'mAP50': segm['mAP50'], 'CCN_AP50': segm['per_class']['CCN']['AP50'],
                      'FEMALE-CCN_AP50': segm['per_class']['FEMALE-CCN']['AP50'],
                      'CCN_count_MAE': counts['CCN']['MAE'], 'FEMALE_count_MAE': counts['FEMALE-CCN']['MAE']}
        n = {'found': 0, 'on a female label': 0, 'on no label': 0}
        for im in images:
            matched, _ = cg.match(cg.counted(im['dets'], thresholds[name]), im['gt'], im['height'], im['width'])
            for r in matched:
                if int(r['cls']) == 0:
                    n[cand.TALLY[r['outcome']]] += 1
        tally[name], loaded[name] = n, images
    if not n_boot:
        return rows, tally, None
    n_photos = len(key)
    terms = {name: st.per_image_terms(images, len(NAMES)) for name, images in loaded.items()}
    points = {name: st.summary(t, range(n_photos), NAMES) for name, t in terms.items()}
    boot = st.bootstrap(terms, n_photos, NAMES, n_boot=n_boot)
    paired = {f'{PRIMARY} - {name}': {m: st.paired_difference(boot[PRIMARY][m], boot[name][m], points[PRIMARY][m], points[name][m])
                                      for m in AP50} for name in models if name != PRIMARY}
    return rows, tally, paired


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--boot', type=int, default=2000)
    args = parser.parse_args(argv)
    items = json.loads((args.pool / 'items.json').read_text(encoding='utf-8'))
    answers_bytes = (args.pool / 'answers.json').read_bytes()
    verdicts = json.loads(answers_bytes.decode('utf-8'))['verdicts']
    missing = [it['no'] for it in items if str(it['no']) not in verdicts]
    if missing:
        raise SystemExit(f'{len(missing)} items have no saved verdict, e.g. {missing[:10]}; the review is not finished')
    for it in items:
        it['verdict'] = verdicts[str(it['no'])]
    report = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))
    thresholds = {name: report['key']['count_thresholds'][name] for name in MODELS}
    ds = cs.MultiClassCystDataset(args.data, 'test')
    key = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    sizes = {r['file_name']: (r['height'], r['width']) for r in ds.records}
    models = {name: cg.load_predictions(args.bundle / 'predictions' / f'{name}_test.json.gz')[1] for name in MODELS}

    # ---- 1. every counted cyst detection that touches no label, by the verdict of its place
    by_photo = {}
    for it in items:
        by_photo.setdefault(it['photo'], []).append(it)
    per_model = {}
    for name, images in models.items():
        n = {v: 0 for v in VERDICTS}
        for im in images:
            h, w = im['height'], im['width']
            dets = [d for d in im['dets'] if int(d['cls']) < len(NAMES)]
            matched, _ = cg.match(cg.counted(dets, thresholds[name]), key[im['file']], h, w)
            for r in matched:
                if int(r['cls']) != 0 or r['outcome'] != 'extra' or r['iou'] >= cand.TOUCH:
                    continue
                here = by_photo[im['file']]
                ious = [float(mu.iou([tl.det_rle(r, h, w)], [pc.as_rle(it['rle'])], [0])[0][0]) for it in here]
                if max(ious) < cand.SAME:
                    raise SystemExit(f'{name} {im["file"]}: a detection has no item in the pool')
                n[here[int(np.argmax(ious))]['verdict']] += 1
        per_model[name] = n
    by_models = {str(k): {v: sum(len(it['systems']) == k and it['verdict'] == v for it in items) for v in VERDICTS}
                 for k in range(1, len(MODELS) + 1)}
    all_items = {v: sum(it['verdict'] == v for it in items) for v in VERDICTS}

    # ---- 2. sensitivity: the same predictions on the answer key plus the places called cyst or female
    base_rows, base_tally, _ = score(models, key, thresholds, 0)
    told = {row['config']: row for row in report['reviewed_labels']['rows']}
    for name in MODELS:                                  # same code path as the report, or stop
        for mine, theirs in list(REPORT_KEYS.items()) + [('CCN_count_MAE', 'CCN_count_MAE'), ('FEMALE_count_MAE', 'FEMALE_count_MAE')]:
            if abs(base_rows[name][mine] - told[name][theirs]) > 5e-5:
                raise SystemExit(f'{name} {mine}: {base_rows[name][mine]} here, {told[name][theirs]} in the test report')
        if base_tally[name] != report['reviewed_labels']['counted_cyst_detections'][name]:
            raise SystemExit(f'{name}: counted cyst detections differ from the test report')
    plus, added, agreement = {photo: list(labels) for photo, labels in key.items()}, {'cyst': 0, 'female': 0}, []
    for it in items:
        if it['verdict'] not in ADDED_CLASS:
            continue
        rle, (h, w) = pc.as_rle(it['rle']), sizes[it['photo']]
        polygon = polygon_of(rle)
        agreement.append(float(mu.iou([tl.polygon_rle(polygon, h, w)], [rle], [0])[0][0]))
        plus[it['photo']].append((ADDED_CLASS[it['verdict']], polygon))
        added[it['verdict']] += 1
    plus_rows, plus_tally, paired = score(models, plus, thresholds, args.boot)
    counts = lambda k: {name: sum(c == i for labels in k.values() for c, _ in labels) for i, name in enumerate(NAMES)}   # noqa: E731

    out = {'schema': 'ccn.test_posthoc_report.v1',
           'note': 'After-the-fact analysis, done after the single test evaluation and after its results were seen. The test '
                   'report is not changed. The pool holds only places where one of the five models counted a cyst; objects '
                   'that no model counted are still missing from the answer key. One reviewer; every tile started as "no object".',
           'answers_sha256': hashlib.sha256(answers_bytes).hexdigest(), 'count_thresholds': thresholds,
           'pool_items_by_verdict': all_items, 'pool_items_by_number_of_models': by_models,
           'cyst_detections_touching_no_label_by_verdict': per_model,
           'answer_key': {'reviewed': counts(key), 'reviewed_plus_confirmed': counts(plus), 'added': added,
                          'outline_to_mask_iou_min': min(agreement) if agreement else None},
           'reviewed': {'rows': base_rows, 'counted_cyst_detections': base_tally},
           'reviewed_plus_confirmed': {'rows': plus_rows, 'counted_cyst_detections': plus_tally, 'paired_photo_bootstrap': paired,
                                       'n_boot': args.boot}}
    (args.pool / 'posthoc_report.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('pool items by verdict:', all_items, '| by number of models:', by_models)
    print('answer key:', out['answer_key'])
    for name in MODELS:
        print(f'{name:18s} no-label cyst detections by verdict {per_model[name]}')
    for title, rows, tally in (('reviewed labels (the test report)', base_rows, base_tally),
                               ('reviewed labels + confirmed places (after the fact)', plus_rows, plus_tally)):
        print(title)
        for name in MODELS:
            r = rows[name]
            print(f"  {name:18s} mAP50 {r['mAP50']:.4f} cyst AP50 {r['CCN_AP50']:.4f} female AP50 {r['FEMALE-CCN_AP50']:.4f} "
                  f"cyst MAE {r['CCN_count_MAE']:.2f} female MAE {r['FEMALE_count_MAE']:.2f} | counted cysts {tally[name]}")
    for name, q in (paired or {}).items():
        print(f'  {name}: ' + ', '.join(f"{m} {q[m]['difference']:+.4f} [{q[m]['ci95'][0]:+.4f}, {q[m]['ci95'][1]:+.4f}]" for m in AP50))


if __name__ == '__main__':
    main()
