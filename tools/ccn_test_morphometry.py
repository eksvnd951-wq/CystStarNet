"""Post hoc, descriptive: size measured from the predicted masks against the label polygons on the TEST set.

Why test and not valid: part of the valid labels were added with model-predicted outlines (label revision), which
would favour the model that drew them; no test label was added that way. This is a post hoc analysis of predictions
that were already scored (masks as predicted, count thresholds of the final round); nothing is trained, chosen or
re-scored, and no setting depends on it.

Objects: test labels matched (IoU >= 0.5, one-to-one, counted detections) by every model, so all models are measured
on the same labels. Per object: area ratio (predicted / label), absolute area error, and absolute error of the long
and short axes of the moment ellipse (px). Size thirds by the square root of the label area. Paired differences
CystStarNet - each model: mean over objects with a 95% interval from 2,000 bootstrap resamples of photos (seed 0).

    python tools/ccn_test_morphometry.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
from ccn_small_object_angles import axes                             # noqa: E402

MODELS = ff.DRAWN + [m for m in ff.EXTRA if m[0] == 'BR2c']
# YOLO nano models (CCN_Nano_Colab run, 2026-11-20): same settings as the s models; count thresholds chosen on valid
NANO_BUNDLE = Path('results_v4/colab_ccn_star/2a24ce4a492b')
NANO = [('Y8n', 'YOLOv8n-seg', 'yolov8n_full1280'), ('Y11n', 'YOLO11n-seg', 'yolo11n_full1280'),
        ('Y26n', 'YOLO26n-seg', 'yolo26n_full1280')]
REFERENCE = 'BR2'


def crop(rle, box):
    x0, y0, x1, y1 = box
    return mu.decode(rle)[y0:y1, x0:x1].astype(bool)


def measure(model):
    """{(photo index, label index): metrics} of the labels this model matched."""
    out = {}
    for p, photo in enumerate(model['images']):
        h, w = photo['height'], photo['width']
        rows, _ = cg.match(cg.counted(photo['dets'], model['thresholds']), photo['gt'], h, w)
        for row in rows:
            if row['label'] is None:
                continue
            cls, polygon = photo['gt'][row['label']]
            label_rle, det_rle = tl.polygon_rle(polygon, h, w), tl.det_rle(row, h, w)
            bx = np.array(mu.toBbox([label_rle, det_rle]))
            box = (int(max(0, bx[:, 0].min() - 2)), int(max(0, bx[:, 1].min() - 2)),
                   int(min(w, (bx[:, 0] + bx[:, 2]).max() + 2)), int(min(h, (bx[:, 1] + bx[:, 3]).max() + 2)))
            a, b = crop(label_rle, box), crop(det_rle, box)
            (la, sa), (lb, sb) = axes(a), axes(b)
            out[(p, row['label'])] = {'cls': int(cls), 'label_sqrt_area': float(np.sqrt(a.sum())),
                                      'area_ratio': float(b.sum() / a.sum()), 'abs_area_err': abs(float(b.sum() / a.sum()) - 1),
                                      'abs_long_err_px': abs(lb - la), 'abs_short_err_px': abs(sb - sa)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_test_morphometry'))
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--with-nano', action='store_true', help='add the three YOLO nano models (common labels of all)')
    args = ap.parse_args(argv)
    thresholds = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    entries = ff.entries(args.bundle, 'test', 'as_predicted', MODELS, thresholds)
    if args.with_nano:
        nano_thr = json.loads((NANO_BUNDLE / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
        entries += ff.entries(NANO_BUNDLE, 'test', 'as_predicted', NANO,
                              {config: nano_thr[config.split('_')[0]] for _, _, config in NANO})
    models = fg.load_models(entries, args.data, 'test')
    found = {key: measure(model) for key, model in models.items()}
    common = sorted(set.intersection(*(set(v) for v in found.values())))
    size = np.array([found[REFERENCE][k]['label_sqrt_area'] for k in common])
    edges = np.percentile(size, [100 / 3, 200 / 3])
    third = np.digitize(size, edges)                                   # 0 small, 1 middle, 2 large
    photo = np.array([k[0] for k in common])
    n_photos = len(models[REFERENCE]['images'])
    rng = np.random.default_rng(0)
    resamples = rng.integers(0, n_photos, size=(args.boot, n_photos))
    metrics = ('area_ratio', 'abs_area_err', 'abs_long_err_px', 'abs_short_err_px')
    groups = {'all': np.ones(len(common), bool), 'small_third': third == 0, 'middle_third': third == 1,
              'large_third': third == 2, 'cysts': np.array([found[REFERENCE][k]['cls'] == 0 for k in common]),
              'white_females': np.array([found[REFERENCE][k]['cls'] == 1 for k in common])}
    report = {'protocol': __doc__.split('    python')[0].strip(), 'n_common_labels': len(common),
              'size_third_edges_sqrt_area_px': [round(float(e), 1) for e in edges],
              'matched_per_model': {k: len(v) for k, v in found.items()}, 'groups': {}}
    for name, mask in groups.items():
        g = {'n': int(mask.sum()), 'models': {}, 'difference_from_' + REFERENCE: {}}
        for key in found:
            values = {m: np.array([found[key][k][m] for k in common])[mask] for m in metrics}
            g['models'][key] = {'median_area_ratio': round(float(np.median(values['area_ratio'])), 4),
                                'mean_area_ratio': round(float(np.mean(values['area_ratio'])), 4),
                                **{f'median_{m}': round(float(np.median(values[m])), 4) for m in metrics[1:]}}
            if key == REFERENCE:
                continue
            diffs = {}
            ref = {m: np.array([found[REFERENCE][k][m] for k in common])[mask] for m in metrics}
            ph = photo[mask]
            for m in metrics:
                d = ref[m] - values[m]
                sums = np.bincount(ph, weights=d, minlength=n_photos)
                counts = np.bincount(ph, minlength=n_photos).astype(float)
                with np.errstate(invalid='ignore', divide='ignore'):
                    boot = sums[resamples].sum(1) / counts[resamples].sum(1)
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                diffs[m] = {'mean_difference': round(float(d.mean()), 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)]}
            g['difference_from_' + REFERENCE][key] = diffs
        report['groups'][name] = g
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ('test_morphometry_with_nano.json' if args.with_nano else 'test_morphometry.json')).write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for name in ('all', 'small_third'):
        g = report['groups'][name]
        print(name, g['n'], {k: (v['median_area_ratio'], v['median_abs_area_err'], v['median_abs_short_err_px'])
                             for k, v in g['models'].items()})
        for key, d in g['difference_from_' + REFERENCE].items():
            print('  BR2 -', key, {m: (x['mean_difference'], x['ci95']) for m, x in d.items()})
    print('saved', args.out)


if __name__ == '__main__':
    main()
