"""Size agreement (test) of CystStarNet and the comparison models trained at library defaults.

Post hoc (2026-12-14), the procedure of ``ccn_test_morphometry`` unchanged: test annotations matched (IoU >= 0.5,
one-to-one, counted detections) by every model in the list, so all models are measured on the same annotations;
area ratio, absolute area error and absolute errors of the major and minor axes of the moment ellipse; size thirds
by the square root of the annotation area; paired differences CystStarNet − each model with 2,000 bootstrap
resamples of photos (seed 0). Models: CystStarNet (refined and coarse masks) and the default-setting models
present in the bundle; count thresholds of the default models from ``ccn_default_score`` (chosen on valid).

    python tools/ccn_default_morphometry.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_defaults
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
import ccn_default_score as ds                                       # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_test_morphometry as mm                                    # noqa: E402

REFERENCE = mm.REFERENCE
METRICS = ('area_ratio', 'abs_area_err', 'abs_long_err_px', 'abs_short_err_px')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--score', type=Path, default=ds.SCORE)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_default_morphometry'))
    ap.add_argument('--boot', type=int, default=2000)
    args = ap.parse_args(argv)
    present = ds.prepare_run(args.bundle)
    final_thr = json.loads((ff_bundle() / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    entries = ff.entries(ff_bundle(), 'test', 'as_predicted', [m for m in mm.MODELS if m[0] in (REFERENCE, 'BR2c')], final_thr)
    thr = json.loads((args.score / 'baseline_valid.json').read_text(encoding='utf-8'))['thresholds']
    entries += ff.entries(args.bundle, 'test', 'as_predicted', present, {c: thr[c] for _, _, c in present})
    models = fg.load_models(entries, args.data, 'test')
    found = {key: mm.measure(model) for key, model in models.items()}
    common = sorted(set.intersection(*(set(v) for v in found.values())))
    size = np.array([found[REFERENCE][k]['label_sqrt_area'] for k in common])
    edges = np.percentile(size, [100 / 3, 200 / 3])
    third = np.digitize(size, edges)
    photo = np.array([k[0] for k in common])
    n_photos = len(models[REFERENCE]['images'])
    resamples = np.random.default_rng(0).integers(0, n_photos, size=(args.boot, n_photos))
    groups = {'all': np.ones(len(common), bool), 'small_third': third == 0, 'middle_third': third == 1,
              'large_third': third == 2, 'cysts': np.array([found[REFERENCE][k]['cls'] == 0 for k in common]),
              'white_females': np.array([found[REFERENCE][k]['cls'] == 1 for k in common])}
    report = {'protocol': __doc__.split('    python')[0].strip(), 'n_common_labels': len(common),
              'models': {key: label for key, label, _ in present}, 'bundle': args.bundle.name,
              'size_third_edges_sqrt_area_px': [round(float(e), 1) for e in edges],
              'matched_per_model': {k: len(v) for k, v in found.items()}, 'groups': {}}
    for name, mask in groups.items():
        g = {'n': int(mask.sum()), 'models': {}, 'difference_from_' + REFERENCE: {}}
        ref = {m: np.array([found[REFERENCE][k][m] for k in common])[mask] for m in METRICS}
        ph = photo[mask]
        for key in found:
            values = {m: np.array([found[key][k][m] for k in common])[mask] for m in METRICS}
            g['models'][key] = {'median_area_ratio': round(float(np.median(values['area_ratio'])), 4),
                                'mean_area_ratio': round(float(np.mean(values['area_ratio'])), 4),
                                **{f'median_{m}': round(float(np.median(values[m])), 4) for m in METRICS[1:]}}
            boot_medians = {}
            for m in METRICS:                                          # interval of the median, photos resampled
                per_photo = [values[m][ph == p] for p in range(n_photos)]
                boot_medians[m] = [float(np.median(np.concatenate([per_photo[p] for p in r]))) if any(len(per_photo[p]) for p in r)
                                   else np.nan for r in resamples]
            g['models'][key]['median_ci95'] = {m: [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]
                                               for m, v in boot_medians.items()}
            if key == REFERENCE:
                continue
            diffs = {}
            for m in METRICS:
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
    (args.out / 'test_morphometry_defaults.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for name in ('all', 'small_third'):
        g = report['groups'][name]
        print(name, g['n'], {k: (v['median_area_ratio'], v['median_abs_area_err'], v['median_abs_short_err_px'])
                             for k, v in g['models'].items()})
        for key, d in g['difference_from_' + REFERENCE].items():
            print('  BR2 -', key, {m: (x['mean_difference'], x['ci95']) for m, x in d.items()})
    print('saved', args.out)


def ff_bundle():
    return Path('results_v4/colab_ccn_star/7940a118c198')


if __name__ == '__main__':
    main()
