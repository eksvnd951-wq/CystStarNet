"""95% intervals for the values of Tables 1 and 2 of the manuscript that had none saved (post hoc, 2026-12-02).

Nothing is trained, chosen or re-scored: the predictions, count thresholds and answer keys are those of the earlier
analyses, and every point estimate must equal the saved one or the run stops. All intervals are percentile intervals
from 2,000 bootstrap resamples of the 50 test photos (seed 0), as for the AP metrics.

1. Counts per photo: MAE and CCC of each model and class (``ccn_paper_figures.count_summary``, the values of the
   former supplementary figure of the count intervals).
2. Mask mAP50 on the annotations plus the objects confirmed by the annotator (``ccn_test_posthoc_score``,
   ``ccn_nano_extra``): the interval of each model from the bootstrap that gave the paired differences.
3. Size agreement (``ccn_test_morphometry --with-nano``): the median over the objects of the resampled photos.

    python tools/ccn_table_intervals.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_nano_extra as nx                                          # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402
import ccn_particle_candidates as pc                                 # noqa: E402
import ccn_test_morphometry as mm                                    # noqa: E402
import ccn_test_posthoc_score as ps                                  # noqa: E402

NAMES = list(cs.CLASS_NAMES)
N_BOOT, SEED = 2000, 0


def count_intervals(data_root, bundle, thresholds):
    way, folder, _ = pf.READINGS[0]
    _, stats = pf.round_stats(bundle, data_root, way, folder, thresholds)
    nano = pf.nano_statistics(data_root)[1]
    summary = pf.count_summary({**stats['models'], **nano['models']}, pf.SLOTS, n_boot=N_BOOT, seed=SEED)
    return {key: {name: {m: [float(v) for v in values] for m, values in d.items()} for name, d in told.items()}
            for key, told in summary.items()}


def supplemented_intervals(data_root, bundle):
    items = json.loads((nx.POOL / 'items.json').read_text(encoding='utf-8'))
    verdicts = json.loads((nx.POOL / 'answers.json').read_text(encoding='utf-8'))['verdicts']
    ds = cs.MultiClassCystDataset(data_root, 'test')
    plus = {r['file_name']: list(ds.gt_polygons(i)) for i, r in enumerate(ds.records)}
    for it in items:
        verdict = verdicts[str(it['no'])]
        if verdict in ps.ADDED_CLASS:
            plus[it['photo']].append((ps.ADDED_CLASS[verdict], ps.polygon_of(pc.as_rle(it['rle']))))
    paths = {name: bundle / 'predictions' / f'{name}_test.json.gz' for name in ps.MODELS}
    paths.update({config: nx.NANO / 'predictions' / f'{config}_test.json.gz' for _, _, config in nx.NANO_MODELS})
    terms = {}
    for name, path in paths.items():
        images = sorted(({**im, 'gt': plus[im['file']]} for im in cg.load_predictions(path)[1]), key=lambda im: im['file'])
        terms[name] = st.per_image_terms(images, len(NAMES))
    n = len(plus)
    boot = st.bootstrap(terms, n, NAMES, N_BOOT, SEED)
    saved = {**json.loads((nx.POOL / 'posthoc_report.json').read_text(encoding='utf-8'))['reviewed_plus_confirmed']['rows'],
             **json.loads(Path('results_v4/ccn_nano_extra/nano_extra.json').read_text(encoding='utf-8'))['labels_plus_confirmed_test']['rows']}
    out = {}
    for name, t in terms.items():
        point = st.summary(t, range(n), NAMES)
        out[name] = {}
        for metric in ps.AP50:
            if abs(point[metric] - saved[name][metric]) > 1e-9:
                raise SystemExit(f'{name} {metric}: {point[metric]} here, {saved[name][metric]} saved')
            out[name][metric] = {'point': float(point[metric]), 'ci95': [float(v) for v in st.interval(boot[name][metric])]}
    return out


def size_intervals(data_root, bundle, thresholds):
    entries = ff.entries(bundle, 'test', 'as_predicted', mm.MODELS, thresholds)
    nano_thr = json.loads((mm.NANO_BUNDLE / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
    entries += ff.entries(mm.NANO_BUNDLE, 'test', 'as_predicted', mm.NANO,
                          {config: nano_thr[config.split('_')[0]] for _, _, config in mm.NANO})
    models = fg.load_models(entries, data_root, 'test')
    found = {key: mm.measure(model) for key, model in models.items()}
    common = sorted(set.intersection(*(set(v) for v in found.values())))
    size = np.array([found[mm.REFERENCE][k]['label_sqrt_area'] for k in common])
    third = np.digitize(size, np.percentile(size, [100 / 3, 200 / 3]))
    photo = np.array([k[0] for k in common])
    n_photos = len(models[mm.REFERENCE]['images'])
    resamples = np.random.default_rng(SEED).integers(0, n_photos, size=(N_BOOT, n_photos))
    times = np.stack([np.bincount(r, minlength=n_photos) for r in resamples])      # how often each photo is drawn
    saved = json.loads(Path('results_v4/ccn_test_morphometry/test_morphometry_with_nano.json').read_text(encoding='utf-8'))
    assert saved['n_common_labels'] == len(common), 'objects differ from the saved analysis'
    out = {}
    for group, mask in (('all', np.ones(len(common), bool)), ('small_third', third == 0)):
        out[group] = {}
        for key in found:
            out[group][key] = {}
            for metric in ('area_ratio', 'abs_area_err', 'abs_long_err_px', 'abs_short_err_px'):
                values = np.array([found[key][k][metric] for k in common])[mask]
                median = float(np.median(values))
                if abs(round(median, 4) - saved['groups'][group]['models'][key][f'median_{metric}']) > 1e-9:
                    raise SystemExit(f'{group} {key} {metric}: median differs from the saved analysis')
                weights = times[:, photo[mask]]
                boot = [np.median(np.repeat(values, w)) for w in weights if w.sum()]
                lo, hi = np.percentile(boot, [2.5, 97.5])
                out[group][key][metric] = {'median': median, 'ci95': [float(lo), float(hi)]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_table_intervals'))
    args = ap.parse_args(argv)
    thresholds = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    report = {'protocol': __doc__.split('    python')[0].strip(), 'n_boot': N_BOOT, 'seed': SEED,
              'counts': count_intervals(args.data, args.bundle, thresholds),
              'annotations_plus_confirmed': supplemented_intervals(args.data, args.bundle),
              'size_medians': size_intervals(args.data, args.bundle, thresholds)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'table_intervals.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for key, told in report['counts'].items():
        print('counts', key, {n: {m: [round(v, 3) for v in x] for m, x in d.items()} for n, d in told.items()})
    for name, row in report['annotations_plus_confirmed'].items():
        print('plus', name, round(row['mAP50']['point'], 3), [round(v, 3) for v in row['mAP50']['ci95']])
    for key, row in report['size_medians']['all'].items():
        print('size', key, {m: (round(x['median'], 3), [round(v, 3) for v in x['ci95']]) for m, x in row.items()})
    print('saved', args.out / 'table_intervals.json')


if __name__ == '__main__':
    main()
