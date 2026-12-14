"""The table values of the seven compared models, computed for the added model (StarDist).

Post hoc (2026-12-13), with the procedures already used for the other models; nothing is chosen from the test split.
1. Counts per class (MAE, CCC) with 95% intervals: ``ccn_paper_figures.count_summary`` (same resamples of photos).
2. Total count per image: ``ccn_total_counts.told`` (annotations, and annotations plus the confirmed objects).
3. Size agreement: the annotations matched by all seven models of the saved analysis (``test_morphometry_with_nano``)
   stay the reference set, so the published values of the seven models do not change. Each added model is measured on
   the annotations of that set that it also matched (their number is reported), with CystStarNet on the same objects.
4. Morphological size correction and annotations plus the confirmed objects: ``ccn_nano_extra`` with the added models
   in the place of the nano models. A model without one rule winning in every validation fold gets no size correction.
   The detections of the added models were not in the reviewed pool; those on places never reviewed count as false.

    python tools/ccn_baseline_extra.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/<id>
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
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
import ccn_baseline_score as bs                                      # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_nano_extra as nx                                          # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402
import ccn_particle_candidates as pc                                 # noqa: E402
import ccn_test_morphometry as mm                                    # noqa: E402
import ccn_test_posthoc_score as ps                                  # noqa: E402
import ccn_total_counts as tc                                        # noqa: E402

N_BOOT, SEED = 2000, 0
SCORE = Path('results_v4/ccn_baseline_score')
KEYS = [key for key, _, _ in bs.ADDED]


def counts(data, bundle, thresholds):
    entries = [(key, label, bundle / 'predictions' / f'{config}_test.json.gz', thresholds[config]) for key, label, config in bs.ADDED]
    stats = fg.statistics(fg.load_models(entries, data, 'test'), n_boot=2)       # counts only; the intervals are below
    told = json.loads((SCORE / 'baseline_test.json').read_text(encoding='utf-8'))['models']
    for key in KEYS:
        for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
            assert abs(stats['models'][key]['point'][metric] - told[key]['point'][metric]) < 1e-9, (key, metric)
    summary = pf.count_summary(stats['models'], KEYS, n_boot=N_BOOT, seed=SEED)
    per_class = {key: {name: {m: [float(v) for v in values] for m, values in d.items()} for name, d in t.items()}
                 for key, t in summary.items()}
    ds = cs.MultiClassCystDataset(data, 'test')
    order = [r['file_name'] for r in ds.records]
    items = json.loads((nx.POOL / 'items.json').read_text(encoding='utf-8'))
    verdicts = json.loads((nx.POOL / 'answers.json').read_text(encoding='utf-8'))['verdicts']
    added = np.zeros(len(order))
    for it in items:
        if verdicts[str(it['no'])] in ps.ADDED_CLASS:
            added[order.index(it['photo'])] += 1
    n = len(order)
    resamples = np.random.default_rng(tc.SEED).integers(0, n, size=(tc.N_BOOT, n))
    total = {}
    for key in KEYS:
        rows = stats['models'][key]['_counts']
        x, y = np.array([sum(r[0]) for r in rows], float), np.array([sum(r[1]) for r in rows], float)
        total[key] = {'annotations': tc.told(x, y, resamples), 'supplemented': tc.told(x + added, y, resamples)}
    return per_class, total


def sizes(data, bundle, thresholds):
    final_thr = json.loads((bs.FINAL / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    nano_thr = json.loads((mm.NANO_BUNDLE / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
    entries = ff.entries(bs.FINAL, 'test', 'as_predicted', mm.MODELS, final_thr)
    entries += ff.entries(mm.NANO_BUNDLE, 'test', 'as_predicted', mm.NANO, {c: nano_thr[c.split('_')[0]] for _, _, c in mm.NANO})
    seven = [key for key, *_ in entries]
    entries += [(key, label, bundle / 'predictions' / f'{config}_test.json.gz', thresholds[config]) for key, label, config in bs.ADDED]
    models = fg.load_models(entries, data, 'test')
    found = {key: mm.measure(model) for key, model in models.items()}
    common = sorted(set.intersection(*(set(found[k]) for k in seven)))
    saved = json.loads(Path('results_v4/ccn_test_morphometry/test_morphometry_with_nano.json').read_text(encoding='utf-8'))
    assert saved['n_common_labels'] == len(common), 'objects differ from the saved analysis'
    size = np.array([found[mm.REFERENCE][k]['label_sqrt_area'] for k in common])
    third = np.digitize(size, np.percentile(size, [100 / 3, 200 / 3]))           # the thirds of the saved analysis
    small = third == 0
    n_photos = len(models[mm.REFERENCE]['images'])
    resamples = np.random.default_rng(SEED).integers(0, n_photos, size=(N_BOOT, n_photos))
    times = np.stack([np.bincount(r, minlength=n_photos) for r in resamples])
    out = {'n_reference_annotations': len(common), 'n_reference_small': int(small.sum()),
           'matched_per_model': {k: len(found[k]) for k in KEYS}, 'models': {}}
    for key in KEYS:
        also = np.array([k in found[key] for k in common])
        out['models'][key] = {}
        for group, mask in (('all', also), ('small_third', also & small), ('middle_third', also & (third == 1)),
                            ('large_third', also & (third == 2))):
            kept = [k for k, keep in zip(common, mask) if keep]
            photo = np.array([k[0] for k in kept])
            told = {'n': len(kept)}
            for who in (key, mm.REFERENCE):
                told[who] = {}
                for metric in ('area_ratio', 'abs_area_err', 'abs_long_err_px', 'abs_short_err_px'):
                    values = np.array([found[who][k][metric] for k in kept])
                    boot = [np.median(np.repeat(values, w)) for w in times[:, photo] if w.sum()]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    told[who][metric] = {'median': float(np.median(values)), 'ci95': [float(lo), float(hi)]}
            told['difference_from_' + mm.REFERENCE] = {}             # mean of CystStarNet minus the model, as the saved analysis
            for metric in ('area_ratio', 'abs_area_err', 'abs_long_err_px', 'abs_short_err_px'):
                d = np.array([found[mm.REFERENCE][k][metric] - found[key][k][metric] for k in kept])
                sums = np.bincount(photo, weights=d, minlength=n_photos)
                each = np.bincount(photo, minlength=n_photos).astype(float)
                with np.errstate(invalid='ignore', divide='ignore'):
                    boot = sums[resamples].sum(1) / each[resamples].sum(1)
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
                told['difference_from_' + mm.REFERENCE][metric] = {'mean_difference': float(d.mean()), 'ci95': [float(lo), float(hi)]}
            out['models'][key][group] = told
            print('size', key, group, told['n'], {m: round(v['median'], 3) for m, v in told[key].items()}, flush=True)
    return out


def sensitivity(data, bundle, out, thresholds):
    nx.NANO = bundle
    rules, picked, failed = {}, {}, {}
    for entry in bs.ADDED:
        nx.NANO_MODELS = [entry]
        try:
            rule, told = nx.pick_rules(data, thresholds)
            rules.update(rule)
            picked.update(told)
        except SystemExit as stop:
            failed[entry[2]] = str(stop)
            print('no size correction:', stop, flush=True)
    report = {'rules_picked_on_valid': picked, 'no_single_rule_on_valid': failed}
    nx.NANO_MODELS = [e for e in bs.ADDED if e[2] in rules]
    if nx.NANO_MODELS:
        report['size_corrected_test'] = nx.size_corrected(data, out, rules, thresholds, N_BOOT)
    nx.NANO_MODELS = list(bs.ADDED)
    report['labels_plus_confirmed_test'] = nx.confirmed(data, thresholds, N_BOOT)
    return report


def supplemented_intervals(data, bundle, rows):
    """95% intervals of the AP50 values on the annotations plus the confirmed objects (as ``ccn_table_intervals``)."""
    items = json.loads((nx.POOL / 'items.json').read_text(encoding='utf-8'))
    verdicts = json.loads((nx.POOL / 'answers.json').read_text(encoding='utf-8'))['verdicts']
    ds = cs.MultiClassCystDataset(data, 'test')
    plus = {r['file_name']: list(ds.gt_polygons(i)) for i, r in enumerate(ds.records)}
    for it in items:
        verdict = verdicts[str(it['no'])]
        if verdict in ps.ADDED_CLASS:
            plus[it['photo']].append((ps.ADDED_CLASS[verdict], ps.polygon_of(pc.as_rle(it['rle']))))
    terms = {}
    for _, _, config in bs.ADDED:
        images = cg.load_predictions(bundle / 'predictions' / f'{config}_test.json.gz')[1]
        images = sorted(({**im, 'gt': plus[im['file']]} for im in images), key=lambda im: im['file'])
        terms[config] = st.per_image_terms(images, len(nx.NAMES))
    boot = st.bootstrap(terms, len(plus), nx.NAMES, N_BOOT, SEED)
    out = {}
    for config, t in terms.items():
        point = st.summary(t, range(len(plus)), nx.NAMES)
        out[config] = {}
        for metric in ps.AP50:
            assert abs(point[metric] - rows[config][metric]) < 1e-9, (config, metric)
            out[config][metric] = {'point': float(point[metric]), 'ci95': [float(v) for v in st.interval(boot[config][metric])]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_baseline_extra'))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    saved = json.loads((SCORE / 'baseline_valid.json').read_text(encoding='utf-8'))
    assert saved['bundle'] == args.bundle.name
    thresholds = {config: saved['thresholds'][config] for _, _, config in bs.ADDED}
    report = {'protocol': __doc__.split('    python')[0].strip(), 'bundle': args.bundle.name, 'count_thresholds': thresholds}
    report['counts'], report['total_counts'] = counts(args.data, args.bundle, thresholds)
    report['size'] = sizes(args.data, args.bundle, thresholds)
    report.update(sensitivity(args.data, args.bundle, args.out, thresholds))
    report['annotations_plus_confirmed'] = supplemented_intervals(args.data, args.bundle, report['labels_plus_confirmed_test']['rows'])
    (args.out / 'baseline_extra.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    print('saved', args.out / 'baseline_extra.json')


if __name__ == '__main__':
    main()
