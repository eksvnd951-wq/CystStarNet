"""Agreement of the total count per photo (white females + cysts) with the manual count (post hoc, 2026-12-11).

Nothing is trained, chosen or re-scored: the counts per photo are those of Table 2 (class-specific count thresholds
fixed on the validation set), and the total is the sum of the two class counts. Host suitability is commonly scored by
the number of females and cysts together, so the total shows how far the lower agreement of cysts comes from the
division of the objects into two classes. Intervals: percentile intervals from 2,000 bootstrap resamples of the 50
test photos (seed 0), the resamples of the other count intervals.

Also given with the objects confirmed by the annotator added to the manual count (supplemented annotations).

    python tools/ccn_total_counts.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_star as cs                               # noqa: E402
import ccn_nano_extra as nx                                          # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402
import ccn_test_posthoc_score as ps                                  # noqa: E402

N_BOOT, SEED = 2000, 0


def ccc(x, y):
    d = x.var(-1) + y.var(-1) + (x.mean(-1) - y.mean(-1)) ** 2
    cov = ((x - x.mean(-1, keepdims=True)) * (y - y.mean(-1, keepdims=True))).mean(-1)
    return 2 * cov / d


def told(x, y, resamples):
    """x manual, y predicted: point estimates and 95% intervals."""
    d = y - x
    rows = {'mae': (np.abs(d).mean(), np.abs(d[resamples]).mean(1)), 'ccc': (ccc(x, y), ccc(x[resamples], y[resamples])),
            'bias': (d.mean(), d[resamples].mean(1))}
    out = {k: [float(p), *map(float, np.nanpercentile(b, [2.5, 97.5]))] for k, (p, b) in rows.items()}
    sd = d.std(ddof=1)
    out['limits_of_agreement'] = [float(d.mean() - 1.96 * sd), float(d.mean() + 1.96 * sd)]
    out['manual_total'], out['predicted_total'] = int(x.sum()), int(y.sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_total_counts'))
    args = ap.parse_args(argv)
    thresholds = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    way, folder, _ = pf.READINGS[0]
    _, stats = pf.round_stats(args.bundle, args.data, way, folder, thresholds)
    models = {**stats['models'], **pf.nano_statistics(args.data)[1]['models']}

    ds = cs.MultiClassCystDataset(args.data, 'test')
    order = [r['file_name'] for r in ds.records]
    items = json.loads((nx.POOL / 'items.json').read_text(encoding='utf-8'))
    verdicts = json.loads((nx.POOL / 'answers.json').read_text(encoding='utf-8'))['verdicts']
    added = np.zeros(len(order))
    for it in items:
        if verdicts[str(it['no'])] in ps.ADDED_CLASS:
            added[order.index(it['photo'])] += 1

    n = len(order)
    resamples = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))
    report = {'n_photos': n, 'n_boot': N_BOOT, 'seed': SEED, 'confirmed_objects_added': int(added.sum()), 'models': {}}
    for key in pf.SLOTS:
        rows = models[key]['_counts']
        assert len(rows) == n
        x = np.array([sum(r[0]) for r in rows], float)
        y = np.array([sum(r[1]) for r in rows], float)
        report['models'][key] = {'annotations': told(x, y, resamples), 'supplemented': told(x + added, y, resamples)}
    assert report['models'][pf.SLOTS[0]]['annotations']['manual_total'] == 1048, report['models'][pf.SLOTS[0]]['annotations']
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'total_counts.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for key, r in report['models'].items():
        for which in ('annotations', 'supplemented'):
            t = r[which]
            print(f"{key:5s} {which:12s} total {t['predicted_total']:5d}/{t['manual_total']:5d}  MAE {t['mae'][0]:.2f} ({t['mae'][1]:.2f}-{t['mae'][2]:.2f})  "
                  f"CCC {t['ccc'][0]:.3f} ({t['ccc'][1]:.3f}-{t['ccc'][2]:.3f})  bias {t['bias'][0]:+.2f} ({t['bias'][1]:+.2f} to {t['bias'][2]:+.2f})  "
                  f"LoA {t['limits_of_agreement'][0]:+.1f} to {t['limits_of_agreement'][1]:+.1f}")


if __name__ == '__main__':
    main()
