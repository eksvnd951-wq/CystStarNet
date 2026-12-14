"""Score the added comparison model (StarDist; CCN_Baselines_Colab run) with the final-round evaluator.

Fixed before scoring (2026-12-13, before any prediction of the model existed):
- masks as saved by the run (StarDist: 32-vertex polygons), reviewed test annotations;
- count thresholds chosen here on valid with the usual rule (``tiling.count_thresholds``), then reused on test;
- 2,000 paired photo-bootstrap resamples (seed 0), comparisons CystStarNet − each added model;
- test is scored once; nothing is chosen from the test values.
The CystStarNet and YOLO s rows are recomputed in the same run and must equal
``paper/figures_final/<split>/statistics.json``.

    python tools/ccn_baseline_score.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/<id>
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402

FINAL = Path('results_v4/colab_ccn_star/7940a118c198')
ADDED = [('SD', 'StarDist', 'stardist_32rays')]
PAIRS = [('BR2', key, f'CystStarNet − {label}') for key, label, _ in ADDED]
METRICS = ('mAP50', 'mAP50_95', 'agnostic_mAP50_95')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True, help='fetched bundle of the baselines run')
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_baseline_score'))
    ap.add_argument('--boot', type=int, default=2000)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    added_thr = {}
    for split in ('valid', 'test'):                                  # valid first: its thresholds are used on test
        report = json.loads((FINAL / 'reports' / f'final_{split}.json').read_text(encoding='utf-8'))
        thresholds = dict((report['key'] if split == 'test' else report)['count_thresholds'])
        entries = ff.entries(FINAL, split, 'as_predicted', ff.DRAWN, thresholds)
        entries += [(key, label, args.bundle / 'predictions' / f'{config}_{split}.json.gz', added_thr.get(config))
                    for key, label, config in ADDED]
        models = fg.load_models(entries, args.data, split)
        if split == 'valid':
            for key, _, config in ADDED:
                added_thr[config] = tl.count_thresholds(models[key]['images'], fg.NAMES)
                models[key]['thresholds'] = added_thr[config]
        assert all(models[key]['thresholds'] == added_thr[config] for key, _, config in ADDED)
        thresholds.update(added_thr)
        stats = fg.statistics(models, n_boot=args.boot)
        stats['comparisons'] = fg.comparisons(stats, PAIRS, metrics=METRICS)
        public = fg._public(stats)
        told = json.loads(Path(f'paper/figures_final/{split}/statistics.json').read_text(encoding='utf-8'))['models']
        for key, _, _ in ff.DRAWN:
            for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
                assert abs(public['models'][key]['point'][metric] - told[key]['point'][metric]) < 5e-5, (split, key, metric)
        public['thresholds'] = thresholds
        public['bundle'] = args.bundle.name
        (args.out / f'baseline_{split}.json').write_text(json.dumps(public, indent=1, default=float) + '\n', encoding='utf-8')
        print(split, 'same as the final statistics for CystStarNet and the s models')
        for key, m in public['models'].items():
            p, c = m['point'], m.get('counts', {})
            print(f"  {key:5s} mAP50 {p['mAP50']:.3f} [{m['ci95']['mAP50'][0]:.3f}, {m['ci95']['mAP50'][1]:.3f}]  "
                  f"cyst {p['CCN_AP50']:.3f}  female {p['FEMALE-CCN_AP50']:.3f}  mAP50-95 {p['mAP50_95']:.3f}  "
                  + '  '.join(f"{n} MAE {v['mae']:.2f} CCC {v['ccc']:.3f}" for n, v in c.items()))
        for row in public['comparisons']:
            ci = row.get('ci95') or row.get('ci') or [float('nan')] * 2
            print(f"  {row['comparison']:28s} {row['metric']:18s} {row['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")


if __name__ == '__main__':
    main()
