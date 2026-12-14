"""Score the YOLO nano models (CCN_Nano_Colab run) with the evaluator and mask reading of the final round.

Fixed before scoring (2026-11-20): masks as predicted (YOLO outlines turned back into masks, as for every reported
YOLO row), count thresholds chosen on valid in the Colab run (they depend on the scores only), reviewed test labels,
2,000 paired photo-bootstrap resamples (seed 0). Test is scored once; nothing is chosen from the test values.
The BR2 and s-model rows are recomputed in the same run and must equal ``paper/figures_final/<split>/statistics.json``.

    python tools/ccn_nano_score.py --data ../CCN-5-reviewed5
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
NANO = Path('results_v4/colab_ccn_star/2a24ce4a492b')
NANO_MODELS = [('Y8n', 'YOLOv8n-seg', 'yolov8n_full1280'), ('Y11n', 'YOLO11n-seg', 'yolo11n_full1280'),
               ('Y26n', 'YOLO26n-seg', 'yolo26n_full1280')]
PAIRS = ([('BR2', k, f'CystStarNet − {label}') for k, label, _ in NANO_MODELS]
         + [(s, n, f'{ls} − {ln}') for (s, ls, _), (n, ln, _) in zip(ff.DRAWN[1:], NANO_MODELS)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_nano_score'))
    ap.add_argument('--boot', type=int, default=2000)
    args = ap.parse_args(argv)
    nano_thr = json.loads((NANO / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ('valid', 'test'):
        report = json.loads((FINAL / 'reports' / f'final_{split}.json').read_text(encoding='utf-8'))
        thresholds = dict((report['key'] if split == 'test' else report)['count_thresholds'])
        thresholds.update({config: nano_thr[config.split('_')[0]] for _, _, config in NANO_MODELS})
        entries = (ff.entries(FINAL, split, 'as_predicted', ff.DRAWN + [e for e in ff.EXTRA if e[0] == 'BR2c'], thresholds)
                   + ff.entries(NANO, split, 'as_predicted', NANO_MODELS, thresholds))
        models = fg.load_models(entries, args.data, split)
        if split == 'valid':          # the thresholds of the Colab run are the valid choice of the usual rule
            for key, _, config in NANO_MODELS:
                assert tl.count_thresholds(models[key]['images'], fg.NAMES) == nano_thr[config.split('_')[0]], key
        stats = fg.statistics(models, n_boot=args.boot)
        stats['comparisons'] = fg.comparisons(stats, PAIRS, metrics=('mAP50', 'mAP50_95', 'agnostic_mAP50_95'))
        public = fg._public(stats)
        told = json.loads(Path(f'paper/figures_final/{split}/statistics.json').read_text(encoding='utf-8'))['models']
        for key in [k for k, _, _ in ff.DRAWN] + ['BR2c']:
            for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
                assert abs(public['models'][key]['point'][metric] - told[key]['point'][metric]) < 5e-5, (split, key, metric)
        public['thresholds'] = thresholds
        (args.out / f'nano_{split}.json').write_text(json.dumps(public, indent=1, default=float) + '\n', encoding='utf-8')
        print(split, 'same as the final statistics for BR2, BR2c and the s models')
        for key, m in public['models'].items():
            p, c = m['point'], m.get('counts', {})
            print(f"  {key:5s} mAP50 {p['mAP50']:.3f} [{m['ci95']['mAP50'][0]:.3f}, {m['ci95']['mAP50'][1]:.3f}]  "
                  f"cyst {p['CCN_AP50']:.3f}  female {p['FEMALE-CCN_AP50']:.3f}  mAP50-95 {p['mAP50_95']:.3f}  "
                  + '  '.join(f"{n} MAE {v['mae']:.2f} CCC {v['ccc']:.3f}" for n, v in c.items()))
        for row in public['comparisons']:
            ci = row.get('ci95') or row.get('ci') or [float('nan')] * 2
            print(f"  {row['comparison']:32s} {row['metric']:9s} {row['difference']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  {sorted(row)}")


if __name__ == '__main__':
    main()
