"""Post hoc, descriptive (test): is the recall at the count thresholds different between CystStarNet and each YOLO model?

For every test label: found with the correct class by CystStarNet and by the other model (counted detections, mask
IoU >= 0.5). Exact McNemar test on the discordant labels, per class, Holm-corrected over the six models. The count
thresholds were chosen on valid to minimise the count error, so they are different operating points: a lower threshold
gives more detections, a higher recall and more detections without a label. Nothing is chosen here.

    python tools/ccn_recall_mcnemar.py --data ../CCN-5-reviewed5
"""
import argparse
import json
from pathlib import Path
import sys

from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402

BUNDLE = Path('results_v4/colab_ccn_star/7940a118c198')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_recall_mcnemar.json'))
    args = ap.parse_args(argv)
    thresholds = json.loads((BUNDLE / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    _, stats = pf.round_stats(BUNDLE, args.data, 'as_predicted', 'test', thresholds)
    _, nano = pf.nano_statistics(args.data)
    models = {**stats['models'], **nano['models']}
    nano_thr = json.loads((pf.NANO_BUNDLE / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
    told = {'protocol': __doc__.split('    python')[0].strip(),
            'count_thresholds': {**{k: thresholds[c] for k, _, c in pf.ff.DRAWN}, **{k: nano_thr[c.split('_')[0]] for k, _, c in pf.NANO_MODELS}},
            'classes': {}}
    for c, name in enumerate(fg.NAMES):
        ours = [r['found_right_class'] for r in models['BR2']['_labels'] if r['cls'] == c]
        rows = {}
        for key in pf.SLOTS[1:]:
            theirs = [r['found_right_class'] for r in models[key]['_labels'] if r['cls'] == c]
            assert len(ours) == len(theirs)
            only_ours = sum(a and not b for a, b in zip(ours, theirs))
            only_theirs = sum(b and not a for a, b in zip(ours, theirs))
            n = only_ours + only_theirs
            rows[key] = {'found_by_CystStarNet': int(sum(ours)), 'found_by_model': int(sum(theirs)), 'only_CystStarNet': int(only_ours),
                         'only_model': int(only_theirs), 'p_value': float(binomtest(only_ours, n, .5).pvalue) if n else 1.}
        order = sorted(rows, key=lambda k: rows[k]['p_value'])
        running = 0.
        for rank, key in enumerate(order):
            running = max(running, min(1., rows[key]['p_value'] * (len(order) - rank)))
            rows[key]['p_holm'] = running
        told['classes'][name] = {'labels': len(ours), 'models': rows}
        for key, row in rows.items():
            print(name, key, row)
    args.out.write_text(json.dumps(told, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
