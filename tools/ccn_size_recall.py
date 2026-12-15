"""Recall with the correct class by thirds of object size (test set): CystStarNet against each comparison model.

    python tools/ccn_size_recall.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_defaults

Same detections, count thresholds and matching as Fig. S4b (``ccn_default_figures.test_statistics``): an annotation is
found when a counted detection of the same class matches it at a mask IoU >= 0.5. Size is the square root of the
annotation area; the thirds are the tertiles of each class. Per class and third, CystStarNet is compared with each of
the seven comparison models by an exact McNemar test on the same annotations, with Holm correction over the seven
comparisons. Writes results_v4/ccn_size_recall/recall_by_size_test.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccn_default_figures as d                                      # noqa: E402

OUT = Path('results_v4/ccn_size_recall/recall_by_size_test.json')
THIRDS = ('small', 'middle', 'large')


def holm(p):
    order, adjusted, running = np.argsort(p), np.empty(len(p)), 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    args = ap.parse_args(argv)
    present = d.ds.prepare_run(args.bundle)
    d.fg.COLOUR.update(zip(d.pf.KEYS, d.fg.ROUND_COLOURS))
    d.fg.MARKER.update(zip(d.pf.KEYS, d.fg.ROUND_MARKERS))
    d.configure(present)
    _, stats = d.test_statistics(args, present)
    models = stats['models']
    others = [k for k in d.pf.ALL_SLOTS if k != 'BR2']
    out = {'protocol': __doc__, 'labels': {k: models[k]['label'] for k in d.pf.ALL_SLOTS}, 'classes': {}}
    for c, name in enumerate(d.fg.NAMES):
        base = [r for r in models['BR2']['_labels'] if r['cls'] == c]
        size = np.array([r['size_px'] for r in base])
        edges = np.quantile(size, [1 / 3, 2 / 3])
        third = np.digitize(size, edges)
        found = {'BR2': np.array([r['found_right_class'] for r in base], bool)}
        for key in others:
            rows = [r for r in models[key]['_labels'] if r['cls'] == c]
            assert [(r['photo'], r['size_px']) for r in rows] == [(r['photo'], r['size_px']) for r in base], key
            found[key] = np.array([r['found_right_class'] for r in rows], bool)
        entry = {'edges_px': [float(e) for e in edges], 'thirds': {}}
        for t, tag in enumerate(THIRDS):
            m = third == t
            rows = {}
            for key in others:
                only_a = int((found['BR2'][m] & ~found[key][m]).sum())
                only_b = int((~found['BR2'][m] & found[key][m]).sum())
                rows[key] = {'recall': float(found[key][m].mean()), 'only_CystStarNet': only_a, 'only_model': only_b,
                             'p_value': float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.}
            for key, p in zip(others, holm(np.array([rows[k]['p_value'] for k in others]))):
                rows[key]['p_holm'] = float(p)
            entry['thirds'][tag] = {'n': int(m.sum()), 'recall_CystStarNet': float(found['BR2'][m].mean()), 'models': rows}
        out['classes'][name] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    for name, entry in out['classes'].items():
        for tag, v in entry['thirds'].items():
            print(f"{name:10s} {tag:6s} n={v['n']:3d} CystStarNet {v['recall_CystStarNet']:.2f} | " + ' '.join(
                f"{k} {r['recall']:.2f} (p_holm {r['p_holm']:.3g})" for k, r in v['models'].items()))


if __name__ == '__main__':
    main()
