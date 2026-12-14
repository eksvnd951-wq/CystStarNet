"""Supplementary count figures on the test set (unadjusted masks): Fig. S8 predicted against manual counts of the small
YOLO models, Fig. S9 the same for the nano YOLO models, Fig. S13 CCC and MAE of all seven models with 95% bootstrap
intervals (2,000 resamples of images, seed 0).

Drawn from the saved predictions and the count thresholds chosen on valid; the points are checked against the saved
statistics. Nothing is chosen here.

    python tools/ccn_nano_supp_figures.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402

OUT = Path('paper/figures_final/supplement')


def fig_yolo_counts(stats, nano, out, name='FigS10_yolo_count_agreement'):
    """Predicted against manual counts per test image for the six YOLO models: one column per architecture, with the
    small (filled symbols, solid line) and nano (open symbols, dashed line) versions in the same panel."""
    from matplotlib.lines import Line2D
    models = {**stats['models'], **nano['models']}
    pairs = [(base, key) for key, base in pf.NANO_BASE.items()]
    fig, axes = plt.subplots(len(fg.NAMES), len(pairs), figsize=(fg.WIDTH, 5.5),
                             gridspec_kw=dict(left=.12, right=.985, top=.89, bottom=.09, wspace=.3, hspace=.32))
    for c, cls in enumerate(fg.NAMES):
        top = max(max(max(r[0][c], r[1][c]) for r in models[k]['_counts']) for pair in pairs for k in pair) * 1.25 + 1   # room for the text above the points
        for j, pair in enumerate(pairs):
            ax = axes[c, j]
            ax.plot([0, top], [0, top], ls=':', color=fg.MUTED, lw=.9)
            lines = []
            for key in pair:
                colour, marker, face, _ = pf.look(key)
                is_nano = key in pf.NANO_BASE
                rows = models[key]['_counts']
                x = np.array([r[0][c] for r in rows], float)
                y = np.array([r[1][c] for r in rows], float)
                a = models[key]['counts'][cls]
                ax.plot([0, top], [a['intercept'], a['intercept'] + a['slope'] * top], color=colour, lw=1.1,
                        ls=(0, (3, 1.5)) if is_nano else '-')
                ax.scatter(x, y, s=17, marker=marker, facecolor=face, edgecolor=colour if is_nano else 'white',
                           linewidth=.7 if is_nano else .4, zorder=3 + is_nano)
                lines.append(f"{'n' if is_nano else 's'}: CCC {a['ccc']:.2f}, MAE {a['mae']:.2f}")
            ax.text(.04, .96, '\n'.join(lines), transform=ax.transAxes, va='top', zorder=6,
                    bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 1.2})
            ax.set_xlim(0, top)
            ax.set_ylim(0, top)
            ax.set_box_aspect(1)
            if c == 0:
                ax.set_title(models[pair[0]]['label'].replace('s-seg', '-seg'))
            if j == 0:
                ax.set_ylabel(f'{fg.CLASS_LABEL[cls]}\npredicted count')
            ax.set_xlabel('Manual count')
    fig.legend(handles=[Line2D([], [], marker='s', color=fg.INK, markerfacecolor=fg.INK, markersize=5, lw=1.1, label='Small version (s)'),
                        Line2D([], [], marker='s', color=fg.INK, markerfacecolor='white', markersize=5, lw=1.1, ls=(0, (3, 1.5)),
                               label='Nano version (n)'),
                        Line2D([], [], color=fg.MUTED, lw=.9, ls=':', label='1:1 line')],
               loc='upper center', ncol=3, frameon=False)
    fg.save(fig, out, name, None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    args = ap.parse_args(argv)
    fg.style()
    fg.enlarge_fonts()
    plt.rcParams['savefig.dpi'] = 400
    fg.COLOUR.update(zip(pf.KEYS, fg.ROUND_COLOURS))
    fg.MARKER.update(zip(pf.KEYS, fg.ROUND_MARKERS))
    for key, base in pf.NANO_BASE.items():
        fg.COLOUR[key], fg.MARKER[key] = fg.COLOUR[base], fg.MARKER[base]
    thresholds = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    _, stats = pf.round_stats(args.bundle, args.data, 'as_predicted', 'test', thresholds)
    _, nano = pf.nano_statistics(args.data)
    told = pf.fig_count_intervals(stats, nano, OUT)
    (OUT / 'FigS3_values.json').write_text(json.dumps(told, indent=1) + '\n', encoding='utf-8')
    print('saved', sorted(p.name for p in OUT.glob('FigS3_*.png')))


if __name__ == '__main__':
    main()
