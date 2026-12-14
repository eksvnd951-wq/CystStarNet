"""Fig. S14: the seven models on the test set, YOLO nano models included (added after the main test evaluation).

(a-c) mask mAP50, cyst AP50 and white-female AP50 with 95% photo-bootstrap intervals; (d) paired differences in mask
mAP50 (CystStarNet - each nano model, small - nano version of each YOLO model); (e) median absolute area error of the
matched masks by size third (labels matched by all models, masks as predicted). Drawn from saved results only:
results_v4/ccn_nano_score/nano_test.json and results_v4/ccn_test_morphometry/test_morphometry_with_nano.json.

    python tools/ccn_nano_figure.py
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402

OUT = Path('paper/figures_final/supplement')
MODELS = [('BR2', 'CystStarNet'), ('Y8', 'YOLOv8s-seg'), ('Y11', 'YOLO11s-seg'), ('Y26', 'YOLO26s-seg'),
          ('Y8n', 'YOLOv8n-seg'), ('Y11n', 'YOLO11n-seg'), ('Y26n', 'YOLO26n-seg')]
BASE = {'BR2': 'BR2', 'Y8': 'Y8', 'Y11': 'Y11', 'Y26': 'Y26', 'Y8n': 'Y8', 'Y11n': 'Y11', 'Y26n': 'Y26'}


def main():
    score = json.loads(Path('results_v4/ccn_nano_score/nano_test.json').read_text(encoding='utf-8'))
    morph = json.loads(Path('results_v4/ccn_test_morphometry/test_morphometry_with_nano.json').read_text(encoding='utf-8'))
    fg.style()
    fg.enlarge_fonts()
    plt.rcParams['savefig.dpi'] = 400
    colour = dict(zip(['BR2', 'Y8', 'Y11', 'Y26'], fg.ROUND_COLOURS))
    marker = dict(zip(['BR2', 'Y8', 'Y11', 'Y26'], fg.ROUND_MARKERS))
    style = {k: dict(color=colour[BASE[k]], marker=marker[BASE[k]],
                     mfc='white' if k.endswith('n') else colour[BASE[k]]) for k, _ in MODELS}
    fig = plt.figure(figsize=(fg.WIDTH, 8.6))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1], hspace=.6, wspace=.12)
    told = {}
    for col, (metric, title) in enumerate((('mAP50', '(a) Mask mAP50'), ('CCN_AP50', '(b) Cyst AP50'),
                                           ('FEMALE-CCN_AP50', '(c) White-female AP50'))):
        ax = fig.add_subplot(grid[0, col])
        for y, (key, label) in enumerate(MODELS):
            m = score['models'][key]
            p, (lo, hi) = m['point'][metric], m['ci95'][metric]
            ax.plot([lo, hi], [y, y], color=style[key]['color'], lw=1.0)
            ax.plot(p, y, ms=5, ls='none', mew=1.0, **style[key])
            told.setdefault(metric, {})[key] = [round(p, 4), round(lo, 4), round(hi, 4)]
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([label for _, label in MODELS] if col == 0 else [])
        ax.invert_yaxis()
        ax.set_title(title, loc='left')
        ax.set_xlabel('Score (95% CI)')
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    ax = fig.add_subplot(grid[1, :])
    rows = [r for r in score['comparisons'] if r['metric'] == 'mAP50']
    ax.axvline(0, color=fg.MUTED, lw=.7)
    for y, r in enumerate(rows):
        lo, hi = r['ci95']
        ax.plot([lo, hi], [y, y], color=fg.INK, lw=1.0)
        ax.plot(r['difference'], y, 'o', color=fg.INK, ms=4.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r['comparison'] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Difference in mask mAP50 (95% CI)')
    ax.set_title('(d) Paired differences', loc='left')
    ax = fig.add_subplot(grid[2, :2])
    thirds = [('small_third', 'Small'), ('middle_third', 'Middle'), ('large_third', 'Large')]
    for key, label in MODELS:
        values = [morph['groups'][g]['models'][key]['median_abs_area_err'] * 100 for g, _ in thirds]
        ax.plot(range(3), values, lw=.9, ms=4.5, label=label, **style[key])
        told.setdefault('median_abs_area_err_pct', {})[key] = [round(v, 2) for v in values]
    ax.set_xticks(range(3))
    ax.set_xticklabels([name for _, name in thirds])
    ax.set_xlabel(f'Size third (n = {morph["n_common_labels"]} labels)')
    ax.set_ylabel('Median absolute area error (%)')
    ax.set_title('(e) Area error, unadjusted masks', loc='left')
    ax.set_ylim(top=ax.get_ylim()[1] + 6)
    ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.03, 1.0), ncol=1)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fg.save(fig, OUT, 'FigS14_nano_models', None)
    (OUT / 'FigS14_values.json').write_text(json.dumps(told, indent=1) + '\n', encoding='utf-8')
    print('saved', OUT / 'FigS14_nano_models.png')


if __name__ == '__main__':
    main()
