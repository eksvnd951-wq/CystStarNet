"""Step 2 figures: fold-model training curves vs V3, and how hard the OOF negatives are (read-only; never opens test).

    python -m cyststar_v4.step2_figures --runs "H:\\내 드라이브\\CystStarNetV4\\runs" \
        --v3-run "H:\\내 드라이브\\CystStarNetV3_runs\\<run>" --seed 42 --out results_v4/figures/seed42

Writes PNG (viewing) and PDF (vector, for the paper). Colours: the first three categorical slots of the
dataviz reference palette (validated all-pairs in light mode) for folds/pools; V3 is the dark reference line.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SERIES = ('#2a78d6', '#eb6834', '#1baf7a')          # categorical slots 1-3, fixed order
REFERENCE = '#0b0b0b'                                 # V3 (full train / in-sample) reference ink
INK, INK_2, MUTED, GRID, AXIS, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
STYLES = ('-', '--', '-.')                            # secondary encoding besides hue


def _style(plt):
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'axes.edgecolor': AXIS, 'axes.linewidth': .8, 'axes.labelcolor': INK_2, 'axes.titlecolor': INK,
        'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.labelsize': 9.5,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK_2, 'ytick.labelcolor': INK_2,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'legend.frameon': True,
        'legend.framealpha': 1., 'legend.facecolor': SURFACE, 'legend.edgecolor': SURFACE, 'legend.fancybox': False,
        'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'Arial', 'DejaVu Sans']})


def read_curve(path, column):
    """[(epoch, value)] for the epochs where ``column`` was evaluated."""
    points = []
    with open(path, encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            value = row.get(column, '')
            if value not in ('', 'nan', 'None'):
                points.append((int(float(row['epoch'])), float(value)))
    return points


def _best(points):
    return max(points, key=lambda p: (p[1], -p[0]))      # first epoch reaching the maximum (engine rule)


def plot_training_curves(series, out_stem):
    """series: [(label, colour, linestyle, {'base': [(ep, AP50)], 'refiner': [(ep, AP50:95)]})]."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True)
    panels = (('base', 'a  Detector: valid mask AP50', 'valid mask AP50'),
              ('refiner', 'b  Prior refiner: valid mask AP50:95', 'valid mask AP50:95'))
    for ax, (key, title, ylabel) in zip(axes, panels):
        for label, colour, linestyle, curves in series:
            points = curves[key]
            epochs, values = zip(*points)
            best_epoch, best_value = _best(points)
            ax.plot(epochs, values, color=colour, linestyle=linestyle, linewidth=1.8,
                    label=f'{label}: best {best_value:.3f} @ ep {best_epoch}')
            ax.plot([best_epoch], [best_value], marker='o', markersize=6.5, color=colour,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle='none')
        ax.set_title(title)
        ax.set_xlabel('epoch')
        ax.set_ylabel(ylabel)
        legend = ax.legend(loc='lower right', handlelength=2.4, title='dot = selected checkpoint (best valid epoch)',
                           title_fontsize=8, alignment='left')
        legend.get_title().set_color(MUTED)
        ax.margins(x=.02)
    return _save(fig, plt, out_stem)


def _survival(sorted_scores, thresholds):
    """Count of scores >= each threshold (scores ascending)."""
    return len(sorted_scores) - np.searchsorted(sorted_scores, thresholds, side='left')


def plot_negative_hardness(pools, out_stem, floor=None):
    """pools: [(label, colour, linestyle, positive_scores, negative_scores, n_images)] (one geometry, one cap)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _style(plt)
    thresholds = np.linspace(0, 1, 2001)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    floor = floor or min(.5 / n for *_, n in pools)
    for label, colour, linestyle, positives, negatives, n_images in pools:
        positives, negatives = np.sort(np.asarray(positives, float)), np.sort(np.asarray(negatives, float))
        recall = _survival(positives, thresholds) / len(positives)
        per_image = _survival(negatives, thresholds) / n_images
        median = float(np.median(positives))
        axes[0].plot(thresholds, recall, color=colour, linestyle=linestyle, linewidth=1.8,
                     label=f'{label} · median {median:.3f}')
        axes[1].plot(thresholds, np.maximum(per_image, floor), color=colour, linestyle=linestyle, linewidth=1.8,
                     label=label)
        # positive recall 0.5 = cut at the positive P50, 0.75 = cut at the positive P25 (same rule as rank_hardness)
        at = {share: float((negatives >= np.quantile(positives, 1 - share)).sum()) / n_images for share in (.5, .75)}
        keep = per_image > 0
        axes[2].plot(recall[keep], per_image[keep], color=colour, linestyle=linestyle, linewidth=1.8,
                     label=f'{label} · {at[.5]:.2f} | {at[.75]:.2f}')
        axes[2].plot(list(at), list(at.values()), marker='o', markersize=6.5, color=colour, markeredgecolor=SURFACE,
                     markeredgewidth=1.5, linestyle='none')
    ax = axes[0]
    ax.set_title('a  Positives: share with base score ≥ t')
    ax.set_xlabel('base score threshold t')
    ax.set_ylabel('share of positive candidates')
    ax.set_ylim(0, 1.02)
    ax.legend(loc='lower left')
    ax = axes[1]
    ax.set_title('b  Negatives per image with base score ≥ t')
    ax.set_xlabel('base score threshold t')
    ax.set_ylabel('negatives per image (log)')
    ax.set_yscale('log')
    ax.set_ylim(bottom=floor)
    for t in (.5, .8, .9):
        ax.axvline(t, color=AXIS, linewidth=.8, zorder=0)
        ax.text(t, 1.0, f' {t:g}', transform=ax.get_xaxis_transform(), va='top', ha='left', fontsize=8, color=MUTED)
    ax.legend(loc='lower left')
    ax = axes[2]
    ax.set_title('c  Negatives per image at equal positive recall')
    ax.set_xlabel('share of positives kept (threshold swept)')
    ax.set_ylabel('negatives per image (log)')
    ax.set_yscale('log')
    for share, name in ((.5, 'P50'), (.75, 'P25')):
        ax.axvline(share, color=AXIS, linewidth=.8, zorder=0)
        ax.text(share, 1.0, f' cut at positive {name}', transform=ax.get_xaxis_transform(), va='top', ha='left',
                fontsize=8, color=MUTED)
    legend = ax.legend(loc='lower right', title='negatives per image at P50 | P25 cut (dots)', title_fontsize=8,
                       alignment='left')
    legend.get_title().set_color(MUTED)
    return _save(fig, plt, out_stem)


def _save(fig, plt, out_stem):
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [out_stem.with_suffix('.png'), out_stem.with_suffix('.pdf')]
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def load_pools(runs, v3_run, seed=42, n_folds=3, geometry='refined'):
    """(label, positives, negatives, n_images) for the V3 cache and the 64/img V3-rule OOF and valid pools."""
    from .oof import MANIFEST_FILE, v3_protocol_select
    from .step2_report import _rows
    position = ('coarse', 'refined').index(geometry)
    pools = []
    records = json.loads((Path(v3_run) / 'cache_quality' / MANIFEST_FILE).read_text(encoding='utf-8'))['records']
    labelled = [(r['base_score'], r.get(f'label_{geometry}')) for r in records]
    pools.append(('V3 in-sample cache',
                  [s for s, l in labelled if l == 1], [s for s, l in labelled if l == 0],
                  len({r.get('image_id', r.get('file_name')) for r in records})))
    oof_rows = []
    for fold in range(n_folds):
        oof_rows += _rows(Path(runs) / 'oof' / f'seed{seed}' / f'fold{fold}' / 'oof_candidates')
    for label, rows in ((f'OOF seed {seed}', oof_rows),
                        ('valid (fixed V3 pool)', _rows(Path(runs) / 'fixed_v3' / 'valid'))):
        selected, n_images = v3_protocol_select(rows)
        pools.append((label, [row['base_score'] for row, labels in selected if labels[position] == 1],
                      [row['base_score'] for row, labels in selected if labels[position] == 0], n_images))
    return pools


def load_curves(runs, v3_run, seed=42, n_folds=3, refiner='prior'):
    runs, v3_run = Path(runs), Path(v3_run)
    series = []
    for fold in range(n_folds):
        root = runs / 'oof' / f'seed{seed}' / f'fold{fold}'
        series.append((f'fold {fold}', {'base': read_curve(root / 'base' / 'base_history.csv', 'base_mask_AP50'),
                                        'refiner': read_curve(root / 'refiner_history.csv',
                                                              f'{refiner}_mask_AP50_95')}))
    series.append(('V3 full train', {'base': read_curve(v3_run / 'base' / 'base_history.csv', 'base_mask_AP50'),
                                     'refiner': read_curve(v3_run / 'refiner_history.csv', f'{refiner}_mask_AP50_95')}))
    return series


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', required=True, help='the CystStarNetV4/runs folder (Drive for Desktop path)')
    parser.add_argument('--v3-run', required=True, help='V3 run folder (histories and cache_quality/manifest.json)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--out', required=True, help='output folder')
    args = parser.parse_args(argv)
    out = Path(args.out)
    curves = load_curves(args.runs, args.v3_run, args.seed, args.folds)
    styled = [(label, SERIES[i] if i < len(SERIES) else REFERENCE, STYLES[i % len(STYLES)], c)
              for i, (label, c) in enumerate(curves[:-1])]
    styled.append((curves[-1][0], REFERENCE, '-', curves[-1][1]))
    written = plot_training_curves(styled, out / 'step2_fold_training_curves')
    pools = load_pools(args.runs, args.v3_run, args.seed, args.folds)
    looks = ((REFERENCE, '-'), (SERIES[0], '-'), (SERIES[1], '--'))   # V3 cache, OOF, valid
    styled_pools = [(label, *looks[i], pos, neg, n) for i, (label, pos, neg, n) in enumerate(pools)]
    written += plot_negative_hardness(styled_pools, out / 'step2_negative_hardness')
    for path in written:
        print(path)


if __name__ == '__main__':
    main()
