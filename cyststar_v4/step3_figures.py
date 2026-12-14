"""Step 3 figures (valid only): every row's valid AP50 against row A, and the valid AP50 curves of the neural rows."""
from __future__ import annotations

import csv
from pathlib import Path

from .step2_figures import INK, INK_2, MUTED, REFERENCE, SERIES, SURFACE, _save, _style

FOURTH = '#eda100'                      # categorical slot 4 (adjacent-pair validated for lines)
LOOKS = ((SERIES[0], '-'), (SERIES[1], '--'), (SERIES[2], '-.'), (FOURTH, ':'))
GROUPS = (('a  V3-size heads (about 20k parameters)', ('C', 'D', 'E', 'D-align')),
          ('b  ResNet18 heads (ImageNet, 11M parameters)', ('C-pre', 'D-pre', 'E-pre', 'D-pre-align')))


def plot_valid_rows(report, out_stem):
    """Dot plot of valid AP50 per row, with row A and the adoption margin A + 0.01."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _style(plt)
    values = sorted(((name, row['valid']['mask_AP50']) for name, row in report['rows'].items()), key=lambda p: p[1])
    a, selected = report['A_valid_AP50'], report['selected']
    fig, ax = plt.subplots(figsize=(7.2, .36 * len(values) + 1.4), constrained_layout=True)
    for y, (name, value) in enumerate(values):
        colour = SERIES[0] if name == selected else INK_2
        ax.plot([value], [y], marker='o', markersize=7, color=colour, markeredgecolor=SURFACE, markeredgewidth=1.5,
                linestyle='none', zorder=3)
        ax.annotate(f'{value:.4f}' + ('  selected' if name == selected else ''), (value, y), xytext=(8, 0),
                    textcoords='offset points', va='center', fontsize=8, color=INK if name == selected else INK_2)
    ax.axvline(a, color=REFERENCE, linewidth=1, zorder=1)
    ax.axvline(a + .01, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(a, 1.0, ' A', transform=ax.get_xaxis_transform(), va='bottom', ha='center', fontsize=8, color=INK)
    ax.text(a + .01, 1.0, ' A + 0.01 (adoption)', transform=ax.get_xaxis_transform(), va='bottom', ha='left',
            fontsize=8, color=MUTED)
    ax.set_yticks(range(len(values)), [name for name, _ in values])
    ax.set_xlabel('valid mask AP50 (46 images, COCO segm)')
    ax.grid(axis='y', visible=False)
    low, high = min(v for _, v in values), max(v for _, v in values)
    ax.set_xlim(min(low, a) - .01, max(high, a + .01) + .025)
    ax.set_title(f"Step 3 rows on valid (seed {report.get('seed')})", pad=16)
    return _save(fig, plt, out_stem)


def read_curves(results_dir):
    """{row: [(epoch, valid AP50)]} from the per-row history CSVs copied next to the valid report."""
    curves = {}
    for path in sorted(Path(results_dir).glob('*_history.csv')):
        points = []
        with open(path, encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row.get('valid_AP50') not in (None, '', 'nan'):
                    points.append((int(float(row['epoch'])), float(row['valid_AP50'])))
        if points:
            curves[path.name[:-len('_history.csv')]] = points
    return curves


def plot_valid_curves(curves, a_ap50, out_stem):
    """Valid AP50 at the evaluated epochs for each neural row; epoch 0 of residual rows is row A by construction."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), constrained_layout=True, sharey=True)
    for ax, (title, names) in zip(axes, GROUPS):
        ax.axhline(a_ap50, color=REFERENCE, linewidth=1)
        ax.text(0, a_ap50, ' A', va='bottom', ha='left', fontsize=8, color=INK)
        for (colour, linestyle), name in zip(LOOKS, names):
            if name not in curves:
                continue
            epochs, values = zip(*curves[name])
            best = max(range(len(values)), key=lambda i: (values[i], -epochs[i]))
            ax.plot(epochs, values, color=colour, linestyle=linestyle, linewidth=1.8,
                    label=f'{name}: best {values[best]:.4f} @ ep {epochs[best]}')
            ax.plot([epochs[best]], [values[best]], marker='o', markersize=6.5, color=colour, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, linestyle='none')
        ax.set_title(title)
        ax.set_xlabel('epoch (0 = before training)')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='lower right', handlelength=2.4)
    axes[0].set_ylabel('valid mask AP50')
    return _save(fig, plt, out_stem)


def write_step3_figures(report, results_dir):
    results_dir = Path(results_dir)
    written = plot_valid_rows(report, results_dir / 'step3_valid_rows')
    curves = read_curves(results_dir)
    if curves:
        written += plot_valid_curves(curves, report['A_valid_AP50'], results_dir / 'step3_valid_curves')
    return written
