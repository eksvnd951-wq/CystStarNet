"""Figures of the manuscript with the comparison models trained at library defaults (post hoc, 2026-12-14).

Writes ``paper/figures_v10`` (a copy of ``paper/figures_v9`` in which these figures are redrawn):
  main/Fig4_paired_differences       CystStarNet − each default model: mAP50, mAP50 with the supplemented annotations,
                                     mAP50–95, class-agnostic mAP50–95 (unadjusted and size-corrected masks)
  main/Fig5_masks_and_size           AP against the IoU threshold; size agreement by thirds (common annotations of all)
  main/Fig6_count_agreement          counts of CystStarNet; totals counted by every model
  supplement/FigS2_count_threshold   valid count MAE against the score threshold of every model
  supplement/FigS3_errors            outcomes, recall by size third, error cases of CystStarNet
Nothing is trained or chosen here. Points and intervals are those of ``ccn_default_score`` (baseline_{valid,test}.json),
``ccn_default_extra`` and ``ccn_default_morphometry``; curves, counts and outcomes are recomputed from the same
prediction files, and the run stops unless the recomputed points equal the saved ones.

    python tools/ccn_default_figures.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_defaults
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
import ccn_default_score as ds                                       # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402

FINAL_BUNDLE = Path('results_v4/colab_ccn_star/7940a118c198')
MORPH = Path('results_v4/ccn_default_morphometry/test_morphometry_defaults.json')
SOURCE, OUT = Path('paper/figures_v9'), Path('paper/figures_v10')
SMALL = {'D8': 'Y8', 'D11': 'Y11', 'D26': 'Y26'}                    # colours and markers of the earlier YOLO slots
NANO = {'D8n': 'D8', 'D11n': 'D11', 'D26n': 'D26'}
OTHER = {'DSD': ('#7f7f7f', 'X')}
GRID = np.round(np.arange(.05, .951, .01), 2)


def configure(present):
    keys = [k for k, _, _ in present]
    for new, old in SMALL.items():
        fg.COLOUR[new], fg.MARKER[new] = fg.COLOUR[old], fg.MARKER[old]
    pf.NANO_BASE = {k: v for k, v in NANO.items() if k in keys}
    pf.ADDED_LOOK = {k: v for k, v in OTHER.items() if k in keys}
    pf.ADDED_HATCH = {'DSD': '....'}                  # bars: unlike the solid YOLO s and hatched n bars
    pf.SLOTS = ['BR2'] + [k for k in keys if k not in OTHER]
    pf.ALL_SLOTS = pf.SLOTS + list(pf.ADDED_LOOK)
    pf.SET6 = OUT
    return pf.ALL_SLOTS


def test_statistics(args, present):
    """Models with curves, counts and outcomes (recomputed); points and intervals from baseline_test.json."""
    saved = json.loads((ds.SCORE / 'baseline_test.json').read_text(encoding='utf-8'))
    final_thr = json.loads((FINAL_BUNDLE / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    entries = ff.entries(FINAL_BUNDLE, 'test', 'as_predicted', [ff.DRAWN[0]], final_thr)
    entries += ff.entries(args.bundle, 'test', 'as_predicted', present, {c: saved['thresholds'][c] for _, _, c in present})
    data = fg.load_models(entries, args.data, 'test')
    stats = fg.statistics(data, n_boot=2)
    for key in stats['models']:
        for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
            here, there = stats['models'][key]['point'][metric], saved['models'][key]['point'][metric]
            if abs(here - there) > 5e-5:
                raise SystemExit(f'{key} {metric}: {here} here, {there} in baseline_test.json')
        stats['models'][key]['ci95'] = saved['models'][key]['ci95']
    stats['comparisons'] = saved['comparisons']
    return data, stats


def line_style(key):
    if key in pf.NANO_BASE:
        return dict(lw=1.0, ls=(0, (3, 1.5)))
    if key == 'BR2':
        return dict(lw=2.4, zorder=5)
    if key in pf.ADDED_LOOK:
        return dict(lw=1.2, ls=(0, (5, 1.5, 1, 1.5)))
    return dict(lw=1.3)


def fig_masks(stats, out):
    """(a, b) mask AP against the IoU threshold; (c-f) size agreement of the unadjusted masks by size third on the
    annotations matched by every model."""
    morph = json.loads(MORPH.read_text(encoding='utf-8'))
    thirds = (('small_third', 'Small'), ('middle_third', 'Middle'), ('large_third', 'Large'))
    panels = (('median_area_ratio', 'Predicted / ground-truth area', 1.), ('median_abs_area_err', 'Area error (%)', 100.),
              ('median_abs_long_err_px', 'Major-axis error (pixels)', 1.), ('median_abs_short_err_px', 'Minor-axis error (pixels)', 1.))
    models = stats['models']
    fig = plt.figure(figsize=(fg.WIDTH, 8.3))
    top = fig.add_gridspec(1, 2, left=.1, right=.985, top=.9, bottom=.7, wspace=.08)
    low = fig.add_gridspec(2, 2, left=.1, right=.985, top=.61, bottom=.075, hspace=.45, wspace=.28)
    curves = [fig.add_subplot(top[0, c]) for c in range(2)]
    handles = []
    for key in pf.ALL_SLOTS:
        colour, marker, face, _ = pf.look(key)
        line = dict(color=colour, **line_style(key))
        for c in range(len(fg.NAMES)):
            curves[c].plot(fg.st.IOU_THRESHOLDS, models[key]['_curves'][c].mean(1), marker=marker, markersize=4,
                           markerfacecolor=face, markeredgecolor=colour, **line)
        handles.append(Line2D([], [], marker=marker, markersize=5, markerfacecolor=face, markeredgecolor=colour,
                              label=models[key]['label'], **line))
    for c, cls in enumerate(fg.NAMES):
        curves[c].set_title(f'{fg.CLASS_LABEL[cls]}: mask AP')
        curves[c].set_xlabel('IoU threshold')
        curves[c].set_ylim(0, 1)
        pf.letter(curves[c], 'ab'[c], x=-.16 if c == 0 else -.05, y=1.03)
    curves[0].set_ylabel('Mask AP')
    curves[1].set_yticklabels([])
    axes = [fig.add_subplot(low[r, c]) for r in range(2) for c in range(2)]
    told = {}
    for ax, (metric, title, scale), tag in zip(axes, panels, 'cdef'):
        for key in reversed(pf.ALL_SLOTS):
            colour, marker, face, _ = pf.look(key)
            values = [morph['groups'][g]['models'][key][metric] * scale for g, _ in thirds]
            ax.plot(range(3), values, color=colour, marker=marker, markerfacecolor=face, markeredgecolor=colour,
                    markersize=6 if key == 'BR2' else 5, **{'zorder': 3, **line_style(key)})
            told.setdefault(metric, {})[key] = [round(float(v), 4) for v in values]
        if metric == 'median_area_ratio':
            ax.axhline(1, color=fg.INK, lw=.8)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{name}\n(n = {morph['groups'][g]['n']})" for g, name in thirds] if tag in 'ef'
                           else [name for _, name in thirds])
        ax.set_xlim(-.3, 2.3)
        ax.set_title(title)
        pf.letter(ax, tag, x=-.2, y=1.03)
    for ax in axes[2:]:
        ax.set_xlabel('Object size third')
    pf.model_legend(fig, handles)
    fg.save(fig, out, 'Fig5_masks_and_size', None)
    return {'n_common': morph['n_common_labels'], 'values': told}


def fig_differences(stats, extra, out):
    """CystStarNet minus each default model, with the refined − coarse CystStarNet masks as the last row."""
    final = json.loads(Path('paper/figures_final/test/statistics.json').read_text(encoding='utf-8'))
    final_sc = json.loads(Path('paper/figures_final/test_constant_rule/statistics.json').read_text(encoding='utf-8'))
    pairs = extra['labels_plus_confirmed_test']['paired_photo_bootstrap']
    config = {r['b']: r for r in stats['comparisons']}
    keys = [k for k in pf.ALL_SLOTS if k != 'BR2']
    coarse = ff.PAIRS[3][2]
    labels = [f"CystStarNet − {stats['models'][k]['label']}" for k in keys] + [coarse]
    readings = [stats['comparisons'] + [r for r in final['comparisons'] if r['comparison'] == coarse],
                extra['size_corrected_test']['comparisons'] + [r for r in final_sc['comparisons'] if r['comparison'] == coarse]]
    marks = (('o', fg.INK, fg.INK, -.15), ('^', 'white', fg.INK, .15))
    panels = [('mAP50', 'Mask mAP50'), ('confirmed', 'Mask mAP50,\nsupplemented annotations'),
              ('mAP50_95', 'Mask mAP50–95'), ('agnostic_mAP50_95', 'Class-agnostic\nmask mAP50–95')]
    fig, axes = plt.subplots(2, 2, figsize=(fg.WIDTH, 6.7), sharey=True)
    told = {}
    for ax, (metric, title), tag in zip(axes.ravel(), panels, 'abcd'):
        ax.axvline(0, color=fg.INK, lw=.8, ls=(0, (4, 3)))
        for y, label in enumerate(labels):
            if metric == 'confirmed':
                if y >= len(keys):
                    continue
                row = pairs[f"BR2_full_refined - {stats['models'][keys[y]]['config']}"]['mAP50']
                found = [{'difference': row['difference'], 'ci95': row['ci95']}, None]
            else:
                found = [next((r for r in reading if r['comparison'] == label and r['metric'] == metric and 'ci95' in r), None)
                         for reading in readings]
            for row, (marker, face, edge, dy) in zip(found, marks):
                if row is None:
                    continue
                dy = dy if all(found) else 0.
                ax.plot(row['ci95'], [y + dy, y + dy], color=edge, lw=1.1)
                ax.plot(row['difference'], y + dy, marker, color=face, markeredgecolor=edge, markeredgewidth=.9, markersize=4.5)
            told.setdefault(metric, {})[label] = [None if r is None else [round(float(r['difference']), 4),
                                                                          [round(float(v), 4) for v in r['ci95']]] for r in found]
        ax.set_title(title)
        ax.set_xlabel('Difference in score')
        pf.letter(ax, tag, x=-.1 if tag in 'bd' else -.95, y=1.04)
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([label.replace(coarse, 'Refined − coarse masks') for label in labels])
    axes[0, 0].set_ylim(len(labels) - .5, -.5)
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=fg.INK, marker='o', lw=1.1, markersize=4.5, label='Unadjusted masks'),
                        Line2D([], [], color=fg.INK, marker='^', markerfacecolor='white', markeredgewidth=.9, lw=1.1,
                               markersize=4.5, label='Size-corrected masks')],
               loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2)
    fg.save(fig, out, 'Fig4_paired_differences', None)
    return told


def fig_count_threshold(args, present, out):
    """Count MAE per valid image against the score threshold used for counting, every model."""
    saved = json.loads((ds.SCORE / 'baseline_valid.json').read_text(encoding='utf-8'))
    thr = saved['thresholds']
    entries = ff.entries(FINAL_BUNDLE, 'valid', 'as_predicted', [ff.DRAWN[0]], thr)
    entries += ff.entries(args.bundle, 'valid', 'as_predicted', present, {c: thr[c] for _, _, c in present})
    data = fg.load_models(entries, args.data, 'valid')
    fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 5.4), sharey=True)
    told, look = {}, {}
    for c, (name, ax) in enumerate(zip(fg.NAMES, axes)):
        for key in pf.ALL_SLOTS:
            model = data[key]
            scores = [(np.array([d['score'] for d in im['dets'] if int(d['cls']) == c]), sum(int(g[0]) == c for g in im['gt']))
                      for im in model['images']]
            maes = np.array([np.mean([abs(int((s >= t).sum()) - n) for s, n in scores]) for t in GRID])
            used = float(model['thresholds'][name])
            if abs(float(GRID[int(np.argmin(maes))]) - used) > 1e-9:
                raise SystemExit(f'{key} {name}: smallest valid count MAE at {GRID[int(np.argmin(maes))]}, threshold used {used}')
            colour, marker, face, _ = pf.look(key)
            ax.plot(GRID, maes, color=colour, **line_style(key))
            ax.plot(used, maes.min(), marker, color=face, markersize=5, markeredgecolor=colour, markeredgewidth=.6, zorder=6)
            look[key] = (model['label'], colour, marker, face)
            told.setdefault(key, {})[name] = {'threshold': used, 'valid_count_mae': round(float(maes.min()), 3)}
        ax.set_title(fg.CLASS_LABEL[name])
        ax.set_xlabel('Score threshold for counting')
    axes[0].set_ylabel('Count MAE per image')
    axes[0].set_ylim(0, 16)
    fig.tight_layout(rect=(0, .2, 1, 1))
    # one legend for both panels: line style and the marker of the selected threshold; thresholds for cyst, white female
    handles = [Line2D([], [], color=colour, marker=marker, markerfacecolor=face, markeredgecolor=colour, markersize=5,
                      markeredgewidth=.6, label=f"{label} ({told[key][fg.NAMES[0]]['threshold']:.2f}, "
                                                f"{told[key][fg.NAMES[1]]['threshold']:.2f})", **line_style(key))
               for key, (label, colour, marker, face) in look.items()]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, handlelength=2.6, columnspacing=1.2,
               title='Model (selected threshold: cyst, white female)')
    fg.save(fig, out, 'FigS3_count_threshold', None)       # Fig. S2 is the architecture (2026-12-14)
    return told


def recall_mcnemar(stats):
    """Exact McNemar test of the recall at the count thresholds, CystStarNet against each model, per class, Holm over
    the models (procedure of ``ccn_recall_mcnemar``)."""
    from scipy.stats import binomtest
    models, told = stats['models'], {}
    for c, name in enumerate(fg.NAMES):
        ours = [r['found_right_class'] for r in models['BR2']['_labels'] if r['cls'] == c]
        rows = {}
        for key in pf.ALL_SLOTS[1:]:
            theirs = [r['found_right_class'] for r in models[key]['_labels'] if r['cls'] == c]
            assert len(ours) == len(theirs)
            a = sum(x and not y for x, y in zip(ours, theirs))
            b = sum(y and not x for x, y in zip(ours, theirs))
            rows[key] = {'found_by_CystStarNet': int(sum(ours)), 'found_by_model': int(sum(theirs)), 'only_CystStarNet': int(a),
                         'only_model': int(b), 'p_value': float(binomtest(a, a + b, .5).pvalue) if a + b else 1.}
        running = 0.
        for rank, key in enumerate(sorted(rows, key=lambda k: rows[k]['p_value'])):
            running = max(running, min(1., rows[key]['p_value'] * (len(rows) - rank)))
            rows[key]['p_holm'] = running
        told[name] = {'labels': len(ours), 'models': rows}
    (ds.SCORE / 'recall_mcnemar_test.json').write_text(json.dumps(told, indent=1) + '\n', encoding='utf-8')
    return told


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--only', nargs='*', default=None, help='3 4 5 6 S2 S3 (default: all)')
    args = ap.parse_args(argv)
    wanted = set(args.only or ('3', '4', '5', '6', 'S2', 'S3'))
    present = ds.prepare_run(args.bundle)
    fg.style()
    fg.enlarge_fonts()
    fg.GT_TAG = 'annotated'
    plt.rcParams['savefig.dpi'] = 400
    fg.COLOUR.update(zip(pf.KEYS, fg.ROUND_COLOURS))
    fg.MARKER.update(zip(pf.KEYS, fg.ROUND_MARKERS))
    configure(present)
    pf.COUNT_WORDS = {'x': 'Ground-truth count per image', 'y': 'Predicted count per image', 'line': 'Ground truth',
                      'dashed': 'Ground truth + objects confirmed by the annotators'}
    if not OUT.is_dir():
        shutil.copytree(SOURCE, OUT)
    sources_path = OUT / 'figure_sources.json'
    sources = json.loads(sources_path.read_text(encoding='utf-8')) if sources_path.is_file() else {}
    sources['models'] = {k: label for k, label, _ in present}
    extra = json.loads((ds.EXTRA / 'baseline_extra.json').read_text(encoding='utf-8'))
    if wanted & {'3', '4', '5', '6', 'S3'}:
        data, stats = test_statistics(args, present)
        if '3' in wanted:                                          # Fig. 3 of figures_v9, title 'Ground truth'
            pf.EXAMPLE_GT_TITLE = 'Ground truth'
            sources['Fig3_annotations_and_detections'] = pf.fig_examples(
                data, cs.MultiClassCystDataset(args.data, 'test').image_dir, OUT / 'main', name='Fig3_annotations_and_detections')
        sources['recall_mcnemar'] = recall_mcnemar(stats)
        if '4' in wanted:
            sources['Fig4_paired_differences'] = fig_differences(stats, extra, OUT / 'main')
        if '5' in wanted:
            sources['Fig5_masks_and_size'] = fig_masks(stats, OUT / 'main')
        if '6' in wanted:
            sources['Fig6_count_agreement'] = pf.fig_counts(stats, {'models': {}}, OUT / 'main')
            for ext in ('.png', '.pdf'):
                (OUT / 'main' / ('Fig8_count_agreement' + ext)).replace(OUT / 'main' / ('Fig6_count_agreement' + ext))
        if 'S3' in wanted:
            pf.SLOTS = pf.ALL_SLOTS                                    # every model in the outcome and recall panels
            image_dir = cs.MultiClassCystDataset(args.data, 'test').image_dir
            sources['FigS4_errors'] = pf.fig_errors(data, stats, {'models': {}}, image_dir, OUT / 'supplement')
            for ext in ('.png', '.pdf'):                               # saved as FigS3_errors by ccn_paper_figures
                (OUT / 'supplement' / ('FigS3_errors' + ext)).replace(OUT / 'supplement' / ('FigS4_errors' + ext))
    if 'S2' in wanted:
        sources['FigS3_count_threshold'] = fig_count_threshold(args, present, OUT / 'supplement')
    sources_path.write_text(json.dumps(sources, indent=1, default=float) + '\n', encoding='utf-8')
    print('figures:', sorted(p.name for p in (OUT / 'main').glob('*.png')), sorted(p.name for p in (OUT / 'supplement').glob('*.png')))


if __name__ == '__main__':
    main()
