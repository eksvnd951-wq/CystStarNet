"""Supplementary figures and the two tables of the CCN paper: ``paper/figures_final/supplement`` and ``paper/tables``.

Numbered copies of figures that ``tools/ccn_final_figures.py`` drew, four new drawings and two tables:

  FigSx_ray_number        how well n rays from the interior centre reproduce the label masks (all train labels; the
                          model uses 32). Labels only, no model.
  FigSx_mask_area_ratio   area of each matched mask relative to its label, per model, for both mask readings (test).
  FigS1_count_threshold   count MAE on VALID against the score threshold, with the threshold that was used on test.
  FigSx_random_gallery   six test photos drawn at random (seed 0) with the CystStarNet output.
  Table1_dataset, Table2_results (Markdown and CSV), from the statistics files of the final figures.

Nothing is trained, chosen or re-scored. FigS5 and FigS8 are new descriptive views of test predictions that were
already scored; no setting depends on them.

    python tools/ccn_paper_supplement.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402
from matplotlib.patches import Patch                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402

KEYS = [k for k, _, _ in ff.DRAWN]
FINAL = Path('paper/figures_final')
COPIES = [('valid/Fig_metrics_bootstrap', 'FigSx_valid_metrics'), ('test/Fig_bland_altman', 'FigSx_bland_altman')]
# Counted on this PC from the default Ultralytics model definitions, not read from the trained checkpoints
# (PROGRESS_V4.md, "파라미터 수"); million parameters.
YOLO_PARAMETERS = {'Y8': 11.82, 'Y11': 10.11, 'Y26': 11.51}
GRID = np.round(np.arange(.05, .96, .01), 2)                         # the grid of tiling.count_thresholds


def fig_ray_number(data_root, out, counts=(4, 8, 16, 32, 64)):
    """IoU between each train label mask and its rebuild from n rays cast from the interior centre (V2 geometry)."""
    from cyststar_v2.geometry import interior_center, polygon_mask, raycast_first_exit
    ds = cs.MultiClassCystDataset(data_root, 'train')
    ious = {c: {n: [] for n in counts} for c in (0, 1)}
    for i in range(len(ds.records)):
        for c, poly in ds.gt_polygons(i):
            p = np.asarray(poly, float)
            if len(p) < 3:
                continue
            origin = np.floor(p.min(0)) - 4
            width, height = (np.ceil(p.max(0) - origin) + 5).astype(int)
            mask = np.zeros((height, width), np.uint8)
            cv2.fillPoly(mask, [np.round(p - origin).astype(np.int32)], 1)
            if mask.sum() < 9:
                continue
            centre, _ = interior_center(mask)
            for n in counts:
                rays, _ = raycast_first_exit(mask, centre, n_rays=n)
                rebuilt = polygon_mask(centre, rays, mask.shape)
                ious[int(c)][n].append(float((rebuilt & mask).sum() / max((rebuilt | mask).sum(), 1)))
    fig, ax = plt.subplots(figsize=(fg.WIDTH, 3.4))
    x = np.arange(len(counts))
    told = {}
    for c, dx in ((1, -.06), (0, .06)):
        mean = [np.mean(ious[c][n]) for n in counts]
        low = [np.percentile(ious[c][n], 5) for n in counts]
        high = [np.percentile(ious[c][n], 95) for n in counts]
        ax.vlines(x + dx, low, high, color=fg.CLASS_HEX[c], lw=1.1, alpha=.55)
        ax.plot(x + dx, mean, 'o-', color=fg.CLASS_HEX[c], lw=1.2, markersize=4, markeredgecolor='white', markeredgewidth=.5,
                label=f'{fg.CLASS_LABEL[fg.NAMES[c]]} (n = {len(ious[c][counts[0]]):,})')
        told[fg.NAMES[c]] = {'labels': len(ious[c][counts[0]]), 'mean_iou': {str(n): round(float(m), 4) for n, m in zip(counts, mean)},
                             'p05_iou': {str(n): round(float(v), 4) for n, v in zip(counts, low)}}
    ax.axvline(counts.index(32), color=fg.MUTED, lw=.7, ls=':')
    ax.text(counts.index(32) - .08, .52, 'used by the model', rotation=90, fontsize=6, color=fg.MUTED, ha='right', va='bottom')
    ax.set_xlim(-.3, len(counts) - .7)
    ax.set_xticks(x)
    ax.set_xticklabels(counts)
    ax.set_xlabel('Number of rays')
    ax.set_ylabel('IoU with the label\n(mean, 5th–95th percentile)')
    ax.set_ylim(.5, 1.0)
    ax.legend(loc='lower center', bbox_to_anchor=(.42, .04))            # clear of the curves and of the note at 32 rays
    fg.save(fig, out, 'FigSx_ray_number', None)
    return told


def area_ratios(model):
    """{class: [area of the matched counted detection / area of its label]} of one model (match at IoU >= 0.5)."""
    from pycocotools import mask as mu
    found = {0: [], 1: []}
    for photo in model['images']:
        h, w = photo['height'], photo['width']
        rows, _ = cg.match(cg.counted(photo['dets'], model['thresholds']), photo['gt'], h, w)
        for row in rows:
            if row['label'] is None:
                continue
            label = float(mu.area(tl.polygon_rle(photo['gt'][row['label']][1], h, w)))
            found[int(photo['gt'][row['label']][0])].append(float(mu.area(tl.det_rle(row, h, w))) / label)
    return found


def fig_area_ratio(bundle, data_root, thresholds, out):
    ways = (('as_predicted', 'Unadjusted masks'), ('constant_rule', 'Morphological size correction per model'))
    ratios = {way: {k: area_ratios(m) for k, m in fg.load_models(ff.entries(bundle, 'test', way, ff.DRAWN, thresholds), data_root, 'test').items()}
              for way, _ in ways}
    labels = {k: label for k, label, _ in ff.DRAWN}
    fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 3.8), sharey=True)
    told = {}
    for c, ax in enumerate(axes):
        ax.axhline(1, color=fg.MUTED, lw=.7)
        for j, key in enumerate(KEYS):
            for (way, _), dx, filled in zip(ways, (-.17, .17), (True, False)):
                values = np.asarray(ratios[way][key][c])
                q1, median, q3 = np.percentile(values, [25, 50, 75])
                colour = fg.COLOUR[key]
                ax.add_patch(plt.Rectangle((j + dx - .13, q1), .26, q3 - q1, facecolor=colour if filled else 'white',
                                           edgecolor=colour, lw=1.0, alpha=.9 if filled else 1))
                ax.plot([j + dx - .13, j + dx + .13], [median, median], color='white' if filled else colour, lw=1.3)
                ax.vlines(j + dx, *np.percentile(values, [5, 25]), color=colour, lw=.9)
                ax.vlines(j + dx, *np.percentile(values, [75, 95]), color=colour, lw=.9)
                ax.text(j + dx, np.percentile(values, 95) + .012, f'{median:.2f}', ha='center', va='bottom', fontsize=5.8, color=fg.INK)
                told.setdefault(way, {}).setdefault(key, {})[fg.NAMES[c]] = {'n': int(len(values)), 'median': round(float(median), 4),
                                                                            'q1': round(float(q1), 4), 'q3': round(float(q3), 4)}
        ax.set_xticks(range(len(KEYS)))
        ax.set_xticklabels([labels[k] for k in KEYS], rotation=30, ha='right', rotation_mode='anchor')
        ax.set_xlim(-.5, len(KEYS) - .5)
        ax.set_title(f'{fg.CLASS_LABEL[fg.NAMES[c]]} labels')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Predicted / label area')
    axes[0].set_ylim(top=axes[0].get_ylim()[1] + .06)                # room for the medians above the boxes
    fig.tight_layout()
    fig.legend(handles=[Patch(facecolor=fg.MUTED, edgecolor=fg.MUTED, label=ways[0][1]),
                        Patch(facecolor='white', edgecolor=fg.MUTED, label=ways[1][1] + ' (sensitivity analysis)')],
               loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2)
    fg.save(fig, out, 'FigSx_mask_area_ratio', None)
    return told


def fig_count_threshold(bundle, data_root, out):
    thresholds = json.loads((Path(bundle) / 'reports' / 'final_valid.json').read_text(encoding='utf-8'))['count_thresholds']
    data = fg.load_models(ff.entries(bundle, 'valid', 'as_predicted', ff.DRAWN, thresholds), data_root, 'valid')
    fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 4.9), sharey=True)
    told = {}
    for c, (name, ax) in enumerate(zip(fg.NAMES, axes)):
        for key in KEYS:
            model = data[key]
            scores = [(np.array([d['score'] for d in im['dets'] if int(d['cls']) == c]), sum(int(g[0]) == c for g in im['gt']))
                      for im in model['images']]
            maes = np.array([np.mean([abs(int((s >= t).sum()) - n) for s, n in scores]) for t in GRID])
            used = float(model['thresholds'][name])
            if abs(float(GRID[int(np.argmin(maes))]) - used) > 1e-9:
                raise SystemExit(f'{key} {name}: smallest valid count MAE at {GRID[int(np.argmin(maes))]}, threshold used {used}')
            ax.plot(GRID, maes, color=fg.COLOUR[key], lw=1.2, label=f"{model['label']} ({used:.2f})")
            ax.plot(used, maes.min(), fg.MARKER[key], color=fg.COLOUR[key], markersize=5, markeredgecolor='white', markeredgewidth=.6)
            told.setdefault(key, {})[name] = {'threshold': used, 'valid_count_mae': round(float(maes.min()), 3)}
        ax.set_title(fg.CLASS_LABEL[name])
        ax.set_xlabel('Score threshold for counting')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.24), ncol=2, columnspacing=1.0, handlelength=1.4,
                  title='Model (selected threshold)')              # below the panel: inside, it covered the curves
    axes[0].set_ylabel('Count MAE per image')
    axes[0].set_ylim(0, 16)                                          # the curves leave the panel at low thresholds
    fig.tight_layout()
    fg.save(fig, out, 'FigS1_count_threshold', None)
    return told


def fig_gallery(bundle, data_root, thresholds, out, count=6, seed=0):
    model = fg.load_models(ff.entries(bundle, 'test', 'as_predicted', ff.DRAWN[:1], thresholds), data_root, 'test')['BR2']
    image_dir = cs.MultiClassCystDataset(data_root, 'test').image_dir
    picks = sorted(int(i) for i in np.random.default_rng(seed).choice(len(model['images']), count, replace=False))
    fig, axes = plt.subplots(3, 2, figsize=(fg.WIDTH, 9.2))
    told = []
    for ax, i in zip(axes.ravel(), picks):
        photo = model['images'][i]
        rgb = cg._read_rgb(Path(image_dir) / photo['file'])
        counted = cg.counted(photo['dets'], model['thresholds'])
        rows, missed = cg.match(counted, photo['gt'], photo['height'], photo['width'])
        ax.imshow(fg.draw_panel(rgb, (0, 0, photo['width'], photo['height']), rows=rows, missed=missed, gt=photo['gt']))
        manual = [sum(int(c) == k for c, _ in photo['gt']) for k in (0, 1)]
        found = [sum(int(d['cls']) == k for d in counted) for k in (0, 1)]
        ax.set_title(f'Cysts {found[0]} ({manual[0]}), white females {found[1]} ({manual[1]})')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        told.append({'photo': photo['file'], 'manual': manual, 'CystStarNet': found})
    handles = [Line2D([], [], color=fg.CLASS_HEX[0], lw=1.6, label='Cyst (predicted)'),
               Line2D([], [], color=fg.CLASS_HEX[1], lw=1.6, label='White female (predicted)'),
               Line2D([], [], color='#e11e1e', marker='x', lw=0, markersize=6, markeredgewidth=1.6, label='No label there'),
               Line2D([], [], color='#ffbe00', marker='D', lw=0, markersize=5, markeredgecolor=fg.INK, label='Class differs from the label'),
               Line2D([], [], color=fg.MUTED, lw=1.2, ls='--', label='Label not detected')]
    fig.subplots_adjust(left=.01, right=.99, top=.955, bottom=.01, wspace=.03, hspace=.1)
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(.5, 1.0))
    fg.save(fig, out, 'FigSx_random_gallery', None)
    return {'seed': seed, 'photos': told}


def interval(point, ci):
    return f'{point:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]'


def write_tables(bundle, data_root, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = json.loads(Path('results_v4/ccn_v3_split/splits_balanced.json').read_text(encoding='utf-8'))['groups']
    head = ['Split', 'Imaging sessions', 'Photos', 'Cysts', 'White females', 'Cysts per photo, median (IQR)',
            'White females per photo, median (IQR)']
    rows = []
    for split in ('train', 'valid', 'test'):
        ds = cs.MultiClassCystDataset(data_root, split)
        per = np.array([[sum(int(c) == k for c, _ in ds.gt_polygons(i)) for k in (0, 1)] for i in range(len(ds.records))])
        sessions = [g for g in groups.values() if g['split'] == split]
        if sum(len(g['file_names']) for g in sessions) != len(per):
            raise SystemExit(f'{split}: the split record has other photos than the data folder')
        spread = lambda v: '{:.0f} ({:.0f}–{:.0f})'.format(*np.percentile(v, [50, 25, 75]))    # noqa: E731
        rows.append([split, len(sessions), len(per), int(per[:, 0].sum()), int(per[:, 1].sum()), spread(per[:, 0]), spread(per[:, 1])])
    rows.append(['all', sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[3] for r in rows), sum(r[4] for r in rows), '', ''])
    save_table(out / 'Table1_dataset', head, rows, 'Photos and manual labels per split (labels of ../CCN-5-reviewed5; the splits keep imaging sessions whole).')

    stats = {folder: json.loads((FINAL / folder / 'statistics.json').read_text(encoding='utf-8'))['models'] for folder in ('test', 'test_constant_rule')}
    seconds = {r['config']: r['seconds_per_photo'] for r in
               json.loads((Path(bundle) / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['reviewed_labels']['rows']}
    cached = sorted(Path('results_v4/ccn_final_figures').glob('architecture_outputs_*.npz'))
    if not cached:
        raise SystemExit('run tools/ccn_paper_figures.py first (it counts the parameters of the adopted model)')
    counted = np.load(cached[0])
    detector, refiner = float(counted['detector_parameters']) / 1e6, float(counted['refiner_parameters']) / 1e6
    parameters = {'BR2': f'{detector:.2f} + {refiner:.2f}', 'BR2c': f'{detector:.2f}', **{k: f'{v:.2f}' for k, v in YOLO_PARAMETERS.items()}}
    head = ['Model', 'Parameters (M)', 'Time per photo (s)', 'Mask mAP50', 'Cyst mask AP50', 'White-female mask AP50',
            'Mask mAP50–95, unadjusted masks', 'Mask mAP50–95, morphological size correction', 'Cyst count MAE', 'White-female count MAE']
    rows = []
    for key, label, config in ff.DRAWN + ff.EXTRA[:1]:
        a, b = stats['test'][key], stats['test_constant_rule'].get(key)
        cell = lambda m, metric: interval(m['point'][metric], m['ci95'][metric])    # noqa: E731
        rows.append([label, parameters[key], f'{seconds[config]:.2f}', cell(a, 'mAP50'), cell(a, 'CCN_AP50'), cell(a, 'FEMALE-CCN_AP50'),
                     cell(a, 'mAP50_95'), cell(b, 'mAP50_95') if b else '–', f"{a['counts']['CCN']['mae']:.2f}", f"{a['counts']['FEMALE-CCN']['mae']:.2f}"])
    save_table(out / 'Table2_results', head, rows,
               'Test split (50 photos, reviewed labels), one training seed per model; point estimate [95% photo-bootstrap interval]. '
               'Time per photo: whole pipeline on a Colab T4 GPU. Parameters: CystStarNet detector + boundary refiner (default width); '
               'YOLO values counted from the default Ultralytics model definitions, not from the trained checkpoints. '
               'The morphological size correction (selected per model on the validation set) is a sensitivity analysis.')


def save_table(path, head, rows, note):
    with open(str(path) + '.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        csv.writer(handle).writerows([head] + rows)
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows]
    Path(str(path) + '.md').write_text('\n'.join(lines) + '\n\n' + note + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=FINAL / 'supplement')
    parser.add_argument('--tables', type=Path, default=Path('paper/tables'))
    parser.add_argument('--only', nargs='*', choices=['rays', 'threshold'], help='redraw only these figures')
    args = parser.parse_args(argv)
    fg.style()
    fg.enlarge_fonts()
    plt.rcParams['savefig.dpi'] = 400
    fg.COLOUR.update(zip(KEYS, fg.ROUND_COLOURS))
    fg.MARKER.update(zip(KEYS, fg.ROUND_MARKERS))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only:
        jobs = {'rays': lambda: fig_ray_number(args.data, args.out),
                'threshold': lambda: fig_count_threshold(args.bundle, args.data, args.out)}
        for name in args.only:
            jobs[name]()
        return
    for source, name in COPIES:
        for ext in ('png', 'pdf'):
            shutil.copyfile(FINAL / f'{source}.{ext}', args.out / f'{name}.{ext}')
    thresholds = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    told = {'FigSx_ray_number': fig_ray_number(args.data, args.out),
            'FigSx_mask_area_ratio': fig_area_ratio(args.bundle, args.data, thresholds, args.out),
            'FigS1_count_threshold': fig_count_threshold(args.bundle, args.data, args.out),
            'FigSx_random_gallery': fig_gallery(args.bundle, args.data, thresholds, args.out),
            'copies': {name: source for source, name in COPIES}}
    (args.out / 'figure_sources.json').write_text(json.dumps(told, indent=1) + '\n', encoding='utf-8')
    write_tables(args.bundle, args.data, args.tables)
    print('supplement:', sorted(p.name for p in args.out.glob('*.png')))
    print(json.dumps({'ray_number': told['FigSx_ray_number'], 'area_ratio': told['FigSx_mask_area_ratio']}, indent=1))


if __name__ == '__main__':
    main()
