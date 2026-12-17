"""Main-text figures of the CCN paper, numbered: ``paper/figures_final/main/Fig1 ... Fig9`` (PNG 400 dpi and PDF).

  Fig1_workflow                the objects and the steps from photo to per-photo counts              (new drawing)
  Fig2_dataset                 three train photos with their labels, and the dataset distributions   (new drawing)
  Fig3_architecture            CystStarNet with real intermediate outputs of the adopted model       (new drawing)
  Fig4_labels_and_detections   manual labels and CystStarNet detections on two test windows, with the post hoc
                               verdict of the detections on no label (``fig_examples``)
  Fig5_accuracy_metrics        point estimates and 95% CIs: unadjusted masks (nano models included) and after the
                               morphological size correction
  Fig6_curves                  precision-recall at IoU 0.5 and mask AP against the IoU threshold
  Fig7_paired_differences      CystStarNet minus each YOLO model (nano: unadjusted masks only): both mask readings
  Fig8_count_agreement         manual against predicted counts per image (copy of test/Fig_count_agreement)
  Fig9_errors                  outcome matrices of the four models, recall by size, cases by kind of error

The numbers follow the order in which the manuscript cites the figures.
Nothing is trained, chosen or re-scored here. Points and intervals are those written by ``tools/ccn_final_figures.py``
(``paper/figures_final/{test,test_constant_rule}/statistics.json``); curves and outcomes are recomputed from the same
prediction files, and the run stops unless the recomputed points equal the saved ones. Photos are picked by rule, not
by eye: Fig 1 and Fig 3 use the VALID photo with the median number of labels and its window with most labels
(``ccn_figures.pick_windows``), Fig 2 the TRAIN photos at the 10th, 50th and 90th percentile of the number of labels,
Fig 1a the in-focus train labels at fixed percentiles of lightness. Fig 3 runs the adopted detector once on that valid photo to show its heatmaps and rays (needs
``--checkpoint`` the first time; then cached in ``results_v4/ccn_final_figures/architecture_outputs_<photo>.npz``).

    python tools/ccn_paper_figures.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198 \
        --checkpoint "H:/내 드라이브/CCN_CystStarNet/runs/star/BR2_round2/base/base_best.pt"
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Patch, Rectangle    # noqa: E402
from matplotlib.path import Path as Curve                             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402

KEYS = [k for k, _, _ in ff.DRAWN]
FINAL = Path('paper/figures_final')
CACHE = Path('results_v4/ccn_final_figures')
READINGS = (('as_predicted', 'test', 'Unadjusted masks'),
            ('constant_rule', 'test_constant_rule', 'Size-corrected masks'))
BOX = '#f4f3ef'
# YOLO nano models, trained and scored after the main test evaluation (tools/ccn_nano_score.py): drawn in Fig 5a and
# Fig 6 for masks as predicted only (the constant boundary rule was not computed for them), open symbols in the colour
# of the small version of the same YOLO model.
NANO_SCORE = Path('results_v4/ccn_nano_score/nano_test.json')
NANO_BASE = {'Y8n': 'Y8', 'Y11n': 'Y11', 'Y26n': 'Y26'}
SLOTS = KEYS + list(NANO_BASE)
# Comparison model added on 2026-12-13 (StarDist; tools/ccn_baseline_score.py, tools/ccn_baseline_extra.py):
# drawn in the paired differences, the mask and size figure and the count totals only. New marker shapes in black and
# grey, dash-dotted lines. Their size values are those of the labels of the seven-model set that they also matched.
ADDED_SCORE = Path('results_v4/ccn_baseline_score/baseline_test.json')
ADDED_EXTRA = Path('results_v4/ccn_baseline_extra/baseline_extra.json')
ADDED_LOOK = {'SD': ('#7f7f7f', 'X')}
ALL_SLOTS = SLOTS + list(ADDED_LOOK)
ADDED_HATCH = {}                                                     # bar hatch of added models (set by the caller)
ROWS = [('mAP50', 'Mask mAP50'), ('mAP75', 'Mask mAP75'), ('mAP50_95', 'Mask mAP50–95'), ('CCN_AP50', 'Cyst mask AP50'),
        ('FEMALE-CCN_AP50', 'White-female mask AP50'), ('agnostic_mAP50_95', 'Class-agnostic mask mAP50–95')]


# ---------------------------------------------------------------- small drawing helpers

def bare(ax, frame=None):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(frame is not None)
        if frame is not None:
            spine.set_color(frame)
            spine.set_linewidth(1.1)


def letter(ax, text, x=0., y=1.03):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='left', va='bottom')


def note_box(ax, text, aspect=None, fontsize=6.3):
    """A step that has no picture: text in a framed box of the height of the pictures beside it."""
    bare(ax, frame=fg.MUTED)
    for spine in ax.spines.values():
        spine.set_linewidth(.6)
    ax.set_facecolor(BOX)
    if aspect:
        ax.set_box_aspect(aspect)
    ax.text(.5, .5, text, ha='center', va='center', fontsize=fontsize, linespacing=1.3, transform=ax.transAxes)


def arrow(fig, a, b):
    fig.add_artist(ConnectionPatch((1.03, .5), (-.03, .5), 'axes fraction', 'axes fraction', axesA=a, axesB=b,
                                   arrowstyle='-|>', mutation_scale=7, lw=.8, color=fg.MUTED))


def outlines(ax, polygons, colour, shift=(0, 0), **line):
    for poly in polygons:
        p = np.asarray(poly, float) - shift
        ax.plot(np.r_[p[:, 0], p[:1, 0]], np.r_[p[:, 1], p[:1, 1]], color=colour, **{'lw': .8, 'solid_joinstyle': 'round', **line})


def class_counts(labels):
    return [sum(int(c) == k for c, _ in labels) for k in (0, 1)]


def typical_photo(images):
    """Index of the photo with the median number of labels: a typical photo, not the densest one."""
    order = np.argsort([len(im['gt']) for im in images], kind='stable')
    return int(order[(len(order) - 1) // 2])


# ---------------------------------------------------------------- statistics of the final round, both mask readings

def round_stats(bundle, data_root, way, folder, thresholds):
    """(predictions, statistics) of the four drawn models on test for one mask reading. Curves and label outcomes are
    computed here; the points must equal the saved ones and the intervals and paired differences are the saved ones."""
    data = fg.load_models(ff.entries(bundle, 'test', way, ff.DRAWN, thresholds), data_root, 'test')
    stats = fg.statistics(data, n_boot=2)                            # the bootstrap is not redone: see below
    saved = json.loads((FINAL / folder / 'statistics.json').read_text(encoding='utf-8'))
    for key in KEYS:
        for metric, _ in fg.METRIC_ROWS:
            here, there = stats['models'][key]['point'][metric], saved['models'][key]['point'][metric]
            if abs(here - there) > 1e-9:
                raise SystemExit(f'{way} {key} {metric}: {here} here, {there} in {folder}/statistics.json')
        stats['models'][key]['ci95'] = saved['models'][key]['ci95']
    stats['comparisons'] = saved['comparisons']
    print(way, 'points equal', folder + '/statistics.json', flush=True)
    return data, stats


def add_nano(stats):
    """Add the nano models and the CystStarNet - nano comparisons of ``NANO_SCORE`` to the as-predicted statistics.
    The CystStarNet points there were recomputed in the same scoring run and must equal the ones here."""
    nano = json.loads(NANO_SCORE.read_text(encoding='utf-8'))
    for metric, _ in fg.METRIC_ROWS:
        here, there = stats['models']['BR2']['point'][metric], nano['models']['BR2']['point'][metric]
        if abs(here - there) > 5e-5:
            raise SystemExit(f'BR2 {metric}: {here} here, {there} in {NANO_SCORE}')
    for key in NANO_BASE:
        stats['models'][key] = nano['models'][key]
    stats['comparisons'] = stats['comparisons'] + [r for r in nano['comparisons']
                                                   if r['a'] == 'BR2' and r['b'] in NANO_BASE and 'ci95' in r]
    print('nano models added from', NANO_SCORE, flush=True)


NANO_EXTRA = Path('results_v4/ccn_nano_extra/nano_extra.json')


def add_nano_corrected(sens):
    """Size-corrected nano models (tools/ccn_nano_extra.py: rule picked on valid) into the size-corrected statistics."""
    extra = json.loads(NANO_EXTRA.read_text(encoding='utf-8'))['size_corrected_test']
    for metric, _ in ROWS:
        if abs(sens['models']['BR2']['point'][metric] - extra['models']['BR2']['point'][metric]) > 1e-9:
            raise SystemExit(f'BR2 {metric}: size-corrected value differs from {NANO_EXTRA}')
    for key in NANO_BASE:
        sens['models'][key] = extra['models'][key]
    sens['comparisons'] = sens['comparisons'] + [r for r in extra['comparisons'] if 'ci95' in r]


def look(key):
    """(colour, marker, face, edge) of a model: nano models open, in the colour of their small version."""
    if key in ADDED_LOOK:
        colour, marker = ADDED_LOOK[key]
        return colour, marker, colour, 'white'
    base = NANO_BASE.get(key, key)
    colour = fg.COLOUR[base]
    return (colour, fg.MARKER[base], 'white', colour) if key in NANO_BASE else (colour, fg.MARKER[base], colour, 'white')


def metrics_slots(ax, stats, slots=SLOTS):
    """Like ``ccn_figures.metrics_panel`` with a fixed place per model, so that panels with fewer models line up."""
    offsets = np.linspace(-.36, .36, len(slots))
    for row, (metric, _) in enumerate(ROWS):
        for key, dy in zip(slots, offsets):
            if key not in stats['models']:
                continue
            model = stats['models'][key]
            colour, marker, face, edge = look(key)
            ax.plot(model['ci95'][metric], [row + dy] * 2, color=colour, lw=1.0, solid_capstyle='butt')
            ax.plot(model['point'][metric], row + dy, marker, color=face, markeredgecolor=edge,
                    markersize=5.0, markeredgewidth=.6 if key in NANO_BASE else .5)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([label for _, label in ROWS])
    ax.set_ylim(len(ROWS) - .5, -.5)
    ax.grid(axis='y', visible=False)
    for row in range(1, len(ROWS)):
        ax.axhline(row - .5, color=fg.MUTED, lw=.3, alpha=.5)
    out = []
    for key in slots:
        if key in stats['models']:
            colour, marker, face, edge = look(key)
            out.append(Line2D([], [], color=colour, marker=marker, markerfacecolor=face, markeredgecolor=colour,
                              lw=1.0, markersize=5.0, label=stats['models'][key]['label']))
    return out


# ---------------------------------------------------------------- Fig 1: objects and workflow

def object_strip(data_root, every=4, min_size=45., quantiles=(.8, .5, .2), size=220):
    """[(class, median L*, crop)] of train labels at fixed percentiles of lightness, white females first.

    Every ``every``-th train photo; labels of at least ``min_size`` px (square root of the area) that do not touch
    the photo border, the sharper half of each class (variance of the Laplacian over the label box); lightness =
    median CIE L* (sRGB, uncorrected) inside the outline.
    """
    ds = cs.MultiClassCystDataset(data_root, 'train')
    found = {0: [], 1: []}
    for i in range(0, len(ds.records), every):
        rgb = cg._read_rgb(Path(ds.image_dir) / ds.records[i]['file_name'])
        light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0] * (100 / 255)
        h, w = rgb.shape[:2]
        for c, poly in ds.gt_polygons(i):
            p = np.asarray(poly, float)
            if len(p) < 3 or np.sqrt(abs(tl.polygon_area(p))) < min_size:
                continue
            x0, y0 = np.floor(p.min(0)).astype(int)
            x1, y1 = np.ceil(p.max(0)).astype(int)
            if x0 < 20 or y0 < 20 or x1 > w - 20 or y1 > h - 20:
                continue
            mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
            cv2.fillPoly(mask, [np.round(p - [x0, y0]).astype(np.int32)], 1)
            if mask.any():
                focus = float(cv2.Laplacian(cv2.cvtColor(rgb[y0:y1 + 1, x0:x1 + 1], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
                found[int(c)].append((float(np.median(light[y0:y1 + 1, x0:x1 + 1][mask > 0])), i, p, focus))
    tiles = []
    for c in (1, 0):
        sharp = np.median([row[3] for row in found[c]])
        rows = sorted((row[:3] for row in found[c] if row[3] >= sharp), key=lambda row: row[0])
        for q in quantiles:
            value, i, p = rows[int(round(q * (len(rows) - 1)))]
            rgb = cg._read_rgb(Path(ds.image_dir) / ds.records[i]['file_name'])
            tiles.append((c, value, cg.crop_tile(rgb, [], (*p.min(0), *(p.max(0) - p.min(0))), (0, 0, 0), size=size, clamp=True)))
    return tiles, {c: len(v) for c, v in found.items()}


def fig_workflow(data_root, valid, image_dir, out, dataset=False):
    """Objects and workflow; with ``dataset`` the statistics of the dataset follow as panels c-e (six-figure set)."""
    model = valid['BR2']
    photo = model['images'][typical_photo(model['images'])]
    window = fg.pick_windows([photo], size=(600, 450), count=1)[0][1]
    rgb = cg._read_rgb(Path(image_dir) / photo['file'])
    counted = cg.counted(photo['dets'], model['thresholds'])
    rows_found, _ = cg.match(counted, photo['gt'], photo['height'], photo['width'])
    manual, predicted = class_counts(photo['gt']), [sum(int(d['cls']) == k for d in counted) for k in (0, 1)]
    sizes = {}
    for split in ('train', 'valid', 'test'):
        ds = cs.MultiClassCystDataset(data_root, split)
        sizes[split] = (len(ds.records), sum(len(ds.gt_polygons(i)) for i in range(len(ds.records))))
    photos, objects = sum(v[0] for v in sizes.values()), sum(v[1] for v in sizes.values())
    tiles, pool = object_strip(data_root)

    fig = plt.figure(figsize=(fg.WIDTH, 8.8 if dataset else 7.0))
    outer = fig.add_gridspec(3, 1, height_ratios=[.8, 1, 1], hspace=.7, left=.02, right=.98,
                             top=.955 if dataset else .93, bottom=.36 if dataset else .07)
    top = outer[0].subgridspec(1, 6, wspace=.08)
    strip = []
    for j, (c, value, tile) in enumerate(tiles):
        ax = fig.add_subplot(top[0, j])
        ax.imshow(tile)
        bare(ax, frame=fg.CLASS_HEX[c])
        ax.set_xlabel(f'L* {value:.0f}', labelpad=2, color=fg.MUTED)
        strip.append(ax)
    strip[1].set_title('White female', color=fg.CLASS_HEX[1])
    strip[4].set_title('Cyst', color=fg.CLASS_HEX[0])
    letter(strip[0], 'a', x=-.05, y=1.2)
    rows = [outer[1].subgridspec(1, 3, wspace=.3), outer[2].subgridspec(1, 3, wspace=.3)]
    axes = [fig.add_subplot(rows[r][0, j]) for r in range(2) for j in range(3)]
    note_box(axes[0], 'Soil extract\n(sequential sieving)', .75)
    axes[1].imshow(rgb)
    x0, y0, x1, y1 = window
    axes[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='#ffd400', linewidth=1.4))
    axes[1].set_xlabel(f"Smartphone through the eyepiece\n{photo['width']} × {photo['height']} px", labelpad=3)
    axes[2].imshow(fg.draw_panel(rgb, window, labels=photo['gt']))
    axes[2].set_xlabel(f'Two classes outlined\n{photos} images, {objects:,} objects', labelpad=3)
    note_box(axes[3], f"Split by imaging session:\ntraining {sizes['train'][0]}, validation "
             f"{sizes['valid'][0]},\ntest {sizes['test'][0]} images\n\nCystStarNet and\nYOLO models", .75)
    axes[4].imshow(fg.draw_panel(rgb, window, rows=[dict(row, outcome='') for row in rows_found]))
    axes[4].set_xlabel('Instance masks with\nclass and score', labelpad=3)
    note_box(axes[5], f'In this image\n\nCysts: {predicted[0]} (manual {manual[0]})\nWhite females: {predicted[1]}\n'
             f'(manual {manual[1]})', .75)
    for ax in (axes[1], axes[2], axes[4]):
        bare(ax)
    for j, title in enumerate(('1  Extraction', '2  Imaging', '3  Annotation', '4  Training', '5  Prediction', '6  Counting')):
        axes[j].set_title(title)
    for a, b in ((0, 1), (1, 2), (3, 4), (4, 5)):
        arrow(fig, axes[a], axes[b])
    letter(axes[0], 'b', x=-.05, y=1.25)
    if dataset:
        panels = [fig.add_subplot(cell) for cell in fig.add_gridspec(1, 3, left=.1, right=.985, top=.245, bottom=.07, wspace=.45)]
        fg.dataset_panels(panels, data_root)
        panels[0].set_ylabel('Annotated objects')
        for ax in (panels[0], panels[2]):
            ax.get_legend().remove()
        panels[0].set_ylim(top=panels[0].get_ylim()[1] * 1.35)        # room for the rotated numbers above the bars
        fig.legend(handles=[Patch(facecolor=fg.CLASS_HEX[0], label='Cyst'), Patch(facecolor=fg.CLASS_HEX[1], label='White female')],
                   loc='lower center', bbox_to_anchor=(.54, .275), ncol=2, frameon=False)   # above c-e, clear of the letters
        for ax in panels[:2]:
            plt.setp(ax.get_xticklabels(), rotation=25, ha='right', rotation_mode='anchor')
        for ax, text in zip(panels, 'cde'):
            letter(ax, text, x=-.33, y=1.03)
    fg.save(fig, out, 'Fig1_overview' if dataset else 'Fig1_workflow', None)
    return {'photo': photo['file'], 'split': 'valid', 'photo_rule': 'median number of labels', 'window': list(window),
            'counts': {'manual': manual, 'CystStarNet': predicted},
            'strip': {'labels_in_pool': {fg.NAMES[c]: n for c, n in pool.items()},
                      'median_L': [round(v, 1) for _, v, _ in tiles]}, 'photos': photos, 'objects': objects}


# ---------------------------------------------------------------- Fig 2: dataset

def fig_dataset(data_root, out):
    ds = cs.MultiClassCystDataset(data_root, 'train')
    labels = [ds.gt_polygons(i) for i in range(len(ds.records))]
    order = np.argsort([len(v) for v in labels], kind='stable')
    picks = [int(order[int(round(q * (len(order) - 1)))]) for q in (.1, .5, .9)]
    fig = plt.figure(figsize=(fg.WIDTH, 7.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.72, 2.2], hspace=.2, left=.07, right=.99, top=.88, bottom=.1)
    grid = outer[0].subgridspec(2, 3, wspace=.03, hspace=.04)
    used = []
    for c, (i, tag) in enumerate(zip(picks, ('10th', '50th', '90th'))):
        rgb = cg._read_rgb(Path(ds.image_dir) / ds.records[i]['file_name'])
        h, w = rgb.shape[:2]
        window = fg.pick_windows([{'width': w, 'height': h, 'gt': labels[i]}], size=(640, 480), count=1)[0][1]
        ax = fig.add_subplot(grid[0, c])
        ax.imshow(rgb)
        for cls, poly in labels[i]:
            outlines(ax, [poly], fg.CLASS_HEX[int(cls)], lw=.55)
        x0, y0, x1, y1 = window
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='#ffd400', linewidth=1.0))
        n = class_counts(labels[i])
        ax.set_title(f'{tag} percentile\n{n[0]} cysts, {n[1]} white females')
        bare(ax)
        if c == 0:
            letter(ax, 'a', x=-.1, y=1.0)
        ax = fig.add_subplot(grid[1, c])
        ax.imshow(fg.draw_panel(rgb, window, labels=labels[i]))
        bare(ax)
        if c == 0:
            letter(ax, 'b', x=-.1, y=.9)
        used.append({'photo': ds.records[i]['file_name'], 'labels': n, 'window': list(window)})
    axes = [fig.add_subplot(cell) for cell in outer[1].subgridspec(1, 3, wspace=.45)]
    summary = fg.dataset_panels(axes, data_root)
    renamed = [ax for ax in fig.axes if ax.get_ylabel() == 'Labeled objects']   # the term of the manuscript
    assert len(renamed) == 1
    renamed[0].set_ylabel('Annotated objects')
    for ax in (axes[0], axes[2]):
        ax.get_legend().remove()
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.1)               # room for the numbers above the bars
    axes[1].legend(handles=[Patch(facecolor=fg.CLASS_HEX[0], label='Cyst'), Patch(facecolor=fg.CLASS_HEX[1], label='White female')],
                   loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False)
    for ax in axes[:2]:
        plt.setp(ax.get_xticklabels(), rotation=25, ha='right', rotation_mode='anchor')
    for ax, text in zip(axes, 'cde'):
        letter(ax, text, x=-.22, y=1.0)
    fig.legend(handles=[Line2D([], [], color=fg.CLASS_HEX[0], lw=1.4, label='Cyst outline (manual)'),
                        Line2D([], [], color=fg.CLASS_HEX[1], lw=1.4, label='White-female outline (manual)'),
                        Line2D([], [], color='#ffd400', lw=1.4, label='Window enlarged below')],
               loc='upper center', bbox_to_anchor=(.53, 1.0), ncol=2)
    fg.save(fig, out, 'Fig2_dataset', None)
    return {'split': 'train', 'photos': used, **summary}


def fig_dataset_examples(data_root, out):
    """Supplementary figure of the six-figure set: training images at three densities with their enlarged regions
    (panels a and b of the former dataset figure)."""
    ds = cs.MultiClassCystDataset(data_root, 'train')
    labels = [ds.gt_polygons(i) for i in range(len(ds.records))]
    order = np.argsort([len(v) for v in labels], kind='stable')
    picks = [int(order[int(round(q * (len(order) - 1)))]) for q in (.1, .5, .9)]
    fig = plt.figure(figsize=(fg.WIDTH, 5.0))
    grid = fig.add_gridspec(2, 3, wspace=.03, hspace=.04, left=.07, right=.99, top=.9, bottom=.1)
    for c, (i, tag) in enumerate(zip(picks, ('10th', '50th', '90th'))):
        rgb = cg._read_rgb(Path(ds.image_dir) / ds.records[i]['file_name'])
        h, w = rgb.shape[:2]
        window = fg.pick_windows([{'width': w, 'height': h, 'gt': labels[i]}], size=(640, 480), count=1)[0][1]
        ax = fig.add_subplot(grid[0, c])
        ax.imshow(rgb)
        for cls, poly in labels[i]:
            framed(ax, [poly], fg.CLASS_HEX[int(cls)], lw=.75, path_effects=halo(1.5))
        x0, y0, x1, y1 = window
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='#ffd400', linewidth=1.0))
        n = class_counts(labels[i])
        ax.set_title(f'{tag} percentile\n{n[0]} cysts, {n[1]} white females')
        bare(ax)
        if c == 0:
            letter(ax, 'a', x=-.1, y=1.0)
        ax = fig.add_subplot(grid[1, c])
        ax.imshow(rgb[y0:y1, x0:x1])
        for cls, poly in labels[i]:
            framed(ax, [poly], fg.CLASS_HEX[int(cls)], (x0, y0), lw=1.5, path_effects=halo(2.8))
        ax.set_xlim(-.5, x1 - x0 - .5)
        ax.set_ylim(y1 - y0 - .5, -.5)
        bare(ax)
        if c == 0:
            letter(ax, 'b', x=-.1, y=.9)
    bodies, handler_map = class_keys()
    fig.legend(handles=bodies + [Line2D([], [], color='#ffd400', lw=1.4, label='Region enlarged in b')],
               loc='upper center', bbox_to_anchor=(.53, .085), ncol=3, handler_map=handler_map, handlelength=1.9,
               columnspacing=1.6)
    fg.save(fig, out, 'FigS1_dataset_examples', None)


# ---------------------------------------------------------------- Fig 3: architecture with real intermediate outputs

def architecture_outputs(checkpoint, rgb, expected, cache):
    """Heatmaps and decoded candidates of the adopted detector on one photo (made once, then read from ``cache``)."""
    if Path(cache).is_file():
        return dict(np.load(cache, allow_pickle=False))
    if checkpoint is None:
        raise SystemExit('Fig 3: no cached outputs; give --checkpoint (base_best.pt of the adopted model) once')
    import torch
    from cyststar_v2.model import pack_images
    from cyststar_v3.model import LocalMaskRefiner
    model, cfg, info = cs.load_mc(checkpoint)
    if info['sha256'] != expected:
        raise SystemExit(f"{checkpoint}: sha256 {info['sha256'][:12]} is not the adopted model ({expected[:12]})")
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.
    batch, _ = pack_images([tensor])
    with torch.inference_mode():
        heat = model(batch)['heatmap_logits'].float().sigmoid()[0].numpy()
    found = cs.collect_candidates_any(model, rgb, cfg)
    told = {'heat': heat.astype(np.float32), 'centres': np.array([c['center'] for c in found], float),
            'rays': np.array([c['rays'] for c in found], float), 'cls': np.array([c['category_id'] - 1 for c in found]),
            'scores': np.array([c['score'] for c in found], float), 'stride': np.array(cfg['stride']),
            'n_rays': np.array(cfg['n_rays']), 'channels': np.array(cfg['feature_channels']),
            'nms_iou': np.array(cfg['mask_nms_iou']), 'epoch': np.array(info['epoch']),
            'detector_parameters': np.array(sum(p.numel() for p in model.parameters())),
            'refiner_parameters': np.array(sum(p.numel() for p in LocalMaskRefiner().parameters()))}
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **told)
    print('architecture outputs cached:', cache, flush=True)
    return told


def fig_architecture(valid, image_dir, thresholds, checkpoint, expected, out):
    from pycocotools import mask as mu
    from cyststar_v2.geometry import polygon_vertices
    refined, coarse = valid['BR2'], valid['BR2c']
    index = typical_photo(refined['images'])                         # the photo of Fig 1
    photo, twin = refined['images'][index], coarse['images'][index]
    window = fg.pick_windows([photo], size=(240, 180), count=1)[0][1]           # close enough to read the rays
    x0, y0, x1, y1 = window
    rgb = cg._read_rgb(Path(image_dir) / photo['file'])
    told = architecture_outputs(checkpoint, rgb, expected, CACHE / f"architecture_outputs_{Path(photo['file']).stem}.npz")
    stride = int(told['stride'])
    crop = rgb[y0:y1, x0:x1]
    extent = (0, x1 - x0, y1 - y0, 0)
    inside = lambda xy: x0 <= xy[0] < x1 and y0 <= xy[1] < y1          # noqa: E731
    limit = [thresholds['BR2_full_coarse'][name] for name in fg.NAMES]
    shown = [k for k in range(len(told['scores'])) if inside(told['centres'][k]) and told['scores'][k] >= limit[int(told['cls'][k])]]
    final = [d for d in cg.counted(photo['dets'], refined['thresholds'])
             if inside(np.mean(np.concatenate(fg.det_polygons(d)), 0))]
    before = cg.counted(twin['dets'], coarse['thresholds'])
    print(f'Fig 3 window: {len(shown)} candidates decoded here at the count thresholds, '
          f"{sum(inside(np.mean(np.concatenate(fg.det_polygons(d)), 0)) for d in before)} in the saved coarse predictions", flush=True)

    fig = plt.figure(figsize=(fg.WIDTH, 4.6))
    outer = fig.add_gridspec(2, 1, hspace=.32, left=.012, right=.988, top=.9, bottom=.08)
    row = outer[0].subgridspec(1, 4, wspace=.22)
    a = [fig.add_subplot(row[0, j]) for j in range(4)]
    a[0].imshow(crop, extent=extent)
    a[0].set_title('Input image')
    note_box(a[1], 'HRNet-W18-small-v2\n(ImageNet)\n\n'
             f"stride {stride}, {int(told['channels'])} channels\n\n"
             f"{float(told['detector_parameters']) / 1e6:.2f} M parameters", .75)
    a[1].set_title('Backbone')
    heat = np.ones((y1 // stride - y0 // stride, x1 // stride - x0 // stride, 3))
    for c in (0, 1):
        level = np.clip(told['heat'][c][y0 // stride:y1 // stride, x0 // stride:x1 // stride], 0, 1)[..., None]
        colour = np.array(matplotlib.colors.to_rgb(fg.CLASS_HEX[c]))
        heat = heat * (1 - level) + level * colour
    a[2].imshow(heat, interpolation='nearest', extent=extent)
    a[2].set_title('Center heatmaps')
    for spine in a[2].spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.5)
    a[3].imshow((.45 * crop + .55 * 255).astype(np.uint8), extent=extent)
    for k in shown:
        centre, colour = told['centres'][k] - [x0, y0], fg.CLASS_HEX[int(told['cls'][k])]
        tips = polygon_vertices(told['centres'][k], told['rays'][k]) - [x0, y0]
        for tip in tips:
            a[3].plot([centre[0], tip[0]], [centre[1], tip[1]], color=colour, lw=.75, alpha=.9)
        outlines(a[3], [tips], colour, lw=1.5)
        a[3].plot(*centre, 'o', color=colour, markersize=3.5)
    a[3].set_title(f"{int(told['n_rays'])} rays per center")
    a[3].set_xlim(0, x1 - x0)
    a[3].set_ylim(y1 - y0, 0)
    for j in (0, 2, 3):
        a[j].set_xticks([])
        a[j].set_yticks([])
        a[j].grid(False)
    for ax in (a[0], a[3]):
        bare(ax)
    a[2].set_xlabel(f'one value per {stride} × {stride} px cell', labelpad=3)
    a[3].set_xlabel(f"mask NMS (IoU {float(told['nms_iou']):g})", labelpad=3)
    for k in range(3):
        arrow(fig, a[k], a[k + 1])

    row = outer[1].subgridspec(1, 4, wspace=.22)
    b = [fig.add_subplot(row[0, j]) for j in range(4)]
    height, width = photo['height'], photo['width']
    by_area = sorted(final, key=lambda d: -float(mu.area(tl.det_rle(d, height, width))))
    zoomed = [next(d for d in by_area if int(d['cls']) == c) for c in (0, 1) if any(int(d['cls']) == c for d in by_area)]
    zoomed = (zoomed + [d for d in by_area if not any(d is z for z in zoomed)])[:2]    # largest of each class
    coarse_rles = [tl.det_rle(d, height, width) for d in before]
    for ax, det in zip(b[:2], zoomed):
        polygons = fg.det_polygons(det)
        stacked = np.concatenate(polygons)
        centre, side = (stacked.min(0) + stacked.max(0)) / 2, 1.75 * float((stacked.max(0) - stacked.min(0)).max())
        left = int(np.clip(centre[0] - side / 2, 0, width - side))
        top = int(np.clip(centre[1] - side / 2, 0, height - side))
        span = int(round(side))
        ax.imshow(rgb[top:top + span, left:left + span], extent=(0, span, span, 0), interpolation='bicubic')
        ious = mu.iou([tl.det_rle(det, height, width)], coarse_rles, [0] * len(coarse_rles))[0] if coarse_rles else []
        if len(ious) and max(ious) > 0:
            first = fg.det_polygons(before[int(np.argmax(ious))])
            outlines(ax, first, 'black', shift=(left, top), lw=1.8)
            outlines(ax, first, 'white', shift=(left, top), lw=1.1, ls=(0, (3, 2)))
        outlines(ax, polygons, fg.CLASS_HEX[int(det['cls'])], shift=(left, top), lw=1.4)
        ax.set_xlim(0, span)
        ax.set_ylim(span, 0)
        ax.set_box_aspect(.75)
        bare(ax)
    b[0].set_title(f"Boundary refiner (U-Net, {float(told['refiner_parameters']) / 1e6:.2f} M parameters)",
                   loc='left')
    b[0].set_xlabel('coarse (dashed) and refined (solid)', loc='left', labelpad=3)
    rows, _ = cg.match(cg.counted(photo['dets'], refined['thresholds']), photo['gt'], height, width)
    b[2].imshow(fg.draw_panel(rgb, window, rows=[dict(r, outcome='') for r in rows]))
    b[2].set_title('Output')
    b[2].set_xlabel('mask, class, and score', labelpad=3)
    bare(b[2])
    n = [sum(int(d['cls']) == k for d in cg.counted(photo['dets'], refined['thresholds'])) for k in (0, 1)]
    note_box(b[3], f'Class thresholds\nselected on the\nvalidation set\n\n{n[0]} cysts,\n{n[1]} white females', .75)
    b[3].set_title('Counts per image')
    arrow(fig, b[1], b[2])
    arrow(fig, b[2], b[3])
    letter(a[0], 'a', x=-.02, y=1.22)
    letter(b[0], 'b', x=-.02, y=1.22)
    fg.save(fig, out, 'Fig3_architecture', None)
    return {'photo': photo['file'], 'split': 'valid', 'window': list(window), 'checkpoint_sha256': expected,
            'checkpoint_epoch': int(told['epoch']), 'detector_parameters': int(told['detector_parameters']),
            'refiner_parameters_default_width': int(told['refiner_parameters']), 'candidates_drawn': len(shown)}


# ---------------------------------------------------------------- Fig 5, 6, 8: results of the final round on test

BIG = {}                                                            # sizes come from fg.enlarge_fonts


def model_legend(fig, handles, y=1.0):
    """CystStarNet, then each YOLO model with its small version above its nano version."""
    by_label = {h.get_label(): h for h in handles}
    blank = Line2D([], [], lw=0, label=' ')
    order = [handles[0], blank] + [h for s in handles[1:4]
                                   for h in (s, by_label.get(s.get_label().replace('s-seg', 'n-seg'), blank))]
    later = [h for h in handles if h.get_label() in ('StarDist',)]       # added models: a fifth column
    if later:
        fig.legend(handles=order + later, loc='upper center', bbox_to_anchor=(.55, y), ncol=5, frameon=False,
                   columnspacing=1.0, handlelength=2.6)
        return
    fig.legend(handles=order, loc='upper center', bbox_to_anchor=(.6, y), ncol=4, frameon=False)


def fig_metrics(readings, out):
    """Fig 5: point estimates and 95% CIs of the seven models, unadjusted masks (a) and size-corrected masks (b)."""
    (_, stats, first), (_, sens, second) = readings
    fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 6.3),
                             gridspec_kw=dict(wspace=.06, left=.25, right=.985, top=.86, bottom=.09))
    handles = metrics_slots(axes[0], stats)
    metrics_slots(axes[1], sens)
    low = min(ax.get_xlim()[0] for ax in axes)
    high = max(ax.get_xlim()[1] for ax in axes)
    for ax, title in zip(axes, (first, second)):
        ax.set_xlim(low, high)
        ax.set_title(title)
        ax.set_xlabel('Score')
    axes[1].set_yticklabels([])
    model_legend(fig, handles)
    letter(axes[0], 'a', x=-.5, y=1.01)
    letter(axes[1], 'b', x=-.03, y=1.01)
    fg.save(fig, FINAL / 'supplement', 'FigS2_accuracy_metrics', None)   # supplementary since 2026-11-25


NANO_BUNDLE = Path('results_v4/colab_ccn_star/2a24ce4a492b')
NANO_MODELS = [('Y8n', 'YOLOv8n-seg', 'yolov8n_full1280'), ('Y11n', 'YOLO11n-seg', 'yolo11n_full1280'),
               ('Y26n', 'YOLO26n-seg', 'yolo26n_full1280')]


def nano_statistics(data_root):
    """Curves and counts of the nano models on test (unadjusted masks); points must equal ``NANO_SCORE``."""
    thr = json.loads((NANO_BUNDLE / 'speed' / 'nano_count_thresholds_valid.json').read_text(encoding='utf-8'))
    entries = ff.entries(NANO_BUNDLE, 'test', 'as_predicted', NANO_MODELS,
                         {config: thr[config.split('_')[0]] for _, _, config in NANO_MODELS})
    data = fg.load_models(entries, data_root, 'test')
    stats = fg.statistics(data, n_boot=2)                            # curves and counts only; CIs are not used
    told = json.loads(NANO_SCORE.read_text(encoding='utf-8'))['models']
    for key in NANO_BASE:
        for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
            if abs(stats['models'][key]['point'][metric] - told[key]['point'][metric]) > 5e-5:
                raise SystemExit(f'{key} {metric}: differs from {NANO_SCORE}')
    return data, stats


def added_statistics(data_root):
    """Curves and counts of the two added models on test; points must equal ``ADDED_SCORE``."""
    import ccn_baseline_score as bs
    told = json.loads(ADDED_SCORE.read_text(encoding='utf-8'))
    bundle = Path('results_v4/colab_ccn_star') / told['bundle']
    entries = [(key, label, bundle / 'predictions' / f'{config}_test.json.gz', told['thresholds'][config])
               for key, label, config in bs.ADDED]
    data = fg.load_models(entries, data_root, 'test')
    stats = fg.statistics(data, n_boot=2)                            # curves and counts only; CIs are not used
    for key in ADDED_LOOK:
        for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
            if abs(stats['models'][key]['point'][metric] - told['models'][key]['point'][metric]) > 1e-9:
                raise SystemExit(f'{key} {metric}: differs from {ADDED_SCORE}')
    return data, stats


def add_added(readings):
    """The CystStarNet - added model comparisons into the statistics of the two mask readings (rows of Fig 5)."""
    told = json.loads(ADDED_SCORE.read_text(encoding='utf-8'))
    for metric, _ in fg.METRIC_ROWS:
        here, there = readings[0][1]['models']['BR2']['point'][metric], told['models']['BR2']['point'][metric]
        if abs(here - there) > 5e-5:
            raise SystemExit(f'BR2 {metric}: {here} here, {there} in {ADDED_SCORE}')
    readings[0][1]['comparisons'] = readings[0][1]['comparisons'] + [r for r in told['comparisons']
                                                                     if r.get('b') in ADDED_LOOK and 'ci95' in r]
    extra = json.loads(ADDED_EXTRA.read_text(encoding='utf-8'))['size_corrected_test']   # models with a rule on valid
    readings[1][1]['comparisons'] = readings[1][1]['comparisons'] + [r for r in extra['comparisons'] if 'ci95' in r]


def fig_curves(stats, nano, out):
    """Fig 6 (main): mask AP against the IoU threshold. Fig. S6 (supplement): precision-recall at IoU 0.5."""
    models = {**stats['models'], **nano['models']}
    for kind, folder, name in (('iou', out, 'Fig6_ap_vs_iou'),):       # the precision-recall figure is no longer used
        fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 4.3),
                                 gridspec_kw=dict(wspace=.14 if kind == 'pr' else .08, left=.1, right=.985, top=.74, bottom=.15))
        handles = []
        for key in SLOTS:
            colour, marker, face, _ = look(key)
            line = (dict(color=colour, lw=1.0, ls=(0, (3, 1.5))) if key in NANO_BASE
                    else dict(color=colour, lw=2.4, zorder=5) if key == 'BR2' else dict(color=colour, lw=1.3))
            for c in range(len(fg.NAMES)):
                curve = models[key]['_curves'][c]
                if kind == 'pr':
                    precision = curve[0]
                    last = np.nonzero(precision > 0)[0]
                    end = last[-1] + 1 if len(last) else 0
                    axes[c].plot(fg.st.RECALL_POINTS[:end], precision[:end], **line)
                else:
                    axes[c].plot(fg.st.IOU_THRESHOLDS, curve.mean(1), marker=marker, markersize=4, markerfacecolor=face,
                                 markeredgecolor=colour, **line)
            handles.append(Line2D([], [], marker=marker, markersize=5, markerfacecolor=face, markeredgecolor=colour,
                                  label=models[key]['label'], **line))
        for c, cls in enumerate(fg.NAMES):
            axes[c].set_title(fg.CLASS_LABEL[cls])
            axes[c].set_xlabel('Recall' if kind == 'pr' else 'IoU threshold')
            axes[c].set_ylim(0, 1.02 if kind == 'pr' else 1)
            if kind == 'pr':
                axes[c].set_xlim(0, 1)
            letter(axes[c], 'ab'[c], x=-.16 if c == 0 else -.05, y=1.03)
        axes[0].set_ylabel('Precision (IoU 0.5)' if kind == 'pr' else 'Mask AP')
        axes[1].set_yticklabels([])
        model_legend(fig, handles)
        fg.save(fig, folder, name, None)


OUTCOME = (('correct', 'Correct class', '#404040'), ('other', 'Other class', '#9a9a9a'), ('missed', 'Missed', '#e6e6e6'))
NO_LABEL = ('#404040', '#bdbdbd')                                   # counted as cyst, as white female


def row_labels(ax, models, slots):
    ax.set_yticks(range(len(slots)))
    ax.set_yticklabels([models[k]['label'] for k in slots])
    ax.set_ylim(len(slots) - .5, -.5)
    ax.grid(axis='y', visible=False)


def count_summary(models, slots, n_boot=2000, seed=0):
    """{key: {class: {'mae': (point, lo, hi), 'ccc': (point, lo, hi)}}}: 95% intervals from bootstrap resamples of
    images (the same resamples for every model), as for the AP metrics."""
    n = len(models[slots[0]]['_counts'])
    resamples = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

    def ccc(x, y):
        d = x.var(1) + y.var(1) + (x.mean(1) - y.mean(1)) ** 2
        cov = ((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean(1)
        return 2 * cov / d

    told = {}
    for key in slots:
        rows = models[key]['_counts']
        told[key] = {}
        for c, name in enumerate(fg.NAMES):
            x = np.array([r[0][c] for r in rows], float)
            y = np.array([r[1][c] for r in rows], float)
            point = models[key]['counts'][name]
            assert abs(float(np.abs(y - x).mean()) - point['mae']) < 1e-9 and abs(float(ccc(x[None], y[None])[0]) - point['ccc']) < 1e-9
            mae = np.abs(y[resamples] - x[resamples]).mean(1)
            agreement = ccc(x[resamples], y[resamples])
            told[key][name] = {'mae': (point['mae'], *np.nanpercentile(mae, [2.5, 97.5])),
                               'ccc': (point['ccc'], *np.nanpercentile(agreement, [2.5, 97.5]))}
    return told


def fig_masks(stats, nano, out):
    """Fig. 5 of the six-figure set: (a, b) mask AP against the IoU threshold; (c-f) agreement of the unadjusted masks
    with the manual outlines by size third (values of tools/ccn_test_morphometry.py --with-nano). One legend."""
    models = {**stats['models'], **nano['models']}
    morph = json.loads(Path('results_v4/ccn_test_morphometry/test_morphometry_with_nano.json').read_text(encoding='utf-8'))
    added = json.loads(ADDED_EXTRA.read_text(encoding='utf-8'))['size']
    assert added['n_reference_annotations'] == morph['n_common_labels']
    style = lambda key: (dict(lw=1.0, ls=(0, (3, 1.5))) if key in NANO_BASE else dict(lw=2.4) if key == 'BR2'   # noqa: E731
                         else dict(lw=1.2, ls=(0, (5, 1.5, 1, 1.5))) if key in ADDED_LOOK else dict(lw=1.3))
    thirds = (('small_third', 'Small'), ('middle_third', 'Middle'), ('large_third', 'Large'))
    panels = (('median_area_ratio', 'Predicted / annotated area', 1.), ('median_abs_area_err', 'Area error (%)', 100.),
              ('median_abs_long_err_px', 'Major-axis error (pixels)', 1.), ('median_abs_short_err_px', 'Minor-axis error (pixels)', 1.))
    fig = plt.figure(figsize=(fg.WIDTH, 8.3))
    top = fig.add_gridspec(1, 2, left=.1, right=.985, top=.9, bottom=.7, wspace=.08)
    low = fig.add_gridspec(2, 2, left=.1, right=.985, top=.61, bottom=.075, hspace=.45, wspace=.28)
    curves = [fig.add_subplot(top[0, c]) for c in range(2)]
    handles = []
    for key in ALL_SLOTS:
        colour, marker, face, _ = look(key)
        line = dict(color=colour, **style(key), **({'zorder': 5} if key == 'BR2' else {}))
        for c in range(len(fg.NAMES)):
            curves[c].plot(fg.st.IOU_THRESHOLDS, models[key]['_curves'][c].mean(1), marker=marker, markersize=4,
                           markerfacecolor=face, markeredgecolor=colour, **line)
        handles.append(Line2D([], [], marker=marker, markersize=5, markerfacecolor=face, markeredgecolor=colour,
                              label=models[key]['label'], **line))
    for c, cls in enumerate(fg.NAMES):
        curves[c].set_title(f'{fg.CLASS_LABEL[cls]}: mask AP')
        curves[c].set_xlabel('IoU threshold')
        curves[c].set_ylim(0, 1)
        letter(curves[c], 'ab'[c], x=-.16 if c == 0 else -.05, y=1.03)
    curves[0].set_ylabel('Mask AP')
    curves[1].set_yticklabels([])
    axes = [fig.add_subplot(low[r, c]) for r in range(2) for c in range(2)]
    for ax, (metric, title, scale), tag in zip(axes, panels, 'cdef'):
        for key in reversed(ALL_SLOTS):                               # CystStarNet on top
            colour, marker, face, _ = look(key)
            line = style(key)
            if key in ADDED_LOOK:                                     # the labels of each third that the model also matched
                values = [added['models'][key][g][key][metric[len('median_'):]]['median'] * scale for g, _ in thirds]
            else:
                values = [morph['groups'][g]['models'][key][metric] * scale for g, _ in thirds]
            ax.plot(range(3), values, color=colour, marker=marker, markerfacecolor=face, markeredgecolor=colour,
                    markersize=6 if key == 'BR2' else 5, zorder=5 if key == 'BR2' else 3, **line)
        if metric == 'median_area_ratio':
            ax.axhline(1, color=fg.INK, lw=.8)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{name}\n(n = {morph['groups'][g]['n']})" for g, name in thirds] if tag in 'ef'
                           else [name for _, name in thirds])
        ax.set_xlim(-.3, 2.3)
        ax.set_title(title)
        letter(ax, tag, x=-.2, y=1.03)
    for ax in axes[2:]:
        ax.set_xlabel('Object size third')
    model_legend(fig, handles)
    fg.save(fig, out, 'Fig5_masks_and_size', None)


def fig_counts(stats, nano, out):
    """Fig 8: (a, b) predicted against manual counts of CystStarNet; (c, d) total number counted by each of the seven
    models against the number of labels and of labels plus confirmed objects."""
    models = {**stats['models'], **nano['models']}
    post = json.loads(Path('results_v4/ccn_test_posthoc/pool-1/posthoc_report.json').read_text(encoding='utf-8'))['answer_key']
    fig = plt.figure(figsize=(fg.WIDTH, 6.9))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=.45, left=.2, right=.97, top=.96, bottom=.14)
    top = outer[0].subgridspec(1, 2, wspace=.35)
    bottom = outer[1].subgridspec(1, 2, wspace=.1)
    told = {}
    for c, name in enumerate(fg.NAMES):
        rows = models['BR2']['_counts']
        x = np.array([r[0][c] for r in rows], float)
        y = np.array([r[1][c] for r in rows], float)
        a = models['BR2']['counts'][name]
        limit = max(x.max(), y.max()) * 1.08 + 1
        colour = look('BR2')[0]
        ax = fig.add_subplot(top[0, c])
        ax.plot([0, limit], [0, limit], ls='--', color=fg.MUTED, lw=.9)
        ax.plot([0, limit], [a['intercept'], a['intercept'] + a['slope'] * limit], color=colour, lw=1.3)
        ax.scatter(x, y, s=22, color=colour, edgecolor='white', linewidth=.4, zorder=3)
        ax.text(.05, .95, f"CCC = {a['ccc']:.2f}\nMAE = {a['mae']:.2f}", transform=ax.transAxes, va='top')
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_box_aspect(1)
        ax.set_title(f'{fg.CLASS_LABEL[name]}: CystStarNet')
        ax.set_xlabel(COUNT_WORDS['x'])
        ax.set_ylabel(COUNT_WORDS['y'])
        letter(ax, 'ab'[c], x=-.3, y=1.03)

        ax = fig.add_subplot(bottom[0, c])
        for row, key in enumerate(ALL_SLOTS):
            colour, marker, face, _ = look(key)
            total = sum(v for k, v in models[key]['confusion'].items() if k.endswith('->' + name))
            ax.plot(total, row, marker, color=face, markeredgecolor=colour, markersize=6)
            told.setdefault(key, {})[name] = {'total_counted': total}
        ax.axvline(post['reviewed'][name], color=fg.INK, lw=1.0)
        ax.axvline(post['reviewed_plus_confirmed'][name], color=fg.INK, lw=1.0, ls=(0, (3, 2)))
        row_labels(ax, models, ALL_SLOTS)
        if c:
            ax.set_yticklabels([])
        ax.margins(x=.12)
        ax.set_title(f'{fg.CLASS_LABEL[name]}: total in 50 images')
        ax.set_xlabel('Number counted')
        letter(ax, 'cd'[c], x=-.62 if c == 0 else -.06, y=1.03)
    fig.legend(handles=[Line2D([], [], color=fg.INK, lw=1.0, label=COUNT_WORDS['line']),
                        Line2D([], [], color=fg.INK, lw=1.0, ls=(0, (3, 2)), label=COUNT_WORDS['dashed'])],
               loc='lower center', bbox_to_anchor=(.58, .0), ncol=2, frameon=False)
    fg.save(fig, out, 'Fig8_count_agreement', None)
    return told


def fig_count_intervals(stats, nano, out, name='FigS3_count_ccc_mae'):
    """Supplement: CCC and MAE of the counts of all seven models with 95% bootstrap intervals."""
    models = {**stats['models'], **nano['models']}
    summary = count_summary(models, SLOTS)
    fig, axes = plt.subplots(2, 2, figsize=(fg.WIDTH, 5.2), gridspec_kw=dict(wspace=.08, hspace=.6, left=.2, right=.97, top=.93, bottom=.08))
    for c, cls in enumerate(fg.NAMES):
        for j, (metric, title) in enumerate((('ccc', 'CCC'), ('mae', 'MAE (count per image)'))):
            ax = axes[c, j]
            for y, key in enumerate(SLOTS):
                colour, marker, face, _ = look(key)
                point, lo, hi = summary[key][cls][metric]
                ax.plot([lo, hi], [y, y], color=colour, lw=1.2)
                ax.plot(point, y, marker, color=face, markeredgecolor=colour, markersize=5)
            row_labels(ax, models, SLOTS)
            if j:
                ax.set_yticklabels([])
            ax.set_title(f'{fg.CLASS_LABEL[cls]}: {title}')
    fg.save(fig, out, name, None)
    return {k: {n: {m: [round(float(v), 4) for v in vals] for m, vals in d.items()} for n, d in told.items()}
            for k, told in summary.items()}


def fig_errors(data, stats, nano, image_dir, out):
    """Fig 9: (a) outcome of every label and detections without a label, (b) recall by size third, all seven models;
    (c) error cases of CystStarNet."""
    models = {**stats['models'], **nano['models']}
    fig = plt.figure(figsize=(fg.WIDTH, 9.6))                       # not taller than a page at full width
    outer = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.35, 2.6], hspace=.85, left=.17, right=.985, top=.97, bottom=.055)
    grid = outer[0].subgridspec(1, 3, wspace=.12)
    told = {}
    for j, name in enumerate(fg.NAMES):
        ax = fig.add_subplot(grid[0, j])
        other = fg.NAMES[1 - j]
        for y, key in enumerate(SLOTS):
            conf = models[key]['confusion']
            parts = {'correct': conf.get(f'{name}->{name}', 0), 'other': conf.get(f'{name}->{other}', 0),
                     'missed': conf.get(f'{name}->missed', 0)}
            total = sum(parts.values())
            left = 0.
            for part, _, colour in OUTCOME:
                share = parts[part] / total
                ax.barh(y, share, left=left, color=colour, height=.72, edgecolor='white', linewidth=.6)
                if part == 'correct':
                    ax.text(left + share / 2, y, f'{parts[part]}', ha='center', va='center', color='white', fontsize=6.5)
                left += share
            told.setdefault(key, {})[name] = parts
        row_labels(ax, models, SLOTS)
        if j:
            ax.set_yticklabels([])
        ax.set_xlim(0, 1)
        ax.set_xticks([0, .5, 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_xlabel('Share of annotations')
        ax.set_title(f'{fg.CLASS_LABEL[name]} annotations\n(n = {total})')
        if j == 0:
            letter(ax, 'a', x=-.62, y=1.06)
    ax = fig.add_subplot(grid[0, 2])
    for y, key in enumerate(SLOTS):
        conf = models[key]['confusion']
        left = 0
        for c, name in enumerate(fg.NAMES):
            value = conf.get(f'background->{name}', 0)
            ax.barh(y, value, left=left, color=NO_LABEL[c], height=.72, edgecolor='white', linewidth=.6)
            left += value
        ax.text(left + 4, y, f'{left}', va='center')
        told[key]['without_label'] = left
    row_labels(ax, models, SLOTS)
    ax.set_yticklabels([])
    ax.set_xlim(0, 400)                                               # room for the totals
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel('Detections')
    ax.set_title('Without an\nannotation')
    ax.legend(handles=[Patch(color=colour, label=label) for _, label, colour in OUTCOME]
              + [Patch(color=NO_LABEL[c], label=f'Counted as {fg.CLASS_LABEL[n].lower()}') for c, n in enumerate(fg.NAMES)],
              loc='upper center', bbox_to_anchor=(-.75, -.36), ncol=5, frameon=False, handlelength=1.2, columnspacing=1.)

    grid = outer[1].subgridspec(1, 2, wspace=.08)
    thirds = ('Small', 'Middle', 'Large')
    width = .8 / len(SLOTS)
    handles = []
    for c, name in enumerate(fg.NAMES):
        ax = fig.add_subplot(grid[0, c])
        sizes = np.array([r['size_px'] for r in models['BR2']['_labels'] if r['cls'] == c])
        edges = np.quantile(sizes, [1 / 3, 2 / 3])
        for k, key in enumerate(SLOTS):
            rows = [r for r in models[key]['_labels'] if r['cls'] == c]
            size = np.array([r['size_px'] for r in rows])
            found = np.array([r['found_right_class'] for r in rows])
            third = np.digitize(size, edges)
            colour, _, _, _ = look(key)
            rate, low, high = [], [], []
            for t in range(3):
                hit, n = int(found[third == t].sum()), int((third == t).sum())
                lo, hi = fg.st.wilson(hit, n)
                rate.append(hit / n)
                low.append(hit / n - lo)
                high.append(hi - hit / n)
            x = np.arange(3) + (k - (len(SLOTS) - 1) / 2) * width
            hatch = '////' if key in NANO_BASE else ADDED_HATCH.get(key) if key in ADDED_LOOK else None
            bar = ax.bar(x, rate, width * .92, color='white' if hatch else colour, edgecolor=colour,
                         hatch=hatch, linewidth=.8, label=models[key]['label'],
                         yerr=[low, high], error_kw=dict(ecolor=fg.INK, elinewidth=.7, capsize=1.5))
            if c == 0:
                handles.append(bar)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f'{label}\n(n = {int((np.digitize(sizes, edges) == t).sum())})' for t, label in enumerate(thirds)])
        ax.set_ylim(0, 1.05)
        ax.set_title(fg.CLASS_LABEL[name])
        ax.set_xlabel('Object size third')
        if c == 0:
            ax.set_ylabel('Recall')
            letter(ax, 'b', x=-.25, y=1.06)
        else:
            ax.set_yticklabels([])
    fig.legend(handles=handles, loc='upper center', ncol=5 if len(handles) > 8 else 4, frameon=False,
               columnspacing=1.0, handlelength=1.8, bbox_to_anchor=(.55, outer[1].get_position(fig).y0 - .075))

    cells = outer[2].subgridspec(3, 6, wspace=.06, hspace=1.05)
    axes = np.array([[fig.add_subplot(cells[r, c]) for c in range(6)] for r in range(3)])
    groups = fg.failure_groups(data['BR2'])
    error_tiles(axes, groups, image_dir, titles={
        'swapped': 'CystStarNet: class differs from the annotation (highest scores)',
        'extra': 'CystStarNet: counted where there is no annotation (highest scores)',
        'missed': 'CystStarNet: annotated but not detected (largest first)'})
    letter(axes[0, 0], 'c', x=-.25, y=1.1)
    bodies, handler_map = class_keys()
    fig.legend(handles=bodies + [Line2D([], [], color=MISS, lw=1.9, ls=(0, (2.2, 1.4)), label='Annotation not detected')],
               loc='lower center', bbox_to_anchor=(.5, .0), ncol=3, handler_map=handler_map, handlelength=1.9,
               columnspacing=1.2, frameon=False)
    fg.save(fig, SET6 / 'supplement', 'FigS3_errors', None)              # Fig. S3 of the six-figure set (2026-12-02)
    return {'outcomes': told, 'cases_of_CystStarNet': {k: len(v) for k, v in groups.items()}}


def fig_differences(readings, out):
    """Fig 7: CystStarNet minus each model. (a) mAP50 against the test labels, (b) mAP50 after the objects confirmed by
    the annotator were added to the labels (post hoc), (c) mAP50-95, (d) class-agnostic mAP50-95."""
    post = json.loads(Path('results_v4/ccn_test_posthoc/pool-1/posthoc_report.json').read_text(encoding='utf-8'))
    extra = json.loads(NANO_EXTRA.read_text(encoding='utf-8'))['labels_plus_confirmed_test']
    import ccn_baseline_score as bs
    later = json.loads(ADDED_EXTRA.read_text(encoding='utf-8'))['labels_plus_confirmed_test']
    pairs = {**post['reviewed_plus_confirmed']['paired_photo_bootstrap'], **extra['paired_photo_bootstrap'],
             **later['paired_photo_bootstrap']}
    config = {'Y8': 'yolov8s_full1280', 'Y11': 'yolo11s_full1280', 'Y26': 'yolo26s_full1280',
              **{key: name for key, _, name in NANO_MODELS}, **{key: name for key, _, name in bs.ADDED}}
    nano = [r for r in readings[0][1]['comparisons']
            if (r.get('b') in NANO_BASE or r.get('b') in ADDED_LOOK) and r['metric'] == 'mAP50']
    assert [r['b'] for r in nano] == list(NANO_BASE) + list(ADDED_LOOK)
    rows = [(b, label) for _, b, label in ff.PAIRS[:3]] + [(r['b'], r['comparison']) for r in nano] + [(None, ff.PAIRS[3][2])]
    labels = [label for _, label in rows]
    marks = (('o', fg.INK, fg.INK, -.15), ('^', 'white', fg.INK, .15))
    panels = [('mAP50', 'Mask mAP50'), ('confirmed', 'Mask mAP50,\nsupplemented annotations'),
              ('mAP50_95', 'Mask mAP50–95'), ('agnostic_mAP50_95', 'Class-agnostic\nmask mAP50–95')]
    fig, axes = plt.subplots(2, 2, figsize=(fg.WIDTH, 6.5), sharey=True)   # 5.6 with seven rows (until 2026-12-13)
    for ax, (metric, title), tag in zip(axes.ravel(), panels, 'abcd'):
        ax.axvline(0, color=fg.INK, lw=.8, ls=(0, (4, 3)))
        if metric == 'confirmed':
            for y, (b, _) in enumerate(rows):
                if b is None:
                    continue
                row = pairs[f"BR2_full_refined - {config[b]}"]['mAP50']
                ax.plot(row['ci95'], [y, y], color=fg.INK, lw=1.1)
                ax.plot(row['difference'], y, 'o', color=fg.INK, markersize=4.5)
        else:
            for y, label in enumerate(labels):
                found = [next((r for r in stats['comparisons'] if r['comparison'] == label and r['metric'] == metric), None)
                         for _, stats, _ in readings]
                for row, (marker, face, edge, dy) in zip(found, marks):
                    if row is None:
                        continue
                    dy = dy if all(found) else 0.                    # a single reading sits on its row
                    ax.plot(row['ci95'], [y + dy, y + dy], color=edge, lw=1.1)
                    ax.plot(row['difference'], y + dy, marker, color=face, markeredgecolor=edge, markeredgewidth=.9, markersize=4.5)
        ax.set_title(title)
        ax.set_xlabel('Difference in score')
        letter(ax, tag, x=-.1 if tag in 'bd' else -.95, y=1.04)
    for ax in axes[:, 0]:
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([label.replace('Boundary refiner: refined − coarse', 'Refined − coarse masks')
                            for label in labels])
    axes[0, 0].set_ylim(len(labels) - .5, -.5)
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=fg.INK, marker='o', lw=1.1, markersize=4.5, label=readings[0][2].replace('\n', ' ')),
                        Line2D([], [], color=fg.INK, marker='^', markerfacecolor='white', markeredgewidth=.9, lw=1.1,
                               markersize=4.5, label='Size-corrected masks')],
               loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2)
    fg.save(fig, out, 'Fig5_paired_differences', None)


def fig_outline(out):
    """Fig 8: agreement of the unadjusted masks with the manual outlines by size third (labels matched by all models):
    area ratio, area error, long- and short-axis errors. Values of tools/ccn_test_morphometry.py --with-nano."""
    morph = json.loads(Path('results_v4/ccn_test_morphometry/test_morphometry_with_nano.json').read_text(encoding='utf-8'))
    thirds = (('small_third', 'Small'), ('middle_third', 'Middle'), ('large_third', 'Large'))
    panels = (('median_area_ratio', 'Predicted / annotated area', 1.), ('median_abs_area_err', 'Area error (%)', 100.),
              ('median_abs_long_err_px', 'Major-axis error (pixels)', 1.), ('median_abs_short_err_px', 'Minor-axis error (pixels)', 1.))
    labels = {**{k: label for k, label, _ in ff.DRAWN}, **{k: label for k, label, _ in NANO_MODELS}}
    fig, axes = plt.subplots(2, 2, figsize=(fg.WIDTH, 5.6),             # 6.8 until 2026-12-01 (page count)
                             gridspec_kw=dict(hspace=.45, wspace=.28, left=.1, right=.985, top=.83, bottom=.125))
    handles, told = [], {}
    for ax, (metric, title, scale), tag in zip(axes.ravel(), panels, 'abcd'):
        for key in reversed(SLOTS):                                   # CystStarNet on top
            colour, marker, face, _ = look(key)
            line = (dict(lw=1.0, ls=(0, (3, 1.5))) if key in NANO_BASE else dict(lw=2.4) if key == 'BR2' else dict(lw=1.3))
            values = [morph['groups'][g]['models'][key][metric] * scale for g, _ in thirds]
            ax.plot(range(3), values, color=colour, marker=marker, markerfacecolor=face, markeredgecolor=colour,
                    markersize=6 if key == 'BR2' else 5, zorder=5 if key == 'BR2' else 3, **line)
            told.setdefault(metric, {})[key] = [round(float(v), 3) for v in values]
        if metric == 'median_area_ratio':
            ax.axhline(1, color=fg.INK, lw=.8)
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{name}\n(n = {morph['groups'][g]['n']})" for g, name in thirds] if tag in 'cd'
                           else [name for _, name in thirds])
        ax.set_xlim(-.3, 2.3)
        ax.set_title(title)
        letter(ax, tag, x=-.2, y=1.03)
    for ax in axes[1]:
        ax.set_xlabel('Object size third')
    for key in SLOTS:
        colour, marker, face, _ = look(key)
        line = (dict(lw=1.0, ls=(0, (3, 1.5))) if key in NANO_BASE else dict(lw=2.4) if key == 'BR2' else dict(lw=1.3))
        handles.append(Line2D([], [], color=colour, marker=marker, markerfacecolor=face, markeredgecolor=colour,
                              markersize=5, label=labels[key], **line))
    model_legend(fig, handles)
    fg.save(fig, out, 'Fig7_outline_agreement', None)
    return {'labels_matched_by_all_models': morph['n_common_labels'], 'medians_small_middle_large': told}


# ---------------------------------------------------------------- Fig 4: manual labels against CystStarNet

EX_SIZE, EX_STEP, EX_MARGIN = (800, 600), 32, 40
EX_KINDS = ('correct', 'swapped', 'extra', 'missed')
BODY = {0: '#8a5a2b', 1: '#f2e6a6'}                                 # schematic body colours of the legend: cyst, white female
MISS, CROSS = '#e11e1e', '#e11e1e'


def halo(width):
    from matplotlib import patheffects as pe
    return [pe.Stroke(linewidth=width, foreground='white'), pe.Normal()]


def framed(ax, polygons, colour, shift=(0, 0), **line):
    """Outline of Fig. 3: the colour over a white halo, so that it is seen on dark and on light ground."""
    for poly in polygons:
        p = np.asarray(poly, float) - shift
        ax.plot(np.r_[p[:, 0], p[:1, 0]], np.r_[p[:, 1], p[:1, 1]], color=colour, solid_joinstyle='round',
                **{'lw': 1.7, 'path_effects': halo(3.1), **line})


def class_keys():
    """(handles, handler map) of the legend keys of Fig. 3: a body in its colour with the outline of its class."""
    from matplotlib.legend_handler import HandlerPatch
    from matplotlib.patches import Ellipse

    class Body(HandlerPatch):
        def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
            shape = Ellipse((xd + width / 2, yd + height / 2), width * .62, height * 1.55, angle=0,
                            facecolor=orig.get_facecolor(), edgecolor=orig.get_edgecolor(), lw=orig.get_linewidth())
            shape.set_transform(trans)
            return [shape]

    return ([Patch(facecolor=BODY[0], edgecolor=fg.CLASS_HEX[0], lw=1.7, label='Cyst (brown): purple outline'),
             Patch(facecolor=BODY[1], edgecolor=fg.CLASS_HEX[1], lw=1.7, label='White female (white to yellow): blue outline')],
            {Patch: Body()})


def error_tiles(axes, groups, image_dir, titles):
    """Rows of crops of the error figure, drawn like Fig. 3: a detection in the colour of its class over a white halo,
    an annotation that was not detected as a red dashed outline. The cases and the windows are those of
    ``ccn_figures.failure_rows`` (highest scores or largest areas; window of 1.6 times the object, kept on the image)."""
    cache = {}
    for r, outcome in enumerate(groups):
        chosen = sorted(groups[outcome], key=lambda item: -item[0])[:axes.shape[1]]
        for c, ax in enumerate(axes[r]):
            bare(ax)
            if c >= len(chosen):
                continue
            _, photo, row = chosen[c]
            if photo['file'] not in cache:
                cache = {photo['file']: cg._read_rgb(Path(image_dir) / photo['file'])}
            rgb = cache[photo['file']]
            polygons = fg.det_polygons(row)
            stacked = np.concatenate(polygons)
            (x, y), (w, h) = stacked.min(0), stacked.max(0) - stacked.min(0)
            span = max(int(round(max(w, h) * 1.6 + 16)), 1)
            height, width = rgb.shape[:2]
            x0 = min(max(int(round(x + w / 2 - span / 2)), 0), max(width - span, 0))
            y0 = min(max(int(round(y + h / 2 - span / 2)), 0), max(height - span, 0))
            ax.imshow(rgb[y0:y0 + span, x0:x0 + span])
            if outcome == 'missed':
                framed(ax, polygons, MISS, (x0, y0), lw=1.5, ls=(0, (2.2, 1.4)), path_effects=halo(2.9))
                text = f"{fg.GT_TAG} {cg.SHORT[row['cls']]}"
            else:
                framed(ax, polygons, fg.CLASS_HEX[int(row['cls'])], (x0, y0), lw=1.4, path_effects=halo(2.6))
                text = f"{cg.SHORT[row['cls']]} {row['score']:.2f}"
                if outcome == 'swapped':
                    text += f"\n({fg.GT_TAG} {cg.SHORT[row['label_cls']]})"
            ax.set_xlim(-.5, span - .5)
            ax.set_ylim(span - .5, -.5)
            ax.set_xlabel(text, fontsize=5.8, labelpad=1.5)
        axes[r, 0].set_title(titles[outcome], loc="left", fontsize=7)


def example_outcomes(im, thresholds):
    """Counted detections of one photo as (kind, detection), and the indices of the labels not detected. Kinds:
    correct, swapped (class differs from the label) and extra (no matching label)."""
    rows, missed = cg.match(cg.counted(im['dets'], thresholds), im['gt'], im['height'], im['width'])
    return [(r['outcome'], r) for r in rows], missed


COUNT_WORDS = {'x': 'Manual count per image', 'y': 'Predicted count', 'line': 'Annotated objects',
               'dashed': 'Annotated + confirmed by the annotator'}   # ground-truth wording in ccn_default_figures
EXAMPLE_GT_TITLE = 'Manual annotations'                   # 'Ground truth' in the default-setting manuscript


def fig_examples(data, image_dir, out, key='BR2', name='Fig4_labels_and_detections'):
    """Manual labels (left) and CystStarNet detections (right) in two test windows. Windows by rule: in every photo the
    window with the most labels of its rarer class (so that cysts and white females are both shown), then the most
    kinds of outcome (correct, class differs, no matching label, label not detected), then the most objects; the two
    photos with the best windows are drawn. Until 2026-12-01 the detections on no label that the
    annotator had confirmed as cysts were marked; a reader cannot verify them in the image, so they are not marked."""
    images, thresholds = data[key]['images'], data[key]['thresholds']
    outcomes = [example_outcomes(im, thresholds) for im in images]
    assert {kind for rows, _ in outcomes for kind, _ in rows} <= set(EX_KINDS), 'unknown outcome'

    best = []
    for index, (im, (rows, missed)) in enumerate(zip(images, outcomes)):
        points = [(kind, np.mean(np.concatenate(fg.det_polygons(r)), 0)) for kind, r in rows]
        points += [('missed', np.asarray(im['gt'][g][1], float).mean(0)) for g in missed]
        top = None
        labels = [(int(cls), np.asarray(poly, float).mean(0)) for cls, poly in im['gt']]
        for x0 in range(0, im['width'] - EX_SIZE[0] + 1, EX_STEP):
            for y0 in range(0, im['height'] - EX_SIZE[1] + 1, EX_STEP):
                inside = [k for k, (x, y) in points if x0 + EX_MARGIN <= x < x0 + EX_SIZE[0] - EX_MARGIN
                          and y0 + EX_MARGIN <= y < y0 + EX_SIZE[1] - EX_MARGIN]
                classes = [c for c, (x, y) in labels if x0 + EX_MARGIN <= x < x0 + EX_SIZE[0] - EX_MARGIN
                           and y0 + EX_MARGIN <= y < y0 + EX_SIZE[1] - EX_MARGIN]
                score = (min(classes.count(0), classes.count(1)), len(set(inside)), len(inside))
                if top is None or score > top[0]:
                    top = (score, (x0, y0, x0 + EX_SIZE[0], y0 + EX_SIZE[1]),
                           {**{k: inside.count(k) for k in EX_KINDS}, 'cyst_labels': classes.count(0),
                            'white_female_labels': classes.count(1)})
        best.append((top[0], index, top[1], top[2]))
    chosen = sorted(best, key=lambda b: ([-v for v in b[0]], b[1]))[:2]

    def draw(ax, polygons, colour, shift, **line):
        for poly in polygons:
            p = np.asarray(poly, float) - shift
            ax.plot(np.r_[p[:, 0], p[:1, 0]], np.r_[p[:, 1], p[:1, 1]], color=colour, solid_joinstyle='round',
                    **{'lw': 1.7, 'path_effects': halo(3.1), **line})

    fig, axes = plt.subplots(len(chosen), 2, figsize=(fg.WIDTH, 2.72 * len(chosen) + 1.25))
    seen = set()
    for r, (_, index, window, _) in enumerate(chosen):
        im, (rows, missed) = images[index], outcomes[index]
        rgb = cg._read_rgb(Path(image_dir) / im['file'])
        x0, y0, x1, y1 = window
        shift = np.array([x0, y0], float)
        for ax in axes[r]:
            ax.imshow(rgb[y0:y1, x0:x1])
            bare(ax)
        for cls, poly in im['gt']:
            draw(axes[r, 0], [poly], fg.CLASS_HEX[int(cls)], shift)
        ax = axes[r, 1]
        for g in missed:
            draw(ax, [im['gt'][g][1]], MISS, shift, lw=1.9, ls=(0, (2.2, 1.4)), path_effects=halo(3.6))
            if x0 <= np.asarray(im['gt'][g][1], float)[:, 0].mean() < x1 and y0 <= np.asarray(im['gt'][g][1], float)[:, 1].mean() < y1:
                seen.add('missed')
        drawn = [np.concatenate(fg.det_polygons(row)) - shift for _, row in rows]
        for number, (kind, row) in enumerate(rows):
            polygons = fg.det_polygons(row)
            draw(ax, polygons, fg.CLASS_HEX[int(row['cls'])], shift)
            if kind == 'correct':
                continue
            p = drawn[number]
            cx, cy = p.mean(0)
            if not (0 <= cx < x1 - x0 and 0 <= cy < y1 - y0):
                continue
            seen.add('unconfirmed')                                  # no matching label, or a label of the other class
            ax.plot(cx, cy, marker='$?$', color=CROSS, markersize=8.5, markeredgewidth=.9, path_effects=halo(3.4), zorder=6)
        for ax in axes[r]:
            ax.set_xlim(0, x1 - x0)
            ax.set_ylim(y1 - y0, 0)
        axes[r, 0].set_ylabel(f'Image {"AB"[r]}', fontsize=7.5)
    axes[0, 0].set_title(EXAMPLE_GT_TITLE, fontsize=8)
    axes[0, 1].set_title(data[key]['label'], fontsize=8)

    bodies, handler_map = class_keys()
    marks = {'missed': Line2D([], [], color=MISS, lw=1.9, ls=(0, (2.2, 1.4)), label='Annotation not detected'),
             'unconfirmed': Line2D([], [], color=CROSS, marker='$?$', lw=0, markersize=9, markeredgewidth=.9)}
    names = {'missed': 'Annotation not detected',
             'unconfirmed': 'Detection with no matching annotation or with the other class'}
    keys = [k for k in ('unconfirmed', 'missed') if k in seen]                             # only what is drawn
    handles = bodies + [marks[k] for k in keys]
    labels = [b.get_label() for b in bodies] + [names[k] for k in keys]
    bottom = 1.25 / (2.72 * len(chosen) + 1.25)
    fig.legend(handles=handles, labels=labels, loc='upper center', ncol=2, bbox_to_anchor=(.515, bottom - .012),
               handler_map=handler_map,
               handlelength=1.9, columnspacing=1.6, labelspacing=.55)
    fig.subplots_adjust(wspace=.03, hspace=.04, left=.05, right=.995, top=.95, bottom=bottom)
    fg.save(fig, out, name, None)
    return {'rule': 'per photo the %dx%d window (step %d) with the most labels of its rarer class, then the most kinds of '
                    'outcome, then the most objects; the two photos with the best windows' % (*EX_SIZE, EX_STEP),
            'marks_drawn': sorted(seen),
            'windows': [{'photo': images[i]['file'], 'window': list(w), 'outcomes_inside': n} for _, i, w, n in chosen]}


SET6 = Path('paper/figures_v9')          # six-figure set (2026-12-02): --only 11 (Fig. 1), 12 (Fig. S1), 13 (Fig. 5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=None, help='base_best.pt of the adopted model (Fig 3, first run only)')
    parser.add_argument('--out', type=Path, default=FINAL / 'main')
    parser.add_argument('--only', nargs='*', type=int, default=None, help='figure numbers to draw (default: all)')
    args = parser.parse_args(argv)
    wanted = set(args.only or range(1, 11))
    fg.style()
    fg.enlarge_fonts()
    fg.GT_TAG = 'annotated'
    plt.rcParams['savefig.dpi'] = 400                                 # 7.2 in: 2,880 px, above 2,244 px for photographs
    fg.COLOUR.update(zip(KEYS, fg.ROUND_COLOURS))
    fg.MARKER.update(zip(KEYS, fg.ROUND_MARKERS))
    args.out.mkdir(parents=True, exist_ok=True)
    for folder in ('main', 'supplement'):
        (SET6 / folder).mkdir(parents=True, exist_ok=True)
    sources_path = args.out / 'figure_sources.json'
    sources = json.loads(sources_path.read_text(encoding='utf-8')) if sources_path.is_file() else {}
    test_report = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']
    if wanted & {1, 3, 11}:
        thresholds = json.loads((args.bundle / 'reports' / 'final_valid.json').read_text(encoding='utf-8'))['count_thresholds']
        valid = fg.load_models(ff.entries(args.bundle, 'valid', 'as_predicted', [ff.DRAWN[0], ff.EXTRA[0]], thresholds), args.data, 'valid')
        image_dir = cs.MultiClassCystDataset(args.data, 'valid').image_dir
        if 1 in wanted:
            sources['Fig1_workflow'] = fig_workflow(args.data, valid, image_dir, args.out)
        if 11 in wanted:
            fig_workflow(args.data, valid, image_dir, SET6 / 'main', dataset=True)
        if 3 in wanted:
            sources['Fig3_architecture'] = fig_architecture(valid, image_dir, thresholds, args.checkpoint,
                                                            test_report['weights_sha256']['BR2'], args.out)
    if 2 in wanted:
        sources['Fig2_dataset'] = fig_dataset(args.data, args.out)
    if 12 in wanted:
        fig_dataset_examples(args.data, SET6 / 'supplement')
    # numbers of --only since 2026-11-25: 5 paired differences, 6 AP against IoU (+ Fig. S6), 7 outline agreement,
    # 8 counts, 9 metrics with intervals (Fig. S2), 10 errors (Fig. S4)
    if 7 in wanted:
        sources['Fig7_outline_agreement'] = fig_outline(args.out)
    if wanted & {4, 5, 6, 8, 9, 10, 13}:
        readings = []
        for way, folder, title in READINGS:
            data, stats = round_stats(args.bundle, args.data, way, folder, test_report['count_thresholds'])
            readings.append((data, stats, title))
        data, stats, _ = readings[0]
        image_dir = cs.MultiClassCystDataset(args.data, 'test').image_dir
        if 4 in wanted:
            sources.pop('Fig4_qualitative_comparison', None)         # until 2026-12-01: whole image, labels, two models
            sources['Fig4_labels_and_detections'] = fig_examples(data, image_dir, args.out)
        nano = nano_statistics(args.data)[1] if wanted & {6, 8, 10, 13} else None
        if wanted & {8, 13}:                                         # with the two added models
            everyone = {'models': {**nano['models'], **added_statistics(args.data)[1]['models']}}
        if 6 in wanted:
            fig_curves(stats, nano, args.out)
        if 13 in wanted:
            fig_masks(stats, everyone, SET6 / 'main')
        if 8 in wanted:
            sources['Fig8_count_agreement'] = fig_counts(stats, everyone, args.out)
        if 10 in wanted:
            sources['FigS4_errors'] = fig_errors(data, stats, nano, image_dir, args.out)
        if wanted & {5, 9}:                                          # these two add the nano models to ``stats``
            add_nano(stats)
            add_nano_corrected(readings[1][1])
            if 5 in wanted:
                add_added(readings)
            if 9 in wanted:
                fig_metrics(readings, args.out)
            if 5 in wanted:
                fig_differences(readings, args.out)
    sources_path.write_text(json.dumps(sources, indent=1, default=float) + '\n', encoding='utf-8')
    print('figures:', sorted(p.name for p in args.out.glob('*.png')))


if __name__ == '__main__':
    main()
