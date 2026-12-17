"""Draft manuscript figures and their statistics for the CCN 2-class comparison.

Inputs are saved per-photo predictions (``ccn_gallery.save_predictions`` files, valid split) of each model and the
reports that fixed each model's per-class count thresholds on valid. Every figure is written as PNG (300 dpi) and PDF
into ``--out`` together with ``statistics.json``, which holds every number shown. The valid split was also used to
pick epochs, rules and thresholds, so these numbers are optimistic drafts; the final round regenerates the same
figures once on test (after the label fixes) with ``--final``.

    python -m cyststar_v4.ccn_figures --data ../CCN-4-full --out paper/figures_draft_valid
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                                # noqa: E402
from matplotlib.patches import Patch, Rectangle                    # noqa: E402

from . import ccn_gallery as cg                                    # noqa: E402
from . import ccn_star as cs                                       # noqa: E402
from . import ccn_stats as st                                      # noqa: E402
from . import tiling as tl                                         # noqa: E402

NAMES = cs.CLASS_NAMES
CLASS_LABEL = {'CCN': 'Cyst', 'FEMALE-CCN': 'White female'}
STAR = 'results_v4/ccn_star_gallery/predictions'
YOLO = 'results_v4/ccn_yolo_agnostic/predictions'
# key, label, predictions, (report, configuration). Order fixes colour and marker (validated palette, light mode).
MODELS = [('B', 'CystStarNet (2-class)', f'{STAR}/B_full_refined.json.gz', ('star', 'B_full_refined')),
          ('Y', 'YOLOv8s-seg 1280', f'{YOLO}/YOLOv8s_full1280.json.gz', ('yolo', 'full1280')),
          ('A', 'CystStarNet (1-class + colour)', f'{STAR}/A_full_refined_dual.json.gz', ('star', 'A_full_refined_dual')),
          ('T', 'YOLOv8s-seg tiled 1024', f'{YOLO}/YOLOv8s_tiles1024.json.gz', ('yolo', 'tiles1024'))]
ABLATION = [('Bc', 'CystStarNet (2-class), coarse masks', f'{STAR}/B_full_coarse.json.gz', ('star', 'B_full_coarse')),
            ('Ac', '1-class + colour, coarse masks', f'{STAR}/A_full_coarse_dual.json.gz', ('star', 'A_full_coarse_dual')),
            ('Ah', '1-class + colour, hard rule', f'{STAR}/A_full_refined_hard.json.gz', ('star', 'A_full_refined_hard'))]
# Colours of the four model families (the model of interest first). CCN_PALETTE picks one; 'mono' is the default
# (chosen by the user, 2026-11-23: CystStarNet in one accent colour, the YOLO models in black and greys).
PALETTES = {'okabe': ('#0072B2', '#D55E00', '#009E73', '#E69F00'),      # Okabe-Ito, colour-blind safe
            'mono': ('#C00000', '#000000', '#555555', '#999999'),       # one accent colour, the others in greys
            'classic': ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'),    # matplotlib default cycle
            'npg': ('#E64B35', '#3C5488', '#00A087', '#7E6148')}        # Nature Publishing Group palette (ggsci)
COLOUR = dict(zip('BYAT', PALETTES[__import__('os').environ.get('CCN_PALETTE', 'mono')]))
MARKER = {'B': 'o', 'Y': 's', 'A': '^', 'T': 'D'}
ROUND_COLOURS, ROUND_MARKERS = tuple(COLOUR.values()), tuple(MARKER.values())    # fixed order, any model set
# Class colours of the paper figures: ColorBrewer Set1 purple (cyst) and blue (white female), calmer than the
# magenta and bright blue of the review tools (ccn_gallery.CLASS_RGB), which stay as they are.
CLASS_RGB = {0: (152, 78, 163), 1: (55, 126, 184)}
CLASS_HEX = {0: '#984EA3', 1: '#377EB8'}
INK, MUTED, GRID = '#000000', '#444444', '#d9d9d9'
WIDTH = 7.2                                                         # inches, two-column figure


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'font.size': 7.5,
        'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        # plain journal look: closed black frame, outward ticks, no grid
        'axes.linewidth': .8, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK, 'ytick.color': INK, 'xtick.major.width': .8, 'ytick.major.width': .8,
        'axes.spines.top': True, 'axes.spines.right': True,
        'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': .5, 'axes.axisbelow': True,
        # 320 dpi: a full-width (7.2 in) figure is about 2,300 px, above the journal's 2,244 px for full page width
        'savefig.dpi': 320, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'figure.facecolor': 'white',
        'legend.frameon': False})


def enlarge_fonts(scale=1.45, minimum=10.):
    """Every font size requested afterwards (rcParams defaults and explicit ``fontsize``) is multiplied by ``scale``
    and raised to at least ``minimum`` pt, so that layouts are computed with the larger text. Used by the paper
    figure scripts; the figures are embedded at about 6.2 in, so 10 pt prints at about 8.6 pt."""
    from matplotlib.font_manager import FontProperties
    if getattr(FontProperties.set_size, '_enlarged', False):
        return
    original = FontProperties.set_size

    def set_size(self, size):
        original(self, size)
        self._size = max(self._size * scale, minimum)
    set_size._enlarged = True
    FontProperties.set_size = set_size


def save(fig, out, name, note):
    if note:                                          # above the figure, clear of legends and axis titles
        fig.text(.005, 1.0, note, ha='left', va='bottom', fontsize=5.5, color=MUTED)
    for ext in ('png', 'pdf'):
        fig.savefig(Path(out) / f'{name}.{ext}')
    plt.close(fig)


# ---------------------------------------------------------------- data and statistics

def load(workspace, entries, reports, data_root, split='valid'):
    """Saved predictions per model; labels are re-read from ``data_root`` so every model is scored on the same
    exact polygons (older prediction files stored them rounded to 0.1 px)."""
    resolved = []
    for key, label, path, (source, config) in entries:
        report = reports[source]
        thresholds = report['count_thresholds'][config] if source == 'star' else report[config]['count_thresholds']
        resolved.append((key, label, Path(workspace) / path, thresholds))
    return load_models(resolved, data_root, split)


def load_models(entries, data_root, split='valid'):
    """``load`` for (key, label, predictions path, per-class count thresholds) entries, without report files."""
    ds = cs.MultiClassCystDataset(data_root, split)
    labels = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    data = {}
    for key, label, path, thresholds in entries:
        payload, images = cg.load_predictions(Path(path))
        if payload.get('split', split) != split:
            raise ValueError(f'{path}: split {payload.get("split")} is not {split}')
        for im in images:
            im['gt'] = labels[im['file']]
        data[key] = {'label': label, 'config': payload['config'], 'thresholds': thresholds,
                     'images': sorted(images, key=lambda im: im['file'])}
    files = [im['file'] for im in next(iter(data.values()))['images']]
    for key, d in data.items():
        if [im['file'] for im in d['images']] != files:
            raise ValueError(f'{key}: photos differ from the other models')
    return data


def statistics(data, n_boot=2000, seed=0):
    n = len(next(iter(data.values()))['images'])
    terms = {k: st.per_image_terms(d['images'], len(NAMES)) for k, d in data.items()}
    agnostic_terms = {k: st.per_image_terms(tl.merge_classes(d['images']), 1) for k, d in data.items()}
    boot = st.bootstrap(terms, n, NAMES, n_boot, seed)
    boot_agnostic = st.bootstrap(agnostic_terms, n, ['object'], n_boot, seed)    # same seed: same resamples
    out = {'n_photos': n, 'n_boot': n_boot, 'seed': seed, 'models': {}}
    for k, d in data.items():
        point = st.summary(terms[k], range(n), NAMES)
        point['agnostic_mAP50'] = st.summary(agnostic_terms[k], range(n), ['object'])['mAP50']
        point['agnostic_mAP50_95'] = st.summary(agnostic_terms[k], range(n), ['object'])['mAP50_95']
        boot[k]['agnostic_mAP50'] = boot_agnostic[k]['mAP50']
        boot[k]['agnostic_mAP50_95'] = boot_agnostic[k]['mAP50_95']
        counts = st.photo_counts(d['images'], d['thresholds'], NAMES)
        agreement, errors = {}, {}
        for c, name in enumerate(NAMES):
            manual = [row[0][c] for row in counts]
            predicted = [row[1][c] for row in counts]
            agreement[name] = st.count_agreement(manual, predicted)
            errors[name] = list(np.abs(np.subtract(predicted, manual)))
        rows, confusion = st.label_outcomes(d['images'], d['thresholds'], NAMES)
        out['models'][k] = {'label': d['label'], 'config': d['config'], 'thresholds': d['thresholds'],
                            'point': point, 'ci95': {m: st.interval(v) for m, v in boot[k].items()},
                            'counts': agreement, 'abs_count_errors': errors,
                            'confusion': {f'{a}->{b}': v for (a, b), v in sorted(confusion.items())},
                            '_labels': rows, '_counts': counts, '_curves': [st.precision_curves(t, range(n))
                                                                            for t in terms[k]]}
    out['_boot'] = boot
    return out


def comparisons(stats, pairs, metrics=('mAP50_95', 'mAP50', 'agnostic_mAP50_95')):
    rows = []
    for a, b, label in pairs:
        if a not in stats['models'] or b not in stats['models']:
            continue
        for metric in metrics:
            res = st.paired_difference(stats['_boot'][a][metric], stats['_boot'][b][metric],
                                       stats['models'][a]['point'][metric], stats['models'][b]['point'][metric])
            rows.append({'comparison': label, 'a': a, 'b': b, 'metric': metric, **res})
        for name in NAMES:
            ea, eb = stats['models'][a]['abs_count_errors'][name], stats['models'][b]['abs_count_errors'][name]
            rows.append({'comparison': label, 'a': a, 'b': b, 'metric': f'abs_count_error_{name}',
                         'difference': float(np.mean(ea) - np.mean(eb)), **st.wilcoxon_abs_errors(ea, eb)})
    tests = [r for r in rows if 'p_value' in r]
    for row, adjusted in zip(tests, st.holm([r['p_value'] for r in tests])):    # one family: all count tests
        row['p_holm'] = adjusted
    return rows


# ---------------------------------------------------------------- drawing helpers

def det_polygons(det):
    return cg.outline(det['rle']) if 'rle' in det else [np.asarray(det['polygon'], float)]


def draw_panel(rgb, window, labels=None, rows=None, missed=None, gt=None):
    """Crop of ``rgb`` with label outlines (labels) or detection outlines plus outcome marks (rows/missed)."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = window
    canvas = Image.fromarray(rgb[y0:y1, x0:x1].copy())
    draw = ImageDraw.Draw(canvas)
    shift = np.array([x0, y0], float)

    def poly_line(points, colour, width=3):
        pts = [tuple(p) for p in (np.asarray(points, float) - shift)]
        if len(pts) >= 2:
            draw.line(pts + pts[:1], fill=colour, width=width)

    for cls, poly in labels or []:
        poly_line(poly, CLASS_RGB[int(cls)])
    for g in missed or []:
        pts = [tuple(p) for p in (np.asarray(gt[g][1], float) - shift)]
        cg._dashed(draw, pts, (0, 0, 0), 5, dash=9, gap=6)
        cg._dashed(draw, pts, (255, 255, 255), 3, dash=9, gap=6)
    marks = []
    for row in rows or []:
        for poly in det_polygons(row):
            poly_line(poly, CLASS_RGB[int(row['cls'])])
        if row['outcome'] in ('swapped', 'extra'):
            centre = np.mean(np.concatenate(det_polygons(row)), 0) - shift
            marks.append((centre, row['outcome']))
    for (cx, cy), outcome in marks:
        if outcome == 'extra':                                    # red cross: no label there
            draw.line([(cx - 9, cy - 9), (cx + 9, cy + 9)], fill=(225, 30, 30), width=5)
            draw.line([(cx - 9, cy + 9), (cx + 9, cy - 9)], fill=(225, 30, 30), width=5)
        else:                                                     # amber diamond: class differs from the label
            draw.polygon([(cx, cy - 11), (cx + 11, cy), (cx, cy + 11), (cx - 11, cy)], fill=(255, 190, 0),
                         outline=(0, 0, 0))
    return np.asarray(canvas)


def pick_windows(images, size=(760, 560), step=64, count=2):
    """Photos and windows with many labels, weighted towards cysts (the minority class)."""
    scored = []
    for index, im in enumerate(images):
        width, height = min(size[0], im['width']), min(size[1], im['height'])
        margin = min(40, width // 8, height // 8)
        centres = [(int(c), np.asarray(p, float).mean(0)) for c, p in im['gt'] if len(p) >= 3]
        best = (-1, None)
        for x0 in range(0, im['width'] - width + 1, step):
            for y0 in range(0, im['height'] - height + 1, step):
                inside = [c for c, (x, y) in centres
                          if x0 + margin <= x < x0 + width - margin and y0 + margin <= y < y0 + height - margin]
                score = len(inside) + 3 * sum(c == 0 for c in inside)
                if score > best[0]:
                    best = (score, (x0, y0, x0 + width, y0 + height))
        scored.append((best[0], index, best[1]))
    return [(index, window) for _, index, window in sorted(scored, reverse=True)[:count]]


# ---------------------------------------------------------------- figures

def fig_qualitative(data, image_dir, out, note, keys=('B', 'Y'), name='Fig_qualitative_comparison', row_names=None):
    images = data[keys[0]]['images']
    chosen = pick_windows(images)
    columns = ['Whole image', 'Manual labels'] + [data[k]['label'] for k in keys]
    fig, axes = plt.subplots(len(chosen), len(columns), figsize=(WIDTH, 1.36 * len(chosen) + .5))
    axes = np.atleast_2d(axes)
    for r, (index, window) in enumerate(chosen):
        im = images[index]
        rgb = cg._read_rgb(Path(image_dir) / im['file'])
        ax = axes[r, 0]
        ax.imshow(rgb)
        x0, y0, x1, y1 = window
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='#ffd400', linewidth=1.2))
        ax.set_ylabel(row_names[r] if row_names else Path(im['file']).stem, fontsize=6.5, color=MUTED)
        axes[r, 1].imshow(draw_panel(rgb, window, labels=im['gt']))
        for c, key in enumerate(keys, 2):
            photo = data[key]['images'][index]
            rows, missed = cg.match(cg.counted(photo['dets'], data[key]['thresholds']), photo['gt'],
                                    photo['height'], photo['width'])
            axes[r, c].imshow(draw_panel(rgb, window, rows=rows, missed=missed, gt=photo['gt']))
        for c in range(len(columns)):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].grid(False)
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
            if r == 0:
                axes[r, c].set_title(columns[c], fontsize=7.5)
    handles = [Line2D([], [], color=CLASS_HEX[0], lw=1.6, label='Cyst outline'),
               Line2D([], [], color=CLASS_HEX[1], lw=1.6, label='White-female outline'),
               Line2D([], [], color='#e11e1e', marker='x', lw=0, markersize=6, markeredgewidth=1.6,
                      label='Detection without a label'),
               Line2D([], [], color='#ffbe00', marker='D', lw=0, markersize=5, markeredgecolor=INK,
                      label='Class differs from the label'),
               Line2D([], [], color=MUTED, lw=1.2, ls='--', label='Label not detected')]
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(.5, .02))
    fig.subplots_adjust(wspace=.03, hspace=.06, bottom=.09)
    save(fig, out, name, note)
    return [{'photo': images[i]['file'], 'window': list(w)} for i, w in chosen]


METRIC_ROWS = [('mAP50', 'Mask mAP50'), ('mAP50_95', 'Mask mAP50–95'), ('CCN_AP50', 'Cyst mask AP50'),
               ('FEMALE-CCN_AP50', 'White-female mask AP50'), ('agnostic_mAP50_95', 'Class-agnostic mask mAP50–95')]


def metrics_panel(ax, stats, keys):
    """Point and 95% interval of every metric of ``METRIC_ROWS`` per model on ``ax``; returns the legend handles."""
    offsets = np.linspace(-.27, .27, len(keys))
    for row, (metric, _) in enumerate(METRIC_ROWS):
        for key, dy in zip(keys, offsets):
            model = stats['models'][key]
            value, (lo, hi) = model['point'][metric], model['ci95'][metric]
            y = row + dy
            ax.plot([lo, hi], [y, y], color=COLOUR[key], lw=1.2, solid_capstyle='butt')
            ax.plot(value, y, MARKER[key], color=COLOUR[key], markersize=4.5, markeredgecolor='white',
                    markeredgewidth=.5)
    ax.set_yticks(range(len(METRIC_ROWS)))
    ax.set_yticklabels([label for _, label in METRIC_ROWS])
    ax.invert_yaxis()
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('Score (point estimate and 95% image-bootstrap interval)')
    return [Line2D([], [], color=COLOUR[k], marker=MARKER[k], lw=1.2, markersize=4.5,
                   label=stats['models'][k]['label']) for k in keys]


def fig_metrics(stats, keys, out, note):
    fig, ax = plt.subplots(figsize=(WIDTH * .62, 2.7))
    ax.legend(handles=metrics_panel(ax, stats, keys), loc='lower center', bbox_to_anchor=(.42, 1.0), ncol=2)
    save(fig, out, 'Fig_metrics_bootstrap', note)


def pr_panels(axes, stats, keys):
    """Precision against recall at IoU 0.5, one panel per class."""
    for c, (name, ax) in enumerate(zip(NAMES, axes)):
        for key in keys:
            curve = stats['models'][key]['_curves'][c]
            if curve is None:
                continue
            precision = curve[0]
            last = np.nonzero(precision > 0)[0]
            end = last[-1] + 1 if len(last) else 0
            ax.plot(st.RECALL_POINTS[:end], precision[:end], color=COLOUR[key], lw=1.3,
                    label=f"{stats['models'][key]['label']} (AP50 {precision.mean():.3f})")
        ax.set_title(f'{CLASS_LABEL[name]} (IoU 0.5)')
        ax.set_xlabel('Recall')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc='lower left', fontsize=6)
    axes[0].set_ylabel('Precision')


def fig_pr(stats, keys, out, note):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH * .75, 2.5), sharey=True)
    pr_panels(axes, stats, keys)
    save(fig, out, 'Fig_precision_recall', note)


def ap_vs_iou_panels(axes, stats, keys, legend=True, **line):
    """Mask AP at each IoU threshold 0.50-0.95, one panel per class; ``line`` overrides the line style."""
    for c, (name, ax) in enumerate(zip(NAMES, axes)):
        for key in keys:
            curve = stats['models'][key]['_curves'][c]
            if curve is None:
                continue
            ax.plot(st.IOU_THRESHOLDS, curve.mean(1), **{'marker': MARKER[key], 'color': COLOUR[key], 'lw': 1.2,
                                                         'markersize': 3.5, 'label': stats['models'][key]['label'], **line})
        ax.set_title(CLASS_LABEL[name])
        ax.set_xlabel('IoU threshold')
        ax.set_ylim(0, 1)
    axes[0].set_ylabel('Mask AP')
    if legend:
        axes[0].legend(loc='lower left', fontsize=6)


def fig_ap_vs_iou(stats, keys, out, note):
    """Mask AP at each IoU threshold 0.50-0.95 per class: where the masks lose against the labels."""
    fig, axes = plt.subplots(1, len(NAMES), figsize=(WIDTH * .75, 2.4), sharey=True)
    ap_vs_iou_panels(axes, stats, keys)
    fig.tight_layout()
    save(fig, out, 'Fig_ap_vs_iou', note)


def fig_count_error_density(stats, keys, out, note):
    """Absolute count error per photo against the manual count (density), per class, with Spearman's rho."""
    from scipy import stats as sps
    fig, axes = plt.subplots(1, len(NAMES), figsize=(WIDTH, 3.6))
    for c, (name, ax) in enumerate(zip(NAMES, axes)):
        for j, key in enumerate(keys):
            rows = stats['models'][key]['_counts']
            manual = np.array([r[0][c] for r in rows], float)
            error = np.abs(np.array([r[1][c] for r in rows], float) - manual)
            rho = sps.spearmanr(manual, error)[0] if manual.std() > 0 and error.std() > 0 else float('nan')
            jitter = (j - (len(keys) - 1) / 2) * .18
            ax.scatter(manual + jitter, error, s=13, color=COLOUR[key], marker=MARKER[key], edgecolor='white',
                       linewidth=.4, label=f"{stats['models'][key]['label']} (ρ = {rho:.2f})", zorder=3)
        ax.set_title(CLASS_LABEL[name])
        ax.set_xlabel('Manual count per image')
        ax.set_ylim(-.5, ax.get_ylim()[1] * (1 + .3 * len(keys)))     # room above the points for the legend
        ax.legend(loc='upper left')
    axes[0].set_ylabel('|Predicted − manual| per image')
    fig.tight_layout()
    save(fig, out, 'Fig_count_error_vs_density', note)


def _stats_text(a):
    return f"CCC = {a['ccc']:.3f}\nMAE = {a['mae']:.2f}"


def fig_counts(stats, keys, out, note):
    fig, axes = plt.subplots(len(NAMES), len(keys), figsize=(WIDTH, (3.4 if len(keys) <= 3 else 2.75) * len(NAMES)))
    for c, name in enumerate(NAMES):
        top = max(max(max(r[0][c], r[1][c]) for r in stats['models'][k]['_counts']) for k in keys) * 1.08 + 1
        for j, key in enumerate(keys):
            ax = axes[c, j]
            rows = stats['models'][key]['_counts']
            x = np.array([r[0][c] for r in rows], float)
            y = np.array([r[1][c] for r in rows], float)
            a = stats['models'][key]['counts'][name]
            ax.plot([0, top], [0, top], ls='--', color=MUTED, lw=.8)
            ax.plot([0, top], [a['intercept'], a['intercept'] + a['slope'] * top], color=COLOUR[key], lw=1.1)
            ax.scatter(x, y, s=14, color=COLOUR[key], marker=MARKER[key], edgecolor='white', linewidth=.4, zorder=3)
            ax.text(.04, .96, _stats_text(a), transform=ax.transAxes, va='top', fontsize=6, color=INK, zorder=4,
                    bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 1.2})
            ax.set_xlim(0, top)
            ax.set_ylim(0, top)
            ax.set_aspect('equal')
            if c == 0:
                ax.set_title(stats['models'][key]['label'])
            if j == 0:
                ax.set_ylabel(f'{CLASS_LABEL[name]}\npredicted count')
            ax.set_xlabel('Manual count')
    fig.tight_layout()
    save(fig, out, 'Fig_count_agreement', note)


def fig_bland_altman(stats, keys, out, note):
    fig, axes = plt.subplots(len(NAMES), len(keys), figsize=(WIDTH, 2.9 * len(NAMES)), sharey='row')
    for c, name in enumerate(NAMES):
        for j, key in enumerate(keys):
            ax = axes[c, j]
            rows = stats['models'][key]['_counts']
            x = np.array([r[0][c] for r in rows], float)
            y = np.array([r[1][c] for r in rows], float)
            a = stats['models'][key]['counts'][name]
            ax.axhline(0, color=MUTED, lw=.6)
            ax.axhline(a['bias'], color=COLOUR[key], lw=1.1)
            for limit in a['loa95']:
                ax.axhline(limit, color=COLOUR[key], lw=.9, ls='--')
            ax.scatter((x + y) / 2, y - x, s=14, color=COLOUR[key], marker=MARKER[key], edgecolor='white',
                       linewidth=.4, zorder=3)
            ax.text(.98, .96, f"bias {a['bias']:+.2f}",
                    transform=ax.transAxes, ha='right', va='top', fontsize=6, zorder=4,
                    bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 1.2})
            if c == 0:
                ax.set_title(stats['models'][key]['label'])
            if j == 0:
                ax.set_ylabel(f'{CLASS_LABEL[name]}\npredicted − manual')
            ax.set_xlabel('Mean count')
        low, high = axes[c, 0].get_ylim()                 # room above the points for the bias text (shared row axis)
        axes[c, 0].set_ylim(low, high + .25 * (high - low))
    fig.tight_layout()
    save(fig, out, 'Fig_bland_altman', note)


def confusion_panel(ax, model, ylabel=True):
    """Outcome counts of one model: rows = manual label (or none there), columns = prediction (or not detected)."""
    from matplotlib.colors import LinearSegmentedColormap
    ramp = LinearSegmentedColormap.from_list('blue', ['#f4f8fd', '#2a78d6', '#0d3f80'])
    rows_lab, cols_lab = NAMES + ['background'], NAMES + ['missed']
    pretty = {'CCN': 'Cyst', 'FEMALE-CCN': 'Female', 'background': 'No label', 'missed': 'Missed'}
    confusion = model['confusion']
    matrix = np.array([[confusion.get(f'{r}->{c}', 0) for c in cols_lab] for r in rows_lab], float)
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    share[2, 2] = np.nan
    ax.imshow(share, cmap=ramp, vmin=0, vmax=1)
    for r in range(3):
        for c in range(3):
            if r == 2 and c == 2:
                continue
            ax.text(c, r, f'{int(matrix[r, c])}', ha='center', va='center', fontsize=6.5,
                    color='white' if share[r, c] > .55 else INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([pretty[c] for c in cols_lab], rotation=0, fontsize=6)
    ax.set_yticks(range(3))
    ax.set_yticklabels([pretty[r] for r in rows_lab], fontsize=6)
    ax.set_xlabel('Prediction', fontsize=6.5)
    if ylabel:
        ax.set_ylabel('Manual label', fontsize=6.5)
    ax.set_title(model['label'], fontsize=7)
    ax.grid(False)


def size_recall_panels(axes, stats, keys, size_bins=6):
    """Share of the labels found with the right class against object size, one panel per class (Wilson bands)."""
    for c, name in enumerate(NAMES):
        ax = axes[c]
        sizes = np.array([r['size_px'] for r in stats['models'][keys[0]]['_labels'] if r['cls'] == c])
        edges = np.unique(np.quantile(sizes, np.linspace(0, 1, size_bins + 1)))
        for key in keys:
            rows = [r for r in stats['models'][key]['_labels'] if r['cls'] == c]
            size = np.array([r['size_px'] for r in rows])
            found = np.array([r['found_right_class'] for r in rows])
            centres, rate, lo, hi = [], [], [], []
            for a, b in zip(edges[:-1], edges[1:]):
                inside = (size >= a) & ((size < b) if b < edges[-1] else (size <= b))
                k, n = int(found[inside].sum()), int(inside.sum())
                if n == 0:
                    continue
                centres.append(np.median(size[inside]))
                rate.append(k / n)
                l, h = st.wilson(k, n)
                lo.append(l)
                hi.append(h)
            ax.fill_between(centres, lo, hi, color=COLOUR[key], alpha=.12, lw=0)
            ax.plot(centres, rate, marker=MARKER[key], color=COLOUR[key], lw=1.2, markersize=3.5,
                    label=stats['models'][key]['label'])
        ax.set_title(CLASS_LABEL[name])
        ax.set_xlabel('Object size, √area (px)')
        ax.set_ylim(0, 1.02)
        if c == 0:
            ax.set_ylabel('Recall')
            ax.legend(loc='lower right', fontsize=5.8)


def fig_errors(stats, keys, out, note, size_bins=6):
    shown = keys[:4]                                              # one matrix per drawn model
    fig = plt.figure(figsize=(WIDTH, 4.6))
    grid = fig.add_gridspec(2, 12, height_ratios=[1, 1.05], hspace=.55, wspace=1.8 if len(shown) < 4 else 3.2)
    span = 12 // len(shown)
    for j, key in enumerate(shown):
        confusion_panel(fig.add_subplot(grid[0, span * j:span * (j + 1)]), stats['models'][key], ylabel=j == 0)
    size_recall_panels([fig.add_subplot(grid[1, 6 * c:6 * c + 6]) for c in range(len(NAMES))], stats, keys, size_bins)
    save(fig, out, 'Fig_errors_confusion_size', note)


COMPARISONS = [('B', 'Y', 'CystStarNet (2-class) − YOLOv8s-seg 1280'),
               ('B', 'T', 'CystStarNet (2-class) − YOLOv8s-seg tiled'),
               ('B', 'A', 'CystStarNet 2-class − 1-class + colour'),
               ('B', 'Bc', 'Boundary refiner: refined − coarse (2-class)'),
               ('A', 'Ac', 'Boundary refiner: refined − coarse (1-class + colour)'),
               ('A', 'Ah', 'Colour rule: dual − hard (1-class + colour)')]


def fig_forest(rows, out, note, equivalence=.01, order=None):
    metrics = [('mAP50_95', 'Mask mAP50–95'), ('mAP50', 'Mask mAP50'), ('agnostic_mAP50_95', 'Class-agnostic mAP50–95')]
    labels = [label for label in (order or [label for _, _, label in COMPARISONS])
              if any(r['comparison'] == label for r in rows)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(WIDTH, .34 * len(labels) + 1.0), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        if equivalence:
            ax.axvspan(-equivalence, equivalence, color=GRID, alpha=.9, lw=0)
        ax.axvline(0, color=MUTED, lw=.7)
        for y, label in enumerate(labels):
            row = next(r for r in rows if r['comparison'] == label and r['metric'] == metric)
            lo, hi = row['ci95']
            ax.plot([lo, hi], [y, y], color=INK, lw=1.1)
            ax.plot(row['difference'], y, 'o', color=INK, markersize=3.8)
        ax.set_title(title)
        ax.set_xlabel('Difference')
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=6.5)
    axes[0].invert_yaxis()
    fig.tight_layout()
    caption = 'Point estimate and 95% paired photo-bootstrap interval'
    if equivalence:                                   # None: no margin was fixed for this round, so none is drawn
        caption += f'; grey band: ±{equivalence:g}, the margin fixed before the run for "no practical difference"'
    fig.text(.5, -.02, caption, ha='center', va='top', fontsize=6.5, color=MUTED)
    save(fig, out, 'Fig_paired_differences', note)


def fig_colour(stats, data_root, out, note, key='A'):
    from sklearn.metrics import roc_auc_score, roc_curve
    from . import ccn_colour as cc
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35))
    found = [r for r in stats['models'][key]['_labels'] if r['found'] and r['p_cyst'] is not None]
    truth = np.array([r['cls'] == 0 for r in found])
    p = np.array([r['p_cyst'] for r in found], float)
    bins = np.linspace(0, 1, 26)
    ax = axes[0]
    for cls, label in ((1, 'White female (label)'), (0, 'Cyst (label)')):
        ax.hist(p[truth == (cls == 0)], bins=bins, color=CLASS_HEX[cls], alpha=.6, label=label)
    ax.axvline(.5, color=MUTED, lw=.8, ls='--')
    ax.set_yscale('log')
    ax.set_xlabel('Colour-model P(cyst) of the matched detection')
    ax.set_ylabel('Objects (log scale)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=6)
    ax = axes[1]
    fpr, tpr, _ = roc_curve(truth, p)
    auc = roc_auc_score(truth, p)
    ax.plot(fpr, tpr, color=COLOUR[key], lw=1.3, label=f'AUC {auc:.3f} (n = {len(p)})')
    ax.plot([0, 1], [0, 1], ls='--', color=MUTED, lw=.7)
    ax.set_xlabel('False-positive rate (female called cyst)')
    ax.set_ylabel('True-positive rate (cyst called cyst)')
    ax.legend(loc='lower right', fontsize=6)
    ax.set_aspect('equal')
    ax = axes[2]
    x, y, _, _ = cc.gt_colour_table(data_root, 'valid')
    x, y = np.asarray(x, float), np.asarray(y, int)
    for cls, label in ((1, 'White female'), (0, 'Cyst')):
        pick = y == (1 if cls == 0 else 0)
        ax.scatter(x[pick, 2], x[pick, 0], s=4, color=CLASS_HEX[cls], alpha=.5, lw=0, label=label)
    ax.set_xlabel('b* (paper-normalised)')
    ax.set_ylabel('L* (paper-normalised)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=6, markerscale=2)
    fig.tight_layout()
    save(fig, out, 'Fig_colour_classification', note)
    return {'auc_valid_matched': float(auc), 'n': int(len(p))}


GT_TAG = 'label'                                       # word for the manual class in the crop tags
FAILURE_TITLES = {'swapped': 'Class differs from the label (highest scores)',
                  'extra': 'Detections without a label (highest scores)', 'missed': 'Labels not detected (largest first)'}


def failure_groups(model):
    """Errors of one model by type, each [(rank value, photo, row)]: class differs from the label ('swapped'), no
    label there ('extra'), label not found ('missed')."""
    groups = {'swapped': [], 'extra': [], 'missed': []}
    for photo in model['images']:
        rows, missed = cg.match(cg.counted(photo['dets'], model['thresholds']), photo['gt'], photo['height'],
                                photo['width'])
        for row in rows:
            if row['outcome'] in groups:
                groups[row['outcome']].append((row['score'], photo, row))
        for g in missed:
            poly = np.asarray(photo['gt'][g][1], float)
            area = float(abs(tl.polygon_area(poly)))
            groups['missed'].append((area, photo, {'cls': int(photo['gt'][g][0]), 'polygon': poly}))
    return groups


def failure_rows(axes, groups, image_dir, titles=None, clamp=False, size=160):
    """One row of crops per error type on ``axes`` (3 x n): the highest-ranked cases of each type."""
    titles = titles or FAILURE_TITLES
    per_row = axes.shape[1]
    cache = {}
    for r, outcome in enumerate(groups):
        chosen = sorted(groups[outcome], key=lambda item: -item[0])[:per_row]
        for c in range(per_row):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c >= len(chosen):
                continue
            value, photo, row = chosen[c]
            if photo['file'] not in cache:
                cache = {photo['file']: cg._read_rgb(Path(image_dir) / photo['file'])}
            rgb = cache[photo['file']]
            polygons = det_polygons(row)
            stacked = np.concatenate(polygons)
            x, y = stacked.min(0)
            w, h = stacked.max(0) - stacked.min(0)
            colour = CLASS_RGB[int(row['cls'])] if outcome != 'missed' else (255, 255, 255)
            ax.imshow(cg.crop_tile(rgb, polygons, (x, y, w, h), colour, size=size, clamp=clamp))
            if outcome == 'swapped':
                text = f"{cg.SHORT[row['cls']]} {row['score']:.2f}\n({GT_TAG} {cg.SHORT[row['label_cls']]})"
            elif outcome == 'extra':
                text = f"{cg.SHORT[row['cls']]} {row['score']:.2f}"
            else:
                text = f"{GT_TAG} {cg.SHORT[row['cls']]}"
            ax.set_xlabel(text, fontsize=5.8, labelpad=1.5)
        axes[r, 0].set_title(titles[outcome], loc='left', fontsize=7)


def fig_failure_cases(data, image_dir, out, note, key='B', per_row=8):
    """Most confident errors of one model by type: class differs from the label, no label there, label not found."""
    groups = failure_groups(data[key])
    fig, axes = plt.subplots(3, per_row, figsize=(WIDTH, 3 * WIDTH / per_row + .5))
    failure_rows(axes, groups, image_dir)
    fig.subplots_adjust(left=.01, right=.99, wspace=.06, hspace=.55)
    save(fig, out, f'Fig_failure_cases_{key}', note)
    return {k: len(v) for k, v in groups.items()}


def fig_training(bundle, out, note):
    import csv
    def read(path):
        with open(path, encoding='utf-8') as handle:
            return list(csv.DictReader(handle))

    def column(rows, name):
        pairs = [(int(r['epoch']), float(r[name])) for r in rows if r.get(name) not in (None, '')]
        return np.array(pairs).T if pairs else (np.array([]), np.array([]))

    a = read(Path(bundle) / 'star/A_merged/base/base_history.csv')
    b = read(Path(bundle) / 'star/B_twoclass/base/base_history.csv')
    r = read(Path(bundle) / 'star/A_merged/refiner_history.csv')
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9))
    for ax, rows, key, title in ((axes[0, 0], a, 'A', 'Detector, 1-class view'), (axes[0, 1], b, 'B', 'Detector, 2-class head')):
        ax.plot(*column(rows, 'loss'), color=COLOUR[key], lw=1.1)
        ax.set_title(f'{title}: training loss')
        ax.set_xlabel('Epoch')
    ax = axes[0, 2]
    ax.plot(*column(r, 'plain_loss'), color=MUTED, lw=1.1, label='plain')
    ax.plot(*column(r, 'prior_loss'), color=COLOUR['B'], lw=1.1, label='with mask prior')
    ax.set_title('Boundary refiner: training loss')
    ax.set_xlabel('Epoch')
    ax.legend(loc='upper right')
    ax = axes[1, 0]
    ax.plot(*column(a, 'base_mask_AP50'), marker='o', markersize=2.5, color=COLOUR['A'], lw=1.1)
    ax.set_title('1-class view: valid mask AP50')
    ax = axes[1, 1]
    for name, colour, style_, label in (('ap50_CCN', CLASS_HEX[0], '-', 'cyst'),
                                        ('ap50_FEMALE-CCN', CLASS_HEX[1], '-', 'white female'),
                                        ('base_mask_AP50', INK, '--', 'mean of the two')):
        ax.plot(*column(b, name), marker='o', markersize=2.5, color=colour, ls=style_, lw=1.1, label=label)
    ax.set_title('2-class head: valid mask AP50')
    ax.legend(loc='upper right')
    ax = axes[1, 2]
    ax.plot(*column(r, 'plain_mask_AP50_95'), marker='o', markersize=2.5, color=MUTED, lw=1.1, label='plain')
    ax.plot(*column(r, 'prior_mask_AP50_95'), marker='o', markersize=2.5, color=COLOUR['B'], lw=1.1,
            label='with mask prior')
    ax.set_title('Refiner: valid mask AP50–95 (1-class)')
    ax.legend(loc='upper right')
    for ax in axes[1]:
        ax.set_xlabel('Epoch')
    fig.tight_layout()
    save(fig, out, 'FigS_training_curves', note)


def fig_training_round(histories, out, note):
    """Training loss and valid mask AP50 (per class and their mean) of 2-class CystStarNet runs.

    ``histories``: {row title: ``base_history.csv`` of ``ccn_star.fit_base_mc``}, one row of panels each.
    """
    import csv
    fig, axes = plt.subplots(len(histories), 2, figsize=(WIDTH, 2.9 * len(histories)), squeeze=False)
    for row, (title, path) in enumerate(histories.items()):
        with open(path, encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))

        def column(name):
            pairs = [(int(r['epoch']), float(r[name])) for r in rows if r.get(name) not in (None, '')]
            return np.array(pairs).T if pairs else (np.array([]), np.array([]))

        axes[row, 0].plot(*column('loss'), color=INK, lw=1.1)
        axes[row, 0].set_title('Training loss')
        for name, colour, line, label in (('ap50_CCN', CLASS_HEX[0], '-', 'cyst'),
                                          ('ap50_FEMALE-CCN', CLASS_HEX[1], '-', 'white female'),
                                          ('base_mask_AP50', INK, '--', 'mean of the two')):
            axes[row, 1].plot(*column(name), marker='o', markersize=2.5, color=colour, ls=line, lw=1.1, label=label)
        axes[row, 1].set_title('Validation mask AP50')
        axes[row, 1].legend(fontsize=6)
    for ax in axes[-1]:
        ax.set_xlabel('Epoch')
    fig.tight_layout()
    save(fig, out, 'FigS_training_curves', note)


def figures_for_round(models, data_root, out, extras=(), pairs=(), split='valid', n_boot=2000, note=None,
                      histories=None, qualitative=None, failure=None, count_keys=None, equivalence=.01):
    """The figure set and ``statistics.json`` of ``main`` for any set of saved predictions (a new training round).

    ``models``: [(key, label, predictions path, per-class count thresholds)], at most four; they are drawn in the
    fixed colour order, the first one being the model of interest. ``extras``: entries that are scored and compared
    but not drawn as series. ``pairs``: [(key a, key b, label)] for the paired photo bootstrap (a minus b).
    ``histories``: see ``fig_training_round``. Returns the statistics that were written.
    """
    if not 1 <= len(models) <= len(ROUND_COLOURS):
        raise ValueError(f'{len(models)} models: the figure colours are fixed for at most {len(ROUND_COLOURS)}')
    keys = [entry[0] for entry in models]
    if len(set(keys) | {entry[0] for entry in extras}) != len(models) + len(extras):
        raise ValueError('model keys must be unique')
    style()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    before = dict(COLOUR), dict(MARKER)
    COLOUR.update(zip(keys, ROUND_COLOURS))
    MARKER.update(zip(keys, ROUND_MARKERS))
    try:
        data = load_models(models, data_root, split)
        extra = load_models(extras, data_root, split) if extras else {}
        stats = statistics({**data, **extra}, n_boot=n_boot)
        stats['comparisons'] = comparisons(stats, pairs)
        image_dir = cs.MultiClassCystDataset(data_root, split).image_dir
        stats['qualitative_windows'] = fig_qualitative(data, image_dir, out, note, keys=tuple(qualitative or keys[:2]))
        stats['failure_case_counts'] = fig_failure_cases(data, image_dir, out, note, key=failure or keys[0])
        fig_metrics(stats, keys, out, note)
        fig_pr(stats, keys, out, note)
        fig_ap_vs_iou(stats, keys, out, note)
        shown = list(count_keys or keys[:3])
        fig_count_error_density(stats, shown, out, note)
        fig_counts(stats, shown, out, note)
        fig_bland_altman(stats, shown, out, note)
        fig_errors(stats, keys, out, note)
        if stats['comparisons']:
            fig_forest(stats['comparisons'], out, note, equivalence=equivalence, order=[label for _, _, label in pairs])
        if histories:
            fig_training_round(histories, out, note)
        stats['dataset'] = fig_dataset(data_root, out, note)
        public = _public(stats)
        (out / 'statistics.json').write_text(json.dumps(public, indent=1, default=float) + '\n', encoding='utf-8')
        write_photo_table(stats, data, keys, out / 'per_photo_counts.csv')
    finally:
        for target, saved in zip((COLOUR, MARKER), before):
            target.clear()
            target.update(saved)
    return public


SPLIT_NAME = {'train': 'Training', 'valid': 'Validation', 'test': 'Test'}   # the manuscript's names


def dataset_panels(axes, data_root):
    """Three panels: labelled objects per split and class, objects per photo, object size. Returns the numbers."""
    splits = ('train', 'valid', 'test')
    per_photo, sizes = {s: [] for s in splits}, {0: [], 1: []}
    totals = {s: [0, 0] for s in splits}
    for split in splits:
        ds = cs.MultiClassCystDataset(data_root, split)
        for index, record in enumerate(ds.records):
            labels = ds.gt_polygons(index)
            counts = [sum(int(c) == k for c, _ in labels) for k in (0, 1)]
            per_photo[split].append(counts)
            totals[split] = [totals[split][k] + counts[k] for k in (0, 1)]
            for c, poly in labels:
                if len(poly) >= 3:
                    sizes[int(c)].append(float(np.sqrt(abs(tl.polygon_area(np.asarray(poly, float))))))
    ax = axes[0]
    x = np.arange(len(splits))
    for k, offset in ((0, -.18), (1, .18)):
        ax.bar(x + offset, [totals[s][k] for s in splits], width=.34, color=CLASS_HEX[k],
               label=CLASS_LABEL[NAMES[k]])
        for xi, s in zip(x, splits):
            ax.text(xi + offset, totals[s][k] * 1.02 + 30, f'{totals[s][k]}', ha='center', va='bottom', fontsize=5.8, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_NAME[s] for s in splits])
    ax.set_ylabel('Labeled objects')
    ax.legend(loc='upper right')
    ax.grid(axis='x', visible=False)
    ax = axes[1]
    data = [np.array(per_photo[s])[:, k] for s in splits for k in (0, 1)]
    positions = [i + (-.18 if k == 0 else .18) for i in range(len(splits)) for k in (0, 1)]
    parts = ax.boxplot(data, positions=positions, widths=.3, patch_artist=True, showfliers=True,
                       flierprops={'markersize': 2, 'markeredgecolor': MUTED}, medianprops={'color': INK, 'lw': .9})
    for patch, k in zip(parts['boxes'], [0, 1] * len(splits)):
        patch.set_facecolor(CLASS_HEX[k])
        patch.set_alpha(.55)
        patch.set_edgecolor(MUTED)
    ax.set_xticks(range(len(splits)))
    ax.set_xticklabels([SPLIT_NAME[s] for s in splits])
    ax.set_ylabel('Objects per image')
    ax = axes[2]
    bins = np.linspace(0, max(max(sizes[0]), max(sizes[1])), 40)
    for k in (1, 0):
        ax.hist(sizes[k], bins=bins, color=CLASS_HEX[k], alpha=.6, label=CLASS_LABEL[NAMES[k]])
    ax.set_xlabel('Object size, √area (px)')
    ax.set_ylabel('Objects')
    ax.legend(loc='upper right')
    return {'objects': totals, 'photos': {s: len(per_photo[s]) for s in splits},
            'median_size_px': {NAMES[k]: float(np.median(sizes[k])) for k in (0, 1)}}


def fig_dataset(data_root, out, note):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3))
    summary = dataset_panels(axes, data_root)
    fig.tight_layout()
    save(fig, out, 'Fig_dataset', note)
    return summary


# ---------------------------------------------------------------- command line

def write_photo_table(stats, data, keys, path):
    """Supplementary table: manual and counted detections per photo and class for every model."""
    import csv
    files = [im['file'] for im in data[keys[0]]['images']]
    columns = ['photo'] + [f'manual_{n}' for n in NAMES] + [f'{k}_{n}' for k in keys for n in NAMES]
    with open(path, 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i, name in enumerate(files):
            manual = stats['models'][keys[0]]['_counts'][i][0]
            row = [name] + list(manual)
            for k in keys:
                row += list(stats['models'][k]['_counts'][i][1])
            writer.writerow(row)


def _public(stats):
    clean = {k: v for k, v in stats.items() if not k.startswith('_')}
    clean['models'] = {k: {kk: vv for kk, vv in m.items() if not kk.startswith('_')} for k, m in stats['models'].items()}
    return clean


def main(argv=None):
    parser = argparse.ArgumentParser(description='Draft CCN manuscript figures from saved predictions.')
    parser.add_argument('--workspace', type=Path, default=Path('.'))
    parser.add_argument('--data', type=Path, required=True, help='full-size data the predictions were made on')
    parser.add_argument('--star-report', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/valid_report.json'))
    parser.add_argument('--yolo-report', type=Path, default=Path('results_v4/colab_ccn/7363083f0f9b/reports/valid_report.json'))
    parser.add_argument('--bundle', type=Path, default=Path('results_v4/colab_ccn_star/363453a07756'))
    parser.add_argument('--out', type=Path, default=Path('paper/figures_draft_valid'))
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--final', action='store_true', help='drop the draft note (final round, test split)')
    args = parser.parse_args(argv)
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    reports = {'star': json.loads(args.star_report.read_text(encoding='utf-8')),
               'yolo': json.loads(args.yolo_report.read_text(encoding='utf-8'))}
    split = 'valid'
    data = load(args.workspace, MODELS, reports, args.data, split)
    extra = load(args.workspace, ABLATION, reports, args.data, split)
    note = None if args.final else (f'DRAFT · {split} split ({len(data["B"]["images"])} photos) · also used for '
                                    'model selection, so optimistic · 1 training seed')
    stats = statistics({**data, **extra}, n_boot=args.n_boot)
    keys = [k for k, *_ in MODELS]
    stats['comparisons'] = comparisons(stats, COMPARISONS)
    image_dir = cs.MultiClassCystDataset(args.data, split).image_dir
    stats['qualitative_windows'] = fig_qualitative(data, image_dir, args.out, note)
    stats['failure_case_counts'] = fig_failure_cases(data, image_dir, args.out, note)
    fig_metrics(stats, keys, args.out, note)
    fig_pr(stats, keys, args.out, note)
    fig_ap_vs_iou(stats, keys, args.out, note)
    fig_count_error_density(stats, keys[:3], args.out, note)
    fig_counts(stats, keys[:3], args.out, note)
    fig_bland_altman(stats, keys[:3], args.out, note)
    fig_errors(stats, keys, args.out, note)
    fig_forest(stats['comparisons'], args.out, note)
    stats['colour'] = fig_colour(stats, args.data, args.out, note)
    fig_training(args.bundle, args.out, note)
    stats['dataset'] = fig_dataset(args.data, args.out, note)
    (args.out / 'statistics.json').write_text(json.dumps(_public(stats), indent=1, default=float) + '\n',
                                              encoding='utf-8')
    write_photo_table(stats, data, keys, args.out / 'per_photo_counts.csv')
    print('figures:', sorted(p.name for p in args.out.glob('*.png')))


if __name__ == '__main__':
    main()
