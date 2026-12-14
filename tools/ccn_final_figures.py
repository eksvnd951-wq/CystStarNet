"""Final figure set of the CCN 2-class comparison: the adopted model (BR2) and the three YOLO models, valid and test.

Drawn from the saved predictions of the final round (no inference, no training, nothing chosen here). The masks are
the corrected ones of ``tools/ccn_test_rescore.py``:
  as_predicted   every YOLO outline turned back into the mask it was traced from (the correction). All main figures.
  constant_rule  every model's masks changed by the constant rule picked for it on valid (sensitivity). Test only,
                 three figures: do the strict-IoU differences survive a constant size correction of each model?
Count thresholds are those chosen on valid in the final round; the test answer key is the reviewed one (primary).
The run stops unless its ``as_predicted`` numbers equal those of ``results_v4/ccn_test_rescore/rescore_<split>.json``.

Written to ``--out``: ``valid/`` and ``test/`` (the full set of ``ccn_figures.figures_for_round``),
``test_constant_rule/`` (metrics, AP against the IoU threshold, paired differences) and three summary figures of
analyses that had numbers only: ``FigS_scoring_ways`` (test: report / as predicted / constant rule),
``FigS_consensus_ignore`` (test: labels as they are / consensus places ignored) and ``FigS_learning_curve`` (valid).

    python tools/ccn_final_figures.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198 \
        --history results_v4/colab_ccn_star/d7252caf4178/star/BR2_round2/base/base_history.csv --out paper/figures_final
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.lines import Line2D                                   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
import ccn_small_object_angles as so                                 # noqa: E402
import ccn_test_rescore as rs                                        # noqa: E402

# key, label, stored configuration. The first four are drawn (fixed colour order); the rest are scored and compared.
DRAWN = [('BR2', 'CystStarNet', 'BR2_full_refined'), ('Y8', 'YOLOv8s-seg', 'yolov8s_full1280'),
         ('Y11', 'YOLO11s-seg', 'yolo11s_full1280'), ('Y26', 'YOLO26s-seg', 'yolo26s_full1280')]
EXTRA = [('BR2c', 'CystStarNet, coarse masks', 'BR2_full_coarse'), ('BR3', 'CystStarNet, reviewed training labels', 'BR3_full_refined')]
PAIRS = [('BR2', 'Y8', 'CystStarNet − YOLOv8s-seg'), ('BR2', 'Y11', 'CystStarNet − YOLO11s-seg'),
         ('BR2', 'Y26', 'CystStarNet − YOLO26s-seg'), ('BR2', 'BR2c', 'Boundary refiner: refined − coarse'),
         ('BR2', 'BR3', 'Train labels: round 2 − round 3')]
LABEL = {config: label for _, label, config in DRAWN + EXTRA}
CACHE = Path('results_v4/ccn_final_figures/predictions')


def prepare(bundle, split, way, config):
    """The saved detections of one configuration with the masks of ``way``, as a predictions file (made once)."""
    path = CACHE / way / f'{config}_{split}.json.gz'
    if path.is_file():
        return path
    payload, images = cg.load_predictions(Path(bundle) / 'predictions' / f'{config}_{split}.json.gz')
    if payload.get('split', split) != split:
        raise SystemExit(f'{config}: not a {split} file')
    for im in images:
        dets = [so.outline_filled(d, im['height'], im['width']) for d in im['dets']]
        if way == 'constant_rule':
            dets = [rs.with_rule(d, rs.RULES[config], im['height'], im['width']) for d in dets]
        im['dets'] = dets
    cg.save_predictions(path, config, images, extra={'split': split, 'masks': way, 'source_bundle': Path(bundle).name})
    print('prepared', way, config, split, flush=True)
    return path


def entries(bundle, split, way, models, thresholds):
    return [(key, label, prepare(bundle, split, way, config), thresholds[config]) for key, label, config in models]


def same_as_rescore(public, split, way):
    """Stop unless the points drawn are those of the re-score (same detections, same masks, same answer key)."""
    told = json.loads(Path(f'results_v4/ccn_test_rescore/rescore_{split}.json').read_text(encoding='utf-8'))
    rows = told['answer_keys']['reviewed_labels' if split == 'test' else 'labels'][way]['rows']
    for key, _, config in DRAWN + EXTRA:
        if key not in public['models'] or config not in rows:
            continue
        for metric in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50'):
            here, there = public['models'][key]['point'][metric], rows[config][metric]
            if abs(here - there) > 5e-5:
                raise SystemExit(f'{split} {way} {config} {metric}: {here} here, {there} in the re-score')
    print(split, way, 'equals the re-score', flush=True)


def constant_rule_figures(bundle, data, thresholds, out, n_boot):
    """Sensitivity on test: the three mask-quality figures with every model's constant rule applied."""
    models = DRAWN + [e for e in EXTRA if e[2] in rs.RULES]
    keys = [k for k, _, _ in DRAWN]
    fg.style()
    out.mkdir(parents=True, exist_ok=True)
    fg.COLOUR.update(zip(keys, fg.ROUND_COLOURS))
    fg.MARKER.update(zip(keys, fg.ROUND_MARKERS))
    stats = fg.statistics(fg.load_models(entries(bundle, 'test', 'constant_rule', models, thresholds), data, 'test'), n_boot=n_boot)
    pairs = [p for p in PAIRS if p[1] in stats['models']]
    stats['comparisons'] = fg.comparisons(stats, pairs)
    fg.fig_metrics(stats, keys, out, None)
    fg.fig_ap_vs_iou(stats, keys, out, None)
    fg.fig_forest(stats['comparisons'], out, None, equivalence=None, order=[label for _, _, label in pairs])
    public = fg._public(stats)
    public['masks'] = {'way': 'constant_rule', 'rules_picked_on_valid': rs.RULES}
    (out / 'statistics.json').write_text(json.dumps(public, indent=1, default=float) + '\n', encoding='utf-8')
    return public


# ---------------------------------------------------------------- summary figures of analyses that had numbers only

def fig_scoring_ways(out):
    entry = json.loads(Path('results_v4/ccn_test_rescore/rescore_test.json').read_text(encoding='utf-8'))['answer_keys']['reviewed_labels']
    ways = [('report', 'As first reported (YOLO outlines read as corner points)', fg.MUTED, 'o'),
            ('as_predicted', 'Unadjusted masks (outlines read exactly)', fg.INK, 's'),
            ('constant_rule', 'Morphological size correction per model (sensitivity analysis)', '#8a8a8a', '^')]
    fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 2.7), sharey=True)
    for ax, (metric, title) in zip(axes, (('mAP50_95', 'Mask mAP50–95'), ('mAP75', 'Mask mAP75'))):
        for (way, _, colour, marker), dy in zip(ways, (-.25, 0, .25)):
            for y, config in enumerate(rs.MAIN):
                lo, hi = entry[way]['photo_bootstrap_ci95'][config][metric]
                ax.plot([lo, hi], [y + dy, y + dy], color=colour, lw=1.2, solid_capstyle='butt')
                ax.plot(entry[way]['rows'][config][metric], y + dy, marker, color=colour, markersize=4.5,
                        markeredgecolor='white', markeredgewidth=.5)
        ax.set_title(title)
        ax.set_xlabel('Score (95% CI)')
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(rs.MAIN)))
    axes[0].set_yticklabels([LABEL[c] for c in rs.MAIN])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=c, marker=m, lw=1.2, markersize=4.5, label=text) for _, text, c, m in ways],
               loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=1)
    fg.save(fig, out, 'FigS_scoring_ways', None)


def fig_consensus_ignore(out):
    told = json.loads(Path('results_v4/ccn_consensus_ignore/consensus_ignore_test.json').read_text(encoding='utf-8'))
    before, after = 'labels as they are', 'consensus places ignored'
    fig, axes = plt.subplots(1, 2, figsize=(fg.WIDTH, 2.3), sharey=True)
    for ax, (metric, title) in zip(axes, (('mAP50', 'Mask mAP50'), ('CCN_AP50', 'Cyst mask AP50'))):
        for y, config in enumerate(rs.MAIN):
            a, b = told['models'][config][before][metric], told['models'][config][after][metric]
            ax.plot([a, b], [y, y], color=fg.MUTED, lw=1.0, zorder=2)
            ax.plot(a, y, 'o', color='white', markeredgecolor=fg.MUTED, markeredgewidth=1.0, markersize=4.5, zorder=3)
            ax.plot(b, y, 'o', color=fg.INK, markeredgecolor='white', markeredgewidth=.5, markersize=5, zorder=3)
            ax.text(b + .004, y, f'{b:.3f}', va='center', ha='left', fontsize=6.5, color=fg.INK)
        ax.set_title(title)
        ax.set_xlabel('Score on the test set')
        ax.margins(x=.16)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(rs.MAIN)))
    axes[0].set_yticklabels([LABEL[c] for c in rs.MAIN])
    axes[0].invert_yaxis()
    fig.tight_layout()
    handles = [Line2D([], [], color='white', marker='o', markeredgecolor=fg.MUTED, markeredgewidth=1.0, markersize=4.5, lw=0, label='Labels as they are'),
               Line2D([], [], color=fg.INK, marker='o', markersize=5, lw=0,
                      label=f"Detections on the {told['consensus_places']} unlabeled places where ≥ {told['k']} of 5 models count a cyst left out")]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=1)
    fg.save(fig, out, 'FigS_consensus_ignore', None)


def fig_learning_curve(report, out):
    rows = json.loads(Path(report).read_text(encoding='utf-8'))['rows']
    star, yolo = fg.ROUND_COLOURS[0], fg.ROUND_COLOURS[1]
    point = lambda name: (rows[name]['train_photos'], rows[name]['CCN_mask_AP50'])    # noqa: E731
    fig, ax = plt.subplots(figsize=(fg.WIDTH, 3.8))
    p25, p50a, p50b, full = (point(f'yolov8s_{s}') for s in ('P25a', 'P50a', 'P50b', 'ALL'))
    ax.plot([p25[0], p50a[0], full[0]], [p25[1], (p50a[1] + p50b[1]) / 2, full[1]], color=yolo, lw=1.2, zorder=2)
    for x, y in (p25, p50a, p50b, full):
        ax.plot(x, y, 's', color=yolo, markeredgecolor='white', markeredgewidth=.5, markersize=5, zorder=3)
    for name in ('yolov8s_S50a', 'yolov8s_S50b'):
        ax.plot(*point(name), 's', color='white', markeredgecolor=yolo, markeredgewidth=1.0, markersize=4.5, zorder=3)
    ax.plot(*zip(point('star_P50a'), point('star_ALL')), color=star, lw=1.2, marker='o', markeredgecolor='white',
            markeredgewidth=.5, markersize=5, zorder=3)
    ax.set_xticks([p25[0], p50a[0], full[0]])
    ax.set_xlabel('Training images')
    ax.set_ylabel('Validation cyst mask AP50')
    ax.set_ylim(.70, .90)
    handles = [Line2D([], [], color=star, marker='o', lw=1.2, markersize=5, label='CystStarNet (coarse masks)'),
               Line2D([], [], color=yolo, marker='s', lw=1.2, markersize=5, label='YOLOv8s-seg, images drawn from all sessions'),
               Line2D([], [], color='white', marker='s', markeredgecolor=yolo, markeredgewidth=1.0, markersize=4.5, lw=0,
                      label='YOLOv8s-seg, half of the sessions kept whole')]
    ax.legend(handles=handles, loc='lower right')
    fg.save(fig, out, 'FigS_learning_curve', None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--history', type=Path, default=None, help='base_history.csv of the adopted model')
    parser.add_argument('--curve', type=Path, default=Path('results_v4/colab_ccn_star/c91f9971e6c3/reports/curve_valid.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--boot', type=int, default=2000)
    args = parser.parse_args(argv)
    fg.enlarge_fonts()
    histories = {'CystStarNet detector': args.history} if args.history else None
    for split in ('valid', 'test'):
        report = json.loads((args.bundle / 'reports' / f'final_{split}.json').read_text(encoding='utf-8'))
        thresholds = (report['key'] if split == 'test' else report)['count_thresholds']
        note = None                                            # the captions say which set and how it was used
        public = fg.figures_for_round(entries(args.bundle, split, 'as_predicted', DRAWN, thresholds), args.data, args.out / split,
                                      extras=entries(args.bundle, split, 'as_predicted', EXTRA, thresholds), pairs=PAIRS, split=split,
                                      n_boot=args.boot, note=note, histories=histories, count_keys=[k for k, _, _ in DRAWN],
                                      equivalence=None)
        same_as_rescore(public, split, 'as_predicted')
        if split == 'test':
            same_as_rescore(constant_rule_figures(args.bundle, args.data, thresholds, args.out / 'test_constant_rule', args.boot),
                            'test', 'constant_rule')
    fg.style()
    fig_scoring_ways(args.out)
    fig_consensus_ignore(args.out)
    fig_learning_curve(args.curve, args.out)
    print('figures:', sorted(str(p.relative_to(args.out)) for p in args.out.rglob('*.png')))


if __name__ == '__main__':
    main()
