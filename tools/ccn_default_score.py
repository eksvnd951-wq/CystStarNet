"""Score the comparison models trained at the settings of their libraries (``ccn_baseline_runs.py --defaults``).

Post hoc (2026-12-13, decided by the user after the test results). Fixed before any of these predictions existed:
the procedures already used for every other model, unchanged, through ``ccn_baseline_score`` (count thresholds on
valid, test once, 2,000 paired photo-bootstrap resamples, seed 0, comparisons CystStarNet − each model) and
``ccn_baseline_extra`` (counts with intervals, total counts, size agreement on the saved reference objects, size
correction picked on valid, annotations plus the confirmed objects). Only the list of models differs.

    python tools/ccn_default_score.py --data ../CCN-5-reviewed5 --bundle <folder with predictions/>
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ccn_baseline_score as bs                                      # noqa: E402
import ccn_baseline_extra as ex                                      # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_small_object_angles as so                                 # noqa: E402
import numpy as np                                                   # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402

DEFAULTS = [('D8', 'YOLOv8s-seg', 'yolov8s_default'), ('D11', 'YOLO11s-seg', 'yolo11s_default'),
            ('D26', 'YOLO26s-seg', 'yolo26s_default'), ('D8n', 'YOLOv8n-seg', 'yolov8n_default'),
            ('D11n', 'YOLO11n-seg', 'yolo11n_default'), ('D26n', 'YOLO26n-seg', 'yolo26n_default'),
            ('DSD', 'StarDist', 'stardist_32rays_default')]
SCORE = Path('results_v4/ccn_default_score')
EXTRA = Path('results_v4/ccn_default_extra')


def prepare_run(bundle):
    """The default models with predictions in ``bundle``; stops on a stale mask cache; reads float outlines as polygons."""
    present = [m for m in DEFAULTS if all((bundle / 'predictions' / f'{m[2]}_{s}.json.gz').is_file()
                                          for s in ('valid', 'test'))]
    missing = [m[1] for m in DEFAULTS if m not in present]
    if missing:
        print('predictions not found, left out:', ', '.join(missing))
    for _, _, config in present:                     # the mask cache is keyed by config name only (dry run 2026-12-13)
        for cached in ff.CACHE.glob(f'*/{config}_*.json.gz'):
            source = cg.load_predictions(cached)[0].get('source_bundle')
            if source != bundle.name:
                raise SystemExit(f'{cached}: made from bundle {source}, not {bundle.name}; delete it first')
    # Default YOLO predictions (no retina masks) carry outlines scaled from the mask grid, not pixel indices: they
    # are read as polygons (corner coordinates) by the evaluator, as in the scores of ccn_baseline_score. Integer
    # outlines (retina masks of the earlier YOLO runs) are still filled as before.
    filled = so.outline_filled

    def outline_filled(d, h, w):
        if 'polygon' in d and not np.array_equal(np.asarray(d['polygon'], float), np.round(d['polygon'])):
            return d
        return filled(d, h, w)
    if not getattr(filled, 'patched', False):                    # patch once
        outline_filled.patched = True
        so.outline_filled = outline_filled
    return present


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, required=True)
    ap.add_argument('--score', type=Path, default=SCORE)
    ap.add_argument('--extra', type=Path, default=EXTRA)
    ap.add_argument('--only', choices=['score', 'extra'])
    args = ap.parse_args(argv)
    present = prepare_run(args.bundle)
    bs.ADDED[:] = present
    bs.PAIRS[:] = [('BR2', key, f'CystStarNet − {label}') for key, label, _ in present]
    ex.KEYS[:] = [key for key, _, _ in present]
    ex.SCORE = args.score
    if args.only != 'extra':
        bs.main(['--data', str(args.data), '--bundle', str(args.bundle), '--out', str(args.score)])
    if args.only != 'score':
        ex.main(['--data', str(args.data), '--bundle', str(args.bundle), '--out', str(args.extra)])


if __name__ == '__main__':
    main()
