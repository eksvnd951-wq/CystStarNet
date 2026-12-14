"""Post hoc, descriptive (test): how often does a model put detections of BOTH classes on the same object?

CystStarNet decodes one heatmap per class and applies mask NMS within each class, so one object can receive a cyst and
a white-female candidate; in the class-agnostic evaluation the lower-scoring one of such a pair is a duplicate (a false
positive). For every model of the final round (unadjusted masks), counts pairs of detections of different classes with
mask IoU >= 0.5 in the same image, for detections at or above several score levels. Nothing is chosen or re-scored.

    python tools/ccn_cross_class_duplicates.py --data ../CCN-5-reviewed5
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_final_figures as ff                                       # noqa: E402
import ccn_paper_figures as pf                                       # noqa: E402

BUNDLE = Path('results_v4/colab_ccn_star/7940a118c198')
LEVELS = (.05, .1, .3)


def pairs(model, level):
    found = 0
    for photo in model['images']:
        h, w = photo['height'], photo['width']
        dets = [d for d in photo['dets'] if d['score'] >= level]
        by = {c: [tl.det_rle(d, h, w) for d in dets if int(d['cls']) == c] for c in (0, 1)}
        if by[0] and by[1]:
            iou = mu.iou(by[0], by[1], [0] * len(by[1]))
            found += int((np.asarray(iou) >= .5).sum())
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results_v4/ccn_cross_class_duplicates.json'))
    args = ap.parse_args(argv)
    thresholds = json.loads((BUNDLE / 'reports' / 'final_test.json').read_text(encoding='utf-8'))['key']['count_thresholds']
    models = fg.load_models(ff.entries(BUNDLE, 'test', 'as_predicted', ff.DRAWN, thresholds), args.data, 'test')
    nano, _ = pf.nano_statistics(args.data)
    models.update(nano)
    told = {'protocol': __doc__.split('    python')[0].strip(), 'levels': LEVELS,
            'pairs_iou50': {k: {str(level): pairs(m, level) for level in LEVELS} for k, m in models.items()}}
    args.out.write_text(json.dumps(told, indent=1) + '\n', encoding='utf-8')
    for k, v in told['pairs_iou50'].items():
        print(k, v)


if __name__ == '__main__':
    main()
