"""Class-agnostic valid AP of the two YOLOv8s-seg arms, for the same row as CystStarNet.

The Colab YOLO bundle has no per-photo predictions and no agnostic AP. This re-runs valid inference from the Drive
weights with ``ccn_yolo.predict_photo`` (same settings), checks the 2-class AP against the Colab report, and scores
``tiling.merge_classes`` (labels as one class, cross-class overlaps above IoU 0.5 reduced to the best score), exactly
as ``ccn_star.evaluate_split`` does for CystStarNet. Valid only.

    python tools/ccn_yolo_agnostic.py --weights "H:/내 드라이브/CCN_Tiling/runs/yolo" --data ../CCN-4-full
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cyststar_v4 import ccn_gallery as cg       # noqa: E402
from cyststar_v4 import ccn_yolo as cy          # noqa: E402
from cyststar_v4 import tiling as tl            # noqa: E402


def main(argv=None):
    from ultralytics import YOLO
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--weights', type=Path, required=True, help='folder holding <arm>/weights/best.pt')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--colab-report', type=Path,
                        default=Path('results_v4/colab_ccn/7363083f0f9b/reports/valid_report.json'))
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_yolo_agnostic/valid_agnostic.json'))
    args = parser.parse_args(argv)
    colab = json.loads(args.colab_report.read_text(encoding='utf-8')) if args.colab_report.is_file() else {}
    paths = sorted(p for p in (args.data / 'valid' / 'images').iterdir() if p.suffix.lower() in tl.IMAGE_EXTENSIONS)
    out = {}
    for arm in cy.ARMS:
        model = YOLO(str(args.weights / arm / 'weights' / 'best.pt'))
        images, started = [], time.time()
        for k, path in enumerate(paths, 1):
            with Image.open(path) as im:
                width, height = im.size
            gt = tl.read_yolo_polygons(args.data / 'valid' / 'labels' / f'{path.stem}.txt', width, height)
            images.append({'id': k, 'file': path.name, 'width': width, 'height': height, 'gt': gt,
                           'dets': cy.predict_photo(model, path, arm)})
        cg.save_predictions(args.out.parent / 'predictions' / f'YOLOv8s_{arm}.json.gz', f'YOLOv8s_{arm}', images,
                            {'weights': str(args.weights / arm / 'weights' / 'best.pt'), 'device': 'cpu'})
        two = tl.coco_evaluate(images, cy.CLASS_NAMES, max_dets=100)
        agnostic = tl.coco_evaluate(tl.merge_classes(images), ['object'], max_dets=100)
        reference = colab.get(arm, {}).get('segm') or {}
        out[arm] = {'n_photos': len(images), 'seconds_per_photo_cpu': round((time.time() - started) / len(images), 2),
                    'two_class_segm_here': {k: two['segm'][k] for k in ('mAP50', 'mAP75', 'mAP50_95')},
                    'two_class_segm_colab': {k: reference.get(k) for k in ('mAP50', 'mAP75', 'mAP50_95')},
                    'agnostic_segm': {k: agnostic['segm'][k] for k in ('mAP50', 'mAP75', 'mAP50_95')},
                    'agnostic_bbox': {k: agnostic['bbox'][k] for k in ('mAP50', 'mAP75', 'mAP50_95')}}
        print(arm, json.dumps(out[arm]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'split': 'valid', 'note': 'local CPU re-inference of the Colab weights; agnostic = '
                                    'tiling.merge_classes (IoU 0.5), as ccn_star.evaluate_split', 'arms': out},
                                   indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
