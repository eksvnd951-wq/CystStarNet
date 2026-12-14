"""Count and measure white females and cysts of Heterodera trifolii in a folder of images with CystStarNet.

    python tools/ccn_count_images.py --images DIR --weights weights --out results [--um-per-pixel 12.3] [--overlay]

``--weights`` is a folder with ``detector.pt`` (CystStarNet detector), ``refiner/`` (boundary refinement network:
``base/base_best.pt``, ``refiner_config.json``, ``refiner_metadata.json``, ``refiner_plain_best.pt``,
``refiner_prior_best.pt``) and ``count_thresholds.json`` ({"CCN": score, "FEMALE-CCN": score}; the thresholds
selected on the validation set of the study).

Writes ``counts.csv`` (one row per image: cysts, white females, total) and ``objects.csv`` (one row per counted
object: class, confidence score, centre, area, major and minor axes of the moment-equivalent ellipse, in pixels and,
with ``--um-per-pixel``, in micrometres). ``--overlay`` also saves each image with the outlines drawn.

The images must be taken like those of the study (smartphone through the eyepiece of a stereo microscope at 20x,
2048 x 1536 pixels); other magnifications or cameras need new count thresholds and a new check against manual counts.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
CLASS_LABEL = {'CCN': 'cyst', 'FEMALE-CCN': 'white_female'}
COLOUR = {'CCN': (152, 78, 163), 'FEMALE-CCN': (55, 126, 184)}        # purple, blue (RGB), as in the figures


def axes(mask):
    """Major and minor axis (pixels) of the ellipse with the second moments of the mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return float('nan'), float('nan')
    small, large = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(float)) + np.eye(2) / 12)
    return 4 * float(np.sqrt(large)), 4 * float(np.sqrt(max(small, 0.)))


def load(weights, device):
    from cyststar_v3.engine import load_experiment
    from cyststar_v4 import ccn_star as cs
    refiner = weights / 'refiner'
    _, system, _, refine_cfg, _ = load_experiment(refiner / 'base' / 'base_best.pt', refiner, device=device,
                                                  require_quality=False)
    model, cfg, _ = cs.load_mc(weights / 'detector.pt', device=device)
    thresholds = json.loads((weights / 'count_thresholds.json').read_text(encoding='utf-8'))
    assert set(thresholds) == set(cs.CLASS_NAMES), thresholds
    return model, cfg, system, refine_cfg, thresholds


def objects_of(rgb, model, cfg, system, refine_cfg, thresholds):
    """Counted detections of one image: [(class name, score, mask of the bounding box, (x0, y0))]."""
    from cyststar_v3.predict import refine_candidates
    from cyststar_v4 import ccn_star as cs
    from pycocotools import mask as mask_utils
    coarse = cs.collect_candidates_any(model, rgb, cfg, 0, 'full')
    out = []
    for det in cs.class_detections(refine_candidates(system, rgb, coarse, refine_cfg, refiner='prior')):
        name = cs.CLASS_NAMES[det['cls']]
        if det['score'] < thresholds[name]:
            continue
        x, y, w, h = (int(v) for v in mask_utils.toBbox(det['rle']))
        if w == 0 or h == 0:
            continue
        out.append((name, det['score'], mask_utils.decode(det['rle'])[y:y + h, x:x + w].astype(bool), (x, y)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--um-per-pixel', type=float, default=None, help='physical scale; sizes are also given in micrometres')
    ap.add_argument('--overlay', action='store_true', help='save each image with the outlines of the counted objects')
    ap.add_argument('--device', default=None, help='cuda or cpu (default: cuda when available)')
    args = ap.parse_args(argv)
    import cv2
    from PIL import Image
    import torch
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg, system, refine_cfg, thresholds = load(args.weights, device)
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise SystemExit(f'no images in {args.images}')
    args.out.mkdir(parents=True, exist_ok=True)
    scale = args.um_per_pixel
    object_columns = ['image', 'class', 'score', 'x_px', 'y_px', 'area_px', 'major_axis_px', 'minor_axis_px']
    if scale:
        object_columns += ['area_um2', 'major_axis_um', 'minor_axis_um']
    with open(args.out / 'counts.csv', 'w', newline='', encoding='utf-8') as fc, \
            open(args.out / 'objects.csv', 'w', newline='', encoding='utf-8') as fo:
        counts, objects = csv.writer(fc), csv.writer(fo)
        counts.writerow(['image', 'cysts', 'white_females', 'total'])
        objects.writerow(object_columns)
        for k, path in enumerate(paths, 1):
            try:                                                       # read as in the study (PIL, no EXIF rotation)
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert('RGB'), dtype=np.uint8).copy()
            except OSError:
                print('skipped (not readable):', path.name)
                continue
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
            found = objects_of(rgb, model, cfg, system, refine_cfg, thresholds)
            n = {name: sum(f[0] == name for f in found) for name in CLASS_LABEL}
            counts.writerow([path.name, n['CCN'], n['FEMALE-CCN'], n['CCN'] + n['FEMALE-CCN']])
            for name, score, mask, (x0, y0) in found:
                ys, xs = np.nonzero(mask)
                major, minor = axes(mask)
                row = [path.name, CLASS_LABEL[name], f'{score:.3f}', f'{x0 + xs.mean():.1f}', f'{y0 + ys.mean():.1f}',
                       int(mask.sum()), f'{major:.2f}', f'{minor:.2f}']
                if scale:
                    row += [f'{mask.sum() * scale ** 2:.0f}', f'{major * scale:.1f}', f'{minor * scale:.1f}']
                objects.writerow(row)
                if args.overlay:
                    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(bgr, contours, -1, COLOUR[name][::-1], 2, offset=(x0, y0))
            if args.overlay:
                cv2.imwrite(str(args.out / f'{path.stem}_outlines.jpg'), bgr)
            print(f'{k}/{len(paths)} {path.name}: {n["CCN"]} cysts, {n["FEMALE-CCN"]} white females', flush=True)
    print('saved', args.out / 'counts.csv', 'and', args.out / 'objects.csv')


if __name__ == '__main__':
    main()
