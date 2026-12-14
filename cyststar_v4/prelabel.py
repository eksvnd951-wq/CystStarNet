"""Model-assisted pre-labels for Roboflow: instance masks -> YOLO segmentation polygons.

Vertices are boundary-pixel coordinates + 0.5 (pixel centres), normalised by image width and height,
the convention of the V2 rasteriser (``cyststar_v2.data._rasterize``): reading a written label back
reproduces the mask (tested). Predictions made on Roboflow's 'Fit (black edges)' letterbox (e.g. 1280)
are mapped back onto the original photo, so pre-labels can be uploaded with full-resolution originals.
Humans review every pre-label; nothing here edits existing annotations.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np


def mask_to_polygon(mask, tolerance=.75):
    """Largest outer contour as (N, 2) pixel-centre coordinates; None for empty or degenerate masks."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    points = (cv2.approxPolyDP(contour, tolerance, True) if tolerance > 0 else contour)[:, 0, :]
    if len(np.unique(points, axis=0)) < 3:
        return None
    return points.astype(np.float64) + .5


def letterbox_geometry(original_size, target):
    """(scale, pad_x, pad_y) of a centred 'Fit (black edges)' resize of an original (width, height)."""
    width, height = original_size
    scale = target / max(width, height)
    return scale, (target - width * scale) / 2, (target - height * scale) / 2


def letterbox_to_original(points, original_size, target):
    scale, pad_x, pad_y = letterbox_geometry(original_size, target)
    return (np.asarray(points, np.float64) - [pad_x, pad_y]) / scale


def original_to_letterbox(points, original_size, target):
    scale, pad_x, pad_y = letterbox_geometry(original_size, target)
    return np.asarray(points, np.float64) * scale + [pad_x, pad_y]


def polygon_line(class_id, points, width, height):
    """One YOLO-segmentation line: class then normalised x y pairs clipped to [0, 1]."""
    normalised = np.clip(np.asarray(points, np.float64) / [width, height], 0, 1)
    return f'{int(class_id)} ' + ' '.join(f'{x:.6f} {y:.6f}' for x, y in normalised)


def _decode(segmentation):
    from pycocotools import mask as mask_utils
    rle = dict(segmentation)
    if isinstance(rle.get('counts'), str):
        rle['counts'] = rle['counts'].encode('ascii')
    return mask_utils.decode(rle).astype(bool)


def write_prelabels(predictions, image_sizes, out_dir, class_names=('cyst', 'female'), threshold=.5,
                    letterbox_target=None, tolerance=.75):
    """Write ``labels/<stem>.txt`` for every image in ``image_sizes`` (file_name -> original (w, h)).

    ``predictions``: dicts with ``file_name``, ``segmentation`` (COCO RLE in the prediction image) and
    ``score``; optional ``class_id`` (default 0). With ``letterbox_target`` the RLE lives on the letterbox
    of that size and polygons are mapped back to the original. Images without kept predictions get an
    empty file (= no pre-label), so the folder imports as one batch.
    """
    out_dir = Path(out_dir)
    (out_dir / 'labels').mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for item in predictions:
        if float(item['score']) >= threshold:
            grouped[item['file_name']].append(item)
    unknown = sorted(set(grouped) - set(image_sizes))
    if unknown:
        raise ValueError(f'Predictions for images without a size: {unknown[:5]}')
    counts, skipped = {}, 0
    for name, (width, height) in sorted(image_sizes.items()):
        lines = []
        for item in sorted(grouped.get(name, []), key=lambda i: -float(i['score'])):
            polygon = mask_to_polygon(_decode(item['segmentation']), tolerance)
            if polygon is None:
                skipped += 1
                continue
            if letterbox_target:
                polygon = letterbox_to_original(polygon, (width, height), letterbox_target)
            lines.append(polygon_line(item.get('class_id', 0), polygon, width, height))
        (out_dir / 'labels' / f'{Path(name).stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''),
                                                                     encoding='utf-8')
        counts[name] = len(lines)
    names = list(class_names)
    (out_dir / 'data.yaml').write_text(f'nc: {len(names)}\nnames: {json.dumps(names, ensure_ascii=False)}\n',
                                       encoding='utf-8')
    summary = {'threshold': threshold, 'letterbox_target': letterbox_target, 'tolerance_px': tolerance,
               'class_names': names, 'n_images': len(counts), 'n_prelabels': sum(counts.values()),
               'skipped_degenerate': skipped, 'per_image': counts,
               'note': 'Pre-labels for human review in Roboflow; females are not predicted by a cyst-only model.'}
    (out_dir / 'prelabel_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
                                                   encoding='utf-8')
    return summary
