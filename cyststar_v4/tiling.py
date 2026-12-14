"""Overlapping tiles for training and SAHI-style inference, merged back to whole photos for evaluation.

Grid: tiles of ``tile`` px placed every ``tile - overlap`` px, the last one flush with the image edge. Each tile
owns a *core*: the image is cut at the middle of every overlap, so the cores partition the photo. A prediction is
kept only by the tile whose core holds its box centre; with ``overlap`` at least twice the largest object, every
object whose centre lies in a core is whole inside that tile, so no object is lost or counted twice.
Training labels: polygons clipped to the tile (Sutherland-Hodgman), kept when at least ``min_visible`` of their
area is inside. Evaluation always happens on the whole photo against whole-photo labels (COCO segm and bbox,
pycocotools), never per tile, so tiled and untiled runs share one scale.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def axis_starts(length, tile, overlap):
    """Tile start positions along one axis; the last tile ends exactly at ``length``."""
    if tile <= 0 or not 0 <= overlap < tile:
        raise ValueError('need tile > 0 and 0 <= overlap < tile')
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def axis_cores(starts, tile, length):
    """Core interval [lo, hi) of every tile: boundaries at the middle of each overlap."""
    cuts = [0.] + [(nxt + cur + tile) / 2 for cur, nxt in zip(starts, starts[1:])] + [float(length)]
    return list(zip(cuts[:-1], cuts[1:]))


def tile_grid(width, height, tile, overlap):
    """List of tiles: {'x0','y0','x1','y1','core': (cx0, cy0, cx1, cy1)} covering the image."""
    xs, ys = axis_starts(width, tile, overlap), axis_starts(height, tile, overlap)
    xc, yc = axis_cores(xs, min(tile, width), width), axis_cores(ys, min(tile, height), height)
    return [{'x0': x, 'y0': y, 'x1': min(x + tile, width), 'y1': min(y + tile, height),
             'core': (cx[0], cy[0], cx[1], cy[1])}
            for y, cy in zip(ys, yc) for x, cx in zip(xs, xc)]


def owner_margin(grid):
    """Smallest distance between a core edge and its tile edge (objects up to 2x this size stay whole)."""
    margins = []
    for t in grid:
        cx0, cy0, cx1, cy1 = t['core']
        for core_edge, tile_edge, image_edge in ((cx0, t['x0'], 0), (cy0, t['y0'], 0)):
            if core_edge > image_edge:
                margins.append(core_edge - tile_edge)
        for core_edge, tile_edge in ((cx1, t['x1']), (cy1, t['y1'])):
            if core_edge < tile_edge:
                margins.append(tile_edge - core_edge)
    return min(margins) if margins else float('inf')


def polygon_area(p):
    p = np.asarray(p, float)
    if len(p) < 3:
        return 0.
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))) / 2)


def clip_polygon(points, x0, y0, x1, y1):
    """Sutherland-Hodgman clip of a polygon (N x 2, pixels) to an axis-aligned rectangle."""
    def clip(poly, inside, cross):
        out = []
        for i in range(len(poly)):
            cur, prev = poly[i], poly[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cross(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cross(prev, cur))
        return out

    def at_x(x):
        return lambda a, b: (x, a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))

    def at_y(y):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]), y)

    poly = [tuple(map(float, p)) for p in points]
    for inside, cross in ((lambda p: p[0] >= x0, at_x(x0)), (lambda p: p[0] <= x1, at_x(x1)),
                          (lambda p: p[1] >= y0, at_y(y0)), (lambda p: p[1] <= y1, at_y(y1))):
        if not poly:
            break
        poly = clip(poly, inside, cross)
    return np.asarray(poly, float).reshape(-1, 2)


def read_yolo_polygons(label_path, width, height):
    """[(class, N x 2 pixel polygon)] from a YOLO-seg label file (box rows become rectangles)."""
    out = []
    for line in Path(label_path).read_text(encoding='utf-8-sig').splitlines():
        t = line.split()
        if not t:
            continue
        v = np.asarray(t[1:], float)
        if len(t) == 5:
            cx, cy, w, h = v
            xy = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
        else:
            xy = v.reshape(-1, 2)
        out.append((int(t[0]), xy * [width, height]))
    return out


def tile_labels(polygons, tile, min_visible=.3):
    """Clipped polygons of one tile in tile-normalized coordinates; (rows, n_kept, n_cut_dropped)."""
    x0, y0, x1, y1 = tile['x0'], tile['y0'], tile['x1'], tile['y1']
    w, h = x1 - x0, y1 - y0
    rows, dropped = [], 0
    for cls, poly in polygons:
        (px0, py0), (px1, py1) = poly.min(0), poly.max(0)
        if px1 <= x0 or px0 >= x1 or py1 <= y0 or py0 >= y1:
            continue
        clipped = clip_polygon(poly, x0, y0, x1, y1)
        full = polygon_area(poly)
        if len(clipped) < 3 or full <= 0 or polygon_area(clipped) / full < min_visible:
            dropped += 1
            continue
        local = (clipped - [x0, y0]) / [w, h]
        rows.append([str(cls)] + [f'{min(max(v, 0.), 1.):.6f}' for v in local.ravel()])
    return rows, len(rows), dropped


def build_tile_dataset(full_root, out_root, tile=1024, overlap=256, min_visible=.3, jpeg_quality=95):
    """Cut every image of a YOLO-seg dataset (train/valid/test) into overlapping tiles; labels clipped."""
    full_root, out_root = Path(full_root), Path(out_root)
    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f'{out_root} is not empty; choose a new folder')
    stats = {}
    for split in ('train', 'valid', 'test'):
        (out_root / split / 'images').mkdir(parents=True, exist_ok=True)
        (out_root / split / 'labels').mkdir(parents=True, exist_ok=True)
        n_tiles = n_labels = n_dropped = n_empty = 0
        for img_path in sorted(p for p in (full_root / split / 'images').iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            with Image.open(img_path) as im:
                rgb = im.convert('RGB')
            W, H = rgb.size
            polys = read_yolo_polygons(full_root / split / 'labels' / f'{img_path.stem}.txt', W, H)
            for k, t in enumerate(tile_grid(W, H, tile, overlap)):
                rows, kept, dropped = tile_labels(polys, t, min_visible)
                name = f"{img_path.stem}_t{k}_x{t['x0']}_y{t['y0']}"
                rgb.crop((t['x0'], t['y0'], t['x1'], t['y1'])).save(out_root / split / 'images' / f'{name}.jpg',
                                                                    quality=jpeg_quality)
                (out_root / split / 'labels' / f'{name}.txt').write_text(''.join(' '.join(r) + '\n' for r in rows),
                                                                         encoding='utf-8')
                n_tiles += 1
                n_labels += kept
                n_dropped += dropped
                n_empty += kept == 0
        stats[split] = {'tiles': n_tiles, 'labels': n_labels, 'cut_objects_dropped': n_dropped, 'empty_tiles': n_empty}
    names = None
    yaml_path = full_root / 'data.yaml'
    if yaml_path.exists():
        for line in yaml_path.read_text(encoding='utf-8').splitlines():
            if line.startswith('names:'):
                names = json.loads(line.split(':', 1)[1].strip().replace("'", '"'))
    lines = ['train: train/images', 'val: valid/images', 'test: test/images']
    if names:
        lines += [f'nc: {len(names)}', f'names: {json.dumps(names, ensure_ascii=False)}']
    (out_root / 'data.yaml').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if (full_root / 'splits.json').exists():
        shutil.copy2(full_root / 'splits.json', out_root / 'splits.json')
    manifest = {'schema': 'cyststar_v4.tiles.v1', 'source': str(full_root), 'tile': tile, 'overlap': overlap,
                'min_visible': min_visible, 'jpeg_quality': jpeg_quality, 'counts': stats}
    (out_root / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    return manifest


# ---------------------------------------------------------------- merging tiled predictions

def _box(poly):
    return (*poly.min(0), *poly.max(0))


def _iou(a, b):
    iw = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.


def merge_tile_predictions(per_tile, grid, iou_threshold=.6):
    """Whole-photo detections from per-tile ones.

    ``per_tile[k]`` lists dicts {'cls', 'score', 'polygon' (N x 2 pixels in tile k)}. A detection survives only in
    the tile whose core holds its box centre; detections of one class from different tiles whose boxes overlap
    by more than ``iou_threshold`` are then reduced to the highest score (objects on a core boundary).
    """
    kept = []
    for k, (dets, t) in enumerate(zip(per_tile, grid)):
        cx0, cy0, cx1, cy1 = t['core']
        for d in dets:
            poly = np.asarray(d['polygon'], float) + [t['x0'], t['y0']]
            if len(poly) < 3:
                continue
            b = _box(poly)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if cx0 <= cx < cx1 and cy0 <= cy < cy1:
                kept.append({'cls': int(d['cls']), 'score': float(d['score']), 'polygon': poly, 'box': b, 'tile': k})
    kept.sort(key=lambda d: -d['score'])
    out = []
    for d in kept:
        if any(o['cls'] == d['cls'] and o['tile'] != d['tile'] and _iou(o['box'], d['box']) > iou_threshold for o in out):
            continue
        out.append(d)
    return out


# ---------------------------------------------------------------- whole-photo COCO evaluation

def polygon_rle(poly, h, w):
    """COCO RLE (bytes counts) of one pixel polygon, the rasterizer of every whole-photo score here."""
    from pycocotools import mask as mask_utils
    return mask_utils.merge(mask_utils.frPyObjects([np.asarray(poly, float).ravel().tolist()], h, w))


def det_rle(d, h, w):
    """RLE (bytes counts) of one detection given as {'rle'} (COCO RLE of the whole photo) or {'polygon'}; None if empty."""
    if 'rle' in d:
        r = dict(d['rle'])
        if isinstance(r['counts'], str):
            r['counts'] = r['counts'].encode('ascii')
        if [int(v) for v in r['size']] != [int(h), int(w)]:
            raise ValueError(f"detection RLE size {r['size']} differs from the photo {h}x{w}")
        return r
    if len(d['polygon']) < 3:
        return None
    return polygon_rle(d['polygon'], h, w)


def coco_evaluate(images, class_names, max_dets=100):
    """COCO segm + bbox AP on whole photos.

    ``images``: list of {'id', 'width', 'height', 'gt': [(cls, polygon px)], 'dets': [{'cls','score','polygon'}]};
    a detection may carry a whole-photo COCO RLE as ``'rle'`` instead of ``'polygon'`` (CystStarNet masks).
    Returns overall and per-class AP50 / AP75 / AP50:95 for 'segm' and 'bbox'.
    """
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io

    gt = {'images': [], 'annotations': [], 'categories': [{'id': c, 'name': n} for c, n in enumerate(class_names)]}
    dt = []
    aid = 1
    for im in images:
        h, w = im['height'], im['width']
        gt['images'].append({'id': im['id'], 'width': w, 'height': h})
        for cls, poly in im['gt']:
            if len(poly) < 3:
                continue
            r = polygon_rle(poly, h, w)
            area = float(mask_utils.area(r))
            if area <= 0:
                continue
            box = mask_utils.toBbox(r).tolist()
            r['counts'] = r['counts'].decode('ascii')
            gt['annotations'].append({'id': aid, 'image_id': im['id'], 'category_id': int(cls), 'segmentation': r,
                                      'area': area, 'bbox': box, 'iscrowd': 0})
            aid += 1
        for d in im['dets']:
            r = det_rle(d, h, w)
            if r is None or float(mask_utils.area(r)) <= 0:
                continue
            box = mask_utils.toBbox(r).tolist()
            r['counts'] = r['counts'].decode('ascii')
            dt.append({'image_id': im['id'], 'category_id': int(d['cls']), 'segmentation': r, 'bbox': box,
                       'score': float(d['score'])})
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dt) if dt else None
    result = {'n_images': len(images), 'n_gt': len(gt['annotations']), 'n_dets': len(dt), 'max_dets': max_dets}
    for iou_type in ('segm', 'bbox'):
        if coco_dt is None:
            result[iou_type] = None
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(coco_gt, coco_dt, iou_type)
            ev.params.maxDets = [1, 10, max_dets]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        prec = ev.eval['precision']          # [T, R, K, A, M]; T: IoU 0.50:0.05:0.95, A=0 all areas, M=-1 max dets

        def ap(t_slice, k):
            p = prec[t_slice, :, k, 0, -1]
            p = p[p > -1]
            return float(p.mean()) if p.size else float('nan')
        per_class = {class_names[k]: {'AP50': ap(slice(0, 1), k), 'AP75': ap(slice(5, 6), k), 'AP50_95': ap(slice(None), k)}
                     for k in range(len(class_names))}
        result[iou_type] = {'mAP50': float(ev.stats[1]), 'mAP75': float(ev.stats[2]), 'mAP50_95': float(ev.stats[0]),
                            'per_class': per_class}
    return result


def merge_classes(images, iou_threshold=.5):
    """Class-agnostic view of ``images`` for the 'detection and masks alone' AP: every label becomes class 0 and
    detections of different classes that overlap (mask IoU > ``iou_threshold``) are reduced to the highest score,
    the same greedy rule for every model (a two-class head may fire on both classes at one object)."""
    from pycocotools import mask as mask_utils
    out = []
    for im in images:
        h, w = im['height'], im['width']
        kept, kept_rles, kept_boxes = [], [], []
        for d in sorted(im['dets'], key=lambda d: -float(d['score'])):
            r = det_rle(d, h, w)
            if r is None or float(mask_utils.area(r)) <= 0:
                continue
            x, y, bw, bh = mask_utils.toBbox(r)
            near = [k for k, (ox, oy, ow, oh) in enumerate(kept_boxes)
                    if x < ox + ow and ox < x + bw and y < oy + oh and oy < y + bh]
            if near and (mask_utils.iou([r], [kept_rles[k] for k in near], [0] * len(near)) > iou_threshold).any():
                continue
            kept.append({'cls': 0, 'score': float(d['score']), 'rle': r})
            kept_rles.append(r)
            kept_boxes.append((x, y, bw, bh))
        out.append({**im, 'gt': [(0, poly) for _, poly in im['gt']], 'dets': kept})
    return out


def count_errors(images, class_names, thresholds):
    """Per-class mean absolute count error per photo at score >= thresholds[class]."""
    out = {}
    for c, name in enumerate(class_names):
        errs = [abs(sum(d['cls'] == c and d['score'] >= thresholds[name] for d in im['dets']) -
                    sum(g[0] == c for g in im['gt'])) for im in images]
        n_gt = [sum(g[0] == c for g in im['gt']) for im in images]
        out[name] = {'threshold': thresholds[name], 'MAE': float(np.mean(errs)) if errs else float('nan'),
                     'mean_gt_per_image': float(np.mean(n_gt)) if n_gt else float('nan')}
    return out


def count_thresholds(images, class_names, grid=np.round(np.arange(.05, .96, .01), 2)):
    """Per-class score threshold with the smallest count MAE (choose on valid only, then reuse on test)."""
    best = {}
    for c, name in enumerate(class_names):
        scores = [(np.array([d['score'] for d in im['dets'] if d['cls'] == c]), sum(g[0] == c for g in im['gt']))
                  for im in images]
        maes = [np.mean([abs(int((s >= t).sum()) - n) for s, n in scores]) for t in grid]
        best[name] = float(grid[int(np.argmin(maes))])
    return best
