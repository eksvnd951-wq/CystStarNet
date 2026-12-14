"""YOLO-seg on the 2-class CCN data: whole photos at imgsz 1280 vs 2048 originals in 1024 tiles (SAHI-style).

Both arms read the same originals and labels (``CCN-4-full``: session split, label repairs in its manifest);
the tiled arm trains on ``cyststar_v4.tiling`` tiles. Selection and every comparison use valid only; the test
split is scored once, after the user approves (notebook flag). Scores are always computed on whole photos:
tile predictions are merged first (core ownership), then COCO segm/bbox AP against whole-photo labels.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from . import tiling as tl

CLASS_NAMES = ['CCN', 'FEMALE-CCN']
# Colour is the class cue (white~yellow = female, orange~dark brown = cyst): no hue shift, little saturation
# change, brightness like the Roboflow v2 setting (+-15 %); flips both ways (no up/down in a dish photo).
HYP = {'hsv_h': 0.0, 'hsv_s': 0.1, 'hsv_v': 0.15, 'fliplr': 0.5, 'flipud': 0.5, 'degrees': 0.0, 'translate': 0.1,
       'scale': 0.2, 'mosaic': 1.0, 'close_mosaic': 10, 'mixup': 0.0, 'copy_paste': 0.0,
       # set explicitly; equals what 'auto' picks here for both arms: Ultralytics 8.4.208 counts
       # ceil(N / max(batch, nbs=64)) * epochs = 400 (full) and 2,200 (tiles) iterations, below 10k -> AdamW with
       # lr0 = 0.002 * 5 / (4 + nc). (An earlier note said the arms would differ; that count was wrong.)
       'optimizer': 'AdamW', 'lr0': 0.001667, 'momentum': 0.9}
ARMS = {'full1280': {'data': 'full', 'imgsz': 1280, 'tile': None, 'overlap': None, 'cache': 'ram'},
        'tiles1024': {'data': 'tiles', 'imgsz': 1024, 'tile': 1024, 'overlap': 256, 'cache': 'disk'}}
PREDICT = {'conf': 0.001, 'iou': 0.6, 'max_det': 300, 'retina_masks': True, 'verbose': False}
MAX_DETS_PER_PHOTO = 300          # protocol rule 4: score floor 0.001, 300 candidates per image, maxDets 100


def results_rows(run_dir):
    """Rows of Ultralytics ``results.csv`` with stripped keys and float values ([] while absent)."""
    path = Path(run_dir) / 'results.csv'
    try:
        with open(path, newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
    except OSError:
        return []
    out = []
    for row in rows:
        clean = {}
        for k, v in row.items():
            try:
                clean[k.strip()] = float(v)
            except (TypeError, ValueError):
                clean[k.strip()] = v
        out.append(clean)
    return out


def best_row(run_dir, key='metrics/mAP50-95(M)'):
    rows = [r for r in results_rows(run_dir) if isinstance(r.get(key), float)]
    return max(rows, key=lambda r: r[key]) if rows else None


def is_finished(run_dir, epochs):
    return len(results_rows(run_dir)) >= epochs and (Path(run_dir) / 'weights' / 'best.pt').is_file()


def train_arm(name, data_yaml, project, epochs=100, batch=8, seed=0, weights='yolov8s-seg.pt', workers=2, device=None,
              run_name=None, **overrides):
    """Train (or resume, or skip when finished) one arm; returns its run folder ``project/(run_name or name)``.

    ``name`` picks the input setting (``ARMS``); ``run_name`` separates models trained with the same setting
    (YOLO11s / YOLO26s benchmark rows, 2026-11-13). Every model gets the same ``HYP``.
    """
    from ultralytics import YOLO
    arm = ARMS[name]
    run_name = run_name or name
    run_dir = Path(project) / run_name
    if is_finished(run_dir, epochs):
        print(f'{run_name}: finished earlier ({epochs} epochs), skipped')
        return run_dir
    last = run_dir / 'weights' / 'last.pt'
    if last.is_file():
        print(f'{run_name}: resuming from {last}')
        YOLO(str(last)).train(resume=True)
        return run_dir
    args = dict(data=str(data_yaml), imgsz=arm['imgsz'], epochs=epochs, patience=epochs, batch=batch, seed=seed,
                deterministic=True, project=str(project), name=run_name, exist_ok=True, workers=workers,
                cache=arm['cache'], plots=True, **HYP)
    if device is not None:
        args['device'] = device
    args.update(overrides)
    YOLO(weights).train(**args)
    return run_dir


def _detections(result):
    """[{'cls', 'score', 'polygon' (pixels of the image that was predicted)}] from one Ultralytics result."""
    if result.masks is None or result.boxes is None:
        return []
    out = []
    for poly, cls, score in zip(result.masks.xy, result.boxes.cls.tolist(), result.boxes.conf.tolist()):
        poly = np.asarray(poly, float)
        if len(poly) >= 3:
            out.append({'cls': int(cls), 'score': float(score), 'polygon': poly})
    return out


def predict_photo(model, image_path, arm_name, **predict_overrides):
    """Whole-photo detections of one arm (tiles merged by core ownership), at most MAX_DETS_PER_PHOTO."""
    arm = ARMS[arm_name]
    kwargs = {'imgsz': arm['imgsz'], **PREDICT, **predict_overrides}
    if arm['tile'] is None:
        dets = _detections(model.predict(str(image_path), **kwargs)[0])
    else:
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert('RGB'))
        H, W = rgb.shape[:2]
        grid = tl.tile_grid(W, H, arm['tile'], arm['overlap'])
        crops = [np.ascontiguousarray(rgb[t['y0']:t['y1'], t['x0']:t['x1'], ::-1]) for t in grid]  # BGR like cv2
        results = model.predict(crops, **kwargs)
        dets = [{'cls': d['cls'], 'score': d['score'], 'polygon': d['polygon']}
                for d in tl.merge_tile_predictions([_detections(r) for r in results], grid)]
    return sorted(dets, key=lambda d: -d['score'])[:MAX_DETS_PER_PHOTO]


def predict_images(weights, full_root, split, arm_name, limit=None, **predict_overrides):
    """Whole-photo detections of one arm on ``full_root/split``: ([photo entry with 'gt' and 'dets'], s per photo)."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    full_root = Path(full_root)
    paths = sorted(p for p in (full_root / split / 'images').iterdir() if p.suffix.lower() in tl.IMAGE_EXTENSIONS)
    if limit:
        paths = paths[:limit]
    images = []
    start = time.time()
    for k, path in enumerate(paths, 1):
        with Image.open(path) as im:
            W, H = im.size
        gt = tl.read_yolo_polygons(full_root / split / 'labels' / f'{path.stem}.txt', W, H)
        images.append({'id': k, 'file': path.name, 'width': W, 'height': H, 'gt': gt,
                       'dets': predict_photo(model, path, arm_name, **predict_overrides)})
    return images, (time.time() - start) / max(len(images), 1)


def evaluate_split(weights, full_root, split, arm_name, thresholds=None, limit=None, **predict_overrides):
    """Whole-photo COCO AP (segm, bbox) and count error of one arm on ``full_root/split``.

    ``thresholds`` (per class, for counting) are chosen on valid when None and must be passed for test.
    """
    images, seconds = predict_images(weights, full_root, split, arm_name, limit, **predict_overrides)
    return score_images(images, split, arm_name, weights, seconds, thresholds, **predict_overrides)


def score_images(images, split, arm_name, weights, seconds, thresholds=None, **predict_overrides):
    """The report of ``evaluate_split`` for photos already predicted by ``predict_images`` (so they can be saved)."""
    report = tl.coco_evaluate(images, CLASS_NAMES, max_dets=100)
    chosen_here = thresholds is None
    if chosen_here:
        thresholds = tl.count_thresholds(images, CLASS_NAMES)
    report['counts'] = tl.count_errors(images, CLASS_NAMES, thresholds)
    report['count_thresholds_chosen_on_this_split'] = chosen_here
    report.update(split=split, arm=arm_name, weights=str(weights), seconds_per_photo=round(seconds, 3),
                  predict={'imgsz': ARMS[arm_name]['imgsz'], **PREDICT, **predict_overrides}, arm_settings=ARMS[arm_name])
    return report, thresholds


def summary_row(name, report):
    """One table row of a YOLO report with the keys of ``ccn_star.summary_rows`` (needs report['agnostic'])."""
    segm, bbox, agn, counts = report['segm'], report['bbox'], report['agnostic']['segm'], report['counts']
    return {'config': name, 'mask_mAP50': segm['mAP50'], 'mask_mAP75': segm['mAP75'],
            'mask_mAP50_95': segm['mAP50_95'], 'box_mAP50': bbox['mAP50'], 'box_mAP50_95': bbox['mAP50_95'],
            'CCN_mask_AP50': segm['per_class']['CCN']['AP50'],
            'FEMALE_mask_AP50': segm['per_class']['FEMALE-CCN']['AP50'],
            'agnostic_mask_mAP50': agn['mAP50'], 'agnostic_mask_mAP50_95': agn['mAP50_95'],
            'CCN_count_MAE': counts['CCN']['MAE'], 'FEMALE_count_MAE': counts['FEMALE-CCN']['MAE'],
            'seconds_per_photo': report['seconds_per_photo']}


def environment():
    import platform
    info = {'python': platform.python_version(), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}
    try:
        import torch
        import ultralytics
        info.update(torch=torch.__version__, ultralytics=ultralytics.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as error:      # environment report must never stop the run
        info['error'] = repr(error)
    return info


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float) + '\n', encoding='utf-8')
    tmp.replace(path)
    return path
