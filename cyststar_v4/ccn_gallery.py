"""Pictures of CystStarNet 2-class results: each photo with its counted detections, and object crop sheets.

For configurations of ``ccn_star.predict_split`` on the valid split (test stays unseen until the final round), this
re-runs inference from the Colab checkpoints and writes into ``out/<configuration>/``:

- ``overlays/<photo>.jpg``: the photo with every counted detection outlined in its predicted class colour, a tag on
  each disagreement with the labels, and dashed outlines of labels that no counted detection found;
- ``sheet_<group>_<page>.jpg``: crops of the same objects grouped by outcome, sorted by P(cyst) (arm A) or score;
- ``objects.csv``: one row per counted detection and per missed label, with its centre in % of the photo;
- ``summary.json``: count thresholds, outcome counts, and this run's COCO scores next to the Colab report.

Counted = score at or above the per-class count threshold that the valid report chose for the configuration.
Outcomes (mask IoU >= 0.5, classes ignored while matching, best score first, one label per detection):
correct = matched a label of the predicted class; swapped = matched a label of the other class (a class error, or a
label worth a second look); extra = matched no label; missed = a label that no counted detection matched.

Usage (workspace root, venv python):
    python -m cyststar_v4.ccn_gallery --run "H:/내 드라이브/CCN_CystStarNet/runs" --data ../CCN-4-full
"""
import argparse
import csv
import json
import math
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ccn_colour as cc
from . import ccn_star as cs
from . import tiling as tl

SHORT = ('C', 'F')                                        # CCN (cyst), FEMALE-CCN
CLASS_RGB = ((236, 0, 140), (0, 110, 255))                # outline colour of the predicted class
OUTCOME_RGB = {'correct': (0, 160, 70), 'swapped': (255, 190, 0), 'extra': (225, 30, 30), 'missed': (140, 140, 140)}
TILE, CAPTION, COLUMNS, PER_PAGE = 128, 30, 20, 200
SPLIT = 'valid'
README = """CystStarNet 2-class 결과 그림 (valid 사진만, test는 그리지 않음)

폴더 하나 = 구성 하나. 이름 = 모델_추론방식_마스크_색규칙 (예: A_full_refined_soft)
  A = 합친 검출기 + 색 분류기, B = 두 클래스 검출기 (색 규칙 없음)
  full = 사진 통째, tiled = 640 타일 / coarse = 검출기 마스크 그대로, refined = 경계 보정 후
  hard / soft / dual = 색 분류 규칙 (A만)

overlays/<사진>.jpg : 사진 위 결과
  - 개수를 셀 때 세는 검출만 그립니다 (점수가 클래스별 기준값 이상, 기준값은 summary.json).
  - 윤곽 색 = 예측 클래스: 자홍 = 씨스트(C), 파랑 = 암컷(F). 태그 없는 윤곽 = 라벨과 일치.
  - 노란 태그 "F 0.74 label C" = 예측은 F, 라벨은 C (모델 오류이거나 라벨 오류).
  - 빨간 태그 "C 0.41 no label" = 라벨이 없는 곳 (배경 오탐, 중복, 또는 라벨이 빠진 객체).
  - 흰 점선 + 회색 태그 "missed F" = 라벨은 있는데 세는 검출이 없음 (놓침).
  - 맨 윗줄: 클래스별 예측 수 / 라벨 수, 클래스 불일치 / 라벨 없음 / 놓침 수.

sheet_<묶음>_<쪽>.jpg : 객체 crop 모음 (한 장에 최대 200개)
  correct_C, correct_F = 라벨과 일치 / swapped_predF_labelC = 예측 F인데 라벨 C (반대 방향도 있음)
  extra = 라벨 없는 곳 / missed_C, missed_F = 놓친 라벨
  테두리: 초록 일치, 노랑 클래스 불일치, 빨강 라벨 없음, 회색 놓침
  캡션: #번호 예측클래스 점수 p씨스트확률(A만) / 사진 이름. 씨스트 확률(B는 점수)이 높은 순서.

objects.csv : 위 객체 전부 한 줄씩 (id = 캡션의 #번호). x_pct, y_pct = 사진 안 위치(%), Roboflow에서 찾을 때 사용.
summary.json : 기준값, 결과 개수, 이 PC에서 다시 매긴 COCO 점수와 Colab 점수.

주의
  - 이 PC는 CPU(float32), Colab은 T4(float16)로 계산해서 점수가 조금 다를 수 있습니다.
    기준값 근처 객체는 세는지 여부가 바뀔 수 있습니다.
  - 라벨은 고치지 않았습니다. 라벨 문제로 보이는 것은 Roboflow 수정 때 참고만 하세요.
"""


def counted(dets, thresholds):
    """Detections the counter counts: score >= the threshold of their class ({class name: threshold})."""
    return [d for d in dets if d['score'] >= thresholds[cs.CLASS_NAMES[d['cls']]]]


def match(dets, gt, height, width, iou_threshold=.5):
    """Outcome of each detection, and the labels left unmatched (rules in the module docstring).

    ``dets``: [{'cls', 'score', 'rle', ...}]; ``gt``: [(cls, polygon px)]. Returns (rows, missed): rows are the
    detections in input order plus 'outcome', 'label' (index into ``gt`` or None), 'label_cls' and 'iou'; missed holds
    the indices of unmatched labels. Labels without area are skipped, as in ``tiling.coco_evaluate``.
    """
    from pycocotools import mask as mask_utils
    usable = [(g, tl.polygon_rle(poly, height, width)) for g, (_, poly) in enumerate(gt) if len(poly) >= 3]
    usable = [(g, r) for g, r in usable if float(mask_utils.area(r)) > 0]
    rles = [tl.det_rle(d, height, width) for d in dets]
    ious = np.zeros((len(dets), len(usable)))
    if rles and usable:
        ious = np.asarray(mask_utils.iou(rles, [r for _, r in usable], [0] * len(usable)), float).reshape(ious.shape)
    taken, rows = set(), [None] * len(dets)
    for k in sorted(range(len(dets)), key=lambda k: -float(dets[k]['score'])):
        free = [j for j in range(len(usable)) if j not in taken and ious[k, j] >= iou_threshold]
        if free:
            j = max(free, key=lambda j: ious[k, j])
            taken.add(j)
            label_cls = int(gt[usable[j][0]][0])
            rows[k] = {**dets[k], 'outcome': 'correct' if label_cls == int(dets[k]['cls']) else 'swapped',
                       'label': usable[j][0], 'label_cls': label_cls, 'iou': float(ious[k, j])}
        else:
            rows[k] = {**dets[k], 'outcome': 'extra', 'label': None, 'label_cls': None,
                       'iou': float(ious[k].max()) if usable else 0.}
    return rows, [usable[j][0] for j in range(len(usable)) if j not in taken]


# ---------------------------------------------------------------- drawing

def _font(size):
    from PIL import ImageFont
    for name in ('arial.ttf', 'DejaVuSans.ttf', 'LiberationSans-Regular.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def outline(rle):
    """Closed polygons [(x, y), ...] tracing one RLE mask, in photo pixels."""
    crop = cc.rle_crop(rle)
    if crop is None:
        return []
    mask, (x0, y0, _, _) = crop
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [[(float(x) + x0, float(y) + y0) for x, y in c[:, 0]] for c in contours if len(c) >= 2]


def _dashed(draw, points, fill, width, dash=10., gap=7.):
    points = [tuple(map(float, p)) for p in points]
    on, left = True, dash
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        length, pos = math.hypot(x1 - x0, y1 - y0), 0.
        while pos < length:
            step = min(left, length - pos)
            if on:
                a, b = pos / length, (pos + step) / length
                draw.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
                          fill=fill, width=width)
            pos, left = pos + step, left - step
            if left <= 0:
                on = not on
                left = dash if on else gap


def _tag(draw, x, y, text, rgb, font):
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    draw.rectangle([left - 2, top - 2, right + 2, bottom + 2], fill=rgb)
    draw.text((x, y), text, fill=(0, 0, 0) if sum(rgb) > 380 else (255, 255, 255), font=font)


def tag_text(row):
    """Short tag of a disagreement with the labels (correct detections get none)."""
    head = f"{SHORT[row['cls']]} {row['score']:.2f}"
    if row['outcome'] == 'swapped':
        return f"{head} label {SHORT[row['label_cls']]}"
    if row['outcome'] == 'extra':
        return f'{head} no label'
    return None


def draw_overlay(rgb, rows, gt, missed, title):
    """PIL image: header (title + legend) above the photo with counted detections, tags and missed labels."""
    from PIL import Image, ImageDraw
    height, width = rgb.shape[:2]
    scale = max(width / 1024, 1.)
    size = int(round(9 * scale))
    font, pad = _font(size), int(round(4 * scale))
    band = 2 * size + 4 * pad
    canvas = Image.new('RGB', (width, height + band), (255, 255, 255))
    canvas.paste(Image.fromarray(rgb), (0, band))
    draw = ImageDraw.Draw(canvas)
    line = max(1, int(round(1.25 * scale)))
    for g in missed:
        polygon = [(x, y + band) for x, y in np.asarray(gt[g][1], float)]
        _dashed(draw, polygon, (0, 0, 0), line + 2)
        _dashed(draw, polygon, (255, 255, 255), line)
    for row in sorted(rows, key=lambda r: r['score']):                      # best on top
        for polygon in outline(row['rle']):
            points = [(x, y + band) for x, y in polygon]
            draw.line(points + points[:1], fill=CLASS_RGB[row['cls']], width=line)
    for row in rows:
        text = tag_text(row)
        if text:
            x, y, _, _ = _box(row['rle'])
            _tag(draw, x, max(band, y + band - size - 3 * pad // 2), text, OUTCOME_RGB[row['outcome']], font)
    for g in missed:                                    # below the object: detection tags sit above theirs
        polygon = np.asarray(gt[g][1], float)
        _tag(draw, polygon[:, 0].min(), min(height + band - size - pad, polygon[:, 1].max() + band + pad),
             f'missed {SHORT[int(gt[g][0])]}', OUTCOME_RGB['missed'], font)
    draw.text((pad, pad), title, fill=(0, 0, 0), font=font)
    x, y = pad, 2 * pad + size
    for text, rgb_, kind in (('outline: predicted cyst (C)', CLASS_RGB[0], 'line'),
                             ('predicted female (F)', CLASS_RGB[1], 'line'),
                             ('tag: class differs from label', OUTCOME_RGB['swapped'], 'box'),
                             ('no label there', OUTCOME_RGB['extra'], 'box'),
                             ('dashed: label not found', OUTCOME_RGB['missed'], 'box')):
        if kind == 'line':
            draw.line([(x, y + size // 2), (x + 2 * size, y + size // 2)], fill=rgb_, width=line + 1)
        else:
            draw.rectangle([x, y + 2, x + 2 * size, y + size], fill=rgb_)
        draw.text((x + 2 * size + pad, y), text, fill=(0, 0, 0), font=font)
        x += 2 * size + 2 * pad + int(draw.textlength(text, font=font)) + 3 * pad
    return canvas


def _box(rle):
    from pycocotools import mask as mask_utils
    encoded = dict(rle)
    if isinstance(encoded['counts'], str):
        encoded['counts'] = encoded['counts'].encode('ascii')
    return [float(v) for v in mask_utils.toBbox(encoded)]


def crop_tile(rgb, polygons, box, colour, size=TILE, clamp=False):
    """Square crop around ``box`` = (x, y, w, h) with the object outline, resized to ``size``; grey off the photo,
    or with ``clamp`` the window is moved back onto the photo (object off centre, no grey)."""
    x, y, w, h = box
    side = max(w, h) * 1.6 + 16
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    span = max(int(round(side)), 1)
    height, width = rgb.shape[:2]
    if clamp:
        x0, y0 = min(max(x0, 0), max(width - span, 0)), min(max(y0, 0), max(height - span, 0))
    window = np.full((span, span, 3), 128, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + span, width), min(y0 + span, height)
    if sx1 > sx0 and sy1 > sy0:
        window[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    tile = cv2.resize(window, (size, size), interpolation=cv2.INTER_AREA if span > size else cv2.INTER_CUBIC)
    for polygon in polygons:
        points = np.round((np.asarray(polygon, float) - [x0, y0]) * (size / span)).astype(np.int32)
        cv2.polylines(tile, [points.reshape(-1, 1, 2)], True, tuple(int(v) for v in colour), 1, cv2.LINE_AA)
    return tile


def contact_sheet(tiles, captions, borders, columns=COLUMNS):
    """PIL image of tiles in a grid, each with a coloured border and up to two caption lines."""
    from PIL import Image, ImageDraw
    columns = max(1, min(columns, len(tiles)))
    cell_w, cell_h = TILE + 8, TILE + 8 + CAPTION
    sheet = Image.new('RGB', (columns * cell_w, max(1, math.ceil(len(tiles) / columns)) * cell_h), (255, 255, 255))
    draw, font = ImageDraw.Draw(sheet), _font(11)
    for k, (tile, caption, border) in enumerate(zip(tiles, captions, borders)):
        x, y = (k % columns) * cell_w, (k // columns) * cell_h
        draw.rectangle([x + 1, y + 1, x + TILE + 6, y + TILE + 6], fill=border)
        sheet.paste(Image.fromarray(tile), (x + 4, y + 4))
        for n, text in enumerate(caption.split('\n')[:2]):
            draw.text((x + 4, y + TILE + 9 + 13 * n), text, fill=(0, 0, 0), font=font)
    return sheet


# ---------------------------------------------------------------- one configuration

def _group(row):
    if row['outcome'] == 'correct':
        return f"correct_{SHORT[row['cls']]}"
    if row['outcome'] == 'swapped':
        return f"swapped_pred{SHORT[row['cls']]}_label{SHORT[row['label_cls']]}"
    if row['outcome'] == 'extra':
        return 'extra'
    return f"missed_{SHORT[row['label_cls']]}"


def _read_rgb(path):
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.uint8).copy()


def write_gallery(name, images, thresholds, image_dir, out_dir, log=print):
    """Overlays, crop sheets, objects.csv for one configuration; returns the outcome counts per class."""
    out = Path(out_dir)
    (out / 'overlays').mkdir(parents=True, exist_ok=True)
    objects, groups = [], defaultdict(list)
    for im in images:
        rgb = _read_rgb(Path(image_dir) / im['file'])
        height, width = rgb.shape[:2]
        if (height, width) != (im['height'], im['width']):
            raise ValueError(f"{im['file']}: {width}x{height} differs from the prediction size")
        rows, missed = match(counted(im['dets'], thresholds), im['gt'], height, width)
        n_pred = Counter(r['cls'] for r in rows)
        n_label = Counter(int(c) for c, _ in im['gt'])
        outcome = Counter(r['outcome'] for r in rows)
        title = (f"{im['file']}  |  {name}  |  cyst C: predicted {n_pred[0]} / labelled {n_label[0]}   "
                 f"female F: predicted {n_pred[1]} / labelled {n_label[1]}  |  class differs {outcome['swapped']}, "
                 f"no label {outcome['extra']}, missed {len(missed)}")
        draw_overlay(rgb, rows, im['gt'], missed, title).save(out / 'overlays' / f"{Path(im['file']).stem}.jpg",
                                                              quality=90)
        for row in rows:
            x, y, w, h = _box(row['rle'])
            item = {'photo': im['file'], 'outcome': row['outcome'], 'pred_class': cs.CLASS_NAMES[row['cls']],
                    'label_class': '' if row['label_cls'] is None else cs.CLASS_NAMES[row['label_cls']],
                    'score': round(row['score'], 4),
                    'p_cyst': '' if row.get('p_cyst') is None else round(float(row['p_cyst']), 4),
                    'iou': round(row['iou'], 3), 'x_pct': round(100 * (x + w / 2) / width, 2),
                    'y_pct': round(100 * (y + h / 2) / height, 2), 'width_px': round(w), 'height_px': round(h)}
            tile = crop_tile(rgb, outline(row['rle']), (x, y, w, h), CLASS_RGB[row['cls']])
            objects.append(item)
            groups[_group(row)].append((item, tile))
        for g in missed:
            cls, polygon = int(im['gt'][g][0]), np.asarray(im['gt'][g][1], float)
            x, y = polygon.min(0)
            w, h = polygon.max(0) - polygon.min(0)
            item = {'photo': im['file'], 'outcome': 'missed', 'pred_class': '', 'label_class': cs.CLASS_NAMES[cls],
                    'score': '', 'p_cyst': '', 'iou': '', 'x_pct': round(100 * (x + w / 2) / width, 2),
                    'y_pct': round(100 * (y + h / 2) / height, 2), 'width_px': round(w), 'height_px': round(h)}
            tile = crop_tile(rgb, [polygon], (x, y, w, h), (255, 255, 255))
            objects.append(item)
            groups[_group({'outcome': 'missed', 'label_cls': cls})].append((item, tile))
        log(f"{name}: {im['file']} predicted {len(rows)} (class differs {outcome['swapped']}, "
            f"no label {outcome['extra']}), missed {len(missed)}")
    for number, item in enumerate(objects, 1):
        item['id'] = number
    for group, members in sorted(groups.items()):
        def order(member):
            item = member[0]
            if item['outcome'] == 'missed':
                return -float(item['width_px']) * float(item['height_px'])
            return -float(item['p_cyst'] if item['p_cyst'] != '' else item['score'])
        members.sort(key=order)
        for page, start in enumerate(range(0, len(members), PER_PAGE), 1):
            chunk = members[start:start + PER_PAGE]
            file = f'sheet_{group}_{page}.jpg'
            captions = []
            for item, _ in chunk:
                item['sheet'] = file
                if item['outcome'] == 'missed':
                    first = f"#{item['id']} label {SHORT[cs.CLASS_NAMES.index(item['label_class'])]}"
                else:
                    first = f"#{item['id']} {SHORT[cs.CLASS_NAMES.index(item['pred_class'])]} {item['score']:.2f}"
                    if item['p_cyst'] != '':
                        first += f" p{item['p_cyst']:.2f}"
                captions.append(first + '\n' + Path(item['photo']).stem[-15:])
            contact_sheet([tile for _, tile in chunk], captions,
                          [OUTCOME_RGB[item['outcome']] for item, _ in chunk]).save(out / file, quality=90)
    columns = ['id', 'photo', 'outcome', 'pred_class', 'label_class', 'score', 'p_cyst', 'iou', 'x_pct', 'y_pct',
               'width_px', 'height_px', 'sheet']
    with open(out / 'objects.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(objects)
    totals = defaultdict(Counter)
    for item in objects:
        totals[item['outcome']][item['pred_class'] or item['label_class']] += 1
    return {outcome: dict(counts) for outcome, counts in totals.items()}


# ---------------------------------------------------------------- saved predictions (for figures and statistics)

def save_predictions(path, name, images, extra=None):
    """Gzipped JSON of one configuration's photos: labels as polygons, detections as RLE or polygon."""
    import gzip

    def det(d):
        out = {'cls': int(d['cls']), 'score': float(d['score'])}
        if 'rle' in d:
            counts = d['rle']['counts']
            out['rle'] = {'size': [int(v) for v in d['rle']['size']],
                          'counts': counts.decode('ascii') if isinstance(counts, bytes) else counts}
        else:                                   # full precision: rounding moves raster pixels and AP75 / AP50:95
            out['polygon'] = np.asarray(d['polygon'], float).tolist()
        if d.get('p_cyst') is not None:
            out['p_cyst'] = float(d['p_cyst'])
        return out

    payload = {'config': name, 'split': SPLIT, **(extra or {}),
               'images': [{'id': im['id'], 'file': im['file'], 'width': im['width'], 'height': im['height'],
                           'gt': [[int(c), np.asarray(p, float).tolist()] for c, p in im['gt']],
                           'dets': [det(d) for d in im['dets']]} for im in images]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as handle:
        json.dump(payload, handle)


def load_predictions(path):
    """Inverse of ``save_predictions``: (payload, images) with label polygons as arrays."""
    import gzip
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)
    images = [{**im, 'gt': [(int(c), np.asarray(p, float)) for c, p in im['gt']]} for im in payload['images']]
    return payload, images


# ---------------------------------------------------------------- command line

def best_configs(report):
    """Best arm-A and best arm-B configuration by valid mask mAP50-95 (the report's rows are sorted that way)."""
    best = {}
    for row in sorted(report['rows'], key=lambda r: -r['mask_mAP50_95']):
        best.setdefault(row['config'].split('_')[0], row['config'])
    return [best[arm] for arm in sorted(best)]


def parse_config(name):
    """(arm, mode, geometry, rule or None) of a configuration name such as A_full_refined_soft or B_tiled_coarse."""
    parts = name.split('_')
    arm = parts[0]
    ok = (arm == 'A' and len(parts) == 4 and parts[3] in cs.RULES) or (arm == 'B' and len(parts) == 3)
    if not ok or parts[1] not in ('full', 'tiled') or parts[2] not in ('coarse', 'refined'):
        raise ValueError(f'unknown configuration {name!r}')
    return arm, parts[1], parts[2], parts[3] if arm == 'A' else None


def posix_source_fingerprint():
    """``cyststar_v3.engine.source_fingerprint`` with '/' in its file keys, as Colab (Linux) writes them.

    The frozen V3 code keys files by ``str(path)``, which uses '\\' on Windows, so a Colab checkpoint never matches
    there even when every file hash is equal. Only the separator changes; the content check stays as it is.
    """
    import hashlib
    from cyststar_v3 import engine
    root = Path(engine.__file__).resolve().parent.parent
    files = {path.relative_to(root).as_posix(): engine.sha256_file(path)
             for name in ('cyststar_v2', 'cyststar_v3') for path in sorted((root / name).glob('*.py'))}
    return {'files': files, 'sha256': hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def load_arm_a(star, device):
    """``cyststar_v3.engine.load_experiment`` of arm A with the separator-independent source check above."""
    from unittest.mock import patch
    from cyststar_v3.engine import load_experiment
    with patch('cyststar_v3.engine.source_fingerprint', posix_source_fingerprint):
        return load_experiment(star / 'A_merged' / 'base' / 'base_best.pt', star / 'A_merged', device=device,
                               require_quality=False)


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description='Draw CystStarNet 2-class results on the valid photos.')
    parser.add_argument('--run', type=Path, required=True, help='Colab run folder holding star/ and reports/')
    parser.add_argument('--data', type=Path, required=True, help='full-size 2-class data used on Colab (CCN-4-full)')
    parser.add_argument('--configs', default='best',
                        help="comma-separated configurations, or 'best' (best A and best B by valid mask mAP50-95)")
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_star_gallery'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, default=None, help='first N photos only (smoke run)')
    args = parser.parse_args(argv)
    report_path = args.run / 'reports' / 'valid_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else None
    if args.configs == 'best':
        if report is None:
            raise SystemExit(f'{report_path} is missing: name the configurations with --configs')
        names = best_configs(report)
    else:
        names = [c.strip() for c in args.configs.split(',') if c.strip()]
    parsed = {name: parse_config(name) for name in names}

    star = args.run / 'star'
    need = {arm for arm, *_ in parsed.values()}
    system = refine_cfg = None
    models = {}
    if 'A' in need or any(geometry == 'refined' for _, _, geometry, _ in parsed.values()):
        base_a, system_a, cfg_a, refine_cfg_a, _ = load_arm_a(star, args.device)
        models['A'] = (base_a, cfg_a, 'merged')
        system, refine_cfg = system_a, refine_cfg_a
    if 'B' in need:
        model_b, cfg_b, _ = cs.load_mc(star / 'B_twoclass' / 'base' / 'base_best.pt', device=args.device)
        models['B'] = (model_b, cfg_b, 'twoclass')
    classifier = None
    if 'A' in need:
        classifier = cc.ColourClassifier.from_json((args.run / 'reports' / 'colour_classifier.json')
                                                   .read_text(encoding='utf-8'))
    image_dir = cs.MultiClassCystDataset(args.data, SPLIT).image_dir
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'README.txt').write_text(README, encoding='utf-8-sig')
    for arm in sorted(need):
        mine = {name: p for name, p in parsed.items() if p[0] == arm}
        modes = tuple(m for m in ('full', 'tiled') if any(p[1] == m for p in mine.values()))
        refined = any(p[2] == 'refined' for p in mine.values())
        started = time.time()
        configs, _, n = cs.predict_split({arm: models[arm]}, args.data, SPLIT, system if refined else None,
                                         refine_cfg, classifier, modes, args.limit)
        seconds = time.time() - started
        for other, images in configs.items():                      # every configuration this pass computed
            save_predictions(args.out / 'predictions' / f'{other}.json.gz', other, images,
                             {'device': args.device, 'limit': args.limit})
        for name in mine:
            images = configs[name]
            source = 'valid_report.json (Colab)'
            thresholds = (report or {}).get('count_thresholds', {}).get(name)
            if thresholds is None:
                thresholds, source = tl.count_thresholds(images, cs.CLASS_NAMES), 'chosen here on valid'
            outcomes = write_gallery(name, images, thresholds, image_dir, args.out / name)
            local = tl.coco_evaluate(images, cs.CLASS_NAMES, max_dets=100)['segm']
            colab = next((r for r in (report or {}).get('rows', []) if r['config'] == name), None)
            summary = {'config': name, 'split': SPLIT, 'n_photos': n, 'count_thresholds': thresholds,
                       'thresholds_from': source, 'outcomes': outcomes,
                       'this_run': {'device': args.device, 'torch': torch.__version__, 'python': platform.python_version(),
                                    'seconds_per_photo_all_configs_of_arm': round(seconds / max(n, 1), 2),
                                    'mask_mAP50': local['mAP50'], 'mask_mAP50_95': local['mAP50_95'],
                                    'CCN_mask_AP50': local['per_class']['CCN']['AP50'],
                                    'FEMALE_mask_AP50': local['per_class']['FEMALE-CCN']['AP50']},
                       'colab': None if colab is None else {k: colab[k] for k in ('mask_mAP50', 'mask_mAP50_95',
                                                                                  'CCN_mask_AP50', 'FEMALE_mask_AP50')},
                       'note': 'CPU float32 here vs T4 float16 on Colab: scores can differ slightly, so a detection '
                               'near a count threshold may switch between counted and not counted.'}
            (args.out / name / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
            print(json.dumps({k: summary[k] for k in ('config', 'outcomes', 'this_run', 'colab')}, indent=1))


if __name__ == '__main__':
    main()
