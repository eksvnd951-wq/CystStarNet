"""Review list of possibly unlabelled objects (label omissions) for the user to check in Roboflow. Labels are never
changed here.

Why (2026-11-13): on valid, 116 of the 126 detections that arm B counts but no label matches (92 %) overlap no
label at all, and most of their crops look like whole females or cysts. Unlabelled objects in train are taught as
background, which would lower the scores of similar real objects (42 of B's 49 missed cysts were found but scored
below the count threshold).

A candidate is a counted detection (score >= the model's per-class count threshold, chosen on valid) of CystStarNet
B or YOLOv8s-seg 1280 that overlaps no label (mask IoU < 0.1 with every label). Candidates of the two models that
overlap (IoU >= 0.3) are one item. Train predictions are made here on this PC (B coarse masks, YOLO as on Colab)
and saved; valid uses the saved predictions. Test is not touched.

Two more things to check are drawn on the same photos, so one picture per photo shows everything:
cyst labels that neither model finds as any object (no counted detection of either class at mask IoU >= 0.3,
the same-object overlap used above: "is this a cyst?"), and the train/valid items of the earlier fix list (``ccn_v3_review/roboflow_fix_list.csv``).

Output: ``omission_candidates.csv`` (best first) with crop sheets, ``sheet_unfound_cyst_*.jpg``, and for the work
in Roboflow ``by_photo/<split>/<photo>.jpg`` (labels thin and white, candidates thick with their number, unfound
cyst labels dashed amber, fix-list items circled green) with ``review_by_photo.csv`` in photo order. Decisions
already typed into a CSV are kept when the tool runs again.

    python tools/ccn_omission_candidates.py --data ../CCN-4-full --out results_v4/ccn_omission_review
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v4 import ccn_gallery as cg                              # noqa: E402
from cyststar_v4 import ccn_star as cs                                 # noqa: E402
from cyststar_v4 import tiling as tl                                   # noqa: E402

NAMES = cs.CLASS_NAMES
KOREAN = {0: '시스트(CCN)', 1: '암컷(FEMALE)'}
DRIVE = Path('H:/내 드라이브')
B_WEIGHTS = DRIVE / 'CCN_CystStarNet/runs/star/B_twoclass/base/base_best.pt'
YOLO_WEIGHTS = DRIVE / 'CCN_Tiling/runs/yolo/full1280/weights/best.pt'
SAVED_VALID = {'B': ('results_v4/ccn_star_gallery/predictions/B_full_refined.json.gz', 'B_full_refined'),
               'Y': ('results_v4/ccn_yolo_agnostic/predictions/YOLOv8s_full1280.json.gz', 'full1280')}
TRAIN_CONFIG = {'B': 'B_full_coarse', 'Y': 'full1280'}
NO_LABEL_IOU, SAME_OBJECT_IOU, EDGE_PX = .1, .3, 3
FIX_LIST = Path('results_v4/ccn_v3_review/roboflow_fix_list.csv')
AMBER, GREEN = (255, 170, 0), (0, 160, 70)
UNFOUND_KIND, UNFOUND_TEXT = '씨스트 라벨 확인', '두 모델 모두 못 찾음: 씨스트 맞나요?'
CSV_NAMES = ('omission_candidates.csv', 'omission_by_photo.csv', 'review_by_photo.csv')


def predict_train(data, out, log=print):
    """B (coarse, full photo) and YOLOv8s full1280 detections on every train photo; saved, reused when present."""
    paths = {key: out / 'predictions' / f'{key}_train.json.gz' for key in ('B', 'Y')}
    if all(p.is_file() for p in paths.values()):
        return {key: cg.load_predictions(p)[1] for key, p in paths.items()}
    from ultralytics import YOLO
    from cyststar_v4 import ccn_yolo as cy
    model_b, cfg_b, _ = cs.load_mc(B_WEIGHTS, device='cpu')
    yolo = YOLO(str(YOLO_WEIGHTS))
    ds = cs.MultiClassCystDataset(data, 'train')
    out_b, out_y = [], []
    started = time.time()
    for index, record in enumerate(ds.records):
        rgb = ds.read_rgb(index)
        entry = {'id': record['image_id'], 'file': record['file_name'], 'width': record['width'],
                 'height': record['height'], 'gt': ds.gt_polygons(index)}
        coarse = cs.collect_candidates_any(model_b, rgb, cfg_b, record['image_id'], 'full')
        out_b.append({**entry, 'dets': cs.class_detections(coarse)})
        out_y.append({**entry, 'dets': cy.predict_photo(yolo, record['image_path'], 'full1280')})
        if log and (index + 1) % 10 == 0:
            log(f'train {index + 1}/{len(ds)} photos, {(time.time() - started) / (index + 1):.1f} s/photo')
    cg.save_predictions(paths['B'], 'B_full_coarse', out_b, extra={'split': 'train', 'weights': str(B_WEIGHTS)})
    cg.save_predictions(paths['Y'], 'YOLOv8s_full1280', out_y, extra={'split': 'train', 'weights': str(YOLO_WEIGHTS)})
    return {'B': out_b, 'Y': out_y}


def unlabelled(im, thresholds):
    """Counted detections overlapping no label, one per object (same-model duplicates merged): (det, rle) list."""
    from pycocotools import mask as mask_utils
    h, w = im['height'], im['width']
    dets = [d for d in cg.counted(im['dets'], thresholds)]
    rles = [tl.det_rle(d, h, w) for d in dets]
    keep = [k for k, r in enumerate(rles) if r is not None]
    dets, rles = [dets[k] for k in keep], [rles[k] for k in keep]
    labels = [tl.polygon_rle(p, h, w) for _, p in im['gt'] if len(p) >= 3]
    if dets and labels:
        iou = np.asarray(mask_utils.iou(rles, labels, [0] * len(labels)), float).reshape(len(dets), len(labels))
        free = iou.max(1) < NO_LABEL_IOU
    else:
        free = np.ones(len(dets), bool)
    out = []
    for k in sorted(np.flatnonzero(free), key=lambda k: -dets[k]['score']):
        if out and max(np.asarray(mask_utils.iou([rles[k]], [r for _, r in out], [0] * len(out)), float).ravel()) >= .5:
            continue
        out.append((dets[k], rles[k]))
    return out


def candidates(split, by_model, thresholds):
    """One item per possibly unlabelled object: both models' class and score where they agree on the object."""
    from pycocotools import mask as mask_utils
    items = []
    photos = {im['file']: im for im in by_model['B']}
    for file, im_b in sorted(photos.items()):
        im_y = next(im for im in by_model['Y'] if im['file'] == file)
        found_b, found_y = unlabelled(im_b, thresholds['B']), unlabelled(im_y, thresholds['Y'])
        used = set()
        for det, rle in found_b:
            item = {'split': split, 'photo': file, 'im': im_b, 'rle': rle, 'B': det, 'Y': None}
            if found_y:
                iou = np.asarray(mask_utils.iou([rle], [r for _, r in found_y], [0] * len(found_y)), float).ravel()
                j = int(iou.argmax())
                if iou[j] >= SAME_OBJECT_IOU and j not in used:
                    used.add(j)
                    item['Y'] = found_y[j][0]
            items.append(item)
        for j, (det, rle) in enumerate(found_y):
            if j not in used:
                items.append({'split': split, 'photo': file, 'im': im_y, 'rle': rle, 'B': None, 'Y': det})
    for item in items:
        scores = [d['score'] for d in (item['B'], item['Y']) if d is not None]
        item['max_score'] = max(scores)
        cls = [d['cls'] for d in (item['B'], item['Y']) if d is not None]
        item['cls'] = max(set(cls), key=cls.count) if len(set(cls)) == 1 else (item['B'] or item['Y'])['cls']
        item['agree'] = item['B'] is not None and item['Y'] is not None
    return sorted(items, key=lambda it: (-int(it['agree']), -it['max_score']))


def unfound_cysts(split, by_model, thresholds):
    """Cyst labels that neither model finds as an object: no counted detection of either class overlaps them
    (mask IoU >= ``SAME_OBJECT_IOU``; looser than 0.5 so a found cyst with a poor coarse mask is not listed)."""
    from pycocotools import mask as mask_utils
    items = []
    other = {im['file']: im for im in by_model['Y']}
    for im in sorted(by_model['B'], key=lambda im: im['file']):
        h, w = im['height'], im['width']
        counted = []
        for key, source in (('B', im), ('Y', other[im['file']])):
            rles = [tl.det_rle(d, h, w) for d in cg.counted(source['dets'], thresholds[key])]
            counted += [r for r in rles if r is not None]
        for g, (cls, polygon) in enumerate(im['gt']):
            if int(cls) != 0 or len(polygon) < 3:
                continue
            rle = tl.polygon_rle(polygon, h, w)
            if float(mask_utils.area(rle)) <= 0:
                continue
            if not counted or float(np.asarray(mask_utils.iou(counted, [rle], [0]), float).max()) < SAME_OBJECT_IOU:
                items.append({'split': split, 'photo': im['file'], 'im': im, 'rle': rle, 'label': g})
    return items


def fix_list_marks(path=FIX_LIST):
    """Train/valid rows of the earlier Roboflow fix list by (split, photo name); its test rows stay in that list."""
    marks = {}
    if Path(path).is_file():
        with open(path, newline='', encoding='utf-8-sig') as handle:
            for r in csv.DictReader(handle):
                if r['session_split'] in ('train', 'valid'):
                    marks.setdefault((r['session_split'], r['photo']), []).append(r)
    return marks


def kept_decisions(out):
    """Decisions a person typed into an earlier CSV, by (split, photo, x %, y %, suggestion)."""
    kept = {}
    for name in CSV_NAMES:
        if (out / name).is_file():
            with open(out / name, newline='', encoding='utf-8-sig') as handle:
                for r in csv.DictReader(handle):
                    if (r.get('decision') or '').strip():
                        kept[(r['session_split'], r['photo'], float(r['x_pct']), float(r['y_pct']), r['suggestion'])] = r['decision']
    return kept


def photo_overlay(rgb, gt, members, unfound, fixes, title):
    """The photo with its labels (thin, white), omission candidates (thick, class colour, numbered; * = both
    models), cyst labels no model finds (dashed amber) and fix-list items (green circle)."""
    from PIL import Image, ImageDraw
    height, width = rgb.shape[:2]
    scale = max(width / 1024, 1.)
    size, pad = int(round(10 * scale)), int(round(4 * scale))
    font, band = cg._font(size), 2 * size + 4 * pad
    canvas = Image.new('RGB', (width, height + band), (255, 255, 255))
    canvas.paste(Image.fromarray(rgb), (0, band))
    draw = ImageDraw.Draw(canvas)
    thin, thick = max(1, int(round(scale))), max(2, int(round(2 * scale)))

    def tag(x, y, text, colour):                                 # above the object, kept inside the picture
        cg._tag(draw, min(max(x, 0), width - 7 * size), max(band, y + band - size - 2 * pad), text, colour, font)

    for _, polygon in gt:
        if len(polygon) >= 3:
            points = [(float(x), float(y) + band) for x, y in np.asarray(polygon, float)]
            draw.line(points + points[:1], fill=(255, 255, 255), width=thin)
    for item, row in unfound:
        polygon = np.asarray(gt[item['label']][1], float)
        cg._dashed(draw, [(x, y + band) for x, y in polygon], AMBER, thick)
        tag(polygon[:, 0].min(), polygon[:, 1].min(), f"{row['no']} cyst?", AMBER)
    for item, row in members:
        for polygon in cg.outline(item['rle']):
            points = [(x, y + band) for x, y in polygon]
            draw.line(points + points[:1], fill=cg.CLASS_RGB[item['cls']], width=thick)
    for item, row in members:
        x, y, _, _ = cg._box(item['rle'])
        tag(x, y, f"#{row['no']} {cg.SHORT[item['cls']]}{'*' if item['agree'] else ''}", cg.CLASS_RGB[item['cls']])
    radius = int(round(22 * scale))
    for row in fixes:
        cx, cy = float(row['x_pct']) / 100 * width, float(row['y_pct']) / 100 * height
        draw.ellipse([cx - radius, cy + band - radius, cx + radius, cy + band + radius], outline=GREEN, width=thick)
        tag(cx - radius, cy - radius, row['no'], GREEN)
    draw.text((pad, pad), title, fill=(0, 0, 0), font=font)
    x, y = pad, 2 * pad + size
    for text, colour, line in (('label now (not changed)', (150, 150, 150), thin),
                               ('no label: cyst? (C)', cg.CLASS_RGB[0], thick),
                               ('no label: female? (F)', cg.CLASS_RGB[1], thick), ('* = both models', None, 0),
                               ('cyst label no model finds', AMBER, thick), ('earlier fix list', GREEN, thick)):
        if colour is not None:
            draw.line([(x, y + size // 2), (x + 2 * size, y + size // 2)], fill=colour, width=line + 1)
            x += 2 * size + pad
        draw.text((x, y), text, fill=(0, 0, 0), font=font)
        x += int(draw.textlength(text, font=font)) + 4 * pad
    return canvas


def _stem(file_name):
    """The capture name as Roboflow shows it: the built train set appends _a0 to originals."""
    return re.sub(r'_a\d+$', '', Path(file_name).stem)


def _place(item):
    """Position columns of one item from its mask box."""
    im = item['im']
    x, y, w, h = cg._box(item['rle'])
    edge = x <= EDGE_PX or y <= EDGE_PX or x + w >= im['width'] - EDGE_PX or y + h >= im['height'] - EDGE_PX
    return {'x_pct': round(100 * (x + w / 2) / im['width'], 1), 'y_pct': round(100 * (y + h / 2) / im['height'], 1),
            'width_px': round(w), 'height_px': round(h), 'photo_edge': 'yes' if edge else 'no'}


def _sheets(groups, data, out, caption, border):
    """Crop sheets: ``groups`` = {sheet: [(item, row)]}; photos are read one at a time."""
    from PIL import Image
    cache = {}
    for sheet, members in groups.items():
        tiles, captions, borders = [], [], []
        for item, row in members:
            key = (item['split'], item['photo'])
            if key not in cache:
                cache.clear()
                with Image.open(Path(data) / item['split'] / 'images' / item['photo']) as image:
                    cache[key] = np.asarray(image.convert('RGB'))
            colour = border(item)
            tiles.append(cg.crop_tile(cache[key], cg.outline(item['rle']), cg._box(item['rle']), colour))
            captions.append(caption(item, row))
            borders.append(colour)
        cg.contact_sheet(tiles, captions, borders).save(out / f'{sheet}.jpg', quality=90)


def write(items, unfound, fixes, data, out, per_sheet=120):
    """CSVs, crop sheets and one picture per photo. Returns (candidate rows, unfound rows, fix rows, photos)."""
    from PIL import Image
    kept = kept_decisions(out)
    keep = lambda row: kept.get((row['session_split'], row['photo'], float(row['x_pct']), float(row['y_pct']),  # noqa: E731
                                 row['suggestion']), '')
    fmt = lambda d: '-' if d is None else f"{cg.SHORT[d['cls']]} {d['score']:.2f}"   # noqa: E731
    rows, sheets, seen = [], {}, {}
    for no, item in enumerate(items, 1):
        seen[item['split']] = seen.get(item['split'], 0) + 1
        sheet = f"sheet_{item['split']}_{(seen[item['split']] - 1) // per_sheet + 1}"
        row = {'no': no, 'photo': _stem(item['photo']), 'kind': '라벨 없음', 'suggestion': f"{KOREAN[item['cls']]} 추가?",
               'both_models': 'yes' if item['agree'] else 'no', 'CystStarNet': fmt(item['B']), 'YOLOv8s': fmt(item['Y']),
               **_place(item), 'session_split': item['split'], 'sheet': sheet, 'decision': ''}
        row['decision'] = keep(row)
        rows.append(row)
        sheets.setdefault(sheet, []).append((item, row))
    unfound = sorted(unfound, key=lambda it: (it['split'] != 'valid', it['photo'], it['label']))
    unfound_rows, unfound_sheets, seen = [], {}, {}
    for k, item in enumerate(unfound, 1):
        seen[item['split']] = seen.get(item['split'], 0) + 1
        sheet = f"sheet_unfound_cyst_{item['split']}_{(seen[item['split']] - 1) // per_sheet + 1}"
        row = {'no': f'M{k}', 'photo': _stem(item['photo']), 'kind': UNFOUND_KIND, 'suggestion': UNFOUND_TEXT,
               'both_models': 'yes', 'CystStarNet': '-', 'YOLOv8s': '-', **_place(item),
               'session_split': item['split'], 'sheet': sheet, 'decision': ''}
        row['decision'] = keep(row)
        unfound_rows.append(row)
        unfound_sheets.setdefault(sheet, []).append((item, row))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'omission_candidates.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _sheets(sheets, data, out, lambda item, row: f"#{row['no']} {row['photo'][-6:]} {'both' if item['agree'] else ''}\n"
                                                 f"S {row['CystStarNet']} | Y {row['YOLOv8s']}",
            lambda item: cg.CLASS_RGB[item['cls']])
    _sheets(unfound_sheets, data, out, lambda item, row: f"{row['no']} {row['photo'][-6:]}\nlabel: cyst", lambda item: AMBER)
    # one picture per photo and every row in photo order, for the work in Roboflow
    photos = {}
    for kind, pairs in (('members', zip(items, rows)), ('unfound', zip(unfound, unfound_rows))):
        for item, row in pairs:
            photo = photos.setdefault((item['split'], row['photo']), {'file': item['photo'], 'gt': item['im']['gt']})
            photo.setdefault(kind, []).append((item, row))
    fix_rows = []
    for key, marks in sorted(fixes.items()):
        if key not in photos:
            continue                                             # nothing else to check there: the old sheets cover it
        for r in marks:
            row = {'no': f"fix-{r['no']}", 'photo': key[1], 'kind': r['kind'], 'suggestion': r['suggestion'] or r['note'],
                   'both_models': '', 'CystStarNet': '', 'YOLOv8s': '', 'x_pct': float(r['x_pct']), 'y_pct': float(r['y_pct']),
                   'width_px': '', 'height_px': '', 'photo_edge': '', 'session_split': key[0], 'sheet': 'roboflow_fix_sheet',
                   'decision': ''}
            row['decision'] = keep(row)
            photos[key].setdefault('fixes', []).append(row)
            fix_rows.append(row)
    with open(out / 'review_by_photo.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for key in sorted(photos, key=lambda k: (k[0] != 'valid', k[1])):           # valid first: it is scored first
            p = photos[key]
            mine = [row for _, row in p.get('members', [])] + [row for _, row in p.get('unfound', [])] + p.get('fixes', [])
            writer.writerows(sorted(mine, key=lambda r: (r['y_pct'], r['x_pct'])))
    for (split, name), p in sorted(photos.items()):
        with Image.open(Path(data) / split / 'images' / p['file']) as image:
            rgb = np.asarray(image.convert('RGB'))
        members, missing, marks = p.get('members', []), p.get('unfound', []), p.get('fixes', [])
        title = (f'{name}  ({split})   no label: {len(members)} (both models {sum(item["agree"] for item, _ in members)})'
                 f'   cyst label not found: {len(missing)}   fix list: {len(marks)}')
        target = out / 'by_photo' / split / f'{name}.jpg'
        target.parent.mkdir(parents=True, exist_ok=True)
        photo_overlay(rgb, p['gt'], members, missing, marks, title).save(target, quality=85)
    if (out / 'omission_by_photo.csv').is_file():
        (out / 'omission_by_photo.csv').unlink()                 # earlier name of review_by_photo.csv, made by this tool
    return rows, unfound_rows, fix_rows, len(photos)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_omission_review'))
    parser.add_argument('--star-report', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/valid_report.json'))
    parser.add_argument('--yolo-report', type=Path, default=Path('results_v4/colab_ccn/7363083f0f9b/reports/valid_report.json'))
    args = parser.parse_args(argv)
    star = json.loads(args.star_report.read_text(encoding='utf-8'))
    yolo = json.loads(args.yolo_report.read_text(encoding='utf-8'))
    ds_valid = cs.MultiClassCystDataset(args.data, 'valid')
    labels = {r['file_name']: ds_valid.gt_polygons(i) for i, r in enumerate(ds_valid.records)}
    valid = {}
    for key, (path, _) in SAVED_VALID.items():
        _, images = cg.load_predictions(path)
        for im in images:
            im['gt'] = labels[im['file']]
        valid[key] = images
    train = predict_train(args.data, args.out)
    items, unfound, cyst_labels = [], [], {}
    for split, by_model, configs in (('valid', valid, {k: c for k, (_, c) in SAVED_VALID.items()}),
                                     ('train', train, TRAIN_CONFIG)):
        thresholds = {'B': star['count_thresholds'][configs['B']], 'Y': yolo[configs['Y']]['count_thresholds']}
        found = candidates(split, by_model, thresholds)
        print(split, len(found), 'candidates;', sum(it['agree'] for it in found), 'found by both models;',
              {KOREAN[c]: sum(it['cls'] == c for it in found) for c in (0, 1)})
        items += found
        missing = unfound_cysts(split, by_model, thresholds)
        cyst_labels[split] = sum(int(c) == 0 for im in by_model['B'] for c, _ in im['gt'])
        print(split, len(missing), 'of', cyst_labels[split], 'cyst labels are found by neither model')
        unfound += missing
    rows, unfound_rows, fix_rows, n_photos = write(items, unfound, fix_list_marks(), args.data, args.out)
    by_split = lambda rs: {s: sum(r['session_split'] == s for r in rs) for s in ('train', 'valid')}  # noqa: E731
    summary = {'n': len(rows), 'by_split': by_split(rows), 'both_models': sum(r['both_models'] == 'yes' for r in rows),
               'unfound_cyst_labels': by_split(unfound_rows), 'cyst_labels': cyst_labels,
               'fix_list_rows_drawn': by_split(fix_rows), 'photos_with_a_picture': n_photos,
               'rule': f'counted detection (per-class count threshold chosen on valid) with mask IoU < {NO_LABEL_IOU} '
                       f'to every label; B and YOLO items merged at IoU >= {SAME_OBJECT_IOU}; test not used',
               'unfound_rule': 'cyst label with no counted detection of either class from either model at mask IoU >= '
                               f'{SAME_OBJECT_IOU}',
               'thresholds': {'B_valid': star['count_thresholds']['B_full_refined'],
                              'B_train_coarse': star['count_thresholds']['B_full_coarse'],
                              'YOLO': yolo['full1280']['count_thresholds']}}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
