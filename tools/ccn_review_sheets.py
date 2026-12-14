"""Numbered review sheets of possibly unlabelled objects, pooled over every model, for the user's yes/no by number.

Pool (as in pooled relevance judging): every counted detection of every listed system that touches no current label
(mask IoU < 0.1), merged across systems when they mark the same object (IoU >= 0.3); plus the places where an
overlapping photo of the same session carries a label and this photo has none (``ccn_label_propagation``; labels
only, no model). Places the user already judged "not an object" are left out, so nothing is asked twice.
Items are grouped by the class the systems (or the other photo) give them: one batch per split and class.
Nothing is changed here: sheets, a CSV and the item file (number -> photo, mask) are written.

    python tools/ccn_review_sheets.py --data ../CCN-5-reviewed --split valid --batch valid-2 \
        --decisions results_v4/ccn_label_decisions/decisions.json --out results_v4/ccn_label_decisions
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_label_propagation as lp                                   # noqa: E402

NAMES = list(cs.CLASS_NAMES)
KOREAN = {0: '씨스트', 1: '암컷'}
VALID = {'B': 'results_v4/colab_ccn_star/8392e04125b5/predictions/B_full_refined_valid.json.gz',
         'Bt': 'results_v4/ccn_tta_valid/predictions/Btta_full_refined.json.gz',
         'B2': 'results_v4/colab_ccn_star/8392e04125b5/predictions/B2_full_refined_valid.json.gz',
         'A': 'results_v4/ccn_star_gallery/predictions/A_full_refined_dual.json.gz',
         'Y': 'results_v4/ccn_yolo_agnostic/predictions/YOLOv8s_full1280.json.gz',
         'T': 'results_v4/ccn_yolo_agnostic/predictions/YOLOv8s_tiles1024.json.gz'}
TRAIN = {'B': 'results_v4/ccn_omission_review/predictions/B_train.json.gz',
         'Y': 'results_v4/ccn_omission_review/predictions/Y_train.json.gz'}
# count thresholds on the labels as exported (the lower of the v5 and the reviewed-valid choice is used for valid)
THRESHOLDS = {'B': {'CCN': .34, 'FEMALE-CCN': .38}, 'Bt': {'CCN': .31, 'FEMALE-CCN': .39},
              'B2': {'CCN': .29, 'FEMALE-CCN': .42}, 'A': {'CCN': .31, 'FEMALE-CCN': .37},
              'Y': {'CCN': .45, 'FEMALE-CCN': .45}, 'T': {'CCN': .24, 'FEMALE-CCN': .31}}
TRAIN_THRESHOLDS = {'B': {'CCN': .37, 'FEMALE-CCN': .42}, 'Y': {'CCN': .58, 'FEMALE-CCN': .5}}
TILE, HALF, PAIRS, PER_SHEET = 150, 62, 5, 45


def font(size):
    for name in ('malgunbd.ttf', 'malgun.ttf', 'arialbd.ttf', 'arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def rle_of(polygon, h, w):
    return tl.polygon_rle(np.asarray(polygon, float), h, w)


def pooled(split, data, systems, thresholds, judged_other):
    """Items {photo, cls, score, rle, systems, votes} of one split: unlabelled counted detections, merged over systems."""
    ds = cs.MultiClassCystDataset(data, split)
    labels = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    sizes = {r['file_name']: (r['height'], r['width']) for r in ds.records}
    per_photo = {}
    for key, path in systems.items():
        _, images = cg.load_predictions(path)
        for im in images:
            h, w = sizes[im['file']]
            gt = [rle_of(p, h, w) for _, p in labels[im['file']] if len(p) >= 3]
            for d in cg.counted(im['dets'], thresholds[key]):
                r = tl.det_rle(d, h, w)
                if r is None or float(mask_utils.area(r)) <= 0:
                    continue
                if gt and float(np.asarray(mask_utils.iou([r], gt, [0] * len(gt))).max()) >= .1:
                    continue
                per_photo.setdefault(im['file'], []).append({'system': key, 'cls': int(d['cls']), 'score': float(d['score']), 'rle': r})
    items = []
    for photo, dets in sorted(per_photo.items()):
        h, w = sizes[photo]
        other = [rle_of(p, h, w) for p in judged_other.get(photo, [])]
        clusters = []
        for d in sorted(dets, key=lambda d: (list(systems).index(d['system']), -d['score'])):
            if other and float(np.asarray(mask_utils.iou([d['rle']], other, [0] * len(other))).max()) >= .3:
                continue
            for c in clusters:
                if float(np.asarray(mask_utils.iou([d['rle']], [c['rle']], [0])).max()) >= .3:
                    c['members'].append(d)
                    break
            else:
                clusters.append({'rle': d['rle'], 'members': [d]})
        for c in clusters:
            votes = [m['cls'] for m in c['members']]
            cls = 0 if votes.count(0) >= votes.count(1) else 1
            items.append({'split': split, 'photo': photo, 'cls': cls, 'score': max(m['score'] for m in c['members']),
                          'rle': c['rle'], 'systems': sorted({m['system'] for m in c['members']}),
                          'votes': [votes.count(0), votes.count(1)], 'cross_photo': None, 'size': (h, w)})
    return items, labels, sizes


def cross_photo(split, data, splits_json):
    """Places where another photo of the session has a label and this photo has none: (photo, class, warped polygon)."""
    groups = json.loads(Path(splits_json).read_text(encoding='utf-8'))['groups']
    ds = cs.MultiClassCystDataset(data, split)
    index = {lp.stem_of(r['file_name']): i for i, r in enumerate(ds.records)}
    orb, matcher = cv2.ORB_create(4000), cv2.BFMatcher(cv2.NORM_HAMMING)
    out = []
    for key, g in sorted(groups.items()):
        if g['split'] != split:
            continue
        stems = sorted({lp.stem_of(n) for n in g['file_names']} & set(index))
        feats = {s: lp.features(Path(data) / split / 'images' / ds.records[index[s]]['file_name'], orb) for s in stems}
        labels = {s: ds.gt_polygons(index[s]) for s in stems}
        for i, sa in enumerate(stems):
            for sb in stems[i + 1:]:
                H, _ = lp.homography(feats[sa], feats[sb], matcher)
                if H is None:
                    continue
                forward = lp.outcomes(labels[sa], labels[sb], H, feats[sb]['size'])
                if sum(best >= lp.VERIFIED_IOU for *_, best, _ in forward) < lp.MIN_VERIFIED:
                    continue
                backward = lp.outcomes(labels[sb], labels[sa], np.linalg.inv(H), feats[sa]['size'])
                for src, dst, results in ((sa, sb, forward), (sb, sa, backward)):
                    for k, c, warped, best, _ in results:
                        if best < .1:                       # no label at all at the place in the other photo
                            out.append({'photo': ds.records[index[dst]]['file_name'], 'cls': int(c), 'polygon': warped,
                                        'source': f'{src}#{k}'})
    return out


def merge_cross(items, cross, sizes, judged_other):
    """Attach cross-photo evidence to pooled items at the same place; places no system marked become items too."""
    by_photo = {}
    for it in items:
        by_photo.setdefault(it['photo'], []).append(it)
    for c in cross:
        h, w = sizes[c['photo']]
        r = rle_of(c['polygon'], h, w)
        if float(mask_utils.area(r)) <= 0:
            continue
        other = [rle_of(p, h, w) for p in judged_other.get(c['photo'], [])]
        if other and float(np.asarray(mask_utils.iou([r], other, [0] * len(other))).max()) >= .3:
            continue
        here = by_photo.setdefault(c['photo'], [])
        hit = None
        if here:
            iou = np.asarray(mask_utils.iou([r], [it['rle'] for it in here], [0] * len(here)), float).ravel()
            if iou.max() >= .3:
                hit = here[int(iou.argmax())]
        if hit is None:
            hit = {'split': items[0]['split'] if items else '', 'photo': c['photo'], 'cls': c['cls'], 'score': 0., 'rle': r,
                   'systems': [], 'votes': [0, 0], 'cross_photo': None, 'size': (h, w)}
            here.append(hit)
            items.append(hit)
        if hit['cross_photo'] is None:
            hit['cross_photo'] = {'cls': c['cls'], 'sources': [c['source']]}
        else:
            hit['cross_photo']['sources'].append(c['source'])
    return items


def pair(rgb, rle, number, tag):
    polygons = cg.outline(rle)
    pts = np.concatenate([np.asarray(p, float) for p in polygons])
    cx, cy = (pts.min(0) + pts.max(0)) / 2
    x0, y0 = int(max(cx - HALF, 0)), int(max(cy - HALF, 0))
    x1, y1 = int(min(cx + HALF, rgb.shape[1])), int(min(cy + HALF, rgb.shape[0]))
    plain = Image.fromarray(rgb[y0:y1, x0:x1]).resize((TILE, TILE), Image.LANCZOS)
    marked = plain.copy()
    draw = ImageDraw.Draw(marked)
    sx, sy = TILE / max(x1 - x0, 1), TILE / max(y1 - y0, 1)
    for p in polygons:
        q = [((x - x0) * sx, (y - y0) * sy) for x, y in np.asarray(p, float)]
        draw.line(q + q[:1], fill=(236, 0, 140), width=2)
    out = Image.new('RGB', (2 * TILE + 2, TILE + 26), (255, 255, 255))
    out.paste(plain, (0, 26))
    out.paste(marked, (TILE + 2, 26))
    draw = ImageDraw.Draw(out)
    draw.text((4, 0), str(number), fill=(0, 0, 0), font=font(20))
    if tag:
        draw.text((70, 4), tag, fill=(0, 110, 60), font=font(14))
    return out


def write_batch(batch, items, default, image_dir, out, title, ask):
    items = [it for it in items if cg.outline(it['rle'])]
    for n, it in enumerate(items, 1):
        it['no'] = n
    cache, names = {}, []
    for start in range(0, len(items), PER_SHEET):
        part = items[start:start + PER_SHEET]
        tiles = []
        for it in part:
            if it['photo'] not in cache:
                if len(cache) > 10:
                    cache.pop(next(iter(cache)))
                cache[it['photo']] = np.asarray(Image.open(image_dir / it['photo']).convert('RGB'))
            cross = it['cross_photo']
            tag = f"이웃 사진: {KOREAN[cross['cls']]}" if cross else ''
            tiles.append(pair(cache[it['photo']], it['rle'], it['no'], tag))
        width, height = tiles[0].size
        rows = (len(tiles) + PAIRS - 1) // PAIRS
        head = 70
        sheet = Image.new('RGB', (PAIRS * (width + 12), head + rows * (height + 8)), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        page = f'{start // PER_SHEET + 1}/{(len(items) + PER_SHEET - 1) // PER_SHEET}'
        draw.text((6, 6), f'[{batch}] {title}  ({part[0]["no"]}–{part[-1]["no"]}번, {page})', fill=(0, 0, 0), font=font(22))
        draw.text((6, 38), ask, fill=(0, 0, 0), font=font(17))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % PAIRS) * (width + 12), head + (k // PAIRS) * (height + 8)))
        name = f'{batch}_sheet_{start // PER_SHEET + 1}.jpg'
        sheet.save(out / name, quality=90)
        names.append(name)
    payload = []
    for it in items:
        counts = it['rle']['counts']
        payload.append({'no': it['no'], 'split': it['split'], 'photo': it['photo'], 'score': round(it['score'], 4),
                        'systems': it['systems'], 'votes': it['votes'], 'cross_photo': it['cross_photo'],
                        'rle': {'size': [int(v) for v in it['rle']['size']],
                                'counts': counts.decode('ascii') if isinstance(counts, bytes) else counts}})
    (out / f'{batch}_items.json').write_text(json.dumps(payload), encoding='utf-8')
    with open(out / f'{batch}_items.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['no', 'photo', 'x_pct', 'y_pct', 'model_score', 'found_by', 'label_in_overlapping_photo'])
        for it in items:
            box = mask_utils.toBbox(it['rle'])
            h, w = it['size']
            writer.writerow([it['no'], it['photo'], round(100 * (box[0] + box[2] / 2) / w, 1), round(100 * (box[1] + box[3] / 2) / h, 1),
                             round(it['score'], 2), ' '.join(it['systems']), '' if not it['cross_photo'] else KOREAN[it['cross_photo']['cls']]])
    return {'batch': batch, 'items': len(items), 'default': default, 'sheets': names,
            'with_label_in_overlapping_photo': sum(it['cross_photo'] is not None for it in items),
            'found_by_no_model': sum(not it['systems'] for it in items)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('valid', 'train'), required=True)
    parser.add_argument('--batch', required=True, help='batch id prefix, e.g. valid-2')
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--splits-json', type=Path, default=Path('results_v4/ccn_v3_split/splits_balanced.json'))
    parser.add_argument('--classes', default='cyst,female')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    judged_other = {}
    for b in json.loads(args.decisions.read_text(encoding='utf-8'))['batches']:
        listed = {int(n) for n in b.get('other', [])}
        for it in json.loads((root / b['items']).read_text(encoding='utf-8')):
            if int(it['no']) in listed:
                r = dict(it['rle'])
                r['counts'] = r['counts'].encode('ascii')
                poly = max(cg.outline(r), key=len)
                judged_other.setdefault(it['photo'], []).append(np.asarray(poly, float))
    systems, thresholds = (VALID, THRESHOLDS) if args.split == 'valid' else (TRAIN, TRAIN_THRESHOLDS)
    items, labels, sizes = pooled(args.split, args.data, systems, thresholds, judged_other)
    n_pooled = len(items)
    items = merge_cross(items, cross_photo(args.split, args.data, args.splits_json), sizes, judged_other)
    for it in items:
        it['split'] = args.split
        if it['cross_photo'] is not None and not it['systems']:
            it['cls'] = it['cross_photo']['cls']
    summary = {'split': args.split, 'data': str(args.data), 'pooled_from_models': n_pooled, 'total_items': len(items), 'batches': []}
    wanted = args.classes.split(',')
    image_dir = args.data / args.split / 'images'
    for suffix, (cls, name, ask) in enumerate((
            (0, 'cyst', '씨스트가 아닌 번호만 알려 주세요: 암컷인 번호 / 기타(입자 등)인 번호. 나머지는 씨스트로 넣습니다.'),
            (1, 'female', '암컷이 아닌 번호만 알려 주세요: 씨스트인 번호 / 기타(입자 등)인 번호. 나머지는 암컷으로 넣습니다.'))):
        if name not in wanted:
            continue
        part = sorted((it for it in items if it['cls'] == cls),
                      key=lambda it: (-int(it['cross_photo'] is not None and bool(it['systems'])), -len(it['systems']), -it['score']))
        if not part:
            continue
        batch = f'{args.batch}{"ab"[suffix]}' if len(wanted) > 1 else args.batch
        title = f'{args.split}: 라벨이 없는데 모델이 {KOREAN[cls]}라고 했거나 이웃 사진에 {KOREAN[cls]} 라벨이 있는 곳 {len(part)}개'
        summary['batches'].append(write_batch(batch, part, name, image_dir, args.out, title, ask))
    (args.out / f'{args.batch}_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
