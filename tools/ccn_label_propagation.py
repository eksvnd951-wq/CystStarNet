"""Cross-photo label check: review candidates from overlapping photos of the same session (train + valid; test not read).

Photos of one session are taken seconds apart and many show the same part of the dish. A label in photo A whose
object is also inside photo B should have a label of the same class in B. Where B has no label there, or a label of
the other class, the pair is a review candidate for B, with the class the annotator gave the same object in A.
The candidates come from the labels alone: no model is involved, so the list favours no model.

Labels are never changed here. The CSV has an empty ``decision`` column for the user (Roboflow fixes by hand).

Registration: ORB features (4,000 per photo, 1024-px grey copy), ratio test, RANSAC homography. A pair is accepted
only when the homography has >= 40 inliers, maps the photo to a convex quadrilateral of 0.5-2x its area, and at least
two labels (any class) of A land on a label of B with mask IoU >= 0.5 (label-verified registration).
Every pair of photos within a session is tried.

Outputs (``--out``):
  summary.json                agreement per split/class; candidates; valid AP with the missing labels added (what-if)
  candidates_{valid,train}.csv  one row per candidate object (duplicates from several source photos merged)
  sheet_{valid,train}_{cyst,female}_{n}.jpg   left: the labelled source photo (white); right: the photo to check (amber)

    python tools/ccn_label_propagation.py --data ../CCN-4-full --out results_v4/ccn_label_propagation
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as cf                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from ccn_label_consistency import local_iou                         # noqa: E402
import ccn_b2_compare as bc                                          # noqa: E402

NAMES = list(cs.CLASS_NAMES)
KOREAN = {0: '씨스트', 1: '암컷'}
WIDTH, MARGIN, MIN_INLIERS, MIN_VERIFIED = 1024, 40, 40, 2
SAME_OBJECT, VERIFIED_IOU = .3, .5


def stem_of(name):
    stem = Path(name.split('.rf.')[0]).stem if '.rf.' not in name else name.split('.rf.')[0]
    for suffix in ('_jpg', '_jpeg', '_png'):
        stem = stem[:-len(suffix)] if stem.endswith(suffix) else stem
    return re.sub(r'_a\d+$', '', stem)


def features(path, orb):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    scale = WIDTH / rgb.shape[1]
    small = cv2.resize(rgb, (WIDTH, int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    keys, desc = orb.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), None)
    return {'pts': np.float32([k.pt for k in keys]), 'desc': desc, 'scale': scale, 'small': small.shape[:2],
            'size': rgb.shape[:2]}


def homography(fa, fb, matcher):
    if fa['desc'] is None or fb['desc'] is None or len(fa['pts']) < 20 or len(fb['pts']) < 20:
        return None, 0
    good = [m for m, n in (p for p in matcher.knnMatch(fa['desc'], fb['desc'], k=2) if len(p) == 2)
            if m.distance < .75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None, len(good)
    H, inliers = cv2.findHomography(fa['pts'][[m.queryIdx for m in good]], fb['pts'][[m.trainIdx for m in good]],
                                    cv2.RANSAC, 4.0)
    if H is None or int(inliers.sum()) < MIN_INLIERS:
        return None, 0 if H is None else int(inliers.sum())
    h, w = fa['small']
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None], H)[0]
    if not (.5 * w * h < cv2.contourArea(corners) < 2 * w * h) or not cv2.isContourConvex(corners):
        return None, int(inliers.sum())
    S = np.diag([fa['scale'], fa['scale'], 1.])
    return np.linalg.inv(S) @ H @ S, int(inliers.sum())


def outcomes(labels_a, labels_b, H, size_b):
    """For each label of A that lands inside B: (index, class, warped polygon, best IoU, class of that B label)."""
    h, w = size_b
    boxes = [(int(c), np.asarray(p, float)) for c, p in labels_b if len(p) >= 3]
    boxes = [(c, q, q.min(0), q.max(0)) for c, q in boxes]
    out = []
    for k, (c, p) in enumerate(labels_a):
        if len(p) < 3:
            continue
        warped = cv2.perspectiveTransform(np.float32(p)[None], H)[0].astype(float)
        cx, cy = warped.mean(0)
        if not (MARGIN <= cx < w - MARGIN and MARGIN <= cy < h - MARGIN):
            continue
        lo, hi = warped.min(0), warped.max(0)
        best, best_c = 0., None
        for cb, q, qlo, qhi in boxes:
            if (qlo > hi).any() or (qhi < lo).any():
                continue
            v = local_iou(warped, q)
            if v > best:
                best, best_c = v, cb
        out.append((k, int(c), warped, float(best), best_c))
    return out


def crop(rgb, polygon, colour, half=70, size=160):
    polygon = np.asarray(polygon, float)
    cx, cy = polygon.mean(0)
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, rgb.shape[1])), int(min(cy + half, rgb.shape[0]))
    tile = Image.fromarray(rgb[y0:y1, x0:x1]).convert('RGB').resize((size, size))
    sx, sy = size / max(x1 - x0, 1), size / max(y1 - y0, 1)
    pts = [((x - x0) * sx, (y - y0) * sy) for x, y in polygon]
    ImageDraw.Draw(tile).line(pts + pts[:1], fill=colour, width=2)
    return tile


def sheets(items, image_dir, out, prefix, per_sheet=48, columns=4):
    """Pairs of crops with a caption 'no / photo / x%,y% / kind'; returns the sheet names."""
    cache, names = {}, []

    def rgb(name):
        if name not in cache:
            if len(cache) > 12:
                cache.pop(next(iter(cache)))
            cache[name] = np.asarray(Image.open(image_dir / name).convert('RGB'))
        return cache[name]

    for start in range(0, len(items), per_sheet):
        part = items[start:start + per_sheet]
        rows = (len(part) + columns - 1) // columns
        board = Image.new('RGB', (columns * 334, rows * 184), (0, 0, 0))
        for k, it in enumerate(part):
            left = crop(rgb(it['source_file']), it['source_polygon'], (255, 255, 255))
            right = crop(rgb(it['file']), it['polygon'], (255, 170, 0))
            tile = Image.new('RGB', (330, 180), (20, 20, 20))
            tile.paste(left, (0, 0))
            tile.paste(right, (170, 0))
            text = f"{it['no']} {Path(it['file']).stem[-6:]} {it['x_pct']:.0f}%,{it['y_pct']:.0f}% {it['kind']}"
            ImageDraw.Draw(tile).text((4, 163), text, fill=(255, 255, 255))
            board.paste(tile, ((k % columns) * 334, (k // columns) * 184))
        name = f'{prefix}_{start // per_sheet + 1}.jpg'
        board.save(out / name, quality=88)
        names.append(name)
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=Path('results_v4/ccn_v3_split/splits_balanced.json'))
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_label_propagation'))
    parser.add_argument('--star-old', type=Path,
                        default=Path('results_v4/colab_ccn_star/363453a07756/reports/valid_report.json'))
    parser.add_argument('--yolo-report', type=Path, default=Path('results_v4/colab_ccn/7363083f0f9b/reports/valid_report.json'))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = json.loads(args.splits.read_text(encoding='utf-8'))['groups']
    orb, matcher = cv2.ORB_create(4000), cv2.BFMatcher(cv2.NORM_HAMMING)
    summary = {'note': 'train + valid; test not read; labels only, no model; labels are not changed',
               'rule': f'pair accepted with >= {MIN_INLIERS} RANSAC inliers, sane quadrilateral and >= {MIN_VERIFIED} '
                       f'labels landing on a label (mask IoU >= {VERIFIED_IOU}); object inside B by {MARGIN} px; '
                       f'same object at IoU >= {SAME_OBJECT}',
               'splits': {}}
    candidates = {}
    for split in ('valid', 'train'):
        ds = cs.MultiClassCystDataset(args.data, split)
        index = {stem_of(r['file_name']): i for i, r in enumerate(ds.records)}
        tried = accepted = 0
        rows, found = [], []
        for key, g in sorted(groups.items()):
            if g['split'] != split:
                continue
            stems = sorted({stem_of(n) for n in g['file_names']} & set(index))
            feats = {s: features(args.data / split / 'images' / ds.records[index[s]]['file_name'], orb) for s in stems}
            labels = {s: ds.gt_polygons(index[s]) for s in stems}
            for i, sa in enumerate(stems):
                for sb in stems[i + 1:]:
                    tried += 1
                    H, _ = homography(feats[sa], feats[sb], matcher)
                    if H is None:
                        continue
                    forward = outcomes(labels[sa], labels[sb], H, feats[sb]['size'])
                    if sum(best >= VERIFIED_IOU for _, _, _, best, _ in forward) < MIN_VERIFIED:
                        continue
                    accepted += 1
                    backward = outcomes(labels[sb], labels[sa], np.linalg.inv(H), feats[sa]['size'])
                    for src, dst, results in ((sa, sb, forward), (sb, sa, backward)):
                        for k, c, warped, best, cb in results:
                            outcome = ('same_class' if cb == c else 'other_class') if best >= SAME_OBJECT else 'not_labelled'
                            rows.append({'session': key, 'from': src, 'to': dst, 'label': k, 'class': NAMES[c],
                                         'outcome': outcome, 'best_iou': round(best, 3)})
                            if outcome != 'same_class':
                                found.append({'file': ds.records[index[dst]]['file_name'], 'stem': dst,
                                              'source_file': ds.records[index[src]]['file_name'], 'source': src,
                                              'source_label': k, 'cls': c, 'other_cls': cb,
                                              'kind': 'missing' if outcome == 'not_labelled' else 'class_conflict',
                                              'polygon': warped, 'source_polygon': np.asarray(labels[src][k][1], float),
                                              'size': feats[dst]['size']})
            print(split, key, 'photos', len(stems), 'pairs tried', tried, 'accepted so far', accepted, flush=True)
        # one candidate per object in the photo to check: merge sources that land on the same place
        merged = []
        for it in sorted(found, key=lambda it: (it['file'], it['kind'], it['cls'])):
            same = [m for m in merged if m['file'] == it['file'] and m['kind'] == it['kind']
                    and local_iou(m['polygon'], it['polygon']) >= SAME_OBJECT]
            if same:
                same[0]['sources'].append(f"{it['source']}#{it['source_label']}")
                same[0]['source_classes'].append(it['cls'])
                continue
            merged.append({**it, 'sources': [f"{it['source']}#{it['source_label']}"], 'source_classes': [it['cls']]})
        for m in merged:
            votes = np.bincount(m['source_classes'], minlength=2)
            m['cls'] = int(votes.argmax())
            h, w = m['size']
            lo, hi = m['polygon'].min(0), m['polygon'].max(0)
            m['x_pct'], m['y_pct'] = 100 * (lo[0] + hi[0]) / 2 / w, 100 * (lo[1] + hi[1]) / 2 / h
            m['diameter_px'] = 2 * np.sqrt(max(cv2.contourArea(np.float32(m['polygon'])), 0) / np.pi)
        merged.sort(key=lambda m: (m['cls'], m['kind'] != 'missing', m['file'], m['y_pct'], m['x_pct']))
        for n, m in enumerate(merged, 1):
            m['no'] = f"{'V' if split == 'valid' else 'T'}{n}"
        candidates[split] = merged
        with open(args.out / f'candidates_{split}.csv', 'w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.writer(handle)
            writer.writerow(['no', 'photo', 'kind', 'class_in_other_photos', 'class_here', 'x_pct', 'y_pct',
                             'diameter_px', 'n_source_photos', 'source_photos', 'decision'])
            for m in merged:
                writer.writerow([m['no'], m['file'], 'label missing here' if m['kind'] == 'missing' else 'class differs',
                                 KOREAN[m['cls']], '' if m['other_cls'] is None else KOREAN[int(m['other_cls'])],
                                 round(m['x_pct'], 1), round(m['y_pct'], 1), round(float(m['diameter_px'])),
                                 len(m['sources']), ' '.join(m['sources']), ''])
        block = {'pairs_tried': tried, 'pairs_accepted': accepted, 'by_class': {}, 'candidates': {}}
        for c, name in enumerate(NAMES):
            part = [r for r in rows if r['class'] == name]
            counts = {o: sum(r['outcome'] == o for r in part) for o in ('same_class', 'other_class', 'not_labelled')}
            block['by_class'][name] = {'checked': len(part), **counts,
                                       'agreement': round(counts['same_class'] / len(part), 3) if part else None}
            for kind in ('missing', 'class_conflict'):
                block['candidates'][f'{name}/{kind}'] = sum(m['cls'] == c and m['kind'] == kind for m in merged)
        block['sheets'] = []
        for c in (0, 1):
            items = [m for m in merged if m['cls'] == c]
            if items:
                block['sheets'] += sheets(items, args.data / split / 'images', args.out,
                                          f"sheet_{split}_{'cyst' if c == 0 else 'female'}")
        summary['splits'][split] = block
        print(split, json.dumps(block), flush=True)

    # what-if on valid: the missing labels added as provisional labels of the class given in the other photos
    old = json.loads(args.star_old.read_text(encoding='utf-8'))
    yolo = json.loads(args.yolo_report.read_text(encoding='utf-8'))
    new = json.loads((Path(bc.BUNDLE) / 'reports' / 'valid_report_b2.json').read_text(encoding='utf-8'))
    merged_report = {**old, 'count_thresholds': {**old['count_thresholds'], **new['count_thresholds']}}
    data = cf.load('.', bc.entries(bc.BUNDLE, 'B2'), {'star': merged_report, 'yolo': yolo}, args.data, 'valid')
    added = {}
    for m in candidates['valid']:
        if m['kind'] == 'missing':
            added.setdefault(m['file'], []).append((m['cls'], m['polygon']))
    whatif = {'added_labels': {NAMES[c]: sum(1 for v in added.values() for cc, _ in v if cc == c) for c in (0, 1)},
              'models': {}}
    regions_all, _ = bc.omission_regions(args.data, old, yolo, False)
    from pycocotools import mask as mask_utils
    from cyststar_v4 import tiling as tl
    overlap = 0
    for file, extra in added.items():
        im = data['B']['images'][[x['file'] for x in data['B']['images']].index(file)]
        h, w = im['height'], im['width']
        for c, poly in extra:
            r = tl.polygon_rle(poly, h, w)
            regions = regions_all.get(file, [])
            if regions and (np.asarray(mask_utils.iou([r], regions, [0] * len(regions))) >= .3).any():
                overlap += 1
    whatif['added_that_are_model_omission_candidates'] = overlap
    for key in ('B', 'B2', 'A', 'Y', 'T'):
        images = data[key]['images']
        extended = [{**im, 'gt': list(im['gt']) + added.get(im['file'], [])} for im in images]
        a = st.summary(st.per_image_terms(images, len(NAMES)), range(len(images)), NAMES)
        b = st.summary(st.per_image_terms(extended, len(NAMES)), range(len(images)), NAMES)
        whatif['models'][key] = {'config': data[key]['config'],
                                 'as_labelled': {k: round(a[k], 4) for k in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50')},
                                 'with_added_labels': {k: round(b[k], 4) for k in ('mAP50', 'mAP50_95', 'CCN_AP50', 'FEMALE-CCN_AP50')}}
        print(key, whatif['models'][key], flush=True)
    summary['valid_whatif_missing_labels_added'] = whatif
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    print('wrote', args.out / 'summary.json')


if __name__ == '__main__':
    main()
