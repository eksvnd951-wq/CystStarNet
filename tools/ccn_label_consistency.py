"""Do overlapping photos of the same session label the same objects the same way? (train + valid; test not read)

Photos of one session are taken seconds apart. When two photos show the same part of the dish, every object visible
in both should carry the same label in both. Disagreement between the two labelings of one physical object measures
how consistent the labels are, without a second annotator.

1. Pairs: every two photos of a session (time-sorted, up to ``--window`` apart in the sequence) are registered with
   ORB features + RANSAC homography on a 1024-px-wide grey copy. A pair counts as overlapping when the homography has
   at least ``--min-inliers`` inliers and maps the photo to a sane quadrilateral.
2. Objects: each label of photo A whose centre falls inside photo B (with a 40 px margin) is mapped into B and
   compared with B's labels (mask IoU after warping the polygon). Outcomes: same class (IoU >= 0.3), other class,
   or no label in B. The same is done from B to A.
3. Report per class: agreement, class swaps, one-sided labels; crop sheets of one-sided cysts for the user.

    python tools/ccn_label_consistency.py --data ../CCN-4-full --out results_v4/ccn_label_consistency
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
from cyststar_v4 import ccn_star as cs                               # noqa: E402

NAMES = list(cs.CLASS_NAMES)
WIDTH = 1024


def grey(path):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    scale = WIDTH / rgb.shape[1]
    small = cv2.resize(rgb, (WIDTH, int(round(rgb.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), scale, rgb


def register(a, b, orb, matcher, min_inliers):
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None, 0
    pairs = matcher.knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < .75 * n.distance]
    if len(good) < min_inliers:
        return None, len(good)
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return None, 0
    n = int(inliers.sum())
    if n < min_inliers:
        return None, n
    h, w = a.shape
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None], H)[0]
    area = cv2.contourArea(corners)
    if not (.5 * w * h < area < 2 * w * h) or not cv2.isContourConvex(corners.astype(np.float32)):
        return None, n
    return H, n


def to_full(H, scale):
    S = np.diag([scale, scale, 1.])
    return np.linalg.inv(S) @ H @ S


def local_iou(p, q):
    """Mask IoU of two pixel polygons, rasterised only on their joint bounding box."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    lo = np.floor(np.minimum(p.min(0), q.min(0))).astype(int)
    hi = np.ceil(np.maximum(p.max(0), q.max(0))).astype(int) + 2
    size = tuple(int(v) for v in (hi - lo)[::-1])
    a, b = np.zeros(size, np.uint8), np.zeros(size, np.uint8)
    cv2.fillPoly(a, [np.round(p - lo).astype(np.int32)], 1)
    cv2.fillPoly(b, [np.round(q - lo).astype(np.int32)], 1)
    inter = int((a & b).sum())
    union = int(a.sum() + b.sum()) - inter
    return inter / union if union else 0.


def compare(labels_a, labels_b, H, size_b, margin=40):
    """Outcomes of A's labels seen in B: (index in A, class A, outcome, best IoU, class B or None, centre in B)."""
    h, w = size_b
    out = []
    boxes_b = [(int(c), np.asarray(p, float), np.asarray(p, float).min(0), np.asarray(p, float).max(0))
               for c, p in labels_b if len(p) >= 3]
    for k, (c, p) in enumerate(labels_a):
        if len(p) < 3:
            continue
        warped = cv2.perspectiveTransform(np.float32(p)[None], H)[0].astype(float)
        cx, cy = warped.mean(0)
        if not (margin <= cx < w - margin and margin <= cy < h - margin):
            continue
        lo, hi = warped.min(0), warped.max(0)
        best, best_c = 0., None
        for cb, q, qlo, qhi in boxes_b:
            if (qlo > hi).any() or (qhi < lo).any():
                continue
            iou = local_iou(warped, q)
            if iou > best:
                best, best_c = iou, cb
        if best >= .3:
            outcome = 'same_class' if best_c == int(c) else 'other_class'
        else:
            outcome = 'not_labelled'
        out.append((k, int(c), outcome, round(float(best), 3), best_c, (float(cx), float(cy))))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--splits', type=Path, default=Path('results_v4/ccn_v3_split/splits_balanced.json'))
    parser.add_argument('--out', type=Path, default=Path('results_v4/ccn_label_consistency'))
    parser.add_argument('--window', type=int, default=3)
    parser.add_argument('--min-inliers', type=int, default=40)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    groups = json.loads(args.splits.read_text(encoding='utf-8'))['groups']
    orb = cv2.ORB_create(4000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    rows, pairs_seen, crops = [], [], []
    for split in ('valid', 'train'):
        ds = cs.MultiClassCystDataset(args.data, split)
        index = {re.sub(r'_a\d+$', '', Path(r['file_name']).stem): i for i, r in enumerate(ds.records)
                 if re.search(r'_a\d+$', Path(r['file_name']).stem) is None or Path(r['file_name']).stem.endswith('_a0')}
        for key, g in sorted(groups.items()):
            if g['split'] != split:
                continue
            stems = []
            for name in g['file_names']:
                stem = name.split('.rf.')[0]
                for suffix in ('_jpg', '_jpeg', '_png'):
                    stem = stem[:-len(suffix)] if stem.endswith(suffix) else stem
                if stem in index:
                    stems.append(stem)
            stems = sorted(set(stems))
            cache = {}
            for i, sa in enumerate(stems):
                for sb in stems[i + 1:i + 1 + args.window]:
                    for s in (sa, sb):
                        if s not in cache:
                            cache[s] = grey(args.data / split / 'images' / ds.records[index[s]]['file_name'])
                    (ga, scale, rgb_a), (gb, _, rgb_b) = cache[sa], cache[sb]
                    H, n = register(ga, gb, orb, matcher, args.min_inliers)
                    pairs_seen.append({'split': split, 'session': key, 'a': sa, 'b': sb, 'inliers': n,
                                       'overlap': H is not None})
                    if H is None:
                        continue
                    Hf = to_full(H, scale)
                    la, lb = ds.gt_polygons(index[sa]), ds.gt_polygons(index[sb])
                    for direction, (x, y, Hd, rx, ry) in (('a->b', (sa, sb, Hf, rgb_a, rgb_b)),
                                                          ('b->a', (sb, sa, np.linalg.inv(Hf), rgb_b, rgb_a))):
                        lx, ly = (la, lb) if direction == 'a->b' else (lb, la)
                        for k, c, outcome, best, cb, centre in compare(lx, ly, Hd, ry.shape[:2]):
                            row = {'split': split, 'session': key, 'from': x, 'to': y, 'label': k, 'class': NAMES[c],
                                   'outcome': outcome, 'best_iou': best,
                                   'class_in_other': NAMES[cb] if cb is not None else '',
                                   'x_pct_from': round(100 * float(np.mean(np.asarray(lx[k][1])[:, 0])) / rx.shape[1], 1),
                                   'y_pct_from': round(100 * float(np.mean(np.asarray(lx[k][1])[:, 1])) / rx.shape[0], 1),
                                   'x_pct_to': round(100 * centre[0] / ry.shape[1], 1),
                                   'y_pct_to': round(100 * centre[1] / ry.shape[0], 1)}
                            rows.append(row)
                            if c == 0 and outcome != 'same_class' and len(crops) < 60:
                                poly = np.asarray(lx[k][1])
                                warped = cv2.perspectiveTransform(np.float32(poly)[None], Hd)[0]
                                crops.append((rx, poly, ry, warped, row))
            print(split, key, 'pairs', sum(p['session'] == key for p in pairs_seen),
                  'overlapping', sum(p['session'] == key and p['overlap'] for p in pairs_seen), flush=True)
    summary = {'note': 'train + valid; test not read; labels compared between overlapping photos of one session',
               'pairs': len(pairs_seen), 'overlapping_pairs': sum(p['overlap'] for p in pairs_seen), 'by_class': {}}
    for split in ('valid', 'train', 'all'):
        for name in NAMES:
            part = [r for r in rows if r['class'] == name and (split == 'all' or r['split'] == split)]
            if not part:
                continue
            counts = {o: sum(r['outcome'] == o for r in part) for o in ('same_class', 'other_class', 'not_labelled')}
            summary['by_class'][f'{split}/{name}'] = {'checked': len(part), **counts,
                                                      'agreement': round(counts['same_class'] / len(part), 3)}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    for name, rows_out in (('objects.csv', rows), ('pairs.csv', pairs_seen)):
        if rows_out:
            with open(args.out / name, 'w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
                writer.writeheader()
                writer.writerows(rows_out)
    tiles = []
    for rx, poly, ry, warped, row in crops:
        pair = []
        for rgb, p, colour in ((rx, poly, (255, 255, 255)), (ry, warped, (255, 170, 0))):
            cx, cy = np.asarray(p).mean(0)
            half = 70
            x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
            x1, y1 = int(min(cx + half, rgb.shape[1])), int(min(cy + half, rgb.shape[0]))
            tile = Image.fromarray(rgb[y0:y1, x0:x1]).convert('RGB').resize((160, 160))
            draw = ImageDraw.Draw(tile)
            sx, sy = 160 / max(x1 - x0, 1), 160 / max(y1 - y0, 1)
            pts = [((x - x0) * sx, (y - y0) * sy) for x, y in np.asarray(p)]
            draw.line(pts + pts[:1], fill=colour, width=2)
            pair.append(tile)
        sheet = Image.new('RGB', (330, 180), (20, 20, 20))
        sheet.paste(pair[0], (0, 0))
        sheet.paste(pair[1], (170, 0))
        ImageDraw.Draw(sheet).text((4, 163), f"{row['from'][-6:]}->{row['to'][-6:]} {row['outcome']}", fill=(255, 255, 255))
        tiles.append(sheet)
    if tiles:
        columns = 4
        rows_n = (len(tiles) + columns - 1) // columns
        board = Image.new('RGB', (columns * 334, rows_n * 184), (0, 0, 0))
        for k, t in enumerate(tiles):
            board.paste(t, ((k % columns) * 334, (k // columns) * 184))
        board.save(args.out / 'sheet_cyst_disagreements.jpg', quality=88)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
