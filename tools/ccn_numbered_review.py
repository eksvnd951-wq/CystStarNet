"""Numbered sheet of the unlabelled places arm B calls cyst (valid), for a yes/no answer by number.

The user answers in chat with the numbers that are not cysts. Nothing is changed here: the sheet and an item file
(number -> photo, place, score, mask) are written so that approved items can be added to a local label copy later.

    python tools/ccn_numbered_review.py --data ../CCN-5-full --out results_v4/ccn_v5_review
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402

PREDICTIONS = Path('results_v4/colab_ccn_star/8392e04125b5/predictions/B_full_refined_valid.json.gz')
THRESHOLDS = {'CCN': .37, 'FEMALE-CCN': .42}
TILE, HALF, PAIRS = 150, 62, 5


def font(size):
    for name in ('malgunbd.ttf', 'malgun.ttf', 'arialbd.ttf', 'arial.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def window(rgb, polygons):
    pts = np.concatenate([np.asarray(p, float) for p in polygons])
    cx, cy = (pts.min(0) + pts.max(0)) / 2
    x0, y0 = int(max(cx - HALF, 0)), int(max(cy - HALF, 0))
    x1, y1 = int(min(cx + HALF, rgb.shape[1])), int(min(cy + HALF, rgb.shape[0]))
    return x0, y0, x1, y1


def pair(rgb, polygons, number):
    x0, y0, x1, y1 = window(rgb, polygons)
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
    ImageDraw.Draw(out).text((4, 0), str(number), fill=(0, 0, 0), font=font(20))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    ds = cs.MultiClassCystDataset(args.data, 'valid')
    labels = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    _, images = cg.load_predictions(PREDICTIONS)
    items = []
    for im in images:
        im['gt'] = labels[im['file']]
        h, w = im['height'], im['width']
        rows, _ = cg.match(cg.counted(im['dets'], THRESHOLDS), im['gt'], h, w)
        for r in rows:
            if r['outcome'] == 'extra' and int(r['cls']) == 0 and r['iou'] < .1:
                rle = tl.det_rle(r, h, w)
                polygons = cg.outline(rle)
                if not polygons:
                    continue
                pts = np.concatenate([np.asarray(p, float) for p in polygons])
                centre = (pts.min(0) + pts.max(0)) / 2
                counts = rle['counts'].decode('ascii') if isinstance(rle['counts'], bytes) else rle['counts']
                items.append({'photo': im['file'], 'score': float(r['score']), 'x_pct': round(100 * centre[0] / w, 1),
                              'y_pct': round(100 * centre[1] / h, 1), 'polygons': polygons,
                              'rle': {'size': [int(v) for v in rle['size']], 'counts': counts}})
    items.sort(key=lambda it: -it['score'])
    for n, it in enumerate(items, 1):
        it['no'] = n
    cache = {}
    tiles = []
    for it in items:
        if it['photo'] not in cache:
            cache[it['photo']] = np.asarray(Image.open(args.data / 'valid' / 'images' / it['photo']).convert('RGB'))
        tiles.append(pair(cache[it['photo']], it['polygons'], it['no']))
    width, height = tiles[0].size
    rows_n = (len(tiles) + PAIRS - 1) // PAIRS
    head = 70
    sheet = Image.new('RGB', (PAIRS * (width + 12), head + rows_n * (height + 8)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 6), f'valid 사진에서 라벨이 없는데 모델이 씨스트라고 한 {len(items)}곳', fill=(0, 0, 0), font=font(24))
    draw.text((6, 38), '각 번호: 왼쪽 = 사진 그대로, 오른쪽 = 모델이 그린 윤곽(자홍).  씨스트가 아닌 번호만 알려 주세요.',
              fill=(0, 0, 0), font=font(18))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % PAIRS) * (width + 12), head + (k // PAIRS) * (height + 8)))
    sheet.save(args.out / 'valid_unlabelled_cysts_numbered.jpg', quality=92)
    with open(args.out / 'valid_unlabelled_cysts_numbered.csv', 'w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['no', 'photo', 'x_pct', 'y_pct', 'model_score', 'is_cyst'])
        for it in items:
            writer.writerow([it['no'], it['photo'], it['x_pct'], it['y_pct'], round(it['score'], 2), ''])
    (args.out / 'valid_unlabelled_cysts_numbered.json').write_text(
        json.dumps([{k: it[k] for k in ('no', 'photo', 'score', 'x_pct', 'y_pct', 'rle')} for it in items]), encoding='utf-8')
    print(len(items), 'items ->', args.out / 'valid_unlabelled_cysts_numbered.jpg', sheet.size)


if __name__ == '__main__':
    main()
