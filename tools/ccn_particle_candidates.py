"""Candidates for the particle class in the TRAIN photos, as a batch for the review window (nothing is labelled here).

The user asked for a "particle" class (2026-11-16): look-alike debris that the models take for cysts. Candidates:
1. places of batch train-1a that the user called "not a cyst" (female or particle was not said);
2. cyst-class detections of arm B and YOLOv8s on the train photos with a score at or above ``--floor`` that touch no
   label of the reviewed set (mask IoU < 0.1) and no place the user has already decided (IoU < 0.3); detections of
   the two models on the same place are merged (IoU >= 0.3, the CystStarNet mask is kept). Highest score first.
Writes ``<out>/items.json`` and one crop pair per item (photo as it is, and with the outline) for
``tools/ccn_review_server.py``. The verdict of every item is the user's.

    python tools/ccn_particle_candidates.py --data ../CCN-5-reviewed --out results_v4/ccn_label_decisions/particle-1
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_decision_examples as ex                                   # noqa: E402
import ccn_review_sheets as rs                                       # noqa: E402

TILE, HALF = 230, 62
MAGENTA = (236, 0, 140)


def as_rle(rle):
    rle = dict(rle)
    if isinstance(rle['counts'], str):
        rle['counts'] = rle['counts'].encode('ascii')
    return rle


def text_rle(rle):
    counts = rle['counts']
    return {'size': [int(v) for v in rle['size']], 'counts': counts.decode('ascii') if isinstance(counts, bytes) else counts}


def best_iou(rles, others):
    if not rles or not others:
        return np.zeros(len(rles))
    return np.asarray(mu.iou(rles, others, [0] * len(others)), float).reshape(len(rles), len(others)).max(1)


def crop_pair(rgb, rle, tile=TILE, half=HALF):
    polygons = cg.outline(rle)
    pts = np.concatenate([np.asarray(p, float) for p in polygons])
    cx, cy = (pts.min(0) + pts.max(0)) / 2
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, rgb.shape[1])), int(min(cy + half, rgb.shape[0]))
    plain = Image.fromarray(rgb[y0:y1, x0:x1]).resize((tile, tile), Image.LANCZOS)
    marked = plain.copy()
    draw = ImageDraw.Draw(marked)
    sx, sy = tile / max(x1 - x0, 1), tile / max(y1 - y0, 1)
    for p in polygons:
        q = [((x - x0) * sx, (y - y0) * sy) for x, y in np.asarray(p, float)]
        draw.line(q + q[:1], fill=MAGENTA, width=2)
    out = Image.new('RGB', (2 * tile + 2, tile), (255, 255, 255))
    out.paste(plain, (0, 0))
    out.paste(marked, (tile + 2, 0))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--decisions', type=Path, default=Path('results_v4/ccn_label_decisions/decisions.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--floor', type=float, default=.2)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    (args.out / 'crops').mkdir(parents=True, exist_ok=True)
    ds = cs.MultiClassCystDataset(args.data, 'train')
    labels = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    rows = ex.verdicts(json.loads(args.decisions.read_text(encoding='utf-8')), root)
    decided, items = {}, []
    for r in rows:
        if r['split'] != 'train':
            continue
        decided.setdefault(r['item']['photo'], []).append(as_rle(r['item']['rle']))
        if r['verdict'] == 'not_cyst':
            it = r['item']
            items.append({'photo': it['photo'], 'score': float(it.get('score') or 0.), 'systems': it.get('systems') or [],
                          'origin': f"{r['batch']} #{r['no']}", 'group': 'said_not_cyst', 'rle': text_rle(as_rle(it['rle']))})
    first = len(items)
    pooled = {}
    for key, path in rs.TRAIN.items():
        _, images = cg.load_predictions(path)
        for im in images:
            h, w = im['height'], im['width']
            dets = [d for d in im['dets'] if int(d['cls']) == 0 and d['score'] >= args.floor]
            rles = [tl.det_rle(d, h, w) for d in dets]
            gt = [tl.polygon_rle(p, h, w) for _, p in labels[im['file']] if len(p) >= 3]
            free = (best_iou(rles, gt) < .1) & (best_iou(rles, decided.get(im['file'], [])) < .3)
            for d, r, ok in zip(dets, rles, free):
                if not ok:
                    continue
                group = pooled.setdefault(im['file'], [])
                same = best_iou([r], [g['rle'] for g in group])[0] if group else 0.
                if same >= .3:
                    g = max(group, key=lambda g: mu.iou([r], [g['rle']], [0])[0][0])
                    g['systems'].append(key)
                    g['score'] = max(g['score'], float(d['score']))
                else:
                    group.append({'rle': r, 'systems': [key], 'score': float(d['score'])})
    new = [{'photo': photo, 'score': g['score'], 'systems': sorted(set(g['systems'])), 'origin': '', 'group': 'new_detection',
            'rle': text_rle(g['rle'])} for photo, group in pooled.items() for g in group]
    new.sort(key=lambda it: (-len(it['systems']), -it['score']))
    items += new
    cache = {}
    for number, it in enumerate(items, 1):
        it['no'], it['split'] = number, 'train'
        if it['photo'] not in cache:
            cache = {it['photo']: np.asarray(Image.open(args.data / 'train' / 'images' / it['photo']).convert('RGB'))}
        crop_pair(cache[it['photo']], as_rle(it['rle'])).save(args.out / 'crops' / f'{number}.jpg', quality=88)
    (args.out / 'items.json').write_text(json.dumps(items), encoding='utf-8')
    print(len(items), 'items:', first, 'the user called "not a cyst",', len(new), f'new cyst-class detections at score >= {args.floor}',
          '| by both models', sum(len(it['systems']) > 1 for it in new), '->', args.out)


if __name__ == '__main__':
    main()
