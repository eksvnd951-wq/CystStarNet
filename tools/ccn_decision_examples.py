"""Example crops of the user's numbered label decisions: cysts, "not a cyst", and particles (10 each by default).

Reads ``decisions.json`` and the item files it names; nothing is changed. Examples are drawn at random with a fixed
seed (not hand-picked): cysts from every batch, "not a cyst" half from places a model called cyst and half from
places that only a neighbour photo's label pointed to, particles from the batches where the user named particles.
Each example is the plain crop next to the same crop with the outline that was shown on the sheet.

    python tools/ccn_decision_examples.py --data ../CCN-5-full --decisions results_v4/ccn_label_decisions/decisions.json \
        --out results_v4/ccn_label_decisions/examples
"""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from ccn_numbered_review import font                                 # noqa: E402

TILE, HALF, PER_ROW = 230, 62, 5
MAGENTA = (236, 0, 140)


def verdicts(decisions, root):
    """[{batch, no, verdict, item}] for every item of every batch (verdict as in ``ccn_apply_decisions``)."""
    out = []
    for batch in decisions['batches']:
        items = json.loads((root / batch['items']).read_text(encoding='utf-8'))
        listed = {key: {int(n) for n in batch.get(key, [])}
                  for key in ('cyst', 'female', 'other', 'not_cyst', 'redraw', 'undecided')}
        for it in items:
            verdict = next((key for key, values in listed.items() if int(it['no']) in values), batch['default'])
            out.append({'batch': batch['id'], 'no': int(it['no']), 'verdict': verdict,
                        'split': it.get('split', batch['split']), 'item': it})
    return out


def tile(data, row, caption):
    it = row['item']
    rgb = np.asarray(Image.open(data / row['split'] / 'images' / it['photo']).convert('RGB'))
    rle = dict(it['rle'])
    if isinstance(rle['counts'], str):
        rle['counts'] = rle['counts'].encode('ascii')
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
        draw.line(q + q[:1], fill=MAGENTA, width=2)
    out = Image.new('RGB', (2 * TILE + 2, TILE + 30), (255, 255, 255))
    out.paste(plain, (0, 30))
    out.paste(marked, (TILE + 2, 30))
    ImageDraw.Draw(out).text((4, 2), caption, fill=(0, 0, 0), font=font(18))
    return out


def sheet(tiles, title, subtitle, path):
    width, height = tiles[0].size
    rows = (len(tiles) + PER_ROW - 1) // PER_ROW
    head = 78
    image = Image.new('RGB', (PER_ROW * (width + 14), head + rows * (height + 10)), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((6, 6), title, fill=(0, 0, 0), font=font(26))
    draw.text((6, 44), subtitle, fill=(60, 60, 60), font=font(18))
    for k, t in enumerate(tiles):
        image.paste(t, ((k % PER_ROW) * (width + 14), head + (k // PER_ROW) * (height + 10)))
    image.save(path, quality=92)
    return image.size


def source_of(row):
    it = row['item']
    if it.get('systems'):
        return f"모델 {it['score']:.2f}"
    if it.get('cross_photo'):
        return '이웃 사진'
    return f"모델 {it['score']:.2f}"                     # valid-1: every item was a detection of arm B


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = verdicts(json.loads(args.decisions.read_text(encoding='utf-8')), root)
    rng = random.Random(args.seed)

    def draw(pool, n):
        return sorted(rng.sample(pool, min(n, len(pool))), key=lambda r: (r['batch'], r['no']))

    cysts = [r for r in rows if r['verdict'] == 'cyst']
    batches = sorted({r['batch'] for r in cysts})
    share = [args.n // len(batches) + (k < args.n % len(batches)) for k in range(len(batches))]
    chosen_cysts = sum((draw([r for r in cysts if r['batch'] == b], n) for b, n in zip(reversed(batches), share)), [])
    not_cyst = [r for r in rows if r['verdict'] == 'not_cyst']
    by_model = [r for r in not_cyst if r['item'].get('systems')]
    by_neighbour = [r for r in not_cyst if not r['item'].get('systems')]
    chosen_not = draw(by_model, args.n // 2) + draw(by_neighbour, args.n - args.n // 2)
    particles = [r for r in rows if r['verdict'] == 'other']
    chosen_particles = draw(particles, args.n)
    groups = [('cyst', chosen_cysts, f'씨스트로 넣으신 것 (전체 {len(cysts)}개 중 {len(chosen_cysts)}개)',
               '묶음마다 무작위로 뽑았습니다. 왼쪽 = 사진 그대로, 오른쪽 = 그림에 보여 드린 윤곽(자홍)'),
              ('not_cyst', chosen_not, f'씨스트가 아니라고 하신 것 (train-1a, 전체 {len(not_cyst)}개 중 {len(chosen_not)}개)',
               f'모델이 씨스트라고 한 자리 {len(by_model)}개 중 {args.n // 2}개, 이웃 사진 라벨만 있던 자리 {len(by_neighbour)}개 중 '
               f'{args.n - args.n // 2}개 (무작위)'),
              ('particle', chosen_particles, f'입자라고 하신 것 (valid, 전체 {len(particles)}개 중 {len(chosen_particles)}개)',
               '무작위로 뽑았습니다. 모델이나 이웃 사진 라벨이 씨스트 후보로 올렸던 자리입니다')]
    record = {'seed': args.seed, 'groups': {}}
    for name, chosen, title, subtitle in groups:
        tiles = [tile(args.data, r, f"{r['batch']} #{r['no']} · {source_of(r)}") for r in chosen]
        size = sheet(tiles, title, subtitle, args.out / f'examples_{name}.jpg')
        record['groups'][name] = [{'batch': r['batch'], 'no': r['no'], 'photo': r['item']['photo']} for r in chosen]
        print(name, len(chosen), size, [(r['batch'], r['no']) for r in chosen])
    (args.out / 'examples.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
