"""Training set from an unaugmented YOLO-seg export: session split + Roboflow-style offline augmentation (train only).

    python -m cyststar_v4.build_train_set --export ../CCN-3 --splits results_v4/ccn_v3_split/splits_balanced.json \
        --out ../CCN-3-session-aug5 [--restore box_rows_restore.json] [--unrestorable rect|drop|keep] [--drop-under-px 10]

Why offline augmentation here and not in Roboflow: Roboflow augments only its own (random) train split, so its
augmented export cannot be re-split by capture session. The copies reproduce what Roboflow v2 did, measured on
the CCN exports (each copy = flip + one constant added to every pixel, residual 0 grey levels):
copy 0 is the original file (bytes unchanged); copies 1..n-1 flip left-right and top-bottom with p = 0.5 each and
add one integer offset drawn uniformly from [-brightness, +brightness] (Roboflow "brightness +-15%" = +-38 of 255)
to all channels, clipped to 0..255. valid and test keep the original files only.

Label rows are never edited unless asked: ``--restore`` replaces export-artifact box rows by the same instance's
polygon taken from another export of the photo (see the CCN v3 review), ``--unrestorable`` decides what happens
to box rows without such a polygon, ``--drop-under-px`` removes instances smaller than N export pixels. Every
change is listed in manifest.json. The source export is read only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image

from .session_split import SPLITS, check_splits

RF = re.compile(r'\.rf\.[0-9a-f]{8,}$', re.I)


def capture_stem(name):
    """'20261020_152952_jpg.rf.<hash>.jpg' -> '20261020_152952' (the capture name the session rules parse)."""
    return re.sub(r'_(jpe?g|png)$', '', RF.sub('', Path(name).stem), flags=re.I)


def read_rows(path):
    return [line.split() for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def box_to_polygon(row):
    cls, (cx, cy, w, h) = row[0], map(float, row[1:5])
    pts = [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    return [cls] + [f'{min(max(v, 0.), 1.):.6f}' for p in pts for v in p]


def row_extent_px(row, width, height):
    v = np.asarray(row[1:], float)
    if len(row) == 5:
        return float(max(v[2] * width, v[3] * height))
    xy = v.reshape(-1, 2) * [width, height]
    return float(np.ptp(xy, axis=0).max())


def flip_row(row, horizontal, vertical):
    """Flip one YOLO row (box or polygon) in normalized coordinates of the whole image."""
    v = np.asarray(row[1:], float)
    if len(row) == 5:
        if horizontal:
            v[0] = 1 - v[0]
        if vertical:
            v[1] = 1 - v[1]
    else:
        xy = v.reshape(-1, 2)
        if horizontal:
            xy[:, 0] = 1 - xy[:, 0]
        if vertical:
            xy[:, 1] = 1 - xy[:, 1]
        v = xy.ravel()
    return [row[0]] + [f'{x:.6f}' for x in v]


def clean_rows(stem, rows, width, height, restore, unrestorable, drop_under_px, log):
    """Apply the requested label repairs to one image's rows; every change is appended to ``log``."""
    out = []
    for line, row in enumerate(rows, 1):
        key = (stem, line)
        if len(row) == 5 and restore is not None:
            polygon = restore.get(key)
            if polygon is not None:
                new = [row[0]] + [f'{v:.6f}' for p in polygon for v in p]
                log.append({'image': stem, 'line': line, 'action': 'box row -> polygon of the same instance (other export)'})
                row = new
            elif unrestorable == 'rect':
                log.append({'image': stem, 'line': line, 'action': 'box row without polygon -> rectangle polygon'})
                row = box_to_polygon(row)
            elif unrestorable == 'drop':
                log.append({'image': stem, 'line': line, 'action': 'box row without polygon -> dropped'})
                continue
        if drop_under_px and row_extent_px(row, width, height) < drop_under_px:
            log.append({'image': stem, 'line': line, 'action': f'dropped: smaller than {drop_under_px} px'})
            continue
        out.append(row)
    return out


def check_rows(rows, where):
    kinds = {len(r) == 5 for r in rows}
    if kinds == {True, False}:
        raise ValueError(f'{where}: box and polygon rows mixed (Ultralytics drops such files)')
    for r in rows:
        v = np.asarray(r[1:], float)
        if len(r) != 5 and (len(v) < 6 or len(v) % 2):
            raise ValueError(f'{where}: malformed polygon row')
        if (v < -1e-6).any() or (v > 1 + 1e-6).any():
            raise ValueError(f'{where}: coordinate outside 0..1')


def write_rows(path, rows):
    Path(path).write_text(''.join(' '.join(r) + '\n' for r in rows), encoding='utf-8')


def build(export, splits_json, out, copies=5, brightness=38, seed=0, restore_json=None, unrestorable='keep',
          drop_under_px=0.0, jpeg_quality=95):
    export, out = Path(export), Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; choose a new folder')
    split_table = json.loads(Path(splits_json).read_text(encoding='utf-8'))
    check_splits(split_table)
    # keyed by capture name, not the Roboflow file name: a re-export after label fixes may carry new '.rf.' hashes,
    # and the session split (above all the test sessions) must stay exactly the same
    split_of = {capture_stem(row['file_name']): row['split'] for row in split_table['images']}
    if len(split_of) != len(split_table['images']):
        raise ValueError('Two split-table images share one capture name')
    restore = None
    if restore_json:
        restore = {(r['stem'], r['line']): r['polygon'] for r in json.loads(Path(restore_json).read_text(encoding='utf-8'))}
    sources = {}
    for split_dir in sorted(p for p in export.iterdir() if (p / 'images').is_dir()):
        for img in sorted((split_dir / 'images').iterdir()):
            if capture_stem(img.name) in sources:
                raise ValueError(f'Two export images share the capture name {capture_stem(img.name)}')
            sources[capture_stem(img.name)] = (img, split_dir / 'labels' / f'{img.stem}.txt')
    if set(sources) != set(split_of):
        raise ValueError('The export and the split table cover different photos')
    rng = np.random.default_rng(seed)
    log, records = [], []
    for split in SPLITS:
        (out / split / 'images').mkdir(parents=True, exist_ok=True)
        (out / split / 'labels').mkdir(parents=True, exist_ok=True)
    for stem in sorted(sources):
        img_path, lab_path = sources[stem]
        split = split_of[stem]
        name = img_path.name
        with Image.open(img_path) as im:
            width, height = im.size
        rows = clean_rows(stem, read_rows(lab_path), width, height, restore, unrestorable, drop_under_px, log)
        n_out = copies if split == 'train' else 1
        for k in range(n_out):
            target = f'{stem}_a{k}' if split == 'train' else stem
            if k == 0:
                shutil.copy2(img_path, out / split / 'images' / f'{target}{img_path.suffix.lower()}')
                hflip = vflip = False
                offset = 0
                out_rows = rows
            else:
                hflip, vflip = bool(rng.random() < .5), bool(rng.random() < .5)
                offset = int(rng.integers(-brightness, brightness + 1))
                with Image.open(img_path) as im:
                    a = np.asarray(im.convert('RGB'), np.int16)
                if hflip:
                    a = a[:, ::-1]
                if vflip:
                    a = a[::-1]
                a = np.clip(a + offset, 0, 255).astype(np.uint8)
                Image.fromarray(a).save(out / split / 'images' / f'{target}.jpg', quality=jpeg_quality)
                out_rows = [flip_row(r, hflip, vflip) for r in rows]
            check_rows(out_rows, f'{target} ({name})')
            write_rows(out / split / 'labels' / f'{target}.txt', out_rows)
            records.append({'file': f'{split}/images/{target}', 'source': name, 'split': split, 'copy': k,
                            'hflip': hflip, 'vflip': vflip, 'offset': offset, 'n_labels': len(out_rows)})
    names = None
    yaml_path = export / 'data.yaml'
    if yaml_path.exists():
        m = re.search(r'names:\s*\[(.*?)\]', yaml_path.read_text(encoding='utf-8'))
        names = [x.strip().strip("'\"") for x in m.group(1).split(',')] if m else None
    lines = ['train: train/images', 'val: valid/images', 'test: test/images']
    if names:
        lines += [f'nc: {len(names)}', f'names: {json.dumps(names, ensure_ascii=False)}']
    (out / 'data.yaml').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shutil.copy2(splits_json, out / 'splits.json')
    counts = {split: {'images': sum(r['split'] == split for r in records),
                      'labels': sum(r['n_labels'] for r in records if r['split'] == split)} for split in SPLITS}
    manifest = {'schema': 'cyststar_v4.train_set.v1', 'export': str(export), 'splits_json': str(splits_json),
                'splits_json_sha256': hashlib.sha256(Path(splits_json).read_bytes()).hexdigest(),
                'augmentation': {'copies_per_train_image': copies, 'copy0': 'original file, unchanged',
                                 'hflip_p': .5, 'vflip_p': .5, 'additive_offset_range': [-brightness, brightness],
                                 'jpeg_quality': jpeg_quality, 'seed': seed, 'valid_test': 'original only'},
                'label_repairs': {'restore_json': str(restore_json) if restore_json else None, 'unrestorable': unrestorable,
                                  'drop_under_px': drop_under_px, 'changes': log},
                'counts': counts, 'files': records}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--export', required=True)
    p.add_argument('--splits', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--copies', type=int, default=5)
    p.add_argument('--brightness', type=int, default=38)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--restore')
    p.add_argument('--unrestorable', choices=('keep', 'rect', 'drop'), default='keep')
    p.add_argument('--drop-under-px', type=float, default=0.)
    a = p.parse_args(argv)
    m = build(a.export, a.splits, a.out, a.copies, a.brightness, a.seed, a.restore, a.unrestorable, a.drop_under_px)
    print(json.dumps({'counts': m['counts'], 'label_changes': len(m['label_repairs']['changes'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
