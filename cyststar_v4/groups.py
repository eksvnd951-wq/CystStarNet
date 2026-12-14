"""Capture-session groups from file names and group-aware K-fold assignment.

Only file names are consulted: no pixels, labels or model outputs influence a
group key. ``KakaoTalk_YYYYMMDD_HHMMSSmmm_NN`` names share the transfer bundle
before ``_NN``; ``YYYYMMDD_HHMMSS`` names are chained in time order while
consecutive captures are at most SESSION_GAP_SECONDS apart. The two kinds are
never merged: a KakaoTalk time is a transfer time, not a capture time.

A session is a property of the camera, not of the split: validation/test
captures take part in the time chain as *bridges* (a valid photo between two
train photos 130 s apart joins them into one session), but they are never
assigned a fold and never re-assigned between splits (protocol rule 2). Folds
are assigned to whole groups so that no session straddles a held-out boundary.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import itertools
import json
from pathlib import Path
import re

SCHEMA = 'cyststar_v4.folds.v1'
SESSION_GAP_SECONDS = 120
N_FOLDS = 3
EXHAUSTIVE_LIMIT = 2_000_000  # largest n_folds**(n_groups-1) searched exactly

_ROBOFLOW_SUFFIX = re.compile(r'\.rf\.[0-9a-f]{8,}$', re.I)
_EXTENSION_TAG = re.compile(r'_(jpe?g|png|bmp|tiff?|webp)$', re.I)
_KAKAO = re.compile(r'^KakaoTalk_(\d{8})_(\d{6})(\d{3})(?:_(\d+))?$')
# Anywhere in the stem, so 'Resized_20260902_144327(1)' and 'IMG_20260902_144327' parse too.
_TIMESTAMP = re.compile(r'(?<!\d)(\d{8})_(\d{6})(?!\d)')


def capture_stem(file_name):
    """Strip the Roboflow hash and the ``_jpg`` extension tag from a file name."""
    stem = Path(str(file_name)).stem
    stem = _ROBOFLOW_SUFFIX.sub('', stem)
    return _EXTENSION_TAG.sub('', stem)


def parse_capture(file_name):
    """Return {'kind', 'key', 'timestamp', 'stem'}; unknown patterns fail closed."""
    stem = capture_stem(file_name)
    match = _KAKAO.match(stem)
    if match:
        date, time, millis, _ = match.groups()
        timestamp = datetime.strptime(date + time, '%Y%m%d%H%M%S').replace(microsecond=int(millis) * 1000)
        return {'kind': 'kakao', 'key': f'KakaoTalk_{date}_{time}{millis}', 'timestamp': timestamp, 'stem': stem}
    stamps = _TIMESTAMP.findall(stem)
    if len(set(stamps)) == 1:
        date, time = stamps[0]
        timestamp = datetime.strptime(date + time, '%Y%m%d%H%M%S')
        return {'kind': 'time', 'key': None, 'timestamp': timestamp, 'stem': stem}
    if len(set(stamps)) > 1:
        raise ValueError(f'Ambiguous capture file name with several different time stamps: {file_name!r}')
    raise ValueError(f'Unrecognised capture file name (no KakaoTalk bundle or YYYYMMDD_HHMMSS stamp): {file_name!r}')


def exif_timestamp(path):
    """Capture time from EXIF DateTimeOriginal (fallback DateTime), or None. For originals without a stamp in the name."""
    from PIL import Image
    with Image.open(path) as image:
        exif = image.getexif()
        value = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    return datetime.strptime(str(value), '%Y:%m:%d %H:%M:%S') if value else None


def session_groups(file_names, gap_seconds=SESSION_GAP_SECONDS, timestamps=None):
    """Map each file name to a group key. Time-named files are chained in order.

    A chain breaks when the gap to the previous capture exceeds ``gap_seconds``
    (a gap of exactly ``gap_seconds`` still joins). The chain is computed over
    the file names given here only, so callers decide whether other splits
    participate in chaining. ``timestamps`` (name -> datetime, e.g. from EXIF)
    supplies capture times for names that carry none.
    """
    gap_seconds = float(gap_seconds)
    if not gap_seconds >= 0:
        raise ValueError('gap_seconds must be nonnegative')
    names = list(file_names)
    if len(names) != len(set(names)):
        raise ValueError('Duplicate file names cannot be grouped unambiguously')
    timestamps = timestamps or {}
    parsed = {name: ({'kind': 'time', 'key': None, 'timestamp': timestamps[name], 'stem': capture_stem(name)}
                     if name in timestamps else parse_capture(name)) for name in names}
    groups, kinds = {}, {}
    timed = sorted((info['timestamp'], name) for name, info in parsed.items() if info['kind'] == 'time')
    current_key, previous = None, None
    for timestamp, name in timed:
        if previous is None or (timestamp - previous).total_seconds() > gap_seconds:
            current_key = f"session_{timestamp:%Y%m%d_%H%M%S}"
        groups[name], kinds[name] = current_key, 'time'
        previous = timestamp
    for name, info in parsed.items():
        if info['kind'] == 'kakao':
            groups[name], kinds[name] = info['key'], 'kakao'
    return groups, kinds


def _spread(values):
    return max(values) - min(values)


def _balance_key(assignment, keys, objects, images, n_folds):
    fold_objects, fold_images = [0] * n_folds, [0] * n_folds
    for key, fold in zip(keys, assignment):
        fold_objects[fold] += objects[key]
        fold_images[fold] += images[key]
    return _spread(fold_objects), _spread(fold_images), tuple(assignment)


def assign_folds(group_sizes, n_folds=N_FOLDS):
    """Assign whole groups to folds balancing object counts, then image counts.

    ``group_sizes`` maps group key -> (n_objects, n_images). Small problems are
    solved exactly (largest group pinned to fold 0 removes fold relabelling);
    larger ones use deterministic longest-processing-time greedy assignment.
    Returns (mapping key -> fold, method).
    """
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError('n_folds must be at least 2')
    if len(group_sizes) < n_folds:
        raise ValueError(f'{len(group_sizes)} groups cannot fill {n_folds} folds without an empty fold')
    objects = {key: int(value[0]) for key, value in group_sizes.items()}
    images = {key: int(value[1]) for key, value in group_sizes.items()}
    if any(images[key] < 1 or objects[key] < 0 for key in group_sizes):
        raise ValueError('Every group needs at least one image and a nonnegative object count')
    keys = sorted(group_sizes, key=lambda key: (-objects[key], -images[key], key))
    if n_folds ** (len(keys) - 1) <= EXHAUSTIVE_LIMIT:
        best = None
        for rest in itertools.product(range(n_folds), repeat=len(keys) - 1):
            assignment = (0,) + rest
            if len(set(assignment)) != n_folds:
                continue
            candidate = _balance_key(assignment, keys, objects, images, n_folds)
            if best is None or candidate < best:
                best = candidate
        return dict(zip(keys, best[2])), 'exhaustive'
    fold_objects, fold_images, mapping = [0] * n_folds, [0] * n_folds, {}
    for index, key in enumerate(keys):
        # Fill empty folds first so none can end up empty, then the lightest fold.
        fold = index if index < n_folds else min(range(n_folds), key=lambda f: (fold_objects[f], fold_images[f], f))
        mapping[key] = fold
        fold_objects[fold] += objects[key]
        fold_images[fold] += images[key]
    return mapping, 'greedy_lpt'


def build_folds(records, n_folds=N_FOLDS, gap_seconds=SESSION_GAP_SECONDS, dataset_fingerprint=None,
                bridge_records=()):
    """Build the JSON-able fold table for train records.

    Each record needs ``file_name`` and ``n_objects``; ``image_id`` and ``split``
    are carried through when present. Records declared as a non-train split are
    refused: folds exist only to hold out training sessions. ``bridge_records``
    (validation/test ``file_name`` + ``split``) join the time chain only; they
    are never assigned a fold.
    """
    records = [dict(record) for record in records]
    if not records:
        raise ValueError('No records to fold')
    for record in records:
        if record.get('split', 'train') != 'train':
            raise ValueError('Folds are built from train records only; validation/test splits are never re-assigned')
        if int(record['n_objects']) < 0:
            raise ValueError('n_objects must be nonnegative')
    bridges = [dict(record) for record in bridge_records]
    if any(record.get('split') not in ('valid', 'test') for record in bridges):
        raise ValueError('Bridge records must be declared valid or test captures')
    names = [record['file_name'] for record in records]
    bridge_split = {record['file_name']: record['split'] for record in bridges}
    # Duplicate names across train and bridges fail inside session_groups (ambiguous capture).
    all_groups, all_kinds = session_groups(names + list(bridge_split), gap_seconds)
    groups = {name: all_groups[name] for name in names}
    kinds = {name: all_kinds[name] for name in names}
    sizes = defaultdict(lambda: [0, 0])
    members = defaultdict(list)
    for record in records:
        key = groups[record['file_name']]
        sizes[key][0] += int(record['n_objects'])
        sizes[key][1] += 1
        members[key].append(record['file_name'])
    mapping, method = assign_folds({key: tuple(value) for key, value in sizes.items()}, n_folds)
    images = []
    for record in sorted(records, key=lambda item: item['file_name']):
        key = groups[record['file_name']]
        row = {'file_name': record['file_name'], 'group': key, 'fold': mapping[key], 'n_objects': int(record['n_objects'])}
        if 'image_id' in record:
            row['image_id'] = int(record['image_id'])
        images.append(row)
    bridged_by = defaultdict(list)
    for name, split in bridge_split.items():
        if all_groups[name] in sizes:
            bridged_by[all_groups[name]].append({'file_name': name, 'split': split})
    group_rows = {key: {'kind': kinds[members[key][0]], 'fold': mapping[key], 'n_images': sizes[key][1],
                        'n_objects': sizes[key][0], 'file_names': sorted(members[key]),
                        'bridge_captures': sorted(bridged_by[key], key=lambda item: item['file_name'])}
                  for key in sorted(sizes)}
    folds = []
    for fold in range(int(n_folds)):
        keys = sorted(key for key in group_rows if group_rows[key]['fold'] == fold)
        folds.append({'fold': fold, 'n_images': sum(group_rows[k]['n_images'] for k in keys),
                      'n_objects': sum(group_rows[k]['n_objects'] for k in keys), 'groups': keys})
    result = {'schema': SCHEMA, 'split': 'train', 'n_folds': int(n_folds), 'session_gap_seconds': float(gap_seconds),
              'assignment_method': method, 'dataset_fingerprint': dataset_fingerprint,
              'grouping_rule': {'kakao': 'KakaoTalk_YYYYMMDD_HHMMSSmmm_NN -> bundle key before _NN',
                                'time': f'YYYYMMDD_HHMMSS sorted; consecutive gap <= {float(gap_seconds):g} s joins one session',
                                'bridges': 'valid/test captures join the time chain but are never assigned a fold',
                                'merge_kinds': False, 'roboflow_suffix_ignored': True},
              'n_bridge_captures': {split: sum(1 for value in bridge_split.values() if value == split)
                                    for split in ('valid', 'test')},
              'balance_objective': 'minimise fold object-count spread, then image-count spread; deterministic',
              'images': images, 'groups': group_rows, 'folds': folds}
    check_folds(result)
    return result


def check_folds(folds, expected_file_names=None):
    """Raise if any group straddles folds or any image is not held out exactly once."""
    n_folds = int(folds['n_folds'])
    seen = {}
    for row in folds['images']:
        if row['file_name'] in seen:
            raise ValueError(f"Image listed twice in folds: {row['file_name']}")
        if not 0 <= int(row['fold']) < n_folds:
            raise ValueError(f"Fold index out of range for {row['file_name']}")
        seen[row['file_name']] = (row['group'], int(row['fold']))
    if expected_file_names is not None and set(seen) != set(expected_file_names):
        raise ValueError('Fold table does not cover exactly the expected training images')
    by_group = defaultdict(set)
    for name, (group, fold) in seen.items():
        by_group[group].add(fold)
    straddling = sorted(group for group, fold_set in by_group.items() if len(fold_set) != 1)
    if straddling:
        raise ValueError(f'Groups split across folds: {straddling}')
    for key, row in folds['groups'].items():
        if set(row['file_names']) != {name for name, (group, _) in seen.items() if group == key}:
            raise ValueError(f'Group membership table disagrees with image rows: {key}')
        if {seen[name][1] for name in row['file_names']} != {int(row['fold'])}:
            raise ValueError(f'Group fold disagrees with image rows: {key}')
    counts = [sum(1 for value in seen.values() if value[1] == fold) for fold in range(n_folds)]
    if min(counts) == 0:
        raise ValueError(f'Empty fold: image counts per fold {counts}')
    return {'n_images': len(seen), 'n_groups': len(by_group), 'images_per_fold': counts}


def held_out_file_names(folds, fold):
    return sorted(row['file_name'] for row in folds['images'] if int(row['fold']) == int(fold))


def training_file_names(folds, fold):
    return sorted(row['file_name'] for row in folds['images'] if int(row['fold']) != int(fold))


def cross_split_report(records_by_split, gap_seconds=SESSION_GAP_SECONDS):
    """Describe file-name proximity between train and the other splits (read-only)."""
    train = records_by_split.get('train', [])
    train_times = sorted(parse_capture(r['file_name'])['timestamp'] for r in train
                         if parse_capture(r['file_name'])['kind'] == 'time')
    bundles = defaultdict(lambda: defaultdict(int))
    for split, records in records_by_split.items():
        for record in records:
            info = parse_capture(record['file_name'])
            if info['kind'] == 'kakao':
                bundles[info['key']][split] += 1
    report = {'session_gap_seconds': float(gap_seconds), 'splits': {}, 'kakao_bundles': {
        key: dict(counts) for key, counts in sorted(bundles.items())}}
    report['kakao_bundles_spanning_splits'] = sorted(key for key, counts in bundles.items() if len(counts) > 1)
    for split, records in records_by_split.items():
        if split == 'train':
            continue
        gaps = []
        for record in records:
            info = parse_capture(record['file_name'])
            if info['kind'] == 'time' and train_times:
                gaps.append(min(abs((info['timestamp'] - t).total_seconds()) for t in train_times))
        gaps.sort()
        report['splits'][split] = {
            'n_images': len(records), 'n_time_named': len(gaps),
            'nearest_train_gap_seconds': {'min': gaps[0], 'median': gaps[len(gaps) // 2], 'max': gaps[-1]} if gaps else None,
            'n_within_gap': sum(g <= gap_seconds for g in gaps),
            'n_within_60s': sum(g <= 60 for g in gaps)}
    return report


def records_from_dataset(ds):
    """Train records with object counts read through the V2 label parser (no rasterisation)."""
    from cyststar_v2.data import _read_polygons
    return [{'file_name': record['file_name'], 'image_id': int(record['image_id']), 'split': ds.split,
             'n_objects': len(_read_polygons(Path(record['label_path'])))} for record in ds.records]


def write_folds(folds, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(folds, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return path


def load_folds(path, expected_file_names=None):
    folds = json.loads(Path(path).read_text(encoding='utf-8'))
    if folds.get('schema') != SCHEMA:
        raise ValueError(f'Unsupported folds file: {path}')
    check_folds(folds, expected_file_names)
    return folds


def main(argv=None):
    parser = argparse.ArgumentParser(description='Build session-group folds for the train split.')
    parser.add_argument('--data', required=True, help='YOLO dataset root containing train/valid/test')
    parser.add_argument('--out', required=True, help='folds.json destination')
    parser.add_argument('--report', default=None, help='optional cross-split leakage report JSON')
    parser.add_argument('--n-folds', type=int, default=N_FOLDS)
    parser.add_argument('--gap', type=float, default=SESSION_GAP_SECONDS)
    args = parser.parse_args(argv)
    from cyststar_v2.data import CystDataset
    train = CystDataset(args.data, 'train')
    splits = {'train': records_from_dataset(train)}
    for split in ('valid', 'test'):
        splits[split] = records_from_dataset(CystDataset(args.data, split))
    bridges = [{'file_name': record['file_name'], 'split': split} for split in ('valid', 'test') for record in splits[split]]
    folds = build_folds(splits['train'], args.n_folds, args.gap, dataset_fingerprint=train.fingerprint,
                        bridge_records=bridges)
    write_folds(folds, args.out)
    print(f"folds.json -> {args.out}: {folds['assignment_method']}, "
          + ', '.join(f"fold {row['fold']}: {row['n_images']} img / {row['n_objects']} obj / {len(row['groups'])} groups"
                      for row in folds['folds']))
    if args.report:
        report = cross_split_report(splits, args.gap)
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'leakage report -> {args.report}')
    return folds


if __name__ == '__main__':
    main()
