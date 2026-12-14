"""Session-group train/valid/test split for a new image collection (before or after annotation).

Whole capture sessions (``cyststar_v4.groups`` rules: 120 s time chain, KakaoTalk bundles) go to exactly
one split. Roboflow's random split put every validation/test image of v27 within 47 s of a training
image; splitting by session prevents that by construction. Targets are fractions of annotated objects
(or of images before annotation). Assignment is exhaustive for <= 12 free groups, otherwise greedy
(largest group first) followed by single moves and pairwise swaps; it is deterministic. Groups on a
date listed in ``holdout_dates`` go entirely to test, giving an independent-session test set
(protocol section 7). ``restructure_export`` copies a YOLO export into the new split folders and
never modifies the source.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import shutil

from .groups import SESSION_GAP_SECONDS, exif_timestamp, parse_capture, session_groups

SCHEMA = 'cyststar_v4.splits.v1'
SPLITS = ('train', 'valid', 'test')
DEFAULT_FRACTIONS = (.70, .15, .15)
EXHAUSTIVE_GROUPS = 12
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def collect_records(image_dir, label_dir=None, source_split=None):
    """One record per image; object counts come from YOLO label files when ``label_dir`` is given."""
    records = []
    for path in sorted(p for p in Path(image_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        record = {'file_name': path.name, 'image_path': str(path), 'source_split': source_split,
                  'n_objects': None, 'per_class': None, 'label_path': None}
        if label_dir is not None:
            label = Path(label_dir) / f'{path.stem}.txt'
            if label.exists():
                lines = [line for line in label.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
                classes = Counter(int(float(line.split()[0])) for line in lines)
                record.update(n_objects=len(lines), per_class={str(k): v for k, v in sorted(classes.items())},
                              label_path=str(label))
        records.append(record)
    return records


def collect_yolo_export(root):
    """Every image of a YOLO export, pooled across its own (random) split folders."""
    root = Path(root)
    records = []
    for split_dir in sorted(p for p in root.iterdir() if (p / 'images').is_dir()):
        records += collect_records(split_dir / 'images', split_dir / 'labels', source_split=split_dir.name)
    names = Counter(record['file_name'] for record in records)
    duplicates = [name for name, count in names.items() if count > 1]
    if duplicates:
        raise ValueError(f'The same file name appears in several export folders: {duplicates[:5]}')
    if not records:
        raise ValueError(f'No images found under {root}/<split>/images')
    return records


def _cost(totals, targets, image_totals, image_targets, weight_total, image_total):
    return (sum(((totals[k] - targets[k]) / weight_total) ** 2 for k in range(3))
            + .25 * sum(((image_totals[k] - image_targets[k]) / image_total) ** 2 for k in range(3)))


def assign_splits(records, fractions=DEFAULT_FRACTIONS, gap_seconds=SESSION_GAP_SECONDS, holdout_dates=(),
                  timestamps=None, balance_classes=False):
    """Assign whole session groups to train/valid/test, matching ``fractions`` of objects (or images).

    ``balance_classes`` adds a term per class (from ``per_class`` label counts) so that each class, not only the
    object total, follows ``fractions``; useful when classes are unevenly spread over sessions. Off by default,
    which leaves the single-class behaviour unchanged.
    """
    fractions = tuple(float(f) for f in fractions)
    if len(fractions) != 3 or min(fractions) <= 0 or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError('fractions must be three positive numbers summing to 1 (train, valid, test)')
    records = [dict(record) for record in records]
    names = [record['file_name'] for record in records]
    groups, kinds = session_groups(names, gap_seconds, timestamps)
    use_objects = all(record.get('n_objects') is not None for record in records) and \
        sum(record['n_objects'] for record in records) > 0
    weight = 'objects' if use_objects else 'images'
    stamp = {name: (timestamps or {}).get(name) or parse_capture(name)['timestamp'] for name in names}
    sizes = defaultdict(lambda: {'weight': 0, 'images': 0, 'objects': 0, 'dates': set(), 'file_names': [],
                                 'per_class': Counter()})
    for record in records:
        group = sizes[groups[record['file_name']]]
        objects = record.get('n_objects') or 0
        group['weight'] += objects if use_objects else 1
        group['objects'] += objects
        group['per_class'].update(record.get('per_class') or {})
        group['images'] += 1
        group['dates'].add(stamp[record['file_name']].date().isoformat())
        group['file_names'].append(record['file_name'])
    holdout = {str(date) for date in holdout_dates}
    unknown = holdout - {date for group in sizes.values() for date in group['dates']}
    if unknown:
        raise ValueError(f'holdout_dates not present in the collection: {sorted(unknown)}')
    forced = sorted(key for key, group in sizes.items() if group['dates'] & holdout)
    free = sorted((key for key in sizes if key not in forced), key=lambda key: (-sizes[key]['weight'], key))
    if len(free) + (1 if forced else 0) < 3:
        raise ValueError(f'{len(sizes)} session groups cannot fill train, valid and test without splitting a session')
    weight_total = sum(group['weight'] for group in sizes.values())
    image_total = sum(group['images'] for group in sizes.values())
    targets = [f * weight_total for f in fractions]
    image_targets = [f * image_total for f in fractions]
    classes = sorted({c for group in sizes.values() for c in group['per_class']}) if balance_classes else []
    if balance_classes and not (use_objects and classes):
        raise ValueError('balance_classes needs per-class object counts from label files')
    class_totals = [sum(group['per_class'][c] for group in sizes.values()) for c in classes]
    class_vec = {key: [sizes[key]['per_class'][c] for c in classes] for key in sizes}
    base_totals, base_images = [0., 0., 0.], [0., 0., 0.]
    base_class = [[0] * len(classes) for _ in range(3)]
    for key in forced:
        base_totals[2] += sizes[key]['weight']
        base_images[2] += sizes[key]['images']
        base_class[2] = [a + b for a, b in zip(base_class[2], class_vec[key])]

    def evaluate(assignment):
        totals, images, used = list(base_totals), list(base_images), set([2] if forced else [])
        per = [list(row) for row in base_class]
        for key, split in zip(free, assignment):
            totals[split] += sizes[key]['weight']
            images[split] += sizes[key]['images']
            used.add(split)
            if classes:
                row = per[split]
                for i, value in enumerate(class_vec[key]):
                    row[i] += value
        if len(used) < 3:
            return float('inf')
        cost = _cost(totals, targets, images, image_targets, weight_total, image_total)
        if classes:
            cost += sum(((per[k][i] - fractions[k] * class_totals[i]) / class_totals[i]) ** 2
                        for k in range(3) for i in range(len(classes)) if class_totals[i]) / len(classes)
        return cost

    if len(free) <= EXHAUSTIVE_GROUPS:
        best = min(itertools.product(range(3), repeat=len(free)), key=lambda a: (evaluate(a), a))
        method = 'exhaustive'
    else:
        totals = list(base_totals)
        assignment = []
        for key in free:                                   # largest first into the largest relative deficit
            split = max(range(3), key=lambda k: ((targets[k] - totals[k]) / targets[k], -k))
            assignment.append(split)
            totals[split] += sizes[key]['weight']
        best, improved = list(assignment), True
        while improved:
            improved = False
            current = evaluate(best)
            for i, j in itertools.chain(((i, None) for i in range(len(free))),
                                        itertools.combinations(range(len(free)), 2)):
                for candidate in ([best[:i] + [k] + best[i + 1:] for k in range(3) if k != best[i]] if j is None else
                                  ([best[:i] + [best[j]] + best[i + 1:j] + [best[i]] + best[j + 1:]]
                                   if best[i] != best[j] else [])):
                    value = evaluate(candidate)
                    if value < current - 1e-15:
                        best, current, improved = candidate, value, True
        method = 'greedy_local_search'
    if evaluate(best) == float('inf'):
        raise ValueError('No assignment gives every split at least one session group')
    mapping = {key: SPLITS[split] for key, split in zip(free, best)} | {key: 'test' for key in forced}
    images = sorted(({'file_name': record['file_name'], 'group': groups[record['file_name']],
                      'split': mapping[groups[record['file_name']]], 'n_objects': record.get('n_objects'),
                      'per_class': record.get('per_class'), 'source_split': record.get('source_split')}
                     for record in records), key=lambda row: row['file_name'])
    achieved = {}
    for split in SPLITS:
        keys = [key for key in sizes if mapping[key] == split]
        objects = sum(sizes[key]['objects'] for key in keys)
        image_count = sum(sizes[key]['images'] for key in keys)
        per_class = Counter()
        for key in keys:
            per_class.update(sizes[key]['per_class'])
        achieved[split] = {'groups': len(keys), 'images': image_count, 'objects': objects,
                           'fraction': sum(sizes[key]['weight'] for key in keys) / weight_total,
                           'per_class': dict(sorted(per_class.items()))}
    result = {'schema': SCHEMA, 'weight': weight, 'target_fractions': dict(zip(SPLITS, fractions)),
              'balance_classes': bool(classes),
              'achieved': achieved, 'assignment_method': method, 'holdout_dates': sorted(holdout),
              'session_gap_seconds': float(gap_seconds),
              'grouping_rule': 'cyststar_v4.groups: YYYYMMDD_HHMMSS anywhere in the name chained at <= gap; '
                               'KakaoTalk bundles; EXIF/explicit timestamps for other names',
              'groups': {key: {'split': mapping[key], 'kind': kinds[group['file_names'][0]], 'n_images': group['images'],
                               'n_objects': group['objects'], 'dates': sorted(group['dates']),
                               'file_names': sorted(group['file_names'])} for key, group in sorted(sizes.items())},
              'images': images}
    result['min_gap_between_splits_seconds'] = nearest_cross_split_gap(result, stamp)
    check_splits(result)
    return result


def nearest_cross_split_gap(result, stamps):
    """Smallest capture-time gap between two images in different splits (time-named images only)."""
    timed = sorted((stamps[row['file_name']], row['split']) for row in result['images']
                   if result['groups'][row['group']]['kind'] == 'time')
    gaps = [(b[0] - a[0]).total_seconds() for a, b in zip(timed, timed[1:]) if a[1] != b[1]]
    return min(gaps) if gaps else None


def check_splits(result):
    seen = {}
    for row in result['images']:
        if row['file_name'] in seen:
            raise ValueError(f"Image listed twice: {row['file_name']}")
        seen[row['file_name']] = row
    by_group = defaultdict(set)
    for row in result['images']:
        by_group[row['group']].add(row['split'])
    split_groups = sorted(group for group, splits in by_group.items() if len(splits) > 1)
    if split_groups:
        raise ValueError(f'Session groups split across train/valid/test: {split_groups}')
    if {row['split'] for row in result['images']} != set(SPLITS):
        raise ValueError('Every split needs at least one image')
    for key, group in result['groups'].items():
        if set(group['dates']) & set(result['holdout_dates']) and group['split'] != 'test':
            raise ValueError(f'Hold-out date group {key} is not in test')
    gap = result.get('min_gap_between_splits_seconds')
    if gap is not None and gap <= result['session_gap_seconds']:
        raise ValueError(f'Images {gap:.0f} s apart ended in different splits')
    return {split: result['achieved'][split]['images'] for split in SPLITS}


def restructure_export(source_root, result, out_dir, allow_missing_labels=False):
    """Copy a YOLO export into ``out_dir/<split>/{images,labels}`` following ``result``; source untouched."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'{out_dir} is not empty; choose a new folder')
    records = {record['file_name']: record for record in collect_yolo_export(source_root)}
    split_of = {row['file_name']: row['split'] for row in result['images']}
    if set(records) != set(split_of):
        raise ValueError('The export and the split table cover different images')
    for name, record in records.items():
        split = split_of[name]
        (out_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (out_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        shutil.copy2(record['image_path'], out_dir / split / 'images' / name)
        if record['label_path']:
            shutil.copy2(record['label_path'], out_dir / split / 'labels' / Path(record['label_path']).name)
        elif not allow_missing_labels:
            raise FileNotFoundError(f'No label file for {name}; annotate it or export it as a null image')
    source_yaml = Path(source_root) / 'data.yaml'
    names = None
    if source_yaml.exists():
        import yaml
        names = (yaml.safe_load(source_yaml.read_text(encoding='utf-8')) or {}).get('names')
    lines = ['train: train/images', 'val: valid/images', 'test: test/images']
    if names is not None:
        names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
        lines += [f'nc: {len(names)}', f'names: {json.dumps(names, ensure_ascii=False)}']
    (out_dir / 'data.yaml').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out_dir / 'splits.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return {split: len(list((out_dir / split / 'images').glob('*'))) for split in SPLITS}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Split images into train/valid/test by capture session.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--images', help='folder of images (originals, before annotation)')
    source.add_argument('--export', help='YOLO export root (Roboflow), pooled across its own split folders')
    parser.add_argument('--labels', help='YOLO label folder for --images (object-balanced split)')
    parser.add_argument('--out', required=True, help='splits.json')
    parser.add_argument('--fractions', nargs=3, type=float, default=list(DEFAULT_FRACTIONS))
    parser.add_argument('--holdout-date', action='append', default=[], help='YYYY-MM-DD, whole date to test (repeatable)')
    parser.add_argument('--gap', type=float, default=SESSION_GAP_SECONDS)
    parser.add_argument('--balance-classes', action='store_true',
                        help='also match each class to the fractions (multi-class labels)')
    parser.add_argument('--exif', action='store_true', help='use EXIF capture time for names without a time stamp')
    parser.add_argument('--restructure', help='with --export: copy the export into this new folder by split')
    args = parser.parse_args(argv)
    records = collect_yolo_export(args.export) if args.export else collect_records(args.images, args.labels)
    timestamps = None
    if args.exif:
        timestamps = {}
        for record in records:
            try:
                parse_capture(record['file_name'])
            except ValueError:
                stamp = exif_timestamp(record['image_path'])
                if stamp is None:
                    raise ValueError(f"{record['file_name']}: no time stamp in the name and no EXIF capture time")
                timestamps[record['file_name']] = stamp
    result = assign_splits(records, args.fractions, args.gap, args.holdout_date, timestamps, args.balance_classes)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"{args.out}: {result['assignment_method']} by {result['weight']}; " + ', '.join(
        f"{split} {a['images']} img / {a['objects']} obj / {a['groups']} groups ({a['fraction']:.1%})"
        for split, a in result['achieved'].items()) + f"; nearest cross-split gap {result['min_gap_between_splits_seconds']} s")
    if args.restructure:
        if not args.export:
            raise SystemExit('--restructure needs --export')
        print('restructured:', restructure_export(args.export, result, args.restructure))
    return result


if __name__ == '__main__':
    main()
