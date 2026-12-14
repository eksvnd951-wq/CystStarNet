"""Training-only patch caches with exact native-mask quality supervision.

No GT-derived proposals enter quality training or inference. Cache manifests are
committed last, linked to source/data/checkpoint/config versions, and verify every
referenced NPZ hash. Partial caches are rebuilt; stale completed caches fail closed.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import random
import tempfile
import zipfile
import numpy as np
from cyststar_v2.geometry import instance_geometry, polygon_mask
from .geometry import candidate_box, extract_patch, sample_mask, assign_target, native_mask_ious

SCHEMA = 'cyststar_v3_patch_cache_v1'
_CFG_KEYS = ('patch_size', 'crop_context', 'min_crop_side', 'train_candidates_per_image',
             'jitter_per_gt', 'max_jitter_per_image', 'refine_match_iou', 'min_gt_coverage',
             'quality_positive_iou', 'quality_negative_iou', 'mask_threshold',
             'refine_empty_fallback', 'inference_chunk_size', 'seed', 'amp')
_RUNTIME_KEYS = {'out_dir', 'data_dir', 'device', 'base_resume_path', 'verifier_resume_path',
                 'refiner_resume_path', 'quality_resume_path', 'live_plot', 'num_workers'}
_DEFAULTS = dict(patch_size=128, crop_context=1.5, min_crop_side=24,
                 train_candidates_per_image=64, jitter_per_gt=1, max_jitter_per_image=16,
                 refine_match_iou=.1, min_gt_coverage=.95, quality_positive_iou=.5,
                 quality_negative_iou=.1, mask_threshold=.5, refine_empty_fallback=True,
                 inference_chunk_size=32, seed=42, amp=True)


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _canonical(value):
    return json.dumps(_jsonable(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _source_hashes():
    parent = Path(__file__).resolve().parent.parent
    return {str(path.relative_to(parent)): _sha_file(path)
            for package in ('cyststar_v2', 'cyststar_v3') for path in sorted((parent / package).glob('*.py'))}


def _versions():
    versions = {'python': platform.python_version()}
    for package in ('numpy', 'scipy', 'torch', 'timm', 'pycocotools'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _dependencies(stage, train_ds, base_cfg, cfg, base_sha, refiner_sha=None):
    if getattr(train_ds, 'split', None) != 'train':
        raise ValueError('Patch caches may only be built from the train split; validation/test GT is prohibited.')
    if not isinstance(base_sha, str) or not base_sha:
        raise ValueError('A linked base checkpoint SHA256 is required.')
    if stage == 'quality' and (not isinstance(refiner_sha, str) or not refiner_sha):
        raise ValueError('Quality cache requires the selected prior-refiner checkpoint SHA256.')
    effective = {key: cfg.get(key, _DEFAULTS[key]) for key in _CFG_KEYS}
    return _jsonable({'stage': stage, 'data_fingerprint': train_ds.fingerprint, 'base_sha256': base_sha,
                     'refiner_sha256': refiner_sha,
                     'base_config': {key: value for key, value in base_cfg.items() if key not in _RUNTIME_KEYS},
                     'cache_config': effective, 'source_hashes': _source_hashes(), 'versions': _versions()})


def _manifest_digest(manifest):
    return hashlib.sha256(_canonical({key: value for key, value in manifest.items() if key != 'fingerprint'})).hexdigest()


def validate_manifest(path, expected_dependencies=None):
    """Validate a completed cache, every file hash, and optional exact dependencies."""
    path = Path(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA or manifest.get('complete') is not True:
        raise ValueError(f'Incomplete or unsupported patch cache: {path}')
    if manifest.get('stage') not in ('refiner', 'quality') or manifest.get('metadata', {}).get('split') != 'train':
        raise ValueError('Patch-cache stage or training-split provenance is invalid.')
    if _manifest_digest(manifest) != manifest.get('fingerprint'):
        raise ValueError(f'Patch-cache manifest integrity failure: {path}')
    dependencies = manifest.get('dependencies', {})
    if dependencies.get('source_hashes') != _source_hashes() or dependencies.get('versions') != _versions():
        raise ValueError('Stale patch cache: current source files or runtime versions differ from the cache producer.')
    if expected_dependencies is not None and dependencies != expected_dependencies:
        raise ValueError('Stale patch cache: checkpoint, data, configuration, source, or runtime versions changed. '
                         'Choose a new cache directory or explicitly remove the old cache before rebuilding.')
    if manifest.get('metadata', {}).get('n_records') != len(manifest.get('records', [])):
        raise ValueError('Patch-cache record count does not match metadata.')
    root = path.parent.resolve()
    seen = set()
    for record in manifest['records']:
        relative = record['file']
        file_path = (root / relative).resolve()
        if relative in seen or not file_path.is_relative_to(root) or not file_path.is_file():
            raise ValueError(f'Missing, duplicate, or unsafe cache record: {relative}')
        seen.add(relative)
        if file_path.stat().st_size != record['size_bytes'] or _sha_file(file_path) != record['sha256']:
            raise ValueError(f'Corrupted cache file: {file_path}')
        if record.get('source') not in ('actual', 'jitter'):
            raise ValueError('Unknown patch source; expected explicitly tagged actual/jitter.')
        if manifest['stage'] == 'quality' and record['source'] != 'actual':
            raise ValueError('GT-derived jitter is forbidden in the quality cache.')
    return manifest


@contextmanager
def _building(cache_dir):
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / '.build.lock'
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f'Cache build is already active or was interrupted: {lock}. '
                           'Verify no builder is running before removing this lock.') from exc
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(str(os.getpid()))
        if (root / 'manifest.json').exists():
            raise RuntimeError('Cache became complete during startup; call the builder again to validate and reuse it.')
        (root / 'files').mkdir(exist_ok=True)
        yield root
    finally:
        lock.unlink(missing_ok=True)


def _write_npz(path, arrays):
    """Deterministic NPZ bytes: fixed ZIP timestamps, sorted keys, no pickle."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as temporary:
        temp_name = Path(temporary.name)
    try:
        with zipfile.ZipFile(temp_name, 'w') as archive:
            for key in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.asarray(arrays[key]), allow_pickle=False)
                info = zipfile.ZipInfo(f'{key}.npy', date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())
        os.replace(temp_name, path)
    finally:
        temp_name.unlink(missing_ok=True)


def _record(root, records, arrays, details):
    relative = f'files/{len(records):07d}.npz'
    path = root / relative
    _write_npz(path, arrays)
    record = {**details, 'file': relative, 'sha256': _sha_file(path), 'size_bytes': path.stat().st_size}
    records.append(_jsonable(record))


def _finish(root, stage, dependencies, records, counts, rejections):
    metadata = {'split': 'train', 'n_records': len(records), 'counts': dict(counts),
                'source_counts': dict(Counter(record['source'] for record in records)),
                'assignment_rejections': dict(rejections),
                'label_geometry': 'Exact native-image mask IoU before patch sampling; best IoU over every GT.',
                'augmentation': 'Coupled patch flips/rot90 and mild RGB jitter; labels remain linked to native masks.'}
    metadata['jitter_fraction'] = sum(record['source'] == 'jitter' for record in records) / max(1, len(records))
    metadata['jitter_majority'] = metadata['jitter_fraction'] > .5
    if stage == 'quality':
        metadata['label_counts'] = {mode: {name: sum(record[f'label_{mode}'] == value for record in records)
                                             for name, value in [('positive', 1), ('negative', 0), ('ignored', -1)]}
                                    for mode in ('coarse', 'refined')}
        metadata['quality_label_counts'] = {mode: dict(Counter(str(record[f'label_{mode}']) for record in records))
                                             for mode in ('coarse', 'refined')}
    manifest = {'schema': SCHEMA, 'stage': stage, 'complete': True, 'dependencies': dependencies,
                'metadata': metadata, 'records': records}
    manifest['fingerprint'] = _manifest_digest(manifest)
    destination = root / 'manifest.json'
    temporary = root / 'manifest.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, destination)
    return destination


def _decode_segmentation(segmentation, shape):
    if isinstance(segmentation, np.ndarray):  # supports transparent synthetic cache tests
        mask = segmentation
    else:
        from pycocotools import mask as mask_utils
        rle = dict(segmentation)
        if isinstance(rle.get('counts'), str):
            rle['counts'] = rle['counts'].encode('ascii')
        mask = mask_utils.decode(rle)
    if np.asarray(mask).shape != tuple(shape):
        raise ValueError('Candidate mask dimensions do not match its native image.')
    return (np.asarray(mask) > 0).astype(np.uint8)


def _quality_label(iou, cfg):
    if iou >= float(cfg.get('quality_positive_iou', .5)):
        return 1
    if iou <= float(cfg.get('quality_negative_iou', .1)):
        return 0
    return -1


def _entry_from_candidate(rgb, gt, candidate, cfg, source):
    coarse = _decode_segmentation(candidate['segmentation'], rgb.shape[:2])
    center, rays = np.asarray(candidate['center']), np.asarray(candidate['rays'])
    box = candidate_box(center, rays, rgb.shape[:2], cfg)
    index, assignment = assign_target(coarse, center, box, gt, cfg)
    if index < 0:
        return None, assignment['reason']
    patch = extract_patch(rgb, coarse, center, box, cfg)
    target = sample_mask(gt[index], box, int(cfg.get('patch_size', 128)))
    if not target.any():
        return None, 'empty_sampled_gt'
    patch['target'] = target
    details = {'source': source, 'candidate_id': str(candidate['candidate_id']),
               'image_id': int(candidate['image_id']), 'base_score': float(candidate['score']),
               'box': box.tolist(), 'matched_gt_index': index, 'assignment': assignment}
    return (patch, details), None


def _jitter_candidates(gt, record, base_cfg, cfg, rng):
    count = int(cfg.get('jitter_per_gt', 1))
    maximum = int(cfg.get('max_jitter_per_image', 16))
    if count <= 0 or maximum <= 0 or not len(gt):
        return []
    pairs = [(int(index), repeat) for index in rng.permutation(len(gt)) for repeat in range(count)]
    results = []
    for index, repeat in pairs[:maximum]:
        center, radii = instance_geometry(gt[index], base_cfg)
        scale = max(1., float(np.sqrt(gt[index].sum())))
        center = center + rng.uniform(-.1, .1, 2) * scale
        radii = radii * rng.uniform(.8, 1.2) * np.exp(rng.normal(0., .02, radii.shape))
        radii = np.clip(radii, .25, float(base_cfg.get('max_ray_pixels', 512.)))
        mask = polygon_mask(center, radii, gt.shape[1:])
        results.append({'center': center, 'rays': radii, 'segmentation': mask, 'score': 1.,
                        'image_id': record['image_id'],
                        'candidate_id': f"jitter:{record['image_id']}:{index}:{repeat}"})
    return results


def build_refiner_cache(base, train_ds, base_cfg, cfg, cache_dir, base_sha):
    dependencies = _dependencies('refiner', train_ds, base_cfg, cfg, base_sha)
    manifest = Path(cache_dir) / 'manifest.json'
    if manifest.exists():
        validate_manifest(manifest, dependencies)
        return manifest
    from .predict import collect_candidates
    counts, rejections, records = Counter(), Counter(), []
    rng = np.random.default_rng(int(cfg.get('seed', 42)))
    cap = int(cfg.get('train_candidates_per_image', 64))
    if cap < 1:
        raise ValueError('train_candidates_per_image must be positive.')
    with _building(cache_dir) as root:
        for image_index, record in enumerate(train_ds.records):
            rgb, gt = train_ds.read_raw(image_index)
            gt = np.asarray(gt, dtype=bool)
            actual = collect_candidates(base, rgb, base_cfg, image_id=record['image_id'])
            counts['images'] += 1
            counts['actual_candidates'] += len(actual)
            actual_entries, jitter_entries = [], []
            for candidate in actual:
                item, reason = _entry_from_candidate(rgb, gt, candidate, cfg, 'actual')
                if item is None:
                    rejections[f'actual:{reason}'] += 1
                else:
                    actual_entries.append(item)
            jitter = _jitter_candidates(gt, record, base_cfg, cfg, rng)
            counts['jitter_generated'] += len(jitter)
            for candidate in jitter:
                item, reason = _entry_from_candidate(rgb, gt, candidate, cfg, 'jitter')
                if item is None:
                    rejections[f'jitter:{reason}'] += 1
                else:
                    jitter_entries.append(item)
            # Actual matches receive at least 3/4 of the budget when available.
            # On images with no matches, tagged GT jitter can provide bootstrap data.
            jitter_limit = (min(len(jitter_entries), cap // 4, max(1, len(actual_entries) // 2))
                            if actual_entries else min(len(jitter_entries), cap))
            actual_selected = actual_entries[:cap - jitter_limit]
            jitter_selected = jitter_entries[:min(jitter_limit, cap - len(actual_selected))]
            counts['actual_assigned_before_cap'] += len(actual_entries)
            counts['jitter_assigned_before_cap'] += len(jitter_entries)
            counts['actual_dropped_by_cap'] += len(actual_entries) - len(actual_selected)
            counts['jitter_dropped_by_cap'] += len(jitter_entries) - len(jitter_selected)
            for arrays, details in actual_selected + jitter_selected:
                details['file_name'] = record['file_name']
                _record(root, records, arrays, details)
        if not records:
            raise ValueError('No matched refinement patches were produced; inspect base recall and assignment coverage.')
        if _source_hashes() != dependencies['source_hashes']:
            raise RuntimeError('Source changed while constructing cache; rebuild from a fixed source snapshot.')
        return _finish(root, 'refiner', dependencies, records, counts, rejections)


def _select_quality(entries, cap, rng):
    informative = [i for i, item in enumerate(entries) if item['label_coarse'] != -1 or item['label_refined'] != -1]
    positive = [i for i in informative if entries[i]['label_coarse'] == 1 or entries[i]['label_refined'] == 1]
    positive_set = set(positive)
    negative = [i for i in informative if i not in positive_set]
    # Candidates arrive in base-score NMS order; negative sampling keeps the most
    # confident background errors. Positive subsampling is reproducibly uniform.
    if len(positive) > max(1, cap // 2):
        initial_positive = sorted(rng.choice(positive, max(1, cap // 2), replace=False).tolist())
    else:
        initial_positive = positive
    selected = initial_positive + negative[:max(0, cap - len(initial_positive))]
    selected_set = set(selected)
    selected += [i for i in positive if i not in selected_set][:max(0, cap - len(selected))]
    return sorted(selected[:cap])


def build_quality_cache(base, system, train_ds, base_cfg, cfg, cache_dir, base_sha, refiner_sha):
    dependencies = _dependencies('quality', train_ds, base_cfg, cfg, base_sha, refiner_sha)
    manifest = Path(cache_dir) / 'manifest.json'
    if manifest.exists():
        validate_manifest(manifest, dependencies)
        return manifest
    from .predict import collect_candidates, refine_candidates
    records, counts, rejections = [], Counter(), Counter()
    rng = np.random.default_rng(int(cfg.get('seed', 42)))
    cap = int(cfg.get('train_candidates_per_image', 64))
    if cap < 1:
        raise ValueError('train_candidates_per_image must be positive.')
    with _building(cache_dir) as root:
        for image_index, record in enumerate(train_ds.records):
            rgb, gt = train_ds.read_raw(image_index)
            gt = np.asarray(gt, dtype=bool)
            gt_areas = gt.sum(axis=(1, 2), dtype=np.int64)
            actual = collect_candidates(base, rgb, base_cfg, image_id=record['image_id'])
            refined = refine_candidates(system, rgb, actual, cfg, refiner='prior')
            if [item['candidate_id'] for item in actual] != [item['candidate_id'] for item in refined]:
                raise ValueError('Refinement changed candidate IDs/count/order while building quality cache.')
            counts['images'] += 1
            counts['actual_candidates'] += len(actual)
            entries = []
            for coarse_candidate, refined_candidate in zip(actual, refined):
                coarse = _decode_segmentation(coarse_candidate['segmentation'], rgb.shape[:2])
                final = _decode_segmentation(refined_candidate['segmentation'], rgb.shape[:2])
                coarse_ious, final_ious = native_mask_ious(coarse, gt, gt_areas), native_mask_ious(final, gt, gt_areas)
                coarse_iou = float(coarse_ious.max()) if len(coarse_ious) else 0.
                refined_iou = float(final_ious.max()) if len(final_ious) else 0.
                label_coarse, label_refined = _quality_label(coarse_iou, cfg), _quality_label(refined_iou, cfg)
                counts[f'coarse_label_{label_coarse}_before_cap'] += 1
                counts[f'refined_label_{label_refined}_before_cap'] += 1
                counts['refinement_fallbacks'] += int(refined_candidate.get('refinement_fallback', False))
                if label_coarse == label_refined == -1:
                    rejections['both_quality_labels_ambiguous'] += 1
                entries.append({'candidate': coarse_candidate, 'final_candidate': refined_candidate,
                                'coarse_iou': coarse_iou, 'refined_iou': refined_iou,
                                'label_coarse': label_coarse, 'label_refined': label_refined})
            selected = _select_quality(entries, cap, rng)
            counts['quality_selected'] += len(selected)
            counts['quality_not_selected'] += len(entries) - len(selected)
            for index in selected:
                item = entries[index]
                candidate = item['candidate']
                coarse = _decode_segmentation(candidate['segmentation'], rgb.shape[:2])
                final = _decode_segmentation(item['final_candidate']['segmentation'], rgb.shape[:2])
                box = candidate_box(candidate['center'], candidate['rays'], rgb.shape[:2], cfg)
                patch = extract_patch(rgb, coarse, candidate['center'], box, cfg)
                # This is the SAME native-mask re-sampling path used at inference,
                # including empty-refinement fallback, not the raw sigmoid grid.
                patch['refined'] = sample_mask(final, box, int(cfg.get('patch_size', 128))).astype(np.float32)
                patch['labels_coarse'] = np.asarray(item['label_coarse'], np.float32)
                patch['labels_refined'] = np.asarray(item['label_refined'], np.float32)
                details = {key: item[key] for key in ('coarse_iou', 'refined_iou', 'label_coarse', 'label_refined')}
                details.update(source='actual', candidate_id=str(candidate['candidate_id']),
                               image_id=int(record['image_id']), file_name=record['file_name'],
                               base_score=float(candidate['score']), box=box.tolist(),
                               refinement_fallback=bool(item['final_candidate'].get('refinement_fallback', False)))
                _record(root, records, patch, details)
        if not records:
            raise ValueError('No informative actual proposals for quality training; inspect the fixed base/refiner predictions.')
        if _source_hashes() != dependencies['source_hashes']:
            raise RuntimeError('Source changed while constructing cache; rebuild from a fixed source snapshot.')
        return _finish(root, 'quality', dependencies, records, counts, rejections)


def _augment_patch(arrays):
    arrays = {key: np.asarray(value).copy() for key, value in arrays.items()}
    horizontal, vertical, turns = random.random() < .5, random.random() < .5, random.randrange(4)
    for key, value in arrays.items():
        if value.ndim < 2:
            continue
        if horizontal:
            value = value[:, ::-1]
        if vertical:
            value = value[::-1]
        arrays[key] = np.rot90(value, turns, axes=(0, 1)).copy()
    rgb = arrays['rgb'].astype(np.float32) * random.uniform(.9, 1.1)
    mean = rgb.mean(axis=(0, 1), keepdims=True)
    rgb = (rgb - mean) * random.uniform(.9, 1.1) + mean
    rgb *= arrays['valid'][:, :, None]
    arrays['rgb'] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return arrays


class PatchDataset:
    """Map-style torch dataset with lazy torch import and verified source files."""
    def __init__(self, manifest, stage='refiner', augment=True):
        self.path = Path(manifest)
        self.manifest = validate_manifest(self.path)
        if stage != self.manifest['stage']:
            raise ValueError(f"Requested {stage} dataset from {self.manifest['stage']} cache.")
        self.stage, self.augment = stage, bool(augment)
        self.records = self.manifest['records']
        self.fingerprint = self.manifest['fingerprint']
        self.metadata = deepcopy(self.manifest['metadata'])
        self.metadata['dependencies'] = deepcopy(self.manifest['dependencies'])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import torch
        with np.load(self.path.parent / self.records[index]['file'], allow_pickle=False) as stored:
            arrays = {key: stored[key].copy() for key in stored.files}
        expected = {'rgb', 'coarse', 'center', 'valid', 'target'} if self.stage == 'refiner' else {
            'rgb', 'coarse', 'center', 'valid', 'refined', 'labels_coarse', 'labels_refined'}
        if set(arrays) != expected:
            raise ValueError('Patch record keys disagree with its cache stage.')
        if self.augment:
            arrays = _augment_patch(arrays)
        result = {'rgb': torch.from_numpy(np.ascontiguousarray(arrays['rgb'].transpose(2, 0, 1))).float() / 255.}
        for key, value in arrays.items():
            if key == 'rgb':
                continue
            if value.ndim == 2:
                value = value[None]
            result[key] = torch.from_numpy(np.ascontiguousarray(value)).float() if value.ndim else torch.tensor(float(value))
        return result
