"""Out-of-fold (OOF) candidate generation with the frozen V2/V3 training code.

For every fold k a detector and a prior refiner are trained from scratch on the
other folds only (protocol rule 3: no warm start from a full-train checkpoint),
then the fold-k images receive candidates, refined masks and exact native GT
IoUs. Validation-split images select the checkpoint epochs exactly as in V3;
held-out fold images are never consulted before their own candidates are
written. The fixed validation/test pools live in ``v3_reference``.

Caches are JSON lines plus a manifest committed last. Crops are not stored:
``center``/``rays``/``refinement_box`` reproduce them with ``cyststar_v3.geometry``.

Interrupted runs: the frozen engines save a full snapshot to ``*_best`` and then
to ``*_last`` each epoch, and the V3 patch cache holds a build lock. A runtime
kill between those writes leaves states the engines refuse to resume. With
``repair=True`` (one writer per run directory) they are repaired losslessly
where possible (base: promote the newer best snapshot) and otherwise restarted
after moving the files to ``_interrupted/`` (refiner heads, stale cache lock).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
import warnings

import numpy as np

from cyststar_v2.config import resolve_config as resolve_base_config
from cyststar_v2.data import CystDataset
from cyststar_v3.config import resolve_config as resolve_v3_config
from cyststar_v3.engine import sha256_file, source_fingerprint
from cyststar_v3.geometry import native_mask_ious
from .groups import check_folds, held_out_file_names, load_folds, training_file_names
from .subset import SubsetDataset

SCHEMA = 'cyststar_v4.oof_cache.v1'
CANDIDATES_FILE = 'candidates.jsonl'
MANIFEST_FILE = 'manifest.json'
# V3 notebook settings (cell 7) with the OOF epoch budget from protocol Step 2.
BASE_DEFAULTS = {'batch_size': 2, 'crop_size': 640, 'inference_mode': 'full', 'proposal_min_score': .001,
                 'ap_min_score': 0., 'candidate_max_dets': 300, 'base_epochs': 90}
V3_DEFAULTS = {'refiner_epochs': 40, 'quality_epochs': 20, 'patch_batch_size': 32, 'patch_size': 128,
               'crop_context': 1.5, 'refiner_width': 16, 'lr': 3e-4, 'boundary_weight': 1., 'boundary_width': 2,
               'amp': True, 'eval_every': 5}
ROW_KEYS = ('split', 'fold', 'seed', 'image_id', 'file_name', 'candidate_id', 'base_score', 'center', 'rays',
            'bbox_coarse', 'bbox_refined', 'coarse_rle', 'refined_rle', 'refinement_box', 'refinement_fallback',
            'area_coarse', 'area_refined', 'iou_coarse_refined', 'gt_iou_coarse', 'gt_iou_refined',
            'gt_index_coarse', 'gt_index_refined', 'n_gt')
REFINER_MODES = ('plain', 'prior')
# cyststar_v3.patches: _quality_label thresholds and the per-image quality-cache budget.
QUALITY_POSITIVE_IOU, QUALITY_NEGATIVE_IOU, V3_TRAIN_CANDIDATES_PER_IMAGE = .5, .1, 64
V3_TRAINING_NEGATIVES_DOCUMENTED = {
    'source': 'protocol section 1 (reported there; not recomputed here)', 'n_negative': 10997,
    'negatives_score_ge_0.8': 24, 'negatives_score_ge_0.9': 3, 'geometry': 'unspecified'}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def v2_v3_source_hashes():
    """V3's source fingerprint with POSIX keys (V3 keys use the OS separator, so Windows != Colab)."""
    return {key.replace('\\', '/'): value for key, value in source_fingerprint()['files'].items()}


def v4_source_hashes():
    root = Path(__file__).resolve().parent
    return {f'cyststar_v4/{path.name}': sha256_file(path) for path in sorted(root.glob('*.py'))}


def runtime_versions():
    """The versions the frozen engines compare on resume / cache reuse (cyststar_v3.patches._versions)."""
    result = {'python': platform.python_version()}
    for package in ('numpy', 'scipy', 'torch', 'timm', 'pycocotools'):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def check_environment(path):
    """Record runtime versions on first use; later calls report every difference (resume needs equality)."""
    path = Path(path)
    current = runtime_versions()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(current, indent=2) + '\n', encoding='utf-8')
        return {'recorded': current, 'current': current, 'changed': {}}
    recorded = json.loads(path.read_text(encoding='utf-8'))
    changed = {key: [recorded.get(key), current.get(key)] for key in sorted(set(recorded) | set(current))
               if recorded.get(key) != current.get(key)}
    if changed:
        warnings.warn(f'Runtime versions differ from {path}: {changed}. Interrupted base/refiner stages cannot resume '
                      '(the V2/V3 engines refuse) and incomplete refiner patch caches are rejected as stale; '
                      'completed OOF caches remain valid.')
    return {'recorded': recorded, 'current': current, 'changed': changed}


def folds_fingerprint(folds):
    return hashlib.sha256(json.dumps(_plain(folds), sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _load_checkpoint(path):
    import torch
    checkpoint = torch.load(str(path), map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or 'epoch' not in checkpoint:
        raise ValueError(f'Not a training checkpoint: {path}')
    return checkpoint


def stage_status(last_path, epochs):
    """'complete' when the last snapshot reached the schedule, 'resume' when partial, else 'fresh'."""
    last_path = Path(last_path)
    if not last_path.exists():
        return 'fresh'
    epoch = int(_load_checkpoint(last_path)['epoch'])
    if epoch > int(epochs):
        raise ValueError(f'{last_path} recorded epoch {epoch} beyond the configured {epochs} epochs; '
                         'the schedule changed, use a new output directory')
    return 'complete' if epoch == int(epochs) else 'resume'


def _atomic_copy(source, destination):
    destination = Path(destination)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp', dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _move_aside(paths, out_dir, reason):
    """Keep evidence of an interrupted stage instead of deleting it."""
    root = Path(out_dir) / '_interrupted'
    index = 0
    while (root / f'{index:03d}').exists():
        index += 1
    target = root / f'{index:03d}'
    target.mkdir(parents=True)
    for path in paths:
        shutil.move(str(path), str(target / Path(path).name))
    (target / 'reason.txt').write_text(reason + '\n', encoding='utf-8')
    return f'{reason}; moved {[Path(p).name for p in paths]} to {target}'


def repair_base_stage(base_dir, repair=False):
    """Fix a kill between V2 fit_base's per-epoch writes (base_best.pt, then base_last.pt).

    Both writes store the *same* full training snapshot, so a best file that is
    newer than base_last.pt (or a missing base_last.pt) is exactly the lost last
    snapshot: promoting it is lossless and the engine resumes normally.
    """
    base_dir = Path(base_dir)
    best_path, last_path = base_dir / 'base_best.pt', base_dir / 'base_last.pt'
    if not best_path.exists():
        if last_path.exists():
            raise ValueError(f'{last_path} exists without base_best.pt; the V2 engine cannot resume this run. '
                             'Move the fold directory aside and start it again.')
        return []
    best = _load_checkpoint(best_path)
    best_epoch = int(best['epoch'])
    last = _load_checkpoint(last_path) if last_path.exists() else None
    if last is not None and int(last['epoch']) >= best_epoch:
        if int(last.get('best_epoch', -1)) != best_epoch:
            raise ValueError(f'{base_dir}: base_last.pt selects epoch {last.get("best_epoch")} but base_best.pt is '
                             f'epoch {best_epoch}; this is not an interruption window. Inspect the directory.')
        return []
    if int(best.get('best_epoch', -1)) != best_epoch:
        raise ValueError(f'{best_path} is not a self-consistent best snapshot')
    message = (f'{base_dir}: run killed between saving base_best.pt (epoch {best_epoch}) and base_last.pt '
               f'({"missing" if last is None else "epoch " + str(int(last["epoch"]))})')
    if not repair:
        raise RuntimeError(message + '; rerun with repair=True to promote base_best.pt to base_last.pt (lossless).')
    _atomic_copy(best_path, last_path)
    return [message + '; promoted base_best.pt to base_last.pt']


def _linked_base(path):
    checkpoint = _load_checkpoint(path)
    return checkpoint.get('base_sha256', checkpoint.get('metadata', {}).get('base_sha256'))


def repair_refiner_stage(out_dir, base_path, repair=False):
    """Detect refiner artefacts the V3 engine would refuse and, with ``repair``, move them aside.

    Cases: (1) checkpoints or patch cache linked to a different base file;
    (2) a stale ``cache_refiner/.build.lock`` without a manifest (builder killed);
    (3) best heads and ``refiner_last.pt`` that disagree (killed between the
    head writes and the last snapshot). Case 3 cannot be repaired losslessly
    because V3 stores head-only best files, so the stage restarts; the
    completed patch cache is kept.
    """
    out_dir, actions = Path(out_dir), []
    base_sha = sha256_file(base_path)
    cache_dir = out_dir / 'cache_refiner'
    manifest_path, lock_path = cache_dir / MANIFEST_FILE, cache_dir / '.build.lock'
    heads = {mode: out_dir / f'refiner_{mode}_best.pt' for mode in REFINER_MODES}
    last_path = out_dir / 'refiner_last.pt'
    checkpoints = [path for path in (*heads.values(), last_path) if path.exists()]
    stale = [path.name for path in checkpoints if _linked_base(path) != base_sha]
    if manifest_path.exists():
        cache_base = json.loads(manifest_path.read_text(encoding='utf-8')).get('dependencies', {}).get('base_sha256')
        if cache_base != base_sha:
            stale.append('cache_refiner')
    if stale:
        message = f'{out_dir}: refiner artefacts {stale} belong to a different base checkpoint than {base_path}'
        if not repair:
            raise ValueError(message + '; rerun with repair=True to move them aside, or use a new fold directory.')
        actions.append(_move_aside(checkpoints + ([cache_dir] if cache_dir.exists() else []), out_dir, message))
        print('[repair]', actions[-1])
        return actions
    if lock_path.exists() and not manifest_path.exists():
        message = f'{lock_path}: stale lock from a killed refiner patch-cache build'
        if not repair:
            raise RuntimeError(message + '; rerun with repair=True (single writer per run directory) to rebuild the cache.')
        actions.append(_move_aside([cache_dir], out_dir, message))
        print('[repair]', actions[-1])
    if checkpoints:
        consistent = last_path.exists() and all(path.exists() for path in heads.values())
        if consistent:
            last = _load_checkpoint(last_path)
            for mode, path in heads.items():
                if (sha256_file(path) != last.get('best_head_hashes', {}).get(mode)
                        or int(_load_checkpoint(path)['epoch']) != int(last.get('best_epochs', {}).get(mode) or -1)):
                    consistent = False
        if not consistent:
            message = f'{out_dir}: refiner best heads and refiner_last.pt disagree (run killed mid-epoch save)'
            if not repair:
                raise RuntimeError(message + '; rerun with repair=True to restart the refiner stage (patch cache kept).')
            actions.append(_move_aside(checkpoints, out_dir, message))
            print('[repair]', actions[-1])
    return actions


def fold_datasets(data_dir, folds, fold, base_cfg):
    """Train subset (augmented), held-out subset (plain reader) and the real validation split."""
    train_full = CystDataset(data_dir, 'train', training=True, cfg=base_cfg)
    all_names = [record['file_name'] for record in train_full.records]
    check_folds(folds, expected_file_names=all_names)
    held = held_out_file_names(folds, fold)
    used = training_file_names(folds, fold)
    if set(held) & set(used):
        raise AssertionError('Held-out and training images overlap')
    if set(held) | set(used) != set(all_names) or not held or not used:
        raise AssertionError('Fold does not partition the train split')
    train_subset = SubsetDataset(train_full, used)
    held_subset = SubsetDataset(CystDataset(data_dir, 'train', training=False, cfg=base_cfg), held)
    valid = CystDataset(data_dir, 'valid', cfg=base_cfg)
    return train_subset, held_subset, valid


def assert_no_leak(train_subset, held_subset, base_metadata, refiner_metadata=(), refiner_cache=None):
    """Rule 3 for both models: every artefact declares the fold training subset, never a held-out image.

    ``base_metadata``/``refiner_metadata`` are checkpoint metadata dicts; the
    subset fingerprint hashes the member file names, so equality proves the
    membership. ``refiner_cache`` (the V3 patch-cache manifest) is also checked
    record by record when available.
    """
    held, used = set(held_subset.file_names), set(train_subset.file_names)
    overlap = held & used
    if overlap:
        raise AssertionError(f'Leak: {len(overlap)} held-out images were in the training subset')
    if base_metadata.get('data_fingerprints', {}).get('train') != train_subset.fingerprint:
        raise AssertionError('Base checkpoint was not trained on the declared fold training subset')
    for metadata in refiner_metadata:
        if metadata.get('data_fingerprints', {}).get('train') != train_subset.fingerprint:
            raise AssertionError('Refiner checkpoint was not trained on the declared fold training subset')
        cache_data = metadata.get('cache_metadata', {}).get('dependencies', {}).get('data_fingerprint')
        if cache_data is not None and cache_data != train_subset.fingerprint:
            raise AssertionError('Refiner checkpoint was trained from a patch cache of another image set')
    if refiner_cache is not None:
        if refiner_cache.get('dependencies', {}).get('data_fingerprint') != train_subset.fingerprint:
            raise AssertionError('Refiner patch cache was not built from the fold training subset')
        names = {record.get('file_name') for record in refiner_cache.get('records', [])}
        if names & held:
            raise AssertionError(f'Leak: the refiner patch cache contains {len(names & held)} held-out images')
        if not names <= used:
            raise AssertionError('Refiner patch cache contains images outside the fold training subset')


def train_fold_models(train_subset, valid, out_dir, base_cfg, v3_cfg, repair=False):
    """Train (or resume) the fold detector and refiners; return the base checkpoint path."""
    from cyststar_v2.engine import fit_base
    from cyststar_v3.engine import fit_refiners
    out_dir = Path(out_dir)
    base_dir = out_dir / 'base'
    base_cfg = dict(base_cfg, out_dir=str(base_dir))
    for action in repair_base_stage(base_dir, repair):
        print('[repair]', action)
    status = stage_status(base_dir / 'base_last.pt', base_cfg['base_epochs'])
    if status != 'complete':
        if status == 'resume':
            base_cfg['base_resume_path'] = str(base_dir / 'base_last.pt')
        fit_base(base_cfg, train_subset, valid)
    base_path = base_dir / 'base_best.pt'
    if not base_path.exists():
        raise FileNotFoundError(f'Base training finished without {base_path}')
    v3_cfg = dict(v3_cfg, out_dir=str(out_dir))
    repair_refiner_stage(out_dir, base_path, repair)
    status = stage_status(out_dir / 'refiner_last.pt', v3_cfg['refiner_epochs'])
    if status != 'complete':
        if status == 'resume':
            v3_cfg['refiner_resume_path'] = str(out_dir / 'refiner_last.pt')
        fit_refiners(base_path, train_subset, valid, v3_cfg)
    return base_path


def _rle_area(rle):
    from pycocotools import mask as mask_utils
    return int(mask_utils.area(rle))


def build_row(split, fold, seed, record, candidate_id, base_score, center, rays, coarse_rle, refined_rle,
              refinement_box, refinement_fallback, gt, gt_areas):
    """One cache row; GT only labels the row (IoUs) and never alters candidate geometry or scores."""
    from pycocotools import mask as mask_utils
    from cyststar_v3.predict import decode_rle
    shape = (int(record['height']), int(record['width']))
    coarse, final = decode_rle(coarse_rle, shape), decode_rle(refined_rle, shape)
    coarse_ious = native_mask_ious(coarse, gt, gt_areas)
    refined_ious = native_mask_ious(final, gt, gt_areas)
    return {'split': split, 'fold': fold, 'seed': seed, 'image_id': int(record['image_id']),
            'file_name': record['file_name'], 'candidate_id': str(candidate_id), 'base_score': float(base_score),
            'center': [float(v) for v in center], 'rays': [float(v) for v in rays],
            'bbox_coarse': [float(v) for v in mask_utils.toBbox(coarse_rle)],
            'bbox_refined': [float(v) for v in mask_utils.toBbox(refined_rle)],
            'coarse_rle': coarse_rle, 'refined_rle': refined_rle,
            'refinement_box': [float(v) for v in refinement_box], 'refinement_fallback': bool(refinement_fallback),
            'area_coarse': _rle_area(coarse_rle), 'area_refined': _rle_area(refined_rle),
            'iou_coarse_refined': float(mask_utils.iou([coarse_rle], [refined_rle], [0])[0, 0]),
            'gt_iou_coarse': float(coarse_ious.max()) if len(coarse_ious) else 0.,
            'gt_iou_refined': float(refined_ious.max()) if len(refined_ious) else 0.,
            'gt_index_coarse': int(np.argmax(coarse_ious)) if len(coarse_ious) else -1,
            'gt_index_refined': int(np.argmax(refined_ious)) if len(refined_ious) else -1,
            'n_gt': int(len(gt))}


def candidate_rows(base, system, ds, base_cfg, cfg, split, fold, seed=None, quality=False):
    """Candidates, prior-refined masks and exact GT IoUs for every image of ``ds`` (live inference).

    With ``quality=True`` the V3 refined quality head score is also recorded so
    the V3 B row can be reproduced from the cache.
    """
    from cyststar_v3.predict import collect_candidates, refine_candidates, _verify_candidates
    from tqdm.auto import tqdm
    rows, summary = [], []
    for index in tqdm(range(len(ds)), desc=f'candidates {split}/{fold}', leave=False):
        rgb, gt = ds.read_raw(index)
        record = ds.records[index]
        gt = np.asarray(gt, dtype=bool)
        gt_areas = gt.sum(axis=(1, 2), dtype=np.int64)
        candidates = collect_candidates(base, rgb, base_cfg, image_id=int(record['image_id']))
        refined = refine_candidates(system, rgb, candidates, cfg, refiner='prior')
        if [c['candidate_id'] for c in candidates] != [r['candidate_id'] for r in refined]:
            raise ValueError('Refinement changed candidate identity or order')
        scored = _verify_candidates(system, rgb, refined, cfg, 'refined') if quality else refined
        for coarse_item, refined_item, scored_item in zip(candidates, refined, scored):
            row = build_row(split, fold, seed, record, coarse_item['candidate_id'], coarse_item['base_score'],
                            coarse_item['center'], coarse_item['rays'], coarse_item['segmentation'],
                            refined_item['segmentation'], refined_item['refinement_box'],
                            refined_item['refinement_fallback'], gt, gt_areas)
            if quality:
                row['v3_quality_refined'] = float(scored_item['quality_score'])
                row['v3_score_refined_verified'] = float(scored_item['score'])
            rows.append(row)
        summary.append({'image_id': int(record['image_id']), 'file_name': record['file_name'],
                        'n_gt': int(len(gt)), 'n_candidates': len(candidates),
                        'n_fallback': sum(r['refinement_fallback'] for r in refined)})
    return rows, summary


def write_cache(cache_dir, rows, summary, dependencies, extra=None):
    """Write candidates.jsonl then a manifest (hash of the rows file) last, atomically."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows_path = cache_dir / CANDIDATES_FILE
    fd, temporary = tempfile.mkstemp(prefix=CANDIDATES_FILE + '.', suffix='.tmp', dir=cache_dir)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(_plain(row), ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, rows_path)
    manifest = {'schema': SCHEMA, 'complete': True, 'dependencies': _plain(dependencies),
                'n_rows': len(rows), 'n_images': len(summary), 'per_image': summary,
                'rows_sha256': sha256_file(rows_path), 'rows_file': CANDIDATES_FILE,
                'row_keys': list(ROW_KEYS), 'crops_stored': False,
                'crop_rule': 'cyststar_v3.geometry.candidate_box(center, rays) + extract_patch; refinement_box recorded',
                **(_plain(extra) if extra else {})}
    manifest_path = cache_dir / MANIFEST_FILE
    temporary = cache_dir / (MANIFEST_FILE + '.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, manifest_path)
    return manifest_path


def load_cache(cache_dir, expected=None, strict_versions=False):
    """Validate the manifest, the rows hash and (optionally) exact dependencies; return (manifest, rows)."""
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / MANIFEST_FILE).read_text(encoding='utf-8'))
    if manifest.get('schema') != SCHEMA or manifest.get('complete') is not True:
        raise ValueError(f'Incomplete or unsupported OOF cache: {cache_dir}')
    rows_path = cache_dir / manifest['rows_file']
    if not rows_path.is_file() or sha256_file(rows_path) != manifest['rows_sha256']:
        raise ValueError(f'OOF cache rows are missing or corrupted: {rows_path}')
    deps = manifest['dependencies']
    recorded = {key.replace('\\', '/'): value for key, value in (deps.get('source_hashes_v2_v3') or {}).items()}
    if recorded != v2_v3_source_hashes():
        raise ValueError('Stale OOF cache: cyststar_v2/cyststar_v3 sources differ from the producer')
    if strict_versions and deps.get('versions') != runtime_versions():
        raise ValueError('OOF cache was produced under different library versions')
    if expected is not None:
        for key, value in expected.items():
            if deps.get(key) != _plain(value):
                raise ValueError(f'OOF cache dependency mismatch: {key}')
    rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != manifest['n_rows']:
        raise ValueError('OOF cache row count disagrees with its manifest')
    return manifest, rows


def cache_is_complete(cache_dir, expected=None):
    try:
        load_cache(cache_dir, expected)
        return True
    except (FileNotFoundError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def resolve_configs(seed, device, base_overrides=None, v3_overrides=None):
    base_cfg = resolve_base_config({**BASE_DEFAULTS, **(base_overrides or {}), 'seed': int(seed), 'device': device,
                                    'live_plot': False})
    v3_cfg = resolve_v3_config({**V3_DEFAULTS, **(v3_overrides or {}), 'seed': int(seed), 'device': device,
                                'live_plot': False})
    return base_cfg, v3_cfg


def _semantic(cfg):
    runtime = {'data_dir', 'out_dir', 'device', 'num_workers', 'live_plot', 'base_resume_path',
               'verifier_resume_path', 'refiner_resume_path', 'quality_resume_path'}
    return {key: value for key, value in cfg.items() if key not in runtime}


def run_fold(data_dir, folds, fold, out_root, seed=42, device='cuda', base_overrides=None, v3_overrides=None,
             repair=False):
    """Train fold models (resumable) and write the held-out candidate cache; skip when complete."""
    from cyststar_v3.engine import load_experiment
    fold = int(fold)
    out_dir = Path(out_root) / f'seed{int(seed)}' / f'fold{fold}'
    cache_dir = out_dir / 'oof_candidates'
    base_cfg, v3_cfg = resolve_configs(seed, device, base_overrides, v3_overrides)
    train_subset, held_subset, valid = fold_datasets(data_dir, folds, fold, base_cfg)
    expected = {'folds_fingerprint': folds_fingerprint(folds), 'fold': fold, 'seed': int(seed),
                'train_subset_fingerprint': train_subset.fingerprint, 'held_subset_fingerprint': held_subset.fingerprint,
                'base_config': _semantic(base_cfg), 'v3_config': _semantic(v3_cfg)}
    if cache_is_complete(cache_dir, expected):
        print(f'fold {fold} seed {seed}: cache complete, skipping')
        return cache_dir
    base_path = train_fold_models(train_subset, valid, out_dir, base_cfg, v3_cfg, repair=repair)
    base, system, base_cfg_loaded, cfg_loaded, meta = load_experiment(base_path, out_dir, device=device, require_quality=False)
    refiner_metadata = [_load_checkpoint(out_dir / f'refiner_{mode}_best.pt')['metadata'] for mode in REFINER_MODES]
    cache_manifest = out_dir / 'cache_refiner' / MANIFEST_FILE
    refiner_cache = json.loads(cache_manifest.read_text(encoding='utf-8')) if cache_manifest.exists() else None
    assert_no_leak(train_subset, held_subset, meta['base']['base'], refiner_metadata, refiner_cache)
    if _semantic(base_cfg_loaded) != _semantic(base_cfg) or _semantic(cfg_loaded) != _semantic(v3_cfg):
        raise ValueError('Loaded fold checkpoints carry a different configuration than requested')
    rows, summary = candidate_rows(base, system, held_subset, base_cfg_loaded, cfg_loaded, split='train', fold=fold,
                                   seed=int(seed))
    dependencies = {**expected, 'split': 'train', 'kind': 'oof',
                    'train_file_names': train_subset.file_names, 'held_out_file_names': held_subset.file_names,
                    'valid_fingerprint': valid.fingerprint, 'checkpoint_hashes': meta['checkpoint_hashes'],
                    'base_epoch': meta['base']['base_epoch'], 'refiners': meta['refiners'],
                    'leak_checks': {'base_and_refiner_metadata': True, 'refiner_patch_cache_records': refiner_cache is not None},
                    'source_hashes_v2_v3': v2_v3_source_hashes(), 'source_hashes_v4': v4_source_hashes(),
                    'versions': runtime_versions(), 'selection': 'base/refiner epochs selected on the validation split (as V3)'}
    extra = {'negative_report': negative_score_report(rows), 'v3_protocol_negative_report': v3_protocol_negative_report(rows)}
    manifest = write_cache(cache_dir, rows, summary, dependencies, extra=extra)
    print(f'fold {fold} seed {seed}: {len(rows)} candidates from {len(summary)} held-out images -> {manifest}')
    return cache_dir


def _v3_label(iou):
    return 1 if iou >= QUALITY_POSITIVE_IOU else 0 if iou <= QUALITY_NEGATIVE_IOU else -1


def negative_score_report(rows, thresholds=(.5, .8, .9)):
    """Base-score distribution of all cached negatives (GT IoU <= 0.1) per mask geometry."""
    report = {'n_rows': len(rows), 'positive_iou': QUALITY_POSITIVE_IOU, 'negative_iou': QUALITY_NEGATIVE_IOU,
              'scope': 'every cached candidate (<= 300 per image)'}
    for geometry in ('coarse', 'refined'):
        labels = [(_v3_label(row[f'gt_iou_{geometry}']), row['base_score']) for row in rows]
        negatives = [score for label, score in labels if label == 0]
        positives = [score for label, score in labels if label == 1]
        report[geometry] = {'n_negative': len(negatives), 'n_positive': len(positives),
                            'n_ambiguous': len(rows) - len(negatives) - len(positives),
                            **{f'negatives_score_ge_{t:g}': sum(s >= t for s in negatives) for t in thresholds},
                            **{f'positives_score_ge_{t:g}': sum(s >= t for s in positives) for t in thresholds}}
    by_fold = Counter(str(row['fold']) for row in rows)
    report['rows_per_fold'] = dict(sorted(by_fold.items()))
    return report


def _candidate_index(row):
    return int(str(row['candidate_id']).rsplit(':', 1)[-1])


def v3_protocol_select(rows, cap=V3_TRAIN_CANDIDATES_PER_IMAGE):
    """Replay of V3's quality-cache selection (cyststar_v3.patches._select_quality).

    Per image V3 keeps at most cap//2 positives (positive in either geometry)
    and fills the budget with informative non-positives in base-score (NMS)
    order. The number of negatives kept depends only on how many positives are
    kept, so negative counts are exact; which positives V3 samples at random only
    affects the rare positive that is a negative in the other geometry (taken
    here in base-score order).

    Returns ``(selected, n_images)`` with ``selected`` a list of
    ``(row, (coarse_label, refined_label))``.
    """
    by_image = defaultdict(list)
    for row in rows:
        by_image[(row.get('seed'), str(row['fold']), int(row['image_id']))].append(row)
    selected = []
    for items in by_image.values():
        items = sorted(items, key=_candidate_index)
        labels = [(_v3_label(row['gt_iou_coarse']), _v3_label(row['gt_iou_refined'])) for row in items]
        informative = [i for i, pair in enumerate(labels) if pair != (-1, -1)]
        positive = [i for i in informative if 1 in labels[i]]
        negative = [i for i in informative if 1 not in labels[i]]
        kept_positive = positive[:min(len(positive), max(1, cap // 2))]
        kept_negative = negative[:max(0, cap - len(kept_positive))]
        topped_up = positive[len(kept_positive):][:max(0, cap - len(kept_positive) - len(kept_negative))]
        selected.extend((items[i], labels[i]) for i in kept_positive + kept_negative + topped_up)
    return selected, len(by_image)


def v3_protocol_negative_report(rows, cap=V3_TRAIN_CANDIDATES_PER_IMAGE, thresholds=(.5, .8, .9)):
    """Negative counts under V3's own quality-cache selection (see ``v3_protocol_select``).

    This makes the OOF numbers directly comparable with ``v3_training_negative_report``.
    """
    selected, n_images = v3_protocol_select(rows, cap)
    report = {'cap_per_image': cap, 'n_images': n_images, 'n_records': len(selected),
              'scope': 'V3 quality-cache selection replayed on these candidates'}
    for position, geometry in enumerate(('coarse', 'refined')):
        negatives = [row['base_score'] for row, pair in selected if pair[position] == 0]
        report[geometry] = {'n_negative': len(negatives),
                            **{f'negatives_score_ge_{t:g}': sum(s >= t for s in negatives) for t in thresholds}}
    return report


def v3_training_negative_report(v3_run_dir, thresholds=(.5, .8, .9)):
    """Negatives the V3 quality heads were trained on (records with label_<geometry> == 0)."""
    manifest = Path(v3_run_dir) / 'cache_quality' / MANIFEST_FILE
    if not manifest.is_file():
        warnings.warn(f'V3 quality cache manifest not found at {manifest}; reporting the protocol section 1 figures '
                      'instead (copy the cache_quality/manifest.json of the V3 run to recompute them).')
        return {'available': False, 'expected_path': str(manifest), 'documented': V3_TRAINING_NEGATIVES_DOCUMENTED}
    data = json.loads(manifest.read_text(encoding='utf-8'))
    records = data['records']
    report = {'available': True, 'source': str(manifest), 'n_records': len(records),
              'cap_per_image': data.get('dependencies', {}).get('cache_config', {}).get('train_candidates_per_image'),
              'scope': 'V3 quality cache: in-sample candidates of the full-train detector'}
    for geometry in ('coarse', 'refined'):
        negatives = [record['base_score'] for record in records if record.get(f'label_{geometry}') == 0]
        report[geometry] = {'n_negative': len(negatives),
                            **{f'negatives_score_ge_{t:g}': sum(s >= t for s in negatives) for t in thresholds}}
    return report


def _quantile(ascending, q):
    """Linearly interpolated quantile of an ascending list (numpy's default rule); None when empty."""
    if not ascending:
        return None
    position = q * (len(ascending) - 1)
    low = int(position)
    high = min(low + 1, len(ascending) - 1)
    return ascending[low] + (ascending[high] - ascending[low]) * (position - low)


def _auc(positives, negatives):
    """P(a positive outscores a negative), ties counted half (Mann-Whitney U / n_pos n_neg)."""
    if not positives or not negatives:
        return None
    pairs = sorted([(score, 1) for score in positives] + [(score, 0) for score in negatives])
    rank_sum, start = 0., 0
    while start < len(pairs):
        stop = start
        while stop < len(pairs) and pairs[stop][0] == pairs[start][0]:
            stop += 1
        rank_sum += (start + 1 + stop) / 2 * sum(flag for _, flag in pairs[start:stop])
        start = stop
    n_pos, n_neg = len(positives), len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def rank_hardness(scored_labels, n_images, thresholds=(.5, .8)):
    """How strongly negatives compete with the positives of the same pool, independent of score calibration.

    Fold models see 60-75% of train and score positives lower than the
    full-train detector, so fixed thresholds (>= 0.8) mix "harder negatives"
    with "less confident detector". The positive score quantiles, the
    positive-vs-negative AUC of base_score and the negatives per image at or
    above the pool's own positive P25/P50 do not depend on that scale.
    ``scored_labels`` holds (base_score, label) with label 1/0/-1 (ignored).
    """
    positives = sorted(score for score, label in scored_labels if label == 1)
    negatives = sorted(score for score, label in scored_labels if label == 0)
    quantiles = {f'p{round(q * 100)}': _quantile(positives, q) for q in (.1, .25, .5, .75)}

    def per_image(count):
        return count / n_images if n_images else None

    report = {'n_images': n_images, 'n_positive': len(positives), 'n_negative': len(negatives),
              'positive_quantiles': quantiles, 'auc_base_score': _auc(positives, negatives),
              'negative_max': negatives[-1] if negatives else None}
    for name in ('p25', 'p50'):
        cut = quantiles[name]
        report[f'negatives_per_image_ge_positive_{name}'] = (
            None if cut is None else per_image(sum(score >= cut for score in negatives)))
    for t in thresholds:
        report[f'negatives_per_image_ge_{t:g}'] = per_image(sum(score >= t for score in negatives))
        report[f'positive_share_ge_{t:g}'] = (sum(score >= t for score in positives) / len(positives)
                                              if positives else None)
    return report


def step2_rank_report(oof_rows, valid_rows, v3_run_dir=None, cap=V3_TRAIN_CANDIDATES_PER_IMAGE):
    """Rank-based companion of the Step 2 negative report.

    Pools: the V3 in-sample quality cache (what the V3 verifier trained on),
    the OOF candidates of one seed and the fixed V3 valid pool, the last two
    both as V3 would select them (``cap`` per image) and in full. Test
    candidates are never read here.
    """
    geometries = ('coarse', 'refined')
    report = {'positive_iou': QUALITY_POSITIVE_IOU, 'negative_iou': QUALITY_NEGATIVE_IOU, 'cap_per_image': cap,
              'v3_training_cache': None}
    manifest = Path(v3_run_dir) / 'cache_quality' / MANIFEST_FILE if v3_run_dir else None
    if manifest is not None and manifest.is_file():
        records = json.loads(manifest.read_text(encoding='utf-8'))['records']
        n_images = len({record.get('image_id', record.get('file_name')) for record in records})
        report['v3_training_cache'] = {
            'source': str(manifest),
            **{g: rank_hardness([(r['base_score'], r.get(f'label_{g}')) for r in records], n_images)
               for g in geometries}}
    for name, rows in (('oof', oof_rows), ('fixed_v3_valid', valid_rows)):
        selected, n_images = v3_protocol_select(rows, cap)
        report[name] = {
            'v3_protocol': {g: rank_hardness([(row['base_score'], labels[i]) for row, labels in selected], n_images)
                            for i, g in enumerate(geometries)},
            'all_candidates': {g: rank_hardness([(row['base_score'], _v3_label(row[f'gt_iou_{g}'])) for row in rows],
                                                n_images) for g in geometries}}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train fold models and write out-of-fold candidate caches.')
    parser.add_argument('--data', required=True)
    parser.add_argument('--folds', required=True)
    parser.add_argument('--out', required=True, help='OOF run root, e.g. runs_v4/oof')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', default='all')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--base-epochs', type=int, default=BASE_DEFAULTS['base_epochs'])
    parser.add_argument('--refiner-epochs', type=int, default=V3_DEFAULTS['refiner_epochs'])
    parser.add_argument('--repair-interrupted', action='store_true',
                        help='repair or restart stages killed between checkpoint writes (one writer per run directory)')
    args = parser.parse_args(argv)
    folds = load_folds(args.folds)
    selected = range(folds['n_folds']) if args.fold == 'all' else [int(args.fold)]
    return [run_fold(args.data, folds, fold, args.out, seed=args.seed, device=args.device,
                     base_overrides={'base_epochs': args.base_epochs}, v3_overrides={'refiner_epochs': args.refiner_epochs},
                     repair=args.repair_interrupted) for fold in selected]


if __name__ == '__main__':
    main()
