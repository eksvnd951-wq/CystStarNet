"""V3 reference rows (protocol section 1, Step 0) and the fixed valid/test candidate pools (Step 2).

V3 saved every candidate it scored (``validation/valid_<mode>_predictions.json``
and ``test/<mode>/test_predictions.json``) together with metrics recording the
predictions' SHA256, the checkpoint hashes, the dataset and GT fingerprints and
the valid-selected operating threshold. Step 0 ("V3 결과 캐시로 ... 재계산"):

* re-score those files with the unchanged cyststar_v2 evaluator; the result
  must equal V3's saved metrics exactly and the protocol table to rounding;
* build the fixed valid/test pools from the same files, so the V4 baseline is
  V3's own candidate set by construction (no GPU re-inference, no AMP or
  hardware nondeterminism) and rows A/B scored from the cache equal V3's.

Re-inference with the V3 checkpoints is only a fallback when the prediction
files are absent. Any failed check stops the run (``ReproductionMismatch``)
after writing the full report.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from cyststar_v2.data import CystDataset
from cyststar_v2.metrics import _prepare, evaluate_coco
from cyststar_v3.engine import sha256_file
from .oof import (_plain, _semantic, build_row, cache_is_complete, candidate_rows, load_cache, negative_score_report,
                  runtime_versions, v2_v3_source_hashes, v3_protocol_negative_report, v4_source_hashes, write_cache)

V3_MODES = ('base', 'verified', 'refined', 'refined_verified', 'plain_refined')
FIXED_SPLITS = ('valid', 'test')
AB_ROWS = {'A_refined': ('refined', 'base_score'), 'B_refined_verified': ('refined_verified', 'v3_score_refined_verified')}
REQUIRED_MODES = ('refined', 'refined_verified')
AP_METRICS = ('mask_AP50', 'mask_AP75', 'mask_AP50_95')
OPERATING_METRICS = ('P', 'R', 'F1', 'MAE', 'RMSE')
# protocol section 1: test split, 24 images / 287 objects, COCO segm, rounded to 4 decimals.
V3_TABLE_TEST = {
    'base': {'mask_AP50': .7354, 'mask_AP75': .4041, 'mask_AP50_95': .4061},
    'verified': {'mask_AP50': .7319, 'mask_AP75': .3978, 'mask_AP50_95': .4029},
    'refined': {'mask_AP50': .7473, 'mask_AP75': .5591, 'mask_AP50_95': .4841},
    'refined_verified': {'mask_AP50': .7447, 'mask_AP75': .5586, 'mask_AP50_95': .4850},
    'plain_refined': {'mask_AP50': .7487, 'mask_AP75': .5356, 'mask_AP50_95': .4693}}
TABLE_TOLERANCE = 5e-5 + 1e-9   # half a unit in the 4th decimal
EXACT_TOLERANCE = 1e-9          # same predictions, same evaluator
V3_CHECKPOINT_FILES = {'base': 'base/base_best.pt', 'refiner_plain': 'refiner_plain_best.pt',
                       'refiner_prior': 'refiner_prior_best.pt', 'quality_coarse': 'quality_coarse_best.pt',
                       'quality_refined': 'quality_refined_best.pt'}


class ReproductionMismatch(AssertionError):
    """V3 reference rows could not be reproduced (protocol Step 0: stop and report)."""


def v3_digest(value):
    """The V3 notebook's ``digest``: SHA256 of canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def saved_paths(v3_run_dir, split, mode):
    root = Path(v3_run_dir)
    if split == 'valid':
        return root / 'validation' / f'valid_{mode}_predictions.json', root / 'validation' / f'valid_{mode}_metrics.json'
    if split == 'test':
        return root / 'test' / mode / 'test_predictions.json', root / 'test' / mode / 'test_metrics.json'
    raise ValueError(f'split must be one of {FIXED_SPLITS}')


def checkpoint_hashes_on_disk(v3_run_dir):
    root = Path(v3_run_dir)
    return {key: sha256_file(root / relative) if (root / relative).is_file() else None
            for key, relative in V3_CHECKPOINT_FILES.items()}


def load_saved(v3_run_dir, split, mode, disk_hashes=None):
    """(predictions, metrics, provenance) for one saved V3 mode, or None when its files are absent."""
    prediction_path, metrics_path = saved_paths(v3_run_dir, split, mode)
    if not prediction_path.is_file() or not metrics_path.is_file():
        return None
    predictions = json.loads(prediction_path.read_text(encoding='utf-8'))
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    inference = metrics.get('inference') or {}
    digest = v3_digest(predictions)
    recorded_sha, recorded_checkpoints = inference.get('predictions_sha256'), inference.get('checkpoint_hashes')
    disk = checkpoint_hashes_on_disk(v3_run_dir) if disk_hashes is None else disk_hashes
    provenance = {'predictions_file': str(prediction_path), 'metrics_file': str(metrics_path),
                  'model': metrics.get('model'), 'n_predictions': len(predictions), 'predictions_sha256': digest,
                  'predictions_sha256_recorded': recorded_sha,
                  'predictions_sha256_ok': None if recorded_sha is None else digest == recorded_sha,
                  'dataset_fingerprint': metrics.get('protocol', {}).get('dataset_fingerprint'),
                  'gt_annotations_fingerprint': metrics.get('protocol', {}).get('gt_annotations_fingerprint'),
                  'operating_threshold': metrics.get('operating_threshold'),
                  'checkpoint_hashes_recorded': recorded_checkpoints,
                  'checkpoint_hashes_match_disk': None if not recorded_checkpoints else {
                      key: None if disk.get(key) is None else disk[key] == value
                      for key, value in recorded_checkpoints.items()}}
    return predictions, metrics, provenance


def score_config_from(metrics):
    protocol = metrics['protocol']
    return {'ap_min_score': float(protocol['ap_min_score']), 'candidate_max_dets': int(protocol['candidate_max_dets']),
            'mask_threshold': float(protocol['mask_threshold'])}


def evaluate_detections(truth, detections, score_config, operating_threshold):
    """The cyststar_v2 evaluator with ``score_predictions``' guards, without writing artefacts."""
    cap, floor = int(score_config['candidate_max_dets']), float(score_config['ap_min_score'])
    counts = Counter(int(item['image_id']) for item in detections)
    if any(count > cap for count in counts.values()):
        raise ValueError('Detections exceed candidate_max_dets for some image')
    if any(float(item['score']) < floor - 1e-8 for item in detections):
        raise ValueError('Detections contain scores below ap_min_score')
    result = evaluate_coco(truth, detections, operating_threshold=float(operating_threshold))
    summary = {key: result[key] for key in AP_METRICS + OPERATING_METRICS}
    summary.update(operating_threshold=float(operating_threshold), n_predictions=len(detections),
                   n_images=result['n_images'], n_gt=result['n_gt'],
                   protocol={key: result['protocol'][key] for key in ('evaluator', 'maxDets', 'iou_thresholds',
                                                                      'dataset_fingerprint', 'gt_annotations_fingerprint')})
    summary['protocol'].update(score_config)
    return summary


def rescore_saved(v3_run_dir, data_dir, split, modes=V3_MODES):
    """Re-score every available saved V3 mode of ``split`` and record its provenance checks."""
    ds = CystDataset(data_dir, split)
    truth = ds.to_coco()
    gt_fingerprint = _prepare(truth, [])[2]['gt_annotations_fingerprint']
    disk = checkpoint_hashes_on_disk(v3_run_dir)
    results = {}
    for mode in modes:
        loaded = load_saved(v3_run_dir, split, mode, disk)
        if loaded is None:
            results[mode] = {'available': False, 'expected_files': [str(p) for p in saved_paths(v3_run_dir, split, mode)]}
            continue
        predictions, metrics, provenance = loaded
        provenance['dataset_fingerprint_match'] = provenance['dataset_fingerprint'] == ds.fingerprint
        provenance['gt_annotations_match'] = provenance['gt_annotations_fingerprint'] == gt_fingerprint
        entry = {'available': True, 'provenance': provenance,
                 'saved': {key: metrics.get(key) for key in AP_METRICS + OPERATING_METRICS}}
        if provenance['gt_annotations_match']:
            entry['rescored'] = evaluate_detections(truth, predictions, score_config_from(metrics),
                                                    provenance['operating_threshold'])
        results[mode] = entry
    return results


def rows_from_saved(ds, refined, verified, split):
    """Fixed-pool rows from V3's saved ``refined`` and ``refined_verified`` predictions (same candidates)."""
    known = {int(record['image_id']) for record in ds.records}
    grouped = {name: defaultdict(list) for name in ('refined', 'verified')}
    for name, items in (('refined', refined), ('verified', verified)):
        for item in items:
            if int(item['image_id']) not in known:
                raise ValueError(f"Saved V3 prediction for unknown image_id {item['image_id']}")
            grouped[name][int(item['image_id'])].append(item)
    rows, summary = [], []
    for index, record in enumerate(ds.records):
        image_id = int(record['image_id'])
        items, scored = grouped['refined'].get(image_id, []), grouped['verified'].get(image_id, [])
        if [item['candidate_id'] for item in items] != [item['candidate_id'] for item in scored]:
            raise ValueError(f'image {image_id}: refined and refined_verified differ in candidate identity or order')
        _, gt = ds.read_raw(index)
        gt = np.asarray(gt, dtype=bool)
        gt_areas = gt.sum(axis=(1, 2), dtype=np.int64)
        for item, verified_item in zip(items, scored):
            if item['segmentation'] != verified_item['segmentation'] or item['base_score'] != verified_item['base_score']:
                raise ValueError(f"{item['candidate_id']}: verification changed mask geometry or base score")
            if float(item['score']) != float(item['base_score']):
                raise ValueError(f"{item['candidate_id']}: the refined mode must carry the unmodified base score")
            row = build_row(split, 'full', None, record, item['candidate_id'], item['base_score'], item['center'],
                            item['rays'], item['coarse_segmentation'], item['segmentation'], item['refinement_box'],
                            item['refinement_fallback'], gt, gt_areas)
            row['v3_quality_refined'] = float(verified_item['quality_score'])
            row['v3_score_refined_verified'] = float(verified_item['score'])
            rows.append(row)
        summary.append({'image_id': image_id, 'file_name': record['file_name'], 'n_gt': int(len(gt)),
                        'n_candidates': len(items), 'n_fallback': sum(bool(i['refinement_fallback']) for i in items)})
    return rows, summary


def _frozen_thresholds(v3_run_dir):
    path = Path(v3_run_dir) / 'frozen_protocol.json'
    if not path.is_file():
        return None
    selected = json.loads(path.read_text(encoding='utf-8')).get('selected', {})
    return {row: selected.get(mode, {}).get('operating_threshold') for row, (mode, _) in AB_ROWS.items()}


def run_fixed_split(data_dir, split, v3_run_dir, out_root, source='auto', device='cuda'):
    """Freeze one fixed candidate pool under ``<out_root>/fixed_v3/<split>``; skip when already complete."""
    if split not in FIXED_SPLITS:
        raise ValueError(f'split must be one of {FIXED_SPLITS}')
    ds = CystDataset(data_dir, split)
    cache_dir = Path(out_root) / 'fixed_v3' / split
    saved = {mode: load_saved(v3_run_dir, split, mode) for mode in REQUIRED_MODES}
    if source == 'auto':
        source = 'saved' if all(saved.values()) else 'reinference'
    if source == 'saved':
        missing = [mode for mode, value in saved.items() if value is None]
        if missing:
            raise FileNotFoundError(f'{split}: saved V3 predictions missing for {missing} in {v3_run_dir}')
        for mode, (_, _, provenance) in saved.items():
            if provenance['predictions_sha256_ok'] is False:
                raise ValueError(f'{split}/{mode}: predictions file does not match the SHA256 recorded in its V3 metrics')
            if provenance['dataset_fingerprint'] != ds.fingerprint:
                raise ValueError(f'{split}/{mode}: V3 predictions belong to a different dataset (fingerprint mismatch); '
                                 'the local data are not byte-identical to the V3 run')
        expected = {'split': split, 'dataset_fingerprint': ds.fingerprint, 'source': 'v3_saved_predictions',
                    'v3_predictions_sha256': {mode: value[2]['predictions_sha256'] for mode, value in saved.items()}}
        if cache_is_complete(cache_dir, expected):
            print(f'{split}: fixed V3 candidate pool complete, skipping')
            return cache_dir
        rows, summary = rows_from_saved(ds, saved['refined'][0], saved['refined_verified'][0], split)
        dependencies = {**expected, 'score_config': score_config_from(saved['refined'][1]),
                        'v3_operating_thresholds': {row: saved[mode][2]['operating_threshold']
                                                    for row, (mode, _) in AB_ROWS.items()},
                        'v3_checkpoint_hashes': saved['refined'][2]['checkpoint_hashes_recorded']}
    elif source == 'reinference':
        from cyststar_v3.engine import load_experiment
        base, system, base_cfg, cfg, meta = load_experiment(Path(v3_run_dir) / 'base' / 'base_best.pt', v3_run_dir,
                                                            device=device, require_quality=True)
        expected = {'split': split, 'dataset_fingerprint': ds.fingerprint, 'source': 'v3_reinference',
                    'v3_checkpoint_hashes': meta['checkpoint_hashes']}
        if cache_is_complete(cache_dir, expected):
            print(f'{split}: fixed V3 candidate pool complete, skipping')
            return cache_dir
        rows, summary = candidate_rows(base, system, ds, base_cfg, cfg, split=split, fold='full', seed=None, quality=True)
        dependencies = {**expected, 'score_config': {'ap_min_score': 0., 'candidate_max_dets': int(base_cfg['candidate_max_dets']),
                                                     'mask_threshold': float(cfg['mask_threshold'])},
                        'v3_operating_thresholds': _frozen_thresholds(v3_run_dir),
                        'base_config': _semantic(base_cfg), 'v3_config': _semantic(cfg)}
    else:
        raise ValueError("source must be 'auto', 'saved' or 'reinference'")
    dependencies.update(kind='fixed_v3', fold='full', v3_run_dir=str(Path(v3_run_dir).resolve()),
                        source_hashes_v2_v3=v2_v3_source_hashes(), source_hashes_v4=v4_source_hashes(),
                        versions=runtime_versions())
    # Test statistics are reported only at the single final evaluation (protocol rule 1, section 5).
    extra = None if split == 'test' else {'negative_report': negative_score_report(rows),
                                          'v3_protocol_negative_report': v3_protocol_negative_report(rows)}
    manifest = write_cache(cache_dir, rows, summary, dependencies, extra=extra)
    print(f'{split}: fixed pool of {len(rows)} candidates from {len(summary)} images ({source}) -> {manifest}')
    return cache_dir


def reproduce_from_cache(cache_dir, data_dir, thresholds=None):
    """Rows A (refined + base score) and B (+ V3 refined quality head) scored from a fixed pool."""
    manifest, rows = load_cache(cache_dir)
    deps = manifest['dependencies']
    ds = CystDataset(data_dir, deps['split'])
    if ds.fingerprint != deps['dataset_fingerprint']:
        raise ValueError('Dataset changed since the fixed candidate pool was written')
    truth = ds.to_coco()
    recorded = deps.get('v3_operating_thresholds') or {}
    results = {}
    for row_name, (mode, score_key) in AB_ROWS.items():
        if not rows or any(score_key not in row for row in rows):
            continue
        if thresholds and row_name in thresholds:
            threshold, origin = thresholds[row_name], 'argument'
        elif recorded.get(row_name) is not None:
            threshold, origin = recorded[row_name], 'v3_selected_on_valid'
        else:
            threshold, origin = .5, 'default_0.5_not_v3'
        detections = [{'image_id': row['image_id'], 'category_id': 1, 'segmentation': row['refined_rle'],
                       'score': float(row[score_key])} for row in rows]
        summary = evaluate_detections(truth, detections, deps['score_config'], threshold)
        summary.update(threshold_source=origin, v3_mode=mode, cache=str(Path(cache_dir).resolve()))
        results[row_name] = summary
    return results


def _close(value, reference, tolerance):
    if value is None or reference is None:
        return value is None and reference is None
    return abs(float(value) - float(reference)) <= tolerance


def check_reproduction(rescored, from_cache=None, expected_test=V3_TABLE_TEST, errors=None):
    """Every check as a row; ``passed`` only if all hold and test rows A/B met a reference."""
    checks = []

    def add(split, subject, kind, metric, value, reference, tolerance):
        checks.append({'split': split, 'subject': subject, 'kind': kind, 'metric': metric, 'value': value,
                       'reference': reference, 'tolerance': tolerance, 'ok': _close(value, reference, tolerance)})

    for split, modes in rescored.items():
        for mode, entry in modes.items():
            subject = f'V3 saved {mode}'
            if not entry.get('available'):
                checks.append({'split': split, 'subject': subject, 'kind': 'availability', 'metric': 'files',
                               'ok': mode not in REQUIRED_MODES, 'detail': entry.get('expected_files')})
                continue
            provenance = entry['provenance']
            for metric in ('predictions_sha256_ok', 'dataset_fingerprint_match', 'gt_annotations_match'):
                checks.append({'split': split, 'subject': subject, 'kind': 'provenance', 'metric': metric,
                               'value': provenance.get(metric), 'ok': provenance.get(metric) is not False})
            matches = provenance.get('checkpoint_hashes_match_disk') or {}
            checks.append({'split': split, 'subject': subject, 'kind': 'provenance', 'metric': 'checkpoint_hashes',
                           'value': matches, 'ok': all(value is not False for value in matches.values())})
            if 'rescored' not in entry:
                continue
            for metric in AP_METRICS + OPERATING_METRICS:
                add(split, subject, 'evaluator_exact', metric, entry['rescored'][metric], entry['saved'].get(metric),
                    EXACT_TOLERANCE)
            if split == 'test' and expected_test and mode in expected_test:
                for metric, reference in expected_test[mode].items():
                    add(split, subject, 'protocol_table', metric, entry['rescored'][metric], reference, TABLE_TOLERANCE)
    for split, rows in (from_cache or {}).items():
        for row_name, summary in rows.items():
            mode = AB_ROWS[row_name][0]
            entry = rescored.get(split, {}).get(mode, {})
            if 'rescored' in entry:
                for metric in AP_METRICS + OPERATING_METRICS:
                    add(split, f'fixed pool {row_name}', 'cache_vs_v3_saved', metric, summary[metric],
                        entry['rescored'][metric], EXACT_TOLERANCE)
            elif split == 'test' and expected_test and mode in expected_test:
                for metric, reference in expected_test[mode].items():
                    add(split, f'fixed pool {row_name}', 'cache_vs_table', metric, summary[metric], reference, TABLE_TOLERANCE)
            else:
                checks.append({'split': split, 'subject': f'fixed pool {row_name}', 'kind': 'unreferenced',
                               'metric': None, 'ok': True, 'detail': 'no V3 reference for this split'})
    for message in errors or ():
        checks.append({'split': None, 'subject': 'fixed pool', 'kind': 'error', 'metric': None, 'ok': False,
                       'detail': message})
    if expected_test:
        for row_name, (mode, _) in AB_ROWS.items():
            referenced = any(check['split'] == 'test' and check['kind'] in ('protocol_table', 'cache_vs_table')
                             and check['subject'] in (f'V3 saved {mode}', f'fixed pool {row_name}') for check in checks)
            checks.append({'split': 'test', 'subject': row_name, 'kind': 'coverage', 'metric': 'table_reference',
                           'ok': referenced, 'detail': 'test row must be checked against the protocol table'})
    failed = [check for check in checks if not check['ok']]
    return {'passed': not failed, 'n_checks': len(checks), 'n_failed': len(failed), 'failed': failed, 'checks': checks}


def format_failures(report):
    lines = [f"{report['n_failed']} of {report['n_checks']} reproduction checks failed:"]
    for check in report['failed']:
        lines.append(f"  [{check['split']}] {check['subject']} {check['kind']} {check['metric']}: "
                     f"value={check.get('value')} reference={check.get('reference')} {check.get('detail', '')}")
    return '\n'.join(lines)


def run_reference(data_dir, v3_run_dir, out_root, report_path=None, source='auto', device='cuda',
                  expected_test=V3_TABLE_TEST):
    """Step 0 + Step 2 fixed pools: rescore saved V3 predictions, freeze pools, reproduce A/B, gate."""
    rescored = {split: rescore_saved(v3_run_dir, data_dir, split) for split in FIXED_SPLITS}
    caches, from_cache, errors = {}, {}, []
    for split in FIXED_SPLITS:
        try:
            caches[split] = run_fixed_split(data_dir, split, v3_run_dir, out_root, source=source, device=device)
            from_cache[split] = reproduce_from_cache(caches[split], data_dir)
        except (FileNotFoundError, ValueError) as error:
            errors.append(f'{split}: {error}')
    report = check_reproduction(rescored, from_cache, expected_test, errors)
    report.update(v3_run_dir=str(Path(v3_run_dir).resolve()), source=source, rescored=rescored, from_cache=from_cache,
                  fixed_pools={split: str(path) for split, path in caches.items()}, versions=runtime_versions())
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(_plain(report), indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                                     encoding='utf-8')
    if not report['passed']:
        raise ReproductionMismatch(format_failures(report))
    return report


def summary_table(report):
    """Flat rows (split, subject, metric, value, reference, kind, ok) for display."""
    return [{key: check.get(key) for key in ('split', 'subject', 'kind', 'metric', 'value', 'reference', 'ok')}
            for check in report['checks'] if check['kind'] in ('protocol_table', 'cache_vs_table', 'cache_vs_v3_saved',
                                                               'evaluator_exact') and check['metric'] in AP_METRICS]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Reproduce V3 rows A/B and freeze the fixed valid/test candidate pools.')
    parser.add_argument('--data', required=True)
    parser.add_argument('--v3-run', required=True, help='V3 run directory (base/, refiner_*_best.pt, validation/, test/)')
    parser.add_argument('--out', required=True, help='V4 run root; pools go to <out>/fixed_v3/<split>')
    parser.add_argument('--report', default=None, help='default: <out>/reproduce_v3.json')
    parser.add_argument('--source', choices=('auto', 'saved', 'reinference'), default='auto')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    report_path = args.report or str(Path(args.out) / 'reproduce_v3.json')
    report = run_reference(args.data, args.v3_run, args.out, report_path, source=args.source, device=args.device)
    print(f"reproduction passed: {report['n_checks']} checks -> {report_path}")
    return report


if __name__ == '__main__':
    main()
