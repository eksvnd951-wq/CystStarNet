"""OOF orchestration on synthetic data with a download-free tiny detector (CPU smoke + failure paths)."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import warnings

import torch

from cyststar_v2.data import CystDataset
from cyststar_v3.engine import atomic_save
from cyststar_v4.groups import build_folds, records_from_dataset, write_folds
from cyststar_v4 import oof
from cyststar_v4.subset import SubsetDataset
from tests_v4.synthetic import (SYNTHETIC_SPLITS, TINY_BASE_CFG, TINY_V3_CFG, session_names, tiny_model,
                                write_synthetic_dataset)


class StageStatusTests(unittest.TestCase):
    def test_fresh_resume_complete_and_overrun(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'base_last.pt'
            self.assertEqual(oof.stage_status(path, 3), 'fresh')
            atomic_save({'epoch': 2}, path)
            self.assertEqual(oof.stage_status(path, 3), 'resume')
            atomic_save({'epoch': 3}, path)
            self.assertEqual(oof.stage_status(path, 3), 'complete')
            with self.assertRaises(ValueError):
                oof.stage_status(path, 2)


def _row(image_id, index, score, coarse, refined, fold=0):
    return {'fold': fold, 'image_id': image_id, 'candidate_id': f'{image_id}:{index}', 'base_score': score,
            'gt_iou_coarse': coarse, 'gt_iou_refined': refined}


class NegativeReportTests(unittest.TestCase):
    def test_counts_by_geometry_and_threshold(self):
        rows = [_row(1, 0, .95, .0, .05), _row(1, 1, .85, .6, .7), _row(2, 0, .55, .3, .05, fold=1),
                _row(2, 1, .2, .0, .0, fold=1)]
        report = oof.negative_score_report(rows)
        self.assertEqual(report['coarse']['n_negative'], 2)
        self.assertEqual(report['refined']['n_negative'], 3)
        self.assertEqual(report['coarse']['n_ambiguous'], 1)
        self.assertEqual(report['refined']['negatives_score_ge_0.9'], 1)
        self.assertEqual(report['refined']['negatives_score_ge_0.5'], 2)
        self.assertEqual(report['coarse']['positives_score_ge_0.8'], 1)
        self.assertEqual(report['rows_per_fold'], {'0': 2, '1': 2})

    def test_v3_selection_replay_matches_select_quality_rule(self):
        # One image, cap 4: positives (either geometry >= .5) capped at cap//2 = 2, then informative
        # non-positives in NMS order fill the rest; both-ambiguous candidates are never selected.
        rows = [_row(7, 0, .99, .9, .9),      # positive
                _row(7, 1, .97, .0, .0),      # negative
                _row(7, 2, .95, .3, .3),      # ambiguous in both -> uninformative
                _row(7, 3, .93, .05, .8),     # positive (refined) but coarse negative
                _row(7, 4, .91, .7, .7),      # positive, beyond cap//2
                _row(7, 5, .89, .2, .02),     # negative only for refined
                _row(7, 6, .87, .0, .0)]      # negative, beyond the budget
        report = oof.v3_protocol_negative_report(list(reversed(rows)), cap=4)
        # kept: positives 0,3 ; negatives 1,5 (budget 4 - 2)
        self.assertEqual(report['n_records'], 4)
        self.assertEqual(report['coarse']['n_negative'], 2)          # rows 1 and 3
        self.assertEqual(report['refined']['n_negative'], 2)         # rows 1 and 5
        self.assertEqual(report['refined']['negatives_score_ge_0.9'], 1)
        self.assertEqual(report['coarse']['negatives_score_ge_0.9'], 2)

    def test_v3_training_report_and_documented_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                missing = oof.v3_training_negative_report(root / 'empty')
            self.assertFalse(missing['available'])
            self.assertEqual(missing['documented']['n_negative'], 10997)
            self.assertTrue(any('not found' in str(w.message) for w in caught))
            (root / 'run' / 'cache_quality').mkdir(parents=True)
            records = [{'base_score': .95, 'label_coarse': 0, 'label_refined': 0},
                       {'base_score': .85, 'label_coarse': 1, 'label_refined': 0},
                       {'base_score': .3, 'label_coarse': -1, 'label_refined': 0}]
            (root / 'run' / 'cache_quality' / 'manifest.json').write_text(json.dumps(
                {'records': records, 'dependencies': {'cache_config': {'train_candidates_per_image': 64}}}), encoding='utf-8')
            report = oof.v3_training_negative_report(root / 'run')
            self.assertTrue(report['available'])
            self.assertEqual((report['coarse']['n_negative'], report['refined']['n_negative']), (1, 3))
            self.assertEqual(report['refined']['negatives_score_ge_0.8'], 2)
            self.assertEqual(report['cap_per_image'], 64)

    def test_rank_hardness_is_independent_of_score_scale(self):
        pairs = [(.9, 1), (.8, 0), (.7, 1), (.6, 1), (.5, 0), (.4, 0), (.3, -1)]
        report = oof.rank_hardness(pairs, n_images=2)
        # positives .9/.7/.6 beat negatives .8/.5/.4 in 3 + 2 + 2 of 9 pairs
        self.assertAlmostEqual(report['auc_base_score'], 7 / 9)
        self.assertAlmostEqual(report['positive_quantiles']['p50'], .7)
        self.assertAlmostEqual(report['positive_quantiles']['p25'], .65)
        self.assertEqual((report['n_positive'], report['n_negative']), (3, 3))
        self.assertEqual(report['negatives_per_image_ge_positive_p50'], .5)   # only .8 of 2 images
        self.assertEqual(report['negatives_per_image_ge_0.5'], 1.)
        self.assertAlmostEqual(report['positive_share_ge_0.8'], 1 / 3)
        squashed = oof.rank_hardness([(score / 2, label) for score, label in pairs], n_images=2)
        for key in ('auc_base_score', 'negatives_per_image_ge_positive_p25', 'negatives_per_image_ge_positive_p50'):
            self.assertAlmostEqual(report[key], squashed[key])
        self.assertEqual(oof._auc([.5], [.5]), .5)
        self.assertIsNone(oof.rank_hardness([(.4, 0)], n_images=1)['auc_base_score'])

    def test_step2_rank_report_pools(self):
        rows = [_row(7, 0, .99, .9, .9), _row(7, 1, .97, .0, .0), _row(7, 2, .95, .3, .3), _row(7, 3, .93, .05, .8),
                _row(7, 4, .91, .7, .7), _row(7, 5, .89, .2, .02), _row(7, 6, .87, .0, .0)]
        report = oof.step2_rank_report(rows, rows, None, cap=4)
        self.assertIsNone(report['v3_training_cache'])
        selected = report['oof']['v3_protocol']['refined']
        self.assertEqual((selected['n_positive'], selected['n_negative'], selected['n_images']), (2, 2, 1))
        full = report['fixed_v3_valid']['all_candidates']['refined']
        self.assertEqual((full['n_positive'], full['n_negative']), (3, 3))
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'cache_quality').mkdir()
            records = [{'image_id': 1, 'base_score': .9, 'label_coarse': 1, 'label_refined': 1},
                       {'image_id': 1, 'base_score': .2, 'label_coarse': 0, 'label_refined': 0},
                       {'image_id': 2, 'base_score': .6, 'label_coarse': 0, 'label_refined': -1}]
            (run / 'cache_quality' / 'manifest.json').write_text(json.dumps({'records': records}), encoding='utf-8')
            cache = oof.step2_rank_report(rows, rows, run, cap=4)['v3_training_cache']
            self.assertEqual((cache['coarse']['n_images'], cache['coarse']['n_negative']), (2, 2))
            self.assertEqual(cache['refined']['auc_base_score'], 1.)


class EnvironmentTests(unittest.TestCase):
    def test_first_call_records_later_calls_report_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'environment.json'
            self.assertEqual(oof.check_environment(path)['changed'], {})
            self.assertEqual(oof.check_environment(path)['changed'], {})
            recorded = json.loads(path.read_text(encoding='utf-8'))
            path.write_text(json.dumps({**recorded, 'torch': '0.0.0'}), encoding='utf-8')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                changed = oof.check_environment(path)['changed']
            self.assertEqual(changed['torch'][0], '0.0.0')
            self.assertTrue(any('cannot resume' in str(w.message) for w in caught))


class CliTests(unittest.TestCase):
    def test_arguments_reach_run_fold(self):
        with tempfile.TemporaryDirectory() as directory:
            folds = build_folds([{'file_name': name, 'n_objects': 2} for name in session_names(sessions=3)], n_folds=3)
            path = write_folds(folds, Path(directory) / 'folds.json')
            with patch('cyststar_v4.oof.run_fold', return_value=Path(directory)) as run_fold:
                oof.main(['--data', 'D', '--folds', str(path), '--out', 'O', '--seed', '7', '--device', 'cpu',
                          '--base-epochs', '3', '--refiner-epochs', '2', '--repair-interrupted'])
                self.assertEqual(run_fold.call_count, 3)
                self.assertEqual([c.args[2] for c in run_fold.call_args_list], [0, 1, 2])
                for call in run_fold.call_args_list:
                    self.assertEqual(call.kwargs, {'seed': 7, 'device': 'cpu', 'base_overrides': {'base_epochs': 3},
                                                   'v3_overrides': {'refiner_epochs': 2}, 'repair': True})
                run_fold.reset_mock()
                oof.main(['--data', 'D', '--folds', str(path), '--out', 'O', '--fold', '1'])
                self.assertEqual(run_fold.call_count, 1)
                self.assertEqual(run_fold.call_args.args[2], 1)
                self.assertFalse(run_fold.call_args.kwargs['repair'])


class OofSmokeTests(unittest.TestCase):
    """Real fit_base/fit_refiners/collect/refine on 96x96 synthetic images, one epoch each."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.data = cls.root / 'data'
        cls.train_names = session_names(sessions=3, per_session=2)
        write_synthetic_dataset(cls.data, {'train': cls.train_names, **SYNTHETIC_SPLITS}, size=96)
        train = CystDataset(cls.data, 'train')
        cls.folds = build_folds(records_from_dataset(train), n_folds=3, dataset_fingerprint=train.fingerprint)
        cls.out = cls.root / 'oof'
        cls.fold_dir = cls.out / 'seed1' / 'fold0'
        with tiny_model():
            cls.cache_dir = oof.run_fold(cls.data, cls.folds, 0, cls.out, seed=1, device='cpu',
                                         base_overrides=TINY_BASE_CFG, v3_overrides=TINY_V3_CFG)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def fold_inputs(self, epochs=1):
        base_cfg, v3_cfg = oof.resolve_configs(1, 'cpu', {**TINY_BASE_CFG, 'base_epochs': epochs}, TINY_V3_CFG)
        train_subset, held_subset, valid = oof.fold_datasets(self.data, self.folds, 0, base_cfg)
        return base_cfg, v3_cfg, train_subset, held_subset, valid

    def copy_fold(self, name):
        target = self.root / name
        shutil.copytree(self.fold_dir, target)
        return target

    def test_cache_rows_cover_held_out_images_only(self):
        manifest, rows = oof.load_cache(self.cache_dir)
        held = {row['file_name'] for row in self.folds['images'] if row['fold'] == 0}
        self.assertEqual({r['file_name'] for r in manifest['per_image']}, held)
        self.assertTrue(rows, 'the tiny detector produced no candidates')
        self.assertTrue(all(r['file_name'] in held for r in rows))
        self.assertTrue(all(set(oof.ROW_KEYS) <= set(r) for r in rows))
        self.assertTrue(all(r['fold'] == 0 and r['split'] == 'train' and r['seed'] == 1 for r in rows))
        self.assertTrue(all(0 <= r['gt_iou_refined'] <= 1 and 0 <= r['iou_coarse_refined'] <= 1 for r in rows))
        deps = manifest['dependencies']
        self.assertFalse(set(deps['train_file_names']) & set(deps['held_out_file_names']))
        self.assertEqual(set(deps['train_file_names']) | set(deps['held_out_file_names']), set(self.train_names))
        self.assertEqual(deps['leak_checks'], {'base_and_refiner_metadata': True, 'refiner_patch_cache_records': True})
        self.assertIn('negative_report', manifest)
        self.assertIn('v3_protocol_negative_report', manifest)
        self.assertEqual(deps['base_config']['base_epochs'], 1)
        self.assertTrue(all('/' in key and '\\' not in key for key in deps['source_hashes_v2_v3']))

    def test_fold_detector_declares_training_subset_only(self):
        checkpoint = torch.load(self.fold_dir / 'base' / 'base_best.pt', map_location='cpu', weights_only=True)
        manifest, _ = oof.load_cache(self.cache_dir)
        self.assertEqual(checkpoint['metadata']['data_fingerprints']['train'],
                         manifest['dependencies']['train_subset_fingerprint'])
        self.assertEqual(checkpoint['metadata']['data_sizes']['train'], len(manifest['dependencies']['train_file_names']))
        self.assertEqual((checkpoint['config']['base_epochs'], checkpoint['config']['seed']), (1, 1))

    def test_fold_refiners_and_patch_cache_declare_training_subset_only(self):
        manifest, _ = oof.load_cache(self.cache_dir)
        deps = manifest['dependencies']
        for mode in ('plain', 'prior'):
            head = torch.load(self.fold_dir / f'refiner_{mode}_best.pt', map_location='cpu', weights_only=True)
            self.assertEqual(head['metadata']['data_fingerprints']['train'], deps['train_subset_fingerprint'])
            self.assertEqual(head['metadata']['cache_metadata']['dependencies']['data_fingerprint'],
                             deps['train_subset_fingerprint'])
        cache = json.loads((self.fold_dir / 'cache_refiner' / 'manifest.json').read_text(encoding='utf-8'))
        names = {record['file_name'] for record in cache['records']}
        self.assertTrue(names)
        self.assertLessEqual(names, set(deps['train_file_names']))
        self.assertFalse(names & set(deps['held_out_file_names']))

    def test_second_call_skips_training_and_generation(self):
        with patch('cyststar_v2.engine.fit_base') as fit_base, patch('cyststar_v3.engine.fit_refiners') as fit_refiners, \
             patch('cyststar_v4.oof.candidate_rows') as generate:
            cache_dir = oof.run_fold(self.data, self.folds, 0, self.out, seed=1, device='cpu',
                                     base_overrides=TINY_BASE_CFG, v3_overrides=TINY_V3_CFG)
        self.assertEqual(cache_dir, self.cache_dir)
        fit_base.assert_not_called()
        fit_refiners.assert_not_called()
        generate.assert_not_called()

    def test_tampered_rows_or_changed_folds_are_refused(self):
        rows_path = self.cache_dir / oof.CANDIDATES_FILE
        original = rows_path.read_bytes()
        try:
            rows_path.write_bytes(original + b'{"extra": true}\n')
            with self.assertRaisesRegex(ValueError, 'corrupted'):
                oof.load_cache(self.cache_dir)
        finally:
            rows_path.write_bytes(original)
        other = json.loads(json.dumps(self.folds))
        other['session_gap_seconds'] = 60.
        self.assertFalse(oof.cache_is_complete(self.cache_dir, {'folds_fingerprint': oof.folds_fingerprint(other)}))
        self.assertTrue(oof.cache_is_complete(self.cache_dir, {'folds_fingerprint': oof.folds_fingerprint(self.folds)}))

    def test_cache_written_on_another_os_is_not_stale(self):
        """V3 source keys carry the OS separator; a Colab (POSIX) cache must load on Windows and back."""
        target = self.root / 'os_copy'
        shutil.copytree(self.cache_dir, target)
        manifest = json.loads((target / oof.MANIFEST_FILE).read_text(encoding='utf-8'))
        manifest['dependencies']['source_hashes_v2_v3'] = {key.replace('/', '\\'): value for key, value in
                                                          manifest['dependencies']['source_hashes_v2_v3'].items()}
        (target / oof.MANIFEST_FILE).write_text(json.dumps(manifest), encoding='utf-8')
        oof.load_cache(target)
        manifest['dependencies']['source_hashes_v2_v3']['cyststar_v3\\engine.py'] = 'different'
        (target / oof.MANIFEST_FILE).write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Stale OOF cache'):
            oof.load_cache(target)
        manifest['rows_file'] = None
        (target / oof.MANIFEST_FILE).write_text(json.dumps(manifest), encoding='utf-8')
        self.assertFalse(oof.cache_is_complete(target))

    def test_leak_assertion_catches_wrong_artefacts(self):
        base_cfg, _, train_subset, held_subset, _ = self.fold_inputs()
        good = {'data_fingerprints': {'train': train_subset.fingerprint}}
        cache = {'dependencies': {'data_fingerprint': train_subset.fingerprint},
                 'records': [{'file_name': name} for name in train_subset.file_names]}
        oof.assert_no_leak(train_subset, held_subset, good, [good], cache)
        with self.assertRaisesRegex(AssertionError, 'Base checkpoint was not trained'):
            oof.assert_no_leak(train_subset, held_subset, {'data_fingerprints': {'train': 'full-train'}})
        with self.assertRaisesRegex(AssertionError, 'Refiner checkpoint was not trained'):
            oof.assert_no_leak(train_subset, held_subset, good, [{'data_fingerprints': {'train': 'full-train'}}])
        with self.assertRaisesRegex(AssertionError, 'patch cache of another image set'):
            oof.assert_no_leak(train_subset, held_subset, good,
                               [{**good, 'cache_metadata': {'dependencies': {'data_fingerprint': 'other'}}}])
        leaky_cache = {**cache, 'records': cache['records'] + [{'file_name': held_subset.file_names[0]}]}
        with self.assertRaisesRegex(AssertionError, 'held-out images'):
            oof.assert_no_leak(train_subset, held_subset, good, [good], leaky_cache)
        parent = CystDataset(self.data, 'train', training=True, cfg=base_cfg)
        leaky = SubsetDataset(parent, self.train_names)
        with self.assertRaisesRegex(AssertionError, 'Leak'):
            oof.assert_no_leak(leaky, held_subset, {'data_fingerprints': {'train': leaky.fingerprint}})

    def test_stage_status_marks_fold_training_complete(self):
        self.assertEqual(oof.stage_status(self.fold_dir / 'base' / 'base_last.pt', 1), 'complete')
        self.assertEqual(oof.stage_status(self.fold_dir / 'refiner_last.pt', 1), 'complete')

    def test_interrupted_base_run_resumes_same_schedule_then_trains_refiners(self):
        """A crash after a completed base epoch resumes; schedule changes are refused, never retrained."""
        from cyststar_v2 import engine as v2_engine
        real_history, real_fit_base = v2_engine._history, v2_engine.fit_base
        run_dir = self.root / 'resume_run'
        base_cfg, v3_cfg, train_subset, _, valid = self.fold_inputs(epochs=2)

        def interrupt(history, directory, stage, live):
            real_history(history, directory, stage, live)
            if stage == 'base' and len(history) == 1:
                raise RuntimeError('simulated interruption after epoch 1')

        with tiny_model(), patch('cyststar_v2.engine._history', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        self.assertEqual(oof.stage_status(run_dir / 'base' / 'base_last.pt', 2), 'resume')
        self.assertFalse((run_dir / 'refiner_last.pt').exists())
        seen = []

        def spy(cfg, train_ds, valid_ds):
            seen.append(dict(cfg))
            return real_fit_base(cfg, train_ds, valid_ds)

        with tiny_model(), patch('cyststar_v2.engine.fit_base', side_effect=spy):
            base_path = oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]['base_resume_path'], str(run_dir / 'base' / 'base_last.pt'))
        self.assertEqual(oof.stage_status(run_dir / 'base' / 'base_last.pt', 2), 'complete')
        self.assertEqual(oof.stage_status(run_dir / 'refiner_last.pt', 1), 'complete')
        self.assertTrue(base_path.exists())
        # Shorter schedule: refused by stage_status before any engine call.
        with patch('cyststar_v2.engine.fit_base') as fit_base, patch('cyststar_v3.engine.fit_refiners') as fit_refiners:
            with self.assertRaisesRegex(ValueError, 'beyond the configured'):
                oof.train_fold_models(train_subset, valid, run_dir, {**base_cfg, 'base_epochs': 1}, v3_cfg)
        fit_base.assert_not_called()
        # Longer schedule: stage_status says 'resume' and the V2 engine itself refuses the changed schedule.
        with tiny_model(), patch('cyststar_v3.engine.fit_refiners') as fit_refiners:
            with self.assertRaisesRegex(ValueError, 'Resume schedule mismatch'):
                oof.train_fold_models(train_subset, valid, run_dir, {**base_cfg, 'base_epochs': 3}, v3_cfg)
        fit_refiners.assert_not_called()

    def test_base_kill_between_best_and_last_is_promoted_then_resumed(self):
        """Kill window inside fit_base: base_best.pt (epoch 2) written, base_last.pt still epoch 1."""
        from cyststar_v2 import engine as v2_engine
        real_history = v2_engine._history
        run_dir = self.root / 'repair_base'
        base_cfg, v3_cfg, train_subset, _, valid = self.fold_inputs(epochs=3)
        snapshots = {}

        def capture(history, directory, stage, live):
            real_history(history, directory, stage, live)
            snapshots[len(history)] = torch.load(Path(directory) / 'base_last.pt', map_location='cpu', weights_only=True)
            if len(history) == 2:
                raise RuntimeError('simulated kill after epoch 2')

        with tiny_model(), patch('cyststar_v2.engine._history', side_effect=capture):
            with self.assertRaisesRegex(RuntimeError, 'simulated kill'):
                oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        improved = dict(snapshots[2], best_epoch=2, best_ap50=float(snapshots[2]['history'][-1]['base_mask_AP50']))
        atomic_save(snapshots[1], run_dir / 'base' / 'base_last.pt')
        atomic_save(improved, run_dir / 'base' / 'base_best.pt')
        with patch('cyststar_v2.engine.fit_base') as fit_base:
            with self.assertRaisesRegex(RuntimeError, 'repair=True'):
                oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        fit_base.assert_not_called()
        with tiny_model():
            oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg, repair=True)
        last = torch.load(run_dir / 'base' / 'base_last.pt', map_location='cpu', weights_only=True)
        self.assertEqual((int(last['epoch']), len(last['history'])), (3, 3))
        self.assertEqual(oof.stage_status(run_dir / 'refiner_last.pt', 1), 'complete')

    def test_refiner_kill_mid_epoch_restarts_stage_and_keeps_evidence(self):
        from cyststar_v3 import engine as v3_engine
        real_fit_refiners = v3_engine.fit_refiners
        run_dir = self.copy_fold('repair_refiner')
        head = torch.load(run_dir / 'refiner_prior_best.pt', map_location='cpu', weights_only=True)
        atomic_save({**head, 'epoch': 2}, run_dir / 'refiner_prior_best.pt')   # newer head than refiner_last.pt
        base_cfg, v3_cfg, train_subset, _, valid = self.fold_inputs()
        with patch('cyststar_v3.engine.fit_refiners') as fit_refiners:
            with self.assertRaisesRegex(RuntimeError, 'repair=True'):
                oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        fit_refiners.assert_not_called()
        calls = []

        def spy(base_path, train_ds, valid_ds, cfg):
            calls.append(dict(cfg))
            return real_fit_refiners(base_path, train_ds, valid_ds, cfg)

        with tiny_model(), patch('cyststar_v3.engine.fit_refiners', side_effect=spy):
            oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg, repair=True)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]['refiner_resume_path'])
        evidence = run_dir / '_interrupted' / '000'
        self.assertTrue((evidence / 'reason.txt').exists())
        self.assertTrue((evidence / 'refiner_prior_best.pt').exists())
        self.assertTrue((run_dir / 'cache_refiner' / 'manifest.json').exists())   # completed cache kept
        self.assertEqual(oof.stage_status(run_dir / 'refiner_last.pt', 1), 'complete')

    def test_stale_patch_cache_lock_is_moved_aside_and_rebuilt(self):
        run_dir = self.copy_fold('repair_lock')
        for name in ('refiner_plain_best.pt', 'refiner_prior_best.pt', 'refiner_last.pt'):
            (run_dir / name).unlink()
        (run_dir / 'cache_refiner' / 'manifest.json').unlink()
        (run_dir / 'cache_refiner' / '.build.lock').write_text('12345', encoding='utf-8')
        base_cfg, v3_cfg, train_subset, _, valid = self.fold_inputs()
        with patch('cyststar_v3.engine.fit_refiners') as fit_refiners:
            with self.assertRaisesRegex(RuntimeError, 'stale lock'):
                oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        fit_refiners.assert_not_called()
        with tiny_model():
            oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg, repair=True)
        self.assertTrue((run_dir / 'cache_refiner' / 'manifest.json').exists())
        self.assertFalse((run_dir / 'cache_refiner' / '.build.lock').exists())
        self.assertTrue((run_dir / '_interrupted' / '000' / 'cache_refiner' / '.build.lock').exists())
        self.assertEqual(oof.stage_status(run_dir / 'refiner_last.pt', 1), 'complete')

    def test_refiner_linked_to_other_base_is_refused_or_moved_aside(self):
        run_dir = self.copy_fold('link_copy')
        path = run_dir / 'refiner_last.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        checkpoint['metadata']['base_sha256'] = 'another-base'
        atomic_save(checkpoint, path)
        base_cfg, v3_cfg, train_subset, _, valid = self.fold_inputs()
        with patch('cyststar_v2.engine.fit_base') as fit_base, patch('cyststar_v3.engine.fit_refiners') as fit_refiners:
            with self.assertRaisesRegex(ValueError, 'different base checkpoint'):
                oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg)
        fit_base.assert_not_called()
        fit_refiners.assert_not_called()
        with tiny_model():
            oof.train_fold_models(train_subset, valid, run_dir, base_cfg, v3_cfg, repair=True)
        moved = run_dir / '_interrupted' / '000'
        self.assertTrue((moved / 'refiner_last.pt').exists() and (moved / 'cache_refiner').exists())
        self.assertEqual(oof.stage_status(run_dir / 'refiner_last.pt', 1), 'complete')


if __name__ == '__main__':
    unittest.main()
