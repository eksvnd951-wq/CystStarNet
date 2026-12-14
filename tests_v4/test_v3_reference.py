"""V3 reference reproduction and fixed valid/test pools against a replayed tiny V3 run (CPU)."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

from cyststar_v4 import oof
from cyststar_v4 import v3_reference as ref
from tests_v4.synthetic import SIM_THRESHOLDS, V3_MODES, build_tiny_v3_run, tiny_model

METRICS = ref.AP_METRICS + ref.OPERATING_METRICS


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.data, cls.v3_run = build_tiny_v3_run(cls.root)
        cls.out = cls.root / 'v4'
        cls.pools = {split: ref.run_fixed_split(cls.data, split, cls.v3_run, cls.out, source='saved') for split in ref.FIXED_SPLITS}
        cls.rescored = {split: ref.rescore_saved(cls.v3_run, cls.data, split) for split in ref.FIXED_SPLITS}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def copy_run(self, name):
        target = self.root / name
        shutil.copytree(self.v3_run, target)
        return target

    def test_rescored_saved_metrics_equal_v3_and_provenance_holds(self):
        for split, modes in self.rescored.items():
            self.assertEqual(set(modes), set(V3_MODES))
            for mode, entry in modes.items():
                self.assertTrue(entry['available'])
                provenance = entry['provenance']
                self.assertTrue(provenance['predictions_sha256_ok'], f'{split}/{mode}: JSON round trip changed the digest')
                self.assertTrue(provenance['dataset_fingerprint_match'] and provenance['gt_annotations_match'])
                self.assertTrue(all(provenance['checkpoint_hashes_match_disk'].values()))
                self.assertEqual(entry['rescored']['operating_threshold'], SIM_THRESHOLDS[mode])
                for metric in METRICS:
                    self.assertAlmostEqual(entry['rescored'][metric], entry['saved'][metric], delta=ref.EXACT_TOLERANCE,
                                           msg=f'{split}/{mode}/{metric}')

    def test_fixed_pools_hold_v3_candidates_and_scores(self):
        for split, cache_dir in self.pools.items():
            manifest, rows = oof.load_cache(cache_dir)
            saved, _ = ref.saved_paths(self.v3_run, split, 'refined')
            v3_refined = json.loads(saved.read_text(encoding='utf-8'))
            self.assertEqual([r['candidate_id'] for r in rows], [p['candidate_id'] for p in v3_refined])
            self.assertEqual([r['refined_rle'] for r in rows], [p['segmentation'] for p in v3_refined])
            self.assertEqual([r['coarse_rle'] for r in rows], [p['coarse_segmentation'] for p in v3_refined])
            for row in rows:
                self.assertEqual((row['split'], row['fold'], row['seed']), (split, 'full', None))
                self.assertTrue(set(oof.ROW_KEYS) <= set(row))
                self.assertAlmostEqual(row['v3_score_refined_verified'], row['base_score'] * row['v3_quality_refined'],
                                       places=12)
            deps = manifest['dependencies']
            self.assertEqual(deps['source'], 'v3_saved_predictions')
            self.assertEqual(deps['v3_operating_thresholds'], {'A_refined': SIM_THRESHOLDS['refined'],
                                                               'B_refined_verified': SIM_THRESHOLDS['refined_verified']})
            # Test statistics wait for the single final evaluation; valid carries the Step 2 reports.
            self.assertEqual('negative_report' in manifest, split == 'valid')
            self.assertEqual('v3_protocol_negative_report' in manifest, split == 'valid')

    def test_rows_a_b_from_pool_equal_v3_saved_exactly(self):
        for split, cache_dir in self.pools.items():
            results = ref.reproduce_from_cache(cache_dir, self.data)
            for row_name, (mode, _) in ref.AB_ROWS.items():
                self.assertEqual(results[row_name]['threshold_source'], 'v3_selected_on_valid')
                for metric in METRICS:
                    self.assertAlmostEqual(results[row_name][metric], self.rescored[split][mode]['rescored'][metric],
                                           delta=ref.EXACT_TOLERANCE, msg=f'{split}/{row_name}/{metric}')
                self.assertEqual(results[row_name]['operating_threshold'], SIM_THRESHOLDS[mode])

    def test_reinference_fallback_rebuilds_identical_pools(self):
        run = self.copy_run('run_without_predictions')
        shutil.rmtree(run / 'validation')
        shutil.rmtree(run / 'test')
        out = self.root / 'v4_reinference'
        with tiny_model():
            pools = {split: ref.run_fixed_split(self.data, split, run, out, source='auto', device='cpu')
                     for split in ref.FIXED_SPLITS}
        for split, cache_dir in pools.items():
            manifest, rows = oof.load_cache(cache_dir)
            self.assertEqual(manifest['dependencies']['source'], 'v3_reinference')
            _, saved_rows = oof.load_cache(self.pools[split])
            self.assertEqual(rows, saved_rows, f'{split}: re-inferred pool differs from the saved-prediction pool')
            self.assertEqual(manifest['dependencies']['v3_operating_thresholds'],
                             {'A_refined': SIM_THRESHOLDS['refined'], 'B_refined_verified': SIM_THRESHOLDS['refined_verified']})

    def test_gate_passes_writes_report_and_stops_on_table_mismatch(self):
        report_path = self.root / 'reports' / 'ok.json'
        report = ref.run_reference(self.data, self.v3_run, self.out, report_path, source='saved', expected_test=None)
        self.assertTrue(report['passed'])
        self.assertTrue(report_path.exists())
        table = {mode: {metric: round(self.rescored['test'][mode]['rescored'][metric], 4) for metric in ref.AP_METRICS}
                 for mode in V3_MODES}
        report = ref.run_reference(self.data, self.v3_run, self.out, None, source='saved', expected_test=table)
        coverage = [c for c in report['checks'] if c['kind'] == 'coverage']
        self.assertEqual(len(coverage), 2)
        self.assertTrue(all(c['ok'] for c in coverage))
        wrong = json.loads(json.dumps(table))
        wrong['refined_verified']['mask_AP75'] = round(wrong['refined_verified']['mask_AP75'] + .001, 4)
        failed_path = self.root / 'reports' / 'failed.json'
        with self.assertRaisesRegex(ref.ReproductionMismatch, 'mask_AP75'):
            ref.run_reference(self.data, self.v3_run, self.out, failed_path, source='saved', expected_test=wrong)
        written = json.loads(failed_path.read_text(encoding='utf-8'))
        self.assertFalse(written['passed'])
        self.assertEqual({(c['subject'], c['metric']) for c in written['failed']}, {('V3 saved refined_verified', 'mask_AP75')})

    def test_tampered_predictions_or_checkpoint_fail_closed(self):
        run = self.copy_run('tampered')
        prediction_path, _ = ref.saved_paths(run, 'test', 'refined')
        predictions = json.loads(prediction_path.read_text(encoding='utf-8'))
        predictions[0]['score'] = predictions[0]['base_score'] = min(1., predictions[0]['base_score'] + .01)
        prediction_path.write_text(json.dumps(predictions), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            ref.run_fixed_split(self.data, 'test', run, self.root / 'v4_tampered', source='saved')
        with self.assertRaises(ref.ReproductionMismatch) as context:
            ref.run_reference(self.data, run, self.root / 'v4_tampered', None, source='saved', expected_test=None)
        self.assertIn('predictions_sha256_ok', str(context.exception))
        clean = self.copy_run('checkpoint_swapped')
        (clean / 'quality_refined_best.pt').write_bytes((clean / 'quality_coarse_best.pt').read_bytes())
        with self.assertRaisesRegex(ref.ReproductionMismatch, 'checkpoint_hashes'):
            ref.run_reference(self.data, clean, self.root / 'v4_swapped', None, source='saved', expected_test=None)

    def test_different_ground_truth_is_detected_not_rescored(self):
        data = self.root / 'data_relabelled'
        shutil.copytree(self.data, data)
        label = sorted((data / 'test' / 'labels').glob('*.txt'))[0]
        lines = label.read_text(encoding='utf-8').splitlines()
        label.write_text('\n'.join(lines[:-1]) + '\n', encoding='utf-8')      # drop one test object
        rescored = ref.rescore_saved(self.v3_run, data, 'test', modes=('refined',))
        provenance = rescored['refined']['provenance']
        self.assertFalse(provenance['dataset_fingerprint_match'])
        self.assertFalse(provenance['gt_annotations_match'])
        self.assertNotIn('rescored', rescored['refined'])
        with self.assertRaisesRegex(ValueError, 'different dataset'):
            ref.run_fixed_split(data, 'test', self.v3_run, self.root / 'v4_relabelled', source='saved')

    def test_complete_pool_is_reused_without_rebuilding(self):
        with patch('cyststar_v4.v3_reference.rows_from_saved') as rebuild:
            for split in ref.FIXED_SPLITS:
                self.assertEqual(ref.run_fixed_split(self.data, split, self.v3_run, self.out, source='saved'), self.pools[split])
        rebuild.assert_not_called()

    def test_missing_required_mode_is_a_failure_others_are_reported(self):
        run = self.copy_run('partial')
        shutil.rmtree(run / 'test' / 'plain_refined')
        rescored = {'test': ref.rescore_saved(run, self.data, 'test')}
        report = ref.check_reproduction(rescored, None, expected_test=None)
        self.assertTrue(report['passed'])
        self.assertFalse(rescored['test']['plain_refined']['available'])
        shutil.rmtree(run / 'test' / 'refined_verified')
        rescored = {'test': ref.rescore_saved(run, self.data, 'test')}
        report = ref.check_reproduction(rescored, None, expected_test=None)
        self.assertFalse(report['passed'])
        self.assertEqual([c['subject'] for c in report['failed']], ['V3 saved refined_verified'])

    def test_cli_wiring(self):
        with patch('cyststar_v4.v3_reference.run_reference', return_value={'n_checks': 1}) as run_reference:
            ref.main(['--data', 'D', '--v3-run', 'R', '--out', 'O', '--source', 'saved', '--device', 'cpu'])
        run_reference.assert_called_once_with('D', 'R', 'O', str(Path('O') / 'reproduce_v3.json'), source='saved',
                                              device='cpu')

    def test_protocol_table_is_the_default_reference(self):
        self.assertEqual(ref.V3_TABLE_TEST['refined'], {'mask_AP50': .7473, 'mask_AP75': .5591, 'mask_AP50_95': .4841})
        self.assertEqual(ref.V3_TABLE_TEST['refined_verified'], {'mask_AP50': .7447, 'mask_AP75': .5586, 'mask_AP50_95': .4850})
        self.assertEqual(ref.TABLE_TOLERANCE, 5e-5 + 1e-9)


if __name__ == '__main__':
    unittest.main()
