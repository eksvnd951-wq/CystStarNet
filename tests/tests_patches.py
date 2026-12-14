"""Actual cache builders on known synthetic predictions; no neural runtime needed."""
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from cyststar_v3 import patches


class SyntheticTrain:
    split = 'train'
    fingerprint = 'synthetic-data-v1'
    records = [{'image_id': 1, 'file_name': 'synthetic.png'}]
    def read_raw(self, index):
        rgb = np.full((24, 24, 3), 120, np.uint8)
        gt = np.zeros((1, 24, 24), np.uint8)
        gt[0, 6:18, 6:18] = 1
        return rgb, gt


def synthetic_candidates(base, rgb, base_cfg, image_id=0):
    _, gt = SyntheticTrain().read_raw(0)
    partial = np.zeros((24, 24), np.uint8)
    partial[6:12, 6:12] = 1
    background = np.zeros((24, 24), np.uint8)
    background[:3, :3] = 1
    return [dict(image_id=image_id, candidate_id=f'{image_id}:0', score=.9, center=[11.5, 11.5], rays=np.full(32, 8.), segmentation=gt[0]),
            dict(image_id=image_id, candidate_id=f'{image_id}:1', score=.8, center=[8.5, 8.5], rays=np.full(32, 3.), segmentation=partial),
            dict(image_id=image_id, candidate_id=f'{image_id}:2', score=.7, center=[1.5, 1.5], rays=np.full(32, 1.5), segmentation=background)]


def synthetic_refine(system, rgb, candidates, cfg, refiner='prior'):
    return [{**deepcopy(candidate), 'refinement_fallback': False} for candidate in candidates]


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cfg = dict(patch_size=16, crop_context=2., min_crop_side=6, train_candidates_per_image=8,
                        jitter_per_gt=1, max_jitter_per_image=4, seed=42)
        self.base_cfg = {'n_rays': 32, 'max_ray_pixels': 512., 'amp': False}
        self.fake_predict = types.ModuleType('cyststar_v3.predict')
        self.fake_predict.collect_candidates = synthetic_candidates
        self.fake_predict.refine_candidates = synthetic_refine
        self.patched_modules = patch.dict(sys.modules, {'cyststar_v3.predict': self.fake_predict})
        self.patched_sources = patch.object(patches, '_source_hashes', return_value={'synthetic_source.py': 'known-source'})
        self.patched_modules.start()
        self.patched_sources.start()

    def tearDown(self):
        self.patched_sources.stop()
        self.patched_modules.stop()
        self.temp.cleanup()

    def test_refiner_actual_jitter_tags_and_determinism(self):
        first = patches.build_refiner_cache(None, SyntheticTrain(), self.base_cfg, self.cfg, self.root / 'one', 'base-sha')
        second = patches.build_refiner_cache(None, SyntheticTrain(), self.base_cfg, self.cfg, self.root / 'two', 'base-sha')
        a, b = patches.validate_manifest(first), patches.validate_manifest(second)
        self.assertEqual(a['fingerprint'], b['fingerprint'])
        self.assertEqual(a['metadata']['source_counts'], {'actual': 1, 'jitter': 1})
        self.assertGreater(a['metadata']['assignment_rejections']['actual:insufficient_gt_coverage'], 0)
        self.assertTrue(any(record['candidate_id'].startswith('jitter:') for record in a['records']))
        for record in a['records']:
            with np.load(first.parent / record['file']) as stored:
                self.assertTrue(stored['target'].any())
                self.assertEqual(stored['rgb'].shape, (16, 16, 3))
        dataset = patches.PatchDataset(first, stage='refiner', augment=False)
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.fingerprint, a['fingerprint'])

    def test_quality_uses_actual_only_and_exact_native_labels(self):
        path = patches.build_quality_cache(None, None, SyntheticTrain(), self.base_cfg, self.cfg,
                                           self.root / 'quality', 'base-sha', 'prior-sha')
        manifest = patches.validate_manifest(path)
        self.assertEqual(manifest['metadata']['source_counts'], {'actual': 2})
        self.assertEqual(manifest['metadata']['assignment_rejections']['both_quality_labels_ambiguous'], 1)
        self.assertEqual(manifest['metadata']['counts']['coarse_label_-1_before_cap'], 1)
        self.assertEqual(manifest['metadata']['label_counts']['coarse'], {'positive': 1, 'negative': 1, 'ignored': 0})
        self.assertEqual(manifest['metadata']['label_counts']['refined'], {'positive': 1, 'negative': 1, 'ignored': 0})
        self.assertEqual([r['candidate_id'] for r in manifest['records']], ['1:0', '1:2'])
        for record in manifest['records']:
            with np.load(path.parent / record['file']) as stored:
                np.testing.assert_array_equal(stored['refined'], stored['coarse'])
                self.assertEqual(float(stored['labels_coarse']), record['label_coarse'])

    def test_quality_recomputes_refined_label_and_preserves_fallback_mask(self):
        def worse_refine(system, rgb, candidates, cfg, refiner='prior'):
            result = synthetic_refine(system, rgb, candidates, cfg, refiner)
            changed = np.zeros((24, 24), np.uint8)
            changed[8:10, 8:10] = 1
            result[0]['segmentation'] = changed
            result[2]['refinement_fallback'] = True
            return result
        self.fake_predict.refine_candidates = worse_refine
        path = patches.build_quality_cache(None, None, SyntheticTrain(), self.base_cfg, self.cfg,
                                           self.root / 'quality', 'base-sha', 'prior-sha')
        manifest = patches.validate_manifest(path)
        record = next(r for r in manifest['records'] if r['candidate_id'] == '1:0')
        self.assertEqual(record['label_coarse'], 1)
        self.assertEqual(record['label_refined'], 0)
        self.assertAlmostEqual(record['refined_iou'], 4 / 144)
        fallback = next(r for r in manifest['records'] if r['candidate_id'] == '1:2')
        self.assertTrue(fallback['refinement_fallback'])
        with np.load(path.parent / fallback['file']) as stored:
            np.testing.assert_array_equal(stored['coarse'], stored['refined'])

    def test_manifest_file_corruption_stale_dependencies_and_training_guard(self):
        path = patches.build_refiner_cache(None, SyntheticTrain(), self.base_cfg, self.cfg, self.root / 'cache', 'base-sha')
        with self.assertRaisesRegex(ValueError, 'Stale patch cache'):
            patches.build_refiner_cache(None, SyntheticTrain(), self.base_cfg, self.cfg, path.parent, 'changed-base')
        record = patches.validate_manifest(path)['records'][0]
        file_path = path.parent / record['file']
        file_path.write_bytes(file_path.read_bytes() + b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Corrupted cache file'):
            patches.PatchDataset(path)
        ds = SyntheticTrain()
        ds.split = 'valid'
        with self.assertRaisesRegex(ValueError, 'train split'):
            patches.build_refiner_cache(None, ds, self.base_cfg, self.cfg, self.root / 'invalid', 'base-sha')

    def test_partial_cache_rebuilt_and_atomic_complete_last(self):
        cache = self.root / 'partial'
        (cache / 'files').mkdir(parents=True)
        (cache / 'files' / '0000000.npz').write_bytes(b'partial file')
        path = patches.build_refiner_cache(None, SyntheticTrain(), self.base_cfg, self.cfg, cache, 'base-sha')
        self.assertTrue(patches.validate_manifest(path)['complete'])
        self.assertFalse((cache / '.build.lock').exists())
        self.assertFalse((cache / 'manifest.json.tmp').exists())
        self.assertEqual(patches.build_refiner_cache(None, SyntheticTrain(), self.base_cfg, self.cfg, cache, 'base-sha'), path)

    def test_coupled_patch_augmentation_keeps_masks_labels_and_validity(self):
        mask = np.zeros((16, 16), np.float32)
        mask[3:9, 4:12] = 1
        arrays = {'rgb': np.repeat((mask * 200).astype(np.uint8)[:, :, None], 3, axis=2),
                  'coarse': mask, 'refined': mask.copy(), 'center': mask.copy(), 'valid': np.ones_like(mask),
                  'labels_coarse': np.asarray(1., np.float32), 'labels_refined': np.asarray(0., np.float32)}
        for seed in range(16):
            random.seed(seed)
            augmented = patches._augment_patch(arrays)
            np.testing.assert_array_equal(augmented['coarse'], augmented['refined'])
            np.testing.assert_array_equal(augmented['coarse'], augmented['center'])
            np.testing.assert_array_equal(augmented['rgb'][:, :, 0] > 100, augmented['coarse'] > 0)
            self.assertEqual(float(augmented['labels_coarse']), 1.)
            self.assertEqual(float(augmented['labels_refined']), 0.)


if __name__ == '__main__':
    unittest.main()
