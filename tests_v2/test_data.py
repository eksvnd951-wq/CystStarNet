"""Geometry, negative-image, and provenance regression tests."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from pycocotools import mask as mask_utils
from cyststar_v2.data import CystDataset, _safe_crop, audit_dataset, collate_fn


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'data.yaml').write_text("nc: 1\nnames: ['CCN']\n")
        for split in ('train', 'valid', 'test'):
            (self.root / split / 'images').mkdir(parents=True)
            (self.root / split / 'labels').mkdir()
            rgb = np.zeros((32, 40, 3), dtype=np.uint8)
            rgb[8:17, 10:21] = [255, 80, 30]
            rgb[0, 0, 0] = {'train': 1, 'valid': 2, 'test': 3}[split]
            Image.fromarray(rgb).save(self.root / split / 'images' / f'{split}_a.png')
            (self.root / split / 'labels' / f'{split}_a.txt').write_text(
                '0 0.25 0.25 0.5 0.25 0.5 0.5 0.25 0.5\n')

    def tearDown(self):
        self.temp.cleanup()

    def test_geometry_tensor_range_and_rle_roundtrip(self):
        ds = CystDataset(self.root, 'valid')
        image, target = ds[0]
        self.assertEqual(image.shape, (3, 32, 40))
        self.assertEqual(image.dtype, torch.float32)
        self.assertGreaterEqual(float(image.min()), 0)
        self.assertLessEqual(float(image.max()), 1)
        np.testing.assert_array_equal(target['boxes'].numpy(), [[10, 8, 21, 17]])
        self.assertEqual(float(target['area'][0]), 99.)
        coco = ds.to_coco()
        encoded = coco['annotations'][0]['segmentation']
        self.assertIsInstance(encoded['counts'], str)
        decoded = mask_utils.decode({'size': encoded['size'], 'counts': encoded['counts'].encode('ascii')})
        np.testing.assert_array_equal(decoded, target['masks'][0].numpy())
        json.dumps(coco)
        self.assertEqual(coco['metadata']['dataset_fingerprint'], ds.fingerprint)
        images, targets = collate_fn([ds[0], ds[0]])
        self.assertEqual(len(images), 2)
        self.assertEqual(len(targets), 2)

    def test_empty_label_shapes(self):
        (self.root / 'train' / 'labels' / 'train_a.txt').write_text('')
        ds = CystDataset(self.root, 'train', training=True, cfg={'crop_size': 16})
        image, target = ds[0]
        self.assertEqual(target['boxes'].shape, (0, 4))
        self.assertEqual(target['masks'].shape, (0, 16, 16))
        self.assertEqual(target['labels'].shape, (0,))
        self.assertTrue(torch.isfinite(image).all())

    def test_unknown_missing_invalid_and_box_annotations_fail(self):
        path = self.root / 'valid' / 'labels' / 'valid_a.txt'
        for label, message in [('1 .1 .1 .3 .1 .3 .3', 'Unsupported class'),
                               ('0 .1 .1 .3 .1 1.1 .3', 'outside normalized'),
                               ('0 .1 .1 .3 .1 nan .3', 'NaN/Inf'),
                               ('0 .5 .5 .2 .2', 'bounding-box')]:
            path.write_text(label)
            with self.assertRaisesRegex(ValueError, message):
                CystDataset(self.root, 'valid')
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing label'):
            CystDataset(self.root, 'valid')

    def test_small_fragment_rejects_crop_and_falls_back(self):
        rgb = np.zeros((10, 10, 3), np.uint8)
        masks = np.zeros((1, 10, 10), np.uint8)
        masks[0, 3:8, 3:8] = 1
        with patch('cyststar_v2.data.random.randint', return_value=0):
            result, kept = _safe_crop(rgb, masks, {'crop_size': 5, 'positive_crop_prob': 0,
                                                  'min_visible_fraction': .5, 'crop_retries': 2})
        self.assertEqual(result.shape, rgb.shape)
        np.testing.assert_array_equal(kept, masks)

    def test_crop_retains_all_visible_instances(self):
        rgb = np.zeros((10, 10, 3), np.uint8)
        masks = np.zeros((2, 10, 10), np.uint8)
        masks[0, 1:4, 1:4] = 1
        masks[1, 3:5, 3:7] = 1
        with patch('cyststar_v2.data.random.randint', return_value=0):
            result, kept = _safe_crop(rgb, masks, {'crop_size': 5, 'positive_crop_prob': 0,
                                                  'min_visible_fraction': .5})
        self.assertEqual(result.shape[:2], (5, 5))
        self.assertEqual(kept.shape, (2, 5, 5))
        np.testing.assert_array_equal(kept, masks[:, :5, :5])

    def test_train_geometry_and_deterministic_validation(self):
        cfg = {'crop_size': 0, 'brightness': 0, 'contrast': 0, 'saturation': 0}
        ds = CystDataset(self.root, 'train', training=True, cfg=cfg)
        for seed in range(8):
            random.seed(seed)
            image, target = ds[0]
            np.testing.assert_array_equal((image[0].numpy() > .99).astype(np.uint8), target['masks'][0].numpy())
        valid = CystDataset(self.root, 'valid', cfg={'hflip_prob': 1, 'crop_size': 8})
        torch.testing.assert_close(valid[0][0], valid[0][0])
        self.assertEqual(valid[0][0].shape, (3, 32, 40))
        with self.assertRaisesRegex(ValueError, 'train split'):
            CystDataset(self.root, 'valid', training=True)

    def test_fingerprint_changes_for_image_or_label(self):
        first = CystDataset(self.root, 'train').fingerprint
        path = self.root / 'train' / 'labels' / 'train_a.txt'
        path.write_text('0 .25 .25 .6 .25 .6 .5 .25 .5\n')
        second = CystDataset(self.root, 'train').fingerprint
        self.assertNotEqual(first, second)
        image_path = self.root / 'train' / 'images' / 'train_a.png'
        with Image.open(image_path) as image:
            rgb = np.asarray(image).copy()
        rgb[0, 0, 0] = 7
        Image.fromarray(rgb).save(image_path)
        third = CystDataset(self.root, 'train').fingerprint
        self.assertNotEqual(second, third)

    def test_audit_reports_missing_and_crosssplit_duplicates(self):
        report = audit_dataset(self.root, self.root / 'audit')
        self.assertTrue(report['ok'], report['errors'])
        self.assertEqual(report['splits']['train']['n_annotations'], 1)
        source = self.root / 'train' / 'images' / 'train_a.png'
        (self.root / 'test' / 'images' / 'test_a.png').write_bytes(source.read_bytes())
        (self.root / 'valid' / 'labels' / 'valid_a.txt').unlink()
        report = audit_dataset(self.root, self.root / 'audit')
        self.assertFalse(report['ok'])
        self.assertEqual(len(report['duplicate_images_cross_splits']), 1)
        self.assertEqual(report['splits']['valid']['missing_labels'], ['valid_a.txt'])


if __name__ == '__main__':
    unittest.main()
