"""SubsetDataset keeps image ids, flags and GT, with a membership-dependent fingerprint."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cyststar_v2.data import CystDataset
from cyststar_v4.subset import SubsetDataset, subset_fingerprint
from tests_v4.synthetic import write_synthetic_dataset, session_names


class SubsetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.names = session_names(sessions=2, per_session=2)
        write_synthetic_dataset(self.temp.name, {'train': self.names, 'valid': ['20260821_100000.png']}, size=64)
        self.parent = CystDataset(self.temp.name, 'train', training=True, cfg={'crop_size': 48})

    def tearDown(self):
        self.temp.cleanup()

    def test_records_ids_flags_and_delegation(self):
        subset = SubsetDataset(self.parent, [self.names[3], self.names[1]])
        self.assertEqual([r['file_name'] for r in subset.records], [self.names[1], self.names[3]])  # parent order
        self.assertEqual([r['image_id'] for r in subset.records], [2, 4])
        self.assertEqual((subset.split, subset.training, subset.cfg), ('train', True, {'crop_size': 48}))
        rgb, masks = subset.read_raw(1)
        parent_rgb, parent_masks = self.parent.read_raw(3)
        np.testing.assert_array_equal(rgb, parent_rgb)
        np.testing.assert_array_equal(masks, parent_masks)
        torch.manual_seed(0)
        image, target = subset[1]
        self.assertEqual(int(target['image_id']), 4)
        self.assertEqual(image.shape[0], 3)

    def test_fingerprint_depends_on_membership_not_order(self):
        a = SubsetDataset(self.parent, self.names[:2])
        b = SubsetDataset(self.parent, list(reversed(self.names[:2])))
        c = SubsetDataset(self.parent, self.names[:3])
        self.assertEqual(a.fingerprint, b.fingerprint)
        self.assertNotEqual(a.fingerprint, c.fingerprint)
        self.assertNotEqual(a.fingerprint, self.parent.fingerprint)
        self.assertEqual(a.fingerprint, subset_fingerprint(self.parent.fingerprint, self.names[:2], 'train'))

    def test_to_coco_is_filtered_and_self_consistent(self):
        subset = SubsetDataset(self.parent, self.names[1:3])
        coco = subset.to_coco()
        self.assertEqual({image['id'] for image in coco['images']}, {2, 3})
        self.assertTrue(all(ann['image_id'] in {2, 3} for ann in coco['annotations']))
        self.assertEqual(coco['metadata']['dataset_fingerprint'], subset.fingerprint)
        self.assertEqual(coco['metadata']['parent_fingerprint'], self.parent.fingerprint)
        parent_count = sum(1 for ann in self.parent.to_coco()['annotations'] if ann['image_id'] in {2, 3})
        self.assertEqual(len(coco['annotations']), parent_count)

    def test_bad_membership_rejected(self):
        with self.assertRaises(ValueError):
            SubsetDataset(self.parent, ['missing.png'])
        with self.assertRaises(ValueError):
            SubsetDataset(self.parent, [self.names[0], self.names[0]])
        with self.assertRaises(ValueError):
            SubsetDataset(self.parent, [])


if __name__ == '__main__':
    unittest.main()
