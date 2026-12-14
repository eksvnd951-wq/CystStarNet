"""V3 continuous native/patch mapping tests; CPU NumPy/SciPy only."""
import unittest
import numpy as np
from cyststar_v3.geometry import (candidate_box, extract_patch, sample_mask, paste_probability,
                                  native_mask_ious, gt_crop_coverage, assign_target)


class GeometryTests(unittest.TestCase):
    def test_identity_mask_roundtrip_and_center_map(self):
        mask = np.zeros((8, 8), np.uint8)
        mask[1:6, 2:7] = 1
        box = np.array([0, 0, 8, 8], np.float32)
        sampled = sample_mask(mask, box, 8)
        np.testing.assert_array_equal(sampled, mask)
        np.testing.assert_array_equal(paste_probability(sampled, box, mask.shape), mask)
        rgb = np.repeat((mask * 255)[:, :, None], 3, axis=2)
        patch = extract_patch(rgb, mask, [4.5, 4.5], box, {'patch_size': 8})
        np.testing.assert_array_equal(patch['rgb'], rgb)
        np.testing.assert_array_equal(patch['coarse'], mask)
        self.assertEqual(float(patch['center'][4, 4]), 1.)
        self.assertTrue((patch['valid'] == 1).all())

    def test_image_edge_keeps_unshifted_box_and_padding(self):
        box = candidate_box([.5, .5], np.full(32, 2.), (8, 8), {'min_crop_side': 12, 'crop_context': 1})
        np.testing.assert_allclose(box, [-5.5, -5.5, 6.5, 6.5])
        rgb = np.full((8, 8, 3), 100, np.uint8)
        mask = np.ones((8, 8), np.uint8)
        patch = extract_patch(rgb, mask, [.5, .5], [-2, -2, 6, 6], {'patch_size': 8})
        self.assertEqual(int(patch['valid'].sum()), 36)
        self.assertFalse(patch['rgb'][:2].any())
        self.assertFalse(patch['rgb'][:, :2].any())
        np.testing.assert_array_equal(patch['coarse'], patch['valid'])
        self.assertEqual(float(patch['center'][2, 2]), 1.)
        pasted = paste_probability(np.ones((8, 8)), [-2, -2, 6, 6], (8, 8))
        expected = np.zeros((8, 8), np.uint8)
        expected[:6, :6] = 1
        np.testing.assert_array_equal(pasted, expected)

    def test_subpixel_bilinear_coordinates_and_exclusive_box_high(self):
        y, x = np.indices((16, 16))
        rgb = np.stack([x * 10, y * 10, np.zeros_like(x)], -1).astype(np.uint8)
        patch = extract_patch(rgb, np.zeros((16, 16), np.uint8), [5.25, 6.25], [1.25, 2.25, 9.25, 10.25], {'patch_size': 8})
        expected_x = np.rint((np.arange(8) + 1.25) * 10).astype(np.uint8)
        expected_y = np.rint((np.arange(8) + 2.25) * 10).astype(np.uint8)
        np.testing.assert_array_equal(patch['rgb'][0, :, 0], expected_x)
        np.testing.assert_array_equal(patch['rgb'][:, 0, 1], expected_y)
        pasted = paste_probability(np.ones((4, 4)), [1.5, 1.5, 4.5, 4.5], (8, 8))
        expected = np.zeros((8, 8), np.uint8)
        expected[1:4, 1:4] = 1
        np.testing.assert_array_equal(pasted, expected)

    def test_roi_bilinear_equals_full_image_reference(self):
        from scipy.ndimage import map_coordinates
        rng = np.random.default_rng(712)
        rgb = rng.integers(0, 256, (17, 23, 3), dtype=np.uint8)
        boxes = [[.25, 1.3, 18.8, 16.2], [-10, -2, 8, 7], [18.2, 14.4, 40, 30],
                 [-30, -40, -10, -20], [30, 40, 50, 60], [-4, -3, 29, 22], [0, 0, 23, 17]]
        for box in boxes:
            size = 11
            xs = box[0] + (np.arange(size) + .5) * (box[2] - box[0]) / size
            ys = box[1] + (np.arange(size) + .5) * (box[3] - box[1]) / size
            xx, yy = np.meshgrid(xs, ys)
            valid = (xx >= 0) & (xx < 23) & (yy >= 0) & (yy < 17)
            channels = [map_coordinates(rgb[:, :, channel].astype(np.float32), [yy - .5, xx - .5],
                                        order=1, mode='nearest', prefilter=False) for channel in range(3)]
            expected = np.clip(np.rint(np.stack(channels, -1) * valid[:, :, None]), 0, 255).astype(np.uint8)
            actual = extract_patch(rgb, np.zeros((17, 23), np.uint8), [10., 8.], box, {'patch_size': size})
            np.testing.assert_array_equal(actual['rgb'], expected)
            np.testing.assert_array_equal(actual['valid'], valid)

    def test_translation_equivariance(self):
        rgb = np.zeros((24, 24, 3), np.uint8)
        mask = np.zeros((24, 24), np.uint8)
        mask[5:12, 6:15] = 1
        rgb[mask > 0] = [160, 80, 30]
        box = np.array([2.25, 2.5, 18.25, 18.5])
        patch = extract_patch(rgb, mask, [10.5, 8.5], box, {'patch_size': 16})
        shifted_rgb, shifted_mask = np.zeros_like(rgb), np.zeros_like(mask)
        shifted_rgb[2:, 2:] = rgb[:-2, :-2]
        shifted_mask[2:, 2:] = mask[:-2, :-2]
        changed = extract_patch(shifted_rgb, shifted_mask, [12.5, 10.5], box + 2, {'patch_size': 16})
        for key in patch:
            np.testing.assert_array_equal(patch[key], changed[key])
        first = paste_probability(patch['coarse'], box, mask.shape)
        second = paste_probability(changed['coarse'], box + 2, mask.shape)
        np.testing.assert_array_equal(first[:-2, :-2], second[2:, 2:])

    def test_native_iou_is_not_crop_iou(self):
        gt = np.zeros((1, 20, 20), np.uint8)
        gt[0, 4:16, 4:16] = 1
        coarse = np.zeros((20, 20), np.uint8)
        coarse[4:10, 4:10] = 1
        native = native_mask_ious(coarse, gt)
        np.testing.assert_allclose(native, [.25])
        cropped_gt = sample_mask(gt[0], [4, 4, 10, 10], 12)
        cropped_coarse = sample_mask(coarse, [4, 4, 10, 10], 12)
        np.testing.assert_array_equal(cropped_gt, cropped_coarse)
        self.assertEqual(gt_crop_coverage(gt[0], [4, 4, 10, 10]), .25)
        index, diagnostic = assign_target(coarse, [6.5, 6.5], [4, 4, 10, 10], gt, {'min_gt_coverage': .95})
        self.assertEqual(index, -1)
        self.assertEqual(diagnostic['reason'], 'insufficient_gt_coverage')

    def test_assignment_all_gt_ties_and_no_gt(self):
        gt = np.zeros((2, 16, 16), np.uint8)
        gt[0, 4:10, 4:10] = 1
        gt[1, 6:12, 6:12] = 1
        index, diagnostic = assign_target(gt[1], [7.5, 7.5], [0, 0, 16, 16], gt, {})
        self.assertEqual(index, 1)
        self.assertEqual(diagnostic['matched_iou'], 1.)
        index, diagnostic = assign_target(gt[1], [0.5, 0.5], [0, 0, 16, 16], gt, {})
        self.assertEqual(index, 1)
        self.assertEqual(diagnostic['assignment_method'], 'coarse_iou')
        index, diagnostic = assign_target(gt[1], [7.5, 7.5], [0, 0, 16, 16], np.zeros((0, 16, 16)), {})
        self.assertEqual(index, -1)
        self.assertEqual(diagnostic['reason'], 'no_gt')
        np.testing.assert_array_equal(native_mask_ious(np.zeros((16, 16)), gt), [0., 0.])


if __name__ == '__main__':
    unittest.main()
