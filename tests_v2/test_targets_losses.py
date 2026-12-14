"""Geometric targets, padding gradients, empty cases and class balance."""
import math
import unittest
import numpy as np
import torch

from cyststar_v2.targets import (interior_center, raycast_first_exit, build_targets,
                                instance_geometry, representation_audit)
from cyststar_v2.losses import detection_loss, verification_loss


class RayTargetTests(unittest.TestCase):
    def test_rectangle_exact_rays_and_subpixel_origin(self):
        mask = np.zeros((16, 20), np.uint8)
        mask[4:10, 3:13] = 1
        rays, cap = raycast_first_exit(mask, [7.5, 6.5], n_rays=4)
        np.testing.assert_allclose(rays, [5.5, 3.5, 4.5, 2.5], atol=1e-6)
        self.assertFalse(cap.any())
        rays, _ = raycast_first_exit(mask, [7.25, 6.125], n_rays=4)
        np.testing.assert_allclose(rays, [5.75, 3.875, 4.25, 2.125], atol=1e-6)
        center, radius = interior_center(mask)
        self.assertTrue(mask[int(center[1]), int(center[0])])
        np.testing.assert_array_equal(center % 1, [.5, .5])
        self.assertEqual(radius, 3.)

    def test_first_exit_stops_at_hole_before_later_foreground(self):
        mask = np.zeros((20, 30), np.uint8)
        mask[8:17, 3:8] = 1
        mask[8:17, 15:24] = 1
        mask[13:17, 3:24] = 1
        rays, _ = raycast_first_exit(mask, [5.5, 10.5], n_rays=4)
        self.assertEqual(float(rays[0]), 2.5)
        self.assertLess(float(rays[0]), 24 - 5.5)

    def test_single_pixel_caps_and_invalid_centers(self):
        mask = np.ones((1, 1), np.uint8)
        rays, cap = raycast_first_exit(mask, [.5, .5], n_rays=8)
        np.testing.assert_allclose(rays[::2], [.5] * 4, atol=1e-6)
        np.testing.assert_allclose(rays[1::2], [math.sqrt(.5)] * 4, atol=1e-6)
        rays, cap = raycast_first_exit(mask, [.5, .5], n_rays=8, max_ray_pixels=.2)
        np.testing.assert_allclose(rays, .2)
        self.assertTrue(cap.all())
        with self.assertRaisesRegex(ValueError, 'outside foreground'):
            raycast_first_exit(mask, [1.5, .5])
        with self.assertRaises(ValueError):
            interior_center(np.zeros((2, 2), np.uint8))

    def test_sparse_cell_collision_and_edge_validity(self):
        masks = np.zeros((2, 5, 7), np.uint8)
        masks[0, 1, 1] = 1
        masks[1, 2, 2] = 1
        target = build_targets([{'masks': masks}], [(5, 7)], (4, 4), {'stride': 4, 'n_rays': 8}, 'cpu')
        self.assertEqual(target['indices'].shape, (1, 3))
        self.assertEqual(target['diagnostics']['n_instances'], 2)
        self.assertEqual(target['diagnostics']['n_collisions'], 1)
        self.assertEqual(int((target['heatmap'] == 1).sum()), 1)
        self.assertAlmostEqual(float(target['foreground'][0, 0, 0, 0]), 2 / 16)
        self.assertEqual(float(target['valid'].sum()), 4.)
        edge = np.zeros((1, 5, 7), np.uint8)
        edge[0, 4, 6] = 1
        target = build_targets([{'masks': edge}], [(5, 7)], (4, 4), {'stride': 4, 'n_rays': 8}, 'cpu')
        torch.testing.assert_close(target['indices'], torch.tensor([[0, 1, 1]]))
        torch.testing.assert_close(target['offsets'], torch.tensor([[.125, -.375]]))
        self.assertAlmostEqual(float(target['foreground'][0, 0, 1, 1]), 1 / 3, places=6)
        center = (target['indices'][0, [2, 1]].float() + .5 + target['offsets'][0]) * 4
        torch.testing.assert_close(center, torch.tensor([6.5, 4.5]))

    def test_empty_target_shapes(self):
        target = build_targets([{'masks': np.zeros((0, 5, 7), np.uint8)}], [(5, 7)], (4, 4), {'n_rays': 32}, 'cpu')
        self.assertEqual(target['indices'].shape, (0, 3))
        self.assertEqual(target['offsets'].shape, (0, 2))
        self.assertEqual(target['rays'].shape, (0, 32))
        self.assertEqual(float(target['heatmap'].sum()), 0.)
        self.assertEqual(float(target['foreground'].sum()), 0.)

    def test_oracle_uses_shared_rasterizer_without_shift(self):
        from cyststar_v2.proposals import polygon_mask
        mask = np.zeros((64, 64), np.uint8)
        mask[20:44, 18:46] = 1
        center, rays = instance_geometry(mask, {'n_rays': 32})
        oracle = polygon_mask(center, rays, mask.shape)
        iou = np.logical_and(mask, oracle).sum() / np.logical_or(mask, oracle).sum()
        self.assertGreater(iou, .96)
        # Reflection should not create a systematic one-pixel left/top shift.
        reflected = np.flip(mask, axis=1).copy()
        c2, r2 = instance_geometry(reflected, {'n_rays': 32})
        oracle2 = polygon_mask(c2, r2, mask.shape)
        iou2 = np.logical_and(reflected, oracle2).sum() / np.logical_or(reflected, oracle2).sum()
        self.assertAlmostEqual(float(iou), float(iou2), places=5)


class LossTests(unittest.TestCase):
    def outputs(self, batch=1, rays=8, size=4):
        return {'heatmap_logits': torch.full((batch, 1, size, size), -2., requires_grad=True),
                'foreground_logits': torch.zeros((batch, 1, size, size), requires_grad=True),
                'offset': torch.zeros((batch, 2, size, size), requires_grad=True),
                'rays': torch.full((batch, rays, size, size), 4., requires_grad=True)}

    def test_empty_gt_loss_and_padding_gradients(self):
        target = build_targets([{'masks': np.zeros((0, 5, 7), np.uint8)}], [(5, 7)], (4, 4), {'n_rays': 8}, 'cpu')
        output = self.outputs()
        result = detection_loss(output, target, {})
        self.assertTrue(all(torch.isfinite(value) for value in result.values()))
        self.assertGreater(float(result['heatmap']), 0.)
        self.assertEqual(float(result['offset']), 0.)
        self.assertEqual(float(result['ray']), 0.)
        result['loss'].backward()
        invalid = target['valid'] == 0
        for key in ('heatmap_logits', 'foreground_logits'):
            self.assertTrue((output[key].grad[invalid] == 0).all())
            self.assertGreater(float(output[key].grad[~invalid].abs().sum()), 0.)
        self.assertEqual(float(output['offset'].grad.abs().sum()), 0.)
        self.assertEqual(float(output['rays'].grad.abs().sum()), 0.)

    def test_all_invalid_zero_loss_and_zero_gradients_including_regression(self):
        masks = np.zeros((1, 5, 7), np.uint8)
        masks[0, 1:4, 1:4] = 1
        target = build_targets([{'masks': masks}], [(5, 7)], (4, 4), {'n_rays': 8}, 'cpu')
        target['valid'].zero_()
        output = self.outputs()
        result = detection_loss(output, target, {})
        self.assertEqual(float(result['loss']), 0.)
        result['loss'].backward()
        for value in output.values():
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertEqual(float(value.grad.abs().sum()), 0.)

    def test_regression_losses_zero_for_exact_targets(self):
        masks = np.zeros((1, 8, 8), np.uint8)
        masks[0, 1:7, 1:7] = 1
        target = build_targets([{'masks': masks}], [(8, 8)], (4, 4), {'n_rays': 8}, 'cpu')
        output = self.outputs()
        with torch.no_grad():
            for row, offset, rays in zip(target['indices'], target['offsets'], target['rays']):
                b, y, x = row.tolist()
                output['offset'][b, :, y, x] = offset
                output['rays'][b, :, y, x] = rays
        result = detection_loss(output, target, {})
        self.assertEqual(float(result['offset']), 0.)
        self.assertEqual(float(result['ray']), 0.)

    def test_verifier_class_balance_and_empty_single_classes(self):
        base = verification_loss(torch.tensor([1., -2.]), torch.tensor([1., 0.]))
        duplicated_negatives = verification_loss(torch.tensor([1., -2., -2., -2.]), torch.tensor([1., 0., 0., 0.]))
        torch.testing.assert_close(base, duplicated_negatives)
        for labels in [torch.zeros(3), torch.ones(3)]:
            logits = torch.zeros(3, requires_grad=True)
            value = verification_loss(logits, labels)
            self.assertTrue(torch.isfinite(value))
            value.backward()
            self.assertGreater(float(logits.grad.abs().sum()), 0.)
        empty = torch.empty(0, requires_grad=True)
        loss = verification_loss(empty, torch.empty(0))
        loss.backward()
        self.assertEqual(float(loss), 0.)
        with self.assertRaises(ValueError):
            verification_loss(torch.zeros(1), torch.tensor([.5]))


if __name__ == '__main__':
    unittest.main()
