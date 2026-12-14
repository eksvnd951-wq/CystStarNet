"""Actual-import geometry and NumPy-target tests; only NumPy/SciPy required."""
import math
import unittest
import numpy as np

from cyststar_v2.geometry import (interior_center, raycast_first_exit, instance_geometry,
                                  polygon_vertices, polygon_mask)
from cyststar_v2.targets import _build_numpy_targets


def scalar_first_exit(mask, center, theta):
    """Independent reference: enumerate grid crossings, inspect each interval."""
    height, width = mask.shape
    dx, dy = math.cos(theta), math.sin(theta)
    crossings = [0.]
    if abs(dx) > 1e-12:
        crossings.extend((x - center[0]) / dx for x in range(-1, width + 2) if (x - center[0]) / dx > 0)
    if abs(dy) > 1e-12:
        crossings.extend((y - center[1]) / dy for y in range(-1, height + 2) if (y - center[1]) / dy > 0)
    crossings = sorted(set(crossings))
    for left, right in zip(crossings, crossings[1:]):
        if right - left < 1e-10:
            continue
        middle = (left + right) / 2
        x, y = math.floor(center[0] + middle * dx), math.floor(center[1] + middle * dy)
        if not (0 <= x < width and 0 <= y < height and mask[y, x]):
            return left
    raise AssertionError('No background interval found')


def independent_point_in_polygon(vertices, shape):
    """Crossing-number test plus boundary segments, independent of polar sectors."""
    yy, xx = np.indices(shape, dtype=np.float64)
    xx, yy = xx + .5, yy + .5
    inside = np.zeros(shape, bool)
    boundary = np.zeros(shape, bool)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        ax, ay = a
        bx, by = b
        vx, vy = bx - ax, by - ay
        length = math.hypot(vx, vy)
        cross = (xx - ax) * vy - (yy - ay) * vx
        dot = (xx - ax) * vx + (yy - ay) * vy
        boundary |= (np.abs(cross) <= 1e-6 * max(length, 1.)) & (dot >= -1e-6) & (dot <= length**2 + 1e-6)
        if abs(vy) > 1e-15:
            x_at_y = ax + (yy - ay) * vx / vy
            inside ^= ((ay > yy) != (by > yy)) & (xx < x_at_y)
    return inside | boundary


class GeometryCPU(unittest.TestCase):
    def test_rectangle_and_subpixel_origin(self):
        mask = np.zeros((16, 20), np.uint8)
        mask[4:10, 3:13] = 1
        rays, cap = raycast_first_exit(mask, [7.5, 6.5], 4)
        np.testing.assert_allclose(rays, [5.5, 3.5, 4.5, 2.5], atol=1e-6)
        self.assertFalse(cap.any())
        rays, _ = raycast_first_exit(mask, [7.25, 6.125], 4)
        np.testing.assert_allclose(rays, [5.75, 3.875, 4.25, 2.125], atol=1e-6)
        center, radius = interior_center(mask)
        self.assertEqual(radius, 3.)
        np.testing.assert_array_equal(center % 1, [.5, .5])
        self.assertTrue(mask[int(center[1]), int(center[0])])

    def test_concavity_first_exit_and_single_pixel_caps(self):
        mask = np.zeros((20, 30), np.uint8)
        mask[8:17, 3:8] = 1
        mask[8:17, 15:24] = 1
        mask[13:17, 3:24] = 1
        radii, _ = raycast_first_exit(mask, [5.5, 10.5], 4)
        self.assertEqual(float(radii[0]), 2.5)
        one = np.ones((1, 1), np.uint8)
        radii, cap = raycast_first_exit(one, [.5, .5], 8)
        np.testing.assert_allclose(radii[::2], .5)
        np.testing.assert_allclose(radii[1::2], math.sqrt(.5))
        self.assertFalse(cap.any())
        radii, cap = raycast_first_exit(one, [.5, .5], 8, .2)
        np.testing.assert_allclose(radii, .2)
        self.assertTrue(cap.all())
        with self.assertRaises(ValueError):
            raycast_first_exit(one, [1.5, .5])
        with self.assertRaises(ValueError):
            interior_center(np.zeros((2, 2), np.uint8))

    def test_1920_rays_against_independent_scalar_reference(self):
        rng = np.random.default_rng(42)
        for _ in range(60):
            mask = (rng.random((17, 23)) > .2).astype(np.uint8)
            y, x = np.argwhere(mask)[int(rng.integers(mask.sum()))]
            center = np.array([x + rng.uniform(.05, .95), y + rng.uniform(.05, .95)])
            radii, _ = raycast_first_exit(mask, center, 32, 100)
            expected = np.array([scalar_first_exit(mask, center, 2 * np.pi * k / 32) for k in range(32)])
            np.testing.assert_allclose(radii, expected, atol=2e-6, rtol=2e-6)

    def test_polygon_against_independent_point_in_polygon(self):
        rng = np.random.default_rng(192)
        for n_rays in (5, 8, 32):
            for _ in range(20):
                center = rng.uniform([-2., -2.], [42., 34.])
                rays = rng.uniform(.5, 18., n_rays)
                vertices = polygon_vertices(center, rays)
                expected = independent_point_in_polygon(vertices, (32, 40))
                actual = polygon_mask(center, rays, (32, 40)).astype(bool)
                np.testing.assert_array_equal(actual, expected)

    def test_oracle_shapes_and_translation(self):
        shapes = {}
        mask = np.zeros((64, 64), np.uint8)
        mask[20:44, 18:46] = 1
        shapes['rectangle'] = mask
        y, x = np.indices((64, 64))
        for radius in (6, 12, 20):
            shapes[f'disk{radius}'] = ((x + .5 - 32)**2 + (y + .5 - 32)**2 <= radius**2).astype(np.uint8)
        for name, mask in shapes.items():
            center, rays = instance_geometry(mask, {'n_rays': 32})
            oracle = polygon_mask(center, rays, mask.shape)
            iou = np.logical_and(mask, oracle).sum() / np.logical_or(mask, oracle).sum()
            self.assertGreater(iou, .95, name)
            shifted = np.zeros_like(mask)
            shifted[1:, 1:] = mask[:-1, :-1]
            c2, r2 = instance_geometry(shifted, {'n_rays': 32})
            p2 = polygon_mask(c2, r2, mask.shape)
            expected = np.zeros_like(oracle)
            expected[1:, 1:] = oracle[:-1, :-1]
            np.testing.assert_array_equal(p2, expected)

    def test_collision_partial_edge_and_empty_targets(self):
        masks = np.zeros((2, 5, 7), np.uint8)
        masks[0, 1, 1] = 1
        masks[1, 2, 2] = 1
        result = _build_numpy_targets([{'masks': masks}], [(5, 7)], (4, 4), {'stride': 4, 'n_rays': 8})
        self.assertEqual(result['indices'].shape, (1, 3))
        self.assertEqual(result['diagnostics']['n_instances'], 2)
        self.assertEqual(result['diagnostics']['n_collisions'], 1)
        self.assertEqual(result['diagnostics']['collision_details'][0]['retained_regression_index'], 0)
        self.assertEqual(float(result['valid'].sum()), 4.)
        self.assertEqual(float(result['foreground'][0, 0, 0, 0]), 2 / 16)
        self.assertEqual(int((result['heatmap'] == 1).sum()), 1)
        edge = np.zeros((1, 5, 7), np.uint8)
        edge[0, 4, 6] = 1
        result = _build_numpy_targets([{'masks': edge}], [(5, 7)], (4, 4), {'stride': 4, 'n_rays': 8})
        np.testing.assert_array_equal(result['indices'], [[0, 1, 1]])
        np.testing.assert_allclose(result['offsets'], [[.125, -.375]])
        np.testing.assert_allclose(result['foreground'][0, 0, 1, 1], 1 / 3)
        np.testing.assert_allclose((result['indices'][0, [2, 1]] + .5 + result['offsets'][0]) * 4, [6.5, 4.5])
        self.assertFalse(result['heatmap'][0, 0, 2:, :].any())
        empty = _build_numpy_targets([{'masks': np.zeros((0, 5, 7), np.uint8)}], [(5, 7)], (4, 4), {'n_rays': 32})
        self.assertEqual(empty['indices'].shape, (0, 3))
        self.assertEqual(empty['offsets'].shape, (0, 2))
        self.assertEqual(empty['rays'].shape, (0, 32))
        self.assertEqual(float(empty['heatmap'].sum()), 0.)
        self.assertEqual(float(empty['foreground'].sum()), 0.)


if __name__ == '__main__':
    unittest.main()
