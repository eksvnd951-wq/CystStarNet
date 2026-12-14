"""The geometry behind the exploratory small-object look (``tools/ccn_small_object_angles.py``)."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ccn_small_object_angles as so                                 # noqa: E402


def disc(radius, size=41):
    y, x = np.mgrid[:size, :size] - size // 2
    return x * x + y * y <= radius * radius


class SmallObjectAnglesTests(unittest.TestCase):
    def test_reads_predictions_of_valid_only(self):
        self.assertEqual(so.SPLIT, 'valid')

    def test_same_mask_has_no_boundary_distance(self):
        a = disc(10)
        self.assertEqual(so.boundary_distances(a, a), (0., 0.))

    def test_boundary_distance_of_a_ring_is_its_width(self):
        mean, far = so.boundary_distances(disc(10), disc(13))
        self.assertAlmostEqual(mean, 3., delta=.5)
        self.assertAlmostEqual(far, 3., delta=1.)

    def test_axes_of_a_disc_and_of_an_ellipse(self):
        long_axis, short_axis = so.axes(disc(10))
        self.assertAlmostEqual(long_axis, 20.5, delta=1.)
        self.assertAlmostEqual(short_axis, 20.5, delta=1.)
        y, x = np.mgrid[:61, :61] - 30
        long_axis, short_axis = so.axes((x / 20.) ** 2 + (y / 8.) ** 2 <= 1)
        self.assertAlmostEqual(long_axis, 40.5, delta=1.5)
        self.assertAlmostEqual(short_axis, 16.5, delta=1.5)

    def test_neighbour_distance_counts_from_adjacent_as_one(self):
        canvas = np.zeros((20, 40), np.int32)
        canvas[5:10, 5:10] = 1
        canvas[5:10, 10:15] = 2                                      # shares a border with 1
        canvas[5:10, 30:35] = 3                                      # 15 empty pixels after 2
        self.assertEqual(so.neighbour_distance(canvas, 1, (5, 5, 10, 10), 20), 1.)
        self.assertEqual(so.neighbour_distance(canvas, 3, (30, 5, 35, 10), 20), 16.)
        self.assertEqual(so.neighbour_distance(canvas, 3, (30, 5, 35, 10), 5), float('inf'))

    def test_masks_from_different_boxes_land_on_one_grid(self):
        a, b = so.on_one_grid((np.ones((2, 2), bool), (10, 10, 12, 12)), (np.ones((2, 2), bool), (11, 11, 13, 13)))
        self.assertEqual(a.shape, (7, 7))
        self.assertEqual(int((a & b).sum()), 1)

    def test_outline_filled_gives_back_the_mask_the_outline_was_traced_from(self):
        import cv2
        from pycocotools import mask as mu
        from cyststar_v4 import tiling as tl
        mask = np.zeros((60, 80), np.uint8)
        mask[10:51, 20:61] = disc(20).astype(np.uint8)
        contour = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0][:, 0].astype(float)
        stored = {'cls': 0, 'score': .9, 'polygon': contour}
        filled = so.outline_filled(stored, 60, 80)
        self.assertNotIn('polygon', filled)
        self.assertTrue(np.array_equal(mu.decode(tl.det_rle(filled, 60, 80)), mask))
        as_corners = mu.decode(tl.polygon_rle(contour, 60, 80))       # what the reports do with the same vertices
        self.assertLess(int(as_corners.sum()), int(mask.sum()))
        self.assertIs(so.outline_filled(filled, 60, 80), filled)      # a detection that carries a mask is left alone
        with self.assertRaises(SystemExit):
            so.outline_filled({'cls': 0, 'score': .9, 'polygon': contour + .25}, 60, 80)

    def test_mean_difference_resamples_photos(self):
        photo = np.array([0, 0, 1, 1, 2])
        resamples = np.array([[0, 1, 2], [0, 0, 0], [2, 2, 2]])
        out = so.mean_difference([1, 1, 0, 0, 1], [0, 0, 0, 0, 1], photo, resamples)
        self.assertAlmostEqual(out['difference'], .4)
        self.assertEqual(out['n'], 5)
        self.assertLessEqual(out['ci95'][0], out['ci95'][1])


if __name__ == '__main__':
    unittest.main()
