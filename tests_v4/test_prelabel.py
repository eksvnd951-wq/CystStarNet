"""Pre-label polygons read back through the V2 label parser/rasteriser reproduce the masks."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from cyststar_v2.data import _rasterize, _read_polygons
from cyststar_v4 import prelabel


def blob(shape, center, axes, angle=0):
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 1, -1)
    return mask.astype(bool)


def rle(mask):
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    encoded['counts'] = encoded['counts'].decode('ascii')
    return encoded


def iou(a, b):
    return float((a & b).sum()) / float((a | b).sum())


class PrelabelTests(unittest.TestCase):
    def test_round_trip_through_the_v2_reader(self):
        shape = (240, 320)
        masks = [blob(shape, (80, 90), (18, 12), 20), blob(shape, (200, 150), (22, 15), -35)]
        with tempfile.TemporaryDirectory() as directory:
            summary = prelabel.write_prelabels(
                [{'file_name': 'a.jpg', 'segmentation': rle(m), 'score': .9} for m in masks] +
                [{'file_name': 'a.jpg', 'segmentation': rle(blob(shape, (40, 40), (8, 8))), 'score': .2}],
                {'a.jpg': (320, 240), 'empty.jpg': (320, 240)}, directory, threshold=.5)
            self.assertEqual(summary['n_prelabels'], 2)
            polygons = _read_polygons(Path(directory) / 'labels' / 'a.txt')
            restored = _rasterize(polygons, 240, 320).astype(bool)
            for original in masks:
                self.assertGreater(max(iou(original, r) for r in restored), .9)
            self.assertEqual((Path(directory) / 'labels' / 'empty.txt').read_text(encoding='utf-8'), '')
            self.assertIn('names: ["cyst", "female"]', (Path(directory) / 'data.yaml').read_text(encoding='utf-8'))

    def test_letterbox_predictions_map_back_to_the_original_photo(self):
        original = (800, 600)                                  # width, height (4:3 like the phone photos)
        target = 320
        truth = blob((600, 800), (520, 140), (40, 26), 15)     # in the original photo
        scale, pad_x, pad_y = prelabel.letterbox_geometry(original, target)
        self.assertEqual((scale, pad_x, pad_y), (.4, 0., 40.))
        letterbox = np.zeros((target, target), np.uint8)
        resized = cv2.resize(truth.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST)
        letterbox[40:280, :] = resized
        points = np.array([[10., 20.], [300., 50.]])
        np.testing.assert_allclose(prelabel.letterbox_to_original(prelabel.original_to_letterbox(points, original, target),
                                                                  original, target), points)
        with tempfile.TemporaryDirectory() as directory:
            prelabel.write_prelabels([{'file_name': 'p.jpg', 'segmentation': rle(letterbox.astype(bool)), 'score': .8}],
                                     {'p.jpg': original}, directory, letterbox_target=target)
            restored = _rasterize(_read_polygons(Path(directory) / 'labels' / 'p.txt'), 600, 800).astype(bool)
            self.assertGreater(iou(truth, restored[0]), .85)

    def test_degenerate_and_unknown_inputs(self):
        tiny = np.zeros((20, 20), bool)
        tiny[5, 5] = True
        self.assertIsNone(prelabel.mask_to_polygon(tiny))
        self.assertIsNone(prelabel.mask_to_polygon(np.zeros((20, 20), bool)))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'without a size'):
                prelabel.write_prelabels([{'file_name': 'x.jpg', 'segmentation': rle(tiny), 'score': 1.}], {}, directory)
            summary = prelabel.write_prelabels([{'file_name': 'x.jpg', 'segmentation': rle(tiny), 'score': 1.}],
                                               {'x.jpg': (20, 20)}, directory)
            self.assertEqual((summary['n_prelabels'], summary['skipped_degenerate']), (0, 1))
            self.assertEqual(json.loads((Path(directory) / 'prelabel_summary.json').read_text(encoding='utf-8'))['n_images'], 1)


if __name__ == '__main__':
    unittest.main()
