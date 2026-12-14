"""Outcome matching, counting threshold, configuration names and the files of the result gallery."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cyststar_v4 import ccn_gallery as cg
from cyststar_v4 import tiling as tl


def square(x0, y0, side=20):
    return np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], float)


def rle(polygon, height=100, width=120):
    encoded = tl.polygon_rle(polygon, height, width)
    encoded['counts'] = encoded['counts'].decode('ascii')
    return encoded


A, B, C, EMPTY = square(10, 10), square(50, 10), square(80, 60), square(95, 10)
GT = [(0, A), (1, B), (1, C), (0, np.array([[5, 5], [6, 6]], float))]       # the last label has no area
DETS = [{'cls': 0, 'score': .9, 'rle': rle(A), 'p_cyst': .95},            # correct
        {'cls': 0, 'score': .8, 'rle': rle(B), 'p_cyst': .7},             # swapped: label is female
        {'cls': 1, 'score': .7, 'rle': rle(EMPTY), 'p_cyst': .2},         # extra: no label there
        {'cls': 1, 'score': .6, 'rle': rle(A), 'p_cyst': .1},             # extra: A is already taken
        {'cls': 1, 'score': .3, 'rle': rle(C), 'p_cyst': .1}]             # below the threshold: C is missed
THRESHOLDS = {'CCN': .5, 'FEMALE-CCN': .5}


class MatchingTests(unittest.TestCase):
    def test_counted_uses_the_threshold_of_each_class(self):
        self.assertEqual(len(cg.counted(DETS, THRESHOLDS)), 4)
        self.assertEqual(len(cg.counted(DETS, {'CCN': .85, 'FEMALE-CCN': .1})), 4)

    def test_outcomes_and_missed_labels(self):
        rows, missed = cg.match(cg.counted(DETS, THRESHOLDS), GT, 100, 120)
        self.assertEqual([r['outcome'] for r in rows], ['correct', 'swapped', 'extra', 'extra'])
        self.assertEqual([r['label'] for r in rows], [0, 1, None, None])
        self.assertEqual(rows[1]['label_cls'], 1)
        self.assertAlmostEqual(rows[0]['iou'], 1.)
        self.assertEqual(missed, [2])
        self.assertEqual(cg.match([], GT, 100, 120), ([], [0, 1, 2]))

    def test_crop_tile_at_the_photo_border(self):
        rgb = np.full((60, 80, 3), 200, np.uint8)                     # no pixel of the photo has the padding grey
        box = (0, 0, 20, 20)                                          # object in the corner: the window leaves the photo
        self.assertTrue((cg.crop_tile(rgb, [], box, (0, 0, 0), size=32) == 128).any())
        self.assertTrue((cg.crop_tile(rgb, [], box, (0, 0, 0), size=32, clamp=True) == 200).all())

    def test_configuration_names(self):
        self.assertEqual(cg.parse_config('A_full_refined_soft'), ('A', 'full', 'refined', 'soft'))
        self.assertEqual(cg.parse_config('B_tiled_coarse'), ('B', 'tiled', 'coarse', None))
        for bad in ('A_full_refined', 'B_full_refined_soft', 'A_half_refined_soft', 'C_full_coarse'):
            with self.assertRaises(ValueError):
                cg.parse_config(bad)
        report = {'rows': [{'config': 'A_full_coarse_hard', 'mask_mAP50_95': .6},
                           {'config': 'B_full_coarse', 'mask_mAP50_95': .7},
                           {'config': 'A_tiled_refined_dual', 'mask_mAP50_95': .65}]}
        self.assertEqual(cg.best_configs(report), ['A_tiled_refined_dual', 'B_full_coarse'])


class SavedPredictionTests(unittest.TestCase):
    def test_round_trip_keeps_scores_masks_and_labels(self):
        polygon_det = {'cls': 1, 'score': .5, 'polygon': square(30, 30)}
        images = [{'id': 1, 'file': 'p.png', 'width': 120, 'height': 100, 'gt': GT, 'dets': DETS + [polygon_det]}]
        with tempfile.TemporaryDirectory() as tmp:
            cg.save_predictions(Path(tmp) / 'x.json.gz', 'A_full_refined_soft', images, {'device': 'cpu'})
            payload, loaded = cg.load_predictions(Path(tmp) / 'x.json.gz')
        self.assertEqual((payload['config'], payload['device']), ('A_full_refined_soft', 'cpu'))
        self.assertEqual(tl.coco_evaluate(loaded, ['CCN', 'FEMALE-CCN'])['segm'],
                         tl.coco_evaluate(images, ['CCN', 'FEMALE-CCN'])['segm'])
        self.assertEqual([d.get('p_cyst') for d in loaded[0]['dets']], [d.get('p_cyst') for d in images[0]['dets']])


class SourceCheckTests(unittest.TestCase):
    def test_posix_fingerprint_changes_only_the_separator(self):
        from cyststar_v3.engine import source_fingerprint
        native, posix = source_fingerprint()['files'], cg.posix_source_fingerprint()['files']
        self.assertEqual({k.replace('\\', '/'): v for k, v in native.items()}, posix)
        self.assertTrue(all('\\' not in k and k.startswith(('cyststar_v2/', 'cyststar_v3/')) for k in posix))


class GalleryFileTests(unittest.TestCase):
    def test_overlay_sheets_and_table(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rgb = np.random.default_rng(0).integers(0, 255, (100, 120, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(tmp / 'p.png')
            images = [{'id': 1, 'file': 'p.png', 'width': 120, 'height': 100, 'gt': GT, 'dets': DETS}]
            outcomes = cg.write_gallery('A_full_refined_soft', images, THRESHOLDS, tmp, tmp / 'out', log=lambda m: None)
            self.assertEqual(outcomes, {'correct': {'CCN': 1}, 'swapped': {'CCN': 1}, 'extra': {'FEMALE-CCN': 2},
                                        'missed': {'FEMALE-CCN': 1}})
            with Image.open(tmp / 'out' / 'overlays' / 'p.jpg') as overlay:
                self.assertEqual(overlay.width, 120)
                self.assertGreater(overlay.height, 100)                     # header band above the photo
            sheets = sorted(p.name for p in (tmp / 'out').glob('sheet_*.jpg'))
            self.assertEqual(sheets, ['sheet_correct_C_1.jpg', 'sheet_extra_1.jpg', 'sheet_missed_F_1.jpg',
                                      'sheet_swapped_predC_labelF_1.jpg'])
            with open(tmp / 'out' / 'objects.csv', encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r['id'] for r in rows], ['1', '2', '3', '4', '5'])
            self.assertEqual([r['outcome'] for r in rows], ['correct', 'swapped', 'extra', 'extra', 'missed'])
            self.assertEqual(rows[-1]['label_class'], 'FEMALE-CCN')
            self.assertEqual((rows[0]['x_pct'], rows[0]['y_pct']), ('16.67', '20.0'))
            self.assertTrue(all(r['sheet'].startswith('sheet_') for r in rows))


if __name__ == '__main__':
    unittest.main()
