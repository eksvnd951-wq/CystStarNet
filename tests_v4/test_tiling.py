"""Tiles cover the photo, cores partition it, merged tile predictions equal whole-photo predictions, COCO scoring."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from cyststar_v4 import tiling as tl


def ellipse(cx, cy, a, b, n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + a * np.cos(t), cy + b * np.sin(t)]


class GridTests(unittest.TestCase):
    def test_starts_and_cores_partition_the_photo(self):
        self.assertEqual(tl.axis_starts(2048, 1024, 256), [0, 768, 1024])
        self.assertEqual(tl.axis_starts(1536, 1024, 256), [0, 512])
        self.assertEqual(tl.axis_starts(900, 1024, 256), [0])
        grid = tl.tile_grid(2048, 1536, 1024, 256)
        self.assertEqual(len(grid), 6)
        self.assertEqual(tl.owner_margin(grid), 128)
        rng = np.random.default_rng(0)
        for x, y in rng.uniform([0, 0], [2048, 1536], (5000, 2)):
            owners = [t for t in grid if t['core'][0] <= x < t['core'][2] and t['core'][1] <= y < t['core'][3]]
            self.assertEqual(len(owners), 1)
            t = owners[0]
            self.assertTrue(t['x0'] <= x < t['x1'] and t['y0'] <= y < t['y1'])
        with self.assertRaises(ValueError):
            tl.axis_starts(100, 64, 64)

    def test_clip_polygon(self):
        sq = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float)
        self.assertAlmostEqual(tl.polygon_area(tl.clip_polygon(sq, 0, 0, 100, 100)), 100.)
        self.assertAlmostEqual(tl.polygon_area(tl.clip_polygon(sq + 50, 0, 0, 100, 100)), 400.)
        self.assertEqual(len(tl.clip_polygon(sq + 500, 0, 0, 100, 100)), 0)

    def test_tile_labels_keep_visible_part_only(self):
        grid = tl.tile_grid(2048, 1536, 1024, 256)
        obj = (1, ellipse(1000, 300, 40, 25))            # straddles x = 1024 (tile 0 edge)
        rows, kept, dropped = tl.tile_labels([obj], grid[0], min_visible=.3)
        self.assertEqual((kept, dropped), (1, 0))       # x 960..1040: 80% inside tile 0
        xy = np.asarray(rows[0][1:], float).reshape(-1, 2)
        self.assertTrue((xy >= 0).all() and (xy <= 1).all())
        far = (0, ellipse(1020, 300, 40, 25))            # only a sliver inside tile 0 (x 980..1060 -> 55%)
        self.assertEqual(tl.tile_labels([far], grid[0], min_visible=.6)[1:], (0, 1))


class MergeAndScoreTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.W, self.H = 2048, 1536
        self.objects = [(int(rng.integers(0, 2)), ellipse(*rng.uniform([30, 30], [2018, 1506]), 28, 18))
                        for _ in range(150)]
        self.grid = tl.tile_grid(self.W, self.H, 1024, 256)

    def per_tile_predictions(self, objects):
        """What a perfect model sees in each tile: every object cut by the tile, at its clipped outline."""
        out = []
        for t in self.grid:
            dets = []
            for k, (cls, poly) in enumerate(objects):
                c = tl.clip_polygon(poly, t['x0'], t['y0'], t['x1'], t['y1'])
                if len(c) >= 3:
                    dets.append({'cls': cls, 'score': .9 - k * 1e-4, 'polygon': c - [t['x0'], t['y0']]})
            out.append(dets)
        return out

    def test_merge_returns_each_object_once_and_whole(self):
        merged = tl.merge_tile_predictions(self.per_tile_predictions(self.objects), self.grid)
        self.assertEqual(len(merged), len(self.objects))
        for cls, poly in self.objects:
            c = (poly.min(0) + poly.max(0)) / 2
            match = [d for d in merged if np.linalg.norm((d['polygon'].min(0) + d['polygon'].max(0)) / 2 - c) < 1]
            self.assertEqual(len(match), 1)
            self.assertAlmostEqual(tl.polygon_area(match[0]['polygon']), tl.polygon_area(poly), delta=1e-6)

    def test_coco_scores(self):
        gt = [(c, p) for c, p in self.objects]
        perfect = [{'cls': c, 'score': .9, 'polygon': p} for c, p in self.objects]
        images = [{'id': 1, 'width': self.W, 'height': self.H, 'gt': gt, 'dets': perfect}]
        r = tl.coco_evaluate(images, ['CCN', 'FEMALE-CCN'])
        for kind in ('segm', 'bbox'):
            self.assertAlmostEqual(r[kind]['mAP50_95'], 1.0, places=6)
        shifted = [{'cls': c, 'score': .9, 'polygon': p + [9, 0]} for c, p in self.objects]
        r2 = tl.coco_evaluate([dict(images[0], dets=shifted)], ['CCN', 'FEMALE-CCN'])
        self.assertGreater(r2['segm']['mAP50'], .99)
        self.assertLess(r2['segm']['mAP75'], .5)
        swapped = [{'cls': 1 - c, 'score': .9, 'polygon': p} for c, p in self.objects]
        r3 = tl.coco_evaluate([dict(images[0], dets=swapped)], ['CCN', 'FEMALE-CCN'])
        self.assertAlmostEqual(r3['segm']['mAP50'], 0., places=6)
        th = tl.count_thresholds(images, ['CCN', 'FEMALE-CCN'])
        errs = tl.count_errors(images, ['CCN', 'FEMALE-CCN'], th)
        self.assertEqual(errs['CCN']['MAE'], 0.)

    def test_tile_dataset_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'full'
            for split in ('train', 'valid', 'test'):
                (root / split / 'images').mkdir(parents=True)
                (root / split / 'labels').mkdir(parents=True)
            Image.new('RGB', (self.W, self.H), (200, 200, 200)).save(root / 'valid' / 'images' / 'p.jpg')
            rows = [' '.join([str(c)] + [f'{v:.6f}' for v in (p / [self.W, self.H]).ravel()]) for c, p in self.objects]
            (root / 'valid' / 'labels' / 'p.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
            (root / 'data.yaml').write_text("nc: 2\nnames: ['CCN', 'FEMALE-CCN']\n", encoding='utf-8')
            m = tl.build_tile_dataset(root, Path(tmp) / 'tiles', tile=1024, overlap=256, min_visible=.3)
            self.assertEqual(m['counts']['valid']['tiles'], 6)
            self.assertGreaterEqual(m['counts']['valid']['labels'], len(self.objects))
            self.assertIn('names: ["CCN", "FEMALE-CCN"]', (Path(tmp) / 'tiles' / 'data.yaml').read_text(encoding='utf-8'))
            with Image.open(next((Path(tmp) / 'tiles' / 'valid' / 'images').glob('*_t5_*.jpg'))) as im:
                self.assertEqual(im.size, (1024, 1024))


if __name__ == '__main__':
    unittest.main()
