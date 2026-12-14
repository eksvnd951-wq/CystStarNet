"""Training-set builder: session split respected, train-only augmentation with labels that follow the pixels."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from cyststar_v4 import build_train_set as bt
from cyststar_v4 import session_split as ss

# three sessions (>120 s apart), two photos each; Roboflow-style names
NAMES = ['20261020_150000', '20261020_150030', '20261020_153000', '20261020_153030', '20261020_160000', '20261020_160030']


def make_export(root):
    """Black-letterboxed 64x64 images, one dark square object each; photo 0 also has a box-row artifact."""
    rng = np.random.default_rng(0)
    for i, stem in enumerate(NAMES):
        split = ('train', 'valid', 'test')[i % 3]
        (root / split / 'images').mkdir(parents=True, exist_ok=True)
        (root / split / 'labels').mkdir(parents=True, exist_ok=True)
        a = np.full((64, 64, 3), 200, np.uint8)
        a[:8] = a[-8:] = 0                                   # letterbox bands
        x0, y0 = 10 + 3 * i, 14 + 2 * i                      # asymmetric position so every flip is visible
        a[y0:y0 + 8, x0:x0 + 12] = 40
        a += rng.integers(0, 3, a.shape, dtype=np.uint8)
        name = f'{stem}_jpg.rf.{i:032x}'
        Image.fromarray(a).save(root / split / 'images' / f'{name}.png')
        poly = [(x0, y0), (x0 + 12, y0), (x0 + 12, y0 + 8), (x0, y0 + 8)]
        rows = ['0 ' + ' '.join(f'{v / 64:.6f}' for p in poly for v in p)]
        if i == 0:
            rows.append('1 0.700000 0.700000 0.100000 0.100000')    # box row of a polygon instance
        (root / split / 'labels' / f'{name}.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    (root / 'data.yaml').write_text("nc: 2\nnames: ['CCN', 'FEMALE-CCN']\n", encoding='utf-8')


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.export = self.root / 'export'
        make_export(self.export)
        result = ss.assign_splits(ss.collect_yolo_export(self.export))
        self.splits = self.root / 'splits.json'
        self.splits.write_text(json.dumps(result), encoding='utf-8')
        self.restore = self.root / 'restore.json'
        poly = [[.65, .65], [.75, .65], [.75, .75], [.65, .75]]
        self.restore.write_text(json.dumps([{'stem': NAMES[0], 'line': 2, 'polygon': poly}]), encoding='utf-8')
        self.split_of = {r['file_name']: r['split'] for r in result['images']}

    def tearDown(self):
        self.tmp.cleanup()

    def test_mixed_rows_refused_without_repair(self):
        with self.assertRaisesRegex(ValueError, 'mixed'):
            bt.build(self.export, self.splits, self.root / 'out0', copies=3)

    def test_split_copies_labels_follow_pixels(self):
        out = self.root / 'out'
        m = bt.build(self.export, self.splits, out, copies=3, brightness=20, seed=1, restore_json=self.restore)
        self.assertEqual(m['label_repairs']['changes'][0]['line'], 2)
        sources = {Path(p).name: p for p in self.export.rglob('*.png')}
        for rec in m['files']:
            self.assertEqual(rec['split'], self.split_of[rec['source']])
            img = next((out / rec['file']).parent.glob(Path(rec['file']).name + '.*'))
            lab = out / rec['split'] / 'labels' / (Path(rec['file']).name + '.txt')
            rows = [l.split() for l in lab.read_text().splitlines()]
            self.assertTrue(all(len(r) > 5 for r in rows))     # no box rows left
            a = np.asarray(Image.open(img).convert('L'), float)
            if rec['copy'] == 0:
                self.assertEqual(img.read_bytes(), Path(sources[rec['source']]).read_bytes())
            else:
                self.assertEqual(rec['split'], 'train')
                self.assertLessEqual(abs(rec['offset']), 20)
            # the dark square's pixel centroid must sit at the first polygon's centre
            inside = a[8:-8] < 120 + max(rec['offset'], 0)
            ys, xs = np.nonzero(inside)
            xy = np.asarray(rows[0][1:], float).reshape(-1, 2) * 64
            self.assertAlmostEqual(xs.mean() + .5, xy[:, 0].mean(), delta=1.0)
            self.assertAlmostEqual(ys.mean() + 8.5, xy[:, 1].mean(), delta=1.0)
        self.assertTrue(any(r['hflip'] for r in m['files']) and any(r['vflip'] for r in m['files']))
        n = {s: sum(r['split'] == s for r in m['files']) for s in ss.SPLITS}
        n_src = {s: sum(v == s for v in self.split_of.values()) for s in ss.SPLITS}
        self.assertEqual(n['train'], 3 * n_src['train'])
        self.assertEqual((n['valid'], n['test']), (n_src['valid'], n_src['test']))
        self.assertTrue((out / 'data.yaml').exists() and (out / 'manifest.json').exists())
        with self.assertRaises(FileExistsError):
            bt.build(self.export, self.splits, out)


if __name__ == '__main__':
    unittest.main()
