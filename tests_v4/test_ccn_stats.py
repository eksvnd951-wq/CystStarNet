"""Photo-level COCO AP terms reproduce pycocotools; bootstrap, count agreement and outcome helpers."""
import unittest

import numpy as np

from cyststar_v4 import ccn_stats as st
from cyststar_v4 import tiling as tl
from tests_v4.test_ccn_gallery import DETS, GT, THRESHOLDS

NAMES = ['CCN', 'FEMALE-CCN']


def blob(rng, cx, cy, r):
    angles = np.sort(rng.uniform(0, 2 * np.pi, 9))
    radii = r * rng.uniform(.7, 1.2, 9)
    return np.stack([cx + radii * np.cos(angles), cy + radii * np.sin(angles)], 1)


def synthetic_photos(n=5, seed=3, false_positives=6):
    """Photos with labels of both classes, near-miss and shifted detections, false positives and tied scores."""
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        gt, dets = [], []
        for _ in range(rng.integers(3, 9)):
            cls = int(rng.random() < .3)
            poly = blob(rng, rng.uniform(15, 105), rng.uniform(15, 85), rng.uniform(5, 12))
            gt.append((cls, poly))
            for _ in range(rng.integers(0, 3)):                     # 0-2 detections per label, some off-class
                shift = rng.normal(0, 2.5, 2)
                dets.append({'cls': cls if rng.random() < .8 else 1 - cls,
                             'score': float(np.round(rng.random(), 1)), 'polygon': poly * rng.uniform(.85, 1.15) + shift})
        for _ in range(rng.integers(0, false_positives)):           # false positives
            dets.append({'cls': int(rng.integers(0, 2)), 'score': float(np.round(rng.random(), 1)),
                         'polygon': blob(rng, rng.uniform(10, 110), rng.uniform(10, 90), rng.uniform(4, 10))})
        images.append({'id': i + 1, 'file': f'{i}.png', 'width': 120, 'height': 100, 'gt': gt, 'dets': dets})
    return images


def coco_numbers(report):
    segm = report['segm']
    out = {'mAP50': segm['mAP50'], 'mAP75': segm['mAP75'], 'mAP50_95': segm['mAP50_95']}
    for name in NAMES:
        out[f'{name}_AP50'] = segm['per_class'][name]['AP50']
        out[f'{name}_AP50_95'] = segm['per_class'][name]['AP50_95']
    return out


class CocoTermTests(unittest.TestCase):
    def test_all_photos_reproduce_pycocotools(self):
        # COCOeval sorts maxDets ([1, 10, m]), so the cut is tested at 10 with photos holding up to 40 false positives
        for seed, max_dets, false_positives in ((3, 100, 6), (7, 10, 40)):
            images = synthetic_photos(seed=seed, false_positives=false_positives)
            if max_dets == 10:
                self.assertTrue(any(sum(d['cls'] == 0 for d in im['dets']) > 10 for im in images))
            mine = st.summary(st.per_image_terms(images, 2, max_dets=max_dets), range(len(images)), NAMES)
            reference = coco_numbers(tl.coco_evaluate(images, NAMES, max_dets=max_dets))
            for key, value in reference.items():
                if key == 'mAP50_95' and max_dets != 100:          # COCOeval's stats[0] exists only for maxDets 100
                    continue
                self.assertAlmostEqual(mine[key], value, places=12, msg=(seed, key))

    def test_a_resample_with_repeats_equals_coco_on_copied_photos(self):
        images = synthetic_photos(seed=11)
        photos = [0, 0, 2, 4, 4, 4]
        mine = st.summary(st.per_image_terms(images, 2), photos, NAMES)
        copies = [{**images[k], 'id': n + 1} for n, k in enumerate(photos)]
        reference = coco_numbers(tl.coco_evaluate(copies, NAMES))
        for key, value in reference.items():
            self.assertAlmostEqual(mine[key], value, places=12, msg=key)

    def test_bootstrap_uses_the_same_resamples_for_every_model(self):
        images = synthetic_photos(seed=5)
        terms = st.per_image_terms(images, 2)
        boot = st.bootstrap({'a': terms, 'b': terms}, len(images), NAMES, n_boot=50, seed=1)
        self.assertTrue(np.array_equal(boot['a']['mAP50_95'], boot['b']['mAP50_95']))
        diff = st.paired_difference(boot['a']['mAP50'], boot['b']['mAP50'], .5, .5)
        self.assertEqual(diff['ci95'], [0., 0.])
        lo, hi = st.interval(boot['a']['mAP50'])
        self.assertLessEqual(lo, hi)


class CountAndOutcomeTests(unittest.TestCase):
    def test_count_agreement(self):
        perfect = st.count_agreement([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertAlmostEqual(perfect['ccc'], 1.)
        self.assertAlmostEqual(perfect['slope'], 1.)
        self.assertEqual((perfect['mae'], perfect['bias']), (0., 0.))
        shifted = st.count_agreement([1, 2, 3, 4], [2, 3, 4, 5])
        self.assertAlmostEqual(shifted['pearson_r'], 1.)
        self.assertAlmostEqual(shifted['bias'], 1.)
        self.assertLess(shifted['ccc'], 1.)
        self.assertAlmostEqual(shifted['loa95'][0], 1.)

    def test_deming_and_holm(self):
        x = np.array([1., 2., 3., 4., 5.])
        slope, intercept = st.deming(x, 2 * x + 1)
        self.assertAlmostEqual(slope, 2.)
        self.assertAlmostEqual(intercept, 1.)
        noisy = st.deming_bootstrap(x, 2 * x + 1 + np.array([.1, -.1, .1, -.1, 0]), n_boot=200)
        self.assertLessEqual(noisy['deming_slope_ci95'][0], noisy['deming_slope'])
        self.assertEqual([round(p, 6) for p in st.holm([.01, .04, .03])], [.03, .06, .06])

    def test_wilson_interval(self):
        lo, hi = st.wilson(5, 10)
        self.assertAlmostEqual(lo, .2366, places=4)
        self.assertAlmostEqual(hi, .7634, places=4)

    def test_label_outcomes_and_confusion(self):
        image = {'id': 1, 'file': 'p.png', 'width': 120, 'height': 100, 'gt': GT, 'dets': DETS}
        rows, confusion = st.label_outcomes([image], THRESHOLDS, NAMES)
        self.assertEqual([(r['cls'], r['found'], r['found_right_class']) for r in rows],
                         [(0, True, True), (1, True, False), (1, False, False)])
        self.assertEqual(confusion, {('CCN', 'CCN'): 1, ('FEMALE-CCN', 'CCN'): 1, ('FEMALE-CCN', 'missed'): 1,
                                     ('background', 'FEMALE-CCN'): 2})
        counts = st.photo_counts([image], THRESHOLDS, NAMES)
        self.assertEqual(counts, [([2, 2], [2, 2])])


if __name__ == '__main__':
    unittest.main()
