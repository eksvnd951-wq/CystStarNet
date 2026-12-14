"""Paper white field, illumination-corrected object colour and the cyst/female colour classifier."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cyststar_v4 import ccn_colour as cc
from tests_v4.synthetic import CYST_RGB, FEMALE_RGB, PAPER_RGB, write_two_class_dataset


W, H, GAIN = 1024, 768, (.65, 1.)           # 16 x 12 paper blocks, like a down-scaled original photo
DIM_X, BRIGHT_X = 200, 824


def light_at(xx):
    return GAIN[0] + (GAIN[1] - GAIN[0]) * (xx + .5) / W


def lit_photo():
    """Paper with a left-to-right illumination gradient and two copies of each object colour (dim and bright)."""
    yy, xx = np.mgrid[:H, :W]
    light = light_at(xx)
    rgb = np.asarray(PAPER_RGB, float)[None, None] * light[..., None]
    objects = np.zeros((H, W), bool)
    disks = {}
    for name, colour, cy in (('cyst', CYST_RGB, 250), ('female', FEMALE_RGB, 520)):
        for cx in (DIM_X, BRIGHT_X):
            disk = (xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2 <= 30 ** 2
            rgb[disk] = np.asarray(colour, float) * light[disk][:, None]
            objects |= disk
            disks[(name, cx)] = disk
    return np.clip(rgb, 0, 255).astype(np.uint8), objects, disks


def crop_of(mask):
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return mask[y0:y1, x0:x1], (x0, y0, x1, y1)


class ColourTests(unittest.TestCase):
    def test_lab_reference_points(self):
        self.assertTrue(np.allclose(cc.srgb_to_lab(np.array([1., 1., 1.])), [100, 0, 0], atol=.05))
        self.assertTrue(np.allclose(cc.srgb_to_lab(np.array([0., 0., 0.])), [0, 0, 0], atol=1e-6))

    def test_paper_field_follows_the_illumination(self):
        rgb, objects, _ = lit_photo()
        a, field, _ = cc.photo_reference(rgb, objects)
        _, xx = np.mgrid[:H, :W]
        truth = np.asarray(PAPER_RGB, float)[None, None] * light_at(xx)[..., None] / 255
        inner = (slice(64, H - 64), slice(64, W - 64))             # the outermost blocks are extrapolated
        relative = np.abs(field[inner] - truth[inner]) / truth[inner]
        self.assertLess(relative.max(), .03)

    def test_flat_field_colour_removes_the_gradient_raw_does_not(self):
        rgb, objects, disks = lit_photo()
        context = cc.photo_reference(rgb, objects)
        for name in ('cyst', 'female'):
            dim, bright = (cc.object_features(context, *crop_of(disks[(name, cx)])) for cx in (DIM_X, BRIGHT_X))
            self.assertLess(abs(dim[0] - bright[0]), 2.5, name)      # flat-field L*
            self.assertGreater(abs(dim[3] - bright[3]), 5, name)     # raw L* follows the light
        cyst = cc.object_features(context, *crop_of(disks[('cyst', DIM_X)]))
        female = cc.object_features(context, *crop_of(disks[('female', DIM_X)]))
        self.assertGreater(female[0] - cyst[0], 25)

    def test_tiny_or_saturated_objects_are_skipped(self):
        rgb, objects, _ = lit_photo()
        context = cc.photo_reference(rgb, objects)
        self.assertGreater(cc.min_pixels(W), 4)
        dot = np.ones((2, 2), bool)                                  # 4 px < 5 px at 640 width scaled to 1024
        self.assertIsNone(cc.object_features(context, dot, (100, 100, 102, 102)))
        white = np.full_like(rgb, 255)                               # every pixel clipped
        self.assertIsNone(cc.object_features(cc.photo_reference(white, objects), np.ones((40, 40), bool),
                                             (100, 100, 140, 140)))

    def test_classifier_fit_predict_and_json(self):
        rng = np.random.default_rng(0)
        cyst = rng.normal([55, 25, 45, 50, 20, 40], 3, (60, 6))
        female = rng.normal([92, 2, 12, 88, 1, 10], 3, (60, 6))
        x = np.vstack([cyst, female])
        y = np.r_[np.ones(60), np.zeros(60)]
        groups = np.arange(120) // 4
        model = cc.ColourClassifier.fit(x, y, groups=groups)
        self.assertGreater(model.report['cv_auc_grouped_by_photo'], .99)
        p = model.p_cyst(list(x) + [None])
        self.assertTrue((p[:60] > .9).all() and (p[60:120] < .1).all())
        self.assertAlmostEqual(p[-1], .5)                            # unmeasurable -> train prior
        again = cc.ColourClassifier.from_json(json.loads(json.dumps(model.to_json())))
        self.assertTrue(np.allclose(again.p_cyst(list(x)), p[:120]))

    def test_rle_and_polygon_crops_agree(self):
        from pycocotools import mask as mask_utils
        polygon = np.array([[20, 10], [60, 14], [50, 40], [18, 35]], float)
        crop, box = cc.polygon_crop(polygon, 80, 60)
        full = np.zeros((60, 80), np.uint8)
        full[box[1]:box[3], box[0]:box[2]] = crop
        rle = mask_utils.encode(np.asfortranarray(full))
        rle['counts'] = rle['counts'].decode('ascii')
        crop2, box2 = cc.rle_crop(rle)
        canvas = np.zeros((60, 80), bool)
        canvas[box2[1]:box2[3], box2[0]:box2[2]] = crop2
        self.assertTrue((canvas == full.astype(bool)).all())
        self.assertTrue((cc.union_of_rles([rle], 60, 80) == full.astype(bool)).all())

    def test_gt_table_on_synthetic_photos_separates_the_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = [f'p{k}.png' for k in range(8)]
            root = write_two_class_dataset(Path(tmp) / 'data', {'train': names}, size=128, seed=1)
            x, y, groups, skipped = cc.gt_colour_table(root, 'train')
            self.assertEqual(skipped, 0)
            self.assertEqual(len(x), len(y))
            self.assertTrue(0 < y.sum() < len(y))
            model = cc.ColourClassifier.fit(x, y, groups=groups)
            self.assertGreater(model.report['train_auc'], .99)


if __name__ == '__main__':
    unittest.main()
