"""Colour calibration, gradient projection and morphometrics against synthetic scenes with known truth."""
import json
import math
import unittest

import cv2
import numpy as np

from cyststar_v4 import traits


def ellipse_mask(shape, center, axes, angle=0.):
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, (int(center[0]), int(center[1])), (int(axes[0]), int(axes[1])), angle, 0, 360, 1, -1)
    return mask.astype(bool)


def lemon_mask(shape, center, axes, cap, sides=(1, -1)):
    """Ellipse along x with triangular caps (neck / vulval cone) at the chosen poles."""
    mask = ellipse_mask(shape, center, axes).astype(np.uint8)
    cx, cy = center
    a, b = axes
    for sign in sides:
        tip = (cx + sign * (a + cap), cy)
        top, bottom = (cx + sign * (a - 8), cy - int(b * .5)), (cx + sign * (a - 8), cy + int(b * .5))
        cv2.fillPoly(mask, [np.array([tip, top, bottom], np.int32)], 1)
    return mask.astype(bool)


def delta_e(first, second):
    return float(np.linalg.norm(np.asarray(first, float) - np.asarray(second, float)))


def render(reflectance, gains=(1., 1., 1.), exposure=1., vignette=0., radius=None):
    """Linear reflectance scene -> camera sRGB uint8 with a colour cast, exposure and a circular vignetted field."""
    h, w = reflectance.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    radius = radius or min(h, w) / 2 - 4
    r = np.hypot(xx + .5 - w / 2, yy + .5 - h / 2) / radius
    light = np.where(r <= 1, 1 - vignette * r ** 2, .02)
    linear = reflectance * np.asarray(gains, np.float32) * exposure * light[..., None]
    linear = np.clip(linear, 0, 1)
    srgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - .055)
    return np.clip(np.rint(srgb * 255), 0, 255).astype(np.uint8)


BROWN = np.array([.20, .10, .05], np.float32)
PALE = np.array([.62, .55, .30], np.float32)


class ColourTests(unittest.TestCase):
    def scene(self):
        h = w = 400
        reflectance = np.full((h, w, 3), .80, np.float32)
        centre = ellipse_mask((h, w), (200, 200), (14, 10))
        edge = ellipse_mask((h, w), (200 + int(.72 * 196), 200), (14, 10))
        pale = ellipse_mask((h, w), (120, 130), (12, 9))
        for mask, colour in ((centre, BROWN), (edge, BROWN), (pale, PALE)):
            reflectance[mask] = colour
        return reflectance, centre, edge, pale

    def test_cast_exposure_and_vignetting_are_removed(self):
        reflectance, centre, edge, pale = self.scene()
        truth_brown = traits.linear_to_lab(BROWN[None])[0]
        truth_pale = traits.linear_to_lab(PALE[None])[0]
        results = {}
        for name, gains, exposure in (('warm', (1.15, 1., .70), .90), ('cool', (.85, 1., 1.20), .75)):
            rgb = render(reflectance, gains, exposure, vignette=.45)
            lin = traits.srgb_to_linear(rgb)
            white = traits.paper_white(lin)
            blocked = cv2.dilate((centre | edge | pale).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            measured = {key: traits.body_color(lin, mask, white, blocked) for key, mask in
                        (('centre', centre), ('edge', edge), ('pale', pale))}
            for key, truth in (('centre', truth_brown), ('edge', truth_brown), ('pale', truth_pale)):
                lab = [measured[key][k] for k in 'Lab']
                self.assertLess(delta_e(lab, truth), 3.5, f'{name}/{key}: {np.round(lab, 1)} vs {np.round(truth, 1)}')
            results[name] = measured
            # A global white point alone leaves the vignetted edge body too dark; the local paper fixes most of it.
            naive = traits.linear_to_lab(np.median(lin[edge], axis=0)[None] / white * traits.PAPER_TARGET)[0]
            self.assertLess(delta_e([measured['edge'][k] for k in 'Lab'], truth_brown), .5 * delta_e(naive, truth_brown))
        for key in ('centre', 'edge', 'pale'):
            self.assertLess(delta_e([results['warm'][key][k] for k in 'Lab'], [results['cool'][key][k] for k in 'Lab']), 3.)

    def test_glare_is_excluded_from_body_colour(self):
        reflectance, centre, _, _ = self.scene()
        rgb = render(reflectance, vignette=.2)
        ys, xs = np.nonzero(centre)
        rng = np.random.default_rng(0)
        spots = rng.choice(len(xs), size=len(xs) // 8, replace=False)
        glossy = rgb.copy()
        glossy[ys[spots], xs[spots]] = 255
        lin_clean, lin_glossy = traits.srgb_to_linear(rgb), traits.srgb_to_linear(glossy)
        clean = traits.body_color(lin_clean, centre, traits.paper_white(lin_clean))
        shiny = traits.body_color(lin_glossy, centre, traits.paper_white(lin_glossy))
        self.assertLess(delta_e([clean[k] for k in 'Lab'], [shiny[k] for k in 'Lab']), 2.)
        self.assertGreater(shiny['specular_fraction'], .05)

    def test_field_edge_and_touching_flags(self):
        h = w = 400
        reflectance = np.full((h, w, 3), .80, np.float32)
        inside = ellipse_mask((h, w), (200, 200), (12, 8))
        rim = ellipse_mask((h, w), (200 + 192, 200), (12, 8))          # crosses the edge of the lit circle
        left = ellipse_mask((h, w), (120, 120), (10, 8))
        right = ellipse_mask((h, w), (140, 120), (10, 8))               # touches `left`
        for mask in (inside, rim, left, right):
            reflectance[mask] = BROWN
        rgb = render(reflectance, vignette=.3)
        rows, image = traits.measure_instances(rgb, np.stack([inside, rim, left, right]), classes=['cyst'] * 4)
        flags = [(r['touches_field_edge'], r['touches_other_body'], r['shape_reliable']) for r in rows]
        self.assertEqual(flags, [(False, False, True), (True, False, False), (False, True, False), (False, True, False)])
        self.assertTrue(0.6 < image['field_of_view_fraction'] < 0.85)


class GradientTests(unittest.TestCase):
    NAMES = ['white_yellow', 'yellow_orange', 'orange', 'brown', 'brown_black']
    ANCHORS = [[90, 0, 25], [75, 8, 40], [60, 14, 35], [45, 12, 22], [30, 6, 8]]

    def test_projection_positions_distance_and_stages(self):
        gradient = traits.Gradient(self.NAMES, self.ANCHORS)
        t, d = gradient.project(self.ANCHORS)
        np.testing.assert_allclose(t, gradient.positions, atol=1e-9)
        np.testing.assert_allclose(d, 0, atol=1e-9)
        middle = (np.array(self.ANCHORS[1]) + np.array(self.ANCHORS[2])) / 2
        t_mid, _ = gradient.project(middle)
        self.assertAlmostEqual(float(t_mid[0]), (gradient.positions[1] + gradient.positions[2]) / 2, places=9)
        direction = np.array(self.ANCHORS[2]) - np.array(self.ANCHORS[1])
        perpendicular = np.cross(direction, [0, 0, 1.])
        perpendicular = perpendicular / np.linalg.norm(perpendicular) * 5
        _, d_off = gradient.project(middle + perpendicular)
        self.assertAlmostEqual(float(d_off[0]), 5., places=6)
        t_ends, _ = gradient.project([[99, -2, 20], [10, 0, 0]])
        self.assertEqual(t_ends.tolist(), [0., 1.])
        stages = gradient.describe(self.ANCHORS)
        self.assertEqual([s['stage_name'] for s in stages], self.NAMES)
        self.assertEqual(len(gradient.boundaries()), 4)

    def test_references_data_and_json(self):
        rng = np.random.default_rng(1)
        labs, stages = [], []
        for name, anchor in zip(self.NAMES, self.ANCHORS):
            labs.extend(np.asarray(anchor) + rng.normal(0, .8, (25, 3)))
            stages.extend([name] * 25)
        fitted = traits.Gradient.from_references(labs, stages, self.NAMES)
        np.testing.assert_allclose(fitted.anchors, self.ANCHORS, atol=.8)
        with self.assertRaises(ValueError):
            traits.Gradient.from_references(labs, stages, self.NAMES + ['missing'])
        data = traits.Gradient.from_data(np.column_stack([rng.uniform(30, 90, 600), rng.normal(8, 3, 600),
                                                          rng.normal(25, 5, 600)]), n_anchors=6)
        self.assertTrue(np.all(np.diff(data.anchors[:, 0]) < 0), 'data anchors must run light -> dark')
        self.assertIn('provisional', data.source)
        restored = traits.Gradient.from_json(json.loads(json.dumps(fitted.to_json())))
        np.testing.assert_allclose(restored.anchors, fitted.anchors)
        self.assertEqual(restored.names, self.NAMES)
        colours = fitted.colors(32)
        self.assertEqual(colours.shape, (32, 3))
        np.testing.assert_allclose(colours[0], traits.lab_to_srgb8(fitted.anchors[0])[0], atol=2)
        for bad in ([[50, 0, 0]], [[50, 0, 0], [50, 0, 0]]):
            with self.assertRaises(ValueError):
                traits.Gradient(['a'] * len(bad), bad)


class MorphologyTests(unittest.TestCase):
    SHAPE = (160, 160)

    def test_disc(self):
        m = traits.morphometrics(ellipse_mask(self.SHAPE, (80, 80), (20, 20)))
        self.assertAlmostEqual(m['length_width_ratio'], 1., delta=.05)
        self.assertAlmostEqual(m['circularity'], 1., delta=.06)
        self.assertGreater(m['ellipse_iou'], .95)
        self.assertLess(abs(m['pole_protrusion']), .06)
        self.assertGreater(m['solidity'], .93)
        self.assertAlmostEqual(m['equivalent_diameter'], 41., delta=1.5)
        efd = np.abs(np.asarray(m['efd']))
        np.testing.assert_allclose(efd[0], [1, 0, 0, 1], atol=.05)
        self.assertLess(efd[1:].max(), .05)

    def test_ellipse_ratio_orientation_and_rotation_invariance(self):
        tilted = traits.morphometrics(ellipse_mask(self.SHAPE, (80, 80), (30, 15), angle=30))
        self.assertAlmostEqual(tilted['length_width_ratio'], 2., delta=.15)
        self.assertGreater(tilted['ellipse_iou'], .93)
        self.assertLess(abs(tilted['pole_protrusion']), .07)
        self.assertAlmostEqual(tilted['orientation_deg'], 30., delta=3.)
        flat = traits.morphometrics(ellipse_mask(self.SHAPE, (80, 80), (30, 15), angle=0))
        upright = traits.morphometrics(ellipse_mask(self.SHAPE, (80, 80), (30, 15), angle=90))
        self.assertAlmostEqual(flat['length_width_ratio'], upright['length_width_ratio'], delta=.03)
        np.testing.assert_allclose(np.abs(flat['efd'])[:5], np.abs(upright['efd'])[:5], atol=.05)

    def test_lemon_poles_and_asymmetry(self):
        ellipse = traits.morphometrics(ellipse_mask(self.SHAPE, (80, 80), (26, 15)))
        lemon = traits.morphometrics(lemon_mask(self.SHAPE, (80, 80), (26, 15), cap=8))
        one_pole = traits.morphometrics(lemon_mask(self.SHAPE, (80, 80), (26, 15), cap=8, sides=(1,)))
        self.assertGreater(lemon['pole_protrusion'], ellipse['pole_protrusion'] + .1)
        self.assertLess(lemon['ellipse_iou'], ellipse['ellipse_iou'])
        self.assertLess(lemon['pole_asymmetry'], .05)
        self.assertGreater(one_pole['pole_asymmetry'], .08)
        rectangle = np.zeros(self.SHAPE, bool)
        rectangle[70:91, 60:101] = True
        self.assertLess(traits.morphometrics(rectangle)['pole_protrusion'], -.05)

    def test_micrometre_scaling(self):
        mask = ellipse_mask(self.SHAPE, (80, 80), (30, 15), angle=20)
        px, um = traits.morphometrics(mask), traits.morphometrics(mask, um_per_px=2.)
        self.assertEqual((px['units'], um['units']), ('px', 'um'))
        self.assertAlmostEqual(um['length_feret'], 2 * px['length_feret'], places=6)
        self.assertAlmostEqual(um['area'], 4 * px['area'], places=6)
        self.assertAlmostEqual(um['length_width_ratio'], px['length_width_ratio'], places=9)
        with self.assertRaises(ValueError):
            traits.morphometrics(np.zeros(self.SHAPE, bool))


if __name__ == '__main__':
    unittest.main()
