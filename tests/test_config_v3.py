import unittest
from cyststar_v3.config import resolve_config


class ConfigTests(unittest.TestCase):
    def test_geometry_and_fallback_controls(self):
        for bad in ({'patch_size':30},{'refiner_width':7},{'crop_context':.5},
                    {'refine_empty_fallback':False},{'min_gt_coverage':0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_config(bad)

    def test_quality_ambiguity_and_nonfinite_values(self):
        for bad in ({'quality_negative_iou':.6,'quality_positive_iou':.5},
                    {'lr':float('nan')},{'boundary_weight':float('inf')},
                    {'mask_threshold':1},{'grad_clip':0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_config(bad)

    def test_allow_boundary_ablation_and_disable_jitter(self):
        cfg=resolve_config({'boundary_weight':0.,'jitter_per_gt':0,'max_jitter_per_image':0,
                            'patch_size':64,'refiner_width':8,'device':'cpu'})
        self.assertEqual(cfg['boundary_weight'],0.)
        self.assertEqual(cfg['patch_size'],64)


if __name__ == '__main__':
    unittest.main()
