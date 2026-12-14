"""YOLO report rows line up with the CystStarNet rows, so one table holds every model."""
import unittest

from cyststar_v4 import ccn_star as cs
from cyststar_v4 import ccn_yolo as cy


def fake_report(value):
    per_class = {'CCN': {'AP50': value, 'AP75': value, 'AP50_95': value},
                 'FEMALE-CCN': {'AP50': value, 'AP75': value, 'AP50_95': value}}
    block = {'mAP50': value, 'mAP75': value, 'mAP50_95': value, 'per_class': per_class}
    return {'segm': block, 'bbox': block, 'agnostic': {'segm': block, 'bbox': block},
            'counts': {'CCN': {'MAE': 1.}, 'FEMALE-CCN': {'MAE': 2.}}, 'seconds_per_photo': .5}


class SummaryRowTests(unittest.TestCase):
    def test_yolo_row_has_the_cyststarnet_row_keys(self):
        star = cs.summary_rows({'B_full_refined': fake_report(.6)})[0]
        yolo = cy.summary_row('yolo11s_full1280', fake_report(.5))
        self.assertEqual(set(star), set(yolo))
        self.assertEqual(yolo['config'], 'yolo11s_full1280')
        self.assertEqual((yolo['mask_mAP50_95'], yolo['CCN_count_MAE']), (.5, 1.))


if __name__ == '__main__':
    unittest.main()
