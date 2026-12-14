"""Step 2 figures: history parsing, checkpoint dots and that both figures are written (Agg, synthetic data)."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cyststar_v4 import step2_figures as figures


class Step2FigureTests(unittest.TestCase):
    def test_read_curve_keeps_evaluated_epochs_and_best_is_first_maximum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'base_history.csv'
            path.write_text('﻿epoch,loss,base_mask_AP50\n1,4.0,0.5\n2,3.0,\n5,2.0,0.7\n10,1.5,0.7\n',
                            encoding='utf-8')
            points = figures.read_curve(path, 'base_mask_AP50')
        self.assertEqual(points, [(1, .5), (5, .7), (10, .7)])
        self.assertEqual(figures._best(points), (5, .7))

    def test_both_figures_are_written(self):
        rng = np.random.default_rng(0)
        curve = {'base': [(1, .5), (5, .7), (10, .72)], 'refiner': [(1, .4), (5, .45)]}
        series = [('fold 0', figures.SERIES[0], '-', curve), ('V3', figures.REFERENCE, '-', curve)]
        pools = [('pool A', figures.REFERENCE, '-', rng.uniform(.3, 1, 50), rng.uniform(0, .6, 400), 10),
                 ('pool B', figures.SERIES[0], '--', rng.uniform(.2, .9, 50), rng.uniform(0, .7, 400), 10)]
        with tempfile.TemporaryDirectory() as directory:
            written = figures.plot_training_curves(series, Path(directory) / 'curves')
            written += figures.plot_negative_hardness(pools, Path(directory) / 'hardness')
            for path in written:
                self.assertTrue(path.is_file() and path.stat().st_size > 1000, path)
        self.assertEqual(sorted(p.suffix for p in written), ['.pdf', '.pdf', '.png', '.png'])


if __name__ == '__main__':
    unittest.main()
