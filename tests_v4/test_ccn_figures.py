"""The figure command runs end to end on synthetic photos and saved predictions and writes every figure."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cyststar_v4 import ccn_figures as cf
from cyststar_v4 import ccn_gallery as cg
from cyststar_v4 import ccn_star as cs
from tests_v4.synthetic import session_names, write_two_class_dataset


def fake_predictions(data_root, seed):
    """Labels shifted by a pixel as detections (P(cyst) from the class), plus one false positive per photo."""
    rng = np.random.default_rng(seed)
    ds = cs.MultiClassCystDataset(data_root, 'valid')
    images = []
    for i, record in enumerate(ds.records):
        gt = ds.gt_polygons(i)
        dets = [{'cls': int(c), 'score': float(rng.uniform(.5, 1)), 'polygon': np.asarray(p) + rng.normal(0, 1, 2),
                 'p_cyst': .9 if int(c) == 0 else .1} for c, p in gt]
        dets.append({'cls': 1, 'score': .6, 'polygon': np.array([[2., 2.], [12., 2.], [12., 12.], [2., 12.]]),
                     'p_cyst': .2})
        images.append({'id': i + 1, 'file': record['file_name'], 'width': record['width'],
                       'height': record['height'], 'gt': gt, 'dets': dets})
    return images


def write_history(path, columns, epochs=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['epoch'] + columns)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            writer.writerow({'epoch': epoch, **{c: 1 / epoch for c in columns}})


class FigureCommandTests(unittest.TestCase):
    def test_every_figure_and_the_statistics_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = write_two_class_dataset(tmp / 'data', {'train': session_names(sessions=2, per_session=2),
                                                          'valid': session_names('20260821', 2, 2),
                                                          'test': ['20260822_100000.png']}, size=128, seed=2)
            thresholds = {'CCN': .5, 'FEMALE-CCN': .5}
            star, yolo = {'count_thresholds': {}}, {}
            for n, (key, label, path, (source, config)) in enumerate(cf.MODELS + cf.ABLATION):
                cg.save_predictions(tmp / path, config, fake_predictions(data, n))
                if source == 'star':
                    star['count_thresholds'][config] = thresholds
                else:
                    yolo[config] = {'count_thresholds': thresholds}
            (tmp / 'star.json').write_text(json.dumps(star), encoding='utf-8')
            (tmp / 'yolo.json').write_text(json.dumps(yolo), encoding='utf-8')
            bundle = tmp / 'bundle'
            write_history(bundle / 'star/A_merged/base/base_history.csv', ['loss', 'base_mask_AP50'])
            write_history(bundle / 'star/B_twoclass/base/base_history.csv',
                          ['loss', 'base_mask_AP50', 'ap50_CCN', 'ap50_FEMALE-CCN'])
            write_history(bundle / 'star/A_merged/refiner_history.csv',
                          ['plain_loss', 'prior_loss', 'plain_mask_AP50_95', 'prior_mask_AP50_95'])
            out = tmp / 'figures'
            cf.main(['--workspace', str(tmp), '--data', str(data), '--star-report', str(tmp / 'star.json'),
                     '--yolo-report', str(tmp / 'yolo.json'), '--bundle', str(bundle), '--out', str(out),
                     '--n-boot', '20'])
            names = {p.stem for p in out.glob('*.png')}
            self.assertEqual(names, {p.stem for p in out.glob('*.pdf')})
            for stem in ('Fig_qualitative_comparison', 'Fig_metrics_bootstrap', 'Fig_precision_recall',
                         'Fig_ap_vs_iou', 'Fig_count_error_vs_density',
                         'Fig_count_agreement', 'Fig_bland_altman', 'Fig_errors_confusion_size',
                         'Fig_paired_differences', 'Fig_colour_classification', 'Fig_failure_cases_B',
                         'FigS_training_curves', 'Fig_dataset'):
                self.assertIn(stem, names)
            stats = json.loads((out / 'statistics.json').read_text(encoding='utf-8'))
            self.assertEqual(set(stats['models']), {'B', 'Y', 'A', 'T', 'Bc', 'Ac', 'Ah'})
            self.assertTrue(0 < stats['models']['B']['point']['mAP50'] <= 1)
            self.assertTrue(any(r['metric'] == 'mAP50_95' for r in stats['comparisons']))

    def test_a_round_with_other_models_gets_the_same_figures_and_leaves_the_palette_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = write_two_class_dataset(tmp / 'data', {'train': session_names(sessions=2, per_session=2),
                                                          'valid': session_names('20260821', 2, 2),
                                                          'test': ['20260822_100000.png']}, size=128, seed=2)
            thresholds = {'CCN': .5, 'FEMALE-CCN': .5}
            entries = []
            for n, key in enumerate(('BR', 'Y8', 'Y11', 'Y26', 'B')):
                path = tmp / 'predictions' / f'{key}.json.gz'
                cg.save_predictions(path, key, fake_predictions(data, n))
                entries.append((key, f'model {key}', path, thresholds))
            history = tmp / 'base_history.csv'
            write_history(history, ['loss', 'base_mask_AP50', 'ap50_CCN', 'ap50_FEMALE-CCN'])
            colours = dict(cf.COLOUR)
            out = tmp / 'figures'
            stats = cf.figures_for_round(entries[:4], data, out, extras=entries[4:], n_boot=20, note='DRAFT',
                                         pairs=[('BR', 'Y8', 'BR − Y8'), ('BR', 'B', 'BR − B')],
                                         histories={'BR': history})
            self.assertEqual(cf.COLOUR, colours)
            names = {p.stem for p in out.glob('*.png')}
            for stem in ('Fig_qualitative_comparison', 'Fig_metrics_bootstrap', 'Fig_precision_recall',
                         'Fig_ap_vs_iou', 'Fig_count_error_vs_density', 'Fig_count_agreement', 'Fig_bland_altman',
                         'Fig_errors_confusion_size', 'Fig_paired_differences', 'Fig_failure_cases_BR',
                         'FigS_training_curves', 'Fig_dataset'):
                self.assertIn(stem, names)
            self.assertEqual(set(stats['models']), {'BR', 'Y8', 'Y11', 'Y26', 'B'})
            self.assertEqual({r['comparison'] for r in stats['comparisons']}, {'BR − Y8', 'BR − B'})
            self.assertEqual(json.loads((out / 'statistics.json').read_text(encoding='utf-8'))['models'].keys(),
                             stats['models'].keys())
            with self.assertRaises(ValueError):
                cf.figures_for_round(entries, data, out, n_boot=5)


if __name__ == '__main__':
    unittest.main()
