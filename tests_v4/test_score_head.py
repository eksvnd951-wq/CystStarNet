"""Step 3 score models: V3 selection replay, crops identical to V3's, zero-start residual = row A, the
evaluation bookkeeping, logistic rows, the valid-only selection rule and the one-test guard (CPU, synthetic)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from cyststar_v2.data import CystDataset
from cyststar_v2.geometry import instance_geometry, polygon_mask
from cyststar_v3.geometry import candidate_box, extract_patch, native_mask_ious, sample_mask
from cyststar_v3.predict import encode_rle
from cyststar_v4 import score_head as S
from tests_v4.synthetic import write_synthetic_dataset

SCORE_CONFIG = {'ap_min_score': 0., 'candidate_max_dets': 300, 'mask_threshold': .5}
FAST = {'epochs': 1, 'eval_epochs': (1,), 'num_workers': 0, 'batch_size': 8, 'amp': False, 'eval_batch_size': 16}


def _iou_row(image_id, index, coarse, refined, fold=0):
    return {'fold': fold, 'image_id': image_id, 'candidate_id': f'{image_id}:{index}',
            'gt_iou_coarse': coarse, 'gt_iou_refined': refined}


def candidate_rows(ds, split, folds=(0,), seed=0, negatives=4):
    """GT-shaped positives (scores .9, .8, ...) and small background discs, in candidate-index order."""
    rng = np.random.default_rng(seed)
    rows = []
    for index, record in enumerate(ds.records):
        rgb, gt = ds.read_raw(index)
        gt = np.asarray(gt, bool)
        areas = gt.sum(axis=(1, 2), dtype=np.int64)
        shapes = [instance_geometry(mask, {'n_rays': 16}) for mask in gt]
        for _ in range(negatives):
            shapes.append((rng.uniform(10, rgb.shape[1] - 10, 2).astype(np.float32), np.full(16, 4., np.float32)))
        for k, (center, rays) in enumerate(shapes):
            mask = polygon_mask(center, rays, rgb.shape[:2])
            ious = native_mask_ious(mask, gt, areas)
            score = .9 - .05 * k if k < len(gt) else float(rng.uniform(.05, .7))
            rle = encode_rle(mask)
            iou = float(ious.max()) if len(ious) else 0.
            rows.append({'split': split, 'fold': folds[index % len(folds)], 'seed': 42,
                         'image_id': int(record['image_id']), 'file_name': record['file_name'],
                         'candidate_id': f"{record['image_id']}:{k}", 'base_score': score,
                         'center': [float(v) for v in center], 'rays': [float(v) for v in rays], 'refined_rle': rle,
                         'refinement_box': candidate_box(center, rays, rgb.shape[:2], S.CROP_CFG).tolist(),
                         'area_refined': int(mask.sum()), 'iou_coarse_refined': 1., 'gt_iou_coarse': iou,
                         'gt_iou_refined': iou, 'v3_score_refined_verified': score * .9})
    return rows


class SelectionTests(unittest.TestCase):
    def test_policies_follow_v3_select_quality(self):
        rows = [_iou_row(1, 0, .9, .9), _iou_row(1, 1, 0., 0.), _iou_row(1, 2, .3, .3), _iou_row(1, 3, .05, .8),
                _iou_row(1, 4, .2, .02)]
        chosen, labels = S.select_training(list(reversed(rows)), 'a', cap=4)
        ordered = list(reversed(rows))
        self.assertEqual([ordered[i]['candidate_id'] for i in chosen], ['1:0', '1:1', '1:3', '1:4'])
        self.assertEqual(labels.tolist(), [1, 0, 1, 0])           # refined label supervises (V3 refined head)
        chosen, labels = S.select_training(rows, 'b', cap=4)      # 0.1-0.5 counted as negative
        self.assertEqual([rows[i]['candidate_id'] for i in chosen], ['1:0', '1:1', '1:2', '1:3'])
        self.assertEqual(labels.tolist(), [1, 0, 0, 1])

    def test_positives_beyond_half_the_budget_are_sampled_reproducibly(self):
        rows = [_iou_row(2, i, .9, .9) for i in range(5)] + [_iou_row(2, 5 + i, 0., 0.) for i in range(4)]
        first = S.select_training(rows, 'a', cap=4, seed=3)
        second = S.select_training(rows, 'a', cap=4, seed=3)
        self.assertEqual(first[0].tolist(), second[0].tolist())
        self.assertEqual(sorted(first[1].tolist()), [0, 0, 1, 1])


class ScalarTests(unittest.TestCase):
    def test_lab_reference_colours(self):
        lab = S.rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]], np.uint8))
        np.testing.assert_allclose(lab[0], [100, 0, 0], atol=.01)
        np.testing.assert_allclose(lab[1], [0, 0, 0], atol=1e-9)
        np.testing.assert_allclose(lab[2], [53.24, 80.09, 67.20], atol=.05)

    def test_combine_residual_with_zero_output_is_the_base_score(self):
        base = np.array([.001, .2, .37322, .5, .93])
        np.testing.assert_allclose(S.combine('residual', base, np.zeros(5)), base, rtol=1e-14)
        np.testing.assert_allclose(S.combine('multiplicative', base, np.zeros(5)), base / 2, rtol=1e-14)

    def test_alignment_maps_each_fold_onto_the_reference_monotonically(self):
        rng = np.random.default_rng(0)
        reference, fold0, fold1 = rng.beta(4, 2, 4000), rng.beta(2, 3, 3000), rng.beta(4, 2, 3000)
        alignment = S.fit_alignment({0: fold0, 1: fold1}, reference)
        scores = np.linspace(.01, .99, 50)
        mapped0 = S.align_scores(scores, [0] * 50, alignment)
        self.assertTrue(np.all(np.diff(mapped0) >= 0))
        self.assertGreater(np.median(S.align_scores(fold0, [0] * len(fold0), alignment)), np.median(fold0) + .1)
        np.testing.assert_allclose(np.quantile(S.align_scores(fold0, [0] * len(fold0), alignment), [.25, .5, .75]),
                                   np.quantile(reference, [.25, .5, .75]), atol=.02)
        middle = scores[(scores > .2) & (scores < .95)]          # a fold already on the V3 scale stays put
        np.testing.assert_allclose(S.align_scores(middle, [1] * len(middle), alignment), middle, atol=.05)
        self.assertEqual(S.align_scores([0.], [1], alignment)[0], max(alignment['reference'][0], S.LOGIT_EPS))


class EvaluationTests(unittest.TestCase):
    def test_fp_breakdown_and_fp_per_image_at_recall(self):
        mask = np.zeros((20, 20), np.uint8)
        mask[5:15, 5:15] = 1
        shifted = np.zeros_like(mask)
        shifted[5:15, 10:20] = 1                               # IoU 50/150 = 0.33 -> localization
        far = np.zeros_like(mask)
        far[0:3, 0:3] = 1                                      # background
        rle = {k: v for k, v in encode_rle(mask).items()}
        truth = {'images': [{'id': 1, 'width': 20, 'height': 20, 'file_name': 'a.png'}],
                 'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'segmentation': rle, 'iscrowd': 0}],
                 'categories': [{'id': 1, 'name': 'CCN'}]}
        rows = [{'image_id': 1, 'refined_rle': encode_rle(m), 'gt_iou_refined': iou}
                for m, iou in ((mask, 1.), (mask, 1.), (shifted, 1 / 3), (far, 0.))]
        scores = [.95, .92, .6, .91]
        result = S.operating_breakdown(truth, rows, scores, threshold=.5)
        self.assertEqual((result['fp_duplicate'], result['fp_localization'], result['fp_background']), (1, 1, 1))
        self.assertEqual(result['fp_background_score_ge_0.9'], 1)
        self.assertEqual(result['fp_per_image_at_recall_0.8'], 0.)   # the TP is ranked first

    def test_selection_prefers_the_simpler_row_within_tolerance(self):
        def r(value):
            return {'valid': {'mask_AP50': value}}
        self.assertEqual(S.select_row({'A': r(.80), "D'": r(.808), 'D-pre': r(.81)})[0], "D'")
        self.assertEqual(S.select_row({'A': r(.80), 'D': r(.802), 'D-dino': r(.81)})[0], 'D-dino')
        self.assertEqual(S.select_row({'A': r(.80), 'B': r(.799)})[0], 'A')


class SyntheticPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        names = {'train': [f'20260820_10{m:02d}00.png' for m in range(0, 40, 10)],
                 'valid': ['20260821_100000.png', '20260821_100030.png']}
        write_synthetic_dataset(root / 'data', names, seed=1)
        cls.train_ds, cls.valid_ds = CystDataset(root / 'data', 'train'), CystDataset(root / 'data', 'valid')
        cls.train_rows = candidate_rows(cls.train_ds, 'train', folds=(0, 1), seed=2)
        cls.valid_rows = candidate_rows(cls.valid_ds, 'valid', folds=('full',), seed=3)
        cls.train_store = S.build_crop_store(cls.train_rows, cls.train_ds, root / 'crops' / 'train')
        cls.valid_store = S.build_crop_store(cls.valid_rows, cls.valid_ds, root / 'crops' / 'valid')
        cls.truth = cls.valid_ds.to_coco()
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.train_store = cls.valid_store = None
        cls.tmp.cleanup()

    def test_crops_are_the_v3_patches(self):
        row, position = self.valid_rows[1], 1
        rgb, _ = self.valid_ds.read_raw(0)
        box = candidate_box(row['center'], row['rays'], rgb.shape[:2], S.CROP_CFG)
        patch = extract_patch(rgb, np.zeros(rgb.shape[:2], np.uint8), row['center'], box, S.CROP_CFG)
        stored = self.valid_store.sample(position)
        np.testing.assert_array_equal(stored['rgb'], patch['rgb'])
        np.testing.assert_array_equal(stored['valid'], patch['valid'] > .5)
        np.testing.assert_allclose(stored['center'], patch['center'], atol=1e-3)
        from cyststar_v3.predict import decode_rle
        np.testing.assert_array_equal(stored['refined'], sample_mask(decode_rle(row['refined_rle']), box, 128))
        self.assertEqual(S.build_crop_store(self.valid_rows, self.valid_ds, self.root / 'crops' / 'valid').meta['digest'],
                         self.valid_store.meta['digest'])                       # reused, not rebuilt
        broken = [dict(self.valid_rows[0], refinement_box=[0., 0., 5., 5.])]
        with self.assertRaises(ValueError):
            S.build_crop_store(broken, self.valid_ds, self.root / 'crops' / 'broken')

    def _sets(self, kind):
        positions = np.arange(len(self.train_rows))
        labels = np.array([S.label_from_iou(r['gt_iou_refined']) for r in self.train_rows])
        base = np.array([r['base_score'] for r in self.train_rows])
        features = S.scalar_features(self.train_store.scalars, base)
        mean, std = S.standardizer(features[labels >= 0])
        train = {'store_dir': self.train_store.directory, 'positions': positions, 'labels': labels,
                 'base_logits': S.logit(base).astype(np.float32), 'scalar_mean': mean.tolist(), 'scalar_std': std.tolist(),
                 'scalars': ((features - mean) / std).astype(np.float32) if kind == 'residual' else None}
        valid_base = np.array([r['base_score'] for r in self.valid_rows])
        valid_features = S.scalar_features(self.valid_store.scalars, valid_base)
        valid = {'store_dir': self.valid_store.directory, 'positions': np.arange(len(self.valid_rows)),
                 'scalars': ((valid_features - mean) / std).astype(np.float32) if kind == 'residual' else None,
                 'base_scores': valid_base, 'rows': self.valid_rows, 'truth': self.truth, 'score_config': SCORE_CONFIG,
                 'a_ap50': S.ap50(self.truth, self.valid_rows, valid_base, SCORE_CONFIG)}
        return train, valid

    def test_residual_rows_start_at_row_a_and_train(self):
        for name in ('D', 'D-pre'):
            with self.subTest(name=name):
                train, valid = self._sets('residual')
                out = self.root / 'runs' / name
                result = S.train_neural(name, S.VARIANTS[name], train, valid, out, 'cpu', FAST, pretrained=False,
                                        log=lambda *_: None)
                self.assertEqual(result['history'][0], {'epoch': 0, 'valid_AP50': valid['a_ap50']})
                self.assertEqual(result['valid_scores'].shape, (len(self.valid_rows),))
                self.assertTrue((out / 'best.pt').is_file() and (out / 'history.csv').is_file())
                model, checkpoint = S.load_neural(out / 'best.pt', torch.device('cpu'))
                outputs, _ = S.model_outputs(model, valid['store_dir'], valid['positions'], valid['scalars'],
                                             torch.device('cpu'))
                np.testing.assert_allclose(S.combine('residual', valid['base_scores'], outputs), result['valid_scores'],
                                           rtol=1e-6)

    def test_multiplicative_v3_head_trains_with_the_v3_loss(self):
        train, valid = self._sets('multiplicative')
        result = S.train_neural('C', S.VARIANTS['C'], train, valid, self.root / 'runs' / 'C', 'cpu', FAST,
                                log=lambda *_: None)
        self.assertTrue(np.all(result['valid_scores'] <= valid['base_scores'] + 1e-12))

    def test_logistic_row_and_reports(self):
        train, valid = self._sets('residual')
        base = np.array([r['base_score'] for r in self.train_rows])
        x = S.scalar_features(self.train_store.scalars, base)
        vx = S.scalar_features(self.valid_store.scalars, valid['base_scores'])
        keep = train['labels'] >= 0
        fitted = S.fit_logistic(x[keep], train['labels'][keep], vx,
                                lambda s: S.ap50(self.truth, self.valid_rows, s, SCORE_CONFIG))
        self.assertIn(fitted['C'], S.LOGISTIC_C)
        np.testing.assert_allclose(S.logistic_scores(fitted, vx), fitted['valid_scores'], rtol=1e-12)
        data = {'seed': 42, 'valid_rows': self.valid_rows, 'valid_truth': self.truth, 'score_config': SCORE_CONFIG,
                'v3_thresholds': None}
        step3, results = self.root / 'step3', self.root / 'results'
        (step3 / "D'").mkdir(parents=True)
        evaluation = S.evaluate_row(self.truth, self.valid_rows, fitted['valid_scores'], SCORE_CONFIG)
        (step3 / "D'" / 'result.json').write_text(json.dumps({'name': "D'", 'valid': evaluation, 'C': fitted['C']}),
                                                  encoding='utf-8')
        report = S.valid_report(data, step3, results, log=lambda *_: None)
        self.assertEqual(set(report['rows']), {'A', 'B', "D'"})
        self.assertIn(report['selected'], report['rows'])
        self.assertFalse(report['test_evaluated'])
        self.assertTrue((results / 'step3_valid_table.csv').is_file())
        from cyststar_v4.step3_figures import write_step3_figures
        (results / 'D_history.csv').write_text('epoch,valid_AP50\n0,0.5\n1,0.6\n', encoding='utf-8')
        for path in write_step3_figures(report, results):
            self.assertTrue(path.is_file())

    def test_the_test_split_is_locked_until_valid_and_after_one_use(self):
        results = self.root / 'locked'
        results.mkdir()
        with self.assertRaises(RuntimeError):                     # no frozen valid selection yet
            S.test_once(self.root / 'data', self.root, self.root / 'step3', results, self.root / 'crops')
        (results / 'step3_valid_report.json').write_text('{}', encoding='utf-8')
        (results / 'step3_test_report.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(RuntimeError):                     # already used once
            S.test_once(self.root / 'data', self.root, self.root / 'step3', results, self.root / 'crops')


if __name__ == '__main__':
    unittest.main()
