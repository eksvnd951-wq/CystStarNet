import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pycocotools import mask as mask_utils

from cyststar_v2.metrics import compare_results, evaluate_coco, select_threshold


def rectangle(x=2, y=2, w=5, h=5, side=24):
    mask = np.zeros((side, side), dtype=np.uint8)
    mask[y:y + h, x:x + w] = 1
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def fixture(n_images=1):
    return {"info": {}, "licenses": [], "metadata": {"dataset_fingerprint": "synthetic-v1"},
            "images": [{"id": index + 1, "file_name": f"image_{index + 1}.jpg", "width": 24, "height": 24}
                       for index in range(n_images)],
            "categories": [{"id": 1, "name": "CCN"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
                             "segmentation": rectangle(), "area": 25, "bbox": [2, 2, 5, 5]}] if n_images else []}


def prediction(image_id=1, score=0.9, segmentation=None):
    return {"image_id": image_id, "category_id": 1, "score": score,
            "segmentation": rectangle() if segmentation is None else segmentation, "bbox": [2, 2, 5, 5]}


class MetricsTest(unittest.TestCase):
    def test_perfect(self):
        result = evaluate_coco(fixture(), [prediction()])
        for key in ("mask_AP50", "mask_AP75", "mask_AP50_95", "P", "R", "F1", "CCC"):
            self.assertAlmostEqual(result[key], 1.0)
        self.assertEqual(result["MAE"], 0)
        self.assertEqual(result["protocol"]["maxDets"], [1, 10, 100])
        self.assertIsNone(result["protocol"]["candidate_max_dets"])
        self.assertEqual(result["protocol"]["max_received_predictions_per_image"], 1)
        json.dumps(result, allow_nan=False)

    def test_no_predictions(self):
        result = evaluate_coco(fixture(), [])
        for key in ("mask_AP50", "mask_AP75", "mask_AP50_95", "P", "R", "F1"):
            self.assertEqual(result[key], 0)
        self.assertEqual(result["FN"], 1)
        self.assertEqual(result["bias"], -1)

    def test_no_gt_and_no_images(self):
        for preds in ([], [prediction()]):
            gt = fixture()
            gt["annotations"] = []
            result = evaluate_coco(gt, preds)
            self.assertIsNone(result["mask_AP50"])
            self.assertIsNone(result["mask_AP75"])
            self.assertIsNone(result["mask_AP50_95"])
            self.assertEqual(result["FP"], len(preds))
            self.assertEqual(result["MAE"], len(preds))
            self.assertEqual(result["F1"], 0)
            json.dumps(result, allow_nan=False)
        result = evaluate_coco(fixture(n_images=0), [])
        self.assertIsNone(result["MAE"])
        self.assertIsNone(result["CCC"])
        self.assertEqual(result["n_images"], 0)

    def test_false_positive_before_true_positive(self):
        false_positive = prediction(score=0.95, segmentation=rectangle(x=14, y=14))
        result = evaluate_coco(fixture(), [false_positive, prediction(score=0.6)])
        self.assertAlmostEqual(result["mask_AP50"], 0.5)
        self.assertEqual(result["TP"], 1)
        self.assertEqual(result["FP"], 1)

    def test_duplicate_detection(self):
        result = evaluate_coco(fixture(), [prediction(score=0.9), prediction(score=0.7)])
        self.assertEqual(result["TP"], 1)
        self.assertEqual(result["FP"], 1)
        self.assertEqual(result["FN"], 0)
        self.assertAlmostEqual(result["P"], 0.5)
        self.assertAlmostEqual(result["F1"], 2 / 3)
        self.assertAlmostEqual(result["mask_AP50"], 1.0)

    def test_standard_ap_cap_is_separate_from_operating_counts(self):
        false_mask = rectangle(x=14, y=14)
        predictions = [prediction(score=0.95 - index * 0.001, segmentation=false_mask)
                       for index in range(100)]
        predictions.append(prediction(score=0.01))
        result = evaluate_coco(fixture(), predictions, operating_threshold=0.0)
        # COCO's top 100 miss the GT; operational metrics still see all 101.
        self.assertEqual(result["mask_AP50"], 0.0)
        self.assertEqual(result["TP"], 1)
        self.assertEqual(result["FP"], 100)
        self.assertEqual(result["n_predictions_received"], 101)

    def test_operating_threshold_does_not_change_ap(self):
        predictions = [prediction(score=0.6)]
        low = evaluate_coco(fixture(), predictions, operating_threshold=0.3)
        high = evaluate_coco(fixture(), predictions, operating_threshold=0.9)
        self.assertEqual(low["mask_AP50"], high["mask_AP50"])
        self.assertEqual(low["mask_AP50_95"], high["mask_AP50_95"])
        self.assertEqual(low["F1"], 1)
        self.assertEqual(high["F1"], 0)
        self.assertEqual(high["MAE"], 1)

    def test_gt_free_image_still_penalizes_ap(self):
        result = evaluate_coco(fixture(n_images=2), [prediction(image_id=2, score=0.95), prediction(score=0.6)])
        self.assertAlmostEqual(result["mask_AP50"], 0.5)
        self.assertEqual(result["n_images"], 2)
        self.assertEqual(result["MAE"], 0.5)

    def test_threshold_sweep_caches_iou(self):
        detections = [prediction(score=0.8), prediction(score=0.4, segmentation=rectangle(x=14, y=14))]
        with patch("cyststar_v2.metrics.mask_utils.iou", wraps=mask_utils.iou) as mocked:
            threshold, rows = select_threshold(fixture(), detections, [0.3, 0.5, 0.9])
            self.assertEqual(mocked.call_count, 1)
        self.assertEqual(threshold, 0.5)
        self.assertEqual(len(rows), 3)
        for row in rows:
            direct = evaluate_coco(fixture(), detections, row["threshold"])
            for key in ("TP", "FP", "FN", "F1", "MAE"):
                self.assertEqual(direct[key], row[key])
        with self.assertRaises(ValueError):
            select_threshold(fixture(), [], [])
        empty = fixture()
        empty["annotations"] = []
        with self.assertRaises(ValueError):
            select_threshold(empty, detections)

    def test_one_to_one_uses_available_gt(self):
        gt = fixture()
        second = copy.deepcopy(gt["annotations"][0])
        second["id"] = 2
        gt["annotations"].append(second)
        result = evaluate_coco(gt, [prediction(score=0.9), prediction(score=0.8)])
        self.assertEqual(result["TP"], 2)
        self.assertEqual(result["F1"], 1)

    def test_counts_ccc_population_formula(self):
        gt = fixture(3)
        second = copy.deepcopy(gt["annotations"][0])
        second.update(id=2, image_id=2)
        gt["annotations"].append(second)
        result = evaluate_coco(gt, [prediction(), prediction(image_id=2)])
        self.assertAlmostEqual(result["CCC"], 1.0)
        self.assertEqual(result["MAE"], 0)

    def test_crowd_ignored_and_generic_ignore_rejected(self):
        gt = fixture()
        crowd = copy.deepcopy(gt["annotations"][0])
        crowd.update(id=2, iscrowd=1, segmentation=rectangle(x=14, y=14))
        gt["annotations"].append(crowd)
        result = evaluate_coco(gt, [prediction(), prediction(segmentation=rectangle(x=14, y=14))])
        self.assertEqual(result["n_gt"], 1)
        self.assertEqual(result["FP"], 0)
        self.assertEqual(result["MAE"], 0)
        self.assertAlmostEqual(result["mask_AP50"], 1)
        gt["annotations"][0]["ignore"] = True
        with self.assertRaises(ValueError):
            evaluate_coco(gt, [])

    def test_artifacts_comparison_guard_and_json(self):
        with tempfile.TemporaryDirectory() as directory:
            first = evaluate_coco(fixture(), [prediction()], output_dir=directory, prefix="one")
            second = evaluate_coco(fixture(), [prediction()], output_dir=directory, prefix="two")
            for path in first["artifacts"].values():
                self.assertTrue(Path(path).is_file())
            csv_text = Path(first["artifacts"]["per_image_csv"]).read_text(encoding="utf-8-sig")
            self.assertIn("image_1.jpg", csv_text)
            for result in (first, second):
                result["protocol"].update(candidate_max_dets=300, ap_min_score=0.001, mask_threshold=0.5)
                Path(result["artifacts"]["metrics_json"]).write_text(json.dumps(result), encoding="utf-8")
            first_path = first["artifacts"]["metrics_json"]
            second_path = second["artifacts"]["metrics_json"]
            table = compare_results([first_path, second_path], Path(directory) / "benchmark.csv")
            self.assertEqual(len(table), 2)
            second["pipeline"] = {"mode": "tiled"}
            Path(second_path).write_text(json.dumps(second), encoding="utf-8")
            self.assertEqual(len(compare_results([first_path, second_path], Path(directory) / "benchmark.csv")), 2)
            second["protocol"]["dataset_fingerprint"] = "other-dataset"
            Path(second_path).write_text(json.dumps(second), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset_fingerprint"):
                compare_results([first_path, second_path], Path(directory) / "bad.csv")

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "unknown image"):
            evaluate_coco(fixture(), [prediction(image_id=99)])
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate_coco(fixture(), [prediction(score=float("nan"))])
        with self.assertRaisesRegex(ValueError, "operating_threshold"):
            evaluate_coco(fixture(), [], operating_threshold=-1)

    def test_inputs_are_not_mutated(self):
        gt = fixture()
        detections = [prediction()]
        original_gt, original_predictions = copy.deepcopy(gt), copy.deepcopy(detections)
        evaluate_coco(gt, detections)
        self.assertEqual(gt, original_gt)
        self.assertEqual(detections, original_predictions)


if __name__ == "__main__":
    unittest.main()
