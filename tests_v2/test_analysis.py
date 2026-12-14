import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pycocotools import mask as mask_utils

from cyststar_v2.analysis import compare_ablation_results, score_at_threshold, select_recall_threshold


def fixture(n_gt=10, split="valid"):
    bitmap = np.zeros((24, 24), dtype=np.uint8)
    bitmap[2:7, 2:7] = 1
    rle = mask_utils.encode(np.asfortranarray(bitmap))
    rle["counts"] = rle["counts"].decode("ascii")
    truth = {"metadata": {"split": split, "dataset_fingerprint": f"dataset-{split}"},
             "images": [{"id": index, "file_name": f"image_{index}.jpg", "height": 24, "width": 24}
                        for index in range(1, n_gt + 2)],
             "categories": [{"id": 1, "name": "CCN"}],
             "annotations": [{"id": index, "image_id": index, "category_id": 1,
                              "segmentation": copy.deepcopy(rle), "iscrowd": 0}
                             for index in range(1, n_gt + 1)]}
    predictions = [{"image_id": index, "category_id": 1, "score": 1 - index * 0.01,
                    "segmentation": copy.deepcopy(rle)} for index in range(1, n_gt + 1)]
    return truth, predictions, rle


class RecallAnalysisTest(unittest.TestCase):
    def test_exact_highest_valid_threshold_at_target(self):
        truth, predictions, rle = fixture()
        predictions.append({"image_id": 11, "category_id": 1, "score": 0.995, "segmentation": rle})
        chosen = select_recall_threshold(truth, predictions, target_recall=0.8)
        self.assertTrue(chosen["reachable"])
        self.assertAlmostEqual(chosen["threshold"], 0.92)
        self.assertEqual(chosen["achieved_recall"], 0.8)
        self.assertEqual(chosen["TP"], 8)
        self.assertAlmostEqual(chosen["fp_per_image"], 1 / 11)
        higher = np.nextafter(chosen["threshold"], np.inf)
        self.assertLess(score_at_threshold(truth, predictions, higher)["R"], 0.8)
        self.assertFalse(chosen["test_used_for_selection"])
        json.dumps(chosen, allow_nan=False)

    def test_tied_scores_included_together(self):
        truth, predictions, rle = fixture(n_gt=2)
        for item in predictions:
            item["score"] = 0.73123456
        predictions.append({"image_id": 3, "category_id": 1, "score": 0.73123456, "segmentation": rle})
        chosen = select_recall_threshold(truth, predictions, target_recall=0.5)
        self.assertEqual(chosen["threshold"], 0.73123456)
        self.assertEqual(chosen["achieved_recall"], 1.0)
        self.assertEqual(chosen["FP"], 1)

    def test_unreachable_target_has_no_fictitious_fp_at_target(self):
        truth, predictions, _ = fixture()
        chosen = select_recall_threshold(truth, predictions[:7], target_recall=0.9)
        self.assertFalse(chosen["reachable"])
        self.assertIsNone(chosen["threshold"])
        self.assertIsNone(chosen["fp_per_image"])
        self.assertEqual(chosen["available_max_recall"], 0.7)
        with self.assertRaisesRegex(ValueError, "No frozen threshold"):
            score_at_threshold(truth, predictions, chosen["threshold"])

    def test_zero_score_candidates_still_allow_recall_one(self):
        truth, predictions, _ = fixture(n_gt=1)
        predictions[0]["score"] = 0.0
        chosen = select_recall_threshold(truth, predictions, target_recall=1.0)
        self.assertTrue(chosen["reachable"])
        self.assertEqual(chosen["threshold"], 0.0)
        self.assertEqual(score_at_threshold(truth, predictions, 0.0)["R"], 1.0)

    def test_never_selects_threshold_on_test_or_unspecified_data(self):
        for split in ("test", "train", ""):
            truth, predictions, _ = fixture(split=split)
            with self.assertRaisesRegex(ValueError, "validation"):
                select_recall_threshold(truth, predictions)
        for invalid_target in (0.0, -0.1, 1.01, float("nan")):
            truth, predictions, _ = fixture()
            with self.assertRaisesRegex(ValueError, "target_recall"):
                select_recall_threshold(truth, predictions, invalid_target)

    def test_test_receives_unchanged_valid_threshold_even_if_recall_drops(self):
        valid, valid_predictions, _ = fixture()
        chosen = select_recall_threshold(valid, valid_predictions, 0.9)
        test, test_predictions, _ = fixture(split="test")
        for item in test_predictions:
            item["score"] = 0.2
        result = score_at_threshold(test, test_predictions, chosen["threshold"])
        self.assertEqual(result["threshold"], chosen["threshold"])
        self.assertEqual(result["evaluation_split"], "test")
        self.assertEqual(result["R"], 0)
        self.assertEqual(result["FN"], 10)
        self.assertFalse(result["protocol"]["threshold_tuned_here"])
        self.assertFalse(result["protocol"]["AP_computed"])

    def test_no_gt_or_no_predictions(self):
        truth, predictions, _ = fixture(n_gt=0)
        result = select_recall_threshold(truth, predictions, 0.9)
        self.assertFalse(result["reachable"])
        self.assertIsNone(result["achieved_recall"])
        truth, _, _ = fixture()
        result = select_recall_threshold(truth, [], 0.9)
        self.assertFalse(result["reachable"])
        self.assertEqual(result["available_max_recall"], 0)
        self.assertIsNone(result["fp_per_image"])

    def test_ious_are_computed_once_per_image(self):
        truth, predictions, _ = fixture(n_gt=3)
        with patch("cyststar_v2.metrics.mask_utils.iou", wraps=mask_utils.iou) as mocked:
            select_recall_threshold(truth, predictions, 0.9)
        self.assertEqual(mocked.call_count, 3)

    def test_ablation_comparison_requires_same_base_and_reports_performance(self):
        import pandas as pd
        rows = [{"inference": {"base_checkpoint_sha256": "fixed-base", "variant": mode,
                               "shared_candidate_protocol": {"proposal_min_score": 0.001, "final_floor": 0.0},
                               "performance": {"inference_seconds": 2.5, "device": "cpu"}}}
                for mode in ("base", "roi", "inner", "contour")]
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{index}.json" for index in range(4)]
            for path, value in zip(paths, rows):
                path.write_text(json.dumps(value))
            with patch("cyststar_v2.analysis.compare_results", return_value=pd.DataFrame({"F1": [1.] * 4})):
                result = compare_ablation_results(paths, Path(directory) / "compare.csv")
                self.assertEqual(result["variant"].tolist(), ["base", "roi", "inner", "contour"])
                self.assertEqual(result["inference_seconds"].tolist(), [2.5] * 4)
                self.assertTrue(result["peak_cuda_memory_mb"].isna().all())
                rows[1]["inference"]["base_checkpoint_sha256"] = "other-base"
                paths[1].write_text(json.dumps(rows[1]))
                with self.assertRaisesRegex(ValueError, "base_checkpoint_sha256"):
                    compare_ablation_results(paths, Path(directory) / "bad.csv")
                rows[1]["inference"]["base_checkpoint_sha256"] = "fixed-base"
                rows[1]["inference"]["shared_candidate_protocol"]["proposal_min_score"] = 0.3
                paths[1].write_text(json.dumps(rows[1]))
                with self.assertRaisesRegex(ValueError, "shared_candidate_protocol"):
                    compare_ablation_results(paths, Path(directory) / "bad.csv")


if __name__ == "__main__":
    unittest.main()
