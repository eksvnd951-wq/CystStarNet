"""Validation audit tests; matrix/guard tests run without torch or pycocotools."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from cyststar_v3.diagnostics import MODES, _check_inputs, _operating_rows, _paired_rows, write_validation_diagnostics


def candidate(identity, score=0.8, image_id=1):
    return {"candidate_id": identity, "image_id": image_id, "category_id": 1, "score": score, "base_score": score}


class DiagnosticLogicTests(unittest.TestCase):
    def test_same_gt_pairing_cannot_switch_to_better_refined_gt(self):
        candidates = [candidate("1:0"), candidate("1:1"), candidate("1:2")]
        overlaps = {"base": np.array([[.6, .2], [.05, .09], [.1, .0]]),
                    "refined": np.array([[.3, .99], [.8, .9], [.0, .9]]),
                    "plain_refined": np.array([[.5, .4], [.8, .7], [.1, .8]])}
        rows = _paired_rows(candidates, overlaps)
        self.assertEqual([row["candidate_id"] for row in rows], ["1:0", "1:2"])
        self.assertEqual(rows[0]["gt_index"], 0)
        self.assertAlmostEqual(rows[0]["prior_minus_coarse"], -.3)
        self.assertEqual(rows[1]["coarse_iou"], .1)

    def test_greedy_unmatched_gt_and_fp_taxonomy(self):
        predictions = [candidate("1:low", .1), candidate("1:tp", .95), candidate("1:dup", .9),
                       candidate("1:loc", .8), candidate("1:bg", .7), candidate("1:other", .85)]
        overlaps = np.array([[0, 0, 1], [.9, .6, 0], [.8, .4, 0], [.1, .2, 0], [.09, 0, 0], [.85, .55, 0]])
        rows = _operating_rows(predictions, overlaps, .5)
        lookup = {row["candidate_id"]: row for row in rows if row["candidate_id"]}
        self.assertEqual(lookup["1:tp"]["error_type"], "TP")
        self.assertEqual(lookup["1:dup"]["error_type"], "duplicate")
        self.assertEqual(lookup["1:other"]["error_type"], "TP")
        self.assertEqual(lookup["1:other"]["gt_index"], 1)
        self.assertEqual(lookup["1:loc"]["error_type"], "localization")
        self.assertEqual(lookup["1:bg"]["error_type"], "background")
        self.assertEqual([row["gt_index"] for row in rows if row["error_type"] == "FN"], [2])
        self.assertNotIn("1:low", lookup)

    def test_empty_gt_empty_predictions_and_zero_threshold(self):
        rows = _operating_rows([candidate("1:0", 0)], np.zeros((1, 0)), 0)
        self.assertEqual(rows[0]["error_type"], "background")
        self.assertEqual(rows[0]["gt_index"], -1)
        rows = _operating_rows([], np.zeros((0, 2)), .5)
        self.assertEqual([row["error_type"] for row in rows], ["FN", "FN"])
        empty = {mode: np.zeros((0, 2)) for mode in MODES}
        self.assertEqual(_paired_rows([], empty), [])

    def test_reject_nonvalidation_or_augmented_before_rle_import(self):
        for split, training, aug in (("test", False, False), ("train", False, False),
                                     ("valid", True, False), ("valid", False, True)):
            ds = SimpleNamespace(split=split, training=training, aug=aug)
            with self.subTest(split=split, training=training, aug=aug), self.assertRaises(ValueError):
                write_validation_diagnostics(ds, {}, {}, "unused", {})

    def test_check_candidate_identity_threshold_and_finite_scores(self):
        ds = SimpleNamespace(split="valid", training=False, records=[{"image_id": 1}])
        predictions = {mode: [candidate("1:0")] for mode in MODES}
        self.assertEqual(_check_inputs(ds, predictions, {"refined_verified": {"threshold": .4}}), .4)
        invalid = copy.deepcopy(predictions)
        invalid["plain_refined"][0]["candidate_id"] = "1:bad"
        with self.assertRaises(ValueError):
            _check_inputs(ds, invalid, {"refined_verified": .4})
        invalid = copy.deepcopy(predictions)
        invalid["verified"][0]["score"] = float("nan")
        with self.assertRaises(ValueError):
            _check_inputs(ds, invalid, {"refined_verified": .4})
        with self.assertRaises(ValueError):
            _check_inputs(ds, predictions, {"refined_verified": None})


@unittest.skipUnless(importlib.util.find_spec("pycocotools") is not None, "pycocotools is required for exact RLE integration")
class DiagnosticRLETests(unittest.TestCase):
    def setup_data(self):
        from pycocotools import mask as mask_utils
        rgb = np.full((32, 32, 3), 150, dtype=np.uint8)
        gt = np.zeros((2, 32, 32), np.uint8)
        gt[0, 4:12, 4:12], gt[1, 20:28, 20:28] = 1, 1
        class Dataset:
            split, training, fingerprint = "valid", False, "synthetic-mask-fixture"
            records = [{"image_id": 1, "height": 32, "width": 32, "file_name": "synthetic.png"}]
            def __len__(self):
                return 1
            def read_raw(self, index):
                return rgb.copy(), gt.copy()
        def encode(mask):
            rle = mask_utils.encode(np.asfortranarray(mask))
            return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}
        coarse = gt[0].copy()
        coarse[4:8, 4:12] = 0
        base = [{**candidate("1:0", .9), "segmentation": encode(coarse)}]
        refined = [{**candidate("1:0", .9), "segmentation": encode(gt[0])}]
        predictions = {mode: copy.deepcopy(refined if mode in {"refined", "refined_verified"} else base) for mode in MODES}
        return Dataset(), predictions, encode, gt

    def test_exact_mask_iou_changes_outputs_and_gallery(self):
        ds, predictions, _, _ = self.setup_data()
        with tempfile.TemporaryDirectory() as temporary:
            result = write_validation_diagnostics(ds, predictions, {}, temporary, {"refined_verified": .5})
            self.assertAlmostEqual(result["summary"]["mean_prior_minus_coarse_iou"], .5)
            self.assertEqual(result["summary"]["operating_counts"]["TP"], 1)
            self.assertEqual(result["summary"]["operating_counts"]["FN"], 1)
            self.assertTrue(Path(result["review_gallery"]).is_file())
            with open(result["candidate_iou_changes"], newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(float(rows[0]["prior_iou"]), 1)
            self.assertEqual(json.loads(Path(result["summary_path"]).read_text())["split"], "valid")

    def test_verification_geometry_must_not_change(self):
        ds, predictions, encode, gt = self.setup_data()
        predictions["verified"][0]["segmentation"] = encode(gt[1])
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(ValueError):
            write_validation_diagnostics(ds, predictions, {}, temporary, {"refined_verified": .5}, max_examples=0)

    def test_no_candidates_all_gt_are_fn_and_header_only_pair_csv(self):
        ds, _, _, _ = self.setup_data()
        predictions = {mode: [] for mode in MODES}
        with tempfile.TemporaryDirectory() as temporary:
            result = write_validation_diagnostics(ds, predictions, {}, temporary, {"refined_verified": .5}, max_examples=0)
            self.assertEqual(result["summary"]["n_paired_candidates"], 0)
            self.assertIsNone(result["summary"]["mean_prior_minus_coarse_iou"])
            self.assertEqual(result["summary"]["operating_counts"]["FN"], 2)
            self.assertIsNone(result["review_gallery"])


if __name__ == "__main__":
    unittest.main()
