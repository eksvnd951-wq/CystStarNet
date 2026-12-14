import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pycocotools import mask as mask_utils

from cyststar_v2.benchmark import compare_results, score_predictions


def sample():
    array = np.zeros((16, 16), dtype=np.uint8)
    array[3:8, 4:9] = 1
    mask = mask_utils.encode(np.asfortranarray(array))
    mask["counts"] = mask["counts"].decode("ascii")
    truth = {"info": {}, "licenses": [], "metadata": {"dataset_fingerprint": "dataset-sha256"},
             "images": [{"id": 1, "file_name": "one.png", "width": 16, "height": 16}],
             "categories": [{"id": 1, "name": "CCN"}],
             "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "segmentation": mask, "iscrowd": 0}]}
    dataset = SimpleNamespace(fingerprint="dataset-sha256", to_coco=lambda: copy.deepcopy(truth))
    detection = {"image_id": 1, "category_id": 1, "segmentation": mask, "score": 0.9, "bbox": [4, 3, 5, 5]}
    return dataset, truth, [detection]


class BenchmarkTest(unittest.TestCase):
    def test_exports_and_roundtrip(self):
        dataset, truth, predictions = sample()
        cfg = {"ap_min_score": 0.001, "candidate_max_dets": 300, "mask_threshold": 0.5}
        with tempfile.TemporaryDirectory() as directory:
            result = score_predictions(dataset, predictions, cfg, "CystMask", directory,
                                       inference={"mode": "full", "tta": "none"})
            self.assertAlmostEqual(result["mask_AP50"], 1)
            self.assertEqual(result["model"]["name"], "CystMask")
            self.assertEqual(result["protocol"]["candidate_max_dets"], 300)
            self.assertEqual(result["protocol"]["maxDets"], [1, 10, 100])
            disk = json.loads(Path(result["artifacts"]["metrics_json"]).read_text())
            self.assertEqual(disk, result)
            exported = json.loads(Path(result["artifacts"]["predictions_json"]).read_text())
            self.assertIsInstance(exported[0]["segmentation"]["counts"], str)
            self.assertEqual(exported, predictions)
            self.assertEqual(json.loads(Path(result["artifacts"]["gt_json"]).read_text()), truth)

    def test_interrupted_export_does_not_publish_completed_cache(self):
        dataset, _, predictions = sample()
        def interrupted(*args, **kwargs):
            output = Path(kwargs["output_dir"])
            output.mkdir(parents=True, exist_ok=True)
            (output / "test_metrics.json").write_text("{}")
            raise RuntimeError("simulated interrupted export")
        with tempfile.TemporaryDirectory() as directory:
            with patch("cyststar_v2.benchmark.evaluate_coco", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    score_predictions(dataset, predictions, {}, "A", directory)
            self.assertFalse((Path(directory) / "test_metrics.json").exists())

    def test_protocol_compatibility(self):
        dataset, _, predictions = sample()
        with tempfile.TemporaryDirectory() as directory:
            first = score_predictions(dataset, predictions, {}, "A", directory, prefix="a", inference={"mode": "full"})
            second = score_predictions(dataset, predictions, {}, "B", directory, prefix="b", inference={"mode": "tiled", "tta": "flip"})
            paths = [first["artifacts"]["metrics_json"], second["artifacts"]["metrics_json"]]
            frame = compare_results(paths, Path(directory) / "comparison.csv")
            self.assertEqual(len(frame), 2)
            for key, bad_value in (("candidate_max_dets", 100), ("ap_min_score", 0.25),
                                   ("maxDets", [1, 10, 300]), ("dataset_fingerprint", "wrong")):
                altered = copy.deepcopy(second)
                altered["protocol"][key] = bad_value
                Path(paths[1]).write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, key):
                    compare_results(paths, Path(directory) / "bad.csv")

    def test_no_false_dataset_equivalence(self):
        dataset, _, predictions = sample()
        dataset.fingerprint = "different-real-image-bytes"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                score_predictions(dataset, predictions, {}, "A", directory)

    def test_declared_candidate_settings_checked(self):
        dataset, _, predictions = sample()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "exceed"):
                score_predictions(dataset, predictions * 2, {"candidate_max_dets": 1}, "A", directory)
            with self.assertRaisesRegex(ValueError, "below"):
                score_predictions(dataset, predictions, {"ap_min_score": 0.95}, "A", directory)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                score_predictions(dataset, predictions, {"candidate_max_dets": 1.5}, "A", directory)
            result = score_predictions(dataset, predictions, {"candidate_max_dets": 1}, "A", directory)
            self.assertEqual(result["candidate_cap_reached_image_ids"], [1])


if __name__ == "__main__":
    unittest.main()
