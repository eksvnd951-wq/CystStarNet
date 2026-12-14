"""Cheap V3 inference checks with deterministic torch stubs; no downloads."""
import json
import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from cyststar_v2.predict import predict_dataset as predict_v2
from cyststar_v3.geometry import candidate_box, sample_mask
from cyststar_v3.predict import (
    MODES, candidate_coverage_audit, collect_candidates, decode_rle,
    predict_all, refine_candidates,
)


BASE_CFG = {"n_rays": 8, "stride": 4, "ap_min_score": 0.0,
            "proposal_min_score": 0.001, "candidate_max_dets": 300,
            "mask_nms_iou": 0.5, "amp": False}
CFG = {"patch_size": 32, "crop_context": 1.5, "min_crop_side": 24,
       "mask_threshold": 0.5, "inference_chunk_size": 1,
       "refine_empty_fallback": True, "amp": False}


class MarkerBase(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.frozen_bn = torch.nn.BatchNorm2d(3)
        self.calls = 0
        self.fail = fail

    def forward(self, batch):
        self.calls += 1
        assert not self.training and not self.frozen_bn.training
        if self.fail:
            raise RuntimeError("intentional base failure")
        b, _, h, w = batch.shape
        assert h % 32 == 0 and w % 32 == 0
        output = {"heatmap_logits": torch.full((b, 1, h // 4, w // 4), -20.0),
                  "offset": torch.zeros((b, 2, h // 4, w // 4)),
                  "rays": torch.full((b, 8, h // 4, w // 4), 3.0),
                  "features": torch.zeros((b, 2, h // 4, w // 4))}
        for bi in range(b):
            for y, x in torch.nonzero(batch[bi, 0] > 0).tolist():
                iy, ix = y // 4, x // 4
                score = 0.95 - 0.25 * float(batch[bi, 0, y, x])
                output["heatmap_logits"][bi, 0, iy, ix] = math.log(score / (1 - score))
                output["offset"][bi, :, iy, ix] = torch.tensor([(x + 0.5) / 4 - (ix + 0.5), (y + 0.5) / 4 - (iy + 0.5)])
        return output


class StubSystem(torch.nn.Module):
    def __init__(self, empty=False, fail=False, nonfinite=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.frozen_bn = torch.nn.BatchNorm2d(3)
        self.empty, self.fail, self.nonfinite = empty, fail, nonfinite
        self.refine_calls = []
        self.verify_calls = []

    def refine(self, patches, mode="prior"):
        assert not self.training and not self.frozen_bn.training
        self.refine_calls.append(mode)
        if self.fail:
            raise RuntimeError("intentional refiner failure")
        if self.nonfinite:
            return torch.full_like(patches["coarse"], float("nan"))
        if self.empty:
            return torch.full_like(patches["coarse"], -1000)
        mask = patches["coarse"]
        if mode == "prior":
            mask = F.max_pool2d(mask, 5, stride=1, padding=2)
        return mask * 40.0 - 20.0

    def verify(self, patches, mask, mode="coarse"):
        assert not self.training and not self.frozen_bn.training
        self.verify_calls.append((mode, mask.detach().cpu().numpy().copy()))
        return torch.full((len(mask),), -1000.0 if mode == "refined" else 0.0)


class ImageDataset:
    fingerprint = "synthetic-v3"

    def __init__(self, rgb=None, masks=None, split="valid"):
        if rgb is None:
            rgb = np.zeros((29, 41, 3), dtype=np.uint8)
            rgb[5, 6, 0] = 70
            rgb[20, 31, 0] = 210
        self.rgb = rgb
        self.masks = np.empty((0, *rgb.shape[:2]), dtype=np.uint8) if masks is None else masks
        self.split = split
        self.training = False
        self.records = [{"image_id": 13, "file_name": "markers.png", "height": rgb.shape[0], "width": rgb.shape[1]}]

    def __len__(self):
        return 1

    def read_raw(self, index):
        return self.rgb.copy(), self.masks.copy()


def flags(module):
    return [child.training for child in module.modules()]


class PredictionTests(unittest.TestCase):
    def test_collection_exactly_matches_vendored_v2_base(self):
        ds, base = ImageDataset(), MarkerBase()
        base.train()
        base.frozen_bn.eval()
        before = flags(base)
        original = predict_v2(base, ds, BASE_CFG, mode="base", inference_mode="full")
        candidates = collect_candidates(base, ds.rgb, BASE_CFG, image_id=13)
        self.assertEqual(base.calls, 2)
        self.assertEqual(flags(base), before)
        self.assertEqual(len(candidates), 2)
        keys = ("image_id", "category_id", "segmentation", "bbox", "score", "base_score")
        self.assertEqual([{key: item[key] for key in keys} for item in candidates],
                         [{key: item[key] for key in keys} for item in original])
        self.assertEqual([item["candidate_id"] for item in candidates], ["13:0", "13:1"])
        self.assertEqual(candidates[0]["center"], [6.5, 5.5])
        self.assertEqual(len(candidates[0]["rays"]), 8)
        json.dumps(candidates, allow_nan=False)

    def test_all_modes_collect_once_ids_match_and_only_pairs_share_geometry(self):
        ds, base, system = ImageDataset(), MarkerBase(), StubSystem()
        base.train()
        base.frozen_bn.eval()
        system.train()
        system.frozen_bn.eval()
        before_base, before_system = flags(base), flags(system)
        result = predict_all(base, system, ds, BASE_CFG, CFG)
        self.assertEqual(base.calls, 1)
        self.assertEqual(tuple(result), MODES)
        expected_ids = [item["candidate_id"] for item in result["base"]]
        for mode in MODES:
            self.assertEqual([item["candidate_id"] for item in result[mode]], expected_ids)
        for a, b in (("base", "verified"), ("refined", "refined_verified")):
            self.assertEqual([item["segmentation"] for item in result[a]], [item["segmentation"] for item in result[b]])
        self.assertTrue(any(a["segmentation"] != b["segmentation"] for a, b in zip(result["base"], result["refined"])))
        self.assertTrue(all(item["score"] == 0.0 for item in result["refined_verified"]))
        self.assertEqual([item["score"] for item in result["base"]], [item["score"] for item in result["refined"]])
        self.assertEqual(flags(base), before_base)
        self.assertEqual(flags(system), before_system)
        json.dumps(result, allow_nan=False)

    def test_quality_head_receives_exact_native_refined_mask_resampled(self):
        ds, system = ImageDataset(), StubSystem()
        result = predict_all(MarkerBase(), system, ds, BASE_CFG, CFG, modes=("refined", "refined_verified"))
        supplied = [array[0, 0] for head, array in system.verify_calls if head == "refined"]
        self.assertEqual(len(supplied), len(result["refined"]))
        for candidate, seen in zip(result["refined"], supplied):
            box = candidate_box(candidate["center"], candidate["rays"], ds.rgb.shape[:2], CFG)
            expected = sample_mask(decode_rle(candidate["segmentation"]), box, CFG["patch_size"])
            np.testing.assert_array_equal(seen, expected)

    def test_empty_refinement_falls_back_and_nonfinite_prediction_errors(self):
        ds = ImageDataset()
        candidates = collect_candidates(MarkerBase(), ds.rgb, BASE_CFG, image_id=13)
        refined = refine_candidates(StubSystem(empty=True), ds.rgb, candidates, CFG)
        self.assertEqual([item["candidate_id"] for item in refined], [item["candidate_id"] for item in candidates])
        for before, after in zip(candidates, refined):
            self.assertEqual(before["segmentation"], after["segmentation"])
            self.assertTrue(after["refinement_empty"])
            self.assertTrue(after["refinement_fallback"])
            self.assertEqual(after["coarse_segmentation"], before["segmentation"])
        with self.assertRaisesRegex(ValueError, "finite"):
            refine_candidates(StubSystem(nonfinite=True), ds.rgb, candidates, CFG)
        with self.assertRaisesRegex(ValueError, "refine_empty_fallback=True"):
            refine_candidates(StubSystem(), ds.rgb, candidates, dict(CFG, refine_empty_fallback=False))

    def test_exceptions_restore_mixed_flags_and_base_only_needs_no_system(self):
        ds, base = ImageDataset(), MarkerBase(fail=True)
        base.train()
        base.frozen_bn.eval()
        before = flags(base)
        with self.assertRaisesRegex(RuntimeError, "intentional base failure"):
            collect_candidates(base, ds.rgb, BASE_CFG)
        self.assertEqual(flags(base), before)
        candidates = collect_candidates(MarkerBase(), ds.rgb, BASE_CFG)
        system = StubSystem(fail=True)
        system.train()
        system.frozen_bn.eval()
        before = flags(system)
        with self.assertRaisesRegex(RuntimeError, "intentional refiner failure"):
            refine_candidates(system, ds.rgb, candidates, CFG)
        self.assertEqual(flags(system), before)
        result = predict_all(MarkerBase(), None, ds, BASE_CFG, CFG, modes=("base",))
        self.assertEqual(list(result), ["base"])
        with self.assertRaisesRegex(ValueError, "refinement system"):
            predict_all(MarkerBase(), None, ds, BASE_CFG, CFG, modes=("verified",))

    def test_no_candidates_and_gt_do_not_influence_prediction(self):
        rgb = np.zeros((19, 27, 3), np.uint8)
        ds = ImageDataset(rgb, np.ones((2, 19, 27), np.uint8))
        base, system = MarkerBase(), StubSystem()
        predictions = predict_all(base, system, ds, BASE_CFG, CFG)
        self.assertTrue(all(value == [] for value in predictions.values()))
        self.assertEqual(system.refine_calls, [])
        self.assertEqual(system.verify_calls, [])
        self.assertEqual(base.calls, 1)

    def test_validation_coverage_is_diagnostic_and_rejects_test_split(self):
        ds = ImageDataset()
        initial = collect_candidates(MarkerBase(), ds.rgb, BASE_CFG)
        ds.masks = np.stack([decode_rle(item["segmentation"]) for item in initial])
        result = candidate_coverage_audit(MarkerBase(), ds, BASE_CFG, CFG)
        self.assertEqual(result["n_gt"], 2)
        self.assertEqual(result["coarse_mask_recall50_any_candidate"], 1.0)
        self.assertEqual(result["gt_fraction_with_crop_coverage"], 1.0)
        self.assertTrue(result["not_an_ap_upper_bound"])
        json.dumps(result, allow_nan=False)
        ds.split = "test"
        with self.assertRaisesRegex(ValueError, "validation"):
            candidate_coverage_audit(MarkerBase(), ds, BASE_CFG, CFG)


if __name__ == "__main__":
    unittest.main()
