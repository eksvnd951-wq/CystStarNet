"""Geometry and fair candidate comparison tests; no pretrained downloads."""
import math
import unittest

import numpy as np
import torch
from pycocotools import mask as mask_utils

from cyststar_v2.predict import _owned_interval, mask_nms, predict_dataset, tile_starts
from cyststar_v2.proposals import decode_candidates, match_training_proposals, polygon_mask, polygon_vertices


def blank_outputs(batch=1, hf=8, wf=8, n_rays=8):
    return {"heatmap_logits": torch.full((batch, 1, hf, wf), -20.0),
            "offset": torch.zeros((batch, 2, hf, wf)),
            "rays": torch.full((batch, n_rays, hf, wf), 3.0),
            "features": torch.zeros((batch, 2, hf, wf))}


def encode(mask):
    rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def decode(rle):
    rle = dict(rle)
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    return mask_utils.decode(rle)


class ProposalTests(unittest.TestCase):
    def test_pixel_center_diamond_is_symmetric_and_clips_to_native_bounds(self):
        mask = polygon_mask([5.5, 5.5], [3, 3, 3, 3], (12, 14))
        yy, xx = np.mgrid[:12, :14]
        expected = (np.abs(xx - 5) + np.abs(yy - 5) <= 3).astype(np.uint8)
        np.testing.assert_array_equal(mask, expected)
        edge = polygon_mask([0.5, 0.5], [3, 3, 3, 3], (5, 7))
        ey, ex = np.mgrid[:5, :7]
        np.testing.assert_array_equal(edge, (ex + ey <= 3).astype(np.uint8))

    def test_star_rasterizer_matches_independent_even_odd_polygon_reference(self):
        center = np.array([12.13, 9.37])
        radii = np.array([5.1, 2.9, 6.3, 4.2, 5.7, 3.4, 6.2, 3.1])
        vertices = polygon_vertices(center, radii)
        yy, xx = np.mgrid[:22, :28]
        px, py = xx + 0.5, yy + 0.5
        expected = np.zeros(px.shape, dtype=bool)
        # Independent generic crossing-number algorithm, not radial arithmetic.
        previous = vertices[-1]
        for current in vertices:
            x1, y1 = previous
            x2, y2 = current
            crossing = (y1 > py) != (y2 > py)
            intersection_x = (x2 - x1) * (py - y1) / (y2 - y1 + 1e-30) + x1
            expected ^= crossing & (px < intersection_x)
            previous = current
        np.testing.assert_array_equal(polygon_mask(center, radii, px.shape), expected.astype(np.uint8))

    def test_decoder_excludes_padding_before_maxpool_and_preserves_ray_channels(self):
        outputs = blank_outputs(hf=4, wf=4)
        outputs["heatmap_logits"][0, 0, 0, 1] = 2.0
        outputs["heatmap_logits"][0, 0, 1, 1] = 100.0  # Padded y=6 must not suppress valid y=1.
        outputs["offset"][0, :, 0, 1] = torch.tensor([0.1, -0.25])
        outputs["rays"][0, :, 0, 1] = torch.arange(1, 9)
        props = decode_candidates(outputs, [(5, 7)], {"stride": 4, "n_rays": 8}, topk=1)[0]
        self.assertEqual(props["center"].shape, (1, 2))
        torch.testing.assert_close(props["center"], torch.tensor([[6.4, 1.0]]))
        torch.testing.assert_close(props["rays"], torch.arange(1, 9, dtype=torch.float32)[None])
        self.assertEqual(props["image_sizes"].tolist(), [[5, 7]])
        self.assertFalse(any(value.requires_grad for value in props.values()))

    def test_training_empty_gt_yields_negatives_without_fake_positives(self):
        output = blank_outputs(hf=8, wf=8)
        output["heatmap_logits"][0, 0, 2, 2] = 3
        target = {"masks": torch.zeros((0, 32, 32), dtype=torch.uint8)}
        props, labels = match_training_proposals(output, [target], [(32, 32)], {"n_rays": 8, "verifier_candidates": 4})
        self.assertEqual(labels.tolist(), [0.0])
        self.assertEqual(props["image_sizes"].tolist(), [[32, 32]])
        output["heatmap_logits"].fill_(-100)
        props, labels = match_training_proposals(output, [target], [(32, 32)], {"n_rays": 8})
        self.assertEqual(props["center"].shape, (0, 2))
        self.assertEqual(props["rays"].shape, (0, 8))
        self.assertEqual(props["image_sizes"].shape, (0, 2))
        self.assertEqual(labels.shape, (0,))

    def test_gt_jitter_positives_are_detached_and_pass_actual_mask_iou(self):
        np.random.seed(4)
        output = blank_outputs(hf=8, wf=8, n_rays=32)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:22, 7:21] = 1
        target = {"masks": torch.from_numpy(mask[None])}
        props, labels = match_training_proposals(output, [target], [(32, 32)],
                                                {"n_rays": 32, "verifier_candidates": 4, "verifier_positive_fraction": 0.5})
        self.assertEqual(len(labels), 2)
        self.assertTrue(bool((labels == 1).all()))
        self.assertFalse(any(value.requires_grad for value in props.values()))
        for center, radii in zip(props["center"].numpy(), props["rays"].numpy()):
            predicted = polygon_mask(center, radii, mask.shape).astype(bool)
            intersection = np.logical_and(predicted, mask).sum()
            union = np.logical_or(predicted, mask).sum()
            self.assertGreaterEqual(intersection / union, 0.5)


class MarkerDataset:
    def __init__(self, rgb):
        self.rgb = rgb
        self.records = [{"image_id": 17, "file_name": "markers.png", "height": rgb.shape[0], "width": rgb.shape[1]}]

    def __len__(self):
        return 1

    def read_raw(self, index):
        return self.rgb.copy(), np.empty((0, *self.rgb.shape[:2]), dtype=np.uint8)


class MarkerModel(torch.nn.Module):
    """Each nonzero red pixel denotes one deterministic radial proposal center."""
    def __init__(self, fail_on_call=None):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.frozen_bn = torch.nn.BatchNorm2d(3)
        self.calls = 0
        self.fail_on_call = fail_on_call

    def forward(self, batch):
        assert not self.training and not self.frozen_bn.training
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("intentional detector failure")
        b, _, height, width = batch.shape
        assert height % 32 == 0 and width % 32 == 0
        out = blank_outputs(b, height // 4, width // 4)
        for bi in range(b):
            for y, x in torch.nonzero(batch[bi, 0] > 0).tolist():
                gy, gx = y // 4, x // 4
                value = float(batch[bi, 0, y, x])
                score = 0.95 - 0.25 * value
                out["heatmap_logits"][bi, 0, gy, gx] = math.log(score / (1 - score))
                out["offset"][bi, :, gy, gx] = torch.tensor([(x + 0.5) / 4 - (gx + 0.5), (y + 0.5) / 4 - (gy + 0.5)])
        return out

    def verify(self, features, proposals, mode):
        assert not self.training
        assert "image_sizes" in proposals
        if mode == "roi":
            return torch.zeros_like(proposals["scores"])
        if mode == "inner":
            return torch.where(proposals["center"][:, 0] > 12, 5.0, -5.0)
        if mode == "contour":
            return torch.full_like(proposals["scores"], -1000)  # Underflow to zero must not remove geometry.
        raise AssertionError(mode)


class PredictionTests(unittest.TestCase):
    def test_modes_keep_identical_geometry_including_zero_final_scores(self):
        rgb = np.zeros((37, 53, 3), dtype=np.uint8)
        rgb[6, 6, 0] = 70
        rgb[26, 42, 0] = 210
        model = MarkerModel()
        model.train()
        model.frozen_bn.eval()
        before = [module.training for module in model.modules()]
        cfg = {"n_rays": 8, "stride": 4, "ap_min_score": 0, "proposal_min_score": 0.001, "amp": False}
        predictions = {mode: predict_dataset(model, MarkerDataset(rgb), cfg, mode=mode) for mode in ("base", "roi", "inner", "contour")}
        reference = [(item["segmentation"], item["bbox"], item["base_score"]) for item in predictions["base"]]
        self.assertEqual(len(reference), 2)
        for mode, detections in predictions.items():
            self.assertEqual([(item["segmentation"], item["bbox"], item["base_score"]) for item in detections], reference)
            self.assertTrue(all(decode(item["segmentation"]).shape == (37, 53) for item in detections))
        self.assertTrue(all(item["score"] == 0 for item in predictions["contour"]))
        self.assertGreater(predictions["base"][0]["score"], predictions["base"][1]["score"])
        self.assertLess(predictions["inner"][0]["score"], predictions["inner"][1]["score"])
        self.assertEqual([module.training for module in model.modules()], before)

    def test_native_and_tiled_translation_agree_with_ownership_at_exact_split(self):
        rgb = np.zeros((17, 23, 3), dtype=np.uint8)
        rgb[8, 14, 0] = 70   # center(14.5,8.5) lies on two ownership splits.
        rgb[14, 2, 0] = 140  # Real image left edge clipping is legitimate.
        rgb[14, 20, 0] = 210
        cfg = {"n_rays": 8, "stride": 4, "ap_min_score": 0, "tile_size": 12, "tile_overlap": 0.5}
        ds = MarkerDataset(rgb)
        full = predict_dataset(MarkerModel(), ds, cfg, inference_mode="full")
        tiled = predict_dataset(MarkerModel(), ds, cfg, inference_mode="tiled")
        self.assertEqual(len(full), 3)
        self.assertEqual(len(tiled), 3)
        self.assertEqual([item["segmentation"] for item in full], [item["segmentation"] for item in tiled])

    def test_nms_prefers_base_score_even_if_verifier_reverses_ranking(self):
        mask = np.zeros((10, 12), np.uint8)
        mask[2:6, 3:7] = 1
        common = {"image_id": 1, "category_id": 1, "segmentation": encode(mask), "bbox": [3, 2, 4, 4]}
        candidates = [dict(common, score=0.8, base_score=0.8), dict(common, score=0.0, base_score=0.9)]
        kept = mask_nms(candidates, 0.5, 300)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["base_score"], 0.9)
        self.assertEqual(kept[0]["score"], 0.0)

    def test_exception_restores_all_training_flags_and_nonzero_final_floor_is_rejected(self):
        model = MarkerModel(fail_on_call=2)
        model.train()
        model.frozen_bn.eval()
        before = [module.training for module in model.modules()]
        ds = MarkerDataset(np.zeros((17, 23, 3), np.uint8))
        with self.assertRaisesRegex(RuntimeError, "intentional detector failure"):
            predict_dataset(model, ds, {"n_rays": 8, "tile_size": 12, "tile_overlap": 0.5}, inference_mode="tiled")
        self.assertEqual([module.training for module in model.modules()], before)
        with self.assertRaisesRegex(ValueError, "ap_min_score=0"):
            predict_dataset(model, ds, {"ap_min_score": 0.001})

    def test_tile_coverage_and_single_ownership(self):
        for length, size in ((5, 12), (23, 12), (1280, 640)):
            starts = tile_starts(length, size, 0.25)
            intervals = [_owned_interval(starts, i, size, length) for i in range(len(starts))]
            for pixel_center in np.arange(length) + 0.5:
                owners = [i for i, (low, high) in enumerate(intervals) if low <= pixel_center < high]
                self.assertEqual(len(owners), 1)
                origin = starts[owners[0]]
                self.assertTrue(origin <= pixel_center < min(length, origin + size))


if __name__ == "__main__":
    unittest.main()
