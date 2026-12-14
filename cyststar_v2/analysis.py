"""Validation-selected operating points and guarded shared-base ablations.

FP/image at a target validation recall is evaluated on test with the threshold
unchanged. Test recall may differ; reporting it is essential. No interpolation,
threshold tuning on test, or claim of an achieved test recall target is made.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .metrics import _cache_matches, _operating_metrics, _plain, _prepare, compare_results

_VALID_SPLITS = {"valid", "val", "validation"}


def _recall_point(cache, threshold, provenance):
    metrics, per_image = _operating_metrics(cache, threshold)
    n_images = len(cache)
    for row in per_image:
        row["P"] = row["TP"] / (row["TP"] + row["FP"]) if row["TP"] + row["FP"] else 0.0
        row["R"] = row["TP"] / (row["TP"] + row["FN"]) if row["TP"] + row["FN"] else 0.0
    return _plain({**metrics, "threshold": float(threshold), "n_images": n_images,
                   "n_gt": sum(item["n_gt"] for item in cache),
                   "fp_per_image": metrics["FP"] / n_images if n_images else None,
                   "per_image": per_image,
                   "protocol": {**provenance, "operating_match": "score_greedy_mask_iou_0.50_one_to_one",
                                "score_comparison": ">=", "threshold_tuned_here": False,
                                "AP_computed": False}})


def score_at_threshold(gt, detections, threshold):
    """Apply a previously frozen scalar threshold; never select a new threshold.

    Returns operating P/R/F1/count metrics, FP/image, and per-image rows. Common
    COCO AP is deliberately not recomputed here; use ``score_predictions`` for AP.
    Recall uses non-crowd GT instances; FP/image includes all evaluated images,
    including empty background images. Crowd handling matches common metrics.
    """
    if threshold is None:
        raise ValueError("No frozen threshold: the validation recall target may be unreachable")
    dataset, normalized, provenance = _prepare(gt, detections)
    cache = _cache_matches(dataset, normalized)
    result = _recall_point(cache, threshold, provenance)
    result["evaluation_split"] = dataset.get("metadata", {}).get("split")
    return result


def select_recall_threshold(gt, detections, target_recall=0.9):
    """Select the highest observed score meeting recall on declared VALID data.

    Exact score groups preserve ties and include zero-score candidates. This is
    not a 0.01 threshold grid. The same finite candidate pool and score >= rule
    must be used for all ablations. A target that cannot be attained returns
    threshold=None and reachable=False. It must not be reported as FP@target.

    Ground truth metadata must identify split=valid/val/validation, as supplied
    by CystDataset.to_coco(). Explicit test/train or unspecified data is refused.
    """
    target_recall = float(target_recall)
    if not math.isfinite(target_recall) or not 0 < target_recall <= 1:
        raise ValueError("target_recall must be finite and in (0, 1]")
    split = str(gt.get("metadata", {}).get("split", "")).lower()
    if split not in _VALID_SPLITS:
        raise ValueError("Recall thresholds must be selected on declared validation GT (metadata.split=valid)")
    dataset, normalized, provenance = _prepare(gt, detections)
    cache = _cache_matches(dataset, normalized)
    n_gt = sum(item["n_gt"] for item in cache)
    common = {"target_recall": target_recall, "selection_split": split,
              "selection_dataset_fingerprint": provenance["dataset_fingerprint"],
              "selection_gt_annotations_fingerprint": provenance["gt_annotations_fingerprint"],
              "n_images": len(cache), "n_gt": n_gt, "n_candidates": len(normalized),
              "score_comparison": ">=", "selection_rule": "highest_score_threshold_reaching_validation_recall",
              "operating_match": "score_greedy_mask_iou_0.50_one_to_one",
              "test_used_for_selection": False}
    if not n_gt:
        return _plain({**common, "reachable": False, "threshold": None, "achieved_recall": None,
                       "available_max_recall": None, "fp_per_image": None,
                       "reason": "no_validation_foreground_ground_truth"})
    maximum_tp = sum(int(item["tp"].sum()) for item in cache)
    max_recall = maximum_tp / n_gt
    # Floating products such as 0.9*10 may be infinitesimally off an integer.
    required_tp = max(1, int(math.ceil(target_recall * n_gt - 1e-12)))
    if maximum_tp < required_tp:
        lowest_point = _recall_point(cache, 0.0, provenance)
        return _plain({**common, "reachable": False, "threshold": None,
                       "achieved_recall": max_recall, "available_max_recall": max_recall,
                       "fp_per_image": None, "reason": "target_recall_unreachable_with_available_candidates",
                       "diagnostic_fp_per_image_at_score_zero": lowest_point["fp_per_image"]})
    scores = np.concatenate([item["scores"] for item in cache])
    true_positives = np.concatenate([item["tp"] for item in cache])
    order = np.argsort(-scores, kind="stable")
    scores, true_positives = scores[order], true_positives[order]
    cumulative_tp = np.cumsum(true_positives.astype(np.int64))
    # Evaluate only the final element of each tied-score group.
    group_ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    index = int(group_ends[np.flatnonzero(cumulative_tp[group_ends] >= required_tp)[0]])
    threshold = float(scores[index])
    selected = _recall_point(cache, threshold, provenance)
    return _plain({**common, "reachable": True, "threshold": threshold,
                   "achieved_recall": selected["R"], "available_max_recall": max_recall,
                   "fp_per_image": selected["fp_per_image"], "reason": "validation_target_reached",
                   "TP": selected["TP"], "FP": selected["FP"], "FN": selected["FN"],
                   "P": selected["P"], "F1": selected["F1"]})


def compare_ablation_results(paths, output_csv, require_shared_base=True):
    """Compare common-COCO results from ablations of one frozen base checkpoint.

    Each result records inference.base_checkpoint_sha256. If supplied, the
    shared_candidate_protocol must also match across variants. Common metrics
    independently enforce identical GT and evaluation settings. Different heads
    and validation-selected operating thresholds are the intended variables.
    Performance values are measured metadata; this function invents no timings.
    """
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("Provide at least one ablation result JSON")
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    inferences = [result.get("inference", {}) for result in loaded]
    if any(not isinstance(info, dict) for info in inferences):
        raise ValueError("Ablation inference metadata must be a dictionary")
    base_hashes = [info.get("base_checkpoint_sha256") for info in inferences]
    if require_shared_base and (any(not value for value in base_hashes) or len(set(base_hashes)) != 1):
        raise ValueError("Shared-base ablations require the same nonempty base_checkpoint_sha256")
    candidate_protocols = [info.get("shared_candidate_protocol") for info in inferences]
    if any(value is not None for value in candidate_protocols):
        serialized = [json.dumps(value, sort_keys=True) for value in candidate_protocols]
        if len(set(serialized)) != 1:
            raise ValueError("Ablations differ in shared_candidate_protocol")
    frame = compare_results(paths, output_csv)
    frame["base_checkpoint_sha256"] = base_hashes
    frame["variant"] = [info.get("variant", info.get("mode")) for info in inferences]
    performance_fields = ("parameters_total", "parameters_base", "parameters_verifier", "inference_seconds",
                          "seconds_per_image", "peak_cuda_memory_mb", "device", "batch_size")
    for key in performance_fields:
        values = []
        for result, info in zip(loaded, inferences):
            performance = result.get("performance", info.get("performance", {}))
            performance = performance if isinstance(performance, dict) else {}
            values.append(performance.get(key, info.get(key)))
        frame[key] = values
    frame.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return frame


__all__ = ["select_recall_threshold", "score_at_threshold", "compare_ablation_results"]
