"""Shared scoring/export entry point for CystMask and external model predictions.

Feed both models' native-resolution COCO RLE predictions through this module.
Select the operating threshold and inference mode on validation data beforehand.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import tempfile
from pathlib import Path

from .metrics import _plain, compare_results, evaluate_coco


def score_predictions(ds, detections, cfg, model_name, output_dir,
                      prefix="test", operating_threshold=0.5, inference=None):
    """Score, export, and record sufficient provenance for a guarded benchmark.

    ``ds`` follows ``CystDataset`` (``to_coco`` and ``fingerprint``). Predictions
    must already use this dataset's stable image IDs and original pixel frame.
    This function does not tune thresholds, resize masks, or rerun inference.
    A candidate floor/cap is only recorded after checking observable compliance;
    the export adapter must still guarantee it did not prefilter at its operating
    threshold. Missing low-score predictions cannot be reconstructed here.
    """
    if Path(prefix).name != prefix or not prefix:
        raise ValueError("prefix must be a nonempty file name without directory components")
    if not model_name:
        raise ValueError("model_name must identify the model being scored")
    truth = ds.to_coco()
    fingerprint = getattr(ds, "fingerprint", None)
    declared = truth.get("metadata", {}).get("dataset_fingerprint")
    if not fingerprint or not declared or str(fingerprint) != str(declared):
        raise ValueError("Dataset fingerprint must match to_coco metadata; annotation-only equivalence is insufficient")
    floor = float(cfg.get("ap_min_score", 0.001))
    raw_cap = cfg.get("candidate_max_dets", 300)
    cap = int(raw_cap)
    mask_threshold = float(cfg.get("mask_threshold", 0.5))
    if not math.isfinite(floor) or not 0 <= floor <= 1:
        raise ValueError("ap_min_score must be finite and in [0, 1]")
    if cap < 1 or cap != raw_cap:
        raise ValueError("candidate_max_dets must be a positive integer")
    if not math.isfinite(mask_threshold) or not 0 < mask_threshold < 1:
        raise ValueError("mask_threshold must be finite and strictly between 0 and 1")
    detections = list(detections)
    by_image = Counter(int(item["image_id"]) for item in detections)
    exceeded = [image_id for image_id, count in by_image.items() if count > cap]
    if exceeded:
        raise ValueError(f"Predictions exceed the declared candidate_max_dets for images {exceeded[:10]}")
    if any(float(item["score"]) < floor - 1e-8 for item in detections):
        raise ValueError("Predictions contain scores below the declared ap_min_score")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    # The final metrics file is the notebook's completed-cache marker. Publish
    # it only after all other artifacts exist, including on interrupted runs.
    with tempfile.TemporaryDirectory(prefix=f".{prefix}_staging_", dir=directory) as staging_name:
        staging = Path(staging_name)
        result = evaluate_coco(truth, detections, operating_threshold=operating_threshold,
                               output_dir=staging, prefix=prefix)
        result["model"] = {"name": str(model_name)}
        result["inference"] = {} if inference is None else _plain(inference)
        result["protocol"].update({"candidate_max_dets": cap, "ap_min_score": floor,
                                   "mask_threshold": mask_threshold,
                                   "candidate_generation": "caller supplied; no operating-threshold filtering permitted"})
        result["candidate_cap_reached_image_ids"] = sorted(image_id for image_id, count in by_image.items() if count == cap)
        result["notes"] = ["COCO mask AP uses maxDets=100; candidate generation uses the separately recorded cap.",
                           "Operating P/R/F1 are one-to-one mask-IoU matches, not legacy center-distance F1."]
        predictions_path = staging / f"{prefix}_predictions.json"
        truth_path = staging / f"{prefix}_gt.json"
        result["artifacts"].update(predictions_json=str(predictions_path), gt_json=str(truth_path))
        predictions_path.write_text(json.dumps(_plain(detections), ensure_ascii=False, allow_nan=False), encoding="utf-8")
        truth_path.write_text(json.dumps(_plain(truth), ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staged_artifacts = dict(result["artifacts"])
        result["artifacts"] = {key: str(directory / Path(path).name) for key, path in staged_artifacts.items()}
        result = _plain(result)
        Path(staged_artifacts["metrics_json"]).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        for key, path in staged_artifacts.items():
            if key != "metrics_json":
                Path(path).replace(result["artifacts"][key])
        Path(staged_artifacts["metrics_json"]).replace(result["artifacts"]["metrics_json"])
    return result



__all__ = ["score_predictions", "compare_results"]
