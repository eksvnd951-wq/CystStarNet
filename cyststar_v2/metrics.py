"""COCO mask AP and separate operating-point instance/count metrics.

AP consumes every supplied prediction (COCO's standard maxDets=100 still applies).
Operating metrics use a separately selected score threshold and mask IoU >= 0.5.
The caller owns candidate generation settings and train/valid/test separation.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
MAX_DETS = [1, 10, 100]


def _plain(value: Any) -> Any:
    """Produce strict JSON builtins; undefined numeric values become null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("ascii")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _as_rle(segmentation, height: int, width: int) -> dict:
    """Normalize polygon, uncompressed RLE, or compressed RLE to JSON RLE."""
    if isinstance(segmentation, list):
        if not segmentation:
            rle = mask_utils.encode(np.zeros((height, width), dtype=np.uint8, order="F"))
        else:
            rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation, dict):
        rle = copy.deepcopy(segmentation)
        if list(rle.get("size", [])) != [height, width]:
            raise ValueError(f"RLE size {rle.get('size')} does not match image {(height, width)}")
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, height, width)
    else:
        raise ValueError("Every GT and detection must contain polygon or RLE segmentation")
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("ascii")
    return {"size": [height, width], "counts": rle["counts"]}


def _prepare(gt: dict, detections: list) -> tuple[dict, list, dict]:
    dataset = copy.deepcopy(gt)
    dataset.setdefault("info", {})
    dataset.setdefault("licenses", [])
    dataset.setdefault("annotations", [])
    dataset.setdefault("categories", [{"id": 1, "name": "CCN"}])
    images = {int(x["id"]): x for x in dataset.get("images", [])}
    if len(images) != len(dataset.get("images", [])):
        raise ValueError("Duplicate image IDs in COCO ground truth")
    category_ids = {int(x["id"]) for x in dataset["categories"]}
    if not category_ids:
        raise ValueError("Ground truth categories must not be empty")
    for index, ann in enumerate(dataset["annotations"], 1):
        image_id, category_id = int(ann["image_id"]), int(ann["category_id"])
        if image_id not in images or category_id not in category_ids:
            raise ValueError("GT annotation references an unknown image or category ID")
        # Generic ignore flags are not reliably honored by pycocotools for segm.
        # Crowds are supported; silently treating ignore as ordinary GT is unsafe.
        if ann.get("ignore", False) and not ann.get("iscrowd", False):
            raise ValueError("Generic ignore annotations require an explicit crowd/ignore policy")
        img = images[image_id]
        ann["segmentation"] = _as_rle(ann["segmentation"], int(img["height"]), int(img["width"]))
        ann["id"] = index
        ann["image_id"], ann["category_id"] = image_id, category_id
        ann["iscrowd"] = int(bool(ann.get("iscrowd", 0)))
        ann["area"] = float(mask_utils.area(ann["segmentation"]))
        ann["bbox"] = mask_utils.toBbox(ann["segmentation"]).tolist()
    normalized = []
    for detection in detections:
        pred = copy.deepcopy(detection)
        image_id, category_id = int(pred["image_id"]), int(pred["category_id"])
        if image_id not in images or category_id not in category_ids:
            raise ValueError("Detection references an unknown image or category ID")
        score = float(pred["score"])
        if not math.isfinite(score) or score < 0 or score > 1:
            raise ValueError("Detection score must be finite and in [0, 1]")
        img = images[image_id]
        pred["segmentation"] = _as_rle(pred["segmentation"], int(img["height"]), int(img["width"]))
        pred["score"] = score
        pred["image_id"], pred["category_id"] = image_id, category_id
        pred["bbox"] = mask_utils.toBbox(pred["segmentation"]).tolist()
        normalized.append(pred)
    metadata = dataset.get("metadata", {})
    canonical = {k: dataset[k] for k in ("images", "annotations", "categories")}
    annotation_fingerprint = hashlib.sha256(
        json.dumps(_plain(canonical), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    fingerprint = metadata.get("dataset_fingerprint", dataset.get("dataset_fingerprint"))
    if fingerprint:
        fingerprint_scope = "dataset"
    else:
        fingerprint = annotation_fingerprint
        fingerprint_scope = "annotations_and_image_metadata_only"
    provenance = {"dataset_fingerprint": str(fingerprint), "fingerprint_scope": fingerprint_scope,
                  "gt_annotations_fingerprint": annotation_fingerprint,
                  "gt_rasterizer": metadata.get("rasterizer")}
    return dataset, normalized, provenance


def _cache_matches(dataset: dict, detections: list) -> list[dict]:
    """Compute mask IoUs and greedy matching once for an entire threshold sweep.

    Predictions are sorted by score. Removing a lower-score suffix does not alter
    the match decisions for retained predictions. Class IDs are respected.
    Crowd matches are ignored and excluded from the operating count metric.
    """
    by_image_gt, by_image_pred = {}, {}
    for ann in dataset["annotations"]:
        by_image_gt.setdefault(ann["image_id"], []).append(ann)
    for pred in detections:
        by_image_pred.setdefault(pred["image_id"], []).append(pred)
    cache = []
    for img in dataset["images"]:
        image_id = int(img["id"])
        anns = by_image_gt.get(image_id, [])
        preds = sorted(by_image_pred.get(image_id, []), key=lambda x: -x["score"])
        n_gt = sum(not a.get("iscrowd", False) for a in anns)
        scores = np.asarray([p["score"] for p in preds], dtype=np.float64)
        is_tp = np.zeros(len(preds), dtype=bool)
        ignored = np.zeros(len(preds), dtype=bool)
        used = np.zeros(len(anns), dtype=bool)
        crowd = np.asarray([bool(a.get("iscrowd", False)) for a in anns], dtype=bool)
        if preds and anns:
            ious = mask_utils.iou([p["segmentation"] for p in preds],
                                  [a["segmentation"] for a in anns], crowd.astype(int).tolist())
            gt_classes = np.asarray([a["category_id"] for a in anns])
            for k, pred in enumerate(preds):
                same_class = gt_classes == pred["category_id"]
                eligible = same_class & ~crowd & ~used & (ious[k] >= 0.5)
                if eligible.any():
                    best = int(np.argmax(np.where(eligible, ious[k], -1.0)))
                    used[best], is_tp[k] = True, True
                elif np.any(same_class & crowd & (ious[k] >= 0.5)):
                    ignored[k] = True
        cache.append({"image_id": image_id, "file_name": img.get("file_name", str(image_id)),
                      "n_gt": int(n_gt), "scores": scores, "tp": is_tp, "ignored": ignored})
    return cache


def _operating_metrics(cache: list[dict], threshold: float) -> tuple[dict, list]:
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("operating_threshold must be finite and in [0, 1]")
    rows = []
    for item in cache:
        above = item["scores"] >= threshold
        included = above & ~item["ignored"]
        tp = int(np.count_nonzero(included & item["tp"]))
        n_pred = int(np.count_nonzero(included))
        n_gt = item["n_gt"]
        rows.append({"image_id": item["image_id"], "file_name": item["file_name"],
                     "gt_count": n_gt, "pred_count": n_pred, "TP": tp,
                     "FP": n_pred - tp, "FN": n_gt - tp,
                     "ignored_predictions": int(np.count_nonzero(above & item["ignored"])),
                     "count_error": n_pred - n_gt, "absolute_count_error": abs(n_pred - n_gt)})
    tp = sum(x["TP"] for x in rows)
    fp = sum(x["FP"] for x in rows)
    fn = sum(x["FN"] for x in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    if rows:
        true = np.asarray([x["gt_count"] for x in rows], dtype=np.float64)
        predicted = np.asarray([x["pred_count"] for x in rows], dtype=np.float64)
        error = predicted - true
        covariance = float(np.mean((true - true.mean()) * (predicted - predicted.mean())))
        denominator = float(np.var(true) + np.var(predicted) + (true.mean() - predicted.mean()) ** 2)
        ccc = 2 * covariance / denominator if denominator > 0 else 1.0
        mae, rmse, bias = float(np.abs(error).mean()), float(np.sqrt(np.mean(error ** 2))), float(error.mean())
    else:
        mae = rmse = bias = ccc = None
    metrics = {"P": precision, "R": recall, "F1": f1, "TP": tp, "FP": fp, "FN": fn,
               "MAE": mae, "RMSE": rmse, "bias": bias, "CCC": ccc,
               "operating_threshold": threshold}
    return metrics, rows


def _coco_ap(dataset: dict, detections: list) -> tuple[dict, dict]:
    n_valid_gt = sum(not a.get("iscrowd", False) for a in dataset["annotations"])
    empty_curve = {"recall": RECALL_THRESHOLDS.tolist(), "precision_AP50": [None] * 101,
                   "precision_AP75": [None] * 101}
    if n_valid_gt == 0 or not dataset["images"]:
        return {"mask_AP50": None, "mask_AP75": None, "mask_AP50_95": None,
                "AP_status": "undefined_no_non_crowd_ground_truth"}, empty_curve
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = copy.deepcopy(dataset)
        truth.createIndex()
        if detections:
            # Segmentation branch of COCO.loadRes computes mask area, not box area.
            ap_detections = [{k: p[k] for k in ("image_id", "category_id", "segmentation", "score")} for p in detections]
            result = truth.loadRes(ap_detections)
        else:
            result = COCO()
            result.dataset = {"images": copy.deepcopy(dataset["images"]),
                              "categories": copy.deepcopy(dataset["categories"]), "annotations": []}
            result.createIndex()
        evaluator = COCOeval(truth, result, "segm")
        evaluator.params.imgIds = sorted(int(x["id"]) for x in dataset["images"])
        evaluator.params.catIds = sorted(int(x["id"]) for x in dataset["categories"])
        evaluator.params.iouThrs = IOU_THRESHOLDS.copy()
        evaluator.params.recThrs = RECALL_THRESHOLDS.copy()
        evaluator.params.maxDets = MAX_DETS.copy()
        evaluator.evaluate()
        evaluator.accumulate()
    # precision dimensions: IoU x recall x category x area x maxDets.
    precision = evaluator.eval["precision"][:, :, :, 0, -1]

    def mean_defined(array):
        valid = array[array >= 0]
        return float(valid.mean()) if valid.size else None

    ap50_index = int(np.flatnonzero(np.isclose(IOU_THRESHOLDS, 0.5))[0])
    ap75_index = int(np.flatnonzero(np.isclose(IOU_THRESHOLDS, 0.75))[0])
    curve = {"recall": RECALL_THRESHOLDS.tolist(),
             "precision_AP50": [mean_defined(x) for x in precision[ap50_index]],
             "precision_AP75": [mean_defined(x) for x in precision[ap75_index]]}
    return {"mask_AP50": mean_defined(precision[ap50_index]),
            "mask_AP75": mean_defined(precision[ap75_index]),
            "mask_AP50_95": mean_defined(precision), "AP_status": "defined"}, curve


def evaluate_coco(gt: dict, detections: list, operating_threshold=0.5,
                  output_dir=None, prefix="valid") -> dict:
    """Evaluate cached original-resolution mask predictions without inference.

    ``None`` AP means the GT contains no non-crowd objects. P/R/F1 use a
    zero-division convention of zero; identical constant counts use CCC=1.
    For AP, confidence ties follow the supplied detection order (stable sort).
    Configured candidate cap/score floor cannot be inferred from detections.
    """
    dataset, normalized, provenance = _prepare(gt, detections)
    cache = _cache_matches(dataset, normalized)
    operational, per_image = _operating_metrics(cache, operating_threshold)
    ap, curve = _coco_ap(dataset, normalized)
    max_received = max((len(x["scores"]) for x in cache), default=0)
    result = {**ap, **operational, "n_images": len(dataset["images"]),
              "n_gt": sum(x["n_gt"] for x in cache), "n_predictions_received": len(normalized),
              "protocol": {**provenance, "evaluator": "pycocotools.COCOeval:segm",
                           "iou_thresholds": IOU_THRESHOLDS.tolist(), "recall_points": 101,
                           "maxDets": MAX_DETS.copy(), "area_range": "all",
                           "operating_match": "score_greedy_mask_iou_0.50_one_to_one",
                           "operating_maxDets": "all_received_predictions",
                           "candidate_max_dets": None,
                           "max_received_predictions_per_image": max_received,
                           "ap_min_score": None,
                           "AP_uses_operating_threshold": False,
                           "empty_P_R_F1": 0.0, "CCC_identical_constant_counts": 1.0,
                           "crowd_policy": "COCO crowd ignore; matched crowd predictions excluded from operating counts"},
              "pr_curve": curve}
    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if Path(prefix).name != prefix or not prefix:
            raise ValueError("prefix must be a nonempty file name without directory components")
        metrics_path = directory / f"{prefix}_metrics.json"
        csv_path = directory / f"{prefix}_per_image.csv"
        plot_path = directory / f"{prefix}_PR.png"
        columns = ["image_id", "file_name", "gt_count", "pred_count", "TP", "FP", "FN",
                   "ignored_predictions", "count_error", "absolute_count_error"]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(per_image)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        # A private canvas preserves Colab's interactive plotting backend.
        figure = Figure(figsize=(5.4, 4.3))
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        for key, label in (("precision_AP50", "Mask IoU 0.50"), ("precision_AP75", "Mask IoU 0.75")):
            values = curve[key]
            if any(x is not None for x in values):
                axis.plot(curve["recall"], [np.nan if x is None else x for x in values], label=label)
        if axis.lines:
            axis.legend(loc="lower left")
        else:
            axis.text(0.5, 0.5, "AP undefined: no ground-truth instances", ha="center", va="center", wrap=True)
        axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Interpolated precision",
                 title=f"{prefix}: COCO mask precision-recall (maxDets=100)")
        axis.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(plot_path, dpi=160)
        figure.clear()
        result["artifacts"] = {"metrics_json": str(metrics_path), "per_image_csv": str(csv_path),
                               "PR_png": str(plot_path)}
        result = _plain(result)
        metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return _plain(result)


def select_threshold(gt: dict, detections: list, thresholds=None) -> tuple[float, list]:
    """Choose the maximum mask-F1 threshold using validation data only.

    Default candidates are 0.00:0.01:1.00. IoUs and score-greedy matches are
    computed once. Ties favor lower count MAE, then higher threshold. Store the
    returned threshold and apply it unchanged to the independent test split.
    """
    dataset, normalized, _ = _prepare(gt, detections)
    if not any(not a.get("iscrowd", False) for a in dataset["annotations"]):
        raise ValueError("Cannot select an F1 threshold without validation foreground GT")
    cache = _cache_matches(dataset, normalized)
    candidates = np.linspace(0.0, 1.0, 101) if thresholds is None else list(thresholds)
    if not len(candidates):
        raise ValueError("thresholds must not be empty")
    rows = []
    for threshold in sorted(set(float(x) for x in candidates)):
        row, _ = _operating_metrics(cache, threshold)
        row["threshold"] = row["operating_threshold"]
        rows.append(_plain(row))
    best = max(rows, key=lambda row: (row["F1"], -row["MAE"], row["threshold"]))
    return float(best["threshold"]), rows


def compare_results(paths, output_csv):
    """Compare results only when ground truth and metric definitions agree.

    Pipeline/model metadata may differ: that is the intended benchmark variable.
    Candidate generation, NMS, and TTA settings belong to pipeline metadata and
    should be reviewed alongside the comparison. Candidate cap and score floor
    must agree, including for exported predictions from another model. Operating thresholds can differ
    if each was selected on validation data independently.
    """
    import pandas as pd
    paths = list(paths)
    if not paths:
        raise ValueError("Provide at least one result JSON")
    loaded = [(Path(path), json.loads(Path(path).read_text(encoding="utf-8"))) for path in paths]
    guard_fields = ["dataset_fingerprint", "fingerprint_scope", "gt_annotations_fingerprint",
                    "gt_rasterizer", "evaluator", "iou_thresholds",
                    "recall_points", "maxDets", "area_range", "operating_match", "operating_maxDets",
                    "crowd_policy", "candidate_max_dets", "ap_min_score", "mask_threshold"]
    reference = loaded[0][1]
    reference_protocol = reference.get("protocol", {})
    required = ["dataset_fingerprint", "gt_annotations_fingerprint", "evaluator", "maxDets", "operating_match",
                "candidate_max_dets", "ap_min_score", "mask_threshold"]
    if any(reference_protocol.get(key) is None for key in required):
        raise ValueError("Result is missing dataset/evaluator/candidate protocol provenance; use score_predictions")
    if reference_protocol.get("fingerprint_scope") != "dataset":
        raise ValueError("Comparison requires a dataset fingerprint over source bytes, not annotation-only equivalence")
    for path, result in loaded[1:]:
        protocol = result.get("protocol", {})
        mismatches = [key for key in guard_fields if protocol.get(key) != reference_protocol.get(key)]
        mismatches += [key for key in ("n_images", "n_gt") if result.get(key) != reference.get(key)]
        if mismatches:
            raise ValueError(f"Incompatible benchmark result {path.name}: {', '.join(mismatches)}")
    metric_names = ["mask_AP50", "mask_AP75", "mask_AP50_95", "P", "R", "F1", "MAE", "RMSE", "bias", "CCC",
                    "operating_threshold", "n_images", "n_gt"]
    rows = []
    for path, result in loaded:
        row = {"result_file": str(path), **{key: result.get(key) for key in metric_names}}
        row["dataset_fingerprint"] = result["protocol"]["dataset_fingerprint"]
        for key in ("model", "pipeline", "inference", "checkpoint", "threshold_selection"):
            value = result.get(key)
            row[key] = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value
        rows.append(row)
    frame = pd.DataFrame(rows)
    target = Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8-sig")
    return frame
