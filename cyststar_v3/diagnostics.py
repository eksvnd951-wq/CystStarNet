"""Validation-only, conditional mask-change and heuristic operating-error audit.

This is not TIDE, an AP decomposition, a label-error detector, or an all-GT
estimate of refinement benefit. Candidate pairing fixes the GT using BASE IoU.
"""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np


MODES = ("base", "verified", "refined", "refined_verified", "plain_refined")


def _check_inputs(ds, predictions, thresholds):
    if getattr(ds, "split", None) not in {"valid", "val", "validation"} or any(
            bool(getattr(ds, key, False)) for key in ("training", "aug", "augment")):
        raise ValueError("Diagnostics require an unaugmented validation split.")
    if any(mode not in predictions for mode in MODES):
        raise ValueError("All five controlled prediction modes are required.")
    ids = [item["candidate_id"] for item in predictions["base"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate candidate IDs in base predictions.")
    record_ids = {int(item["image_id"]) for item in ds.records}
    if len(record_ids) != len(ds.records):
        raise ValueError("Dataset image IDs must be unique.")
    for mode in MODES:
        if [item["candidate_id"] for item in predictions[mode]] != ids:
            raise ValueError("All modes must preserve candidate IDs and order.")
        for base, item in zip(predictions["base"], predictions[mode]):
            if int(item["image_id"]) not in record_ids or item["image_id"] != base["image_id"]:
                raise ValueError("Candidate image identity differs or is unknown.")
            if int(item.get("category_id", 1)) != 1:
                raise ValueError("Diagnostics support the single CCN class only.")
            if not math.isfinite(float(item["score"])) or not 0 <= float(item["score"]) <= 1:
                raise ValueError("Candidate scores must be finite and in [0,1].")
    threshold = thresholds["refined_verified"]
    if isinstance(threshold, dict):
        threshold = threshold.get("threshold", threshold.get("operating_threshold"))
    if threshold is None or not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
        raise ValueError("Provide a finite validation operating threshold in [0,1].")
    return float(threshold)


def _paired_rows(candidates, ious, min_iou=0.1):
    """Condition on base IoU >=0.1; keep that same GT after refinement."""
    rows = []
    for index, item in enumerate(candidates):
        if not ious["base"].shape[1]:
            continue
        target = int(np.argmax(ious["base"][index]))
        coarse = float(ious["base"][index, target])
        if coarse < min_iou:
            continue
        prior = float(ious["refined"][index, target])
        plain = float(ious["plain_refined"][index, target])
        rows.append({"candidate_id": item["candidate_id"], "image_id": int(item["image_id"]),
                     "gt_index": target, "base_score": float(item.get("base_score", item["score"])),
                     "coarse_iou": coarse, "prior_iou": prior, "plain_iou": plain,
                     "prior_minus_coarse": prior - coarse, "plain_minus_coarse": plain - coarse,
                     "prior_minus_plain": prior - plain})
    return rows


def _operating_rows(candidates, ious, threshold):
    """Greedy score-ordered mask IoU>=0.5 matching; FP types are heuristics."""
    used = np.zeros(ious.shape[1], dtype=bool)
    rows = []
    for index in sorted(range(len(candidates)), key=lambda i: -float(candidates[i]["score"])):
        item = candidates[index]
        if float(item["score"]) < threshold:
            continue
        overlap = ious[index]
        best = int(np.argmax(overlap)) if len(overlap) else -1
        best_iou = float(overlap[best]) if best >= 0 else 0.0
        eligible = (~used) & (overlap >= 0.5)
        if eligible.any():
            target = int(np.argmax(np.where(eligible, overlap, -1)))
            used[target] = True
            category = "TP"
        else:
            target = best
            category = "duplicate" if best_iou >= 0.5 else "localization" if best_iou >= 0.1 else "background"
        rows.append({"candidate_id": item["candidate_id"], "gt_index": target,
                     "score": float(item["score"]), "error_type": category,
                     "best_iou": best_iou, "matched_iou": float(overlap[target]) if category == "TP" else None})
    for target in np.flatnonzero(~used):
        rows.append({"candidate_id": "", "gt_index": int(target), "score": None,
                     "error_type": "FN", "best_iou": None, "matched_iou": None})
    return rows


def _write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _review_gallery(ds, rows, predictions, path, maximum, mask_utils):
    """Human review only: representative errors, ordered by score within FP type."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_erosion

    groups = {key: [] for key in ("background", "localization", "duplicate", "FN")}
    for row in rows:
        if row["error_type"] in groups:
            groups[row["error_type"]].append(row)
    for group in groups.values():
        group.sort(key=lambda row: -(row["score"] if row["score"] is not None else 0))
    selected = []
    while len(selected) < maximum and any(groups.values()):
        for group in groups.values():
            if group and len(selected) < maximum:
                selected.append(group.pop(0))
    if not selected:
        return None
    lookup = {item["candidate_id"]: item for item in predictions}
    indices = {int(record["image_id"]): i for i, record in enumerate(ds.records)}
    columns, cell_w, cell_h = min(3, len(selected)), 320, 366
    canvas = Image.new("RGB", (columns * cell_w, math.ceil(len(selected) / columns) * cell_h + 28), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), "VALIDATION REVIEW ONLY | green: GT | red: predicted mask", fill="black")
    for position, row in enumerate(selected):
        rgb, gt = ds.read_raw(indices[row["image_id"]])
        pred = lookup.get(row["candidate_id"])
        mask = mask_utils.decode(pred["segmentation"]).astype(bool) if pred else np.zeros(rgb.shape[:2], bool)
        selected_gt = gt[row["gt_index"]].astype(bool) if row["gt_index"] >= 0 else np.zeros_like(mask)
        # Background errors may have an unrelated low-IoU nearest GT far away.
        focus = mask if row["error_type"] == "background" else (mask | selected_gt)
        yy, xx = np.nonzero(focus)
        if not len(xx):
            x0, y0, x1, y1 = 0, 0, rgb.shape[1], rgb.shape[0]
        else:
            side = max(48, int(max(np.ptp(xx), np.ptp(yy))) + 24)
            cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
            x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
            x1, y1 = min(rgb.shape[1], int(cx + side / 2) + 1), min(rgb.shape[0], int(cy + side / 2) + 1)
        overlay = rgb[y0:y1, x0:x1].copy()
        union_gt = np.any(gt.astype(bool), axis=0) if len(gt) else np.zeros_like(mask)
        green = (union_gt & ~binary_erosion(union_gt))[y0:y1, x0:x1]
        red = (mask & ~binary_erosion(mask))[y0:y1, x0:x1]
        overlay[green], overlay[red] = [30, 255, 60], [255, 40, 40]
        tile = Image.fromarray(overlay)
        tile.thumbnail((304, 304), Image.Resampling.NEAREST)
        x, y = position % columns * cell_w + 8, position // columns * cell_h + 34
        canvas.paste(tile, (x, y))
        score = "--" if row["score"] is None else f'{row["score"]:.3f}'
        draw.text((x, y + 308), f'{row["error_type"]} | score {score}', fill="black")
        draw.text((x, y + 325), f'image {row["image_id"]} | candidate {row["candidate_id"] or "none"}', fill="black")
    canvas.save(path)
    return str(path)


def write_validation_diagnostics(ds, predictions_by_mode, cfg, out_dir, thresholds, max_examples=12):
    """Write paired IoU changes, heuristic TP/FP/FN rows and a review gallery.

    Thresholds come from validation only. GT indices are zero-based within each
    image in dataset read_raw order. Scores are not modified. No test is read.
    """
    threshold = _check_inputs(ds, predictions_by_mode, thresholds)
    if not isinstance(max_examples, int) or max_examples < 0:
        raise ValueError("max_examples must be a nonnegative integer.")
    from pycocotools import mask as mask_utils

    grouped = {mode: {} for mode in MODES}
    for mode in MODES:
        for item in predictions_by_mode[mode]:
            grouped[mode].setdefault(int(item["image_id"]), []).append(item)
    paired, errors = [], []
    for index, record in enumerate(ds.records):
        image_id = int(record["image_id"])
        rgb, masks = ds.read_raw(index)
        shape = list(rgb.shape[:2])
        gt_rles = [mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8)) for mask in masks]
        ious = {}
        for mode in MODES:
            candidates = grouped[mode].get(image_id, [])
            rles = [item["segmentation"] for item in candidates]
            if any(list(rle.get("size", [])) != shape for rle in rles):
                raise ValueError("Candidate RLE dimensions differ from native image.")
            ious[mode] = (np.asarray(mask_utils.iou(rles, gt_rles, [0] * len(gt_rles)))
                          if rles and gt_rles else np.zeros((len(rles), len(gt_rles))))
        for first, second in (("base", "verified"), ("refined", "refined_verified")):
            if any(a["segmentation"] != b["segmentation"] for a, b in
                   zip(grouped[first].get(image_id, []), grouped[second].get(image_id, []))):
                raise ValueError("Verification must preserve mask geometry within each pair.")
        paired.extend(_paired_rows(grouped["base"].get(image_id, []), ious))
        image_errors = _operating_rows(grouped["refined_verified"].get(image_id, []), ious["refined_verified"], threshold)
        errors.extend({"image_id": image_id, "file_name": record["file_name"], **row} for row in image_errors)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_path, error_path = out_dir / "candidate_iou_changes.csv", out_dir / "operating_errors.csv"
    _write_csv(pair_path, paired, ["candidate_id", "image_id", "gt_index", "base_score", "coarse_iou", "prior_iou",
                                 "plain_iou", "prior_minus_coarse", "plain_minus_coarse", "prior_minus_plain"])
    _write_csv(error_path, errors, ["image_id", "file_name", "candidate_id", "gt_index", "score", "error_type", "best_iou", "matched_iou"])
    gallery_path = _review_gallery(ds, errors, predictions_by_mode["refined_verified"], out_dir / "review_gallery.png",
                                   max_examples, mask_utils) if max_examples else None
    counts = Counter(row["error_type"] for row in errors)
    summary = {"split": str(ds.split), "dataset_fingerprint": getattr(ds, "fingerprint", None),
               "n_images": len(ds), "n_candidates": len(predictions_by_mode["base"]), "n_paired_candidates": len(paired),
               "operating_threshold": threshold, "operating_counts": {key: counts[key] for key in ("TP", "duplicate", "localization", "background", "FN")},
               "mean_prior_minus_coarse_iou": float(np.mean([row["prior_minus_coarse"] for row in paired])) if paired else None,
               "mean_prior_minus_plain_iou": float(np.mean([row["prior_minus_plain"] for row in paired])) if paired else None,
               "pairing_rule": "same GT selected by maximal coarse IoU >=0.1; conditional candidate analysis; not all-GT recall",
               "error_rule": "score-ordered IoU>=0.5 1:1 matching; unmatched >=0.5 duplicate, [0.1,0.5) localization, <0.1 background",
               "notes": ["Heuristic error categories, not TIDE or causal AP attribution.",
                         "Gallery supports human review; it does not establish incorrect annotations.",
                         "FN ordering is dataset order; FP examples descend by confidence within type."]}
    summary_path = out_dir / "diagnostics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return {"candidate_iou_changes": str(pair_path), "operating_errors": str(error_path),
            "review_gallery": gallery_path, "summary_path": str(summary_path), "summary": summary}
