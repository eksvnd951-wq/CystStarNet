"""Export already evaluated instance masks and measurements in native pixel units."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


INSTANCE_COLUMNS = [
    "image_id", "file_name", "instance_id", "score", "category_id",
    "x0_px", "y0_px", "x1_exclusive_px", "y1_exclusive_px",
    "centroid_x_px", "centroid_y_px", "area_px2", "perimeter_px",
    "major_axis_px", "minor_axis_px", "circularity", "touches_image_edge",
    "mean_R_0_255", "mean_G_0_255", "mean_B_0_255",
    "mean_L_star", "mean_a_star", "mean_b_star", "crop_file",
]


def _decode(rle, shape):
    if not isinstance(rle, dict) or "counts" not in rle or "size" not in rle:
        raise ValueError("Exports require COCO RLE segmentations, not polygons.")
    encoded = dict(rle)
    if isinstance(encoded["counts"], str):
        encoded["counts"] = encoded["counts"].encode("ascii")
    mask = mask_utils.decode(encoded)
    if mask.ndim != 2 or mask.shape != tuple(shape):
        raise ValueError(f"Mask shape {mask.shape} does not match image {shape}.")
    return np.ascontiguousarray(mask > 0, dtype=np.uint8)


def _measure(rgb, lab, mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("Cannot export an empty predicted mask; repair the prediction adapter.")
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(float(cv2.arcLength(c, True)) for c in contours)
    # Population covariance; diameters of an equal-second-moment ellipse.
    xy = np.column_stack((xs, ys)).astype(np.float64)
    mean = xy.mean(axis=0)
    centered = xy - mean
    cov = centered.T @ centered / len(xy)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    axes = 4.0 * np.sqrt(eig)
    colors = rgb[ys, xs].mean(axis=0)
    lab_colors = lab[ys, xs].mean(axis=0)
    h, w = mask.shape
    return {
        "x0_px": int(xs.min()), "y0_px": int(ys.min()),
        "x1_exclusive_px": int(xs.max()) + 1,
        "y1_exclusive_px": int(ys.max()) + 1,
        "centroid_x_px": float(mean[0]), "centroid_y_px": float(mean[1]),
        "area_px2": int(len(xs)), "perimeter_px": perimeter,
        "major_axis_px": float(axes[1]), "minor_axis_px": float(axes[0]),
        "circularity": float(4.0 * math.pi * len(xs) / perimeter**2) if perimeter > 0 else None,
        "touches_image_edge": bool(xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1),
        "mean_R_0_255": float(colors[0]), "mean_G_0_255": float(colors[1]),
        "mean_B_0_255": float(colors[2]), "mean_L_star": float(lab_colors[0]),
        "mean_a_star": float(lab_colors[1]), "mean_b_star": float(lab_colors[2]),
    }, contours


def export_instances(ds, detections, threshold, out_dir):
    """Export a common candidate list with an explicit operating score threshold.

    The function does not run a model, select thresholds, white-balance images or
    change masks. ``ds`` must use the same image IDs and native dimensions as the
    evaluated predictions. Mask means use raw RGB; axes/perimeters are in pixels.
    Each accepted prediction remains one instance even if its mask has multiple
    disconnected components. Existing filenames in ``out_dir`` are overwritten;
    use a distinct directory per evaluation to avoid stale extra files.
    """
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a finite probability in [0, 1].")
    out = Path(out_dir).expanduser().resolve()
    crops_dir, overlays_dir = out / "crops_rgba", out / "overlays"
    crops_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    records = ds.records
    known_ids = {int(r["image_id"]) for r in records}
    if len(known_ids) != len(records):
        raise ValueError("Dataset image IDs must be unique.")
    selected = defaultdict(list)
    for d in detections:
        image_id = int(d["image_id"])
        if image_id not in known_ids:
            raise ValueError(f"Prediction references unknown image_id={image_id}.")
        if int(d["category_id"]) != 1:
            raise ValueError("This single-class exporter expects category_id=1 (CCN).")
        score = float(d["score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Prediction scores must be finite probabilities in [0, 1].")
        if score >= threshold:
            selected[image_id].append(d)

    instance_csv = out / "instances.csv"
    counts_csv = out / "image_counts.csv"
    n_instances = 0
    with instance_csv.open("w", newline="", encoding="utf-8-sig") as f_inst, counts_csv.open("w", newline="", encoding="utf-8-sig") as f_counts:
        writer = csv.DictWriter(f_inst, fieldnames=INSTANCE_COLUMNS)
        counts_writer = csv.DictWriter(f_counts, fieldnames=["image_id", "file_name", "manual_count", "model_count", "count_error", "operating_threshold", "overlay_file"])
        writer.writeheader()
        counts_writer.writeheader()
        for i, rec in enumerate(records):
            rgb, gt_masks = ds.read_raw(i)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("read_raw must return uint8 RGB images.")
            h, w = rgb.shape[:2]
            if (h, w) != (int(rec["height"]), int(rec["width"])):
                raise ValueError("Dataset record shape differs from raw image shape.")
            image_id = int(rec["image_id"])
            ds_dets = sorted(selected[image_id], key=lambda d: -float(d["score"]))
            overlay = rgb.copy()
            # OpenCV floating-point RGB -> CIELAB: L* [0,100], signed a*,b*.
            lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            for instance_id, det in enumerate(ds_dets, start=1):
                mask = _decode(det["segmentation"], (h, w))
                measurements, contours = _measure(rgb, lab, mask)
                x0, y0, x1, y1 = (measurements[k] for k in ("x0_px", "y0_px", "x1_exclusive_px", "y1_exclusive_px"))
                crop_name = f"{image_id:06d}_{instance_id:04d}.png"
                rgba = np.dstack((rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1] * 255))
                Image.fromarray(rgba, "RGBA").save(crops_dir / crop_name)
                # Stable palette; RGB values are used throughout.
                color = np.array([(37 * instance_id + 71) % 206 + 50, (97 * instance_id + 13) % 206 + 50, (53 * instance_id + 121) % 206 + 50], dtype=np.uint8)
                foreground = mask.astype(bool)
                overlay[foreground] = np.rint(0.68 * overlay[foreground] + 0.32 * color).astype(np.uint8)
                cv2.drawContours(overlay, contours, -1, tuple(int(x) for x in color), 1)
                label = f"{instance_id}:{float(det['score']):.2f}"
                cv2.putText(overlay, label, (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tuple(int(x) for x in color), 1, cv2.LINE_AA)
                writer.writerow({"image_id": image_id, "file_name": rec["file_name"], "instance_id": instance_id, "score": float(det["score"]), "category_id": 1, **measurements, "crop_file": str(Path("crops_rgba") / crop_name)})
                n_instances += 1
            overlay_name = f"{image_id:06d}.jpg"
            Image.fromarray(overlay).save(overlays_dir / overlay_name, quality=92, subsampling=0)
            counts_writer.writerow({"image_id": image_id, "file_name": rec["file_name"], "manual_count": int(len(gt_masks)), "model_count": len(ds_dets), "count_error": len(ds_dets) - len(gt_masks), "operating_threshold": threshold, "overlay_file": str(Path("overlays") / overlay_name)})

    summary = {
        "output_dir": str(out), "instances_csv": str(instance_csv),
        "counts_csv": str(counts_csv), "crops_dir": str(crops_dir),
        "overlays_dir": str(overlays_dir), "n_images": len(records),
        "n_instances": n_instances, "operating_threshold": threshold,
        "dataset_fingerprint": getattr(ds, "fingerprint", None),
        "measurement_protocol": {
            "coordinate_system": "native image pixels; bbox maxima exclusive",
            "area": "number of foreground mask pixels, px^2",
            "perimeter": "sum of OpenCV closed contour arc lengths, including hole boundaries, px",
            "axes": "4*sqrt(population eigenvalues of foreground pixel coordinates); second-moment ellipse, px",
            "circularity": "4*pi*area/perimeter^2; null for zero perimeter; may exceed 1 due to pixel discretization",
            "color": "raw source RGB means [0,255]; mean per-pixel CIELAB via OpenCV floating RGB, L* [0,100], a*/b* signed",
            "calibration": "no physical scale supplied; no mm or micrometre conversion",
            "overlapping_predictions": "measured independently; no extra postprocessing at export",
        },
    }
    summary_path = out / "export_summary.json"
    summary["summary_json"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary
