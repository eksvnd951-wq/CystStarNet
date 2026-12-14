"""Fixed-candidate radial segmentation with optional verifier score calibration."""
from __future__ import annotations

from contextlib import nullcontext
import math

import numpy as np
import torch
from pycocotools import mask as mask_utils
from tqdm.auto import tqdm

from .proposals import decode_candidates, polygon_mask


def tile_starts(length, size, overlap):
    if length < 1 or size < 1 or not 0 <= overlap < 1:
        raise ValueError("Positive image/tile sizes and overlap in [0,1) required.")
    if length <= size:
        return [0]
    step = max(1, int(round(size * (1 - overlap))))
    starts = list(range(0, length - size + 1, step))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def _owned_interval(starts, index, size, length):
    start = starts[index]
    low = 0.0 if index == 0 else (start + min(starts[index-1] + size, length)) / 2
    high = float(length) if index == len(starts)-1 else (min(start + size, length) + starts[index+1]) / 2
    return low, high


def _json_rle(mask):
    encoded = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def mask_nms(detections, iou_threshold=0.5, max_dets=300):
    """NMS/order/cap use BASE scores even when final scores are calibrated."""
    if not 0 <= iou_threshold <= 1 or max_dets < 1:
        raise ValueError("Invalid mask NMS settings.")
    ordered = sorted(detections, key=lambda item: -float(item.get("base_score", item["score"])))
    kept = []
    for candidate in ordered:
        x, y, w, h = candidate["bbox"]
        possible = []
        for previous in kept:
            ox, oy, ow, oh = previous["bbox"]
            if (candidate["image_id"] == previous["image_id"] and candidate["category_id"] == previous["category_id"]
                    and x < ox + ow and ox < x + w and y < oy + oh and oy < y + h):
                possible.append(previous["segmentation"])
        if possible:
            overlap = mask_utils.iou([candidate["segmentation"]], possible, [0] * len(possible))
            if bool(np.any(overlap > iou_threshold)):
                continue
        kept.append(candidate)
        if len(kept) == max_dets:
            break
    return kept


def predict_dataset(model, ds, cfg, mode="base", inference_mode="full"):
    """Return COCO RLE masks from an identical pool across all four modes.

    Geometry, proposal floor, tile ownership and base-score NMS/cap do not depend
    on verifier scores. No final-score cutoff is allowed: very low/zero calibrated
    scores remain in the AP ranking. Native full images or tiles are padded only
    for the encoder and never geometrically resized. No TTA or GT proposals.
    """
    from .model import pack_images

    if mode not in {"base", "roi", "inner", "contour"}:
        raise ValueError("mode must be base, roi, inner or contour.")
    if inference_mode not in {"full", "tiled"}:
        raise ValueError("inference_mode must be full or tiled.")
    if float(cfg.get("ap_min_score", 0.0)) != 0:
        raise ValueError("V2 score-only comparisons require ap_min_score=0; use proposal_min_score for the shared decoder floor.")
    cap = int(cfg.get("candidate_max_dets", 300))
    alpha = float(cfg.get("calibration_alpha", 1.0))
    size, overlap = int(cfg.get("tile_size", 640)), float(cfg.get("tile_overlap", 0.25))
    if cap < 1 or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Invalid candidate cap or calibration alpha.")
    tile_starts(1, size, overlap)
    device = next(model.parameters()).device
    training_flags = [(module, module.training) for module in model.modules()]
    results = []
    try:
        model.eval()
        with torch.inference_mode():
            for index in tqdm(range(len(ds)), desc=f"Predict {mode}/{inference_mode}", leave=False):
                rgb, _ = ds.read_raw(index)
                if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                    raise ValueError("Dataset read_raw must return uint8 HWC RGB images.")
                height, width = rgb.shape[:2]
                record = ds.records[index]
                if (height, width) != (int(record["height"]), int(record["width"])):
                    raise ValueError("Dataset record dimensions differ from native image dimensions.")
                xs = [0] if inference_mode == "full" else tile_starts(width, size, overlap)
                ys = [0] if inference_mode == "full" else tile_starts(height, size, overlap)
                candidates = []
                for yi, y0 in enumerate(ys):
                    for xi, x0 in enumerate(xs):
                        tile = rgb if inference_mode == "full" else rgb[y0:y0+size, x0:x0+size]
                        th, tw = tile.shape[:2]
                        tensor = torch.from_numpy(np.ascontiguousarray(tile.transpose(2, 0, 1))).to(device=device, dtype=torch.float32) / 255.0
                        batch, image_sizes = pack_images([tensor])
                        amp = torch.autocast("cuda", enabled=True) if device.type == "cuda" and cfg.get("amp", True) else nullcontext()
                        with amp:
                            output = model(batch)
                        proposals = decode_candidates(output, image_sizes, cfg)[0]
                        base_scores = proposals["scores"].float()
                        if mode == "base" or not len(base_scores):
                            final_scores = base_scores
                        else:
                            logits = model.verify(output["features"], proposals, mode).float()
                            if logits.shape != base_scores.shape or not bool(torch.isfinite(logits).all()):
                                raise ValueError("Verifier must return one finite logit per proposal.")
                            final_scores = base_scores * logits.sigmoid().pow(alpha)
                        centers = proposals["center"].cpu().numpy()
                        radii = proposals["rays"].cpu().numpy()
                        base_scores = base_scores.cpu().numpy()
                        final_scores = final_scores.cpu().numpy()
                        xlo, xhi = _owned_interval(xs, xi, size, width)
                        ylo, yhi = _owned_interval(ys, yi, size, height)
                        for center, rays, base_score, score in zip(centers, radii, base_scores, final_scores):
                            cx, cy = float(center[0]) + x0, float(center[1]) + y0
                            if inference_mode == "tiled" and not (xlo <= cx < xhi and ylo <= cy < yhi):
                                continue
                            if not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
                                raise ValueError("Calibrated score is not a finite probability.")
                            # Clip first to the originating tile. Rays outside an
                            # internal tile must not invent pixels in unseen areas.
                            local_mask = polygon_mask(center, rays, (th, tw))
                            if not local_mask.any():
                                continue
                            canvas = np.zeros((height, width), dtype=np.uint8)
                            canvas[y0:y0+th, x0:x0+tw] = local_mask
                            encoded = _json_rle(canvas)
                            candidates.append({"image_id": int(record["image_id"]), "category_id": 1,
                                               "segmentation": encoded, "bbox": mask_utils.toBbox(encoded).tolist(),
                                               "score": float(score), "base_score": float(base_score)})
                        del output, proposals, batch, tensor
                results.extend(mask_nms(candidates, float(cfg.get("mask_nms_iou", 0.5)), cap))
    finally:
        for module, training in training_flags:
            module.training = training
    return results
