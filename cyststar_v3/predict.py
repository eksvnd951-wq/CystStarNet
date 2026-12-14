"""Native-image V3 inference with one shared, frozen V2 candidate collection.

Candidate identities/order are fixed before patch refinement. Geometry is shared
within base/verified and refined/refined_verified pairs only. Refinement changes
mask geometry deliberately; neither it nor verification may discard candidates.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math

import numpy as np
import torch
from pycocotools import mask as mask_utils
from tqdm.auto import tqdm

from cyststar_v2.model import pack_images
from cyststar_v2.predict import mask_nms
from cyststar_v2.proposals import decode_candidates, polygon_mask

from .geometry import candidate_box, extract_patch, paste_probability, sample_mask


MODES = ("base", "verified", "refined", "refined_verified", "plain_refined")


@contextmanager
def _evaluating(module):
    states = [(child, child.training) for child in module.modules()]
    try:
        module.eval()
        yield
    finally:
        for child, training in states:
            child.training = training


def _validate_rgb(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Inference requires a native uint8 HWC RGB image.")
    if not rgb.shape[0] or not rgb.shape[1]:
        raise ValueError("Image dimensions must be positive.")


def encode_rle(mask):
    """Encode one binary native mask to JSON-ready COCO RLE."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("Mask must be two-dimensional.")
    encoded = mask_utils.encode(np.asfortranarray(mask > 0, dtype=np.uint8))
    encoded["counts"] = encoded["counts"].decode("ascii")
    return encoded


def decode_rle(encoded, image_shape=None):
    """Decode one JSON-ready COCO RLE and optionally validate native geometry."""
    if not isinstance(encoded, dict) or "counts" not in encoded or "size" not in encoded:
        raise ValueError("Expected a COCO RLE segmentation.")
    encoded = dict(encoded)
    if isinstance(encoded["counts"], str):
        encoded["counts"] = encoded["counts"].encode("ascii")
    mask = mask_utils.decode(encoded)
    if mask.ndim != 2 or (image_shape is not None and tuple(mask.shape) != tuple(image_shape)):
        raise ValueError("RLE dimensions differ from native image geometry.")
    return np.ascontiguousarray(mask > 0, dtype=np.uint8)


def collect_candidates(base, rgb, base_cfg, image_id=0):
    """Exactly reproduce V2 full-mode base masks/scores, retaining radial metadata.

    Uses the vendored V2 pack/decode/raster/NMS helpers and the same AMP policy.
    There is one base forward per native image. No labels, crops, final-score
    cutoff, refiner, quality head or GT-derived proposal enters this operation.
    IDs are image_id:zero_based_index assigned AFTER shared base-score NMS/cap.
    """
    _validate_rgb(rgb)
    if float(base_cfg.get("ap_min_score", 0.0)) != 0.0:
        raise ValueError("V2/V3 shared candidate inference requires ap_min_score=0.")
    cap = int(base_cfg.get("candidate_max_dets", 300))
    if cap < 1:
        raise ValueError("candidate_max_dets must be positive.")
    device = next(base.parameters()).device
    height, width = rgb.shape[:2]
    candidates = []
    with _evaluating(base), torch.inference_mode():
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(device=device, dtype=torch.float32) / 255.0
        batch, image_sizes = pack_images([tensor])
        amp = torch.autocast("cuda", enabled=True) if device.type == "cuda" and base_cfg.get("amp", True) else nullcontext()
        with amp:
            output = base(batch)
        proposals = decode_candidates(output, image_sizes, base_cfg)[0]
        centers = proposals["center"].cpu().numpy()
        rays = proposals["rays"].cpu().numpy()
        scores = proposals["scores"].float().cpu().numpy()
        for center, radii, score in zip(centers, rays, scores):
            if not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
                raise ValueError("Base confidence must be a finite probability.")
            mask = polygon_mask(center, radii, (height, width))
            if not mask.any():
                continue  # Same empty-mask exclusion as vendored V2.
            encoded = encode_rle(mask)
            candidates.append({"image_id": int(image_id), "category_id": 1,
                               "segmentation": encoded, "bbox": mask_utils.toBbox(encoded).tolist(),
                               "score": float(score), "base_score": float(score),
                               "center": center.astype(float).tolist(), "rays": radii.astype(float).tolist()})
    candidates = mask_nms(candidates, float(base_cfg.get("mask_nms_iou", 0.5)), cap)
    for index, candidate in enumerate(candidates):
        candidate["candidate_id"] = f"{int(image_id)}:{index}"
    return candidates


def _chunk_size(cfg):
    value = int(cfg.get("inference_chunk_size", 32))
    if value < 1:
        raise ValueError("inference_chunk_size must be positive.")
    return value


def _check_candidates(candidates):
    ids = [candidate["candidate_id"] for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Candidate IDs must be unique within an image.")


def _patch_for_candidate(rgb, candidate, cfg):
    coarse_encoded = candidate.get("coarse_segmentation", candidate["segmentation"])
    coarse = decode_rle(coarse_encoded, rgb.shape[:2])
    box = candidate_box(candidate["center"], candidate["rays"], rgb.shape[:2], cfg)
    patch = extract_patch(rgb, coarse, candidate["center"], box, cfg)
    return patch, np.asarray(box, dtype=np.float32)


def _torch_patches(patches, device):
    """Convert only one small patch chunk; do not stack full-image masks."""
    rgb = np.stack([patch["rgb"] for patch in patches])
    result = {"rgb": torch.from_numpy(np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))).to(device=device, dtype=torch.float32) / 255.0}
    for key in ("coarse", "center", "valid"):
        array = np.ascontiguousarray(np.stack([patch[key] for patch in patches]), dtype=np.float32)
        result[key] = torch.from_numpy(array[:, None]).to(device=device)
    return result


def refine_candidates(system, rgb, candidates, cfg, refiner="prior"):
    """Refine actual candidates without changing identity, order, count or score.

    Refiner masks are pasted into native coordinates before binarization. Empty
    native predictions fall back to the original coarse RLE and are logged per
    candidate. Refinement never performs NMS or reads ground-truth annotations.
    """
    _validate_rgb(rgb)
    _check_candidates(candidates)
    if refiner not in {"prior", "plain"}:
        raise ValueError("refiner must be prior or plain.")
    if cfg.get("refine_empty_fallback", True) is not True:
        raise ValueError("The controlled V3 experiment requires refine_empty_fallback=True.")
    threshold = float(cfg.get("mask_threshold", 0.5))
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("mask_threshold must be finite and strictly between 0 and 1.")
    chunk_size = _chunk_size(cfg)
    if not candidates:
        return []
    device = next(system.parameters()).device
    refined = []
    with _evaluating(system), torch.inference_mode():
        for start in range(0, len(candidates), chunk_size):
            subset = candidates[start:start + chunk_size]
            arrays, boxes = zip(*[_patch_for_candidate(rgb, candidate, cfg) for candidate in subset])
            patches = _torch_patches(arrays, device)
            amp = torch.autocast("cuda", enabled=True) if device.type == "cuda" and cfg.get("amp", True) else nullcontext()
            with amp:
                logits = system.refine(patches, mode=refiner)
            expected = patches["coarse"].shape
            if logits.shape != expected or not bool(torch.isfinite(logits).all()):
                raise ValueError("Refiner must return finite N1SS logits matching patch dimensions.")
            probabilities = logits.float().sigmoid().cpu().numpy()[:, 0]
            for candidate, probability, patch, box in zip(subset, probabilities, arrays, boxes):
                # Loss ignores outside-image patch cells. Zero them explicitly
                # before interpolation so untrained padding cannot bleed inward.
                probability = probability * np.asarray(patch["valid"], dtype=np.float32)
                native = paste_probability(probability, box, rgb.shape[:2], threshold=threshold)
                empty = not bool(native.any())
                coarse_encoded = candidate.get("coarse_segmentation", candidate["segmentation"])
                encoded = dict(coarse_encoded) if empty else encode_rle(native)
                refined.append({**candidate, "segmentation": encoded,
                                "bbox": mask_utils.toBbox(encoded).tolist(),
                                "coarse_segmentation": dict(coarse_encoded),
                                "refinement_box": box.astype(float).tolist(), "refiner_mode": refiner,
                                "refinement_empty": bool(empty), "refinement_fallback": bool(empty)})
    return refined


def _verify_candidates(system, rgb, candidates, cfg, head):
    """Score the exact final native mask, sampled back into the common crop."""
    if head not in {"coarse", "refined"}:
        raise ValueError("Unknown quality head.")
    if not candidates:
        return []
    _check_candidates(candidates)
    device = next(system.parameters()).device
    chunk_size = _chunk_size(cfg)
    scored = []
    with _evaluating(system), torch.inference_mode():
        for start in range(0, len(candidates), chunk_size):
            subset = candidates[start:start + chunk_size]
            arrays, boxes = zip(*[_patch_for_candidate(rgb, candidate, cfg) for candidate in subset])
            patches = _torch_patches(arrays, device)
            current_masks = [sample_mask(decode_rle(candidate["segmentation"], rgb.shape[:2]), box, int(cfg.get("patch_size", 128)))
                             for candidate, box in zip(subset, boxes)]
            current = torch.from_numpy(np.ascontiguousarray(np.stack(current_masks)[:, None], dtype=np.float32)).to(device)
            amp = torch.autocast("cuda", enabled=True) if device.type == "cuda" and cfg.get("amp", True) else nullcontext()
            with amp:
                logits = system.verify(patches, current, mode=head)
            if logits.shape != (len(subset),) or not bool(torch.isfinite(logits).all()):
                raise ValueError("Quality head must return one finite logit per candidate.")
            quality = logits.float().sigmoid().cpu().numpy()
            for candidate, value in zip(subset, quality):
                base_score = float(candidate["base_score"])
                score = base_score * float(value)
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("Calibrated score is not a finite probability.")
                scored.append({**candidate, "score": score, "quality_score": float(value), "quality_head": head})
    return scored


def predict_all(base, system, ds, base_cfg, cfg, modes=None):
    """Collect once per image, then return requested controlled experiment modes.

    A system is optional only for base-only inference. This function consults
    dataset RGB and record dimensions/IDs; any returned GT masks are discarded.
    It never filters final scores, merges refined instances or introduces GT
    proposals. The returned lists share candidate IDs/order and candidate count.
    """
    modes = MODES if modes is None else tuple(modes)
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError(f"modes must be a nonempty unique subset of {MODES}.")
    if system is None and modes != ("base",):
        raise ValueError("A refinement system is required for all modes except base-only inference.")
    result = {mode: [] for mode in modes}
    for index in tqdm(range(len(ds)), desc="V3 native inference", leave=False):
        rgb, _ = ds.read_raw(index)
        _validate_rgb(rgb)
        record = ds.records[index]
        if rgb.shape[:2] != (int(record["height"]), int(record["width"])):
            raise ValueError("Dataset record and native image dimensions disagree.")
        candidates = collect_candidates(base, rgb, base_cfg, image_id=int(record["image_id"]))
        if "base" in modes:
            result["base"].extend(candidates)
        if "verified" in modes:
            result["verified"].extend(_verify_candidates(system, rgb, candidates, cfg, "coarse"))
        if "refined" in modes or "refined_verified" in modes:
            refined = refine_candidates(system, rgb, candidates, cfg, refiner="prior")
            if "refined" in modes:
                result["refined"].extend(refined)
            if "refined_verified" in modes:
                result["refined_verified"].extend(_verify_candidates(system, rgb, refined, cfg, "refined"))
        if "plain_refined" in modes:
            result["plain_refined"].extend(refine_candidates(system, rgb, candidates, cfg, refiner="plain"))
    return result


def candidate_coverage_audit(base, ds, base_cfg, cfg):
    """Validation-only crop availability and coarse IoU recall diagnostics.

    This is NOT an AP upper bound: different GTs may rely on the same candidate,
    availability says nothing about learned refinement quality or score ranking,
    and candidate/crop assignment here is deliberately diagnostic only.
    """
    if getattr(ds, "split", None) not in {"valid", "val"} or bool(getattr(ds, "training", False)):
        raise ValueError("Candidate coverage audit is restricted to an unaugmented validation split.")
    coverage_threshold = float(cfg.get("min_gt_coverage", 0.95))
    rows, coarse_ious, coverage_values = [], [], []
    total_candidates = 0
    for index in tqdm(range(len(ds)), desc="Valid crop coverage audit", leave=False):
        rgb, gt_masks = ds.read_raw(index)
        record = ds.records[index]
        candidates = collect_candidates(base, rgb, base_cfg, image_id=int(record["image_id"]))
        total_candidates += len(candidates)
        boxes = [candidate_box(candidate["center"], candidate["rays"], rgb.shape[:2], cfg) for candidate in candidates]
        gt_rles = [encode_rle(mask) for mask in gt_masks]
        if candidates and len(gt_rles):
            ious = mask_utils.iou([candidate["segmentation"] for candidate in candidates], gt_rles, [0] * len(gt_rles))
            best_coarse = np.asarray(ious).max(axis=0).astype(float).tolist()
        else:
            best_coarse = [0.0] * len(gt_rles)
        best_coverage = []
        for mask in gt_masks:
            yy, xx = np.nonzero(mask)
            if not len(xx):
                raise ValueError("Coverage audit encountered an empty GT instance.")
            px, py = xx + 0.5, yy + 0.5
            available = [float(((px >= box[0]) & (px < box[2]) & (py >= box[1]) & (py < box[3])).mean()) for box in boxes]
            best_coverage.append(max(available, default=0.0))
        coarse_ious.extend(best_coarse)
        coverage_values.extend(best_coverage)
        rows.append({"image_id": int(record["image_id"]), "file_name": record["file_name"],
                     "n_gt": len(gt_rles), "n_candidates": len(candidates),
                     "best_coarse_iou_per_gt": best_coarse, "best_crop_coverage_per_gt": best_coverage})
    n_gt = len(coarse_ious)
    return {"split": "valid", "n_images": len(ds), "n_gt": n_gt, "n_candidates": total_candidates,
            "coarse_mask_recall50_any_candidate": float(np.mean(np.asarray(coarse_ious) >= 0.5)) if n_gt else None,
            "coarse_mask_recall75_any_candidate": float(np.mean(np.asarray(coarse_ious) >= 0.75)) if n_gt else None,
            "gt_fraction_with_crop_coverage": float(np.mean(np.asarray(coverage_values) >= coverage_threshold)) if n_gt else None,
            "crop_coverage_threshold": coverage_threshold,
            "dataset_fingerprint": getattr(ds, "fingerprint", None), "per_image": rows,
            "not_an_ap_upper_bound": True,
            "notes": ["Independent best candidate per GT; multiple GTs may share one candidate.",
                      "Crop availability does not establish mask recoverability, one-to-one recall, score quality or AP.",
                      "GTs are used only for this validation diagnostic, never for inference or candidate creation."]}
