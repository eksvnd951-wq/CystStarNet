"""Center/ray candidate decoding and training-only verifier proposal sampling.

Coordinates are continuous image coordinates: pixel (y,x) has center
(x+.5,y+.5). Ray zero points east; increasing angles rotate towards image-down.
All radial polygon consumers share ``polygon_mask``. Rasterization tests exact
pixel-center inclusion in the continuous star polygon, without rounding vertices.
"""
from __future__ import annotations

import math

import numpy as np
from .geometry import polygon_vertices, _polygon_crop, polygon_mask
import torch
import torch.nn.functional as F


_PROPOSAL_KEYS = ("center", "rays", "scores", "batch_indices", "image_sizes")


def _empty(device, n_rays):
    return {"center": torch.empty((0, 2), device=device, dtype=torch.float32),
            "rays": torch.empty((0, n_rays), device=device, dtype=torch.float32),
            "scores": torch.empty(0, device=device, dtype=torch.float32),
            "batch_indices": torch.empty(0, device=device, dtype=torch.long),
            "image_sizes": torch.empty((0, 2), device=device, dtype=torch.long)}


@torch.no_grad()
def decode_candidates(outputs, image_sizes, cfg, min_score=None, topk=None):
    """Decode detached peaks, excluding padding before peak extraction/top-k.

    No GT is consulted. The same base candidate pool is used by every verifier
    control. Operational confidence thresholds are deliberately absent.
    """
    logits = outputs["heatmap_logits"].detach().float()
    offsets = outputs["offset"].detach().float()
    rays = outputs["rays"].detach().float()
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("heatmap_logits must have shape Bx1xHfxWf.")
    batch, _, hf, wf = logits.shape
    n_rays = int(cfg.get("n_rays", rays.shape[1]))
    if offsets.shape != (batch, 2, hf, wf) or rays.shape != (batch, n_rays, hf, wf):
        raise ValueError("Offset/ray output shapes disagree with the heatmap.")
    if len(image_sizes) != batch:
        raise ValueError("image_sizes must contain one native H,W per batch item.")
    stride = float(cfg.get("stride", 4))
    floor = float(cfg.get("proposal_min_score", 0.001) if min_score is None else min_score)
    limit = int(cfg.get("candidate_max_dets", 300) if topk is None else topk)
    if not math.isfinite(stride) or stride <= 0 or not math.isfinite(floor) or not 0 <= floor < 1 or limit < 1:
        raise ValueError("Invalid stride, proposal score floor or candidate cap.")
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(offsets).all()):
        raise ValueError("Non-finite center-head predictions.")
    grid_y, grid_x = torch.meshgrid(torch.arange(hf, device=logits.device), torch.arange(wf, device=logits.device), indexing="ij")
    decoded = []
    for b, (height, width) in enumerate(image_sizes):
        height, width = int(height), int(width)
        if height < 1 or width < 1:
            raise ValueError("Native image dimensions must be positive.")
        center_x = (grid_x + 0.5 + offsets[b, 0]) * stride
        center_y = (grid_y + 0.5 + offsets[b, 1]) * stride
        valid = (center_x >= 0) & (center_x < width) & (center_y >= 0) & (center_y < height)
        score = logits[b, 0].sigmoid()
        search = score.masked_fill(~valid, -1.0)
        pooled = F.max_pool2d(search[None, None], 3, stride=1, padding=1)[0, 0]
        locations = torch.nonzero(valid & (search == pooled) & (score >= floor), as_tuple=False)
        if not len(locations):
            decoded.append(_empty(logits.device, n_rays))
            continue
        y, x = locations[:, 0], locations[:, 1]
        order = torch.argsort(score[y, x], descending=True, stable=True)[:limit]
        y, x = y[order], x[order]
        # Index the explicit H,W,R view so advanced indexing cannot reorder
        # the ray and candidate dimensions when a batch scalar is mixed in.
        selected_rays = rays[b].permute(1, 2, 0)[y, x].contiguous()
        if not bool(torch.isfinite(selected_rays).all()) or bool((selected_rays < 0).any()):
            raise ValueError("Selected radial predictions are non-finite or negative.")
        count = len(y)
        decoded.append({"center": torch.stack((center_x[y, x], center_y[y, x]), dim=1),
                        "rays": selected_rays, "scores": score[y, x],
                        "batch_indices": torch.full((count,), b, device=logits.device, dtype=torch.long),
                        "image_sizes": torch.tensor([height, width], device=logits.device, dtype=torch.long).expand(count, 2).clone()})
    return decoded


def _gt_info(target, image_size):
    masks = target["masks"]
    if torch.is_tensor(masks):
        masks = masks.detach().cpu().numpy()
    masks = np.asarray(masks, dtype=np.uint8)
    if masks.ndim != 3 or tuple(masks.shape[1:]) != tuple(map(int, image_size)):
        raise ValueError("Training masks must have the true unpadded H,W.")
    boxes, areas = [], []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError("Training annotations must not contain empty instance masks.")
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        areas.append(int(len(xs)))
    return masks, boxes, areas


def _best_mask_iou(center, radii, image_size, masks, boxes, areas):
    crop, (x0, y0, x1, y1) = _polygon_crop(center, radii, image_size)
    pred_area = int(crop.sum())
    if pred_area == 0 or not len(masks):
        return 0.0
    best = 0.0
    for mask, (gx0, gy0, gx1, gy1), gt_area in zip(masks, boxes, areas):
        ix0, iy0, ix1, iy1 = max(x0, gx0), max(y0, gy0), min(x1, gx1), min(y1, gy1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        intersection = int(np.logical_and(crop[iy0-y0:iy1-y0, ix0-x0:ix1-x0], mask[iy0:iy1, ix0:ix1]).sum())
        best = max(best, intersection / (pred_area + gt_area - intersection))
    return float(best)


@torch.no_grad()
def match_training_proposals(outputs, targets, image_sizes, cfg):
    """Sample ONE detached proposal set for all verifier heads (training only).

    Positives/negatives are classified by actual binary-mask IoU. Ambiguous IoUs
    are ignored. Live detections are preferred; GT-derived jitter proposals are
    only added when too few live positives exist, and are accepted only if their
    measured IoU clears the same positive threshold. Empty-GT images supply real
    negative candidates. This function must never be called during inference.
    """
    if len(targets) != len(image_sizes):
        raise ValueError("One target dictionary is required per image.")
    cap = int(cfg.get("verifier_candidates", 64))
    positive_iou = float(cfg.get("verifier_positive_iou", 0.5))
    negative_iou = float(cfg.get("verifier_negative_iou", 0.1))
    fraction = float(cfg.get("verifier_positive_fraction", 0.5))
    if cap < 1 or not 0 <= negative_iou < positive_iou <= 1 or not 0 < fraction < 1:
        raise ValueError("Invalid verifier sampling cap, IoU thresholds or positive fraction.")
    positive_goal = max(1, int(round(cap * fraction)))
    live = decode_candidates(outputs, image_sizes, cfg)
    device = outputs["heatmap_logits"].device
    n_rays = int(cfg.get("n_rays", outputs["rays"].shape[1]))
    records, labels = [], []
    for b, (props, target, shape) in enumerate(zip(live, targets, image_sizes)):
        masks, boxes, areas = _gt_info(target, shape)
        centers = props["center"].cpu().numpy()
        radii = props["rays"].cpu().numpy()
        ious = np.array([_best_mask_iou(c, r, shape, masks, boxes, areas) for c, r in zip(centers, radii)])
        positive = np.flatnonzero(ious >= positive_iou)
        negative = np.flatnonzero(ious <= negative_iou)
        if len(positive) > positive_goal:
            positive = np.random.choice(positive, positive_goal, replace=False)
        selected = [{key: props[key][int(i)] for key in _PROPOSAL_KEYS} for i in positive]
        selected_labels = [1.0] * len(selected)
        if len(selected) < positive_goal and len(masks):
            from .targets import instance_geometry
            geometries = [instance_geometry(mask, cfg) for mask in masks]
            needed = positive_goal - len(selected)
            attempts = max(len(geometries), needed * 8)
            for attempt in range(attempts):
                if len(selected) >= positive_goal:
                    break
                index = attempt % len(geometries)
                center, rays = geometries[index]
                center = np.asarray(center, dtype=np.float64).copy()
                rays = np.asarray(rays, dtype=np.float64).copy()
                if attempt >= len(geometries):
                    center += np.random.normal(0, max(0.25, float(rays.mean()) * 0.04), size=2)
                    rays *= np.exp(np.random.normal(0, 0.035, size=len(rays)))
                rays = np.clip(rays, 0, float(cfg.get("max_ray_pixels", 512)))
                if not (0 <= center[0] < int(shape[1]) and 0 <= center[1] < int(shape[0])):
                    continue
                if _best_mask_iou(center, rays, shape, masks, boxes, areas) < positive_iou:
                    continue
                selected.append({"center": torch.as_tensor(center, device=device, dtype=torch.float32),
                                 "rays": torch.as_tensor(rays, device=device, dtype=torch.float32),
                                 "scores": torch.ones((), device=device),
                                 "batch_indices": torch.tensor(b, device=device, dtype=torch.long),
                                 "image_sizes": torch.tensor(shape, device=device, dtype=torch.long)})
                selected_labels.append(1.0)
        # Live proposals are already sorted by confidence: hard background is
        # sampled first. This never relabels ambiguous or unannotated GT objects.
        for index in negative[:max(0, cap - len(selected))]:
            selected.append({key: props[key][int(index)] for key in _PROPOSAL_KEYS})
            selected_labels.append(0.0)
        records.extend(selected)
        labels.extend(selected_labels)
    if not records:
        return _empty(device, n_rays), torch.empty(0, device=device, dtype=torch.float32)
    result = {key: torch.stack([record[key] for record in records]).detach() for key in _PROPOSAL_KEYS}
    return result, torch.tensor(labels, device=device, dtype=torch.float32)
