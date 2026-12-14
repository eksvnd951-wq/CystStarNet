"""Valid-region detector losses and class-balanced verifier supervision."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def detection_loss(outputs: dict, targets: dict, cfg: dict) -> dict:
    # Explicit float32 loss arithmetic remains stable inside CUDA autocast.
    heat_logits = outputs['heatmap_logits'].float()
    heat_gt = targets['heatmap'].to(device=heat_logits.device, dtype=torch.float32)
    valid = targets['valid'].to(device=heat_logits.device, dtype=torch.float32)
    fg_gt = targets['foreground'].to(device=heat_logits.device, dtype=torch.float32)
    if heat_logits.shape != heat_gt.shape or valid.shape != heat_gt.shape:
        raise ValueError('Heatmap outputs, targets and valid mask must share B1HW shape.')
    positive = (heat_gt == 1).float() * valid
    negative = (heat_gt < 1).float() * valid
    probability = heat_logits.sigmoid()
    positive_loss = -F.logsigmoid(heat_logits) * (1. - probability).square() * positive
    negative_loss = -F.logsigmoid(-heat_logits) * probability.square() * (1. - heat_gt).pow(4) * negative
    n_positive = positive.sum()
    normalizer = torch.where(n_positive > 0, n_positive, valid.sum().clamp_min(1.))
    heatmap = (positive_loss.sum() + negative_loss.sum()) / normalizer

    fg_logits = outputs['foreground_logits'].float()
    if fg_logits.shape != fg_gt.shape:
        raise ValueError('Foreground logits and targets must share B1HW shape.')
    foreground_bce = (F.binary_cross_entropy_with_logits(fg_logits, fg_gt, reduction='none') * valid).sum()
    foreground_bce = foreground_bce / valid.sum().clamp_min(1.)
    fg_probability = fg_logits.sigmoid()
    intersection = (fg_probability * fg_gt * valid).sum(dim=(1, 2, 3))
    denominator = ((fg_probability + fg_gt) * valid).sum(dim=(1, 2, 3))
    dice_per_image = 1. - (2. * intersection + 1.) / (denominator + 1.)
    has_valid = (valid.sum(dim=(1, 2, 3)) > 0).float()
    foreground_dice = (dice_per_image * has_valid).sum() / has_valid.sum().clamp_min(1.)

    indices = targets['indices'].to(device=heat_logits.device, dtype=torch.long)
    if len(indices):
        b, y, x = indices.unbind(dim=1)
        reg_valid = valid[b, 0, y, x]
        offsets = outputs['offset'].float().permute(0, 2, 3, 1)[b, y, x]
        rays = outputs['rays'].float().permute(0, 2, 3, 1)[b, y, x]
        target_offsets = targets['offsets'].to(device=heat_logits.device, dtype=torch.float32)
        target_rays = targets['rays'].to(device=heat_logits.device, dtype=torch.float32)
        if offsets.shape != target_offsets.shape or rays.shape != target_rays.shape:
            raise ValueError('Sparse offset/ray prediction and target dimensions differ.')
        offset_elements = F.smooth_l1_loss(offsets, target_offsets, reduction='none',
                                            beta=float(cfg.get('offset_smooth_l1_beta', .1))).mean(dim=1)
        ray_elements = F.smooth_l1_loss(torch.log1p(rays.clamp_min(0)), torch.log1p(target_rays.clamp_min(0)),
                                        reduction='none', beta=float(cfg.get('ray_smooth_l1_beta', .1))).mean(dim=1)
        offset = (offset_elements * reg_valid).sum() / reg_valid.sum().clamp_min(1.)
        ray = (ray_elements * reg_valid).sum() / reg_valid.sum().clamp_min(1.)
    else:
        # Graph-connected zeros make empty-image backprop and gradient tests valid.
        offset = outputs['offset'].float().sum() * 0.
        ray = outputs['rays'].float().sum() * 0.
    foreground = foreground_bce + foreground_dice
    total = (float(cfg.get('loss_heatmap_weight', 1.)) * heatmap
             + float(cfg.get('loss_offset_weight', 1.)) * offset
             + float(cfg.get('loss_ray_weight', 1.)) * ray
             + float(cfg.get('loss_foreground_weight', 1.)) * foreground)
    return {'loss': total, 'heatmap': heatmap, 'offset': offset, 'ray': ray,
            'foreground': foreground, 'foreground_bce': foreground_bce, 'foreground_dice': foreground_dice}


def verification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Equal positive/negative class weight when both exist, robust single-class BCE."""
    logits = logits.reshape(-1).float()
    labels = labels.to(device=logits.device, dtype=torch.float32).reshape(-1)
    if logits.shape != labels.shape:
        raise ValueError('Verifier logits and labels must have the same number of elements.')
    if not len(logits):
        return logits.sum() * 0.
    if not bool(torch.isfinite(labels).all()) or not bool(((labels == 0) | (labels == 1)).all()):
        raise ValueError('Verifier labels must be finite binary 0/1 values.')
    elements = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    positive, negative = labels == 1, labels == 0
    if bool(positive.any()) and bool(negative.any()):
        return .5 * (elements[positive].mean() + elements[negative].mean())
    return elements.mean()
