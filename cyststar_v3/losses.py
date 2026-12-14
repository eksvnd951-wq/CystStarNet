"""Valid-pixel mask loss and explicitly ignored ambiguous quality labels."""
import torch
from torch.nn import functional as F


def refinement_loss(logits, target, valid, cfg):
    if logits.shape != target.shape or logits.shape != valid.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError('Mask loss inputs must have identical Nx1xSxS shape')
    if not len(logits):
        return logits.sum()*0
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits, target, valid = logits.float(), target.float(), valid.float()
        kernel = 2*int(cfg.get('boundary_width',2))+1
        dilation = F.max_pool2d(target, kernel, stride=1, padding=kernel//2)
        erosion = -F.max_pool2d(-target, kernel, stride=1, padding=kernel//2)
        boundary = (dilation-erosion).clamp(0,1)
        weight = valid * (1+float(cfg.get('boundary_weight',1.))*boundary)
        bce = (F.binary_cross_entropy_with_logits(logits,target,reduction='none')*weight).sum((1,2,3)) / weight.sum((1,2,3)).clamp_min(1)
        probabilities = logits.sigmoid()*valid
        truth = target*valid
        dice = 1-(2*(probabilities*truth).sum((1,2,3))+1)/(probabilities.sum((1,2,3))+truth.sum((1,2,3))+1)
        usable = (valid.sum((1,2,3))>0).float()
        return ((bce+dice)*usable).sum()/usable.sum().clamp_min(1)


def quality_loss(logits, labels):
    if logits.ndim != 1 or logits.shape != labels.shape:
        raise ValueError('Quality logits and labels must be aligned vectors')
    if not bool(((labels==-1)|(labels==0)|(labels==1)).all()):
        raise ValueError('Quality labels must be -1(ignore), 0 or 1')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        terms = [F.binary_cross_entropy_with_logits(logits[labels==label].float(), labels[labels==label].float())
                 for label in (0,1) if bool((labels==label).any())]
        return sum(terms)/len(terms) if terms else logits.sum()*0
