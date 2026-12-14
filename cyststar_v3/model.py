"""Direct RGB pixel mask refiners and separate mask-conditioned score heads.

The local encoder reads original image crops. Its full-resolution skip does not
depend on interpolating the frozen detector's stride-four feature map.
"""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from .config import resolve_config


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.GroupNorm(8, cout), nn.SiLU())


class LocalMaskRefiner(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.full = block(6, width)
        self.half_stage = block(width, width*2, 2)
        self.quarter = block(width*2, width*4, 2)
        self.eighth = block(width*4, width*8, 2)
        self.up_quarter = block(width*12, width*4)
        self.up_half = block(width*6, width*2)
        self.up_full = block(width*3, width)
        self.mask = nn.Conv2d(width, 1, 1)

    @staticmethod
    def up(x, skip):
        return torch.cat([F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False), skip], 1)

    def forward(self, x):
        full = self.full(x)
        half = self.half_stage(full)
        quarter = self.quarter(half)
        low = self.eighth(quarter)
        quarter = self.up_quarter(self.up(low, quarter))
        half = self.up_half(self.up(quarter, half))
        return self.mask(self.up_full(self.up(half, full)))


class LocalMaskVerifier(nn.Module):
    """Learned score from RGB, supplied final mask, and its local surroundings.

The ring is a sampled context region, not a claim that all its pixels are GT
background. The output is an uncalibrated verification logit, not mask IoU.
"""
    def __init__(self, width=16):
        super().__init__()
        self.encoder = nn.Sequential(block(6, width, 2), block(width, width*2, 2))
        self.score = nn.Sequential(nn.Linear(width*6, width*4), nn.SiLU(), nn.Linear(width*4, 1))

    def forward(self, x):
        features = self.encoder(x)
        mask, valid = x[:, 3:4].clamp(0, 1), x[:, 5:6].clamp(0, 1)
        ring = (F.max_pool2d(mask, 5, stride=1, padding=2) - mask).clamp_min(0) * valid
        weights = [F.adaptive_avg_pool2d(w, features.shape[-2:]) for w in (valid, mask*valid, ring)]
        pooled = [(features*w).sum((2,3)) / w.sum((2,3)).clamp_min(1e-6) for w in weights]
        return self.score(torch.cat(pooled, 1)).squeeze(1)


class RefinementSystem(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = resolve_config(cfg)
        prototype = LocalMaskRefiner(self.cfg['refiner_width'])
        self.refiners = nn.ModuleDict({mode: deepcopy(prototype) for mode in ('plain','prior')})
        verifier = LocalMaskVerifier(self.cfg['refiner_width'])
        self.verifiers = nn.ModuleDict({mode: deepcopy(verifier) for mode in ('coarse','refined')})
        self.register_buffer('image_mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('image_std', torch.tensor([.229,.224,.225])[None,:,None,None])

    def _input(self, patches, mask):
        rgb = patches['rgb']
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('rgb must be Nx3xSxS in [0,1]')
        expected = (len(rgb),1,*rgb.shape[-2:])
        if any(value.shape != expected for value in (mask, patches['center'], patches['valid'])):
            raise ValueError('Mask, center and validity maps must align to RGB patches')
        valid = patches['valid'].float()
        color = (rgb.float()-self.image_mean)/self.image_std
        return torch.cat([color*valid, mask.float()*valid, patches['center'].float()*valid, valid], 1)

    def refine(self, patches, mode='prior'):
        if mode not in self.refiners:
            raise ValueError(f'Unknown refiner: {mode}')
        mask = patches['coarse'] if mode == 'prior' else torch.zeros_like(patches['coarse'])
        if len(mask) == 0:
            return mask + sum(p.sum()*0 for p in self.refiners[mode].parameters())
        return self.refiners[mode](self._input(patches, mask))

    def verify(self, patches, mask, mode='coarse'):
        if mode not in self.verifiers:
            raise ValueError(f'Unknown verifier: {mode}')
        if len(mask) == 0:
            return mask.new_empty((0,)) + sum(p.sum()*0 for p in self.verifiers[mode].parameters())
        return self.verifiers[mode](self._input(patches, mask))

    def parameter_report(self):
        return {'total_parameters': sum(p.numel() for p in self.parameters()),
                'refiner_parameters': {k: sum(p.numel() for p in v.parameters()) for k,v in self.refiners.items()},
                'verifier_parameters': {k: sum(p.numel() for p in v.parameters()) for k,v in self.verifiers.items()},
                'patch_size': self.cfg['patch_size'], 'input_channels': 6,
                'high_resolution_source': 'RGB crop with stride1 and stride2 learned skips',
                'plain_control': 'identical network with coarse-mask input channel zeroed'}
