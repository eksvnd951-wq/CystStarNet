"""Custom radial detector + matched-parameter candidate verification heads.

No Mask R-CNN is used. The pre-existing HRNet encoder is explicitly attributed;
the research candidate is contour-aligned interior/exterior feature sampling.
Verification changes candidate scores, never the base candidate masks.
"""
from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F

from .config import resolve_config


def pack_images(images, size_divisible=32):
    if not images:
        raise ValueError('Empty image batch')
    sizes = [(int(x.shape[-2]), int(x.shape[-1])) for x in images]
    if any(x.ndim != 3 or x.shape[0] != 3 for x in images):
        raise ValueError('Input must be RGB CHW')
    height = math.ceil(max(h for h, _ in sizes) / size_divisible) * size_divisible
    width = math.ceil(max(w for _, w in sizes) / size_divisible) * size_divisible
    batch = images[0].new_zeros((len(images), 3, height, width))
    for i, (image, (h, w)) in enumerate(zip(images, sizes)):
        batch[i, :, :h, :w] = image
    return batch, sizes


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.SiLU())


class PointVerifier(nn.Module):
    """Identical classifier topology for all three sampling controls."""
    def __init__(self, channels, hidden):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(3 * channels + 3, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, tokens):
        if tokens.shape[0] == 0:
            return tokens.new_empty((0,)) + sum(p.sum() * 0 for p in self.parameters())
        embedded = self.point(tokens)
        pooled = torch.cat([embedded.mean(1), embedded.amax(1)], -1)
        return self.output(pooled).squeeze(-1)


def sampling_points(proposals, mode, cfg):
    """N x sites x 3 x xy continuous coordinates, detached proposal geometry.

    Every head sees exactly 3*n_rays sampled feature vectors. The rectangular
    control encodes local x/y changes; radial variants encode radial changes.
    This is a rectangular sampling control, not a claim to reproduce ROIAlign.
    """
    centers, rays = proposals['center'].detach().float(), proposals['rays'].detach().float()
    count = len(centers)
    angles = torch.arange(cfg['n_rays'], device=rays.device, dtype=torch.float32) * (2 * math.pi / cfg['n_rays'])
    directions = torch.stack([angles.cos(), angles.sin()], -1)
    if mode in ('inner', 'contour'):
        scales = torch.tensor(cfg['inner_scales'] if mode == 'inner' else cfg['ring_scales'],
                              device=rays.device, dtype=torch.float32)
        return centers[:, None, None] + rays[:, :, None, None] * directions[None, :, None] * scales[None, None, :, None]
    if mode != 'roi':
        raise ValueError('Unknown verification mode')
    vertices = centers[:, None] + rays[:, :, None] * directions[None]
    low, high = vertices.amin(1), vertices.amax(1)
    span = (high - low).clamp_min(1.)
    grid_size = cfg['roi_grid_size']
    t = (torch.arange(grid_size, device=rays.device, dtype=torch.float32) + .5) / grid_size
    gy, gx = torch.meshgrid(t, t, indexing='ij')
    square = torch.stack([gx.flatten(), gy.flatten()], -1)
    # Deterministic near-uniform subset: same number of sites as polar sampling.
    indices = torch.linspace(0, len(square)-1, cfg['n_rays'], device=rays.device).round().long()
    middle = low[:, None] + square[indices][None] * span[:, None]
    shift_x = torch.stack([span[:, 0] / (2 * grid_size), torch.zeros(count, device=rays.device)], -1)
    shift_y = torch.stack([torch.zeros(count, device=rays.device), span[:, 1] / (2 * grid_size)], -1)
    return torch.stack([middle, middle + shift_x[:, None], middle + shift_y[:, None]], 2)


def sample_tokens(features, proposals, mode, cfg):
    """Differentiable feature sampling with true, unpadded image validity."""
    points = sampling_points(proposals, mode, cfg)
    n, sites = points.shape[:2]
    channels, hf, wf = features.shape[1:]
    if n == 0:
        return features.new_empty((0, sites, 3 * channels + 3), dtype=torch.float32)
    batch_indices = proposals['batch_indices'].long()
    if (batch_indices < 0).any() or (batch_indices >= len(features)).any():
        raise ValueError('Invalid proposal batch index')
    if 'image_sizes' not in proposals:
        raise ValueError('Proposals must include image_sizes; padded map dimensions are not valid image bounds')
    sizes = proposals['image_sizes'].to(device=features.device, dtype=torch.float32)
    if sizes.shape != (n, 2) or not bool((sizes > 0).all()):
        raise ValueError('image_sizes must be positive Nx2 (height,width)')
    width, height = sizes[:, 1, None, None], sizes[:, 0, None, None]
    valid = ((points[..., 0] >= .5) & (points[..., 0] <= width-.5) &
             (points[..., 1] >= .5) & (points[..., 1] <= height-.5))
    # Feature maps define centers at stride*(index+.5). align_corners=False
    # and this mapping use the same convention as target construction/decoding.
    normalizer = points.new_tensor([wf * cfg['stride'], hf * cfg['stride']])
    grid = 2 * points / normalizer - 1
    sampled = features.new_zeros((n, sites, 3, channels), dtype=torch.float32)
    # Do not repeat the full feature map once per proposal (large memory cost).
    with torch.autocast(device_type=features.device.type, enabled=False):
        for b in batch_indices.unique(sorted=True):
            keep = torch.nonzero(batch_indices == b, as_tuple=False).flatten()
            query = grid[keep].reshape(1, -1, 1, 2)
            values = F.grid_sample(features[int(b):int(b)+1].float(), query.float(),
                                   mode='bilinear', padding_mode='zeros', align_corners=False)
            values = values[0, :, :, 0].T.reshape(len(keep), sites, 3, channels)
            sampled[keep] = values
    sampled = sampled * valid[..., None]
    first, second, third = sampled.unbind(2)
    return torch.cat([first, second - first, third - second, valid.float()], -1)


class CystStarNetV2(nn.Module):
    def __init__(self, cfg=None, pretrained=True, backbone=None):
        super().__init__()
        self.cfg = resolve_config(cfg)
        if backbone is None:
            import timm
            backbone = timm.create_model(self.cfg['backbone_name'], pretrained=pretrained,
                                          features_only=True, feature_location='',
                                          out_indices=(1, 2, 3, 4), in_chans=3)
        self.backbone = backbone
        channels = self.cfg['feature_channels']
        self.fuse = nn.Sequential(nn.Conv2d(sum(backbone.feature_info.channels()), channels, 1, bias=False),
                                  nn.GroupNorm(8, channels), nn.SiLU(), _block(channels, channels))
        self.heatmap = nn.Sequential(_block(channels, channels), nn.Conv2d(channels, 1, 1))
        self.offset_head = nn.Conv2d(channels, 2, 1)
        self.ray_head = nn.Sequential(_block(channels, channels), nn.Conv2d(channels, self.cfg['n_rays'], 1))
        self.foreground = nn.Sequential(_block(channels, channels), nn.Conv2d(channels, 1, 1))
        nn.init.constant_(self.heatmap[-1].bias, -2.19)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        template = PointVerifier(channels, self.cfg['verifier_hidden'])
        self.verifiers = nn.ModuleDict({mode: deepcopy(template) for mode in ('roi', 'inner', 'contour')})
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('image_std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, batch):
        if batch.ndim != 4 or batch.shape[1] != 3:
            raise ValueError('Expected BCHW RGB batch')
        fs = self.backbone((batch - self.image_mean) / self.image_std)
        output_size = (math.ceil(batch.shape[-2] / self.cfg['stride']),
                       math.ceil(batch.shape[-1] / self.cfg['stride']))
        features = self.fuse(torch.cat([F.interpolate(f, size=output_size, mode='bilinear', align_corners=False)
                                        for f in fs], 1))
        rays = (F.softplus(self.ray_head(features).float()) * 16.).clamp(max=self.cfg['max_ray_pixels'])
        return {'features': features, 'heatmap_logits': self.heatmap(features),
                'offset': .5 * self.offset_head(features).tanh(), 'rays': rays,
                'foreground_logits': self.foreground(features)}

    def verify(self, features, proposals, mode='contour'):
        if mode not in self.verifiers:
            raise ValueError(f'Unknown verifier {mode}')
        tokens = sample_tokens(features, proposals, mode, self.cfg)
        return self.verifiers[mode](tokens)

    def parameter_report(self):
        report = {'total_parameters': sum(p.numel() for p in self.parameters()),
                  'verifier_parameters': {k: sum(p.numel() for p in v.parameters()) for k, v in self.verifiers.items()},
                  'feature_samples_per_candidate': 3 * self.cfg['n_rays'],
                  'encoder': self.cfg['backbone_name'], 'pretraining': 'ImageNet encoder (unless pretrained=False)'}
        report['base_parameters'] = report['total_parameters'] - sum(report['verifier_parameters'].values())
        return report
