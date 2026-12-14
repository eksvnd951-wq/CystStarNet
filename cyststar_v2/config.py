"""Explicit experiment settings. Never put Roboflow credentials in this dict."""
from copy import deepcopy
import math

DEFAULTS = {
    'seed': 42, 'base_epochs': 150, 'verifier_epochs': 30,
    'batch_size': 2, 'num_workers': 2, 'lr': 1e-4,
    'backbone_lr_factor': .1, 'verifier_lr': 3e-4, 'weight_decay': 1e-4,
    'min_lr_ratio': .01, 'grad_clip': 5., 'amp': True, 'freeze_bn': True,
    'backbone_name': 'hrnet_w18_small_v2', 'feature_channels': 96,
    'verifier_hidden': 64, 'n_rays': 32, 'stride': 4,
    'crop_size': 640, 'positive_crop_prob': .7, 'min_visible_fraction': .5,
    'eval_every': 5, 'verifier_eval_every': 5, 'candidate_max_dets': 300,
    'proposal_min_score': .001, 'ap_min_score': 0., 'mask_threshold': .5,
    'mask_nms_iou': .5, 'operating_threshold': .5,
    'tile_size': 640, 'tile_overlap': .25, 'inference_mode': 'full',
    'max_ray_pixels': 512., 'verifier_candidates': 64,
    'verifier_positive_iou': .5, 'verifier_negative_iou': .1,
    'verifier_positive_fraction': .5, 'roi_grid_size': 6,
    'roi_sample_points': 32, 'ring_scales': [.75, 1., 1.25],
    'inner_scales': [.25, .5, .75], 'calibration_alpha': 1.,
    'loss_heatmap_weight': 1., 'loss_ray_weight': 1.,
    'loss_offset_weight': 1., 'loss_foreground_weight': 1.,
    'base_resume_path': None, 'verifier_resume_path': None,
    'live_plot': True,
}


def resolve_config(cfg=None):
    cfg = {**deepcopy(DEFAULTS), **deepcopy(dict(cfg or {}))}
    for key in ('base_epochs', 'verifier_epochs', 'batch_size', 'feature_channels',
                'verifier_hidden', 'n_rays', 'stride', 'crop_size', 'eval_every',
                'verifier_eval_every', 'candidate_max_dets', 'tile_size',
                'verifier_candidates', 'roi_grid_size', 'roi_sample_points'):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['stride'] not in (2, 4, 8):
        raise ValueError('stride must be 2, 4, or 8; document changes between runs')
    if cfg['n_rays'] < 8:
        raise ValueError('Use at least eight rays')
    if cfg['feature_channels'] % 8:
        raise ValueError('feature_channels must be divisible by 8 for GroupNorm')
    if cfg['roi_sample_points'] != cfg['n_rays'] or cfg['roi_grid_size']**2 < cfg['n_rays']:
        raise ValueError('ROI control must sample exactly n_rays sites from a sufficiently large grid')
    if cfg['num_workers'] < 0:
        raise ValueError('num_workers must be nonnegative')
    for key in ('lr', 'backbone_lr_factor', 'verifier_lr', 'grad_clip', 'max_ray_pixels'):
        if not math.isfinite(float(cfg[key])) or cfg[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('positive_crop_prob', 'min_visible_fraction', 'mask_nms_iou',
                'operating_threshold', 'verifier_positive_iou', 'verifier_negative_iou',
                'verifier_positive_fraction', 'min_lr_ratio'):
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f'{key} must be in [0,1]')
    if cfg['ap_min_score'] != 0:
        raise ValueError('ap_min_score must be 0 to retain the identical candidate pool after verification')
    if not 0 < cfg['proposal_min_score'] < 1 or not 0 <= cfg['tile_overlap'] < 1:
        raise ValueError('Invalid proposal_min_score or tile_overlap')
    if not cfg['verifier_negative_iou'] < cfg['verifier_positive_iou']:
        raise ValueError('Verifier ambiguous interval must be nonempty')
    if cfg['calibration_alpha'] != 1.:
        raise ValueError('This controlled experiment fixes calibration_alpha=1; no extra score tuning')
    for key in ('ring_scales', 'inner_scales'):
        values = cfg[key]
        if len(values) != 3 or any(not math.isfinite(float(v)) or v <= 0 for v in values) or values != sorted(values):
            raise ValueError(f'{key} must contain three increasing positive scales')
    if cfg['inference_mode'] not in ('full', 'tiled'):
        raise ValueError('inference_mode must be full or tiled')
    return cfg
