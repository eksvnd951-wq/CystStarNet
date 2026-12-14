"""Settings for new local heads; V2 detector settings remain a separate dict."""
from copy import deepcopy
import math


DEFAULTS = {
    'patch_size': 128, 'crop_context': 1.5, 'min_crop_side': 24,
    'refiner_width': 16, 'refiner_epochs': 40, 'quality_epochs': 20,
    'patch_batch_size': 32, 'lr': 3e-4, 'weight_decay': 1e-4,
    'grad_clip': 5., 'amp': True, 'seed': 42, 'num_workers': 2,
    'eval_every': 5, 'boundary_weight': 1.0, 'boundary_width': 2,
    'train_candidates_per_image': 64, 'jitter_per_gt': 1,
    'max_jitter_per_image': 16, 'refine_match_iou': .1,
    'min_gt_coverage': .95, 'quality_positive_iou': .5,
    'quality_negative_iou': .1, 'mask_threshold': .5,
    'refine_empty_fallback': True, 'inference_chunk_size': 32,
    'refiner_resume_path': None, 'quality_resume_path': None,
    'live_plot': True, 'device': 'cuda',
}


def resolve_config(cfg=None):
    result = {**deepcopy(DEFAULTS), **deepcopy(dict(cfg or {}))}
    for key in ('patch_size','min_crop_side','refiner_width','refiner_epochs','quality_epochs',
                'patch_batch_size','eval_every','boundary_width','train_candidates_per_image',
                'inference_chunk_size'):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('num_workers','jitter_per_gt','max_jitter_per_image'):
        if not isinstance(result[key], int) or isinstance(result[key], bool) or result[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if result['patch_size'] < 32 or result['patch_size'] % 8:
        raise ValueError('patch_size must be >=32 and divisible by 8')
    if result['refiner_width'] < 8 or result['refiner_width'] % 8:
        raise ValueError('refiner_width must be >=8 and divisible by 8')
    for key in ('lr','grad_clip','crop_context'):
        if not math.isfinite(float(result[key])) or result[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if result['crop_context'] < 1:
        raise ValueError('crop_context must be >=1')
    for key in ('weight_decay','boundary_weight'):
        if not math.isfinite(float(result[key])) or result[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    for key in ('refine_match_iou','min_gt_coverage','quality_positive_iou',
                'quality_negative_iou','mask_threshold'):
        if not math.isfinite(float(result[key])) or not 0 <= result[key] <= 1:
            raise ValueError(f'{key} must be finite and in [0,1]')
    if not 0 < result['min_gt_coverage'] <= 1 or not 0 < result['mask_threshold'] < 1:
        raise ValueError('Invalid GT coverage or mask threshold')
    if result['quality_negative_iou'] >= result['quality_positive_iou']:
        raise ValueError('Quality ambiguous IoU interval must be nonempty')
    if result['refine_empty_fallback'] is not True:
        raise ValueError('This controlled experiment fixes empty-mask fallback to the coarse mask')
    return result
