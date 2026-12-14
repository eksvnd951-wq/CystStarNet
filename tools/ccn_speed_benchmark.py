"""Inference time, parameters and FLOPs of CystStarNet (coarse, selective and full refinement) and YOLO-seg models.

Protocol (2026-11-20)
- Same photos, same device, batch 1. Photos are decoded into memory first, so disk reads and JPEG decoding are left
  out for every model. No labels are read: timing makes no accuracy claim, and only valid photos are used.
- Each configuration first runs ``--warmup`` photos untimed, then every photo ``--repeats`` times. CUDA work is
  synchronised before each clock read. Reported: mean, median and interquartile range of seconds per photo.
- Two output settings:
  * evaluation: the setting of the accuracy tables (score floor 0.001, at most 300 candidates per photo);
  * counting: only detections at or above the per-class count thresholds chosen on valid (``final_valid.json``).
- CystStarNet boundary refinement (prior refiner of run A, as in the paper) on three candidate sets of the
  evaluation setting: all candidates, candidates with score >= 0.10, and the counted detections.
- ``model only``: one forward pass of the network (CystStarNet: the full photo; YOLO: Ultralytics' own inference
  time at imgsz 1280), without decoding or masks.
FLOPs come from ``torch.utils.flop_counter`` (2 FLOPs per multiply-add) on the input size each model sees.

Run: python tools/ccn_speed_benchmark.py --data ../CCN-5-reviewed5 --runs "H:/내 드라이브/CCN_CystStarNet/runs"
     [--device cpu|cuda] [--yolo yolov8n=path/best.pt ...] [--repeats 3] [--limit N] [--out results_v4/speed]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ultralytics                                                     # noqa: E402  (before thread count is fixed)
import numpy as np                                                     # noqa: E402
from PIL import Image                                                  # noqa: E402
import torch                                                           # noqa: E402

from cyststar_v4 import ccn_star as cs                                 # noqa: E402
from cyststar_v4 import ccn_yolo as cy                                 # noqa: E402

CLASSES = ('CCN', 'FEMALE-CCN')
SELECTIVE_SCORE = 0.10
STAR_KEY, YOLO_S = 'BR2', ('yolov8s', 'yolo11s', 'yolo26s')
YOLO_IMGSZ, YOLO_PREDICT = cy.ARMS['full1280']['imgsz'], dict(cy.PREDICT)   # --defaults: 640, library NMS, no retina masks


def load_photos(data, split, limit=None):
    paths = sorted(p for p in (Path(data) / split / 'images').iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    paths = paths[:limit] if limit else paths
    photos = []
    for path in paths:
        with Image.open(path) as im:
            rgb = np.ascontiguousarray(np.asarray(im.convert('RGB')))
        photos.append((path.name, rgb, np.ascontiguousarray(rgb[..., ::-1])))     # RGB for CystStarNet, BGR for YOLO
    return photos


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def summary(samples):
    q = np.percentile(samples, [25, 75]) if samples else [float('nan')] * 2
    return {'mean_s': round(float(np.mean(samples)), 4), 'median_s': round(float(statistics.median(samples)), 4),
            'q25_s': round(float(q[0]), 4), 'q75_s': round(float(q[1]), 4), 'n': len(samples)}


def counted(dets, thresholds, key='score', cls=lambda d: d['category_id'] - 1):
    return [d for d in dets if d[key] >= thresholds[CLASSES[cls(d)]]]


def flops(module, *inputs):
    from torch.utils.flop_counter import FlopCounterMode
    counter = FlopCounterMode(display=False)
    with counter, torch.inference_mode():
        module(*inputs)
    return counter.get_total_flops()


def star_forward(model, rgb, device, cfg):
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(device=device, dtype=torch.float32) / 255.0
    batch, _ = cs.pack_images([tensor])
    amp = torch.autocast('cuda', enabled=True) if device == 'cuda' and cfg.get('amp', True) else torch.autocast('cpu', enabled=False)
    with torch.inference_mode(), amp:
        model(batch)
    return batch


def run_star(photos, base_path, a_dir, device, thresholds, repeats, warmup, log):
    from cyststar_v3.predict import refine_candidates
    from cyststar_v4.ccn_gallery import load_arm_a
    model, cfg, info = cs.load_mc(base_path, device=device)
    _, system, _, refine_cfg, _ = load_arm_a(Path(a_dir).parent, device)
    counting_cfg = dict(cfg, proposal_min_score=min(thresholds.values()))
    times = {k: [] for k in ('model_only', 'counting', 'evaluation', 'refine_all', 'refine_score010', 'refine_counted')}
    sizes = {k: [] for k in ('evaluation', 'score010', 'counted', 'counting')}

    def one(rgb, record):
        started = time.perf_counter(); star_forward(model, rgb, device, cfg); sync(device)
        t_model = time.perf_counter() - started
        started = time.perf_counter()
        dets = counted(cs.collect_candidates_any(model, rgb, counting_cfg, 0, 'full'), thresholds); sync(device)
        t_count = time.perf_counter() - started
        started = time.perf_counter(); coarse = cs.collect_candidates_any(model, rgb, cfg, 0, 'full'); sync(device)
        t_eval = time.perf_counter() - started
        subsets = {'refine_all': coarse, 'refine_score010': [c for c in coarse if c['score'] >= SELECTIVE_SCORE],
                   'refine_counted': counted(coarse, thresholds)}
        t_refine = {}
        for name, subset in subsets.items():
            started = time.perf_counter(); refine_candidates(system, rgb, subset, refine_cfg, refiner='prior'); sync(device)
            t_refine[name] = time.perf_counter() - started
        if record:
            times['model_only'].append(t_model); times['counting'].append(t_count); times['evaluation'].append(t_eval)
            for name, value in t_refine.items():
                times[name].append(value)
            sizes['evaluation'].append(len(coarse)); sizes['score010'].append(len(subsets['refine_score010']))
            sizes['counted'].append(len(subsets['refine_counted'])); sizes['counting'].append(len(dets))

    for _, rgb, _ in photos[:warmup]:
        one(rgb, False)
    for r in range(repeats):
        for k, (name, rgb, _) in enumerate(photos, 1):
            one(rgb, True)
        log(f'{STAR_KEY}: repeat {r + 1}/{repeats} done')
    batch = star_forward(model, photos[0][1], device, cfg)
    patch_cfg = refine_cfg
    one_candidate = cs.collect_candidates_any(model, photos[0][1], cfg, 0, 'full')[:1]
    from cyststar_v3.predict import _patch_for_candidate, _torch_patches
    arrays, _ = zip(*[_patch_for_candidate(photos[0][1], c, patch_cfg) for c in one_candidate])
    patches = _torch_patches(arrays, device)
    refiner_flops = flops(lambda p: system.refine(p, mode='prior'), patches)
    out ={'checkpoint': {k: info[k] for k in ('epoch', 'best_epoch', 'sha256')},
           'params': sum(p.numel() for p in model.parameters()), 'input_hw': list(batch.shape[-2:]),
           'gflops': round(flops(model, batch) / 1e9, 2), 'refiner_gflops_per_candidate': round(refiner_flops / 1e9, 3),
           'candidates_per_photo': {k: round(float(np.mean(v)), 1) for k, v in sizes.items()},
           'seconds': {k: summary(v) for k, v in times.items()}}
    pipe = {name: [a + b for a, b in zip(times['evaluation'], times[name])]
            for name in ('refine_all', 'refine_score010', 'refine_counted')}
    out['seconds'].update({f'evaluation+{k}': summary(v) for k, v in pipe.items()})
    del model, system
    return out


def run_yolo(photos, key, weights, device, thresholds, repeats, warmup, log):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    dev = 0 if device == 'cuda' else 'cpu'
    times = {k: [] for k in ('model_only', 'counting', 'evaluation')}
    sizes = {'evaluation': [], 'counting': []}
    counting_conf = min(thresholds.values())

    def one(bgr, record):
        started = time.perf_counter()
        result = model.predict(bgr, imgsz=YOLO_IMGSZ, device=dev, **{**YOLO_PREDICT, 'conf': counting_conf})[0]
        dets = counted(cy._detections(result), thresholds, cls=lambda d: d['cls']); sync(device)
        t_count = time.perf_counter() - started
        speed = result.speed['inference'] / 1000
        if device == 'cuda':        # on the CPU, restoring up to 300 full-size masks crashes Ultralytics (access violation)
            started = time.perf_counter()
            result = model.predict(bgr, imgsz=YOLO_IMGSZ, device=dev, **YOLO_PREDICT)[0]
            evaluation = cy._detections(result); sync(device)
            t_eval = time.perf_counter() - started
        if record:
            times['counting'].append(t_count); times['model_only'].append(speed)
            sizes['counting'].append(len(dets))
            if device == 'cuda':
                times['evaluation'].append(t_eval); sizes['evaluation'].append(len(evaluation))
        return result

    for _, _, bgr in photos[:warmup]:
        one(bgr, False)
    for r in range(repeats):
        for _, _, bgr in photos:
            result = one(bgr, True)
        log(f'{key}: repeat {r + 1}/{repeats} done')
    net = model.model
    h, w = result.orig_shape
    scale = YOLO_IMGSZ / max(h, w)
    hw = [int(np.ceil(h * scale / 32) * 32), int(np.ceil(w * scale / 32) * 32)]
    param = next(net.parameters())
    dummy = torch.zeros(1, 3, *hw, device=param.device, dtype=param.dtype)
    out = {'weights': str(weights), 'params': sum(p.numel() for p in net.parameters()), 'input_hw': hw,
           'gflops': round(flops(net, dummy) / 1e9, 2),
           'candidates_per_photo': {k: round(float(np.mean(v)), 1) for k, v in sizes.items() if v},
           'seconds': {k: summary(v) for k, v in times.items() if v}}
    del model
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--runs', required=True, help='Drive runs folder (star/, yolo/)')
    ap.add_argument('--valid-report', default=str(ROOT / 'results_v4/colab_ccn_star/7940a118c198/reports/final_valid.json'),
                    help='final_valid.json with the count thresholds chosen on valid')
    ap.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    ap.add_argument('--yolo', nargs='*', default=[], help='extra models as key=weights (count thresholds from --thresholds)')
    ap.add_argument('--thresholds', default=None, help='JSON with count thresholds of extra models (valid)')
    ap.add_argument('--split', default='valid')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--out', default=str(ROOT / 'results_v4/speed'))
    ap.add_argument('--defaults', action='store_true', help='YOLO at library defaults: imgsz 640, NMS IoU 0.7, no retina masks')
    args = ap.parse_args()
    global YOLO_IMGSZ, YOLO_PREDICT
    if args.defaults:
        YOLO_IMGSZ, YOLO_PREDICT = 640, {'conf': 0.001, 'max_det': 300, 'verbose': False}
    if args.split != 'valid':
        raise SystemExit('Timing uses valid photos only.')
    if args.device == 'cpu' or args.threads:                 # physical cores; importing Ultralytics leaves 1 thread
        torch.set_num_threads(args.threads or max(1, (os.cpu_count() or 2) // 2))
    runs = Path(args.runs)
    thresholds = json.loads(Path(args.valid_report).read_text(encoding='utf-8'))['count_thresholds']
    thresholds = {k.split('_')[0]: v for k, v in thresholds.items() if k.endswith(('_coarse', '_full1280'))}
    if args.thresholds:
        thresholds.update(json.loads(Path(args.thresholds).read_text(encoding='utf-8')))
    models = {key: runs / 'yolo' / f'r3_{key}' / 'weights' / 'best.pt' for key in YOLO_S}
    models.update(dict(item.split('=', 1) for item in args.yolo))
    photos = load_photos(args.data, args.split, args.limit)
    log = lambda m: print(time.strftime('%H:%M:%S'), m, flush=True)
    device_name = torch.cuda.get_device_name(0) if args.device == 'cuda' else platform.processor()
    log(f'{len(photos)} {args.split} photos, device {device_name}, torch threads {torch.get_num_threads()}')
    report = {'protocol': __doc__.split('Run:')[0].strip(), 'device': args.device, 'device_name': device_name,
              'torch': torch.__version__, 'ultralytics': ultralytics.__version__, 'threads': torch.get_num_threads(),
              'cpu_count': os.cpu_count(), 'split': args.split, 'photos': len(photos), 'repeats': args.repeats,
              'warmup': args.warmup, 'selective_score': SELECTIVE_SCORE, 'count_thresholds': thresholds,
              'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'models': {}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f'speed_{args.device}_{args.split}{"_limit" + str(args.limit) if args.limit else ""}.json'
    if target.is_file():
        report['models'] = json.loads(target.read_text(encoding='utf-8')).get('models', {})
    todo = [STAR_KEY, *models] if args.only is None else args.only
    for key in todo:
        if args.device == 'cuda':
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if key == STAR_KEY:
            entry = run_star(photos, runs / 'star' / 'BR2_round2' / 'base' / 'base_best.pt', runs / 'star' / 'A_merged',
                             args.device, thresholds[STAR_KEY], args.repeats, args.warmup, log)
        else:
            entry = run_yolo(photos, key, models[key], args.device, thresholds[key], args.repeats, args.warmup, log)
        if args.device == 'cuda':
            entry['peak_gpu_memory_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        entry['threads_after'] = torch.get_num_threads()
        report['models'][key] = entry
        target.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
        s = entry['seconds']
        log(f'{key}: params {entry["params"] / 1e6:.2f} M, {entry["gflops"]} GFLOPs, model {s["model_only"]["median_s"]:.3f} s, '
            f'counting {s["counting"]["median_s"]:.3f} s, evaluation {s.get("evaluation", {}).get("median_s")}')
    print('saved', target)


if __name__ == '__main__':
    main()
