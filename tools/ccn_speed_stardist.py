"""CPU time of the default StarDist (TensorFlow; run with the StarDist environment), timed as ccn_speed_benchmark.py times
the other models: valid photos, ``--warmup`` photos untimed, then every photo ``--repeats`` times, median seconds.

- model only: ``StarDist2D.predict`` (probability, distance and class maps; no NMS).
- counting: ``predict_instances`` with the probability threshold at the lower count threshold chosen on valid
  (score = probability x class probability, so no counted detection is lost), library NMS (0.4), detections counted per
  class at the count thresholds.

Run:  python tools/ccn_speed_stardist.py --data ../CCN-5-reviewed5 --model <runs>/defaults/stardist_default
          --thresholds results_v4/ccn_default_score/baseline_test.json [--threads 16]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
from PIL import Image

CLASSES = ('CCN', 'FEMALE-CCN')


def summary(samples):
    q = np.percentile(samples, [25, 75])
    return {'mean_s': round(float(np.mean(samples)), 4), 'median_s': round(float(statistics.median(samples)), 4),
            'q25_s': round(float(q[0]), 4), 'q75_s': round(float(q[1]), 4), 'n': len(samples)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True, help='folder holding model/ (config.json, weights_best.h5)')
    ap.add_argument('--thresholds', required=True, help='baseline_test.json of ccn_default_score (count thresholds, valid)')
    ap.add_argument('--key', default='DSD')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--out', default='results_v4/speed_defaults/speed_cpu_valid_stardist.json')
    args = ap.parse_args()
    threads = args.threads or max(1, (os.cpu_count() or 2) // 2)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    import stardist
    from stardist.models import StarDist2D
    thresholds = json.loads(Path(args.thresholds).read_text(encoding='utf-8'))['models'][args.key]['thresholds']
    floor = min(thresholds.values())
    model = StarDist2D(None, name='model', basedir=str(args.model))
    paths = sorted(p for p in (Path(args.data) / 'valid' / 'images').iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    paths = paths[:args.limit] if args.limit else paths
    photos = []
    for path in paths:
        with Image.open(path) as im:
            photos.append(np.asarray(im.convert('RGB')).astype(np.float32) / 255)
    log = lambda m: print(time.strftime('%H:%M:%S'), m, flush=True)
    log(f'{len(photos)} valid photos, TensorFlow {tf.__version__}, stardist {stardist.__version__}, {threads} threads')
    times, sizes = {'model_only': [], 'counting': []}, []

    def one(img, record):
        started = time.perf_counter(); model.predict(img)
        t_model = time.perf_counter() - started
        started = time.perf_counter()
        _, found = model.predict_instances(img, prob_thresh=floor)
        n = 0
        for prob, class_prob in zip(found['prob'], found['class_prob']):
            cls = int(np.argmax(class_prob[1:]))
            n += float(prob) * float(class_prob[1 + cls]) >= thresholds[CLASSES[cls]]
        t_count = time.perf_counter() - started
        if record:
            times['model_only'].append(t_model); times['counting'].append(t_count); sizes.append(n)

    for img in photos[:args.warmup]:
        one(img, False)
    for r in range(args.repeats):
        for img in photos:
            one(img, True)
        log(f'{args.key}: repeat {r + 1}/{args.repeats} done')
    report = {'protocol': __doc__.split('Run:')[0].strip(), 'device': 'cpu', 'device_name': platform.processor(),
              'tensorflow': tf.__version__, 'stardist': stardist.__version__, 'threads': threads,
              'cpu_count': os.cpu_count(), 'photos': len(photos), 'repeats': args.repeats, 'warmup': args.warmup,
              'count_thresholds': thresholds, 'nms_thresh': model.thresholds.nms,
              'time': time.strftime('%Y-%m-%d %H:%M:%S'),
              'models': {args.key: {'model': str(args.model), 'params': int(model.keras_model.count_params()),
                                    'input_hw': list(photos[0].shape[:2]),
                                    'candidates_per_photo': {'counting': round(float(np.mean(sizes)), 1)},
                                    'seconds': {k: summary(v) for k, v in times.items()}}}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    s = report['models'][args.key]['seconds']
    log(f'{args.key}: params {report["models"][args.key]["params"] / 1e6:.2f} M, model {s["model_only"]["median_s"]:.3f} s, '
        f'counting {s["counting"]["median_s"]:.3f} s')
    print('saved', args.out)


if __name__ == '__main__':
    main()
