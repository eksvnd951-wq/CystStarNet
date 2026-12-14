"""One more baseline on the reviewed annotations: StarDist (multi-class).

Added after the test evaluation of the manuscript (post hoc comparison, approved 2026-12-11). Why: the comparison had
only YOLO models; StarDist is the existing star-convex method. Fixed before the run (nothing here depends on a test result):

- Same images, annotations and split as every other model. One run, seed 0. This script only trains and saves
  valid and test predictions (score floor 0.001, at most 300 detections per image); nothing is scored here except the
  validation metric used to keep a checkpoint. Count thresholds are chosen on valid and the test set is scored on the
  PC with the evaluator of the final round.
- StarDist: ``StarDist2D`` with 32 rays (as CystStarNet), RGB input divided by 255, grid (2, 2), two object classes,
  patches of 512 x 512, batch 4, 200 epochs of 100 steps, flips and 90-degree rotations, otherwise the defaults of the
  library, trained from random weights (the library has no pretrained two-class RGB model). The weights with the
  lowest validation loss are kept and the NMS threshold is the one ``optimize_thresholds`` finds on valid (the
  procedure of the library). Detections with object probability >= 0.01 are kept; the score of a detection is the
  object probability times the probability of its class; its mask is the 32-vertex polygon.

    python tools/ccn_baseline_runs.py --unit stardist --data D --runs R --out O

``--defaults`` (2026-12-13, decided by the user after the test results: comparison models are run as a user would run
them, with the settings of their libraries; post hoc, the runs above stay reported). Only what had been adapted to
these photographs goes back to the library setting; training length (100 epochs for every model), the checkpoint rule
of each library, the data, and the output protocol (score floor 0.001, at most 300 detections) do not change:
- YOLO (``--unit yolo``, the six models of the paper, Ultralytics 8.4.208): ``model.train(data, epochs=100, seed=0)``
  with everything else at its default (input 640, batch 16, optimizer 'auto', default augmentation: HSV 0.015 / 0.7 /
  0.4, horizontal flips, scale 0.5, mosaic, no vertical flips); ``best.pt`` as Ultralytics keeps it; prediction with
  the default input size and NMS (IoU 0.7, low-resolution masks scaled to the photo);
- StarDist: ``Config2D`` defaults (grid (1, 1), patches of 256 x 256, batch 4, 100 steps per epoch) and no augmentation
  (the library adds none unless given an augmenter), 100 epochs; the NMS threshold is the library default (0.4), because
  ``optimize_thresholds`` holds the distance maps of all validation photos in memory, which at grid (1, 1) exceeded the
  memory of the Colab runtime (process killed, 2026-12-14); the rest as above.
Hardware settings (data-loader workers, mixed precision) are not model options and stay as they were.

    python tools/ccn_baseline_runs.py --unit yolo --defaults --data D --runs R --out O
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPLITS = ('valid', 'test')
SEED = 0
MAX_DETS, SCORE_FLOOR = 300, .001
STARDIST = {'n_rays': 32, 'grid': (2, 2), 'patch': (512, 512), 'batch': 4, 'epochs': 200, 'steps': 100, 'prob_floor': .01}


def photos(root, split, limit=None):
    """[(path, width, height, [(class, pixel polygon)])] of one split, in file order."""
    from PIL import Image
    from cyststar_v4 import tiling as tl
    root, out = Path(root), []
    paths = sorted(p for p in (root / split / 'images').iterdir() if p.suffix.lower() in tl.IMAGE_EXTENSIONS)
    for path in paths[:limit] if limit else paths:
        with Image.open(path) as im:
            w, h = im.size
        out.append((path, w, h, tl.read_yolo_polygons(root / split / 'labels' / f'{path.stem}.txt', w, h)))
    return out


def read_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8).copy()


def entry(k, photo, dets):
    path, w, h, gt = photo
    dets = sorted((d for d in dets if d['score'] >= SCORE_FLOOR), key=lambda d: -d['score'])[:MAX_DETS]
    return {'id': k, 'file': path.name, 'width': w, 'height': h, 'gt': gt, 'dets': dets}


def valid_map50(images):
    from cyststar_v4 import ccn_star as cs
    from cyststar_v4 import ccn_stats as st
    terms = st.per_image_terms(images, len(cs.CLASS_NAMES))
    return float(st.summary(terms, range(len(images)), cs.CLASS_NAMES)['mAP50'])


def save(out, name, split, images, extra):
    from cyststar_v4 import ccn_gallery as cg
    out.mkdir(parents=True, exist_ok=True)
    cg.save_predictions(out / f'{name}_{split}.json.gz', name, images, extra={'split': split, 'seed': SEED, **extra})
    print(name, split, len(images), 'photos saved', flush=True)


PROFILE = {'suffix': '', 'vflip': True, 'augment_stardist': True}


# ---------------------------------------------------------------------------------------------------------------------
# StarDist
# ---------------------------------------------------------------------------------------------------------------------
def label_image(photo):
    """(instance label image, {label id: class 1..2}); a later annotation covers an earlier one where they overlap."""
    import cv2
    _, w, h, gt = photo
    labels, classes = np.zeros((h, w), np.int32), {}
    for k, (cls, polygon) in enumerate(gt, 1):
        cv2.fillPoly(labels, [np.round(np.asarray(polygon)).astype(np.int32)], int(k))
        classes[k] = int(cls) + 1
    present = set(np.unique(labels).tolist())
    assert len(gt) < 2 ** 16
    return labels.astype(np.uint16), {k: c for k, c in classes.items() if k in present}


def peak_memory_gb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # Linux reports kilobytes
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset / 2 ** 30


def scaled_on_disk(items, folder):
    """Photos as float32 in the 0-1 range, written to the local disk and memory-mapped.

    StarDist converts training images held in memory to float32 (about 38 MB per photo, 8.6 GB for the 228 training
    photos); a float32 memory map passes through that conversion without being loaded."""
    out = []
    for k, photo in enumerate(items):
        path = folder / f'{k:04d}.npy'
        page = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(photo[2], photo[1], 3))
        page[:] = read_rgb(photo[0]).astype(np.float32) / 255
        page.flush()
        del page
        out.append(np.load(path, mmap_mode='r'))
    return out


def compact_patch_index():
    """StarDist keeps, per training image, the list of patch centres it may sample (two 32-bit arrays, up to 25 MB per
    photo here); the same values are stored as 16-bit (image sides are below 65,536). Sampling is unchanged."""
    import stardist.models.base as base
    if not getattr(base.get_valid_inds, 'compact', False):
        original = base.get_valid_inds

        def compact(*a, **k):
            return tuple(v.astype(np.uint16) for v in original(*a, **k))
        compact.compact = True
        base.get_valid_inds = compact


def stardist_augment(x, y):
    """Flips and 90-degree rotations of one patch."""
    k = np.random.randint(4)
    x, y = np.rot90(x, k, axes=(0, 1)), np.rot90(y, k, axes=(0, 1))
    if np.random.rand() < .5:
        x, y = x[:, ::-1], y[:, ::-1]
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y)


def stardist_predict(model, items, nms):
    from cyststar_v4 import tiling as tl
    images = []
    for k, photo in enumerate(items, 1):
        path, w, h, _ = photo
        _, found = model.predict_instances(read_rgb(path).astype(np.float32) / 255, prob_thresh=STARDIST['prob_floor'],
                                           nms_thresh=nms)
        dets = []
        for coord, prob, class_prob in zip(found['coord'], found['prob'], found['class_prob']):
            cls = int(np.argmax(class_prob[1:]))                       # index 0 of the class head is the background
            polygon = np.stack([coord[1], coord[0]], axis=1)           # (x, y) of the 32 vertices
            rle = tl.polygon_rle(polygon, h, w)
            if rle is not None:
                dets.append({'cls': cls, 'score': float(prob) * float(class_prob[1 + cls]), 'rle': rle})
        images.append(entry(k, photo, dets))
    return images


def stardist(args):
    import tensorflow as tf
    import stardist as package
    from stardist.models import Config2D, StarDist2D
    cfg = {**STARDIST, 'epochs': args.epochs or STARDIST['epochs'], 'steps': args.steps or STARDIST['steps']}
    name, out = 'stardist_32rays' + PROFILE['suffix'], args.out / 'predictions'
    if all((out / f'{name}_{s}.json.gz').is_file() for s in SPLITS):
        print(name, 'predictions saved earlier, skipped')
        return
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    train, valid = photos(args.data, 'train', args.limit), photos(args.data, 'valid', args.limit)
    y_train, c_train = zip(*(label_image(p) for p in train))
    x_valid = [read_rgb(p[0]).astype(np.float32) / 255 for p in valid]
    y_valid, c_valid = zip(*(label_image(p) for p in valid))
    config = Config2D(n_rays=cfg['n_rays'], grid=cfg['grid'], n_channel_in=3, n_classes=2, use_gpu=False,
                      train_patch_size=cfg['patch'], train_batch_size=cfg['batch'], train_epochs=cfg['epochs'],
                      train_steps_per_epoch=cfg['steps'], train_tensorboard=False)
    directory = args.runs / ('stardist' + PROFILE['suffix'])
    done = directory / 'model' / 'thresholds.json'
    start = time.time()
    defaults = PROFILE['suffix'] == '_default'
    finished = all((directory / 'model' / f).is_file() for f in ('config.json', 'weights_best.h5', 'weights_last.h5'))
    if (done.is_file() or defaults) and (directory / 'trained.json').is_file():
        model = StarDist2D(None, name='model', basedir=str(directory))
        told = json.loads((directory / 'trained.json').read_text(encoding='utf-8'))
        print('trained earlier; weights and thresholds loaded', flush=True)
        if args.last:
            model.keras_model.load_weights(str(directory / 'model' / 'weights_last.h5'))
            print('weights of the last epoch loaded (weights_last.h5)', flush=True)
    elif defaults and finished and not args.last:
        # The training of 2026-12-14 (100 epochs) finished and saved its weights; the process was then killed in
        # optimize_thresholds (out of memory). The weights are loaded instead of training again.
        model = StarDist2D(None, name='model', basedir=str(directory))   # weights_best.h5 (lowest validation loss)
        log = args.out / 'log_stardist_training.txt'
        losses = [float(v) for v in re.findall(r'val_loss: ([0-9.]+)', log.read_text(encoding='utf-8'))] \
            if log.is_file() else []
        assert len(losses) == cfg['epochs'], (len(losses), cfg['epochs'])
        model_dir = directory / 'model'
        told = {'train_minutes': ((model_dir / 'weights_last.h5').stat().st_mtime
                                  - (model_dir / 'config.json').stat().st_mtime) / 60,
                'val_loss': losses, 'best_epoch_by_val_loss': int(np.argmin(losses)) + 1,
                'weights_used': 'lowest validation loss', 'thresholds': 'library defaults (not optimized)',
                'resumed': 'weights of the finished training loaded; optimize_thresholds had run out of memory'}
        (directory / 'trained.json').write_text(json.dumps(told, indent=1), encoding='utf-8')
        print('finished training found; weights loaded, library default thresholds', flush=True)
    else:
        import shutil
        import tempfile
        if directory.exists():                                         # an interrupted run starts again from epoch 1
            shutil.rmtree(directory)
        scratch = Path(tempfile.mkdtemp(prefix='stardist_train_'))     # local disk, not the Drive folder
        x_train = scaled_on_disk(train, scratch)
        compact_patch_index()
        model = StarDist2D(config, name='model', basedir=str(directory))
        history = model.train(x_train, list(y_train), classes=list(c_train), seed=SEED,
                              augmenter=stardist_augment if PROFILE['augment_stardist'] else None,
                              validation_data=(x_valid, list(y_valid), list(c_valid)))
        del x_train
        shutil.rmtree(scratch, ignore_errors=True)
        print(f'StarDist training: peak memory {peak_memory_gb():.1f} GB', flush=True)
        if args.last:                                                  # post hoc 100-epoch comparison (2026-12-13):
            model.keras_model.load_weights(str(directory / 'model' / 'weights_last.h5'))   # train() left the best ones loaded
            print('weights of the last epoch loaded (weights_last.h5)', flush=True)
        if not defaults:                                               # see the module docstring
            model.optimize_thresholds(x_valid, list(y_valid))
        losses = [float(v) for v in history.history.get('val_loss', [])]
        told = {'train_minutes': (time.time() - start) / 60, 'val_loss': losses,
                'best_epoch_by_val_loss': int(np.argmin(losses)) + 1 if losses else None,
                'weights_used': 'last epoch' if args.last else 'lowest validation loss',
                'thresholds': 'library defaults (not optimized)' if defaults else 'optimize_thresholds on valid'}
        (directory / 'trained.json').write_text(json.dumps(told, indent=1), encoding='utf-8')
    nms = float(model.thresholds.nms)
    extra = {'weights': str(directory / 'model'), 'settings': {**cfg, 'nms_thresh': nms,
                                                               'library_prob_thresh': float(model.thresholds.prob)}}
    for split in SPLITS:
        items = valid if split == 'valid' else photos(args.data, split, args.limit)
        started = time.time()
        images = stardist_predict(model, items, nms)
        print(f'StarDist {split}: {(time.time() - started) / len(items):.1f} s per photo', flush=True)
        if split == 'valid':
            told['valid_mask_mAP50'] = valid_map50(images)
            print('StarDist valid mask mAP50', round(told['valid_mask_mAP50'], 4), flush=True)
        save(out, name, split, images, extra)
    (args.out / f"stardist{PROFILE['suffix']}_run.json").write_text(json.dumps({
        **told, 'settings': extra['settings'], 'stardist': package.__version__, 'tensorflow': tf.__version__,
        'gpu': [d.name for d in tf.config.list_physical_devices('GPU')],
        'parameters_M': model.keras_model.count_params() / 1e6}, indent=1), encoding='utf-8')


# ---------------------------------------------------------------------------------------------------------------------
# YOLO at the defaults of Ultralytics (--defaults only)
# ---------------------------------------------------------------------------------------------------------------------
YOLO_MODELS = [('yolov8s', 'yolov8s-seg.pt'), ('yolo11s', 'yolo11s-seg.pt'), ('yolo26s', 'yolo26s-seg.pt'),
               ('yolov8n', 'yolov8n-seg.pt'), ('yolo11n', 'yolo11n-seg.pt'), ('yolo26n', 'yolo26n-seg.pt')]
YOLO_EPOCHS = 100


def yolo(args):
    import yaml
    from ultralytics import YOLO
    from cyststar_v4 import ccn_yolo as cy
    assert PROFILE['suffix'] == '_default', 'the YOLO unit runs only with --defaults'
    out, project = args.out / 'predictions', (args.runs / 'yolo_default').resolve()   # relative paths nest under runs/segment
    for key, weights in YOLO_MODELS:
        name = f'{key}_default'
        if all((out / f'{name}_{s}.json.gz').is_file() for s in SPLITS):
            print(name, 'predictions saved earlier, skipped', flush=True)
            continue
        run_dir = project / key
        started = time.time()
        if not cy.is_finished(run_dir, args.epochs or YOLO_EPOCHS):
            last = run_dir / 'weights' / 'last.pt'
            if last.is_file():
                print(key, 'resuming from', last, flush=True)
                YOLO(str(last)).train(resume=True)
            else:
                YOLO(weights).train(data=str(args.data / 'data.yaml'), epochs=args.epochs or YOLO_EPOCHS, seed=SEED,
                                    project=str(project), name=key, exist_ok=True, workers=args.workers)
        model = YOLO(str(run_dir / 'weights' / 'best.pt'))
        told = yaml.safe_load((run_dir / 'args.yaml').read_text(encoding='utf-8'))
        for split in SPLITS:
            items = photos(args.data, split, args.limit)
            t0 = time.time()
            images = [entry(k, photo, cy._detections(model.predict(str(photo[0]), conf=SCORE_FLOOR, max_det=MAX_DETS,
                                                                    verbose=False)[0]))
                      for k, photo in enumerate(items, 1)]
            print(f'{name} {split}: {(time.time() - t0) / len(items):.2f} s per photo', flush=True)
            if split == 'valid':
                print(name, 'valid mask mAP50', round(valid_map50(images), 4), flush=True)
            save(out, name, split, images, {'weights': str(run_dir / 'weights' / 'best.pt')})
        (args.out / f'{name}_run.json').write_text(json.dumps({
            'train_args': told, 'best_row': cy.best_row(run_dir), 'minutes': (time.time() - started) / 60},
            indent=1, default=str), encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--unit', required=True, choices=['stardist', 'yolo'])
    ap.add_argument('--data', type=Path, required=True, help='dataset with the reviewed annotations')
    ap.add_argument('--runs', type=Path, required=True, help='folder for the checkpoints')
    ap.add_argument('--out', type=Path, required=True, help='folder for the predictions and run records')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=None, help='trials only; the reported run uses the fixed setting')
    ap.add_argument('--steps', type=int, default=None, help='trials only (StarDist steps per epoch)')
    ap.add_argument('--limit', type=int, default=None, help='trials only: first N photos of each split')
    ap.add_argument('--last', action='store_true', help='StarDist: predict with the weights of the last epoch')
    ap.add_argument('--defaults', action='store_true', help='library settings for the comparison models (see the docstring)')
    args = ap.parse_args(argv)
    if args.defaults:
        PROFILE.update(suffix='_default', vflip=False, augment_stardist=False)
        STARDIST.update(grid=(1, 1), patch=(256, 256), epochs=100)
    {'stardist': stardist, 'yolo': yolo}[args.unit](args)


if __name__ == '__main__':
    main()
