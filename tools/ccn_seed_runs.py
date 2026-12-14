"""Train the seven models again with other random seeds and save their predictions (post hoc, 2026-12-11).

Question: how much do the test metrics move between training runs of the same model? Every reported model was
trained once. Nothing reported earlier is changed or chosen from these runs: the adopted models stay as they are.

- Same data (reviewed annotations, ``runs_seeds/data`` = copy of ``../CCN-5-reviewed5``), same settings and same
  selection of the checkpoint as the reported runs; only the seed differs.
  CystStarNet: the saved configuration of the model trained on the reviewed training annotations (BR3, seed 42),
  boundary refinement network not retrained. YOLO: the settings of the final round (100 epochs, batch 8, 1280 pixels).
- One unit per process, because Ultralytics training changes global torch settings.
- Run on a Colab T4 like the reported runs (``CCN_Seeds_Colab.ipynb`` calls this file once per model and seed with
  the folders on Drive). On this PC the CystStarNet training is about three times slower than on a T4 (data loading
  on one CPU core), so the defaults below (``runs_seeds``) are for trials only.

    python tools/ccn_seed_runs.py --unit star --seed 1
    python tools/ccn_seed_runs.py --unit yolov8s --seed 1 --data D --runs R --out O --refiner A --star-config C --yolo-args Y
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs_seeds'                     # the folders below are replaced by the command line (main)
DATA = RUNS / 'data'
REFINER = RUNS / 'reference' / 'A_merged'
STAR_CONFIG = RUNS / 'reference' / 'BR3' / 'base_config.json'
YOLO_ARGS = RUNS / 'reference' / 'r3_yolov8s_args.yaml'
OUT = ROOT / 'results_v4' / 'ccn_seed_runs'
YOLO = {'yolov8s': 'yolov8s-seg.pt', 'yolo11s': 'yolo11s-seg.pt', 'yolo26s': 'yolo26s-seg.pt',
        'yolov8n': 'yolov8n-seg.pt', 'yolo11n': 'yolo11n-seg.pt', 'yolo26n': 'yolo26n-seg.pt'}
YOLO_EPOCHS, YOLO_BATCH = 100, 8
SPLITS = ('valid', 'test')
NOT_TRAINING = {'out_dir', 'base_resume_path', 'verifier_resume_path', 'device', 'live_plot', 'seed', 'num_workers'}


def predictions(seed):
    path = OUT / f'seed{seed}' / 'predictions'
    path.mkdir(parents=True, exist_ok=True)
    return path


def note(seed, unit, told):
    path = OUT / f'seed{seed}' / 'runs.json'
    saved = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    saved[unit] = told
    path.write_text(json.dumps(saved, indent=1, default=str) + '\n', encoding='utf-8')


def star(seed, workers):
    import torch
    from cyststar_v3.engine import load_experiment
    from cyststar_v4 import ccn_gallery as cg
    from cyststar_v4 import ccn_star as cs
    from cyststar_v4 import oof
    arm = f'CSN{seed}'
    done = [predictions(seed) / f'{arm}_full_{g}_{s}.json.gz' for g in ('coarse', 'refined') for s in SPLITS]
    if all(p.is_file() for p in done):
        print(arm, 'predictions saved earlier, skipped')
        return
    reported = json.loads(STAR_CONFIG.read_text(encoding='utf-8'))
    directory = RUNS / 'star' / f'seed{seed}'
    cfg = {**reported, 'seed': seed, 'out_dir': str(directory), 'device': 'cuda', 'base_resume_path': None}
    if workers is not None:
        cfg['num_workers'] = workers
    assert {k for k in reported if reported[k] != cfg[k]} <= NOT_TRAINING
    directory.mkdir(parents=True, exist_ok=True)
    status = oof.stage_status(directory / 'base_last.pt', cfg['base_epochs'])
    start = time.time()
    if status != 'complete':
        train = cs.MultiClassCystDataset(DATA, 'train', training=True, cfg=cfg)
        valid = cs.MultiClassCystDataset(DATA, 'valid', cfg=cfg)
        if status == 'resume':
            cfg['base_resume_path'] = str(directory / 'base_last.pt')
        cs.fit_base_mc(cfg, train, valid)
        del train, valid
        gc.collect()
        torch.cuda.empty_cache()
    minutes = (time.time() - start) / 60
    a = REFINER
    _, system, _, refine_cfg, _ = load_experiment(a / 'base' / 'base_best.pt', a, device='cuda', require_quality=False)
    model, cfg_loaded, info = cs.load_mc(directory / 'base_best.pt', device='cuda')
    for split in SPLITS:
        configs, _, n = cs.predict_split({arm: (model, cfg_loaded, 'twoclass')}, DATA, split, system, refine_cfg, None,
                                         modes=('full',))
        for name, images in configs.items():
            cg.save_predictions(predictions(seed) / f'{name}_{split}.json.gz', name, images,
                                extra={'split': split, 'seed': seed})
        print(arm, split, n, 'photos saved', flush=True)
    note(seed, 'star', {**{k: info[k] for k in ('epoch', 'best_epoch', 'best_ap50', 'sha256')}, 'train_minutes': minutes,
                        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'status_at_start': status})


def yolo(key, seed, workers):
    import torch
    import ultralytics
    import yaml
    from cyststar_v4 import ccn_gallery as cg
    from cyststar_v4 import ccn_yolo as cy
    config = f'{key}_seed{seed}_full1280'
    done = [predictions(seed) / f'{config}_{s}.json.gz' for s in SPLITS]
    if all(p.is_file() for p in done):
        print(config, 'predictions saved earlier, skipped')
        return
    start = time.time()
    run = cy.train_arm('full1280', DATA / 'data.yaml', RUNS / 'yolo', epochs=YOLO_EPOCHS, batch=YOLO_BATCH, seed=seed,
                       weights=YOLO[key], run_name=f'seed{seed}_{key}', **({} if workers is None else {'workers': workers}))
    minutes = (time.time() - start) / 60
    gc.collect()
    torch.cuda.empty_cache()
    reported = yaml.safe_load(YOLO_ARGS.read_text(encoding='utf-8'))
    now = yaml.safe_load((run / 'args.yaml').read_text(encoding='utf-8'))
    skip = {'data', 'name', 'save_dir', 'project', 'resume', 'model', 'seed', 'workers', 'device'}
    different = {k: [reported.get(k), now.get(k)] for k in sorted(set(reported) | set(now))
                 if k not in skip and reported.get(k) != now.get(k)}
    print(config, 'settings different from the reported YOLOv8s-seg run:', different or 'none', flush=True)
    best = run / 'weights' / 'best.pt'
    for split in SPLITS:
        images, _ = cy.predict_images(best, DATA, split, 'full1280')
        cg.save_predictions(predictions(seed) / f'{config}_{split}.json.gz', config, images,
                            extra={'split': split, 'seed': seed, 'weights': str(best)})
        print(config, split, len(images), 'photos saved', flush=True)
    note(seed, key, {'best_row': cy.best_row(run), 'train_minutes': minutes, 'args_different': different,
                     'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                     'ultralytics': ultralytics.__version__})


def main(argv=None):
    global DATA, RUNS, OUT, REFINER, STAR_CONFIG, YOLO_ARGS
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--unit', required=True, choices=['star', *YOLO])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--workers', type=int, default=None, help='data-loading workers (default: as in the reported runs)')
    ap.add_argument('--data', type=Path, default=DATA, help='dataset with the reviewed annotations')
    ap.add_argument('--runs', type=Path, default=RUNS, help='folder for the checkpoints')
    ap.add_argument('--out', type=Path, default=OUT, help='folder for the predictions (seedN/predictions)')
    ap.add_argument('--refiner', type=Path, default=REFINER, help='folder of the boundary refinement network')
    ap.add_argument('--star-config', type=Path, default=STAR_CONFIG, help='base_config.json of the reported CystStarNet run')
    ap.add_argument('--yolo-args', type=Path, default=YOLO_ARGS, help='args.yaml of the reported YOLOv8s-seg run')
    args = ap.parse_args(argv)
    assert args.seed not in (0, 42), 'seeds of the reported runs'
    DATA, RUNS, OUT, REFINER, STAR_CONFIG, YOLO_ARGS = (args.data, args.runs, args.out, args.refiner, args.star_config,
                                                        args.yolo_args)
    if args.unit == 'star':
        star(args.seed, args.workers)
    else:
        yolo(args.unit, args.seed, args.workers)


if __name__ == '__main__':
    main()
