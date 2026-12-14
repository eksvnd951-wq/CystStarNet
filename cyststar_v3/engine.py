"""Frozen-detector mask refinement and quality training for CystStarNet V3.

Only training images build caches. Refiner controls share initialization, batches
and targets; optimizers and clipping are independent. Quality controls share
candidates but use their own exact native-mask IoU labels. All model selection
uses complete validation images and the common COCO segmentation evaluator.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from cyststar_v2.engine import load_experiment as _load_v2
from cyststar_v2.engine import _source as _v2_source
from .config import resolve_config
from .model import RefinementSystem


REFINER_HEAD_SCHEMA = "cyststar_v3.refiner_head.v1"
REFINER_TRAIN_SCHEMA = "cyststar_v3.refiner_training.v1"
QUALITY_HEAD_SCHEMA = "cyststar_v3.quality_head.v1"
QUALITY_TRAIN_SCHEMA = "cyststar_v3.quality_training.v1"
REFINERS, QUALITY = ("plain", "prior"), ("coarse", "refined")
PATCH_KEYS = ("rgb", "coarse", "center", "valid")
RUNTIME_CONFIG_KEYS = {"data_dir", "out_dir", "device", "num_workers", "live_plot",
                       "refiner_resume_path", "quality_resume_path"}


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite configuration or checkpoint metadata")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Nonportable configuration value {type(value).__name__}")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_fingerprint():
    root = Path(__file__).resolve().parent.parent
    files = {str(path.relative_to(root)): sha256_file(path)
             for name in ("cyststar_v2", "cyststar_v3") for path in sorted((root/name).glob("*.py"))}
    return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def versions():
    result = {"torch": str(torch.__version__), "numpy": str(np.__version__), "cuda_runtime": torch.version.cuda}
    for package in ("timm", "pycocotools", "scipy", "Pillow"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_seed(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def _rng():
    n = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], np.uint32), n[2], n[3], n[4]))
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume CUDA device count differs from recorded RNG state")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name+".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_copy(source, destination):
    """Move a selected checkpoint between run folders without changing its SHA."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name+".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _json(path, value):
    Path(path).write_text(json.dumps(_plain(value), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def _read(path, schema):
    checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("schema") != schema:
        raise ValueError(f"Expected {schema}, incompatible checkpoint: {path}")
    for key in ("config", "base_config", "metadata", "epoch"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint is missing {key}")
    return checkpoint


def _device(cfg):
    name = cfg.get("device")
    if not name or name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select a Colab GPU runtime")
    return device


def _load_base(base_path, device):
    base, base_cfg, metadata = _load_v2(base_path, device=device)
    if metadata["base"].get("source") != _v2_source():
        raise ValueError("Base checkpoint requires the exact delivered V2 source; no silent architecture/source migration")
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    base.eval()
    return base, base_cfg, metadata


def _check_data(train_ds, valid_ds, base_metadata):
    if not len(train_ds) or not len(valid_ds):
        raise ValueError("Nonempty train and validation datasets required")
    if not getattr(train_ds, "training", False) or getattr(valid_ds, "training", False):
        raise ValueError("Use training=True for train and training=False for validation")
    if getattr(train_ds, "split", None) != "train" or getattr(valid_ds, "split", None) not in ("valid", "val"):
        raise ValueError("Only the explicit train split builds caches and the validation split selects checkpoints")
    observed = {"train": str(train_ds.fingerprint), "valid": str(valid_ds.fingerprint)}
    if observed != base_metadata["base"].get("data_fingerprints"):
        raise ValueError("V3 training/validation fingerprints differ from the frozen V2 base run")


def configure_stage(system, stage):
    if stage not in ("refiner", "quality"):
        raise ValueError("Unknown training stage")
    for parameter in system.parameters():
        parameter.requires_grad_(False)
    system.eval()
    modules = system.refiners if stage == "refiner" else system.verifiers
    modules.train()
    for parameter in modules.parameters():
        parameter.requires_grad_(True)
    return modules


def _protocol(stage):
    return {"evaluator": "pycocotools.COCOeval:segm", "maxDets": [1, 10, 100],
            "iou_thresholds": [round(0.5 + i*.05, 2) for i in range(10)],
            "recall_points": 101, "mode": "native_full", "tta": False,
            "selection_metric": "mask_AP50_95" if stage == "refiner" else "mask_AP50",
            "selection_split": "valid", "candidate_pool": "fixed V2 base NMS before refinement",
            "post_refinement_nms": False, "final_score_filter": False,
            "refiner_selection_score": "base_score", "quality_score": "base_score * sigmoid(logit)"}


def _metadata(cfg, train_ds, valid_ds, cache, base_metadata, base_path, stage, device, refiner_hashes=None):
    return {"stage": stage, "source": source_fingerprint(), "versions": versions(),
            "base_sha256": sha256_file(base_path), "base_path": str(Path(base_path).resolve()),
            "base_epoch": base_metadata["base_epoch"], "refiner_hashes": refiner_hashes or {},
            "data_fingerprints": {"train": str(train_ds.fingerprint), "valid": str(valid_ds.fingerprint)},
            "cache_fingerprint": str(cache.fingerprint), "cache_metadata": _plain(cache.metadata),
            "protocol": _protocol(stage), "amp_enabled": bool(cfg["amp"] and device.type == "cuda"),
            "optimizer": {"type": "AdamW", "independent_per_control": True,
                          "gradient_clipping": "independent per control; paired AMP overflow skip"},
            "schedule": {"type": "epoch_cosine", "epochs": cfg[stage+"_epochs"],
                         "warmup_epochs": 0, "min_lr_ratio": 0.01}}


def validate_resume(previous, cfg, base_cfg, metadata):
    for key in ("optimizers_state", "schedulers_state", "scaler_state", "rng_state", "history",
                "modules_state", "best_metrics", "best_epochs", "best_head_hashes"):
        if key not in previous:
            raise ValueError(f"Checkpoint cannot resume: missing {key}")
    for key in ("stage", "source", "base_sha256", "refiner_hashes", "data_fingerprints",
                "cache_fingerprint", "protocol", "amp_enabled", "schedule", "optimizer"):
        if previous["metadata"].get(key) != metadata.get(key):
            raise ValueError(f"Resume {key} mismatch")
    for key in ("torch", "timm", "numpy", "pycocotools", "scipy"):
        if previous["metadata"].get("versions", {}).get(key) != metadata["versions"].get(key):
            raise ValueError(f"Resume {key} version mismatch")
    ignored = RUNTIME_CONFIG_KEYS
    old = resolve_config(previous["config"])
    changed = [key for key in set(old)|set(cfg) if key not in ignored and old.get(key) != cfg.get(key)]
    if changed:
        raise ValueError(f"Resume configuration mismatch: {sorted(changed)}")
    if previous["base_config"] != _plain(base_cfg):
        raise ValueError("Resume base config mismatch")
    if not 0 <= previous["epoch"] <= metadata["schedule"]["epochs"]:
        raise ValueError("Resume epoch outside schedule")


def _refiner_config_compatible(saved_cfg, cfg):
    # Allow only stage-two training choices; input geometry and model topology
    # remain those of the selected refiner checkpoints.
    allowed = {"data_dir", "out_dir", "device", "num_workers", "live_plot", "refiner_resume_path", "quality_resume_path",
               "quality_epochs", "quality_positive_iou", "quality_negative_iou", "lr", "weight_decay",
               "grad_clip", "patch_batch_size", "amp", "eval_every", "seed", "train_candidates_per_image"}
    changed = [key for key in set(saved_cfg)|set(cfg) if key not in allowed and saved_cfg.get(key) != cfg.get(key)]
    if changed:
        raise ValueError(f"Selected refiner geometry/architecture/config changed: {sorted(changed)}")


def _same_control_config(left, right):
    # Best controls can originate before/after a resume, so paths may differ.
    return all(left.get(key) == right.get(key) for key in set(left)|set(right)
               if key not in RUNTIME_CONFIG_KEYS)


def _validate_head(checkpoint, mode, base_sha, source=None, refiner_hashes=None):
    if checkpoint.get("mode") != mode:
        raise ValueError("Checkpoint control mode mismatch")
    if checkpoint.get("base_sha256") != base_sha or checkpoint["metadata"].get("base_sha256") != base_sha:
        raise ValueError("Checkpoint belongs to a different base SHA256")
    if source is not None and checkpoint["metadata"].get("source") != source:
        raise ValueError("Checkpoint source fingerprint mismatch")
    if refiner_hashes is not None and checkpoint["metadata"].get("refiner_hashes") != refiner_hashes:
        raise ValueError("Quality checkpoint selected-refiner SHA256 mismatch")
    if "module_state" not in checkpoint:
        raise ValueError("Head-only checkpoint is missing module_state")


def _load_refiners(base_path, directory, device):
    base, base_cfg, base_metadata = _load_base(base_path, device)
    base_sha, source = sha256_file(base_path), source_fingerprint()
    cfg, saved, refs = None, {}, {}
    for mode in REFINERS:
        path = Path(directory)/f"refiner_{mode}_best.pt"
        head = _read(path, REFINER_HEAD_SCHEMA)
        _validate_head(head, mode, base_sha, source)
        if head["base_config"] != _plain(base_cfg):
            raise ValueError("Refiner checkpoint base configuration mismatch")
        if head["metadata"].get("data_fingerprints") != base_metadata["base"].get("data_fingerprints"):
            raise ValueError("Refiner checkpoint dataset mismatch")
        current = resolve_config(head["config"])
        if cfg is not None and not _same_control_config(cfg, current):
            raise ValueError("Plain and prior refiner configurations differ")
        cfg = current
        saved[mode] = head
        refs[mode] = {"path": str(path.resolve()), "sha256": sha256_file(path), "epoch": int(head["epoch"]),
                      "selection_metric": head["selection_metric"], "best_metric": float(head["best_metric"])}
    system = RefinementSystem(cfg)
    for mode, head in saved.items():
        system.refiners[mode].load_state_dict(head["module_state"], strict=True)
    return base, system.to(device).eval(), base_cfg, cfg, base_metadata, refs


def load_experiment(base_path, run_dir, device="cpu", require_quality=True):
    """Load the exact V2 base, both refiner controls, and optionally quality heads."""
    base, system, base_cfg, cfg, base_metadata, refs = _load_refiners(base_path, run_dir, device)
    base_sha, source = sha256_file(base_path), source_fingerprint()
    refiner_hashes = {mode: refs[mode]["sha256"] for mode in REFINERS}
    hashes = {"base": base_sha, **{"refiner_"+mode: digest for mode, digest in refiner_hashes.items()}}
    quality = {}
    if require_quality:
        quality_cfg = None
        for mode in QUALITY:
            path = Path(run_dir)/f"quality_{mode}_best.pt"
            head = _read(path, QUALITY_HEAD_SCHEMA)
            _validate_head(head, mode, base_sha, source, refiner_hashes)
            if head["base_config"] != _plain(base_cfg):
                raise ValueError("Quality checkpoint base configuration mismatch")
            if head["metadata"].get("data_fingerprints") != base_metadata["base"].get("data_fingerprints"):
                raise ValueError("Quality checkpoint dataset mismatch")
            current = resolve_config(head["config"])
            _refiner_config_compatible(cfg, current)
            if quality_cfg is not None and not _same_control_config(quality_cfg, current):
                raise ValueError("Quality control checkpoint configurations differ")
            quality_cfg = current
            system.verifiers[mode].load_state_dict(head["module_state"], strict=True)
            digest = sha256_file(path)
            hashes["quality_"+mode] = digest
            quality[mode] = {"path": str(path.resolve()), "sha256": digest, "epoch": int(head["epoch"]),
                             "selection_metric": head["selection_metric"], "best_metric": float(head["best_metric"])}
        cfg = quality_cfg
    metadata = {"base": base_metadata, "source": source, "versions": versions(), "checkpoint_hashes": hashes,
                "refiners": refs, "quality": quality,
                "available_modes": ["base", "plain_refined", "refined"] +
                                   (["verified", "refined_verified"] if require_quality else [])}
    return base, system.eval(), base_cfg, cfg, metadata


def _loader(cache, cfg, device):
    generator = torch.Generator()
    return DataLoader(cache, batch_size=cfg["patch_batch_size"], shuffle=True,
                      num_workers=cfg["num_workers"], pin_memory=device.type == "cuda",
                      generator=generator, worker_init_fn=_worker_seed, persistent_workers=False), generator


def validate_quality_class_counts(metadata):
    """Stop a globally single-class verifier run before it becomes misleading."""
    counts = metadata.get("label_counts", {})
    for mode in QUALITY:
        values = counts.get(mode, {})
        if any(key not in values for key in ("positive", "negative", "ignored")):
            raise ValueError(f"Quality cache lacks audited {mode} class counts")
        if values["positive"] <= 0 or values["negative"] <= 0:
            raise ValueError(f"Quality {mode} cache needs both positive and negative candidates; "
                             f"found {values}. Inspect base detections/cache sampling before training.")
    return counts


def independent_optimizer_step(loss, modules, optimizers, scaler, use_amp, grad_clip, active=None):
    """One shared batch/backward; each control has its own norm bound and AdamW.

    If AMP overflows in either active control, skip both to retain matched update
    budgets. An all-ignore quality head is inactive and receives no weight decay.
    """
    active = tuple(optimizers) if active is None else tuple(active)
    if not active:
        return False
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("Nonfinite stage loss")
    scaler.scale(loss).backward()
    finite = True
    for mode in active:
        scaler.unscale_(optimizers[mode])
        norm = torch.nn.utils.clip_grad_norm_(modules[mode].parameters(), grad_clip, error_if_nonfinite=False)
        finite = finite and bool(torch.isfinite(norm).item())
    if not finite:
        if not use_amp:
            raise FloatingPointError("Nonfinite gradients without AMP")
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        scaler.update(new_scale=scaler.get_scale()/2)
        return False
    for mode in active:
        scaler.step(optimizers[mode])
    scaler.update()
    return True


def _validation(base, system, valid_ds, base_cfg, cfg, directory, epoch, stage, links):
    from cyststar_v2.benchmark import score_predictions
    from .predict import predict_all
    mapping = {"plain": "plain_refined", "prior": "refined"} if stage == "refiner" else {
        "coarse": "verified", "refined": "refined_verified"}
    predictions = predict_all(base, system, valid_ds, base_cfg, cfg, modes=list(mapping.values()))
    rows = {}
    # scorer expects the base's candidate cap and zero final score floor.
    score_cfg = {**base_cfg, "ap_min_score": 0., "mask_threshold": cfg["mask_threshold"]}
    for control, mode in mapping.items():
        items = predictions[mode]
        result = score_predictions(valid_ds, items, score_cfg, "CystStarNetV3-"+mode,
                                   directory/"validation_training", prefix=f"{stage}_{control}_epoch_{epoch:03d}",
                                   operating_threshold=base_cfg.get("operating_threshold", .5),
                                   inference={**_protocol(stage), "variant": mode, "checkpoint_links": links})
        for metric in ("mask_AP50", "mask_AP75", "mask_AP50_95", "F1", "MAE"):
            value = result[metric]
            if value is None or not math.isfinite(float(value)):
                raise ValueError("Undefined validation metric; check foreground annotations")
            rows[control+"_"+metric] = float(value)
        rows[control+"_refinement_fallbacks"] = sum(bool(item.get("refinement_fallback", False)) for item in items)
        rows[control+"_validation_candidates"] = len(items)
    return rows


def _history(history, directory, stage, live):
    names = list(dict.fromkeys(name for row in history for name in row))
    with (directory/f"{stage}_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(history)
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    modes, metric = (REFINERS, "mask_AP50_95") if stage == "refiner" else (QUALITY, "mask_AP50")
    for mode in modes:
        axes[0].plot([r["epoch"] for r in history], [r[mode+"_loss"] for r in history], label=mode)
        valid = [row for row in history if mode+"_"+metric in row]
        if valid:
            axes[1].plot([r["epoch"] for r in valid], [r[mode+"_"+metric] for r in valid], label=mode)
    axes[0].set(title=f"{stage}: training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title=f"Validation {metric}", xlabel="Epoch", ylabel="COCO AP", ylim=(0, 1))
    for axis in axes:
        if axis.lines:
            axis.legend()
    figure.tight_layout()
    figure.savefig(directory/f"{stage}_curves.png", dpi=140)
    if live:
        try:
            from IPython import get_ipython
            from IPython.display import display, update_display
            if get_ipython() is not None:
                (display if len(history) == 1 else update_display)(figure, display_id="cyststar_v3_"+stage)
        except ImportError:
            pass
    plt.close(figure)


def _fit_stage(stage, base_path, base, system, base_cfg, base_metadata, train_ds, valid_ds, cache, cfg,
               refiner_hashes=None):
    from .losses import refinement_loss, quality_loss
    directory, device = Path(cfg["out_dir"]), _device(cfg)
    if len(cache) == 0:
        raise ValueError(f"Empty {stage} patch cache; inspect its assignment/coverage diagnostics")
    if stage == "quality":
        print("Quality native-IoU label counts:", validate_quality_class_counts(cache.metadata))
    modes = REFINERS if stage == "refiner" else QUALITY
    train_schema = REFINER_TRAIN_SCHEMA if stage == "refiner" else QUALITY_TRAIN_SCHEMA
    head_schema = REFINER_HEAD_SCHEMA if stage == "refiner" else QUALITY_HEAD_SCHEMA
    metric = "mask_AP50_95" if stage == "refiner" else "mask_AP50"
    resume = cfg.get(stage+"_resume_path")
    existing = [directory/f"{stage}_{mode}_best.pt" for mode in modes] + [directory/f"{stage}_last.pt"]
    if not resume and any(path.exists() for path in existing):
        raise FileExistsError(f"{stage} checkpoints already exist; supply {stage}_resume_path or use a new experiment")
    metadata = _metadata(cfg, train_ds, valid_ds, cache, base_metadata, base_path, stage, device, refiner_hashes)
    modules = configure_stage(system, stage)
    counts = {mode: sum(parameter.numel() for parameter in modules[mode].parameters()) for mode in modes}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Control parameter counts differ: {counts}")
    metadata["parameters"] = counts
    optimizers = {mode: torch.optim.AdamW(modules[mode].parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
                  for mode in modes}
    epochs = cfg[stage+"_epochs"]
    schedulers = {mode: torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda e: .01 + .99 * (1+math.cos(math.pi*min(e, epochs)/epochs))/2)
        for mode, optimizer in optimizers.items()}
    use_amp = metadata["amp_enabled"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, start = [], 1
    best_metrics, best_epochs = {mode: -1. for mode in modes}, {mode: None for mode in modes}
    best_head_hashes = {}
    if resume:
        previous = _read(resume, train_schema)
        validate_resume(previous, cfg, base_cfg, metadata)
        modules.load_state_dict(previous["modules_state"], strict=True)
        for mode in modes:
            optimizers[mode].load_state_dict(previous["optimizers_state"][mode])
            schedulers[mode].load_state_dict(previous["schedulers_state"][mode])
        scaler.load_state_dict(previous["scaler_state"])
        history, start = previous["history"], int(previous["epoch"])+1
        best_metrics, best_epochs = previous["best_metrics"], previous["best_epochs"]
        best_head_hashes = dict(previous["best_head_hashes"])
        for mode in modes:
            destination = directory/f"{stage}_{mode}_best.pt"
            origin = destination if destination.exists() else Path(resume).parent/destination.name
            head = _read(origin, head_schema)
            _validate_head(head, mode, metadata["base_sha256"], metadata["source"], metadata["refiner_hashes"])
            if sha256_file(origin) != best_head_hashes.get(mode):
                raise ValueError("Associated selected-best checkpoint SHA256 differs from resume snapshot")
            if head["epoch"] != best_epochs[mode]:
                raise ValueError("Associated best checkpoint does not match resume selection epoch")
            if not _same_control_config(resolve_config(head["config"]), cfg):
                raise ValueError("Associated best checkpoint configuration mismatch")
            if head["metadata"].get("cache_fingerprint") != metadata["cache_fingerprint"]:
                raise ValueError("Associated best checkpoint patch cache mismatch")
            if origin.resolve() != destination.resolve():
                _atomic_copy(origin, destination)
        _restore_rng(previous["rng_state"])
        del previous
    _json(directory/f"{stage}_config.json", cfg)
    _json(directory/f"{stage}_metadata.json", metadata)
    loader, generator = _loader(cache, cfg, device)
    stage_seed = cfg["seed"] + (10000 if stage == "quality" else 0)
    for epoch in range(start, epochs+1):
        configure_stage(system, stage)
        base.eval()
        generator.manual_seed(stage_seed+epoch)
        totals = {mode: 0. for mode in modes}
        counts_seen = {mode: 0 for mode in modes}
        updates = {mode: 0 for mode in modes}
        positives, negatives, ignored = ({mode: 0 for mode in modes} for _ in range(3))
        n_patches, skipped, empty_batches = 0, 0, 0
        started, lr = time.monotonic(), optimizers[modes[0]].param_groups[0]["lr"]
        progress = tqdm(loader, desc=f"V3 {stage} {epoch}/{epochs}", leave=False)
        for sample in progress:
            tensors = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                       for key, value in sample.items()}
            patches = {key: tensors[key] for key in PATCH_KEYS}
            n = len(patches["rgb"])
            n_patches += n
            for optimizer in optimizers.values():
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                if stage == "refiner":
                    losses = {mode: refinement_loss(system.refine(patches, mode), tensors["target"], patches["valid"], cfg)
                              for mode in modes}
                    active = list(modes)
                    for mode in modes:
                        counts_seen[mode] += n
                else:
                    losses, active = {}, []
                    for mode in modes:
                        labels = tensors["labels_"+mode].float()
                        mask = patches["coarse"] if mode == "coarse" else tensors["refined"]
                        losses[mode] = quality_loss(system.verify(patches, mask, mode), labels)
                        n_valid = int((labels >= 0).sum().item())
                        counts_seen[mode] += n_valid
                        positives[mode] += int((labels == 1).sum().item())
                        negatives[mode] += int((labels == 0).sum().item())
                        ignored[mode] += int((labels == -1).sum().item())
                        if n_valid:
                            active.append(mode)
                loss = sum(losses.values())
            if not active:
                empty_batches += 1
            else:
                successful = independent_optimizer_step(loss, modules, optimizers, scaler, use_amp, cfg["grad_clip"], active)
                skipped += int(not successful)
                if successful:
                    for mode in active:
                        updates[mode] += 1
            for mode in modes:
                totals[mode] += float(losses[mode].detach()) * n
            progress.set_postfix(loss=f"{sum(totals.values())/n_patches:.4f}", active=len(active))
            del tensors, patches, losses, loss
        if any(updates[mode] == 0 for mode in modes):
            raise RuntimeError(f"A control had no supervised optimizer updates: {updates}; inspect cache labels/AMP")
        for mode in modes:
            schedulers[mode].step()
            optimizers[mode].zero_grad(set_to_none=True)
        row = {"epoch": epoch, "lr": lr, "patches_seen": n_patches,
               "amp_skipped_batches": skipped, "all_ignore_batches": empty_batches,
               "train_seconds": round(time.monotonic()-started, 2)}
        for mode in modes:
            row[mode+"_loss"] = totals[mode]/n_patches
            row[mode+"_supervised_patches"] = counts_seen[mode]
            row[mode+"_optimizer_steps"] = updates[mode]
            if stage == "quality":
                row[mode+"_positive"] = positives[mode]
                row[mode+"_negative"] = negatives[mode]
                row[mode+"_ignored"] = ignored[mode]
        improved = []
        if epoch == 1 or epoch % cfg["eval_every"] == 0 or epoch == epochs:
            links = {"base_sha256": metadata["base_sha256"], "refiner_hashes": metadata["refiner_hashes"]}
            row.update(_validation(base, system, valid_ds, base_cfg, cfg, directory, epoch, stage, links))
            for mode in modes:
                score = row[mode+"_"+metric]
                if score > best_metrics[mode]:
                    best_metrics[mode], best_epochs[mode] = score, epoch
                    improved.append(mode)
        history.append(row)
        for mode in improved:
            path = directory/f"{stage}_{mode}_best.pt"
            atomic_save({"schema": head_schema, "mode": mode, "config": cfg, "base_config": _plain(base_cfg),
                         "metadata": metadata, "epoch": epoch, "base_sha256": metadata["base_sha256"],
                         "selection_metric": metric, "best_metric": best_metrics[mode],
                         "module_state": modules[mode].state_dict()}, path)
            best_head_hashes[mode] = sha256_file(path)
        atomic_save({"schema": train_schema, "config": cfg, "base_config": _plain(base_cfg), "metadata": metadata,
                     "epoch": epoch, "modules_state": modules.state_dict(), "history": history,
                     "best_metrics": best_metrics, "best_epochs": best_epochs,
                     "best_head_hashes": best_head_hashes,
                     "optimizers_state": {mode: optimizer.state_dict() for mode, optimizer in optimizers.items()},
                     "schedulers_state": {mode: scheduler.state_dict() for mode, scheduler in schedulers.items()},
                     "scaler_state": scaler.state_dict(), "rng_state": _rng()}, directory/f"{stage}_last.pt")
        _history(history, directory, stage, cfg.get("live_plot", True))
        print(f"{stage} epoch {epoch}; best {metric}: " + ", ".join(f"{mode}={best_metrics[mode]:.4f}" for mode in modes))
    for mode in modes:
        head = _read(directory/f"{stage}_{mode}_best.pt", head_schema)
        _validate_head(head, mode, metadata["base_sha256"], metadata["source"], metadata["refiner_hashes"])
        modules[mode].load_state_dict(head["module_state"], strict=True)
    return system.eval(), history


def fit_refiners(base_path, train_ds, valid_ds, cfg):
    from .patches import PatchDataset, build_refiner_cache
    cfg = _plain(resolve_config(cfg))
    directory, device = Path(cfg["out_dir"]), _device(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["seed"])
    base, base_cfg, base_metadata = _load_base(base_path, device)
    _check_data(train_ds, valid_ds, base_metadata)
    system = RefinementSystem(cfg).to(device)
    # Explicit construction check guards against accidentally unmatched controls.
    plain_state, prior_state = system.refiners["plain"].state_dict(), system.refiners["prior"].state_dict()
    if plain_state.keys() != prior_state.keys() or any(not torch.equal(plain_state[key], prior_state[key]) for key in plain_state):
        raise ValueError("Plain/prior refiners must start from identical parameters")
    manifest = build_refiner_cache(base, train_ds, base_cfg, cfg, directory/"cache_refiner", sha256_file(base_path))
    cache = PatchDataset(manifest, stage="refiner", augment=True)
    return _fit_stage("refiner", base_path, base, system, base_cfg, base_metadata, train_ds, valid_ds, cache, cfg)


def fit_quality(base_path, train_ds, valid_ds, cfg):
    from .patches import PatchDataset, build_quality_cache
    cfg = _plain(resolve_config(cfg))
    directory, device = Path(cfg["out_dir"]), _device(cfg)
    seed_all(cfg["seed"]+10000)
    base, system, base_cfg, saved_cfg, base_metadata, refs = _load_refiners(base_path, directory, device)
    _check_data(train_ds, valid_ds, base_metadata)
    _refiner_config_compatible(saved_cfg, cfg)
    configure_stage(system, "quality")
    refiner_hashes = {mode: refs[mode]["sha256"] for mode in REFINERS}
    coarse_state, refined_state = system.verifiers["coarse"].state_dict(), system.verifiers["refined"].state_dict()
    if coarse_state.keys() != refined_state.keys() or any(not torch.equal(coarse_state[key], refined_state[key]) for key in coarse_state):
        raise ValueError("Coarse/refined quality controls must start from identical parameters")
    manifest = build_quality_cache(base, system, train_ds, base_cfg, cfg, directory/"cache_quality",
                                   sha256_file(base_path), refiner_hashes["prior"])
    cache = PatchDataset(manifest, stage="quality", augment=True)
    return _fit_stage("quality", base_path, base, system, base_cfg, base_metadata, train_ds, valid_ds, cache, cfg, refiner_hashes)
