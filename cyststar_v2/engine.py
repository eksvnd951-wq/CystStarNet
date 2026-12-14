"""Two-stage custom CystStarNet training and provenance-checked checkpoints.

Stage 1 learns one center/ray detector. Stage 2 freezes that exact selected
detector and trains all three verification controls on the same proposals in
every optimizer step. Test images are never accessed by this module.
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
import tempfile
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import resolve_config
from .model import CystStarNetV2, pack_images


BASE_SCHEMA = "cyststarnet_v2.base.v1"
HEAD_SCHEMA = "cyststarnet_v2.verifier_head.v1"
VERIFIER_SCHEMA = "cyststarnet_v2.verifier_training.v1"
MODES = ("roi", "inner", "contour")


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite checkpoint metadata/config value")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Checkpoint configuration is not serializable: {type(value).__name__}")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions():
    result = {"torch": str(torch.__version__), "numpy": str(np.__version__),
              "cuda_runtime": torch.version.cuda}
    for package in ("timm", "pycocotools", "opencv-python-headless", "Pillow"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


def _source():
    files = {path.name: sha256_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))}
    return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_seed(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def _rng():
    state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": [state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])],
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    if torch.cuda.is_available() and state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from resumable RNG state")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _json(path, value):
    Path(path).write_text(json.dumps(_plain(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read(path, schema):
    value = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or value.get("schema") != schema:
        raise ValueError(f"Expected {schema}; incompatible checkpoint: {path}")
    for key in ("config", "metadata", "epoch"):
        if key not in value:
            raise ValueError(f"Checkpoint is missing {key}")
    return value


def _device(cfg):
    name = cfg.get("device")
    if not name or name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select a Colab GPU runtime")
    return device


def _protocol(cfg):
    return {"evaluator": "pycocotools.COCOeval:segm", "maxDets": [1, 10, 100],
            "iou_thresholds": [round(0.5 + 0.05*i, 2) for i in range(10)],
            "recall_points": 101, "inference_mode": "full", "tta": False,
            "ap_min_score": cfg["ap_min_score"], "proposal_min_score": cfg["proposal_min_score"],
            "candidate_max_dets": cfg["candidate_max_dets"],
            "mask_nms_iou": cfg["mask_nms_iou"], "nms_order": "base_score_before_verification",
            "score": "base_score * sigmoid(verifier_logit)**calibration_alpha",
            "calibration_alpha": cfg["calibration_alpha"]}


def _metadata(cfg, train_ds, valid_ds, stage, device):
    return {"stage": stage, "model": "custom_CystStarNetV2_HRNet_center_offset_rays_foreground",
            "selection_split": "valid", "selection_metric": "mask_AP50",
            "data_fingerprints": {"train": str(train_ds.fingerprint), "valid": str(valid_ds.fingerprint)},
            "data_sizes": {"train": len(train_ds), "valid": len(valid_ds)},
            "source": _source(), "versions": versions(), "protocol": _protocol(cfg),
            "amp_enabled": bool(cfg["amp"] and device.type == "cuda"), "device": str(device),
            "schedule": {"type": "epoch_cosine", "warmup_epochs": 0,
                         "epochs": cfg[stage + "_epochs"], "min_lr_ratio": cfg.get("min_lr_ratio", 0.01)}}


def validate_resume(checkpoint, cfg, metadata):
    for key in ("optimizer_state", "scheduler_state", "scaler_state", "rng_state", "history"):
        if key not in checkpoint:
            raise ValueError(f"Checkpoint cannot resume: missing {key}")
    previous = checkpoint["metadata"]
    for key in ("stage", "data_fingerprints", "source", "protocol", "amp_enabled", "schedule"):
        if previous.get(key) != metadata.get(key):
            raise ValueError(f"Resume {key} mismatch; start a separate run")
    for key in ("torch", "timm"):
        if previous.get("versions", {}).get(key) != metadata["versions"].get(key):
            raise ValueError(f"Resume requires the recorded {key} version")
    ignored = {"data_dir", "out_dir", "base_resume_path", "verifier_resume_path", "device", "live_plot", "num_workers"}
    old = resolve_config(checkpoint["config"])
    changed = [key for key in set(old) | set(cfg) if key not in ignored and old.get(key) != cfg.get(key)]
    if changed:
        raise ValueError(f"Resume configuration mismatch: {sorted(changed)}")
    if not 0 <= int(checkpoint["epoch"]) <= metadata["schedule"]["epochs"]:
        raise ValueError("Checkpoint epoch outside the configured schedule")


def _check_data(train_ds, valid_ds):
    if not len(train_ds) or not len(valid_ds):
        raise ValueError("Training and validation splits must be nonempty")
    if not getattr(train_ds, "training", False) or getattr(valid_ds, "training", False):
        raise ValueError("Use training=True for train and training=False for validation")


def configure_base_training(model, cfg):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("verifiers."))
    model.train()
    if cfg.get("freeze_bn", True):
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    model.verifiers.eval()


def configure_verifier_training(model):
    """Keep the entire detector in eval; enable gradients only for control heads."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    model.verifiers.train()
    for parameter in model.verifiers.parameters():
        parameter.requires_grad_(True)


def _loader(cfg, train_ds):
    from .data import collate_fn
    generator = torch.Generator()
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=cfg["num_workers"], collate_fn=collate_fn,
                        pin_memory=_device(cfg).type == "cuda", worker_init_fn=_worker_seed,
                        generator=generator, persistent_workers=False)
    return loader, generator


def _schedule(optimizer, epochs, cfg):
    minimum = cfg.get("min_lr_ratio", 0.01)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: minimum + (1-minimum) * (1+math.cos(math.pi * min(e, epochs) / epochs)) / 2)


def _optimizer_step(loss, model, optimizer, scaler, use_amp, cfg, per_head=False):
    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("Nonfinite training loss; inspect targets and model outputs")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    # Each control has its own clipping scale: a large gradient in one sampler
    # must not shrink the updates of the other two independently trained heads.
    groups = ([list(head.parameters()) for head in model.verifiers.values()] if per_head else
              [[parameter for parameter in model.parameters() if parameter.requires_grad]])
    norms = [torch.nn.utils.clip_grad_norm_(parameters, cfg["grad_clip"], error_if_nonfinite=False)
             for parameters in groups]
    if not all(bool(torch.isfinite(norm).item()) for norm in norms):
        if not use_amp:
            raise FloatingPointError("Nonfinite gradients without AMP")
        optimizer.zero_grad(set_to_none=True)
        scaler.update(new_scale=scaler.get_scale()/2)
        return False
    scaler.step(optimizer)
    scaler.update()
    return True


def _history(history, directory, stage, live_plot):
    columns = list(dict.fromkeys(key for row in history for key in row))
    with (directory / f"{stage}_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].plot([row["epoch"] for row in history], [row["loss"] for row in history])
    axes[0].set(title=f"{stage}: training loss", xlabel="Epoch", ylabel="Loss")
    modes = ("base",) if stage == "base" else MODES
    for mode in modes:
        key = mode + "_mask_AP50"
        rows = [row for row in history if key in row]
        if rows:
            axes[1].plot([row["epoch"] for row in rows], [row[key] for row in rows], label=mode)
    axes[1].set(title="Validation COCO mask AP50", xlabel="Epoch", ylabel="AP50", ylim=(0, 1))
    if axes[1].lines:
        axes[1].legend()
    figure.tight_layout()
    figure.savefig(directory / f"{stage}_curves.png", dpi=140)
    if live_plot:
        try:
            from IPython import get_ipython
            from IPython.display import display, update_display
            if get_ipython() is not None:
                identifier = "cyststar_v2_" + stage
                if len(history) == 1:
                    display(figure, display_id=identifier)
                else:
                    update_display(figure, display_id=identifier)
        except ImportError:
            pass
    plt.close(figure)


def _validate(model, valid_ds, cfg, directory, epoch, modes, base_sha=None):
    from .benchmark import score_predictions
    from .predict import predict_dataset
    result = {}
    for mode in modes:
        predictions = predict_dataset(model, valid_ds, cfg, mode=mode, inference_mode="full")
        metrics = score_predictions(valid_ds, predictions, cfg, "CystStarNetV2-" + mode,
                                    directory / "validation_training", prefix=f"{mode}_epoch_{epoch:03d}",
                                    operating_threshold=cfg["operating_threshold"],
                                    inference={**_protocol(cfg), "variant": mode,
                                               "score": "base_score" if mode == "base" else
                                               "base_score * sigmoid(verifier_logit)**calibration_alpha",
                                               "base_checkpoint_sha256": base_sha})
        score = metrics["mask_AP50"]
        if score is None or not math.isfinite(float(score)) or score < 0:
            raise ValueError("Validation AP50 undefined; validation must contain annotated foreground")
        for key in ("mask_AP50", "mask_AP75", "mask_AP50_95", "F1", "MAE"):
            result[f"{mode}_{key}"] = float(metrics[key])
    return result


def _training_snapshot(schema, cfg, metadata, epoch, optimizer, scheduler, scaler, history, **extra):
    return {"schema": schema, "config": cfg, "metadata": metadata, "epoch": epoch,
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(), "rng_state": _rng(), "history": history, **extra}


def fit_base(cfg, train_ds, valid_ds):
    from .losses import detection_loss
    from .targets import build_targets

    cfg = _plain(resolve_config(cfg))
    _check_data(train_ds, valid_ds)
    directory, device = Path(cfg["out_dir"]), _device(cfg)
    directory.mkdir(parents=True, exist_ok=True)
    resume = cfg.get("base_resume_path")
    best_path = directory / "base_best.pt"
    if not resume and any((directory / name).exists() for name in ("base_last.pt", "base_best.pt")):
        raise FileExistsError("Base checkpoints exist; set base_resume_path or use a new experiment directory")
    if device.type == "cpu":
        warnings.warn("CPU training is slow; choose a Colab GPU runtime for the benchmark")
    seed_all(cfg["seed"])
    metadata = _metadata(cfg, train_ds, valid_ds, "base", device)
    previous = _read(resume, BASE_SCHEMA) if resume else None
    if previous is not None:
        validate_resume(previous, cfg, metadata)
    model = CystStarNetV2(cfg, pretrained=previous is None).to(device)
    configure_base_training(model, cfg)
    backbone, heads = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith(("backbone.", "encoder.")) else heads).append(parameter)
    if not backbone or not heads:
        raise ValueError("Cannot split encoder and detector parameters; expected backbone. or encoder. prefix")
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": cfg["lr"] * cfg["backbone_lr_factor"], "name": "backbone"},
        {"params": heads, "lr": cfg["lr"], "name": "detector"}], weight_decay=cfg["weight_decay"])
    scheduler = _schedule(optimizer, cfg["base_epochs"], cfg)
    use_amp = metadata["amp_enabled"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, start, best_score, best_epoch = [], 1, -1.0, None
    if previous is not None:
        model.load_state_dict(previous["model_state"], strict=True)
        optimizer.load_state_dict(previous["optimizer_state"])
        scheduler.load_state_dict(previous["scheduler_state"])
        scaler.load_state_dict(previous["scaler_state"])
        history, start = previous["history"], int(previous["epoch"]) + 1
        best_score, best_epoch = float(previous["best_ap50"]), int(previous["best_epoch"])
        associated = best_path if best_path.exists() else Path(resume).parent / "base_best.pt"
        best = _read(associated, BASE_SCHEMA)
        validate_resume(best, cfg, metadata)
        if int(best["epoch"]) != best_epoch:
            raise ValueError("Associated base_best.pt does not match the resume checkpoint")
        if associated.resolve() != best_path.resolve():
            atomic_save(best, best_path)
        del best
        _restore_rng(previous["rng_state"])
        del previous
    _json(directory / "base_config.json", cfg)
    _json(directory / "base_metadata.json", metadata)
    loader, generator = _loader(cfg, train_ds)
    for epoch in range(start, cfg["base_epochs"] + 1):
        configure_base_training(model, cfg)
        generator.manual_seed(cfg["seed"] + epoch)
        totals, n_images, steps, skipped, oversized_images = {}, 0, 0, 0, 0
        target_diagnostics = {key: 0 for key in ("n_instances", "n_regression_instances", "n_collisions",
                                                "n_capped_rays", "n_instances_with_capped_rays")}
        started, lr = time.monotonic(), optimizer.param_groups[-1]["lr"]
        progress = tqdm(loader, desc=f"Base {epoch}/{cfg['base_epochs']}", leave=False)
        for images, targets in progress:
            oversized_images += sum(int(image.shape[-2] > cfg["crop_size"] or
                                         image.shape[-1] > cfg["crop_size"]) for image in images)
            batch, sizes = pack_images([image.to(device, non_blocking=True) for image in images])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(batch)
                labels = build_targets(targets, sizes, outputs["heatmap_logits"].shape[-2:], cfg, device)
                losses = detection_loss(outputs, labels, cfg)
            diagnostics = labels.get("diagnostics", {})
            for key in target_diagnostics:
                target_diagnostics[key] += int(diagnostics.get(key, 0))
            successful = _optimizer_step(losses["loss"], model, optimizer, scaler, use_amp, cfg)
            steps += int(successful)
            skipped += int(not successful)
            n_images += len(images)
            for key, value in losses.items():
                if torch.is_tensor(value) and value.numel() == 1:
                    totals[key] = totals.get(key, 0.0) + float(value.detach()) * len(images)
            progress.set_postfix(loss=f"{totals['loss']/n_images:.4f}", lr=f"{lr:.2g}")
            del outputs, labels, losses, batch
        if steps == 0:
            raise FloatingPointError("All base optimizer steps overflowed; inspect inputs or disable AMP")
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"epoch": epoch, "lr": lr, **{k: v/n_images for k, v in totals.items()},
               "training_images": n_images, "oversized_training_images": oversized_images,
               "oversized_training_fraction": oversized_images / n_images,
               **{"target_" + key: value for key, value in target_diagnostics.items()},
               "target_collision_fraction": target_diagnostics["n_collisions"] / max(1, target_diagnostics["n_instances"]),
               "optimizer_steps": steps, "amp_skipped_steps": skipped,
               "train_seconds": round(time.monotonic()-started, 2)}
        improved = False
        if epoch == 1 or epoch % cfg["eval_every"] == 0 or epoch == cfg["base_epochs"]:
            row.update(_validate(model, valid_ds, cfg, directory, epoch, ("base",)))
            if row["base_mask_AP50"] > best_score:
                best_score, best_epoch, improved = row["base_mask_AP50"], epoch, True
        history.append(row)
        state = _training_snapshot(BASE_SCHEMA, cfg, metadata, epoch, optimizer, scheduler, scaler, history,
                                   model_state=model.state_dict(), best_ap50=best_score, best_epoch=best_epoch)
        if improved:
            atomic_save(state, best_path)
        atomic_save(state, directory / "base_last.pt")
        _history(history, directory, "base", cfg.get("live_plot", True))
        print(f"Base epoch {epoch}: loss={row['loss']:.4f}; best AP50={best_score:.4f} (epoch {best_epoch})")
        del state
    best = _read(best_path, BASE_SCHEMA)
    model.load_state_dict(best["model_state"], strict=True)
    return model.eval(), history


def _verify_base_identity(base, cfg, metadata):
    for key in ("source", "data_fingerprints"):
        if base["metadata"].get(key) != metadata.get(key):
            raise ValueError(f"Verifier training base {key} mismatch")
    old = resolve_config(base["config"])
    allowed = {"out_dir", "data_dir", "base_resume_path", "verifier_resume_path", "live_plot", "device", "num_workers",
               "verifier_epochs", "verifier_lr", "verifier_eval_every", "verifier_candidates",
               "verifier_positive_iou", "verifier_negative_iou", "verifier_positive_fraction"}
    changed = [key for key in set(old) | set(cfg)
               if key not in allowed and old.get(key) != cfg.get(key)]
    if changed:
        raise ValueError(f"Frozen base configuration changed: {sorted(changed)}")


def fit_verifiers(cfg, model, train_ds, valid_ds):
    from .losses import verification_loss
    from .proposals import match_training_proposals

    cfg = _plain(resolve_config(cfg))
    _check_data(train_ds, valid_ds)
    directory, device = Path(cfg["out_dir"]), _device(cfg)
    base_path = directory / "base_best.pt"
    base = _read(base_path, BASE_SCHEMA)
    base_sha = sha256_file(base_path)
    metadata = _metadata(cfg, train_ds, valid_ds, "verifier", device)
    _verify_base_identity(base, cfg, metadata)
    metadata.update({"base_sha256": base_sha, "base_epoch": int(base["epoch"]),
                     "candidate_policy": "same detached proposals and labels for all three heads each step",
                     "base_frozen": True})
    resume = cfg.get("verifier_resume_path")
    if not resume and any((directory / name).exists() for name in
                          ("verifier_last.pt", *[f"verifier_{mode}_best.pt" for mode in MODES])):
        raise FileExistsError("Verifier checkpoints exist; set verifier_resume_path or use a separate experiment")
    # Reload the selected detector so a caller cannot silently use base_last.
    model.load_state_dict(base["model_state"], strict=True)
    del base
    model.to(device)
    configure_verifier_training(model)
    counts = {mode: sum(p.numel() for p in model.verifiers[mode].parameters()) for mode in MODES}
    if len(set(counts.values())) != 1:
        raise ValueError(f"Verifier controls must have equal parameter counts: {counts}")
    metadata["verifier_parameters"] = counts
    seed_all(cfg["seed"] + 10000)
    optimizer = torch.optim.AdamW(model.verifiers.parameters(), lr=cfg["verifier_lr"], weight_decay=cfg["weight_decay"])
    scheduler = _schedule(optimizer, cfg["verifier_epochs"], cfg)
    use_amp = metadata["amp_enabled"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, start = [], 1
    best_scores, best_epochs = {mode: -1.0 for mode in MODES}, {mode: None for mode in MODES}
    if resume:
        previous = _read(resume, VERIFIER_SCHEMA)
        validate_resume(previous, cfg, metadata)
        if previous.get("base_sha256") != base_sha:
            raise ValueError("Verifier resume requires the exact same base_best.pt bytes")
        model.verifiers.load_state_dict(previous["verifiers_state"], strict=True)
        optimizer.load_state_dict(previous["optimizer_state"])
        scheduler.load_state_dict(previous["scheduler_state"])
        scaler.load_state_dict(previous["scaler_state"])
        history, start = previous["history"], int(previous["epoch"])+1
        best_scores, best_epochs = previous["best_scores"], previous["best_epochs"]
        for mode in MODES:
            destination = directory / f"verifier_{mode}_best.pt"
            associated = destination if destination.exists() else Path(resume).parent / destination.name
            head = _read(associated, HEAD_SCHEMA)
            _check_head(head, mode, base_sha)
            if int(head["epoch"]) != int(best_epochs[mode]):
                raise ValueError(f"Associated {mode} best checkpoint does not match resume epoch")
            if associated.resolve() != destination.resolve():
                atomic_save(head, destination)
        _restore_rng(previous["rng_state"])
        del previous
    _json(directory / "verifier_config.json", cfg)
    _json(directory / "verifier_metadata.json", metadata)
    loader, generator = _loader(cfg, train_ds)
    for epoch in range(start, cfg["verifier_epochs"]+1):
        configure_verifier_training(model)
        generator.manual_seed(cfg["seed"] + 10000 + epoch)
        totals, n_candidates, n_positives, steps, skipped, empty_batches = {}, 0, 0, 0, 0, 0
        n_images, oversized_images = 0, 0
        started, lr = time.monotonic(), optimizer.param_groups[0]["lr"]
        progress = tqdm(loader, desc=f"Verifiers {epoch}/{cfg['verifier_epochs']}", leave=False)
        for images, targets in progress:
            n_images += len(images)
            oversized_images += sum(int(image.shape[-2] > cfg["crop_size"] or
                                         image.shape[-1] > cfg["crop_size"]) for image in images)
            batch, sizes = pack_images([image.to(device, non_blocking=True) for image in images])
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(batch)
            # Exactly one random sampling/matching call, shared across controls.
            proposals, labels = match_training_proposals(outputs, targets, sizes, cfg)
            labels = labels.detach().to(device=device, dtype=torch.float32)
            proposals = {key: value.detach().to(device) if torch.is_tensor(value) else value
                         for key, value in proposals.items()}
            if not labels.numel():
                empty_batches += 1
                del outputs, batch, proposals, labels
                continue
            with torch.autocast(device_type=device.type, enabled=use_amp):
                losses = {mode: verification_loss(model.verify(outputs["features"].detach(), proposals, mode), labels)
                          for mode in MODES}
                loss = sum(losses.values())
            successful = _optimizer_step(loss, model, optimizer, scaler, use_amp, cfg, per_head=True)
            steps += int(successful)
            skipped += int(not successful)
            n = int(labels.numel())
            n_candidates += n
            n_positives += int(labels.sum().item())
            for key, value in {**losses, "loss": loss}.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * n
            progress.set_postfix(loss=f"{totals['loss']/n_candidates:.4f}", proposals=n)
            del batch, outputs, proposals, labels, losses, loss
        if steps == 0:
            raise RuntimeError("No verifier optimizer steps: check matched candidates, GT masks, and AMP overflow")
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"epoch": epoch, "lr": lr, **{key: value/n_candidates for key, value in totals.items()},
               "training_images": n_images, "oversized_training_images": oversized_images,
               "oversized_training_fraction": oversized_images / n_images,
               "n_candidates": n_candidates, "n_positive_candidates": n_positives,
               "n_negative_candidates": n_candidates - n_positives,
               "optimizer_steps": steps, "amp_skipped_steps": skipped,
               "empty_candidate_batches": empty_batches, "train_seconds": round(time.monotonic()-started, 2)}
        improved = []
        if epoch == 1 or epoch % cfg["verifier_eval_every"] == 0 or epoch == cfg["verifier_epochs"]:
            row.update(_validate(model, valid_ds, cfg, directory, epoch, MODES, base_sha=base_sha))
            for mode in MODES:
                score = row[f"{mode}_mask_AP50"]
                if score > best_scores[mode]:
                    best_scores[mode], best_epochs[mode] = score, epoch
                    improved.append(mode)
        history.append(row)
        for mode in improved:
            atomic_save({"schema": HEAD_SCHEMA, "mode": mode, "config": cfg, "metadata": metadata,
                         "epoch": epoch, "base_sha256": base_sha, "best_ap50": best_scores[mode],
                         "head_state": model.verifiers[mode].state_dict()}, directory / f"verifier_{mode}_best.pt")
        state = _training_snapshot(VERIFIER_SCHEMA, cfg, metadata, epoch, optimizer, scheduler, scaler, history,
                                   base_sha256=base_sha, verifiers_state=model.verifiers.state_dict(),
                                   best_scores=best_scores, best_epochs=best_epochs)
        atomic_save(state, directory / "verifier_last.pt")
        _history(history, directory, "verifier", cfg.get("live_plot", True))
        print(f"Verifier epoch {epoch}: loss={row['loss']:.4f}; best AP50=" +
              ", ".join(f"{mode}:{best_scores[mode]:.4f}" for mode in MODES))
        del state
    for mode in MODES:
        head = _read(directory / f"verifier_{mode}_best.pt", HEAD_SCHEMA)
        _check_head(head, mode, base_sha)
        model.verifiers[mode].load_state_dict(head["head_state"], strict=True)
    return model.eval(), history


def _check_head(head, mode, base_sha):
    if head.get("mode") != mode or mode not in MODES:
        raise ValueError("Verifier checkpoint mode mismatch")
    if head.get("base_sha256") != base_sha or head["metadata"].get("base_sha256") != base_sha:
        raise ValueError("Verifier checkpoint belongs to a different base checkpoint SHA256")
    if "head_state" not in head or any(key.startswith(("backbone.", "encoder.")) for key in head["head_state"]):
        raise ValueError("Expected a verifier head-only state_dict")


def load_experiment(base_path, verifier_paths=None, device="cpu"):
    """Strictly load one base and optional matching head-only checkpoints.

    verifier_paths can be a mode->path mapping or a list of head checkpoint paths.
    Returned metadata identifies which trained verifiers were actually loaded.
    """
    base = _read(base_path, BASE_SCHEMA)
    cfg = resolve_config(base["config"])
    model = CystStarNetV2(cfg, pretrained=False)
    model.load_state_dict(base["model_state"], strict=True)
    digest = sha256_file(base_path)
    metadata = {"base": base["metadata"], "base_epoch": int(base["epoch"]),
                "base_sha256": digest, "base_path": str(Path(base_path).resolve()), "verifiers": {}}
    if verifier_paths:
        if isinstance(verifier_paths, dict):
            items = list(verifier_paths.items())
        else:
            items = [(None, path) for path in verifier_paths]
        verifier_cfg = None
        for requested_mode, path in items:
            head = _read(path, HEAD_SCHEMA)
            mode = head.get("mode")
            _check_head(head, requested_mode or mode, digest)
            if mode in metadata["verifiers"]:
                raise ValueError(f"Duplicate verifier checkpoint for {mode}")
            if head["metadata"].get("source") != base["metadata"].get("source"):
                raise ValueError("Base and verifier source fingerprints differ")
            if head["metadata"].get("data_fingerprints") != base["metadata"].get("data_fingerprints"):
                raise ValueError("Base and verifier training/validation fingerprints differ")
            current_cfg = resolve_config(head["config"])
            _verify_base_identity(base, current_cfg, head["metadata"])
            ignored = {"base_resume_path", "verifier_resume_path", "out_dir", "data_dir", "device", "num_workers", "live_plot"}
            if verifier_cfg is not None and any(verifier_cfg.get(k) != current_cfg.get(k)
                for k in set(verifier_cfg) | set(current_cfg) if k not in ignored):
                raise ValueError("Verifier checkpoint configurations differ")
            verifier_cfg = current_cfg
            model.verifiers[mode].load_state_dict(head["head_state"], strict=True)
            metadata["verifiers"][mode] = {"path": str(Path(path).resolve()), "epoch": int(head["epoch"]),
                                             "best_ap50": head["best_ap50"], "sha256": sha256_file(path)}
        if verifier_cfg is not None:
            cfg = verifier_cfg
    model.to(device).eval()
    return model, cfg, metadata
