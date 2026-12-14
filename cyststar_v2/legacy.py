"""Faithful inference adapter for the user's original CystStarNet notebook.

Only %%writefile cyststar/*.py cells are extracted. Notebook setup, data download,
training, credential and shell cells are never executed. Imports live in a unique
temporary namespace; the original global ``cyststar`` package is not modified.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import json
import math
import re
import sys
import tempfile
import types
import uuid
import warnings
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils


_WRITEFILE = re.compile(r"^%%writefile\s+cyststar/([A-Za-z_][A-Za-z_0-9]*\.py)\s*$")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_modules(notebook_path, package_dir):
    nb = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    sources = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        source = source if isinstance(source, str) else "".join(source)
        lines = source.splitlines(keepends=True)
        if not lines:
            continue
        match = _WRITEFILE.fullmatch(lines[0].strip())
        if match is None:
            continue
        name = match.group(1)
        if name in sources:
            raise ValueError(f"Ambiguous notebook: duplicate %%writefile for {name}.")
        code = "".join(lines[1:])
        ast.parse(code, filename=name)
        sources[name] = code
    missing = {"config.py", "data.py", "model.py", "infer.py"} - sources.keys()
    if missing:
        raise ValueError(f"Notebook is missing original module writefile cells: {sorted(missing)}")
    package_dir = Path(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)
    for name, code in sources.items():
        (package_dir / name).write_text(code, encoding="utf-8")
    return sorted(sources)


def _checkpoint_state(checkpoint):
    import torch

    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a tensor state_dict or a checkpoint dictionary.")
    if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
        return checkpoint, "bare_state_dict"
    for key in ("model_state_dict", "state_dict", "model_state", "model"):
        state = checkpoint.get(key)
        if isinstance(state, dict) and state and all(isinstance(v, torch.Tensor) for v in state.values()):
            return state, key
    raise ValueError("No tensor state_dict found; do not use pickled model objects.")


def predict_cyststar(notebook_path, checkpoint_path, config_path, dataset, *, ap_min_score=0.001, tta=False, candidate_max_dets=300, device=None):
    """Run the original model and decoder; convert polygons to COCO mask RLE.

    Image shape must equal cfg.IMG x cfg.IMG. This explicit restriction prevents
    resizing differences from silently changing the common benchmark GT. AP uses
    the same common GT supplied by ``dataset.to_coco()`` outside this adapter.
    Candidate cap is applied by score after the original local-max decoder, with
    no new polygon NMS, model changes, focus-based GT exclusions or recalibration.
    """
    import torch

    ap_min_score = float(ap_min_score)
    if not math.isfinite(ap_min_score) or not 0 <= ap_min_score < 1:
        raise ValueError("ap_min_score must be finite in [0, 1).")
    candidate_max_dets = int(candidate_max_dets)
    if candidate_max_dets < 1:
        raise ValueError("candidate_max_dets must be a positive integer.")
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    namespace = f"legacy_cyststar_{uuid.uuid4().hex}"
    detections, warning_messages, per_image_counts = [], set(), []
    versions = {}
    for package in ("torch", "torchvision", "timm", "numpy", "opencv-python-headless", "pycocotools"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    with tempfile.TemporaryDirectory(prefix="cyststar_benchmark_") as temp_dir:
        package_dir = Path(temp_dir) / "legacy_cyststar"
        modules = _extract_modules(notebook_path, package_dir)
        # A namespace avoids executing the original __init__, which imports train
        # and tools. Only config, data, model and infer are imported below.
        package = types.ModuleType(namespace)
        package.__path__ = [str(package_dir)]
        package.__package__ = namespace
        package.__spec__ = importlib.machinery.ModuleSpec(namespace, loader=None, is_package=True)
        package.__spec__.submodule_search_locations = [str(package_dir)]
        sys.modules[namespace] = package
        try:
            config_mod = importlib.import_module(f"{namespace}.config")
            data_mod = importlib.import_module(f"{namespace}.data")
            model_mod = importlib.import_module(f"{namespace}.model")
            infer_mod = importlib.import_module(f"{namespace}.infer")
            cfg = config_mod.load_cfg(str(config_path))
            cfg = dict(cfg, PRETRAINED=False)
            if int(cfg.get("NC", 1)) != 1:
                raise ValueError("Common CCN benchmark requires the original checkpoint to have NC=1.")
            cfg["NC"] = 1
            if cfg.get("NMS_K") is None:
                cfg["NMS_K"] = 3 if int(cfg["IMG"]) <= 640 else 5
            size = int(cfg["IMG"])
            for rec in dataset.records:
                if (int(rec["height"]), int(rec["width"])) != (size, size):
                    raise ValueError(f"Legacy adapter expects {size}x{size} native inputs, but {rec['file_name']} has {rec['width']}x{rec['height']}. Re-export matching data; no implicit resizing is performed.")
            model = model_mod.CystStarNet(cfg).to(target_device)
            checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
            state, state_format = _checkpoint_state(checkpoint)
            model.load_state_dict(state, strict=True)
            del checkpoint, state
            model.eval()
            with torch.inference_mode():
                for i, record in enumerate(dataset.records):
                    raw_rgb, _ = dataset.read_raw(i)
                    if raw_rgb.dtype != np.uint8 or raw_rgb.shape != (size, size, 3):
                        raise ValueError("Dataset read_raw differs from the validated record geometry or uint8 RGB format.")
                    processed = raw_rgb.copy()
                    if cfg.get("USE_WB", True):
                        with warnings.catch_warnings(record=True) as captured:
                            warnings.simplefilter("always", RuntimeWarning)
                            processed = data_mod.white_balance(processed)
                        warning_messages.update(str(w.message) for w in captured)
                    x = data_mod.to_input(processed, cfg)
                    if not bool(torch.isfinite(x).all()):
                        raise ValueError(f"Original preprocessing produced non-finite inputs: {record['file_name']}")
                    predictions = infer_mod.predict(model, x, processed, cfg, th=ap_min_score, tta=bool(tta))
                    predictions = sorted(predictions, key=lambda p: -float(p["score"]))
                    kept = predictions[:candidate_max_dets]
                    per_image_counts.append({"image_id": int(record["image_id"]), "raw_candidates": len(predictions), "retained_candidates": len(kept), "capped": len(predictions) > candidate_max_dets})
                    for pred in kept:
                        if int(pred.get("cls", 0)) != 0:
                            raise ValueError("Unexpected non-CCN class in original predictions.")
                        score = float(pred["score"])
                        polygon = np.asarray(pred["poly"])
                        if not math.isfinite(score) or not np.isfinite(polygon).all():
                            raise ValueError("Original prediction contains non-finite score or polygon.")
                        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                            raise ValueError("Original prediction is not a polygon with at least three points.")
                        mask = np.zeros((size, size), np.uint8)
                        cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
                        if not mask.any():
                            raise ValueError("Original decoder produced an empty mask; inspect its polygon/coordinate convention.")
                        rle = mask_utils.encode(np.asfortranarray(mask))
                        bbox = mask_utils.toBbox(rle).astype(float).tolist()
                        rle["counts"] = rle["counts"].decode("ascii")
                        detections.append({"image_id": int(record["image_id"]), "category_id": 1, "segmentation": rle, "score": score, "bbox": bbox})
            protocol_cfg = {key: cfg.get(key) for key in ("IMG", "STRIDE", "N_RAYS", "NMS_K", "USE_WB", "USE_LAB_IN", "USE_SEG_AUX", "USE_DENSE_RAY", "FOCUS_TH", "NC")}
        finally:
            for name in list(sys.modules):
                if name == namespace or name.startswith(namespace + "."):
                    sys.modules.pop(name, None)

    metadata = {
        "model": "original_CystStarNet", "adapter_version": 1,
        "checkpoint_format": state_format, "strict_state_dict": True,
        "pretrained_download": False, "device": str(target_device),
        "notebook_sha256": _sha256(notebook_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config_sha256": _sha256(config_path),
        "dataset_fingerprint": getattr(dataset, "fingerprint", None),
        "n_images": len(dataset.records), "n_candidates": len(detections),
        "modules_extracted": modules, "versions": versions,
        "legacy_config": protocol_cfg,
        "inference_protocol": {
            "ap_min_score": ap_min_score, "score_comparison": "> (original decoder)",
            "candidate_max_dets": candidate_max_dets,
            "TTA": "heatmap_horizontal_vertical" if tta else "none",
            "ray_TTA": False, "input": "original uint8 RGB then original white_balance/to_input",
            "geometry": "native dimensions must exactly match saved IMG; no resizing",
            "decoder": "original heatmap local maxima and integer ray polygons; no added mask NMS",
            "GT_policy": "use dataset.to_coco() outside this adapter; original FOCUS_TH never excludes common GT",
            "candidate_counts": per_image_counts,
        },
        "preprocessing_warnings": sorted(warning_messages),
    }
    return detections, metadata
