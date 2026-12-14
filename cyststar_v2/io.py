"""Portable result IO; no credentials are stored in configs."""
import json
from pathlib import Path
import zipfile


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return str(path)


def safe_extract_zip(path, destination):
    """Extract a trusted dataset/result ZIP while rejecting path traversal/symlinks."""
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        total = sum(item.file_size for item in archive.infolist())
        if total > 20 * 1024**3:
            raise ValueError("ZIP exceeds 20 GiB uncompressed limit")
        for item in archive.infolist():
            target = (root / item.filename).resolve()
            if not target.is_relative_to(root) or (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Unsafe ZIP entry: {item.filename}")
        archive.extractall(root)
    return root


def find_dataset_root(directory):
    candidates = sorted(p.parent for p in Path(directory).rglob("data.yaml")
                        if (p.parent / "train" / "images").is_dir())
    if len(candidates) != 1:
        raise ValueError(f"Expected one YOLO segmentation dataset root; found {len(candidates)}")
    return str(candidates[0].resolve())
