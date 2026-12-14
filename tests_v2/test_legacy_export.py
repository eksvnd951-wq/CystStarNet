"""Small real-mask checks for exports and safe original-notebook adaptation."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from cyststar_v2.export import export_instances
from cyststar_v2.legacy import _extract_modules, predict_cyststar


def encode(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


class TinyDataset:
    fingerprint = "fixture-fingerprint"

    def __init__(self):
        self.records = [{"image_id": i + 1, "file_name": f"image-{i}.png", "height": 16, "width": 16} for i in range(2)]

    def read_raw(self, i):
        rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        rgb[:] = [150, 40, 60]
        masks = np.zeros((1 if i == 0 else 0, 16, 16), dtype=np.uint8)
        if i == 0:
            masks[0, 2:6, 3:9] = 1
            masks[0, 2:4, 3:5] = 0  # Transparent interior of bounding-box crop.
        return rgb, masks


class ExportTests(unittest.TestCase):
    def test_native_mask_color_alpha_and_zero_image_counts(self):
        ds = TinyDataset()
        mask = ds.read_raw(0)[1][0]
        det = {"image_id": 1, "category_id": 1, "score": 0.5, "segmentation": encode(mask)}
        with tempfile.TemporaryDirectory() as tmp:
            summary = export_instances(ds, [det, dict(det, score=0.49)], 0.5, tmp)
            self.assertEqual(summary["n_instances"], 1)
            with open(summary["instances_csv"], encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(int(rows[0]["area_px2"]), 20)
            self.assertEqual(float(rows[0]["mean_R_0_255"]), 150)
            self.assertGreater(float(rows[0]["mean_L_star"]), 0)
            self.assertLess(float(rows[0]["mean_L_star"]), 100)
            self.assertGreaterEqual(float(rows[0]["major_axis_px"]), float(rows[0]["minor_axis_px"]))
            crop = np.array(Image.open(Path(tmp) / rows[0]["crop_file"]))
            self.assertEqual(crop.shape, (4, 6, 4))
            self.assertEqual(int((crop[:, :, 3] > 0).sum()), 20)
            self.assertTrue((crop[:, :, :3] == [150, 40, 60]).all())
            with open(summary["counts_csv"], encoding="utf-8-sig", newline="") as handle:
                counts = list(csv.DictReader(handle))
            self.assertEqual([int(x["model_count"]) for x in counts], [1, 0])
            self.assertTrue((Path(tmp) / counts[1]["overlay_file"]).exists())
            json.loads(Path(summary["summary_json"]).read_text())

    def test_empty_detections_and_mismatched_image(self):
        ds = TinyDataset()
        with tempfile.TemporaryDirectory() as tmp:
            summary = export_instances(ds, [], 0.5, tmp)
            self.assertEqual(summary["n_instances"], 0)
            self.assertEqual(summary["n_images"], 2)
            bad = {"image_id": 999, "category_id": 1, "score": 0.8, "segmentation": encode(ds.read_raw(0)[1][0])}
            with self.assertRaisesRegex(ValueError, "unknown image_id"):
                export_instances(ds, [bad], 0.5, tmp)


def fake_notebook(path):
    sources = {
        "__init__.py": "raise RuntimeError('Original package init should never execute')\n",
        "config.py": "import json\ndef load_cfg(path):\n    return json.load(open(path))\n",
        "data.py": "import torch\ndef white_balance(img):\n    return img\ndef to_input(img, cfg):\n    return torch.from_numpy(img.copy()).permute(2,0,1).float()/255\n",
        "model.py": "import torch\nclass CystStarNet(torch.nn.Module):\n    def __init__(self, cfg):\n        super().__init__()\n        assert cfg['PRETRAINED'] is False\n        self.weight = torch.nn.Parameter(torch.zeros(1))\n",
        "infer.py": "import numpy as np\nfrom .data import to_input\ndef predict(model, x, img, cfg, th=None, tta=False):\n    assert not model.training\n    assert float(model.weight[0]) == 42\n    p=np.array([[3,2],[8,2],[8,5],[3,5]], dtype=np.int32)\n    return [dict(score=s, cls=0, poly=p) for s in [0.2,0.8] if s>th]\n",
    }
    cells = [{"cell_type": "code", "source": ["raise RuntimeError('Regular notebook cells should never execute')\n"]}]
    for name, code in sources.items():
        cells.append({"cell_type": "code", "source": [f"%%writefile cyststar/{name}\n", code]})
    path.write_text(json.dumps({"cells": cells}), encoding="utf-8")


class LegacyTests(unittest.TestCase):
    def test_strict_checkpoint_original_modules_and_namespace_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            notebook, checkpoint, config = folder / "model.ipynb", folder / "best.pt", folder / "config.json"
            fake_notebook(notebook)
            torch.save({"weight": torch.tensor([42.0])}, checkpoint)
            config.write_text(json.dumps({"IMG": 16, "NC": 1, "NMS_K": 3, "USE_WB": True}))
            before = set(sys.modules)
            detections, metadata = predict_cyststar(notebook, checkpoint, config, TinyDataset(), candidate_max_dets=1, device="cpu")
            self.assertEqual(len(detections), 2)
            self.assertTrue(all(d["score"] == 0.8 for d in detections))
            self.assertEqual(metadata["inference_protocol"]["TTA"], "none")
            self.assertTrue(all(row["capped"] for row in metadata["inference_protocol"]["candidate_counts"]))
            self.assertFalse(any(k.startswith("legacy_cyststar_") for k in set(sys.modules) - before))
            self.assertEqual(metadata["checkpoint_format"], "bare_state_dict")
            json.dumps(detections, allow_nan=False)
            json.dumps(metadata, allow_nan=False)
            rle = dict(detections[0]["segmentation"])
            rle["counts"] = rle["counts"].encode("ascii")
            self.assertEqual(int(mask_utils.decode(rle).sum()), 24)
            torch.save({"wrong_key": torch.tensor([42.0])}, checkpoint)
            with self.assertRaises(RuntimeError):
                predict_cyststar(notebook, checkpoint, config, TinyDataset(), device="cpu")
            self.assertFalse(any(k.startswith("legacy_cyststar_") for k in set(sys.modules) - before))

    def test_duplicate_writefile_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            notebook = Path(tmp) / "model.ipynb"
            fake_notebook(notebook)
            nb = json.loads(notebook.read_text())
            nb["cells"].append(nb["cells"][2])
            notebook.write_text(json.dumps(nb))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _extract_modules(notebook, Path(tmp) / "pkg")


if __name__ == "__main__":
    unittest.main()
