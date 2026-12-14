"""Stage-freezing and checkpoint controls on the real custom detector/heads.

A small injected encoder keeps these engine tests fast and download-free. The
separate model suite covers the real HRNet constructor and forward pass.
"""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from cyststar_v2.config import resolve_config
from cyststar_v2.engine import (BASE_SCHEMA, HEAD_SCHEMA, MODES, _check_head,
                               _metadata, _verify_base_identity, atomic_save, configure_base_training,
                               configure_verifier_training, load_experiment,
                               sha256_file, validate_resume)
from cyststar_v2.model import CystStarNetV2


class _FeatureInfo:
    def channels(self):
        return [8, 16, 24, 32]


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_info = _FeatureInfo()
        self.layers = nn.ModuleList([nn.Conv2d(3, 8, 3, stride=2, padding=1),
                                    nn.Conv2d(8, 16, 3, stride=2, padding=1),
                                    nn.Conv2d(16, 24, 3, stride=2, padding=1),
                                    nn.Conv2d(24, 32, 3, stride=2, padding=1)])

    def forward(self, image):
        result = []
        for layer in self.layers:
            image = torch.relu(layer(image))
            result.append(image)
        return result


class _Identity:
    fingerprint = "train-fingerprint"
    def __len__(self):
        return 2


def _factory(cfg, pretrained=False):
    return CystStarNetV2(cfg, pretrained=False, backbone=TinyEncoder())


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = resolve_config({"feature_channels": 16, "verifier_hidden": 8,
                                   "n_rays": 8, "roi_sample_points": 8, "roi_grid_size": 3,
                                   "base_epochs": 2, "verifier_epochs": 2,
                                   "amp": False, "live_plot": False})
        self.model = _factory(self.cfg)

    def _metadata(self, stage="base"):
        return _metadata(self.cfg, _Identity(), _Identity(), stage, torch.device("cpu"))

    def _base_checkpoint(self):
        return {"schema": BASE_SCHEMA, "config": self.cfg, "metadata": self._metadata(),
                "epoch": 1, "model_state": self.model.state_dict(), "best_ap50": 0.3,
                "best_epoch": 1, "optimizer_state": {}, "scheduler_state": {},
                "scaler_state": {}, "rng_state": {}, "history": []}

    def test_stage_two_only_updates_heads_on_same_real_features(self):
        configure_verifier_training(self.model)
        self.assertFalse(self.model.training)
        self.assertFalse(self.model.backbone.training)
        self.assertTrue(self.model.verifiers.training)
        frozen_before = {name: value.detach().clone() for name, value in self.model.state_dict().items()
                         if not name.startswith("verifiers.")}
        head_before = {mode: self.model.verifiers[mode].output[-1].weight.detach().clone() for mode in MODES}
        with torch.no_grad():
            outputs = self.model(torch.rand(2, 3, 64, 64))
        proposals = {"center": torch.tensor([[20., 20.], [40., 40.], [30., 24.], [48., 32.]]),
                     "rays": torch.full((4, 8), 7.), "scores": torch.ones(4),
                     "batch_indices": torch.tensor([0, 0, 1, 1]),
                     "image_sizes": torch.tensor([[64, 64]] * 4)}
        labels = torch.tensor([1., 0., 1., 0.])
        optimizer = torch.optim.AdamW(self.model.verifiers.parameters(), lr=0.01)
        loss = sum(nn.functional.binary_cross_entropy_with_logits(
            self.model.verify(outputs["features"], proposals, mode), labels) for mode in MODES)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for name, parameter in self.model.named_parameters():
            if not name.startswith("verifiers."):
                self.assertIsNone(parameter.grad)
        optimizer.step()
        current = self.model.state_dict()
        self.assertTrue(all(torch.equal(value, current[name]) for name, value in frozen_before.items()))
        for mode in MODES:
            self.assertFalse(torch.equal(head_before[mode], self.model.verifiers[mode].output[-1].weight))

    def test_base_stage_freezes_unused_verifiers(self):
        configure_base_training(self.model, self.cfg)
        self.assertTrue(self.model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.model.verifiers.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in self.model.backbone.parameters()))

    def test_base_and_head_strict_roundtrip_and_wrong_base_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            base_path, head_path = Path(directory)/"base.pt", Path(directory)/"head.pt"
            atomic_save(self._base_checkpoint(), base_path)
            digest = sha256_file(base_path)
            metadata = self._metadata("verifier")
            metadata["base_sha256"] = digest
            head = {"schema": HEAD_SCHEMA, "mode": "contour", "config": self.cfg,
                    "metadata": metadata, "epoch": 1, "base_sha256": digest,
                    "head_state": self.model.verifiers["contour"].state_dict(), "best_ap50": 0.4}
            atomic_save(head, head_path)
            with patch("cyststar_v2.engine.CystStarNetV2", side_effect=_factory):
                model, cfg, loaded = load_experiment(base_path, {"contour": head_path})
                self.assertFalse(model.training)
                self.assertEqual(loaded["base_sha256"], digest)
                self.assertEqual(set(loaded["verifiers"]), {"contour"})
                self.assertTrue(torch.equal(model.ray_head[-1].weight, self.model.ray_head[-1].weight))
                head["base_sha256"] = "different-base"
                atomic_save(head, head_path)
                with self.assertRaisesRegex(ValueError, "different base"):
                    load_experiment(base_path, {"contour": head_path})
            self.assertFalse(list(Path(directory).glob("*.tmp")))

    def test_missing_state_key_is_not_silently_loaded(self):
        checkpoint = self._base_checkpoint()
        checkpoint["model_state"] = dict(checkpoint["model_state"])
        checkpoint["model_state"].pop("offset_head.weight")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"broken.pt"
            atomic_save(checkpoint, path)
            with patch("cyststar_v2.engine.CystStarNetV2", side_effect=_factory):
                with self.assertRaises(RuntimeError):
                    load_experiment(path)

    def test_resume_data_source_schedule_and_configuration_guards(self):
        checkpoint, metadata = self._base_checkpoint(), self._metadata()
        validate_resume(checkpoint, self.cfg, metadata)
        for key in ("data_fingerprints", "source", "schedule", "protocol"):
            changed = copy.deepcopy(metadata)
            changed[key] = {"different": True}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                validate_resume(checkpoint, self.cfg, changed)
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            validate_resume(checkpoint, {**self.cfg, "lr": 0.002}, metadata)
        validate_resume(checkpoint, {**self.cfg, "out_dir": "/different/location"}, metadata)

    def test_frozen_base_rejects_changed_verifier_architecture(self):
        checkpoint, metadata = self._base_checkpoint(), self._metadata("verifier")
        with self.assertRaisesRegex(ValueError, "verifier_hidden"):
            _verify_base_identity(checkpoint, {**self.cfg, "verifier_hidden": 16}, metadata)
        # A new stage-two run may change its training budget without rebuilding
        # the frozen feature extractor or silently changing classifier topology.
        _verify_base_identity(checkpoint, {**self.cfg, "verifier_epochs": 3, "verifier_lr": 0.001}, metadata)


if __name__ == "__main__":
    unittest.main()
