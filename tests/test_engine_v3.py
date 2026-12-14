"""Real local-head optimization and strict experiment linkage checks.

V2 base construction has its own unchanged tests. These tests inject a tiny
frozen base to test new V3 state linkage without downloading HRNet weights.
"""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from cyststar_v3.config import resolve_config
from cyststar_v3.model import RefinementSystem
from cyststar_v3.losses import refinement_loss, quality_loss
from cyststar_v3.engine import (
    REFINER_HEAD_SCHEMA, QUALITY_HEAD_SCHEMA, atomic_save, configure_stage,
    independent_optimizer_step, load_experiment, sha256_file, source_fingerprint,
    _refiner_config_compatible, _same_control_config, _metadata, validate_resume,
    validate_quality_class_counts,
)


class _Dataset:
    fingerprint = "same-data-sha"
    def __len__(self):
        return 2


class _Cache:
    fingerprint = "cache-sha"
    metadata = {"source_counts": {"actual": 2}, "label_counts": {}}


class EngineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg = resolve_config({"patch_size": 32, "refiner_width": 8, "device": "cpu",
                                   "refiner_epochs": 2, "quality_epochs": 2,
                                   "amp": False, "num_workers": 0, "live_plot": False})
        self.base_cfg = {"ap_min_score": 0., "candidate_max_dets": 300}
        self.data = {"train": "same-data-sha", "valid": "same-data-sha"}
        self.base_metadata = {"base": {"data_fingerprints": self.data}, "base_epoch": 1}

    def patches(self):
        mask = torch.zeros(2, 1, 32, 32)
        mask[:, :, 10:23, 9:22] = 1
        return {"rgb": torch.rand(2, 3, 32, 32), "coarse": mask,
                "center": torch.zeros_like(mask), "valid": torch.ones_like(mask)}

    def test_controls_are_clipped_independently(self):
        modules = nn.ModuleDict({"a": nn.Linear(1, 1, bias=False), "b": nn.Linear(1, 1, bias=False)})
        for module in modules.values():
            nn.init.zeros_(module.weight)
        optimizers = {mode: torch.optim.SGD(module.parameters(), lr=1.) for mode, module in modules.items()}
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        loss = 1000*modules["a"](torch.ones(1, 1)).sum() + modules["b"](torch.ones(1, 1)).sum()
        self.assertTrue(independent_optimizer_step(loss, modules, optimizers, scaler, False, 1.))
        # A shared/global norm would nearly eliminate b's update.
        self.assertAlmostEqual(float(modules["a"].weight), -1., places=4)
        self.assertAlmostEqual(float(modules["b"].weight), -1., places=4)

    def test_refiner_backward_updates_only_refiners(self):
        system = RefinementSystem(self.cfg)
        modules = configure_stage(system, "refiner")
        frozen = {name: value.clone() for name, value in system.verifiers.state_dict().items()}
        optimizers = {mode: torch.optim.AdamW(module.parameters(), lr=.001) for mode, module in modules.items()}
        patches = self.patches()
        loss = sum(refinement_loss(system.refine(patches, mode), patches["coarse"], patches["valid"], self.cfg)
                   for mode in ("plain", "prior"))
        self.assertTrue(torch.isfinite(loss).item())
        independent_optimizer_step(loss, modules, optimizers, torch.amp.GradScaler("cuda", enabled=False), False, 5.)
        self.assertTrue(all(parameter.grad is None for parameter in system.verifiers.parameters()))
        self.assertTrue(all(torch.equal(value, system.verifiers.state_dict()[name]) for name, value in frozen.items()))

    def test_all_ignore_quality_control_receives_no_weight_decay(self):
        system = RefinementSystem(self.cfg)
        modules = configure_stage(system, "quality")
        unchanged = {name: value.clone() for name, value in modules["coarse"].state_dict().items()}
        optimizers = {mode: torch.optim.AdamW(module.parameters(), lr=.01, weight_decay=.1)
                      for mode, module in modules.items()}
        patches = self.patches()
        loss = quality_loss(system.verify(patches, patches["coarse"], "coarse"), torch.tensor([-1., -1.]))
        loss += quality_loss(system.verify(patches, patches["coarse"], "refined"), torch.tensor([1., 0.]))
        independent_optimizer_step(loss, modules, optimizers, torch.amp.GradScaler("cuda", enabled=False),
                                   False, 5., active=("refined",))
        self.assertTrue(all(torch.equal(value, modules["coarse"].state_dict()[name]) for name, value in unchanged.items()))
        self.assertTrue(all(parameter.grad is None for parameter in system.refiners.parameters()))

    def _save_heads(self, directory, base_path, system):
        digest, source = sha256_file(base_path), source_fingerprint()
        metadata = {"base_sha256": digest, "source": source, "data_fingerprints": self.data, "refiner_hashes": {}}
        refs = {}
        for mode in ("plain", "prior"):
            path = directory/f"refiner_{mode}_best.pt"
            head = {"schema": REFINER_HEAD_SCHEMA, "mode": mode, "config": self.cfg,
                    "base_config": self.base_cfg, "metadata": metadata, "epoch": 1,
                    "base_sha256": digest, "selection_metric": "mask_AP50_95", "best_metric": .4,
                    "module_state": system.refiners[mode].state_dict()}
            atomic_save(head, path)
            refs[mode] = sha256_file(path)
        for mode in ("coarse", "refined"):
            atomic_save({"schema": QUALITY_HEAD_SCHEMA, "mode": mode, "config": self.cfg,
                         "base_config": self.base_cfg, "metadata": {**metadata, "refiner_hashes": refs},
                         "epoch": 1, "base_sha256": digest, "selection_metric": "mask_AP50", "best_metric": .6,
                         "module_state": system.verifiers[mode].state_dict()}, directory/f"quality_{mode}_best.pt")

    def test_strict_experiment_load_and_changed_linked_refiner_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            base_path = directory/"base.pt"
            base_path.write_bytes(b"stand-in-for-tested-V2-base-checkpoint")
            system = RefinementSystem(self.cfg)
            self._save_heads(directory, base_path, system)
            with patch("cyststar_v3.engine._load_base", return_value=(nn.Linear(1, 1), self.base_cfg, self.base_metadata)):
                _, loaded, _, cfg, metadata = load_experiment(base_path, directory)
                self.assertFalse(loaded.training)
                self.assertEqual(set(metadata["quality"]), {"coarse", "refined"})
                self.assertEqual(len(metadata["checkpoint_hashes"]), 5)
                self.assertTrue(torch.equal(loaded.refiners["prior"].mask.weight, system.refiners["prior"].mask.weight))
                # An altered linked refiner may have the same shapes yet must not
                # be paired with quality labels/training from the old geometry.
                path = directory/"refiner_prior_best.pt"
                head = torch.load(path, weights_only=True)
                head["epoch"] = 2
                atomic_save(head, path)
                with self.assertRaisesRegex(ValueError, "refiner SHA256 mismatch"):
                    load_experiment(base_path, directory)

    def test_missing_refiner_state_key_rejected_strictly(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, system = Path(temporary), RefinementSystem(self.cfg)
            base_path = directory/"base.pt"
            base_path.write_bytes(b"base")
            self._save_heads(directory, base_path, system)
            path = directory/"refiner_plain_best.pt"
            head = torch.load(path, weights_only=True)
            del head["module_state"]["mask.weight"]
            atomic_save(head, path)
            with patch("cyststar_v3.engine._load_base", return_value=(nn.Linear(1, 1), self.base_cfg, self.base_metadata)):
                with self.assertRaises(RuntimeError):
                    load_experiment(base_path, directory, require_quality=False)

    def test_resume_cache_source_budget_and_config_guards(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"base.pt"
            path.write_bytes(b"base")
            metadata = _metadata(self.cfg, _Dataset(), _Dataset(), _Cache(), self.base_metadata,
                                 path, "refiner", torch.device("cpu"))
            previous = {"config": self.cfg, "base_config": self.base_cfg, "metadata": metadata, "epoch": 1,
                        **{key: {} for key in ("optimizers_state", "schedulers_state", "scaler_state", "rng_state",
                                               "history", "modules_state", "best_metrics", "best_epochs", "best_head_hashes")}}
            validate_resume(previous, self.cfg, self.base_cfg, metadata)
            for key in ("source", "cache_fingerprint", "base_sha256", "schedule"):
                changed = copy.deepcopy(metadata)
                changed[key] = "different"
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                    validate_resume(previous, self.cfg, self.base_cfg, changed)
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                validate_resume(previous, {**self.cfg, "lr": .01}, self.base_cfg, metadata)

    def test_model_geometry_cannot_change_when_loading_refiners(self):
        with self.assertRaisesRegex(ValueError, "architecture"):
            _refiner_config_compatible(self.cfg, {**self.cfg, "refiner_width": 16})
        with self.assertRaisesRegex(ValueError, "geometry"):
            _refiner_config_compatible(self.cfg, {**self.cfg, "patch_size": 64})
        self.assertTrue(_same_control_config(self.cfg, {**self.cfg, "refiner_resume_path": "/moved/last.pt"}))
        self.assertFalse(_same_control_config(self.cfg, {**self.cfg, "quality_epochs": 99}))

    def test_global_single_class_quality_cache_is_rejected(self):
        counts = {mode: {"positive": 4, "negative": 7, "ignored": 2} for mode in ("coarse", "refined")}
        self.assertEqual(validate_quality_class_counts({"label_counts": counts}), counts)
        counts["refined"]["positive"] = 0
        with self.assertRaisesRegex(ValueError, "both positive and negative"):
            validate_quality_class_counts({"label_counts": counts})


if __name__ == "__main__":
    unittest.main()
