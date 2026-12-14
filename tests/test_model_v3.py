"""Real PyTorch preflight for local RGB refinement and score controls.

These tests require PyTorch. CUDA checks explicitly skip on a CPU runtime;
absence of PyTorch is not reported as a successful model execution.
"""
import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from cyststar_v3.config import resolve_config
from cyststar_v3.losses import refinement_loss, quality_loss
from cyststar_v3.model import RefinementSystem


def make_patches(count=2, size=32, device="cpu"):
    rgb = torch.rand(count, 3, size, size, device=device)
    coarse = torch.zeros(count, 1, size, size, device=device)
    coarse[:, :, size // 4:3 * size // 4, size // 4:3 * size // 4] = 1.
    axis = torch.arange(size, device=device).float() + .5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    center = torch.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / 18.)
    return {"rgb": rgb, "coarse": coarse,
            "center": center[None, None].expand(count, 1, size, size).clone(),
            "valid": torch.ones(count, 1, size, size, device=device)}


class LocalModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        self.cfg = resolve_config({"patch_size": 32, "refiner_width": 8, "device": "cpu"})
        self.system = RefinementSystem(self.cfg)

    def assert_finite_nonzero_gradients(self, module):
        gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
        self.assertTrue(gradients, "The exercised head has no parameter gradients")
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
        self.assertTrue(any(bool((gradient != 0).any()) for gradient in gradients))

    def test_registered_module_names_do_not_shadow_class_methods(self):
        # nn.Module.half is a dtype conversion METHOD. Registering a child named
        # 'half' makes self.half(x) call that method instead of the child network.
        for module in self.system.modules():
            for name in module._modules:
                self.assertFalse(callable(getattr(type(module), name, None)),
                                 f"{type(module).__name__}.{name} shadows a class method")

    def test_real_refiner_and_verifier_forward_backward(self):
        patches = make_patches()
        loss = torch.zeros(())
        for mode in ("plain", "prior"):
            logits = self.system.refine(patches, mode)
            self.assertEqual(tuple(logits.shape), (2, 1, 32, 32))
            self.assertTrue(bool(torch.isfinite(logits).all()))
            loss = loss + refinement_loss(logits, patches["coarse"], patches["valid"], self.cfg)
        for mode in ("coarse", "refined"):
            logits = self.system.verify(patches, patches["coarse"], mode)
            self.assertEqual(tuple(logits.shape), (2,))
            loss = loss + quality_loss(logits, torch.tensor([0., 1.]))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        for module in (*self.system.refiners.values(), *self.system.verifiers.values()):
            self.assert_finite_nonzero_gradients(module)

    def test_controls_have_equal_initial_values_and_independent_storage(self):
        for group, first, second in ((self.system.refiners, "plain", "prior"),
                                     (self.system.verifiers, "coarse", "refined")):
            left, right = group[first].state_dict(), group[second].state_dict()
            self.assertEqual(set(left), set(right))
            self.assertEqual(sum(p.numel() for p in group[first].parameters()),
                             sum(p.numel() for p in group[second].parameters()))
            for name in left:
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
                self.assertNotEqual(left[name].data_ptr(), right[name].data_ptr(),
                                    "Controls unexpectedly share parameter storage")

    def test_plain_control_does_not_read_coarse_mask(self):
        patches = make_patches()
        zeros = {**patches, "coarse": torch.zeros_like(patches["coarse"])}
        ones = {**patches, "coarse": torch.ones_like(patches["coarse"])}
        self.system.eval()
        with torch.no_grad():
            plain_zero = self.system.refine(zeros, "plain")
            plain_one = self.system.refine(ones, "plain")
            prior_zero = self.system.refine(zeros, "prior")
            prior_one = self.system.refine(ones, "prior")
        torch.testing.assert_close(plain_zero, plain_one, rtol=0, atol=0)
        torch.testing.assert_close(plain_zero, prior_zero, rtol=0, atol=0)
        self.assertGreater(float((prior_zero - prior_one).abs().max()), 1e-6)

    def test_quality_update_cannot_mutate_frozen_refiners_or_other_control(self):
        self.system.requires_grad_(False).eval()
        self.system.verifiers["coarse"].requires_grad_(True).train()
        before = copy.deepcopy(self.system.state_dict())
        optimizer = torch.optim.SGD(self.system.verifiers["coarse"].parameters(), lr=.1)
        patches = make_patches()
        logits = self.system.verify(patches, patches["coarse"], "coarse")
        quality_loss(logits, torch.tensor([0., 1.])).backward()
        self.assert_finite_nonzero_gradients(self.system.verifiers["coarse"])
        self.assertTrue(all(p.grad is None for p in self.system.refiners.parameters()))
        self.assertTrue(all(p.grad is None for p in self.system.verifiers["refined"].parameters()))
        optimizer.step()
        changed = []
        for name, value in self.system.state_dict().items():
            if name.startswith("verifiers.coarse."):
                changed.append(not torch.equal(value, before[name]))
            else:
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertTrue(any(changed))

    def test_invalid_pixels_have_zero_mask_loss_gradient(self):
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        target = make_patches()["coarse"]
        valid = torch.zeros_like(target)
        valid[0, :, 3:29, 4:28] = 1.
        loss = refinement_loss(logits, target, valid, self.cfg)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(bool((logits.grad[valid == 0] == 0).all()))
        self.assertTrue(bool((logits.grad[valid == 1] != 0).any()))
        empty_valid = torch.zeros_like(valid)
        all_invalid = torch.randn_like(target, requires_grad=True)
        empty_loss = refinement_loss(all_invalid, target, empty_valid, self.cfg)
        self.assertEqual(float(empty_loss), 0.)
        empty_loss.backward()
        self.assertTrue(bool((all_invalid.grad == 0).all()))

    def test_quality_ignores_ambiguous_labels_and_balances_classes(self):
        logits = torch.tensor([3., -2., 1., .5, -4.], requires_grad=True)
        labels = torch.tensor([-1., 0., 1., 1., -1.])
        expected = .5 * (F.binary_cross_entropy_with_logits(logits[1:2], labels[1:2])
                         + F.binary_cross_entropy_with_logits(logits[2:4], labels[2:4]))
        loss = quality_loss(logits, labels)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(float(logits.grad[0]), 0.)
        self.assertEqual(float(logits.grad[-1]), 0.)
        self.assertTrue(bool((logits.grad[1:4] != 0).all()))
        ignored_logits = torch.randn(3, requires_grad=True)
        ignored_loss = quality_loss(ignored_logits, torch.full((3,), -1.))
        self.assertEqual(float(ignored_loss), 0.)
        ignored_loss.backward()
        self.assertTrue(bool((ignored_logits.grad == 0).all()))

    def test_empty_batches_remain_graph_connected(self):
        patches = make_patches(count=0)
        loss = torch.zeros(())
        for mode in ("plain", "prior"):
            logits = self.system.refine(patches, mode)
            self.assertEqual(tuple(logits.shape), (0, 1, 32, 32))
            loss = loss + refinement_loss(logits, patches["coarse"], patches["valid"], self.cfg)
        for mode in ("coarse", "refined"):
            logits = self.system.verify(patches, patches["coarse"], mode)
            self.assertEqual(tuple(logits.shape), (0,))
            loss = loss + quality_loss(logits, torch.empty(0))
        self.assertEqual(float(loss), 0.)
        loss.backward()
        for parameter in self.system.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool((parameter.grad == 0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable; AMP test not executed")
    def test_cuda_amp_forward_backward_is_finite(self):
        system = self.system.cuda()
        patches = make_patches(device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            mask_logits = system.refine(patches, "prior")
            score_logits = system.verify(patches, patches["coarse"], "refined")
            loss = refinement_loss(mask_logits, patches["coarse"], patches["valid"], self.cfg)
            loss = loss + quality_loss(score_logits, torch.tensor([0., 1.], device="cuda"))
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assert_finite_nonzero_gradients(system.refiners["prior"])
        self.assert_finite_nonzero_gradients(system.verifiers["refined"])


if __name__ == "__main__":
    unittest.main()
