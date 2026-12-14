import unittest
import torch
from torch import nn
from cyststar_v2.engine import _optimizer_step


class GradientControlTests(unittest.TestCase):
    def test_large_gradient_in_one_head_does_not_scale_other_heads(self):
        model = nn.Module()
        model.verifiers = nn.ModuleDict({name: nn.Linear(1, 1, bias=False)
                                         for name in ('roi', 'inner', 'contour')})
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        loss = (1000 * model.verifiers['roi'].weight.sum()
                + model.verifiers['inner'].weight.sum()
                + 2 * model.verifiers['contour'].weight.sum())
        self.assertTrue(_optimizer_step(loss, model, optimizer, scaler, False,
                                       {'grad_clip': 5.}, per_head=True))
        self.assertAlmostEqual(float(model.verifiers['roi'].weight.grad), 5., places=4)
        self.assertAlmostEqual(float(model.verifiers['inner'].weight.grad), 1., places=5)
        self.assertAlmostEqual(float(model.verifiers['contour'].weight.grad), 2., places=5)


if __name__ == '__main__':
    unittest.main()
