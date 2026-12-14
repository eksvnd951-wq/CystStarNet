import copy
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from cyststar_v2.config import resolve_config
from cyststar_v2.model import CystStarNetV2, pack_images, sample_tokens, sampling_points


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, stride=4, padding=1)
        self.feature_info = SimpleNamespace(channels=lambda: [8, 8])

    def forward(self, x):
        f = self.conv(x)
        return [f, torch.nn.functional.avg_pool2d(f, 2)]


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        self.cfg = resolve_config({'feature_channels': 16, 'verifier_hidden': 8})
        self.model = CystStarNetV2(self.cfg, pretrained=False, backbone=TinyBackbone())

    def proposals(self):
        return {'center': torch.tensor([[30., 30.], [45., 20.]]),
                'rays': torch.full((2, 32), 10.), 'scores': torch.tensor([.8, .7]),
                'batch_indices': torch.tensor([0, 1]), 'image_sizes': torch.tensor([[64, 96], [40, 60]])}

    def test_geometry_heads_and_backward(self):
        batch, sizes = pack_images([torch.rand(3, 64, 96), torch.rand(3, 40, 60)])
        self.assertEqual(batch.shape, (2, 3, 64, 96))
        out = self.model(batch)
        self.assertEqual(out['rays'].shape, (2, 32, 16, 24))
        self.assertTrue((out['rays'] > 0).all())
        self.assertTrue((out['offset'].abs() <= .5).all())
        logits = self.model.verify(out['features'], self.proposals(), 'contour')
        logits.sum().backward()
        self.assertIsNotNone(self.model.verifiers['contour'].output[-1].weight.grad)
        self.assertIsNotNone(self.model.backbone.conv.weight.grad)

    def test_equal_parameters_identical_initialization_equal_sampling_cost(self):
        report = self.model.parameter_report()
        self.assertEqual(len(set(report['verifier_parameters'].values())), 1)
        reference = self.model.verifiers['roi'].state_dict()
        for mode in ('inner', 'contour'):
            for key, value in self.model.verifiers[mode].state_dict().items():
                torch.testing.assert_close(value, reference[key])
        for mode in ('roi', 'inner', 'contour'):
            self.assertEqual(sampling_points(self.proposals(), mode, self.cfg).shape, (2, 32, 3, 2))

    def test_true_image_boundary_excludes_padding(self):
        proposal = {'center': torch.tensor([[50., 20.]]), 'rays': torch.full((1, 32), 2.),
                    'batch_indices': torch.tensor([0]), 'image_sizes': torch.tensor([[40, 40]])}
        features = torch.ones(1, 16, 16, 24)
        tokens = sample_tokens(features, proposal, 'contour', self.cfg)
        self.assertTrue((tokens == 0).all())

    def test_grid_sampling_matches_continuous_coordinate_convention(self):
        # Feature values equal their physical x-coordinate; bilinear sampling
        # must reproduce x between centers in the valid interior.
        features = (4 * (torch.arange(24).float() + .5))[None, None, None].expand(2, 16, 16, 24).clone()
        proposals = self.proposals()
        points = sampling_points(proposals, 'contour', self.cfg)
        tokens = sample_tokens(features, proposals, 'contour', self.cfg)
        torch.testing.assert_close(tokens[..., 0], points[:, :, 0, 0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(tokens[..., 16], points[:, :, 1, 0]-points[:, :, 0, 0], atol=1e-5, rtol=1e-5)

    def test_frozen_base_only_selected_verifier_receives_gradient(self):
        for p in self.model.parameters(): p.requires_grad_(False)
        for p in self.model.verifiers['contour'].parameters(): p.requires_grad_(True)
        self.model.eval()
        with torch.no_grad(): out = self.model(torch.rand(2, 3, 64, 96))
        before = copy.deepcopy(self.model.backbone.state_dict())
        logits = self.model.verify(out['features'], self.proposals(), 'contour')
        logits.square().mean().backward()
        self.assertIsNone(self.model.backbone.conv.weight.grad)
        self.assertIsNotNone(self.model.verifiers['contour'].output[-1].weight.grad)
        for key, value in self.model.backbone.state_dict().items(): torch.testing.assert_close(value, before[key])

    def test_empty_proposals_allow_backward(self):
        p = {'center': torch.empty(0, 2), 'rays': torch.empty(0, 32),
             'batch_indices': torch.empty(0, dtype=torch.long), 'image_sizes': torch.empty(0, 2)}
        out = self.model.verify(torch.zeros(1, 16, 16, 24), p, 'contour')
        self.assertEqual(out.shape, (0,))
        out.sum().backward()
        self.assertIsNotNone(self.model.verifiers['contour'].output[-1].weight.grad)

    def test_actual_hrnet_forward_without_download(self):
        # This checks the real timm API used in Colab, not the test backbone.
        model = CystStarNetV2(self.cfg, pretrained=False).eval()
        with torch.no_grad():
            out = model(torch.rand(1, 3, 64, 96))
        self.assertEqual(out['heatmap_logits'].shape, (1, 1, 16, 24))
        self.assertTrue(torch.isfinite(out['features']).all())


if __name__ == '__main__':
    unittest.main()
