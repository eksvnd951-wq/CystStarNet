"""CystStarNet on 2-class CCN data: merged view (A), per-class targets/loss/candidates and training loop (B),
exact equality with the frozen V2/V3 code in the one-class case, and the whole-photo evaluation of every row."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cyststar_v4 import ccn_star as cs
from cyststar_v4 import tiling as tl
from tests_v4.synthetic import (TINY_BASE_CFG, TINY_V3_CFG, TinyEncoder, session_names, tiny_model,
                                write_two_class_dataset)

REAL_MC = cs.CystStarNetMC


def tiny_mc(cfg, pretrained=False, n_classes=2):
    return REAL_MC(cfg, pretrained=False, backbone=TinyEncoder(), n_classes=n_classes)


def two_class_data(root, size=128):
    names = {'train': session_names(sessions=2, per_session=3), 'valid': ['20260821_100000.png', '20260821_100030.png'],
             'test': ['20260822_100000.png']}
    return write_two_class_dataset(Path(root), names, size=size, seed=4)


def disk(size, cx, cy, r):
    yy, xx = np.mgrid[:size, :size]
    return ((xx + .5 - cx) ** 2 + (yy + .5 - cy) ** 2 <= r ** 2).astype(np.uint8)


class MergedAndDatasetTests(unittest.TestCase):
    def test_merged_view_keeps_polygons_and_loads_in_the_frozen_reader(self):
        from cyststar_v2.data import CystDataset
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            manifest = cs.make_merged_dataset(full, Path(tmp) / 'merged')
            for split in ('train', 'valid', 'test'):
                for label in (full / split / 'labels').glob('*.txt'):
                    source = label.read_text(encoding='utf-8').split('\n')
                    merged = (Path(tmp) / 'merged' / split / 'labels' / label.name).read_text(encoding='utf-8').split('\n')
                    self.assertEqual([r.split()[1:] for r in source if r], [r.split()[1:] for r in merged if r])
                    self.assertEqual({r.split()[0] for r in merged if r}, {'0'})
                ds = CystDataset(Path(tmp) / 'merged', split)
                self.assertEqual(len(ds), manifest['counts'][split]['images'])
            counts = manifest['counts']['train']['objects_by_source_class']
            self.assertTrue(counts['CCN'] > 0 and counts['FEMALE-CCN'] > 0)
            with self.assertRaises(FileExistsError):
                cs.make_merged_dataset(full, Path(tmp) / 'merged')

    def test_classes_survive_crop_and_augmentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            plain = cs.MultiClassCystDataset(full, 'train')
            self.assertEqual(sum(len(plain.classes(i)) for i in range(len(plain))),
                             sum(len(p) for p in plain._polygons))
            for cfg in ({'crop_size': 80}, {'crop_size': 80, **cs.B2_TRAINING}):
                ds = cs.MultiClassCystDataset(full, 'train', training=True, cfg=cfg)
                checked = 0
                for seed in range(8):
                    np.random.seed(seed)
                    import random
                    random.seed(seed)
                    for index in range(len(ds)):
                        image, target = ds[index]
                        rgb = image.numpy().transpose(1, 2, 0)
                        for mask, label in zip(target['masks'].numpy().astype(bool), target['labels'].tolist()):
                            r, g, b = rgb[mask].mean(0)
                            # cysts are orange-brown (r >> b), females white (b close to r)
                            self.assertEqual(label, 1 if r - b > .25 else 2, (cfg, seed, index))
                            checked += 1
                self.assertGreater(checked, 40)

    def test_b2_options_off_reproduce_the_v2_crop(self):
        import random
        from cyststar_v2.data import _augment, _safe_crop
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            cfg = {'crop_size': 80}
            ds = cs.MultiClassCystDataset(full, 'train', training=True, cfg=cfg)
            self.assertFalse(ds.b2_crop)
            for index in range(len(ds)):
                random.seed(index)
                image, target = ds[index]
                random.seed(index)
                rgb, masks = ds.read_raw(index)
                coded = masks * (ds.classes(index) + 1).astype(np.uint8)[:, None, None]
                rgb, coded = _augment(*_safe_crop(rgb, coded, cfg), cfg)
                expected = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255.)
                self.assertTrue(torch.equal(image, expected))
                self.assertEqual(target['labels'].tolist(),
                                 (coded.reshape(len(coded), -1).max(1).astype(np.int64)).tolist())
            # crops_per_image: k independent crops of every photo per epoch, training only
            many = cs.MultiClassCystDataset(full, 'train', training=True, cfg={**cfg, 'crops_per_image': 3})
            n = len(many.records)
            self.assertEqual(len(many), 3 * n)
            self.assertEqual(many[1][1]['image_id'].item(), many[1 + n][1]['image_id'].item())
            self.assertEqual(len(cs.MultiClassCystDataset(full, 'valid', cfg={**cfg, 'crops_per_image': 3})), 2)
            with self.assertRaises(ValueError):
                cs.MultiClassCystDataset(full, 'train', training=True, cfg={**cfg, 'scale_range': [1.2, .8]})

    def test_balanced_crop_centres_the_rare_class_and_scale_resizes(self):
        import random
        size, radius = 400, 5
        coded = np.zeros((10, size, size), np.uint8)
        for k in range(10):                    # one cyst (code 1) and nine females (code 2) in a row, 40 px apart
            coded[k] = disk(size, 20 + 40 * k, 200, radius) * (1 if k == 0 else 2)
        rgb = np.zeros((size, size, 3), np.uint8)
        base = {'crop_size': 40, 'positive_crop_prob': 1.}

        def cyst_share(cfg, draws=400):
            random.seed(0)
            return np.mean([(cs.balanced_scaled_crop(rgb, coded, cfg)[1] == 1).any() for _ in range(draws)])

        self.assertLess(cyst_share(base), .2)
        self.assertGreater(cyst_share({**base, 'crop_class_balance': True}), .4)
        full_area = coded[1].astype(bool).sum()
        random.seed(1)
        image, cut = cs.balanced_scaled_crop(rgb, coded, {**base, 'scale_range': [.5, .5]})    # 80 px window -> 40
        self.assertEqual(image.shape[:2], (40, 40))
        self.assertTrue(len(cut) and all(m.astype(bool).sum() < .4 * full_area for m in cut))
        image, cut = cs.balanced_scaled_crop(rgb, coded, {**base, 'scale_range': [2., 2.]})    # 20 px window -> 40
        self.assertEqual(image.shape[:2], (40, 40))
        self.assertTrue(len(cut) and max(m.astype(bool).sum() for m in cut) > 1.5 * full_area)
        self.assertTrue(set(np.unique(cut).tolist()) <= {0, 1, 2} and all(m.any() for m in cut))


class TargetsAndLossTests(unittest.TestCase):
    cfg = {'stride': 4, 'n_rays': 32, 'max_ray_pixels': 512.}

    def masks(self):
        return np.stack([disk(64, 20, 20, 8), disk(64, 44, 30, 9), disk(64, 21, 22, 4), disk(64, 40, 50, 6)])

    def test_one_class_targets_equal_v2(self):
        from cyststar_v2.targets import _build_numpy_targets
        masks = self.masks()
        targets = [{'masks': torch.from_numpy(masks), 'labels': torch.ones(4, dtype=torch.int64)}]
        ours = cs.build_numpy_targets_mc(targets, [(64, 64)], (16, 16), self.cfg, 1)
        v2 = _build_numpy_targets(targets, [(64, 64)], (16, 16), self.cfg)
        for key in ('heatmap', 'valid', 'foreground', 'indices', 'offsets', 'rays'):
            self.assertTrue(np.array_equal(ours[key], v2[key]), key)
        self.assertEqual(ours['diagnostics'], v2['diagnostics'])

    def test_two_class_targets_split_peaks_by_class(self):
        from cyststar_v2.targets import _build_numpy_targets
        masks = self.masks()
        labels = torch.tensor([1, 2, 2, 1])
        ours = cs.build_numpy_targets_mc([{'masks': torch.from_numpy(masks), 'labels': labels}], [(64, 64)], (16, 16),
                                         self.cfg, 2)
        agnostic = _build_numpy_targets([{'masks': torch.from_numpy(masks)}], [(64, 64)], (16, 16), self.cfg)
        self.assertTrue(np.array_equal(ours['heatmap'].max(1, keepdims=True), agnostic['heatmap']))
        for key in ('valid', 'foreground', 'indices', 'offsets', 'rays'):
            self.assertTrue(np.array_equal(ours[key], agnostic[key]), key)
        for channel, members in ((0, (0, 3)), (1, (1, 2))):
            peaks = set(map(tuple, np.argwhere(ours['heatmap'][0, channel] == 1)))
            alone = cs.build_numpy_targets_mc([{'masks': torch.from_numpy(masks[list(members)])}], [(64, 64)], (16, 16),
                                              self.cfg, 1)
            self.assertEqual(peaks, set(map(tuple, np.argwhere(alone['heatmap'][0, 0] == 1))))
        with self.assertRaises(ValueError):
            cs.build_numpy_targets_mc([{'masks': torch.from_numpy(masks), 'labels': torch.tensor([1, 3, 1, 1])}],
                                      [(64, 64)], (16, 16), self.cfg, 2)

    def test_one_class_loss_equals_v2_and_two_classes_train(self):
        from cyststar_v2.losses import detection_loss
        from cyststar_v2.targets import build_targets
        torch.manual_seed(0)
        masks = torch.from_numpy(self.masks())
        outputs = {'heatmap_logits': torch.randn(1, 1, 16, 16), 'foreground_logits': torch.randn(1, 1, 16, 16),
                   'offset': torch.rand(1, 2, 16, 16) - .5, 'rays': torch.rand(1, 32, 16, 16) * 10}
        targets = build_targets([{'masks': masks}], [(64, 64)], (16, 16), self.cfg, 'cpu')
        ours, v2 = cs.detection_loss_mc(outputs, targets, self.cfg), detection_loss(outputs, targets, self.cfg)
        for key in v2:
            self.assertTrue(torch.allclose(ours[key], v2[key]), key)
        logits = torch.randn(1, 2, 16, 16, requires_grad=True)
        two = cs.build_targets_mc([{'masks': masks, 'labels': torch.tensor([1, 2, 2, 1])}], [(64, 64)], (16, 16),
                                  self.cfg, 'cpu', 2)
        loss = cs.detection_loss_mc({**outputs, 'heatmap_logits': logits}, two, self.cfg)['loss']
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0)


class AttentionGateTests(unittest.TestCase):
    def setUp(self):
        from cyststar_v2.config import resolve_config
        self.cfg = resolve_config(TINY_BASE_CFG)
        self.batch = torch.rand(2, 3, 64, 96, generator=torch.Generator().manual_seed(3))

    def models(self):
        """Arm B and arm BAG built from the same seed."""
        torch.manual_seed(11)
        plain = REAL_MC(self.cfg, pretrained=False, backbone=TinyEncoder(), n_classes=2).eval()
        torch.manual_seed(11)
        gated = REAL_MC({**self.cfg, **cs.AG_TRAINING}, pretrained=False, backbone=TinyEncoder(), n_classes=2).eval()
        return plain, gated

    def test_gate_is_the_additive_formula_and_starts_open(self):
        torch.manual_seed(0)
        gate = cs.AttentionGate(6, 10)
        x, g = torch.rand(2, 6, 8, 12), torch.rand(2, 10, 4, 6)
        out, alpha = gate(x, g)
        self.assertEqual(alpha.shape, (2, 1, 8, 12))
        self.assertTrue(torch.allclose(alpha, torch.full_like(alpha, torch.sigmoid(torch.tensor(2.)).item())))
        self.assertTrue(torch.allclose(out, x * alpha))
        torch.nn.init.normal_(gate.psi.weight)
        with torch.no_grad():
            out, alpha = gate(x, g)
            up = torch.nn.functional.interpolate(gate.wg(g), size=(8, 12), mode='bilinear', align_corners=False)
            expected = torch.sigmoid(gate.psi(torch.relu(gate.wx(x) + up)))
        self.assertTrue(torch.allclose(alpha, expected, atol=1e-6))
        self.assertTrue(0 < float(alpha.min()) and float(alpha.max()) < 1 and float(alpha.std()) > 1e-3)
        self.assertTrue(torch.allclose(out, x * expected, atol=1e-6))

    def test_arm_b_has_no_gates_and_keeps_its_weights(self):
        plain, gated = self.models()
        self.assertIsNone(plain.gates)
        self.assertFalse(any(name.startswith('gates.') for name in plain.state_dict()))
        self.assertEqual(len(gated.gates), 3)                      # four branches: every branch but the coarsest
        shared = plain.state_dict()
        for name, value in gated.state_dict().items():             # same seed: the layers of B start identical
            if not name.startswith('gates.'):
                self.assertTrue(torch.equal(value, shared[name]), name)
        extra = sum(p.numel() for p in gated.gates.parameters())
        self.assertEqual(sum(p.numel() for p in gated.parameters()) - sum(p.numel() for p in plain.parameters()), extra)
        widths = plain.backbone.feature_info.channels()            # Wx (no bias), Wg, psi, with x channels inside
        self.assertEqual(extra, sum(x * x + (g * x + x) + (x + 1) for x, g in zip(widths[:-1], widths[1:])))

    def test_open_gates_give_the_ungated_forward(self):
        plain, gated = self.models()
        for gate in gated.gates:
            torch.nn.init.constant_(gate.psi.bias, 40.)             # sigmoid(40) is 1 in float32
        with torch.no_grad():
            a, b = plain(self.batch), gated(self.batch)
        self.assertEqual(set(a), set(b))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_gates_change_the_output_and_receive_gradients(self):
        plain, gated = self.models()
        with torch.no_grad():
            a, b = plain(self.batch), gated(self.batch)
        self.assertFalse(torch.allclose(a['heatmap_logits'], b['heatmap_logits']))
        maps = gated.attention_maps(self.batch)
        self.assertEqual([tuple(m.shape) for m in maps], [(2, 1, 32, 48), (2, 1, 16, 24), (2, 1, 8, 12)])
        gated.train()
        gated(self.batch)['heatmap_logits'].sum().backward()
        for gate in gated.gates:                                   # psi starts at zero: its own gradient comes first
            self.assertGreater(float(gate.psi.weight.grad.abs().sum()), 0)
        optimizer = torch.optim.SGD(gated.gates.parameters(), lr=.1)
        optimizer.step()
        optimizer.zero_grad()
        gated(self.batch)['heatmap_logits'].sum().backward()
        for gate in gated.gates:
            self.assertGreater(float(gate.wx.weight.grad.abs().sum()), 0)
            self.assertGreater(float(gate.wg.weight.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            gated(torch.rand(3, 64, 96))


class CandidateTests(unittest.TestCase):
    def setUp(self):
        from cyststar_v2.config import resolve_config
        torch.manual_seed(0)
        self.cfg = resolve_config({**TINY_BASE_CFG, 'tile_size': 64, 'tile_overlap': .25, 'candidate_max_dets': 60})
        rng = np.random.default_rng(0)
        self.rgb = rng.integers(0, 255, (150, 200, 3), dtype=np.uint8)

    def test_full_mode_reproduces_v3_collect_candidates(self):
        from cyststar_v2.model import CystStarNetV2
        from cyststar_v3.predict import collect_candidates
        model = CystStarNetV2(self.cfg, pretrained=False, backbone=TinyEncoder()).eval()
        ours = cs.collect_candidates_any(model, self.rgb, self.cfg, image_id=7, inference_mode='full')
        v3 = collect_candidates(model, self.rgb, self.cfg, image_id=7)
        self.assertGreater(len(v3), 10)
        self.assertEqual(ours, v3)

    def test_crop_rle_equals_the_full_canvas_encoding(self):
        from cyststar_v2.geometry import _polygon_crop, polygon_mask
        from cyststar_v3.predict import encode_rle
        rng = np.random.default_rng(5)
        cases = [(np.ones((4, 6), np.uint8), (0, 0, 6, 4), (4, 6)),            # whole image
                 (np.ones((1, 1), np.uint8), (0, 0, 1, 1), (4, 6)),            # first pixel in COCO order
                 (np.ones((1, 1), np.uint8), (5, 3, 6, 4), (4, 6)),            # last pixel
                 (np.zeros((0, 0), np.uint8), (2, 2, 2, 2), (4, 6)),           # empty crop
                 (np.zeros((2, 3), np.uint8), (1, 1, 4, 3), (4, 6))]           # nothing set
        for _ in range(300):
            h, w = (int(v) for v in rng.integers(1, 40, 2))
            x0, y0 = int(rng.integers(0, w + 1)), int(rng.integers(0, h + 1))
            x1, y1 = int(rng.integers(x0, w + 1)), int(rng.integers(y0, h + 1))
            crop = (rng.random((y1 - y0, x1 - x0)) < rng.choice([0., .1, .5, .9, 1.])).astype(np.uint8)
            cases.append((crop * int(rng.integers(1, 4)), (x0, y0, x1, y1), (h, w)))
        for crop, box, shape in cases:
            canvas = np.zeros(shape, np.uint8)
            canvas[box[1]:box[3], box[0]:box[2]] = crop
            self.assertEqual(cs.crop_rle(crop, box, shape), encode_rle(canvas), (box, shape))
        for _ in range(200):                                                   # radial polygons, some over the border
            shape = (int(rng.integers(20, 90)), int(rng.integers(20, 90)))
            center = rng.uniform(-5, max(shape) + 5, 2)
            rays = rng.uniform(.2, 25, 32)
            crop, box = _polygon_crop(center, rays, shape)
            self.assertEqual(cs.crop_rle(crop, box, shape), encode_rle(polygon_mask(center, rays, shape)))
        for crop, box in ((np.ones((2, 2), np.uint8), (0, 0, 3, 2)), (np.ones((2, 2), np.uint8), (4, 4, 6, 6))):
            with self.assertRaises(ValueError):
                cs.crop_rle(crop, box, (5, 5))

    def test_tiles_keep_owned_centres_and_classes(self):
        from cyststar_v2.predict import tile_starts, _owned_interval
        model = REAL_MC(self.cfg, pretrained=False, backbone=TinyEncoder(), n_classes=2).eval()
        tiled = cs.collect_candidates_any(model, self.rgb, self.cfg, image_id=3, inference_mode='tiled')
        self.assertTrue(tiled)
        self.assertLessEqual(len(tiled), 60)
        self.assertEqual({c['category_id'] for c in tiled} - {1, 2}, set())
        xs, ys = tile_starts(200, 64, .25), tile_starts(150, 64, .25)
        self.assertGreater(len(xs) * len(ys), 1)
        for c in tiled:
            cx, cy = c['center']
            self.assertTrue(0 <= cx < 200 and 0 <= cy < 150)
            self.assertEqual(c['segmentation']['size'], [150, 200])
        big = dict(self.cfg, tile_size=256)                      # one tile covering the image == full mode
        self.assertEqual(cs.collect_candidates_any(model, self.rgb, big, 3, 'tiled'),
                         cs.collect_candidates_any(model, self.rgb, big, 3, 'full'))

    def test_view_averaging_lines_views_up_and_keeps_the_other_heads(self):
        class Pooled(torch.nn.Module):                           # exactly equivariant under flips and quarter turns
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(3.))

            def forward(self, batch):
                grey = torch.nn.functional.avg_pool2d(batch.mean(1, keepdim=True), 4)
                return {'heatmap_logits': self.scale * torch.cat([grey - .5, .5 - grey], 1), 'rays': grey + 1}

        batch = torch.rand(1, 3, 32, 48)
        plain = Pooled()(batch)
        averaged = cs.ViewAveraged(Pooled())(batch)
        self.assertEqual(len(cs.DIHEDRAL_VIEWS), 8)
        self.assertTrue(torch.allclose(averaged['heatmap_logits'], plain['heatmap_logits'], atol=1e-5))
        self.assertTrue(torch.equal(averaged['rays'], plain['rays']))

        class Corner(Pooled):                                    # not equivariant: logit depends on the position
            def forward(self, batch):
                out = super().forward(batch)
                ramp = torch.linspace(-2, 2, out['heatmap_logits'].shape[-1])
                return {**out, 'heatmap_logits': out['heatmap_logits'] * 0 + ramp}

        flat = torch.zeros(1, 3, 32, 32)
        mirrored = cs.ViewAveraged(Corner(), views=((0, False), (0, True)))(flat)['heatmap_logits']
        ramp = torch.linspace(-2, 2, 8)
        expected = torch.logit((ramp.sigmoid() + ramp.flip(0).sigmoid()) / 2)
        self.assertTrue(torch.allclose(mirrored[0, 0, 0], expected, atol=1e-5))
        with self.assertRaises(ValueError):
            cs.ViewAveraged(Pooled(), views=((1, False),))
        with self.assertRaises(ValueError):
            cs.ViewAveraged(Pooled())(torch.rand(1, 3, 30, 48))

        model = REAL_MC(self.cfg, pretrained=False, backbone=TinyEncoder(), n_classes=2).eval()
        base = cs.collect_candidates_any(model, self.rgb, self.cfg, 3, 'full')
        self.assertEqual(cs.collect_candidates_any(cs.ViewAveraged(model, views=((0, False),)), self.rgb, self.cfg, 3,
                                                   'full'), base)
        eight = cs.collect_candidates_any(cs.ViewAveraged(model), self.rgb, self.cfg, 3, 'full')
        self.assertTrue(eight)
        self.assertTrue(all(0 <= c['score'] <= 1 and c['category_id'] in (1, 2) for c in eight))
        self.assertFalse(model.training)

    def test_class_rules(self):
        cands = [{'score': .8, 'segmentation': 'a'}, {'score': .5, 'segmentation': 'b'}]
        p = [.9, .2]
        hard = cs.assign_classes(cands, p, 'hard')
        self.assertEqual([(d['cls'], d['score']) for d in hard], [(0, .8), (1, .5)])
        self.assertEqual([d['p_cyst'] for d in hard], p)
        soft = cs.assign_classes(cands, p, 'soft')
        self.assertTrue(np.allclose([d['score'] for d in soft], [.72, .4]))
        dual = cs.assign_classes(cands, p, 'dual')
        self.assertEqual(len(dual), 4)
        self.assertTrue(np.allclose(sorted(d['score'] for d in dual), sorted([.72, .08, .1, .4])))
        with self.assertRaises(ValueError):
            cs.assign_classes(cands, p, 'other')


class TrainingAndEvaluationTests(unittest.TestCase):
    def test_fit_base_mc_trains_selects_and_resumes(self):
        from cyststar_v2.config import resolve_config
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            cfg = resolve_config({**TINY_BASE_CFG, 'crop_size': 64, 'base_epochs': 2, 'eval_every': 1, 'seed': 5,
                                  'device': 'cpu', 'out_dir': str(Path(tmp) / 'B' / 'base')})
            train = cs.MultiClassCystDataset(full, 'train', training=True, cfg=cfg)
            valid = cs.MultiClassCystDataset(full, 'valid', cfg=cfg)

            class Stop(Exception):
                pass

            def stop_after_first(message):
                if message.startswith('Base-MC epoch 1:'):
                    raise Stop

            with patch('cyststar_v4.ccn_star.CystStarNetMC', side_effect=tiny_mc):
                with self.assertRaises(Stop):
                    cs.fit_base_mc(cfg, train, valid, log=stop_after_first)
                base = Path(cfg['out_dir'])
                self.assertTrue((base / 'base_best.pt').is_file() and (base / 'base_last.pt').is_file())
                with self.assertRaises(FileExistsError):
                    cs.fit_base_mc(cfg, train, valid, log=lambda m: None)
                model, history = cs.fit_base_mc({**cfg, 'base_resume_path': str(base / 'base_last.pt')}, train, valid,
                                                log=lambda m: None)
                self.assertEqual([row['epoch'] for row in history], [1, 2])
                self.assertTrue(all(0 <= row['base_mask_AP50'] <= 1 for row in history))
                loaded, loaded_cfg, info = cs.load_mc(base / 'base_best.pt')
                self.assertEqual(info['epoch'], info['best_epoch'])
                self.assertEqual(loaded.n_classes, 2)
            self.assertTrue((base / 'base_history.csv').is_file())

    def test_fit_base_mc_with_b2_crops(self):
        from cyststar_v2.config import resolve_config
        from cyststar_v2.engine import _read
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            cfg = resolve_config({**TINY_BASE_CFG, 'crop_size': 64, 'eval_every': 1, 'seed': 5, 'device': 'cpu',
                                  **cs.B2_TRAINING, 'crops_per_image': 2, 'base_epochs': 1,
                                  'out_dir': str(Path(tmp) / 'B2' / 'base')})
            train = cs.MultiClassCystDataset(full, 'train', training=True, cfg=cfg)
            valid = cs.MultiClassCystDataset(full, 'valid', cfg=cfg)
            with patch('cyststar_v4.ccn_star.CystStarNetMC', side_effect=tiny_mc):
                _, history = cs.fit_base_mc(cfg, train, valid, log=lambda m: None)
            self.assertEqual(history[0]['training_images'], 2 * len(train.records))
            meta = _read(Path(cfg['out_dir']) / 'base_best.pt', cs.MC_SCHEMA)['metadata']
            self.assertEqual(meta['data_sizes']['train'], len(train.records))
            self.assertEqual(meta['training_crops'], {'crops_per_image': 2, 'crop_class_balance': True,
                                                      'scale_range': cs.B2_TRAINING['scale_range']})

    def test_fit_base_mc_with_attention_gates(self):
        from cyststar_v2.config import resolve_config
        from cyststar_v2.engine import _read
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            cfg = resolve_config({**TINY_BASE_CFG, 'crop_size': 64, 'eval_every': 1, 'seed': 5, 'device': 'cpu',
                                  **cs.AG_TRAINING, 'base_epochs': 2, 'out_dir': str(Path(tmp) / 'BAG' / 'base')})
            train = cs.MultiClassCystDataset(full, 'train', training=True, cfg=cfg)
            valid = cs.MultiClassCystDataset(full, 'valid', cfg=cfg)
            base = Path(cfg['out_dir'])
            with patch('cyststar_v4.ccn_star.CystStarNetMC', side_effect=tiny_mc):
                model, history = cs.fit_base_mc(cfg, train, valid, log=lambda m: None)
                self.assertEqual(len(model.gates), 3)
                moved = [float((gate.psi.weight != 0).sum()) for gate in model.gates]
                self.assertTrue(all(count > 0 for count in moved), moved)      # the gates were trained
                checkpoint = _read(base / 'base_best.pt', cs.MC_SCHEMA)
                self.assertTrue(checkpoint['config']['attention_gate'] and checkpoint['metadata']['attention_gate'])
                self.assertIn('attention gates', checkpoint['metadata']['model'])
                loaded, loaded_cfg, _ = cs.load_mc(base / 'base_best.pt')
                self.assertEqual(len(loaded.gates), 3)
                rgb = valid.read_rgb(0)
                self.assertEqual(cs.collect_candidates_any(loaded, rgb, loaded_cfg, 1),
                                 cs.collect_candidates_any(model, rgb, loaded_cfg, 1))
                averaged = cs.collect_candidates_any(cs.ViewAveraged(loaded), rgb, loaded_cfg, 1)
                self.assertTrue(all(0 <= c['score'] <= 1 for c in averaged))
                with self.assertRaisesRegex(ValueError, 'configuration mismatch'):   # a BAG run cannot resume as B
                    cs.fit_base_mc({**cfg, 'attention_gate': False, 'base_resume_path': str(base / 'base_last.pt')},
                                   train, valid, log=lambda m: None)

    def test_evaluate_split_scores_every_configuration(self):
        from cyststar_v2.data import CystDataset
        from cyststar_v3.engine import load_experiment
        from cyststar_v4 import ccn_colour as cc
        from cyststar_v4.oof import resolve_configs, train_fold_models
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            merged = Path(tmp) / 'merged'
            cs.make_merged_dataset(full, merged)
            base_cfg, v3_cfg = resolve_configs(3, 'cpu', {**TINY_BASE_CFG, 'crop_size': 64}, TINY_V3_CFG)
            with tiny_model():
                base_path = train_fold_models(CystDataset(merged, 'train', training=True, cfg=base_cfg),
                                              CystDataset(merged, 'valid', cfg=base_cfg), Path(tmp) / 'A', base_cfg, v3_cfg)
                base_a, system, cfg_a, refine_cfg, _ = load_experiment(base_path, Path(tmp) / 'A', device='cpu',
                                                                       require_quality=False)
            cfg_b = {**base_cfg, 'base_epochs': 1, 'out_dir': str(Path(tmp) / 'B' / 'base')}
            with patch('cyststar_v4.ccn_star.CystStarNetMC', side_effect=tiny_mc):
                model_b, _ = cs.fit_base_mc(cfg_b, cs.MultiClassCystDataset(full, 'train', training=True, cfg=cfg_b),
                                            cs.MultiClassCystDataset(full, 'valid', cfg=cfg_b), log=lambda m: None)
            x, y, groups, _ = cc.gt_colour_table(full, 'train')
            classifier = cc.ColourClassifier.fit(x, y)
            arms = {'A': (base_a, {**cfg_a, 'tile_size': 64}, 'merged'), 'B': (model_b, {**cfg_b, 'tile_size': 64}, 'twoclass')}
            reports, thresholds = cs.evaluate_split(arms, full, 'valid', system, refine_cfg, classifier, log=None)
            expected = {f'A_{m}_{g}_{r}' for m in ('full', 'tiled') for g in ('coarse', 'refined') for r in cs.RULES}
            expected |= {f'B_{m}_{g}' for m in ('full', 'tiled') for g in ('coarse', 'refined')}
            self.assertEqual(set(reports), expected)
            for name, report in reports.items():
                for value in (report['segm']['mAP50'], report['agnostic']['segm']['mAP50_95']):
                    self.assertTrue(0 <= value <= 1, name)
                self.assertTrue(report['count_thresholds_chosen_on_this_split'])
            again, _ = cs.evaluate_split(arms, full, 'valid', system, refine_cfg, classifier, thresholds=thresholds, log=None)
            self.assertFalse(again['B_full_coarse']['count_thresholds_chosen_on_this_split'])
            self.assertEqual(again['B_full_coarse']['segm'], reports['B_full_coarse']['segm'])
            rows = cs.summary_rows(reports)
            self.assertEqual(len(rows), len(expected))


def three_class_data(root, size=128):
    """The two-class synthetic set with a third training-only class: the first object of every train photo
    becomes class 2 (PARTICLE); valid and test keep their two classes."""
    full = two_class_data(root, size)
    (full / 'data.yaml').write_text("nc: 3\nnames: ['CCN', 'FEMALE-CCN', 'PARTICLE']\n", encoding='utf-8')
    for path in sorted((full / 'train' / 'labels').glob('*.txt')):
        lines = path.read_text(encoding='utf-8').splitlines()
        lines[0] = '2 ' + lines[0].split(' ', 1)[1]
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return full


class ParticleAndCopyPasteTests(unittest.TestCase):
    def test_pasted_instances_get_masks_and_leave_the_labelled_objects_alone(self):
        import random
        size = 96
        rgb = np.full((size, size, 3), 200, np.uint8)
        coded = np.stack([disk(size, 30, 30, 12) * 1, disk(size, 70, 64, 10) * 2]).astype(np.uint8)
        source = np.full((64, 64, 3), 40, np.uint8)
        angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        instances = [(0, np.stack([20 + 8 * np.cos(angle), 20 + 8 * np.sin(angle)], 1)),
                     (0, np.stack([44 + 6 * np.cos(angle), 40 + 9 * np.sin(angle)], 1))]
        random.seed(3)
        out_rgb, out = cs.paste_instances(rgb, coded, source, instances, {'copy_paste_max': 2, 'copy_paste_gap': 3})
        self.assertGreater(len(out), 2)
        np.testing.assert_array_equal(out[:2], coded)                      # existing labels are untouched
        self.assertTrue((rgb == 200).all())                                 # the input crop is not modified in place
        labelled = (coded > 0).any(0)
        for layer in out[2:]:
            self.assertEqual(set(np.unique(layer)) - {0}, {1})              # pasted cysts carry class + 1 = 1
            self.assertFalse((labelled & (layer > 0)).any())                # never on a labelled object
            self.assertLess(out_rgb[layer > 0].mean(), 120)                 # the dark source pixels are there
        np.testing.assert_array_equal(out_rgb[labelled], rgb[labelled])     # and the labelled objects keep their pixels
        self.assertFalse(((out[2:] > 0).sum(0) > 1).any())                  # pasted instances do not overlap each other
        crowded = np.ones((1, size, size), np.uint8)                        # no free place: nothing is pasted
        same_rgb, same = cs.paste_instances(rgb, crowded, source, instances, {'copy_paste_max': 2})
        self.assertEqual(len(same), 1)
        np.testing.assert_array_equal(same_rgb, rgb)

    def test_dataset_pastes_cysts_only_when_asked_and_only_in_training(self):
        import random
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            base = {'crop_size': 128, 'augment': False}
            plain = cs.MultiClassCystDataset(full, 'train', training=True, cfg=base)
            pasted = cs.MultiClassCystDataset(full, 'train', training=True,
                                              cfg={**base, **cs.COPY_PASTE_TRAINING, 'copy_paste_prob': 1.})
            self.assertEqual(cs.MultiClassCystDataset(full, 'valid', cfg={**base, 'copy_paste_prob': 1.}).copy_paste, 0.)
            more = 0
            for index in range(len(plain)):
                random.seed(index)
                _, a = plain[index]
                random.seed(index)
                image, b = pasted[index]
                extra = b['labels'].tolist()[len(a['labels']):]
                self.assertEqual(b['labels'].tolist()[:len(a['labels'])], a['labels'].tolist())
                self.assertTrue(all(label == 1 for label in extra))         # only cysts (class 0, label 1) are pasted
                self.assertEqual(len(b['masks']), len(b['labels']))
                self.assertEqual(tuple(image.shape[-2:]), tuple(b['masks'].shape[-2:]))
                more += len(extra)
            self.assertGreater(more, 0)
            with self.assertRaises(ValueError):
                cs.MultiClassCystDataset(full, 'train', training=True, cfg={**base, 'copy_paste_prob': 1.5})

    def test_copy_paste_off_draws_no_random_numbers(self):
        import random
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            ds = cs.MultiClassCystDataset(full, 'train', training=True, cfg={'crop_size': 80})
            off = cs.MultiClassCystDataset(full, 'train', training=True, cfg={'crop_size': 80, 'copy_paste_prob': 0.})
            random.seed(11)
            image_a, target_a = ds[0]
            state = random.getstate()
            random.seed(11)
            image_b, target_b = off[0]
            self.assertEqual(random.getstate(), state)
            torch.testing.assert_close(image_a, image_b)
            self.assertEqual(target_a['labels'].tolist(), target_b['labels'].tolist())

    def test_label_variant_swaps_the_train_labels_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            full = two_class_data(Path(tmp) / 'full')
            particle = three_class_data(Path(tmp) / 'particle')
            names = cs.CLASS_NAMES + [cs.PARTICLE_NAME]
            out = cs.make_label_variant(full, Path(tmp) / 'variant', particle / 'train' / 'labels', names)
            train = cs.MultiClassCystDataset(out, 'train', class_names=names)
            self.assertEqual(train.file_names, cs.MultiClassCystDataset(full, 'train').file_names)
            self.assertIn(2, {c for k in range(len(train.records)) for c in train.classes(k).tolist()})
            for label in sorted((full / 'valid' / 'labels').glob('*.txt')):
                self.assertEqual((out / 'valid' / 'labels' / label.name).read_text(encoding='utf-8'),
                                 label.read_text(encoding='utf-8'))
            self.assertFalse((out / 'test').exists())
            cs.make_label_variant(full, Path(tmp) / 'variant', particle / 'train' / 'labels', names)   # idempotent
            next((particle / 'train' / 'labels').glob('*.txt')).unlink()
            with self.assertRaises(ValueError):
                cs.make_label_variant(full, Path(tmp) / 'broken', particle / 'train' / 'labels', names)

    def test_extra_training_class_is_not_decoded(self):
        torch.manual_seed(0)
        cfg = dict(TINY_BASE_CFG)
        model = tiny_mc(cfg, n_classes=3).eval()
        with torch.no_grad():
            model.heatmap[-1].bias.fill_(2.)                                 # every channel fires everywhere
        rgb = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        everything = cs.collect_candidates_any(model, rgb, cfg)
        two = cs.collect_candidates_any(model, rgb, {**cfg, **cs.PARTICLE_TRAINING})
        self.assertIn(3, {c['category_id'] for c in everything})
        self.assertEqual({c['category_id'] for c in two}, {1, 2})

    def test_fit_base_mc_with_a_particle_class_selects_on_the_two_classes(self):
        from cyststar_v2.config import resolve_config
        from cyststar_v2.engine import _read
        with tempfile.TemporaryDirectory() as tmp:
            particle = three_class_data(Path(tmp) / 'particle')
            two = two_class_data(Path(tmp) / 'two')
            names = cs.CLASS_NAMES + [cs.PARTICLE_NAME]
            cfg = resolve_config({**TINY_BASE_CFG, 'crop_size': 64, 'base_epochs': 1, 'eval_every': 1, 'seed': 5,
                                  'device': 'cpu', **cs.PARTICLE_TRAINING, **cs.COPY_PASTE_TRAINING,
                                  'out_dir': str(Path(tmp) / 'BRPC' / 'base')})
            train = cs.MultiClassCystDataset(particle, 'train', training=True, cfg=cfg, class_names=names)
            valid = cs.MultiClassCystDataset(two, 'valid', cfg=cfg)
            self.assertIn(2, {c for k in range(len(train.records)) for c in train.classes(k).tolist()})
            with patch('cyststar_v4.ccn_star.CystStarNetMC', side_effect=tiny_mc):
                _, history = cs.fit_base_mc(cfg, train, valid, n_classes=3, log=lambda m: None)
                loaded, loaded_cfg, info = cs.load_mc(Path(cfg['out_dir']) / 'base_best.pt')
            self.assertEqual(loaded.n_classes, 3)
            self.assertEqual(loaded_cfg['decode_classes'], 2)
            self.assertEqual({k for k in history[0] if k.startswith('ap50_')}, {'ap50_CCN', 'ap50_FEMALE-CCN'})
            meta = _read(Path(cfg['out_dir']) / 'base_best.pt', cs.MC_SCHEMA)['metadata']
            self.assertEqual(meta['n_classes'], 3)
            self.assertEqual(meta['validation_class_names'], cs.CLASS_NAMES)
            self.assertEqual(meta['copy_paste']['copy_paste_prob'], .5)
            wrong = cs.MultiClassCystDataset(particle, 'valid', cfg=cfg, class_names=names)
            with self.assertRaises(ValueError):
                cs.validate_mc(loaded, wrong, loaded_cfg, names)


class EvaluatorTests(unittest.TestCase):
    def test_rle_detections_score_like_polygons_and_classes_merge(self):
        from pycocotools import mask as mask_utils
        square = np.array([[10, 10], [40, 10], [40, 40], [10, 40]], float)
        other = square + [60, 5]
        gt = [(0, square), (1, other)]
        rles = []
        for poly in (square, other):
            r = tl.polygon_rle(poly, 80, 120)
            r['counts'] = r['counts'].decode('ascii')
            rles.append(r)
        by_polygon = [{'id': 1, 'width': 120, 'height': 80, 'gt': gt,
                       'dets': [{'cls': 0, 'score': .9, 'polygon': square}, {'cls': 1, 'score': .8, 'polygon': other}]}]
        by_rle = [{**by_polygon[0], 'dets': [{'cls': 0, 'score': .9, 'rle': rles[0]}, {'cls': 1, 'score': .8, 'rle': rles[1]}]}]
        a, b = tl.coco_evaluate(by_polygon, ['CCN', 'FEMALE-CCN']), tl.coco_evaluate(by_rle, ['CCN', 'FEMALE-CCN'])
        self.assertEqual(a['segm'], b['segm'])
        self.assertAlmostEqual(b['segm']['mAP50_95'], 1.)
        doubled = [{**by_rle[0], 'dets': by_rle[0]['dets'] + [{'cls': 1, 'score': .3, 'rle': rles[0]}]}]
        merged = tl.merge_classes(doubled)
        self.assertEqual(len(merged[0]['dets']), 2)                 # the off-class copy of the square is dropped
        self.assertEqual({c for c, _ in merged[0]['gt']}, {0})
        self.assertAlmostEqual(tl.coco_evaluate(merged, ['object'])['segm']['mAP50_95'], 1.)
        wrong = [{**by_rle[0], 'dets': [{'cls': 0, 'score': .9, 'rle': dict(rles[0], size=[10, 10])}]}]
        with self.assertRaises(ValueError):
            tl.coco_evaluate(wrong, ['CCN', 'FEMALE-CCN'])


if __name__ == '__main__':
    unittest.main()
