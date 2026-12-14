"""The erratum scorer (``tools/ccn_test_rescore.py``): the constant rule on one detection, and the three ways of
scoring on a made-up bundle.

Everything here is synthetic and lives in a temporary folder: no real photo, label, prediction or report is read.
The made-up bundle has a split called ``test`` only to exercise the tool's second branch (two answer keys, thresholds
under ``key``), laid out as ``tools/make_notebook_ccn_final.py`` writes ``final_test.json``.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ccn_small_object_angles as so                                 # noqa: E402
import ccn_test_rescore as rs                                        # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402

H, W = 96, 128
NAMES = ['CCN', 'FEMALE-CCN']
MODELS = rs.MAIN + rs.COARSE
YOLO = [m for m in MODELS if m.startswith('yolo')]
THRESHOLDS = {m: {'CCN': round(.4 + .02 * k, 2), 'FEMALE-CCN': .5} for k, m in enumerate(MODELS)}
EIGHT = np.ones((3, 3), np.uint8)
IN_REPORT = ('mask_mAP50', 'mask_mAP75', 'mask_mAP50_95', 'CCN_mask_AP50', 'FEMALE_mask_AP50', 'CCN_count_MAE', 'FEMALE_count_MAE')


def disc(cx, cy, r):
    y, x = np.mgrid[:H, :W]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def rle_det(mask, cls=0, score=.9, **extra):
    r = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {'cls': cls, 'score': score, **extra, 'rle': {'size': [int(v) for v in r['size']], 'counts': r['counts'].decode('ascii')}}


def decoded(d):
    return mu.decode(tl.det_rle(d, H, W)).astype(bool)


def eroded(mask):
    """One pixel off all round (8-neighbourhood), outside of the photo empty: done on the whole photo with OpenCV."""
    return cv2.erode(mask.astype(np.uint8), EIGHT, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def traced(mask):
    """The outline Ultralytics stores for a one-part mask: pixel indices from ``cv2.findContours``."""
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    assert len(contours) == 1
    return contours[0][:, 0].astype(float)


def as_corners(mask):
    """What the reports do with the outline of a one-part mask: its pixel indices rasterised as corner coordinates."""
    return mu.decode(tl.polygon_rle(traced(mask), H, W)).astype(bool)


def ngon(cx, cy, r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


class WithRuleTests(unittest.TestCase):
    def test_none_and_an_empty_mask_are_returned_as_they_are(self):
        d = rle_det(disc(40, 40, 9))
        self.assertIs(rs.with_rule(d, 'none', H, W), d)
        empty = rle_det(np.zeros((H, W), bool))
        self.assertIs(rs.with_rule(empty, 'shrink8', H, W), empty)
        self.assertIs(rs.with_rule(empty, 'rowcol', H, W), empty)

    def test_shrink8_takes_one_pixel_off_all_round_and_touches_nothing_else(self):
        mask = disc(60, 40, 12)
        d = rle_det(mask, cls=1, score=.37, p_cyst=.2)
        before = json.dumps(d, sort_keys=True)
        out = rs.with_rule(d, 'shrink8', H, W)
        self.assertTrue(np.array_equal(decoded(out), eroded(mask)))
        self.assertLess(int(decoded(out).sum()), int(mask.sum()))
        self.assertEqual((out['cls'], out['score'], out['p_cyst']), (1, .37, .2))
        self.assertEqual(set(out), {'cls', 'score', 'p_cyst', 'rle'})
        self.assertEqual([int(v) for v in out['rle']['size']], [H, W])          # a whole-photo mask again
        self.assertIsInstance(out['rle']['counts'], str)
        self.assertEqual(json.dumps(d, sort_keys=True), before)                 # the stored detection is not changed

    def test_rowcol_removes_the_last_row_and_column_as_the_reports_did_to_an_outline(self):
        mask = np.zeros((H, W), bool)
        mask[20:30, 50:70] = True
        out = decoded(rs.with_rule(rle_det(mask), 'rowcol', H, W))
        want = np.zeros((H, W), bool)
        want[20:29, 50:69] = True
        self.assertTrue(np.array_equal(out, want))
        self.assertTrue(np.array_equal(out, as_corners(mask)))
        round_mask = disc(61, 47, 13)
        self.assertTrue(np.array_equal(decoded(rs.with_rule(rle_det(round_mask), 'rowcol', H, W)), as_corners(round_mask)))

    def test_masks_at_the_photo_border_stay_in_place_and_inside_the_photo(self):
        for box in ((0, 10, 0, 20), (H - 10, H, W - 20, W), (0, 10, W - 20, W), (H - 10, H, 0, 20)):
            y0, y1, x0, x1 = box
            mask = np.zeros((H, W), bool)
            mask[y0:y1, x0:x1] = True
            d = rle_det(mask)
            self.assertTrue(np.array_equal(decoded(rs.with_rule(d, 'shrink8', H, W)), eroded(mask)), box)
            inner = np.zeros((H, W), bool)
            inner[y0 + 1:y1 - 1, x0 + 1:x1 - 1] = True                           # the photo edge counts as an edge of the mask
            self.assertTrue(np.array_equal(decoded(rs.with_rule(d, 'shrink8', H, W)), inner), box)
            self.assertTrue(np.array_equal(decoded(rs.with_rule(d, 'rowcol', H, W)), as_corners(mask)), box)
            grown = np.zeros((H, W), bool)
            grown[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1] = True           # what falls outside the photo is cut off
            self.assertTrue(np.array_equal(decoded(rs.with_rule(d, 'grow8', H, W)), grown), box)

    def test_a_mask_shrunk_to_nothing_stays_a_detection_with_an_empty_mask(self):
        mask = np.zeros((H, W), bool)
        mask[30:32, 40:42] = True
        out = rs.with_rule(rle_det(mask, cls=1, score=.8), 'shrink8', H, W)
        self.assertEqual(int(decoded(out).sum()), 0)
        self.assertEqual((out['cls'], out['score']), (1, .8))
        self.assertIs(rs.with_rule(out, 'shrink8', H, W), out)                   # and an empty one is left alone

    def test_several_parts_and_holes(self):
        two = disc(30, 40, 10) | disc(90, 40, 5)
        ring = disc(60, 48, 14) & ~disc(60, 48, 5)
        for mask in (two, ring):                                                 # shrink8 is plain erosion of any shape
            self.assertTrue(np.array_equal(decoded(rs.with_rule(rle_det(mask), 'shrink8', H, W)), eroded(mask)))
        # rowcol follows one outer outline: the smaller part is dropped and a hole is filled (as an outline would)
        self.assertTrue(np.array_equal(decoded(rs.with_rule(rle_det(two), 'rowcol', H, W)), as_corners(disc(30, 40, 10))))
        self.assertTrue(np.array_equal(decoded(rs.with_rule(rle_det(ring), 'rowcol', H, W)), as_corners(disc(60, 48, 14))))


def coco_numbers(images):
    segm = tl.coco_evaluate(images, NAMES, max_dets=100)['segm']
    return {'mAP50': segm['mAP50'], 'mAP75': segm['mAP75'], 'mAP50_95': segm['mAP50_95'],
            'CCN_AP50': segm['per_class']['CCN']['AP50'], 'CCN_AP50_95': segm['per_class']['CCN']['AP50_95'],
            'FEMALE-CCN_AP50': segm['per_class']['FEMALE-CCN']['AP50'], 'FEMALE-CCN_AP50_95': segm['per_class']['FEMALE-CCN']['AP50_95']}


class EmptiedDetectionTests(unittest.TestCase):
    def test_emptied_detections_leave_the_scored_list_before_the_cut_of_100_but_stay_in_the_count(self):
        key = {'p.png': [(0, ngon(64, 60, 10)), (1, ngon(100, 60, 10))]}
        tiny = []
        for k in range(100):                                                     # 100 two-pixel-wide detections, scores above the right one
            mask = np.zeros((H, W), bool)
            y, x = 2 + 4 * (k // 25), 2 + 4 * (k % 25)
            mask[y:y + 2, x:x + 2] = True
            tiny.append(rle_det(mask, 0, .9))
        dets = tiny + [rle_det(disc(64, 60, 11), 0, .5), rle_det(disc(100, 60, 11), 1, .5)]
        as_predicted = [{'id': 1, 'file': 'p.png', 'height': H, 'width': W, 'dets': dets}]
        ruled = [{**im, 'dets': [rs.with_rule(d, 'shrink8', H, W) for d in im['dets']]} for im in as_predicted]
        thresholds = {'m': {'CCN': .4, 'FEMALE-CCN': .4}}
        a = rs.score({'m': as_predicted}, key, thresholds, 0, ['m'])['rows']['m']
        b = rs.score({'m': ruled}, key, thresholds, 0, ['m'])['rows']['m']
        self.assertEqual(a['CCN_AP50'], 0.)                                      # the right detection is the 101st of its class
        self.assertAlmostEqual(b['CCN_AP50'], 1.)                                # the emptied ones are no longer in the list
        self.assertEqual((a['CCN_count_MAE'], a['FEMALE_count_MAE']), (100., 0.))
        self.assertEqual((b['CCN_count_MAE'], b['FEMALE_count_MAE']), (100., 0.))  # counts read scores only
        for rows, images in ((a, as_predicted), (b, ruled)):                     # both are what the evaluator gives
            reference = coco_numbers([{**im, 'gt': key[im['file']]} for im in images])
            for k, v in reference.items():
                self.assertAlmostEqual(rows[k], v, places=12, msg=k)


def made_up_split(seed, n_photos=4):
    """labels {file: [(cls, polygon px)]}, and per model the true masks [{file, id, dets: [(cls, score, mask)]}]."""
    rng = np.random.default_rng(seed)
    slots = [(x, y) for y in (26, 70) for x in (18, 46, 74, 104)]
    labels, masks = {}, {m: [] for m in MODELS}
    for p in range(n_photos):
        file = f'photo_{seed}_{p}.png'
        here = [(int(rng.random() < .5), slots[k], int(rng.integers(8, 11))) for k in rng.permutation(8)[:6]]
        here[0], here[1] = (0, *here[0][1:]), (1, *here[1][1:])                 # both classes in every photo
        labels[file] = [(cls, ngon(cx, cy, r)) for cls, (cx, cy), r in here]
        free = [s for s in slots if s not in [h[1] for h in here]]
        for m in MODELS:
            dets = []
            for cls, (cx, cy), r in here:
                if rng.random() < .1:
                    continue
                grow = int(rng.integers(0, 3)) if m in YOLO else int(rng.integers(-1, 2))    # the outline models draw larger
                dets.append((cls if rng.random() < .85 else 1 - cls, float(np.round(rng.uniform(.3, .95), 2)),
                             disc(cx + int(rng.integers(-1, 2)), cy + int(rng.integers(-1, 2)), r + grow)))
            for cx, cy in free:                                                  # on no label
                dets.append((int(rng.integers(0, 2)), float(np.round(rng.uniform(.05, .7), 2)), disc(cx, cy, int(rng.integers(4, 8)))))
            speck = np.zeros((H, W), bool)                                       # two pixels wide, high score: gone after shrink8
            speck[46:48, 60:62] = True
            dets.append((0, .93, speck))
            corner = np.zeros((H, W), bool)                                      # three pixels in a corner of the photo
            corner[0, 0:2] = corner[1, 0] = True
            dets.append((1, .91, corner))
            masks[m].append({'file': file, 'id': p + 1, 'dets': dets})
    masks['BR3_full_refined'] = masks['BR2_full_refined']                        # twins: their paired difference must be exactly zero
    return labels, masks


def write_labels(root, split, labels, flip=None):
    (root / split / 'images').mkdir(parents=True)
    (root / split / 'labels').mkdir(parents=True)
    for file, rows in labels.items():
        Image.new('RGB', (W, H)).save(root / split / 'images' / file)
        lines = [' '.join([str(1 - c if flip == (file, k) else c)] + [f'{v:.6f}' for v in (poly / [W, H]).ravel()]) for k, (c, poly) in enumerate(rows)]
        (root / split / 'labels' / f'{Path(file).stem}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def read_key(root, split):
    """The labels read back by the YOLO reader (not the dataset class the tool uses)."""
    return {p.name: tl.read_yolo_polygons(root / split / 'labels' / f'{p.stem}.txt', W, H) for p in sorted((root / split / 'images').iterdir())}


def photos(masks, det):
    return [{'id': im['id'], 'file': im['file'], 'width': W, 'height': H, 'gt': [], 'dets': [det(*d) for d in im['dets']]} for im in masks]


def stored_det(model):
    """As the bundles hold them: masks for CystStarNet, outlines for YOLO."""
    if model in YOLO:
        return lambda cls, score, mask: {'cls': cls, 'score': score, 'polygon': traced(mask)}
    return lambda cls, score, mask: rle_det(mask, cls, score)


def expected_rows(masks, key, change):
    """Rows of the evaluator (pycocotools) for the true masks, each changed by ``change[model]`` on the whole photo."""
    out = {}
    for m, ims in masks.items():
        images = sorted(photos(ims, lambda cls, score, mask, m=m: rle_det(change[m](mask), cls, score)), key=lambda im: im['file'])
        images = [{**im, 'gt': key[im['file']]} for im in images]
        counts = tl.count_errors(images, NAMES, THRESHOLDS[m])
        out[m] = {**coco_numbers(images), 'CCN_count_MAE': counts['CCN']['MAE'], 'FEMALE_count_MAE': counts['FEMALE-CCN']['MAE']}
    return out


def evaluated(masks, key):
    """What the notebook's ``evaluate`` returns, as far as the tool reads it (rows by pycocotools from the stored form)."""
    rows = []
    for m in MODELS:
        images = [{**im, 'gt': key[im['file']]} for im in sorted(photos(masks[m], stored_det(m)), key=lambda im: im['file'])]
        segm = tl.coco_evaluate(images, NAMES, max_dets=100)['segm']
        counts = tl.count_errors(images, NAMES, THRESHOLDS[m])
        rows.append({'config': m, 'mask_mAP50': segm['mAP50'], 'mask_mAP75': segm['mAP75'], 'mask_mAP50_95': segm['mAP50_95'],
                     'CCN_mask_AP50': segm['per_class']['CCN']['AP50'], 'FEMALE_mask_AP50': segm['per_class']['FEMALE-CCN']['AP50'],
                     'CCN_count_MAE': counts['CCN']['MAE'], 'FEMALE_count_MAE': counts['FEMALE-CCN']['MAE']})
    told = {'difference': 0., 'ci95': [0., 0.], 'share_not_above_zero': 1.}
    return {'rows': sorted(rows, key=lambda r: -r['mask_mAP50_95']), 'count_thresholds': THRESHOLDS,
            'paired_photo_bootstrap': {f'{rs.PRIMARY} - {m}': {k: told for k in ('mAP50_95', 'mAP50', 'CCN_AP50', 'FEMALE-CCN_AP50')} for m in rs.MAIN[1:]}}


def run(*argv):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rs.main([str(a) for a in argv])
    return out.getvalue()


class ThreeWaysOnAMadeUpBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data, cls.original, cls.bundle = root / 'data', root / 'original', root / 'bundle'
        cls.masks, cls.key, labels = {}, {}, {}
        for split, seed in (('valid', 1), ('test', 2)):
            labels[split], cls.masks[split] = made_up_split(seed)
            write_labels(cls.data, split, labels[split])
            cls.key[split] = read_key(cls.data, split)
            for k, m in enumerate(MODELS):
                images = photos(cls.masks[split][m], stored_det(m))
                cg.save_predictions(cls.bundle / 'predictions' / f'{m}_{split}.json.gz', m, images[::-1] if k % 2 else images, extra={'split': split})
        write_labels(cls.original, 'test', labels['test'], flip=(sorted(labels['test'])[1], 2))   # the other answer key: one class differs
        cls.key['original'] = read_key(cls.original, 'test')
        (cls.bundle / 'reports').mkdir()
        (cls.bundle / 'FETCHED.json').write_text(json.dumps({'sha256': 'made-up'}), encoding='utf-8')
        cls.reports = {'valid': {'split': 'valid', **evaluated(cls.masks['valid'], cls.key['valid'])},
                       'test': {'key': {'count_thresholds': THRESHOLDS}, 'reviewed_labels': evaluated(cls.masks['test'], cls.key['test']),
                                'original_labels': evaluated(cls.masks['test'], cls.key['original'])}}
        cls.write_reports()
        rule = {m: (eroded if rs.RULES[m] == 'shrink8' else as_corners) for m in rs.MAIN}
        same = {m: (lambda mask: mask) for m in MODELS}
        cls.change = {'report': {m: (as_corners if m in YOLO else same[m]) for m in MODELS}, 'as_predicted': same, 'constant_rule': rule}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def write_reports(cls, **changed):
        for split, report in cls.reports.items():
            (cls.bundle / 'reports' / f'final_{split}.json').write_text(json.dumps(changed.get(split, report), default=float), encoding='utf-8')

    def out(self):
        self.addCleanup(self.write_reports)                                      # every test starts from the true reports
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name) / 'out'

    def assert_ways(self, entry, masks, key):
        for way in rs.WAYS:
            models = MODELS if way != 'constant_rule' else rs.MAIN
            self.assertEqual(list(entry[way]['rows']), models)
            want = expected_rows({m: masks[m] for m in models}, key, self.change[way])
            for m in models:
                for k, v in want[m].items():
                    self.assertAlmostEqual(entry[way]['rows'][m][k], v, places=10, msg=f'{way} {m} {k}')
        for m in MODELS:                                                         # counts cannot move with the masks
            for k in ('CCN_count_MAE', 'FEMALE_count_MAE'):
                self.assertEqual(len({entry[way]['rows'][m][k] for way in rs.WAYS if m in entry[way]['rows']}), 1, (m, k))
        for m in rs.COARSE + rs.MAIN[:2]:                                        # CystStarNet: as predicted is the report, to the bit
            self.assertEqual(entry['as_predicted']['rows'][m], entry['report']['rows'][m])
        for m in YOLO:                                                           # the outline models: every way sees other masks
            values = [entry[way]['rows'][m]['mAP50_95'] for way in rs.WAYS]
            self.assertEqual(len(set(values)), 3, (m, values))
        for way in rs.WAYS:
            self.assertEqual(sorted(entry[way]['photo_bootstrap_ci95']), sorted(rs.MAIN))
            self.assertEqual(sorted(entry[way]['paired_photo_bootstrap']), sorted(f'{rs.PRIMARY} - {m}' for m in rs.MAIN[1:]))
            twin = entry[way]['paired_photo_bootstrap'][f'{rs.PRIMARY} - BR3_full_refined']
            for k in rs.METRICS:                                                 # same detections, same resamples: exactly no difference
                self.assertEqual((twin[k]['difference'], twin[k]['ci95']), (0., [0., 0.]), (way, k))
            other = entry[way]['paired_photo_bootstrap'][f'{rs.PRIMARY} - yolov8s_full1280']['mAP50_95']
            self.assertLessEqual(other['ci95'][0], other['ci95'][1])
            self.assertAlmostEqual(other['difference'], entry[way]['rows'][rs.PRIMARY]['mAP50_95'] - entry[way]['rows']['yolov8s_full1280']['mAP50_95'], places=12)

    def test_the_outline_models_get_back_the_masks_they_were_traced_from(self):
        for im in self.masks['valid']['yolov8s_full1280']:
            for cls, score, mask in im['dets']:
                stored = {'cls': cls, 'score': score, 'polygon': traced(mask)}
                self.assertTrue(np.array_equal(decoded(so.outline_filled(stored, H, W)), mask))
        kept = rle_det(disc(40, 40, 9))
        self.assertIs(so.outline_filled(kept, H, W), kept)                       # a detection that carries a mask: the same object

    def test_valid_three_ways_against_the_evaluator_and_scored_once(self):
        out = self.out()
        printed = run('--split', 'valid', '--data', self.data, '--bundle', self.bundle, '--out', out, '--boot', 60)
        result = json.loads((out / 'rescore_valid.json').read_text(encoding='utf-8'))
        self.assertEqual(list(result['answer_keys']), ['labels'])
        self.assertEqual((result['split'], result['n_photos'], result['rules_picked_on_valid']), ('valid', 4, rs.RULES))
        self.assertEqual(result['count_thresholds'], THRESHOLDS)
        entry = result['answer_keys']['labels']
        self.assert_ways(entry, self.masks['valid'], self.key['valid'])
        told = {row['config']: row for row in self.reports['valid']['rows']}
        for m in MODELS:
            for mine, theirs in list(rs.IN_REPORT.items()) + [('CCN_count_MAE',) * 2, ('FEMALE_count_MAE',) * 2]:
                self.assertAlmostEqual(entry['report']['rows'][m][mine], told[m][theirs], places=10)
        self.assertIn('constant_rule', printed)
        before = (out / 'rescore_valid.json').read_bytes()
        with self.assertRaises(SystemExit):                                      # a split is scored once
            run('--split', 'valid', '--data', self.data, '--bundle', self.bundle, '--out', out, '--boot', 0)
        self.assertEqual((out / 'rescore_valid.json').read_bytes(), before)

    def test_second_branch_scores_both_answer_keys_with_the_thresholds_under_key(self):
        out = self.out()
        with self.assertRaises(SystemExit):                                      # the other answer key has to be given
            run('--split', 'test', '--data', self.data, '--bundle', self.bundle, '--out', out, '--boot', 0)
        self.assertFalse((out / 'rescore_test.json').exists())
        run('--split', 'test', '--data', self.data, '--original', self.original, '--bundle', self.bundle, '--out', out, '--boot', 60)
        result = json.loads((out / 'rescore_test.json').read_text(encoding='utf-8'))
        self.assertEqual(list(result['answer_keys']), ['reviewed_labels', 'original_labels'])
        self.assertEqual(result['count_thresholds'], THRESHOLDS)
        self.assert_ways(result['answer_keys']['reviewed_labels'], self.masks['test'], self.key['test'])
        self.assert_ways(result['answer_keys']['original_labels'], self.masks['test'], self.key['original'])
        counts = [result['answer_keys'][k]['label_counts'] for k in ('reviewed_labels', 'original_labels')]
        self.assertEqual(abs(counts[0]['CCN'] - counts[1]['CCN']), 1)            # the two keys differ in one class
        self.assertNotEqual(result['answer_keys']['reviewed_labels']['report']['rows'], result['answer_keys']['original_labels']['report']['rows'])
        self.assertFalse((out / 'rescore_valid.json').exists())

    def test_stops_and_writes_nothing_when_any_row_of_the_report_is_not_reproduced(self):
        for split, where in (('valid', None), ('test', 'reviewed_labels'), ('test', 'original_labels')):
            argv = ['--split', split, '--data', self.data, '--bundle', self.bundle, '--boot', 0] + (['--original', self.original] if split == 'test' else [])
            for k, m in enumerate(MODELS):
                for name in (IN_REPORT if (split, k) == ('valid', 0) else (IN_REPORT[k % len(IN_REPORT)],)):
                    report = json.loads(json.dumps(self.reports[split]))
                    row = next(r for r in (report if where is None else report[where])['rows'] if r['config'] == m)
                    row[name] += 2e-4
                    self.write_reports(**{split: report})
                    out = self.out()
                    with self.assertRaises(SystemExit, msg=f'{split} {where} {m} {name}'):
                        run(*argv, '--out', out)
                    self.assertFalse(out.exists(), f'{split} {where} {m} {name}')

    def test_stops_when_the_photos_of_a_model_or_of_the_answer_key_differ(self):
        path = self.bundle / 'predictions' / 'yolo26s_full1280_valid.json.gz'
        kept = path.read_bytes()
        self.addCleanup(path.write_bytes, kept)
        images = photos(self.masks['valid']['yolo26s_full1280'], stored_det('yolo26s_full1280'))
        cg.save_predictions(path, 'yolo26s_full1280', images[:-1], extra={'split': 'valid'})
        out = self.out()
        with self.assertRaises(SystemExit):
            run('--split', 'valid', '--data', self.data, '--bundle', self.bundle, '--out', out, '--boot', 0)
        self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
