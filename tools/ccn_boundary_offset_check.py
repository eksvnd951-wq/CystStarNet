"""Is the boundary advantage only a constant size bias? Every model's masks grown or shrunk by a fixed rule (valid).

Motive: the YOLO masks are larger than the labels by about a tenth of their area (``ccn_small_object_angles.py
--outline filled``), and the reports scored them through an outline rasteriser that happened to remove a row and a
column. A constant bias is trivial to remove after the fact, so a claim about boundary quality has to hold when every
model is given its best constant correction.

For the detections each model counts (count thresholds of the valid report), matched to the labels at IoU >= 0.5 with
the masks as predicted (YOLO: the mask its outline was traced from), the matched mask is changed by each rule and its
IoU with the label is taken again. The match itself is kept, so only the boundary moves.

Rules (fixed here, before the results):
  grow8, grow4      one pixel added all round (8- / 4-neighbourhood)
  none              the mask as predicted
  rowcol            the outline rasterised as corner coordinates (what the reports did to YOLO): about a row and a
                    column removed
  shrink4, shrink8  one pixel removed all round (4- / 8-neighbourhood)
Per model: the rule with the highest mean IoU on the other photos is applied to each photo (leave-one-photo-out), and
the rule that is best on all photos is given as well. Nothing is adopted from this; valid only; test not read.

    python tools/ccn_boundary_offset_check.py --data ../CCN-5-reviewed5 --bundle results_v4/colab_ccn_star/7940a118c198 \
        --filled results_v4/ccn_small_object_angles/predictions_filled --out results_v4/ccn_small_object_angles/boundary_offset
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from pycocotools import mask as mu
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_colour as cc                             # noqa: E402
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import ccn_stats as st                              # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_small_object_angles as so                                 # noqa: E402

NAMES = list(cs.CLASS_NAMES)
MODELS = so.MODELS
PRIMARY = so.PRIMARY
RULES = ('grow8', 'grow4', 'none', 'rowcol', 'shrink4', 'shrink8')
FOUR, EIGHT = generate_binary_structure(2, 1), generate_binary_structure(2, 2)
STRICT = (.75, .85, .9)


def rowcol(mask):
    """The mask an outline gives when its pixel indices are rasterised as corner coordinates (pycocotools)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if len(c) >= 3]
    if not contours:
        return np.zeros_like(mask)
    ring = max(contours, key=cv2.contourArea)[:, 0].astype(float)
    h, w = mask.shape
    return mu.decode(mu.merge(mu.frPyObjects([ring.ravel().tolist()], h, w))) > 0


def apply(rule, mask):
    """``mask`` (boolean, with an empty border of at least two pixels) changed by one rule."""
    if rule == 'none':
        return mask
    if rule == 'rowcol':
        return rowcol(mask)
    structure = EIGHT if rule.endswith('8') else FOUR
    return binary_dilation(mask, structure) if rule.startswith('grow') else binary_erosion(mask, structure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--filled', type=Path, required=True, help='folder of ccn_outline_filled_predictions.py')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--boot', type=int, default=2000)
    args = parser.parse_args(argv)
    report = json.loads((args.bundle / 'reports' / f'final_{so.SPLIT}.json').read_text(encoding='utf-8'))
    ds = cs.MultiClassCystDataset(args.data, so.SPLIT)
    key = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    models = {}
    for m in MODELS:
        own = args.filled / f'{m}_{so.SPLIT}.json.gz'
        images = cg.load_predictions(own if own.exists() else args.bundle / 'predictions' / f'{m}_{so.SPLIT}.json.gz')[1]
        if any('rle' not in d for im in images for d in im['dets']):
            raise SystemExit(f'{m}: detections stored as outlines; run ccn_outline_filled_predictions.py first')
        models[m] = sorted(({**im, 'gt': key[im['file']]} for im in images), key=lambda im: im['file'])
    n_photos = len(models[PRIMARY])
    edges = np.percentile(np.sqrt(so.split_sizes(cs.MultiClassCystDataset(args.data, 'train'))[:, 1]), [100 / 3, 200 / 3])

    photo, size_bin = [], []
    iou = {m: {rule: [] for rule in RULES} for m in MODELS}             # per label; nan when the model did not find it
    area = {m: {rule: [] for rule in RULES} for m in MODELS}            # predicted / label area - 1
    for p in range(n_photos):
        im0 = models[PRIMARY][p]
        h, w = im0['height'], im0['width']
        usable = so.gt_rles(im0['gt'], h, w)
        crops = {g: cc.rle_crop(r) for g, _, r, _ in usable}
        for g, _, _, a in usable:
            photo.append(p)
            size_bin.append(int(np.searchsorted(edges, np.sqrt(a))))
        for m in MODELS:
            im = models[m][p]
            dets = cg.counted([d for d in im['dets'] if int(d['cls']) < len(NAMES)], report['count_thresholds'][m])
            matched, _ = cg.match(dets, im['gt'], h, w)
            by_label = {r['label']: r for r in matched if r['label'] is not None}
            for g, _, _, a in usable:
                hit = by_label.get(g)
                if hit is None:
                    for rule in RULES:
                        iou[m][rule].append(np.nan)
                        area[m][rule].append(np.nan)
                    continue
                label, det = so.on_one_grid(crops[g], cc.rle_crop(tl.det_rle(hit, h, w)), pad=3)
                for rule in RULES:
                    changed = apply(rule, det)
                    union = int((label | changed).sum())
                    iou[m][rule].append(float((label & changed).sum()) / union if union else 0.)
                    area[m][rule].append(float(changed.sum()) / a - 1)
        print(f'photo {p + 1}/{n_photos}', flush=True)
    photo, size_bin = np.array(photo), np.array(size_bin)
    iou = {m: {rule: np.array(v) for rule, v in by_rule.items()} for m, by_rule in iou.items()}
    area = {m: {rule: np.array(v) for rule, v in by_rule.items()} for m, by_rule in area.items()}
    resamples = np.random.default_rng(0).integers(0, n_photos, size=(args.boot, n_photos))
    common = np.all([np.isfinite(iou[m]['none']) for m in MODELS], axis=0)
    small = size_bin == 0

    def row(values, found):
        """Shares over all labels (a label the model missed counts as not found) and mean IoU of the found ones."""
        return {'mean_iou_of_found': float(np.nanmean(values)),
                **{f'found_iou_{t}': float(np.mean(found & (np.nan_to_num(values) >= t))) for t in STRICT},
                **{f'found_iou_{t}_small_third': float(np.mean((found & (np.nan_to_num(values) >= t))[small])) for t in STRICT}}

    out = {'schema': 'ccn.boundary_offset_check.v1', 'split': so.SPLIT, 'rules': RULES, 'n_labels': int(len(photo)),
           'n_labels_small_third': int(small.sum()), 'n_labels_every_model_found': int(common.sum()),
           'note': 'Exploratory, valid only, nothing adopted. The match is the one of the masks as predicted.', 'models': {}}
    chosen = {}
    for m in MODELS:
        found = np.isfinite(iou[m]['none'])
        per_rule = {rule: {**row(iou[m][rule], found), 'area_error_mean_signed': float(np.nanmean(area[m][rule])),
                           'mean_iou_on_labels_every_model_found': float(iou[m][rule][common].mean())} for rule in RULES}
        best_all = max(RULES, key=lambda rule: per_rule[rule]['mean_iou_of_found'])
        loo = np.full(len(photo), np.nan)                               # each photo with the rule best on the others
        picks = []
        for p in range(n_photos):
            others = photo != p
            pick = max(RULES, key=lambda rule: np.nanmean(iou[m][rule][others]))
            picks.append(pick)
            loo[photo == p] = iou[m][pick][photo == p]
        chosen[m] = loo
        out['models'][m] = {'by_rule': per_rule, 'best_rule_on_all_photos': best_all,
                            'rules_picked_leave_one_photo_out': {rule: picks.count(rule) for rule in RULES if rule in picks},
                            'with_rule_picked_on_other_photos': {**row(loo, found), 'mean_iou_on_labels_every_model_found': float(loo[common].mean())}}
    paired = {}
    for m in MODELS:
        if m == PRIMARY:
            continue
        fa, fb = np.isfinite(iou[PRIMARY]['none']), np.isfinite(iou[m]['none'])
        entry = {}
        for name, a, b in (('as_predicted', iou[PRIMARY]['none'], iou[m]['none']), ('each_with_its_picked_rule', chosen[PRIMARY], chosen[m])):
            entry[name] = {**{f'found_iou_{t}': so.mean_difference(fa & (np.nan_to_num(a) >= t), fb & (np.nan_to_num(b) >= t), photo, resamples)
                              for t in STRICT},
                           **{f'found_iou_{t}_small_third': so.mean_difference((fa & (np.nan_to_num(a) >= t))[small], (fb & (np.nan_to_num(b) >= t))[small],
                                                                             photo[small], resamples) for t in STRICT},
                           'mean_iou_on_labels_every_model_found': so.mean_difference(a[common], b[common], photo[common], resamples)}
        paired[f'{PRIMARY} - {m}'] = entry
    out['paired_photo_bootstrap'] = paired
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'boundary_offset.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    for m in MODELS:
        e = out['models'][m]
        print(m, '| best rule on all photos:', e['best_rule_on_all_photos'], '| picked leave-one-photo-out:', e['rules_picked_leave_one_photo_out'])
        for rule in RULES:
            r = e['by_rule'][rule]
            print(f"   {rule:8s} mean IoU {r['mean_iou_of_found']:.3f} (common {r['mean_iou_on_labels_every_model_found']:.3f}) area {100 * r['area_error_mean_signed']:+.1f}% | "
                  f"found .75 {r['found_iou_0.75']:.3f} .85 {r['found_iou_0.85']:.3f} .9 {r['found_iou_0.9']:.3f} | small third .85 {r['found_iou_0.85_small_third']:.3f} .9 {r['found_iou_0.9_small_third']:.3f}")
        r = e['with_rule_picked_on_other_photos']
        print(f"   picked   mean IoU {r['mean_iou_of_found']:.3f} (common {r['mean_iou_on_labels_every_model_found']:.3f}) | found .75 {r['found_iou_0.75']:.3f} .85 {r['found_iou_0.85']:.3f} "
              f".9 {r['found_iou_0.9']:.3f} | small third .85 {r['found_iou_0.85_small_third']:.3f} .9 {r['found_iou_0.9_small_third']:.3f}")
    ci = lambda d: f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"                     # noqa: E731
    for name, entry in paired.items():
        for variant, e in entry.items():
            print(f"{name} | {variant}: .85 {ci(e['found_iou_0.85'])} .9 {ci(e['found_iou_0.9'])} | small third .9 {ci(e['found_iou_0.9_small_third'])} | "
                  f"mean IoU (common) {ci(e['mean_iou_on_labels_every_model_found'])}")


if __name__ == '__main__':
    main()
