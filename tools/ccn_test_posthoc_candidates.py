"""After the single test evaluation: the places where the models counted a cyst and no label is, as a review batch.

AFTER-THE-FACT ANALYSIS. The test numbers of ``reports/final_test.json`` stay as they are and no label file is made
or changed; this only asks what the "cyst detections on no label" of the test table are (the user decides each one in
the review window, ``tools/ccn_review_server.py --mode pool``).

For each of the five models of the test table, with the count thresholds that were fixed on valid:
- the counted cyst detections are matched to the reviewed test labels exactly as the report did
  (``ccn_gallery.match``); the found / on a female label / on no label counts must equal the report's;
- a detection "on no label" whose mask touches a label of either class (IoU >= ``TOUCH``) is a second detection of a
  labelled object or a badly placed one: counted, not reviewed;
- the others (IoU < ``TOUCH`` with every label) go into the pool. Detections of several models on the same place
  (mask IoU >= ``SAME``) are one item; the item keeps which models put it there and their scores.
The items are shuffled with a fixed seed and the page shows no model name and no score.

    python tools/ccn_test_posthoc_candidates.py --data ../CCN-5-reviewed5 \
        --bundle results_v4/colab_ccn_star/7940a118c198 --out results_v4/ccn_test_posthoc/pool-1
"""
import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
from pycocotools import mask as mu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_gallery as cg                            # noqa: E402
from cyststar_v4 import ccn_star as cs                               # noqa: E402
from cyststar_v4 import tiling as tl                                 # noqa: E402
import ccn_particle_candidates as pc                                 # noqa: E402

MODELS = ['BR2_full_refined', 'BR3_full_refined', 'yolov8s_full1280', 'yolo11s_full1280', 'yolo26s_full1280']
TOUCH, SAME, SEED, TILE = .1, .3, 20261118, 320
TALLY = {'correct': 'found', 'swapped': 'on a female label', 'extra': 'on no label'}


def pool(models, labels, thresholds):
    """({model: counts}, {photo: [group]}) for ``models`` = {model: images of ``ccn_gallery.load_predictions``}.

    A group is {'rle', 'kept_mask_from', 'scores': {model: highest score there}}.
    """
    counts, groups = {}, {}
    for key, images in models.items():
        n = {'found': 0, 'on a female label': 0, 'on no label': 0, 'on no label, touching a label': 0,
             'on no label, touching none': 0}
        for im in sorted(images, key=lambda im: im['file']):
            h, w = im['height'], im['width']
            dets = [d for d in im['dets'] if int(d['cls']) < len(cs.CLASS_NAMES)]
            rows, _ = cg.match(cg.counted(dets, thresholds[key]), labels[im['file']], h, w)
            for row in rows:
                if int(row['cls']) != 0:
                    continue
                n[TALLY[row['outcome']]] += 1
                if row['outcome'] != 'extra':
                    continue
                if row['iou'] >= TOUCH:
                    n['on no label, touching a label'] += 1
                    continue
                n['on no label, touching none'] += 1
                rle = tl.det_rle(row, h, w)
                here = groups.setdefault(im['file'], [])
                ious = [float(mu.iou([rle], [g['rle']], [0])[0][0]) for g in here]
                if ious and max(ious) >= SAME:
                    g = here[int(np.argmax(ious))]
                    g['scores'][key] = max(g['scores'].get(key, 0.), float(row['score']))
                else:
                    here.append({'rle': rle, 'kept_mask_from': key, 'scores': {key: float(row['score'])}})
        counts[key] = n
    return counts, groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if (args.out / 'answers.json').exists():
        raise SystemExit(f'{args.out} already has answers; a batch that is being reviewed is not rebuilt')
    report = json.loads((args.bundle / 'reports' / 'final_test.json').read_text(encoding='utf-8'))
    thresholds = {key: report['key']['count_thresholds'][key] for key in MODELS}
    ds = cs.MultiClassCystDataset(args.data, 'test')
    labels = {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}
    models = {key: cg.load_predictions(args.bundle / 'predictions' / f'{key}_test.json.gz')[1] for key in MODELS}
    counts, groups = pool(models, labels, thresholds)
    for key in MODELS:                                   # the same detections as the test table, or stop
        told = report['reviewed_labels']['counted_cyst_detections'][key]
        mine = {k: counts[key][k] for k in told}
        if mine != told:
            raise SystemExit(f'{key}: counted cyst detections {mine} differ from the test report {told}')
    items = [{'split': 'test', 'photo': photo, 'rle': pc.text_rle(g['rle']), 'systems': sorted(g['scores']),
              'scores': g['scores'], 'kept_mask_from': g['kept_mask_from']}
             for photo in sorted(groups) for g in groups[photo]]
    random.Random(SEED).shuffle(items)
    (args.out / 'crops').mkdir(parents=True, exist_ok=True)
    cache = {}
    for number, it in sorted(enumerate(items, 1), key=lambda pair: pair[1]['photo']):
        it['no'] = number
        if it['photo'] not in cache:
            cache = {it['photo']: np.asarray(Image.open(args.data / 'test' / 'images' / it['photo']).convert('RGB'))}
        pc.crop_pair(cache[it['photo']], pc.as_rle(it['rle']), tile=TILE).save(args.out / 'crops' / f'{number}.jpg', quality=92)
    (args.out / 'items.json').write_text(json.dumps(items), encoding='utf-8')
    by_models = {str(k): sum(len(it['systems']) == k for it in items) for k in range(1, len(MODELS) + 1)}
    summary = {'schema': 'ccn.test_posthoc_pool.v1', 'note': 'after-the-fact analysis; the test report is not changed',
               'data': str(args.data), 'bundle': json.loads((args.bundle / 'FETCHED.json').read_text(encoding='utf-8'))['sha256'],
               'count_thresholds': thresholds, 'touch_iou': TOUCH, 'same_place_iou': SAME, 'shuffle_seed': SEED,
               'counted_cyst_detections': counts, 'items': len(items), 'photos_with_items': len(groups),
               'items_by_number_of_models': by_models,
               'items_per_model': {key: sum(key in it['systems'] for it in items) for key in MODELS}}
    (args.out / 'pool_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    for key in MODELS:
        print(f'{key:18s}', counts[key])
    print(len(items), 'items on', len(groups), 'photos | by number of models', by_models, '->', args.out)


if __name__ == '__main__':
    main()
