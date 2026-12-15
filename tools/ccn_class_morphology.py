"""Can size or shape tell cysts from white females? Size, shape and colour of the annotated objects (Fig. S5).

    python tools/ccn_class_morphology.py --data ../CCN-5-reviewed5

Descriptive analysis of the annotations of all 312 images (no model, nothing selected for the detectors). Per object,
from its annotated polygon: equivalent circular diameter, major and minor axes of the fitted ellipse, aspect ratio,
circularity, solidity (size and shape, pixels at the fixed imaging setting, no physical scale) and the mean CIE L*a*b*
L*, a*, b* inside the polygon (8-bit sRGB of the camera, no colour calibration). Objects whose polygon touches the
image border are left out (truncated outlines).

Separability of the two classes: logistic regression on standardized features (size; shape; size and shape; colour),
out-of-fold probabilities from 5-fold cross-validation grouped by imaging session (``cyststar_v4.groups``, 120-s gap),
area under the ROC curve with a 95% interval from 2,000 bootstrap resamples of sessions. The classes were assigned by
colour during annotation, so the colour result is expected; the question is how much size and shape carry.

Writes results_v4/ccn_class_morphology/class_morphology.json and paper/figures_v10/supplement/FigS5_size_shape_colour.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402
from sklearn.linear_model import LogisticRegression                  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve                 # noqa: E402
from sklearn.model_selection import GroupKFold                       # noqa: E402
from sklearn.pipeline import make_pipeline                           # noqa: E402
from sklearn.preprocessing import StandardScaler                     # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4.groups import session_groups                        # noqa: E402
from ccn_paper_figures import letter                                 # noqa: E402

OUT_JSON = Path('results_v4/ccn_class_morphology/class_morphology.json')
OUT_FIG = Path('paper/figures_v10/supplement')
SPLITS = ('train', 'valid', 'test')
KEYS = ['eqd', 'major', 'minor', 'aspect', 'circularity', 'solidity', 'L', 'a', 'b']
SETS = {'Size': ['eqd', 'major', 'minor'], 'Shape': ['aspect', 'circularity', 'solidity'],
        'Size + shape': ['eqd', 'major', 'minor', 'aspect', 'circularity', 'solidity'], 'Color': ['L', 'a', 'b']}
LINES = {'Size': ('#7f7f7f', ':'), 'Shape': ('#7f7f7f', '-.'), 'Size + shape': ('#444444', '--'), 'Color': ('#000000', '-')}
FOLDS, BOOT, SEED = 5, 2000, 0
CYST, FEMALE = 0, 1                                                  # label order of the dataset (data.yaml)


def measure(root):
    rows, border = [], 0
    for split in SPLITS:
        for label in sorted((root / split / 'labels').glob('*.txt')):
            image = cv2.imread(str(next((root / split / 'images').glob(label.stem + '.*'))))
            h, w = image.shape[:2]
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float64)
            for line in label.read_text().splitlines():
                v = line.split()
                if len(v) < 7:
                    continue
                points = np.array(v[1:], float).reshape(-1, 2) * [w, h]
                if points[:, 0].min() < 1 or points[:, 1].min() < 1 or points[:, 0].max() > w - 2 or points[:, 1].max() > h - 2:
                    border += 1
                    continue
                contour = points.astype(np.float32).reshape(-1, 1, 2)
                area, perimeter = cv2.contourArea(contour), cv2.arcLength(contour, True)
                if len(points) < 5 or area <= 0:
                    continue
                (_, _), axes, _ = cv2.fitEllipse(contour)
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
                inside = lab[mask.astype(bool)]
                rows.append(dict(split=split, image=label.stem, cls=int(v[0]), eqd=2 * np.sqrt(area / np.pi),
                                 major=max(axes), minor=min(axes), aspect=max(axes) / min(axes),
                                 circularity=4 * np.pi * area / perimeter ** 2,
                                 solidity=area / cv2.contourArea(cv2.convexHull(contour)),
                                 L=inside[:, 0].mean() * 100 / 255, a=inside[:, 1].mean() - 128,
                                 b=inside[:, 2].mean() - 128))
    return rows, border


def out_of_fold(X, y, groups):
    prob = np.zeros(len(y))
    for train, held in GroupKFold(FOLDS).split(X, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight='balanced'))
        prob[held] = model.fit(X[train], y[train]).predict_proba(X[held])[:, 1]
    return prob


def session_bootstrap_auc(y, prob, groups, rng):
    keys = np.unique(groups)
    members = {k: np.flatnonzero(groups == k) for k in keys}
    values = []
    for _ in range(BOOT):
        idx = np.concatenate([members[k] for k in rng.choice(keys, len(keys))])
        if len(np.unique(y[idx])) == 2:
            values.append(roc_auc_score(y[idx], prob[idx]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def analyse(rows):
    session, _ = session_groups(sorted({r['image'] for r in rows}))
    groups = np.array([session[r['image']] for r in rows])
    y = np.array([r['cls'] == FEMALE for r in rows], int)
    X = np.array([[r[k] for k in KEYS] for r in rows])
    rng = np.random.default_rng(SEED)
    out = {'n': {'cyst': int((y == 0).sum()), 'white_female': int(y.sum()), 'images': len(session),
                 'sessions': len(set(session.values()))}, 'features': {}, 'classifiers': {}}
    for i, k in enumerate(KEYS):
        quart = lambda c: [float(np.percentile(X[y == c, i], p)) for p in (25, 50, 75)]   # noqa: E731
        auc = roc_auc_score(y, X[:, i])
        out['features'][k] = {'cyst_quartiles': quart(0), 'white_female_quartiles': quart(1),
                              'auc_single': float(max(auc, 1 - auc)),
                              'median_ratio_female_to_cyst': float(np.median(X[y == 1, i]) / np.median(X[y == 0, i]))}
    curves = {}
    for name, feats in SETS.items():
        prob = out_of_fold(X[:, [KEYS.index(k) for k in feats]], y, groups)
        fpr, tpr, _ = roc_curve(y, prob)
        curves[name] = (fpr, tpr)
        out['classifiers'][name] = {'features': feats, 'auc': float(roc_auc_score(y, prob)),
                                    'auc_ci95': session_bootstrap_auc(y, prob, groups, rng),
                                    'balanced_accuracy': float(((prob[y == 1] > .5).mean() + (prob[y == 0] <= .5).mean()) / 2)}
    return out, X, y, curves


def figure(X, y, curves, res):
    fg.style()
    fg.enlarge_fonts()
    plt.rcParams['savefig.dpi'] = 400
    fig, axes = plt.subplots(2, 2, figsize=(fg.WIDTH, 6.2))
    names = {CYST: f"Cyst (n = {res['n']['cyst']:,})", FEMALE: f"White female (n = {res['n']['white_female']:,})"}
    panels = [('eqd', 'Equivalent circular diameter (px)', np.arange(10, 101, 2.5)),
              ('aspect', 'Aspect ratio (major/minor axis)', np.arange(1, 2.81, .05)),
              ('a', 'Mean a* (CIE L*a*b*)', np.arange(-10, 16.1, .5))]
    for ax, (key, label, bins), tag in zip(axes.flat[:3], panels, 'abc'):
        values = X[:, KEYS.index(key)]
        for c in (CYST, FEMALE):
            ax.hist(np.clip(values[y == c], bins[0], bins[-1]), bins=bins, density=True, histtype='stepfilled',
                    alpha=.35, color=fg.CLASS_HEX[c], label=names[c])
            ax.hist(np.clip(values[y == c], bins[0], bins[-1]), bins=bins, density=True, histtype='step',
                    color=fg.CLASS_HEX[c], lw=1.1)
        ax.set_xlabel(label)
        ax.set_ylabel('Density')
        ax.set_yticks([])
        letter(ax, tag)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], color=fg.GRID, lw=.8)
    for name, (fpr, tpr) in curves.items():
        c = res['classifiers'][name]
        colour, style = LINES[name]
        ax.plot(fpr, tpr, color=colour, ls=style, lw=1.3,
                label=f"{name}, {c['auc']:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel('False-positive rate')
    ax.set_ylabel('True-positive rate')
    ax.legend(loc='lower right', title='Features, AUC', handlelength=2.4, borderaxespad=.3)
    letter(ax, 'd')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(w_pad=2.0, h_pad=1.6, rect=(0, 0, 1, .95))
    fig.legend(handles, labels, loc='upper center', ncol=2, bbox_to_anchor=(.5, 1.0))
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fg.save(fig, OUT_FIG, 'FigS5_size_shape_colour', None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, required=True)
    args = ap.parse_args(argv)
    rows, border = measure(args.data)
    res, X, y, curves = analyse(rows)
    res['n']['left_out_at_border'] = border
    res['protocol'] = __doc__
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    figure(X, y, curves, res)
    print(json.dumps(res['n']))
    for k, v in res['features'].items():
        print(f"{k:12s} cyst {np.round(v['cyst_quartiles'], 2)} female {np.round(v['white_female_quartiles'], 2)} "
              f"AUC {v['auc_single']:.3f} ratio {v['median_ratio_female_to_cyst']:.3f}")
    for k, v in res['classifiers'].items():
        print(f"{k:13s} AUC {v['auc']:.3f} {np.round(v['auc_ci95'], 3)} balanced acc {v['balanced_accuracy']:.3f}")


if __name__ == '__main__':
    main()
