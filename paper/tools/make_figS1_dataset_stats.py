"""Dataset statistics and Fig. S1 for the CCN manuscript (Roboflow export v27, YOLO polygon labels).

Sizes are measured on the 1280 x 1280 px letterbox export and converted to the 640 x 640 px
model input by a factor of 0.5 (same letterbox). Length/width = sides of the minimum-area
rectangle enclosing the polygon (rotating calipers on the convex hull).

Usage:
    python paper/tools/make_figS1_dataset_stats.py --data ../Nematode-27 --out paper
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cyststar_v4.groups import parse_capture, session_groups  # noqa: E402

SPLITS = ('train', 'valid', 'test')
INPUT_PX = 640
SERIES = ('#2a78d6', '#eb6834')
INK, INK_2, MUTED, GRID = '#0b0b0b', '#3d3d3a', '#7a7a75', '#e4e4df'


def convex_hull(points):
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= 2:
        return np.asarray(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], float)


def min_area_rect(points):
    hull = convex_hull(points)
    best = None
    for k in range(len(hull)):
        e = hull[(k + 1) % len(hull)] - hull[k]
        n = np.hypot(*e)
        if n == 0:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ v
        L, W = a.max() - a.min(), b.max() - b.min()
        if best is None or L * W < best[0]:
            best = (L * W, max(L, W), min(L, W))
    return best[1], best[2]


def read_split(data, split):
    rows = []
    for img in sorted((data / split / 'images').iterdir()):
        lines = [l.split() for l in (data / split / 'labels' / (img.stem + '.txt')).read_text().splitlines() if l.strip()]
        objs = []
        for t in lines:
            if len(t) <= 5:
                raise SystemExit(f'non-polygon label in {img.name}')
            xy = np.asarray(t[1:], float).reshape(-1, 2)
            objs.append(xy)
        rows.append((img.name, objs))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT.parent / 'Nematode-27'))
    ap.add_argument('--out', default=str(ROOT / 'paper'))
    ap.add_argument('--export-px', type=int, default=1280)
    args = ap.parse_args(argv)
    data, out = Path(args.data), Path(args.out)
    W = args.export_px
    scale = INPUT_PX / W

    per_image, split_of, objects = {}, {}, []
    for split in SPLITS:
        for name, objs in read_split(data, split):
            per_image[name] = len(objs)
            split_of[name] = split
            for xy in objs:
                px = xy * W
                x, y = px[:, 0], px[:, 1]
                area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                L, Wd = min_area_rect(px)
                objects.append(dict(split=split, image=name, area=area, length=L, width=Wd, vertices=len(xy),
                                    box_long=max(x.max() - x.min(), y.max() - y.min())))

    def summary(values):
        v = np.asarray(values, float)
        return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(np.median(v)),
                    q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                    p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                    min=float(v.min()), max=float(v.max()))

    counts = {s: [c for n, c in per_image.items() if split_of[n] == s] for s in SPLITS}
    length = np.asarray([o['length'] for o in objects]) * scale
    width = np.asarray([o['width'] for o in objects]) * scale
    area_in = np.asarray([o['area'] for o in objects]) * scale ** 2
    groups, _ = session_groups(list(per_image))
    sessions = defaultdict(Counter)
    for name, g in groups.items():
        sessions[g][split_of[name]] += 1
    stats = {
        'source': 'Roboflow park-yuhyeon/nematode-7nvqn v27 (letterbox Fit 1280x1280, 4:3 content 1280x960)',
        'model_input_px': INPUT_PX,
        'images': {s: len(counts[s]) for s in SPLITS} | {'total': len(per_image)},
        'cysts': {s: int(sum(counts[s])) for s in SPLITS} | {'total': int(sum(per_image.values()))},
        'cysts_per_image': {s: summary(counts[s]) for s in SPLITS} | {'total': summary(list(per_image.values()))},
        'length_px_at_input': summary(length),
        'width_px_at_input': summary(width),
        'length_px_at_export': summary(length / scale),
        'area_pct_of_image': summary(100 * area_in / INPUT_PX ** 2),
        'coco_small_at_input': int((area_in < 32 ** 2).sum()),
        'polygon_vertices': summary([o['vertices'] for o in objects]),
        'sessions': {g: dict(c) for g, c in sorted(sessions.items())},
        'n_sessions': len(sessions),
        'n_sessions_spanning_subsets': sum(len(c) > 1 for c in sessions.values()),
        'heldout_images_in_sessions_without_training_images': sum(
            v for c in sessions.values() if 'train' not in c for k, v in c.items()),
        'file_name_dates': dict(Counter(f"{parse_capture(n)['kind']}:{parse_capture(n)['timestamp']:%Y-%m-%d}" for n in per_image)),
        # annotation QA: implausibly small or large outlines (sizes at the 640 px input)
        'qa_length_lt_5px': [dict(split=o['split'], image=o['image'], length=round(o['length'] * scale, 2),
                                  width=round(o['width'] * scale, 2), vertices=o['vertices'])
                             for o in objects if o['length'] * scale < 5],
        'qa_length_gt_40px': [dict(split=o['split'], image=o['image'], length=round(o['length'] * scale, 2),
                                   width=round(o['width'] * scale, 2), vertices=o['vertices'])
                              for o in objects if o['length'] * scale > 40],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'dataset_stats_v27.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.edgecolor': INK_2, 'axes.linewidth': 0.6,
                         'xtick.color': INK_2, 'ytick.color': INK_2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'axes.labelcolor': INK, 'text.color': INK, 'svg.fonttype': 'none', 'pdf.fonttype': 42})
    mm = 1 / 25.4
    fig, (a, b) = plt.subplots(1, 2, figsize=(174 * mm, 62 * mm), constrained_layout=True)
    for ax in (a, b):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    allc = np.asarray(list(per_image.values()))
    a.hist(allc, bins=np.arange(-0.5, allc.max() + 1.5, 2), color=SERIES[0], edgecolor='white', linewidth=0.6)
    med = np.median(allc)
    a.axvline(med, color=INK_2, linewidth=0.8, linestyle=(0, (3, 2)))
    a.text(med + 0.8, a.get_ylim()[1] * 0.93, f'median {med:.0f}', color=INK_2, fontsize=7, va='top')
    a.set_xlabel('Annotated cysts per image')
    a.set_ylabel('Images')
    a.set_title('a', loc='left', fontweight='bold', fontsize=9)
    a.text(0.98, 0.95, f"{len(allc)} images, {allc.sum():,} cysts", transform=a.transAxes, ha='right', va='top',
           fontsize=7, color=INK_2)

    bins = np.arange(0, 41, 1)
    b.hist(length, bins=bins, histtype='step', color=SERIES[0], linewidth=1.4,
           label=f'Length, median {np.median(length):.1f} px')
    b.hist(width, bins=bins, histtype='step', color=SERIES[1], linewidth=1.4,
           label=f'Width, median {np.median(width):.1f} px')
    from matplotlib.transforms import blended_transform_factory
    over = blended_transform_factory(b.transData, b.transAxes)
    for s in (8, 16, 32):
        b.axvline(s, color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)), zorder=0)
        b.text(s, 1.01, f'stride {s}', transform=over, color=MUTED, fontsize=6.5, ha='center', va='bottom')
    b.set_xlim(0, 40)
    b.set_xlabel('Cyst size at the 640 × 640 px model input (px)')
    b.set_ylabel('Cysts')
    b.set_title('b', loc='left', fontweight='bold', fontsize=9)
    leg = b.legend(loc='upper right', frameon=True, fontsize=6.5, handlelength=1.6, framealpha=1)
    leg.get_frame().set_facecolor('white')
    leg.get_frame().set_edgecolor('none')
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'FigS1_dataset_statistics.{ext}', dpi=600 if ext == 'png' else None)
    plt.close(fig)
    print(json.dumps({k: stats[k] for k in ('images', 'cysts', 'coco_small_at_input', 'n_sessions',
                                            'n_sessions_spanning_subsets',
                                            'heldout_images_in_sessions_without_training_images')}, indent=1))
    for k in ('cysts_per_image', 'length_px_at_input', 'width_px_at_input', 'length_px_at_export', 'area_pct_of_image'):
        v = stats[k]['total'] if k == 'cysts_per_image' else stats[k]
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
