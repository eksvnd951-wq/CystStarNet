"""Fig. S2 of the default-setting manuscript: layer-level architecture of CystStarNet (2026-12-14).

    python tools/ccn_architecture_figure.py        -> paper/figures_v10/supplement/FigS2_architecture.{png,pdf}

Every number is read from the code, not typed: channel widths of the backbone branches and the parameter counts from
the modules themselves (cyststar_v4.ccn_star.CystStarNetMC with two classes, cyststar_v3.model.LocalMaskRefiner), the
remaining settings from cyststar_v2.config and cyststar_v3.config. The three point-verifier heads of the V2 class are not
part of the forward pass and are left out of the count.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.patches import FancyBboxPatch                       # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cyststar_v2.config import resolve_config as detector_config     # noqa: E402
from cyststar_v3.config import resolve_config as refiner_config      # noqa: E402
from cyststar_v3.model import LocalMaskRefiner                       # noqa: E402
from cyststar_v4 import ccn_figures as fg                            # noqa: E402
from cyststar_v4.ccn_star import CystStarNetMC                       # noqa: E402

OUT = Path('paper/figures_v10/supplement')
LIGHT, GROUP, RED = '#f2f2f2', '#e6e6e6', '#C00000'


def facts():
    det, ref = detector_config(), refiner_config()
    model = CystStarNetMC(pretrained=False, n_classes=2)
    count = lambda m: sum(p.numel() for p in m.parameters())         # noqa: E731
    used = count(model) - count(model.verifiers)
    refiner = LocalMaskRefiner(ref['refiner_width'])
    assert used == 4_222_965 and count(refiner) == 488_433 and det['stride'] == 4 and det['n_rays'] == 32
    return {'branches': list(zip(model.backbone.feature_info.reduction(), model.backbone.feature_info.channels())),
            'backbone': count(model.backbone) / 1e6, 'detector': used / 1e6, 'refiner': count(refiner) / 1e6,
            'width': det['feature_channels'], 'rays': det['n_rays'], 'nms': det['mask_nms_iou'],
            'dets': det['candidate_max_dets'], 'patch': ref['patch_size'], 'context': ref['crop_context'],
            'base': ref['refiner_width'], 'name': det['backbone_name']}


def box(ax, x, y, w, h, text, face='white', edge=fg.INK, lw=.7, size=6.0, weight='normal', color=fg.INK, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.7', facecolor=face, edgecolor=edge,
                                lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, fontweight=weight, color=color,
            linespacing=1.2)


def arrow(ax, start, end, ls='-', color=fg.INK, lw=.7):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='-|>', lw=lw, color=color, ls=ls,
                                                         shrinkA=0, shrinkB=0, mutation_scale=6))


def note(ax, x, y, text, size=5.9, va='top'):
    ax.text(x, y, text, fontsize=size, color=fg.MUTED, va=va, ha='left', linespacing=1.3)


def detector(ax, f):
    ax.text(0, 99.5, 'a', fontsize=9, fontweight='bold', va='top')
    ax.text(3, 99.5, f'Detector ({f["detector"]:.2f} M parameters)', fontsize=7.2, fontweight='bold', va='top')
    box(ax, 0, 66, 11.5, 16, 'Input image\nRGB, full\nresolution\n(2048 × 1536\npixels)', face=LIGHT)
    ax.add_patch(FancyBboxPatch((14, 48), 22, 44, boxstyle='round,pad=0,rounding_size=1', facecolor=GROUP,
                                edgecolor='none'))
    ax.text(25, 91, f'Backbone\nHRNet-W18-small-v2\n(ImageNet-pretrained,\n{f["backbone"]:.2f} M parameters)',
            ha='center', va='top', fontsize=5.8, linespacing=1.2)
    ys = [75, 66.5, 58, 49.5]
    for (stride, channels), y in zip(f['branches'], ys):
        box(ax, 15.5, y, 19, 6, f'1/{stride} branch, {channels} ch')
        arrow(ax, (34.5, y + 3), (38.5, 75))
    arrow(ax, (11.5, 74), (15.5, 77))
    box(ax, 38.5, 63, 15, 24, f'Feature fusion\n\nresize to 1/4\nconcatenate\n({sum(c for _, c in f["branches"])} ch)\n'
                              f'1 × 1 conv\nto {f["width"]} ch\n3 × 3 conv block', face=LIGHT)
    note(ax, 38.5, 61, '3 × 3 conv block:\n3 × 3 conv, GroupNorm,\nSiLU\nEach head: block\n+ 1 × 1 conv')
    heads = [('Center heatmap', '2 ch: cyst, white female', 'Penalty-reduced focal loss'),
             ('Center offset', '2 ch (1 × 1 conv only)', 'Smooth L1 loss'),
             ('Ray lengths', f'{f["rays"]} ch at equal angles', 'Smooth L1 loss on log lengths'),
             ('Foreground', '1 ch, training only', 'BCE + Dice loss')]
    for i, (name, out, loss) in enumerate(heads):
        y = 86 - i * 11.5
        box(ax, 57, y, 19, 7, '')
        ax.text(66.5, y + 3.5, f'{name}\n{out}', ha='center', va='center', fontsize=6.0, linespacing=1.2)
        ax.text(66.5, y - .5, loss, ha='center', va='top', fontsize=5.8, color=fg.MUTED, style='italic')
        arrow(ax, (53.5, 75), (57, y + 3.5))
    steps = ['Local maxima of the heatmap:\ncenters and scores', f'Center and {f["rays"]} rays:\nstar-convex polygon',
             f'Class-wise mask NMS\n(IoU {f["nms"]}), ≤ {f["dets"]} per image']
    for i, text in enumerate(steps):
        y = 85 - i * 12
        box(ax, 79.5, y, 21, 8.5, text)
        if i:
            arrow(ax, (90, y + 12), (90, y + 8.5))
    arrow(ax, (76, 89.5), (79.5, 89.25))
    arrow(ax, (76, 78), (79.5, 86.5))                                # offsets refine the center positions
    arrow(ax, (76, 66.5), (79.5, 77.25))
    box(ax, 79.5, 50, 21, 7, 'Coarse polygon masks\nwith class and score', edge=RED, lw=1.1, color=RED, weight='bold')
    arrow(ax, (90, 61), (90, 57))


def refiner(ax, f):
    top = 43
    ax.text(0, top, 'b', fontsize=9, fontweight='bold', va='top')
    ax.text(3, top, f'Boundary refinement network (U-Net, {f["refiner"]:.2f} M parameters)', fontsize=7.2,
            fontweight='bold', va='top')
    p, w0 = f['patch'], f['base']
    box(ax, 0, 17, 18, 19, f'Input crop, 6 ch\n{p} × {p} pixels\n({f["context"]:g} × candidate box)\n\nRGB\n'
                           'coarse polygon mask\ncenter map\nvalid-pixel map', face=LIGHT, size=5.8)
    enc = [(22, 28, p, w0), (33, 19.5, p // 2, w0 * 2), (44, 11, p // 4, w0 * 4), (55, 2.5, p // 8, w0 * 8)]
    dec = [(66, 11, p // 4, w0 * 4), (77, 19.5, p // 2, w0 * 2), (88, 28, p, w0)]
    for x, y, s, c in enc + dec:
        box(ax, x, y, 9.5, 6.5, f'{s} × {s}\n{c} ch', face=GROUP if (x, y, s, c) in enc else 'white')
    arrow(ax, (18, 31.25), (22, 31.25))
    for (x0, y0, *_), (x1, y1, *_) in zip(enc[:-1], enc[1:]):
        arrow(ax, (x0 + 4.75, y0), (x1 + 4.75, y1 + 6.5))
    for (x0, y0, *_), (x1, y1, *_) in zip([enc[-1]] + dec[:-1], dec):
        arrow(ax, (x0 + 4.75, y0 + 6.5), (x1 + 4.75, y1))
    for (x0, y0, *_), (x1, y1, *_) in zip(enc[:-1][::-1], dec):
        arrow(ax, (x0 + 9.5, y0 + 3.25), (x1, y1 + 3.25), ls=(0, (3, 2)), color=fg.MUTED)
    box(ax, 88, 37, 12.5, 5.5, '1 × 1 conv\nmask logit')
    arrow(ax, (92.75, 34.5), (92.75, 37))
    box(ax, 70, 36.5, 14.5, 6.5, 'Refined mask\n(class and score\nof the detector)', edge=RED, lw=1.1, color=RED,
        weight='bold', size=5.8)
    arrow(ax, (88, 39.75), (84.5, 39.75))
    note(ax, 0, 14.5, 'Block: two (3 × 3 conv, GroupNorm, SiLU)\nDown arrows: stride-2 block\nUp arrows: bilinear '
                      'upsampling,\nconcatenation with the skip, block\nDashed arrows: skip connections\n'
                      'Loss: boundary-weighted BCE + Dice')


def main():
    fg.style()
    plt.rcParams['savefig.dpi'] = 400
    f = facts()
    fig, ax = plt.subplots(figsize=(fg.WIDTH, 6.6))
    ax.set_xlim(-.5, 101)
    ax.set_ylim(0, 100)
    ax.axis('off')
    detector(ax, f)
    refiner(ax, f)
    ax.plot([0, 100.5], [46, 46], color=fg.GRID, lw=.8)
    OUT.mkdir(parents=True, exist_ok=True)
    fg.save(fig, OUT, 'FigS2_architecture', None)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()})


if __name__ == '__main__':
    main()
