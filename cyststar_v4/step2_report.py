"""Rank-based Step 2 report from the candidate caches on Drive (read-only; test candidates are never opened).

    python -m cyststar_v4.step2_report --runs "H:\\내 드라이브\\CystStarNetV4\\runs" \
        --v3-run "H:\\내 드라이브\\CystStarNetV3_runs\\<run>" --seed 42 --out results_v4/step2_rank_report_seed42.json

Every cache is checked against its manifest (rows hash, frozen v2/v3 source hashes) by ``oof.load_cache``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .oof import load_cache, step2_rank_report

KEEP = ('seed', 'fold', 'image_id', 'candidate_id', 'base_score', 'gt_iou_coarse', 'gt_iou_refined')
POOLS = (('V3 in-sample cache (64/img)', 'v3_training_cache', None),
         ('OOF, V3 rule (64/img)', 'oof', 'v3_protocol'),
         ('valid fixed V3, V3 rule (64/img)', 'fixed_v3_valid', 'v3_protocol'),
         ('OOF, all (<=300/img)', 'oof', 'all_candidates'),
         ('valid fixed V3, all (<=300/img)', 'fixed_v3_valid', 'all_candidates'))


def _rows(cache_dir):
    _, rows = load_cache(cache_dir)
    return [{key: row[key] for key in KEEP if key in row} for row in rows]


def build(runs, v3_run, seed=42, n_folds=3):
    runs = Path(runs)
    oof_rows = []
    for fold in range(n_folds):
        oof_rows += _rows(runs / 'oof' / f'seed{seed}' / f'fold{fold}' / 'oof_candidates')
    valid_rows = _rows(runs / 'fixed_v3' / 'valid')
    return {'seed': seed, 'n_folds': n_folds, **step2_rank_report(oof_rows, valid_rows, v3_run)}


def format_table(report, geometry='refined'):
    lines = [f'{"pool":<34} {"img":>4} {"pos":>5} {"neg":>6}  pos P25/P50   AUC     neg/img >=posP25 >=posP50 '
             f'>=0.5  >=0.8']
    for label, key, scope in POOLS:
        block = report.get(key)
        if block is None:
            continue
        r = (block[scope] if scope else block)[geometry]
        q = r['positive_quantiles']
        lines.append(f'{label:<34} {r["n_images"]:>4} {r["n_positive"]:>5} {r["n_negative"]:>6}  '
                     f'{q["p25"]:.3f}/{q["p50"]:.3f}  {r["auc_base_score"]:.4f}  '
                     f'{r["negatives_per_image_ge_positive_p25"]:>15.2f} {r["negatives_per_image_ge_positive_p50"]:>8.2f} '
                     f'{r["negatives_per_image_ge_0.5"]:>6.2f} {r["negatives_per_image_ge_0.8"]:>6.3f}')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', required=True, help='the CystStarNetV4/runs folder (Drive for Desktop path)')
    parser.add_argument('--v3-run', required=True, help='V3 run folder holding cache_quality/manifest.json')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    report = build(args.runs, args.v3_run, args.seed, args.folds)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(format_table(report))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
