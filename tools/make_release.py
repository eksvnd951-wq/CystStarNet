"""Build the code repository (``release/CystStarNet``) from the workspace: code, notebooks and saved results only.

    python tools/make_release.py            # copies the files and prints what was left out

What goes in: the three packages, their tests, the scripts behind the statistics and figures of the manuscript (the
import closure of ``ENTRY``), the Colab notebooks of the training runs, and the saved predictions and statistics
(JSON, CSV, gz). What stays out: photographs and annotations (their release is decided separately), image files of any
kind, model weights, manuscript files, working notes. Nothing is uploaded; the folder is a local git repository.
"""
import ast
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'release' / 'CystStarNet'
ENTRY = ['ccn_paper_figures', 'ccn_paper_supplement', 'ccn_nano_figure', 'ccn_nano_supp_figures', 'ccn_nano_score',
         'ccn_nano_extra', 'ccn_table_intervals', 'ccn_test_morphometry', 'ccn_recall_mcnemar', 'ccn_speed_benchmark',
         'ccn_yolo_agnostic', 'ccn_cross_class_duplicates', 'ccn_test_posthoc_candidates', 'ccn_test_posthoc_score',
         'ccn_test_rescore', 'ccn_total_counts', 'ccn_seed_runs', 'ccn_count_images', 'make_notebook_ccn_final',
         'make_notebook_ccn_nano', 'make_notebook_ccn_seeds', 'ccn_baseline_runs', 'ccn_baseline_score',
         'ccn_default_score', 'ccn_default_figures', 'ccn_default_morphometry', 'ccn_speed_stardist',
         'ccn_architecture_figure', 'ccn_class_morphology', 'ccn_size_recall']
PACKAGES = ['cyststar_v2', 'cyststar_v3', 'cyststar_v4', 'tests', 'tests_v2', 'tests_v4']
NOTEBOOKS = ['CCN_Final_Colab.ipynb', 'CCN_Nano_Colab.ipynb', 'CCN_Seeds_Colab.ipynb', 'CCN_Baselines_Colab.ipynb',
             'CCN_Defaults_Colab.ipynb']
PAPER_TOOLS = ['make_figS1_dataset_stats.py']
RESULTS = ['colab_ccn_star/7940a118c198', 'colab_ccn_star/2a24ce4a492b', 'ccn_total_counts', 'ccn_nano_score',
           'ccn_table_intervals', 'ccn_test_morphometry', 'ccn_test_posthoc', 'ccn_nano_extra', 'ccn_yolo_agnostic',
           'ccn_test_rescore', 'ccn_small_object_angles', 'speed', 'folds.json', 'colab_ccn_star/f63a2bf84c75',
           'colab_ccn_defaults', 'ccn_baseline_score', 'ccn_default_score', 'ccn_default_extra',
           'ccn_default_morphometry', 'speed_defaults', 'ccn_class_morphology', 'ccn_size_recall']
PAPER_DATA = ['figures_final/valid/statistics.json', 'figures_final/test/statistics.json',
              'figures_final/test_constant_rule/statistics.json']
DATA_SUFFIXES = {'.json', '.csv', '.gz', '.yaml', '.txt'}
PRIVATE = re.compile('|'.join([re.escape(Path.home().name), r'[\w.]+@[\w.]+\.\w+', r'[A-Z]:[\\/]+Users']))


def closure(entry):
    tools = ROOT / 'tools'
    names, seen, todo = {p.stem for p in tools.glob('*.py')}, set(), list(entry)
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        for node in ast.walk(ast.parse((tools / f'{module}.py').read_text(encoding='utf-8'))):
            found = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            todo += [m.split('.')[0] for m in found if m.split('.')[0] in names]
    return sorted(seen)


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def main():
    if OUT.exists():                                                  # keep .git and the files written by hand
        for path in OUT.iterdir():
            if path.name not in ('.git', 'README.md', 'LICENSE', '.gitignore', 'requirements.txt', 'CITATION.cff'):
                shutil.rmtree(path) if path.is_dir() else path.unlink()
    copied, skipped = [], []
    tools = closure(ENTRY)
    outside = {p.stem for p in (ROOT / 'tools').glob('*.py')} - set(tools)
    for package in PACKAGES:
        for path in sorted((ROOT / package).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py', '.json', '.yaml', '.txt'}:
                if path.suffix == '.py' and outside & set(re.findall(r'^\s*(?:import|from)\s+(\w+)',
                                                                     path.read_text(encoding='utf-8'), re.M)):
                    skipped.append(path)                              # test of a script that is not in the repository
                    continue
                copied.append(path)
    copied += [ROOT / 'tools' / f'{name}.py' for name in tools] + [ROOT / 'tools' / 'make_release.py']
    copied += [ROOT / name for name in NOTEBOOKS] + [ROOT / 'paper' / 'tools' / name for name in PAPER_TOOLS]
    copied += [ROOT / 'paper' / name for name in PAPER_DATA]
    for item in RESULTS:
        source = ROOT / 'results_v4' / item
        for path in ([source] if source.is_file() else sorted(source.rglob('*'))):
            if path.is_file():
                (copied if path.suffix in DATA_SUFFIXES else skipped).append(path)
    private = []
    for path in copied:
        copy(path, OUT / path.relative_to(ROOT))
        if path.suffix in {'.py', '.ipynb', '.json', '.yaml', '.txt', '.csv'} and path.stat().st_size < 5e6:
            hits = PRIVATE.findall(path.read_text(encoding='utf-8', errors='replace'))
            if hits:
                private.append((path.relative_to(ROOT).as_posix(), sorted(set(hits))))
    size = sum(p.stat().st_size for p in copied)
    print(f'{len(copied)} files, {size / 1e6:.1f} MB -> {OUT}')
    print(f'left out (tests of scripts not included; non-data files of the result folders): {len(skipped)} files',
          sorted({p.suffix for p in skipped}))
    print('files with a user name, e-mail address or home path:', len(private))
    for name, hits in private:
        print('  ', name, hits)


if __name__ == '__main__':
    main()
