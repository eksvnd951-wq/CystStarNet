"""Generate CCN_Seeds_Colab.ipynb: the seven models trained again with other random seeds on a T4.

Why: every model of the manuscript was trained once, so the differences between models cannot be told apart from
run-to-run variation. Fixed before the run (nothing here depends on a test result):
- CystStarNet (configuration of the BR3 run: the same training annotations as the YOLO models) and the six YOLO
  models (s and n) are trained with seeds 1, 2 and 3; every other setting is that of the reported runs
  (CystStarNet seed 42, YOLO seed 0). The boundary refinement network is not trained again.
- ``tools/ccn_seed_runs.py`` does one model and seed per process and saves valid and test predictions; nothing is
  scored here. Scoring is on the PC with the evaluator of the final round: count thresholds chosen on valid for each
  run, test scored with them. The adopted models and the reported numbers do not change (post hoc analysis).
- Order: all models of seed 1, then seed 2, then seed 3, so an interrupted run leaves complete seeds.

Sections 1-4 (install, paths, sources, data and annotation checks) are the cells of ``make_notebook_ccn_final.py``,
so the data are those of the reported runs.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'CCN_Seeds_Colab.ipynb'

source = (HERE / 'make_notebook_ccn_final.py').read_text(encoding='utf-8')
cut = source.index('md("""\n## 5. CystStarNet')
namespace = {'__file__': str(HERE / 'make_notebook_ccn_final.py'), '__name__': 'final_prefix'}
exec(compile(source[:cut], 'make_notebook_ccn_final.py (sections 1-4)', 'exec'), namespace)
cells, md, code = namespace['cells'], namespace['md'], namespace['code']

REPLACE = [
    ("RUN_ROOT / 'predictions_final'", "RUN_ROOT / 'seed_results' / 'kernel_index'"),
    ("'environment_final.json'", "'environment_seeds.json'"),
    ("# 이번 학습: r3_yolov8s, r3_yolo11s, r3_yolo26s", "# 보고한 학습 (seed 0). 이번 학습은 runs/seeds 아래"),
]
for cell in cells[1:]:
    text = ''.join(cell['source'])
    for old, new in REPLACE:
        text = text.replace(old, new)
    cell['source'] = text.splitlines(keepends=True)
joined = ''.join(''.join(c['source']) for c in cells[1:])
for old, new in REPLACE:
    assert new in joined, f'replacement not applied: {old}'
assert 'predictions_final' not in joined and 'environment_final.json' not in joined

cells[0] = {'cell_type': 'markdown', 'metadata': {}, 'source': """# CCN 2-class — seed 반복 학습 (7개 모델 × seed 3개)

**하실 일: 런타임 유형을 T4 GPU로 두고, 런타임 > 모두 실행.** 전체 약 13시간(T4 추정: CystStarNet 72분, YOLO s 세 모델 120분, nano 세 모델 약 75분, 이것을 3회)이라 한 세션에 끝나지 않습니다. 끊기면 다시 "모두 실행"하세요. 끝난 학습은 건너뛰고, 중간이던 학습은 이어 갑니다.

하는 일:
1. **seed만 바꿔 다시 학습**: CystStarNet(BR3 설정)과 YOLO 6개 모델을 seed 1, 2, 3으로 학습합니다. 나머지 설정은 보고한 학습(CystStarNet seed 42, YOLO seed 0)과 같고, 경계 보정 네트워크는 다시 학습하지 않습니다.
2. **예측 저장**: valid와 test 예측을 저장만 합니다. 채점은 PC에서 최종 라운드와 같은 평가기로 합니다(실행마다 valid에서 개수 임계값 고정 → test 채점).
3. seed 하나가 끝날 때마다 결과 묶음을 씁니다. 채택 모델과 논문의 기존 수치는 바뀌지 않습니다(사후 분석).

`SEEDS`를 줄이면 그만큼만 합니다. seed 1 전체(7개 모델) → seed 2 → seed 3 순서입니다.
""".splitlines(keepends=True)}

md("""
## 5. seed 반복 설정
`ccn_seed_runs.py`가 모델 하나·seed 하나를 별도 프로세스로 학습하고 예측을 저장합니다.
""")
code("""
import collections, os
SEEDS = (1, 2, 3)                                            # 보고한 학습의 seed: CystStarNet 42, YOLO 0
UNITS = ('star', 'yolov8s', 'yolo11s', 'yolo26s', 'yolov8n', 'yolo11n', 'yolo26n')
SEED_RUNS = RUN_ROOT / 'seeds'                               # checkpoint (이어 하기)
SEED_OUT = RUN_ROOT / 'seed_results'                         # 예측, runs.json, 로그
SEED_OUT.mkdir(parents=True, exist_ok=True)
SCRIPT = PROJECT / 'tools' / 'ccn_seed_runs.py'
SCRIPT.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(PROJECT_DIR / 'ccn_seed_runs.py', SCRIPT)
STAR_CONFIG = BR3_DIR / 'base_config.json'
YOLO_ARGS = YOLO_PROJECT / 'r3_yolov8s' / 'args.yaml'
for path in (STAR_CONFIG, YOLO_ARGS, A_DIR / 'refiner_config.json', FINAL / 'data.yaml'):
    assert path.is_file(), f'{path}가 없습니다'
assert not set(SEEDS) & {0, 42}, '보고한 학습의 seed입니다'

def saved(unit, seed):
    \"\"\"이 모델·seed의 valid, test 예측이 모두 저장되어 있는지.\"\"\"
    folder = SEED_OUT / f'seed{seed}' / 'predictions'
    names = ([f'CSN{seed}_full_{g}_{s}' for g in ('coarse', 'refined') for s in ('valid', 'test')] if unit == 'star'
             else [f'{unit}_seed{seed}_full1280_{s}' for s in ('valid', 'test')])
    return all((folder / f'{name}.json.gz').is_file() for name in names)

def run_unit(unit, seed):
    command = [sys.executable, '-u', str(SCRIPT), '--unit', unit, '--seed', str(seed), '--data', str(FINAL),
               '--runs', str(SEED_RUNS), '--out', str(SEED_OUT), '--refiner', str(A_DIR),
               '--star-config', str(STAR_CONFIG), '--yolo-args', str(YOLO_ARGS)]
    tail = collections.deque(maxlen=40)
    with open(SEED_OUT / f'log_seed{seed}_{unit}.txt', 'a', encoding='utf-8') as log:
        process = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding='utf-8', errors='replace', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        for line in process.stdout:
            text = line.split('\\r')[-1].rstrip()                # 진행 막대는 마지막 상태만
            if not text:
                continue
            tail.append(text)
            log.write(text + '\\n')
            log.flush()
            if 'it/s]' not in text and 's/it]' not in text:
                print(text)
        code = process.wait()
    assert code == 0, f'{unit} seed {seed} 실패 (종료 코드 {code}):\\n' + '\\n'.join(tail)

def write_seed_bundle():
    \"\"\"지금까지 저장된 예측과 학습 기록을 결과 묶음으로 씁니다 (seed 하나가 끝날 때마다).\"\"\"
    archive = RUN_ROOT / 'results_v4_bundle.zip'
    temporary = archive.with_name(archive.name + '.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(SEED_OUT.glob('seed*/predictions/*.json.gz')) + sorted(SEED_OUT.glob('seed*/runs.json')):
            bundle.write(path, f'seed_results/{path.relative_to(SEED_OUT).as_posix()}')
        for path in sorted(SEED_RUNS.glob('star/seed*/base_*.*')):
            if path.suffix in ('.csv', '.json'):
                bundle.write(path, f'seeds/{path.relative_to(SEED_RUNS).as_posix()}')
        for folder in sorted(SEED_RUNS.glob('yolo/seed*')):
            for name in ('results.csv', 'args.yaml'):
                if (folder / name).is_file():
                    bundle.write(folder / name, f'seeds/yolo/{folder.name}/{name}')
        bundle.write(RUN_ROOT / 'environment_seeds.json', 'environment.json')
        bundle.writestr('seed_runs.json', json.dumps({'seeds': list(SEEDS), 'units': list(UNITS), 'saved': {
            f'{unit}|{seed}': saved(unit, seed) for seed in SEEDS for unit in UNITS}}, indent=1))
    digest = file_sha256(temporary)
    temporary.replace(archive)
    (RUN_ROOT / (archive.name + '.sha256')).write_text(f'{digest}  {archive.name}\\n', encoding='utf-8')
    STATUS.update(bundle_sha256=digest)
    write_heartbeat()
    print('결과 묶음:', archive, 'sha256', digest[:12])

print({seed: [unit for unit in UNITS if saved(unit, seed)] for seed in SEEDS}, '← 이미 끝난 것')
""")

md("""
## 6. 학습과 예측 저장
seed 1의 7개 모델 → seed 2 → seed 3. 끝난 것은 건너뜁니다. 끊기면 "모두 실행"을 다시 하세요.
""")
code("""
for seed in SEEDS:
    for unit in UNITS:
        if saved(unit, seed):
            print(f'seed {seed} {unit}: 저장된 예측이 있어 건너뜁니다.')
            continue
        STATUS['stage'] = f'seed {seed} {unit}'
        write_heartbeat()
        started = time.time()
        run_unit(unit, seed)
        assert saved(unit, seed), f'seed {seed} {unit}: 예측 파일이 없습니다'
        print(f'=== seed {seed} {unit} 끝: {(time.time() - started) / 60:.0f}분 ===')
    write_seed_bundle()
""")

md("## 7. 끝")
code("""
write_seed_bundle()
STATUS['stage'] = 'done'
write_heartbeat()
print('모든 seed가 끝났습니다. PC에서 결과 묶음을 받아 채점합니다.')
""")

notebook = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
                                         'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                         'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 0}
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('wrote', OUT, len(cells), 'cells')
