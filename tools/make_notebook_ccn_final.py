"""Generate CCN_Final_Colab.ipynb: the final round. YOLO baselines on the current labels, one valid table, test once.

Approved by the user on 2026-11-18 (three steps, in the user's words: retrain the three YOLO models on the current
train labels with the earlier settings; score BR2, BR3 and the three YOLO models on the current valid labels and fix
the count thresholds there; score the same five models once on test with those thresholds, changing nothing after).

Fixed before the run (nothing here depends on a test result):
- Primary CystStarNet model: BR2 (the model adopted on valid; BR3 did not meet the rule against it). BR3 is reported
  as the row trained on the same train labels as the YOLO models.
- Primary test answer key: the reviewed test labels (class review of 76 labels chosen by label + colour only, before
  any test scoring). The original test labels are scored too, with the same predictions and thresholds, as a
  sensitivity row.
- Primary comparison on test: BR2 against the YOLO model with the highest valid mask mAP50-95.
- Count thresholds: chosen per model on valid. Test is scored once; a saved test report is never overwritten.

Order inside the notebook: CystStarNet predictions (valid and test, saved, not scored) come before any YOLO training,
because Ultralytics training changes torch's global settings; scoring happens at the end from the saved predictions,
valid first (thresholds), then test.
"""
import json
from pathlib import Path
import sys

# valid, round-3 labels, full refined: results_v4/colab_ccn_star/0bfe5264e6de/reports/valid_report_round3.json
VALID_EXPECTED = {'BR2_full_refined': {'mask_mAP50_95': 0.7078, 'CCN_mask_AP50': 0.8690, 'FEMALE_mask_AP50': 0.9156},
                  'BR3_full_refined': {'mask_mAP50_95': 0.7049, 'CCN_mask_AP50': 0.8710, 'FEMALE_mask_AP50': 0.9175}}
PARENT = Path(__file__).resolve().parents[2]
_round3 = json.loads((PARENT / 'CCN-5-round3-labels.json').read_text(encoding='utf-8'))
_test3 = json.loads((PARENT / 'CCN-5-test3-labels.json').read_text(encoding='utf-8'))
assert _test3['round3_labels_zip_sha256'] == _round3['zip_sha256'], 'the test label zip was checked against another round-3 zip'
EXPECTED = {'label_counts': {'train': _round3['train'], 'valid': _round3['valid'], 'test': _test3['test']},
            'original_test': _test3['original_test'],
            'valid_class_changed': sum(_round3['class_changed_since_round2']['valid'].values()),
            'test_class_changed': _test3['class_changed_from_original'],
            'round3_decisions_sha256': _round3['decisions_sha256'], 'test3_decisions_sha256': _test3['decisions_sha256'],
            'round3_zip_sha256': _round3['zip_sha256'], 'test3_zip_sha256': _test3['zip_sha256']}
N_TEST_CHANGED = sum(_test3['class_changed_from_original'].values())

cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)})


def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                  'source': text.strip('\n').splitlines(keepends=True)})


md(f"""
# CCN 2-class — 최종 라운드: YOLO 재학습, valid 표, test 1회

**하실 일: 런타임 유형을 T4 GPU로 두고, 런타임 > 모두 실행.** 약 3시간 걸립니다(추정). 끊기면 다시 "모두 실행"하세요. 학습은 이어 가고, 끝난 단계는 건너뜁니다.

하는 일 (2026-11-18에 승인하신 세 단계):
1. **YOLO 세 모델 재학습**: YOLOv8s-seg, YOLO11s-seg, YOLO26s-seg를 지금 train 라벨로, 예전과 같은 설정(100 epoch)으로 학습합니다. 약 2시간.
2. **valid 표**: BR2, BR3, YOLO 세 모델을 지금 valid 라벨로 채점하고 개수 임계값을 여기서 고정합니다.
3. **test 1회**: 같은 다섯 모델을 고정한 임계값으로 한 번씩만 채점합니다. 결과를 보고 설정을 바꾸지 않습니다. 저장된 test 결과는 다시 쓰지 않습니다.

실행 전에 고정한 것:
- **대표 모델은 BR2**입니다(valid에서 채택된 모델). BR3은 YOLO와 같은 train 라벨로 학습한 행으로 함께 싣습니다.
- **대표 정답지는 검토한 test 라벨**입니다(씨스트 {_test3['test']['CCN']}, 암컷 {_test3['test']['FEMALE-CCN']}; 색과 라벨만으로 고른 76개 중 {N_TEST_CHANGED}개의 클래스를 채점 전에 바꾼 것). 같은 예측을 **원래 test 라벨**(씨스트 {_test3['original_test']['CCN']}, 암컷 {_test3['original_test']['FEMALE-CCN']})로도 채점해 나란히 싣습니다.
- **대표 비교**는 BR2와, valid mask mAP50-95가 가장 높은 YOLO 모델입니다.
- 개수 임계값은 모델마다 valid에서 고릅니다. seed는 1개입니다.

학습 라벨: BR2는 2차 train 라벨, BR3과 YOLO 세 모델은 지금 train 라벨(씨스트 {_round3['train']['CCN']:,}, 암컷 {_round3['train']['FEMALE-CCN']:,})입니다.
""")

md("## 1. 설치 (이전 노트북과 같은 줄)")
code("""
%pip -q install "ultralytics==8.4.208" "timm>=1.0,<2" "pycocotools>=2.0.7,<3" "PyYAML>=6,<7" "scipy>=1.10,<2" "matplotlib>=3.7,<4" "tqdm>=4.66,<5" "scikit-learn>=1.3,<2"
""")

md("## 2. 경로와 설정")
code("""
from pathlib import Path
DRIVE = Path('/content/drive/MyDrive')
PROJECT_DIR   = DRIVE / 'CCN_CystStarNet'
WORKSPACE_ZIP = PROJECT_DIR / 'CystStarNet_V4_workspace.zip'
DATA_ZIP      = PROJECT_DIR / 'CCN-5-reviewed.zip'           # 사진, 그리고 원래 test 라벨
ROUND3_ZIP    = PROJECT_DIR / 'CCN-5-round3-labels.zip'      # 지금 train·valid 라벨
TEST3_ZIP     = PROJECT_DIR / 'CCN-5-test3-labels.zip'       # 검토한 test 라벨
RUN_ROOT      = PROJECT_DIR / 'runs'                         # 이전 실행의 A·BR2·BR3이 여기 있음
LOCAL         = Path('/content/ccn_final')                   # 데이터 (세션마다 다시 만듦)
A_DIR         = RUN_ROOT / 'star' / 'A_merged'               # 11-12 학습분: 경계 보정기
BR2_DIR       = RUN_ROOT / 'star' / 'BR2_round2' / 'base'    # 11-16 학습분: 대표 모델 (train 라벨 2차)
BR3_DIR       = RUN_ROOT / 'star' / 'BR3_round3' / 'base'    # 11-17 학습분: 지금 train 라벨
YOLO_PROJECT  = RUN_ROOT / 'yolo'                            # 이번 학습: r3_yolov8s, r3_yolo11s, r3_yolo26s
YOLO_MODELS   = {'yolov8s': 'yolov8s-seg.pt', 'yolo11s': 'yolo11s-seg.pt', 'yolo26s': 'yolo26s-seg.pt'}
YOLO_EPOCHS, YOLO_BATCH, YOLO_SEED = 100, 8, 0               # 이전 YOLO 학습과 같음. T4에서 메모리가 부족하면 YOLO_BATCH = 4
PRIMARY  = 'BR2'                                             # 대표 모델 (실행 전에 고정)
RUN_TEST = True                                              # test 1회 채점 (2026-11-18 승인). False면 valid까지만 합니다
N_BOOT = 2000                                                # 사진 단위 부트스트랩 횟수
from google.colab import drive
drive.mount('/content/drive')
for path in (WORKSPACE_ZIP, DATA_ZIP, ROUND3_ZIP, TEST3_ZIP, A_DIR / 'base' / 'base_best.pt', A_DIR / 'refiner_prior_best.pt',
             BR2_DIR / 'base_best.pt', BR3_DIR / 'base_best.pt'):
    assert path.is_file(), f'{path}가 없습니다: 로컬 PC에서 colab_sync stage --folder CCN_CystStarNet 을 먼저 실행하세요.'
""")

md("""
## 2-b. 진행 신호 (로컬 PC 모니터링용)
`RUN_ROOT/heartbeat.json`을 60초마다 씁니다: 단계, 마지막 셀 오류, 결과 묶음 sha256. 로컬 `colab_sync watch --folder CCN_CystStarNet`이 읽습니다.
""")
code("""
import json, threading, time
RUN_ROOT.mkdir(parents=True, exist_ok=True)
HEARTBEAT = RUN_ROOT / 'heartbeat.json'
STATUS = {'stage': 'setup', 'error': None, 'error_time': None, 'bundle_sha256': None, 'yolo_epochs': YOLO_EPOCHS}
_HEARTBEAT_LOCK = threading.Lock()

def write_heartbeat():
    with _HEARTBEAT_LOCK:
        temporary = HEARTBEAT.with_name(HEARTBEAT.name + '.tmp')
        temporary.write_text(json.dumps({**STATUS, 'time': time.time()}, ensure_ascii=False), encoding='utf-8')
        temporary.replace(HEARTBEAT)

def _beat():
    while True:
        try:
            write_heartbeat()
        except OSError as error:
            print('heartbeat:', error)
        time.sleep(60)

def _after_cell(result):
    error = result.error_in_exec or result.error_before_exec
    if error is not None:
        STATUS.update(error=f'{type(error).__name__}: {error}'[:500], error_time=time.time())
    elif STATUS['error'] is not None:
        STATUS.update(error=None, error_time=None)
    try:
        write_heartbeat()
    except OSError:
        pass

if '_HEARTBEAT_THREAD' not in globals():
    _HEARTBEAT_THREAD = threading.Thread(target=_beat, daemon=True)
    _HEARTBEAT_THREAD.start()
    get_ipython().events.register('post_run_cell', _after_cell)
write_heartbeat()
print('heartbeat:', HEARTBEAT)
""")

md("## 3. 소스 풀기와 단위 테스트")
code("""
import shutil, subprocess, sys, zipfile
STATUS['stage'] = 'tests'
PROJECT = Path('/content/cyststar_v4_project')
MARKER = 'cyststar_v4/ccn_star.py'
if PROJECT.exists(): shutil.rmtree(PROJECT)
with zipfile.ZipFile(WORKSPACE_ZIP) as archive:
    names = [n for n in archive.namelist() if not n.startswith('__MACOSX/') and '__pycache__' not in n]
    markers = [n for n in names if n.endswith(MARKER)]
    assert len(markers) == 1, f'{WORKSPACE_ZIP} 안에 {MARKER}가 정확히 하나 있어야 합니다: {markers}'
    prefix = markers[0][:-len(MARKER)]
    for name in names:
        if not name.startswith(prefix) or name.endswith('/'): continue
        target = PROJECT / name[len(prefix):]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
if str(PROJECT) not in sys.path: sys.path.insert(0, str(PROJECT))
for name in list(sys.modules):
    if name.split('.')[0] in ('cyststar_v2', 'cyststar_v3', 'cyststar_v4', 'tests_v4'): del sys.modules[name]
result = subprocess.run([sys.executable, '-m', 'unittest', 'tests_v4.test_ccn_star', 'tests_v4.test_tiling',
                         'tests_v4.test_dataloader_noise', 'tests_v4.test_ccn_stats', 'tests_v4.test_ccn_yolo', '-v'],
                        cwd=PROJECT, capture_output=True, text=True)
print(result.stderr[-3000:])
assert result.returncode == 0, '단위 테스트 실패: 위 출력 확인'
from cyststar_v4 import ccn_star as cs, ccn_stats as st, ccn_yolo as cy
assert hasattr(cs, 'make_label_variant') and hasattr(st, 'paired_difference') and hasattr(cy, 'predict_images'), \\
    '코드 zip이 예전 것입니다: 로컬 PC에서 stage를 다시 하세요.'
""")

md("""
## 4. 데이터 풀기와 라벨 확인
사진은 `CCN-5-reviewed.zip`의 것입니다. train·valid 라벨은 지금 라벨(3차)로, test 라벨은 검토한 것으로 바꿉니다.
valid와 test는 윤곽이 그대로이고 클래스만 다른지 줄마다 확인합니다. 원래 test 라벨은 따로 남겨 두고 마지막에 나란히 채점합니다.
""")
code("""
import gc, hashlib
from cyststar_v2.io import safe_extract_zip
from cyststar_v4 import ccn_gallery as cg, tiling as tl, oof, dataloader_noise
import torch
dataloader_noise.install()   # PyTorch DataLoader의 무해한 'can only test a child process' 메시지만 숨깁니다(다른 오류는 그대로 표시)
STATUS['stage'] = 'data'
assert torch.cuda.is_available(), 'GPU 런타임이 아닙니다: 런타임 > 런타임 유형 변경 > T4 GPU'
print('GPU:', torch.cuda.get_device_name(0))
FULL = LOCAL / 'full'                                        # 사진 zip 그대로: 여기의 test 라벨이 원래 test 라벨

def unpack(archive, marker, target):
    \"\"\"zip을 풀어 marker 파일이 있는 폴더를 target으로 옮깁니다 (이미 있으면 그대로 둠).\"\"\"
    if (target / marker).is_file():
        return target
    scratch = LOCAL / f'_unzip_{target.name}'
    if scratch.exists(): shutil.rmtree(scratch)
    found = [p.parent for p in safe_extract_zip(archive, scratch).rglob(marker)]
    assert len(found) == 1, (archive, found)
    if target.exists(): shutil.rmtree(target)
    shutil.move(str(found[0]), target)
    return target

LOCAL.mkdir(parents=True, exist_ok=True)
unpack(DATA_ZIP, 'data.yaml', FULL)
R3_DIR = unpack(ROUND3_ZIP, 'round3_manifest.json', LOCAL / 'round3')
T3_DIR = unpack(TEST3_ZIP, 'test3_manifest.json', LOCAL / 'test3')
round3_manifest = json.loads((R3_DIR / 'round3_manifest.json').read_text(encoding='utf-8'))
test3_manifest = json.loads((T3_DIR / 'test3_manifest.json').read_text(encoding='utf-8'))
FINAL = cs.make_label_variant(FULL, LOCAL / 'final', R3_DIR / 'train' / 'labels', cs.CLASS_NAMES)   # train 라벨: 지금 것

def label_rows(path):
    return [line.split() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def replace_classes(split, new_labels):
    \"\"\"FINAL/split의 라벨을 new_labels의 것으로 바꿉니다. 윤곽과 줄 수는 원래와 같아야 하고, 바뀐 클래스 수를 돌려줍니다.\"\"\"
    names = sorted(p.name for p in (FULL / split / 'labels').glob('*.txt'))
    assert sorted(p.name for p in new_labels.glob('*.txt')) == names, f'{split} 라벨 파일 목록이 다릅니다'
    for kind in ('images', 'labels'):
        (FINAL / split / kind).mkdir(parents=True, exist_ok=True)
    for image in sorted((FULL / split / 'images').iterdir()):
        if image.suffix.lower() in tl.IMAGE_EXTENSIONS and not (FINAL / split / 'images' / image.name).exists():
            cs._link_or_copy(image, FINAL / split / 'images' / image.name)
    changed = {'0->1': 0, '1->0': 0}
    for name in names:
        old, new = label_rows(FULL / split / 'labels' / name), label_rows(new_labels / name)
        assert len(old) == len(new) and all(p[1:] == q[1:] for p, q in zip(old, new)), f'{split}/{name}: 윤곽이나 줄 수가 다릅니다'
        for p, q in zip(old, new):
            if p[0] != q[0]:
                changed[f'{p[0]}->{q[0]}'] += 1
        shutil.copyfile(new_labels / name, FINAL / split / 'labels' / name)
    return changed

valid_changed = replace_classes('valid', R3_DIR / 'valid' / 'labels')
test_changed = replace_classes('test', T3_DIR / 'test' / 'labels')

def count_labels(root, split):
    ds = cs.MultiClassCystDataset(root, split)
    classes = [int(c) for i in range(len(ds)) for c, _ in ds.gt_polygons(i)]
    return len(ds), {name: classes.count(k) for k, name in enumerate(cs.CLASS_NAMES)}

EXPECTED = __EXPECTED__
label_counts, photos = {}, {}
for split in ('train', 'valid', 'test'):
    photos[split], label_counts[split] = count_labels(FINAL, split)
    print(split, photos[split], 'photos', label_counts[split])
_, original_test = count_labels(FULL, 'test')
print('원래 test 라벨:', original_test, '| 클래스가 바뀐 라벨: valid', valid_changed, ', test', test_changed)
names_of = {split: {p.name for p in (FINAL / split / 'images').iterdir()} for split in ('train', 'valid', 'test')}
assert not (names_of['train'] & names_of['valid'] or names_of['train'] & names_of['test'] or names_of['valid'] & names_of['test']), \\
    '같은 사진이 두 split에 있습니다'

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

found = {'label_counts': label_counts, 'original_test': original_test, 'valid_class_changed': sum(valid_changed.values()),
         'test_class_changed': test_changed, 'round3_decisions_sha256': round3_manifest['decisions_sha256'],
         'test3_decisions_sha256': test3_manifest['decisions_sha256'], 'round3_zip_sha256': file_sha256(ROUND3_ZIP),
         'test3_zip_sha256': file_sha256(TEST3_ZIP)}
assert found == EXPECTED, f'라벨 zip이 이 노트북과 맞지 않습니다: {found} (기대 {EXPECTED})'
REPORTS, PREDICTIONS = RUN_ROOT / 'reports', RUN_ROOT / 'predictions_final'
REPORTS.mkdir(parents=True, exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)
SPLITS = ('valid', 'test') if RUN_TEST else ('valid',)
INDEX = PREDICTIONS / 'index.json'               # 저장한 예측이 어느 가중치의 것인지, 사진당 시간
index = json.loads(INDEX.read_text(encoding='utf-8')) if INDEX.is_file() else {'models': {}, 'seconds': {}}

def save_index():
    temporary = INDEX.with_name(INDEX.name + '.tmp')
    temporary.write_text(json.dumps(index, indent=1, default=float) + '\\n', encoding='utf-8')
    temporary.replace(INDEX)

environment = {'versions': oof.runtime_versions(), 'yolo': cy.environment(), 'gpu': torch.cuda.get_device_name(0),
               'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'source_hashes_v4': oof.v4_source_hashes(), **found, 'photos': photos}
(RUN_ROOT / 'environment_final.json').write_text(json.dumps(environment, indent=1) + '\\n', encoding='utf-8')

def write_bundle():
    \"\"\"결과 묶음을 씁니다 (이 노트북은 마지막에 한 번).\"\"\"
    STATUS['stage'] = 'bundle'
    archive = RUN_ROOT / 'results_v4_bundle.zip'
    temporary = archive.with_name(archive.name + '.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in ('final_valid.json', 'final_test.json'):
            if (REPORTS / name).is_file():
                bundle.write(REPORTS / name, f'reports/{name}')
        for path in sorted(PREDICTIONS.glob('*.json*')):
            bundle.write(path, f'predictions/{path.name}')
        for key in YOLO_MODELS:
            for name in ('results.csv', 'args.yaml', 'results.png'):
                path = YOLO_PROJECT / f'r3_{key}' / name
                if path.is_file():
                    bundle.write(path, f'yolo/r3_{key}/{name}')
        bundle.write(RUN_ROOT / 'environment_final.json', 'environment.json')
        bundle.write(R3_DIR / 'round3_manifest.json', 'data/round3_manifest.json')
        bundle.write(T3_DIR / 'test3_manifest.json', 'data/test3_manifest.json')
    digest = file_sha256(temporary)
    temporary.replace(archive)
    (RUN_ROOT / (archive.name + '.sha256')).write_text(f'{digest}  {archive.name}\\n', encoding='utf-8')
    STATUS.update(bundle_sha256=digest, stage='done')
    write_heartbeat()
    print('최종 결과 묶음:', archive, 'sha256', digest[:12])
""".replace('__EXPECTED__', repr(EXPECTED)))

md("""
## 5. CystStarNet 예측 저장 — BR2, BR3 (valid와 test, 경계 보정은 A의 prior refiner)
YOLO 학습보다 먼저 둡니다(Ultralytics 학습이 torch 전역 설정을 바꾸기 때문). 여기서는 **예측을 저장만 하고 채점하지 않습니다.**
채점은 8번(valid)과 9번(test)에서 저장된 예측으로 합니다. 같은 checkpoint의 예측이 이미 있으면 건너뜁니다. 약 25분.
""")
code("""
from cyststar_v3.engine import load_experiment
STATUS['stage'] = 'CystStarNet predictions'
write_heartbeat()
STAR = {'BR2': BR2_DIR / 'base_best.pt', 'BR3': BR3_DIR / 'base_best.pt'}
star_sha = {arm: file_sha256(path) for arm, path in STAR.items()}

def star_saved(arm, split):
    return (index['models'].get(f'{arm}|{split}', {}).get('sha256') == star_sha[arm]
            and all((PREDICTIONS / f'{arm}_full_{geometry}_{split}.json.gz').is_file() for geometry in ('coarse', 'refined')))

if all(star_saved(arm, split) for arm in STAR for split in SPLITS):
    print('저장된 CystStarNet 예측을 씁니다 (같은 checkpoint).')
else:
    _, system, _, refine_cfg, meta_a = load_experiment(A_DIR / 'base' / 'base_best.pt', A_DIR, device='cuda',
                                                       require_quality=False)
    index['A_refiner'] = meta_a['refiners']
    for split in SPLITS:
        arms, infos = {}, {}
        for arm in STAR:
            if not star_saved(arm, split):
                model, cfg_loaded, infos[arm] = cs.load_mc(STAR[arm], device='cuda')
                arms[arm] = (model, cfg_loaded, 'twoclass')
        if not arms:
            continue
        configs, seconds, n = cs.predict_split(arms, FINAL, split, system, refine_cfg, None, modes=('full',))
        for name, images in configs.items():
            cg.save_predictions(PREDICTIONS / f'{name}_{split}.json.gz', name, images, extra={'split': split})
        for arm, info in infos.items():
            index['models'][f'{arm}|{split}'] = {**{k: info[k] for k in ('epoch', 'best_epoch', 'best_ap50', 'sha256')},
                                                 'n_photos': n}
            index['seconds'][f'{arm}_full_coarse|{split}'] = seconds[f'{arm}_full_coarse'] / max(n, 1)
            index['seconds'][f'{arm}_full_refined|{split}'] = (seconds[f'{arm}_full_coarse'] + seconds[f'{arm}_full_refine']) / max(n, 1)
        save_index()
        del arms, configs
        gc.collect()
        torch.cuda.empty_cache()
    del system
    gc.collect()
    torch.cuda.empty_cache()
print({key: (value['epoch'], value['sha256'][:12]) for key, value in index['models'].items() if key.split('|')[0] in STAR})
""")

md("""
## 6. YOLOv8s-seg, YOLO11s-seg, YOLO26s-seg 학습 (지금 train 라벨, full1280, 이전 YOLO 학습과 같은 설정)
끝난 모델은 건너뛰고, 중간이면 last.pt에서 이어 갑니다. 이전 학습(`rev_*`, 1차 라벨)과 설정이 같은지 args.yaml로 비교해 출력합니다. 약 2시간.
""")
code("""
import yaml
yolo_args_different = {}
for key, weights in YOLO_MODELS.items():
    STATUS['stage'] = f'train r3_{key}'
    write_heartbeat()
    cy.train_arm('full1280', FINAL / 'data.yaml', YOLO_PROJECT, epochs=YOLO_EPOCHS, batch=YOLO_BATCH,
                 seed=YOLO_SEED, weights=weights, run_name=f'r3_{key}')
    gc.collect()
    torch.cuda.empty_cache()
    earlier, now = YOLO_PROJECT / f'rev_{key}' / 'args.yaml', YOLO_PROJECT / f'r3_{key}' / 'args.yaml'
    if earlier.is_file() and now.is_file():
        a, b = (yaml.safe_load(p.read_text(encoding='utf-8')) for p in (earlier, now))
        skip = {'data', 'name', 'save_dir', 'resume', 'model'}       # 데이터 경로와 실행 이름, 이어 하기 표시만 다를 수 있음
        yolo_args_different[key] = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b))
                                    if k not in skip and a.get(k) != b.get(k)}
        print(f'r3_{key}: 이전 학습(rev_{key})과 다른 설정:', yolo_args_different[key] or '없음')
    else:
        yolo_args_different[key] = 'args.yaml not found'
        print(f'r3_{key}: args.yaml이 없어 이전 학습과 설정을 비교하지 못했습니다.')
""")

md("""
## 7. YOLO 예측 저장 — 세 모델 (valid와 test)
CystStarNet과 같은 방식(원본 사진 단위, 점수 하한 0.001, 사진당 300개)입니다. 여기서도 **저장만 하고 채점하지 않습니다.**
""")
code("""
STATUS['stage'] = 'YOLO predictions'
write_heartbeat()
for key in YOLO_MODELS:
    path = YOLO_PROJECT / f'r3_{key}' / 'weights' / 'best.pt'
    sha = file_sha256(path)
    for split in SPLITS:
        target = PREDICTIONS / f'{key}_full1280_{split}.json.gz'
        if index['models'].get(f'{key}|{split}', {}).get('sha256') == sha and target.is_file():
            print(key, split, '저장된 예측을 씁니다 (같은 가중치).')
            continue
        images, seconds = cy.predict_images(path, FINAL, split, 'full1280')
        cg.save_predictions(target, f'{key}_full1280', images, extra={'split': split, 'weights': str(path)})
        index['models'][f'{key}|{split}'] = {'sha256': sha, 'n_photos': len(images),
                                             'ultralytics_best_epoch_row': cy.best_row(path.parent.parent)}
        index['seconds'][f'{key}_full1280|{split}'] = seconds
        save_index()
    gc.collect()
    torch.cuda.empty_cache()
""")

md("""
## 8. valid 표 — 다섯 모델, 지금 valid 라벨. 개수 임계값을 여기서 고정합니다
저장된 예측을 같은 평가기(원본 사진 단위 COCO segm·bbox, maxDets 100)로 채점합니다. BR2·BR3의 값이 11-17 실행과 같은지도 확인합니다.
""")
code("""
STATUS['stage'] = 'valid table'
write_heartbeat()
NAMES = list(cs.CLASS_NAMES)
METRICS = ('mAP50_95', 'mAP50', 'CCN_AP50', 'FEMALE-CCN_AP50')
MAIN = ['BR2_full_refined', 'BR3_full_refined'] + [f'{key}_full1280' for key in YOLO_MODELS]     # 다섯 모델
EXTRA = ['BR2_full_coarse', 'BR3_full_coarse']                                                   # 경계 보정 전 (참고 행)
TRAINED_ON = {'BR2': 'train labels of round 2', 'BR3': 'current train labels (round 3)',
              **{key: 'current train labels (round 3)' for key in YOLO_MODELS}}
PRIMARY_CONFIG = f'{PRIMARY}_full_refined'
assert PRIMARY_CONFIG in MAIN, PRIMARY

def answer_key(root, split):
    ds = cs.MultiClassCystDataset(root, split)
    return {r['file_name']: ds.gt_polygons(i) for i, r in enumerate(ds.records)}

def evaluate(split, key, thresholds=None):
    \"\"\"모든 구성을 정답지 key로 채점합니다. thresholds가 None이면 개수 임계값을 여기서 고릅니다(valid에서만).\"\"\"
    assert thresholds is not None or split == 'valid', '개수 임계값은 valid에서만 고릅니다'
    chosen = {} if thresholds is None else thresholds
    loaded, reports, counted = {}, {}, {}
    for config in MAIN + EXTRA:
        _, images = cg.load_predictions(PREDICTIONS / f'{config}_{split}.json.gz')
        assert sorted(im['file'] for im in images) == sorted(key), f'{config}: {split} 사진 목록이 라벨과 다릅니다'
        for im in images:
            im['gt'] = key[im['file']]
        images = sorted(images, key=lambda im: im['file'])
        report = tl.coco_evaluate(images, NAMES, max_dets=100)
        report['agnostic'] = tl.coco_evaluate(tl.merge_classes(images), ['object'], max_dets=100)
        if thresholds is None:
            chosen[config] = tl.count_thresholds(images, NAMES)
        report['counts'] = tl.count_errors(images, NAMES, chosen[config])
        report['count_thresholds_chosen_on_this_split'] = thresholds is None
        report.update(split=split, config=config, n_photos=len(images),
                      seconds_per_photo=round(index['seconds'][f'{config}|{split}'], 3))
        tally = {'found': 0, 'on a female label': 0, 'on no label': 0}
        for im in images:
            rows, _ = cg.match(cg.counted(im['dets'], chosen[config]), im['gt'], im['height'], im['width'])
            for r in rows:
                if int(r['cls']) == 0:
                    tally['found' if r['outcome'] == 'correct' else 'on a female label' if r['outcome'] == 'swapped' else 'on no label'] += 1
        loaded[config], reports[config], counted[config] = images, report, tally
    n = len(key)
    terms = {config: st.per_image_terms(loaded[config], len(NAMES)) for config in MAIN}
    points = {config: st.summary(t, range(n), NAMES) for config, t in terms.items()}
    boot = st.bootstrap(terms, n, NAMES, n_boot=N_BOOT)
    intervals = {config: {m: {'value': points[config][m], 'ci95': list(st.interval(boot[config][m]))} for m in METRICS}
                 for config in MAIN}
    paired = {f'{PRIMARY_CONFIG} - {config}': {m: st.paired_difference(boot[PRIMARY_CONFIG][m], boot[config][m],
                                                                        points[PRIMARY_CONFIG][m], points[config][m])
                                               for m in METRICS}
              for config in MAIN if config != PRIMARY_CONFIG}
    rows = sorted((cy.summary_row(config, report) for config, report in reports.items()), key=lambda row: -row['mask_mAP50_95'])
    return {'split': split, 'n_photos': n, 'rows': rows, 'reports': reports, 'count_thresholds': chosen,
            'counted_cyst_detections': counted, 'photo_bootstrap': intervals, 'paired_photo_bootstrap': paired}

def show(result, title):
    print(title)
    print(f"{'config':20s} {'mask50':>7s} {'mask75':>7s} {'mask50-95':>9s} {'box50-95':>8s} {'CCN50':>6s} {'F50':>6s} {'agn50-95':>8s} {'CCN MAE':>7s} {'F MAE':>6s} {'s/photo':>7s}  센 씨스트: 맞음 / 암컷 라벨 위 / 라벨 없는 자리")
    for r in result['rows']:
        t = result['counted_cyst_detections'][r['config']]
        print(f"{r['config']:20s} {r['mask_mAP50']:7.4f} {r['mask_mAP75']:7.4f} {r['mask_mAP50_95']:9.4f} {r['box_mAP50_95']:8.4f} {r['CCN_mask_AP50']:6.4f} "
              f"{r['FEMALE_mask_AP50']:6.4f} {r['agnostic_mask_mAP50_95']:8.4f} {r['CCN_count_MAE']:7.2f} {r['FEMALE_count_MAE']:6.2f} "
              f"{r['seconds_per_photo']:7.2f}  {t['found']} / {t['on a female label']} / {t['on no label']}")
    for name, q in result['paired_photo_bootstrap'].items():
        print(f'  {name}: ' + ', '.join(f"{m} {q[m]['difference']:+.4f} [{q[m]['ci95'][0]:+.4f}, {q[m]['ci95'][1]:+.4f}]" for m in METRICS))

final_valid = evaluate('valid', answer_key(FINAL, 'valid'))
thresholds = json.loads(json.dumps(final_valid['count_thresholds']))          # 여기서 고정: test에는 이 값만 씁니다
row_of = {r['config']: r for r in final_valid['rows']}
BEST_YOLO = max((f'{key}_full1280' for key in YOLO_MODELS), key=lambda config: row_of[config]['mask_mAP50_95'])
VALID_EXPECTED = __VALID_EXPECTED__
reproduction = {config: {k: round(row_of[config][k] - v, 4) for k, v in expected.items()} for config, expected in VALID_EXPECTED.items()}
final_valid.update(primary_model=PRIMARY_CONFIG, best_yolo_on_valid=BEST_YOLO, trained_on=TRAINED_ON, label_counts=label_counts,
                   models={key: value for key, value in index['models'].items() if key.endswith('|valid')},
                   A_refiner=index.get('A_refiner'), yolo_args_different_from_earlier_runs=yolo_args_different,
                   reproduction_of_2026_11_17={'expected': VALID_EXPECTED, 'difference': reproduction},
                   n_boot=N_BOOT, seeds={'CystStarNet': 42, 'YOLO': YOLO_SEED},
                   evaluator='cyststar_v4.tiling.coco_evaluate (whole photo, maxDets 100)',
                   note='valid is the selection split (epochs, count thresholds and the adopted model were chosen on it), so '
                        'these numbers are optimistic; they are not the performance claim. One training seed each. The YOLO '
                        'rows are trained on the round-3 train labels, as BR3; BR2 on the round-2 train labels.')
(REPORTS / 'final_valid.json').write_text(json.dumps(final_valid, indent=1, default=float, ensure_ascii=False) + '\\n', encoding='utf-8')
show(final_valid, f"valid ({final_valid['n_photos']}장, 지금 라벨)")
print('11-17 실행과의 차이 (BR2, BR3):', reproduction, '→',
      '일치' if all(abs(v) < .002 for d in reproduction.values() for v in d.values()) else '차이 있음: 보고에 적습니다')
print('개수 임계값 (여기서 고정):', thresholds)
print('대표 모델:', PRIMARY_CONFIG, '| valid에서 가장 높은 YOLO:', BEST_YOLO)
""".replace('__VALID_EXPECTED__', repr(VALID_EXPECTED)))

md("""
## 9. test — 한 번만
위에서 고정한 임계값으로, 저장된 test 예측을 두 정답지로 채점합니다: **검토한 test 라벨(대표)**과 **원래 test 라벨(나란히)**.
결과가 이미 저장되어 있으면 다시 채점하지 않고 저장된 것을 보여 줍니다. 모델·임계값·라벨이 저장된 것과 다르면 멈춥니다.
""")
code("""
FINAL_TEST = REPORTS / 'final_test.json'
if not RUN_TEST:
    print('RUN_TEST = False: test는 채점하지 않습니다.')
else:
    STATUS['stage'] = 'test (once)'
    write_heartbeat()
    test_key = json.loads(json.dumps({
        'weights_sha256': {arm: index['models'][f'{arm}|test']['sha256'] for arm in list(STAR) + list(YOLO_MODELS)},
        'count_thresholds': thresholds, 'test3_zip_sha256': file_sha256(TEST3_ZIP),
        'primary_model': PRIMARY_CONFIG, 'best_yolo_on_valid': BEST_YOLO}))
    if FINAL_TEST.is_file():
        final_test = json.loads(FINAL_TEST.read_text(encoding='utf-8'))
        assert final_test['key'] == test_key, \\
            f'test는 이미 다른 모델·임계값·라벨로 한 번 채점되었습니다. 다시 채점하지 않습니다: {FINAL_TEST}'
        print('저장된 test 결과를 씁니다 (같은 모델·임계값·라벨로 이미 한 번 채점함):', final_test['scored'])
    else:
        final_test = {'key': test_key, 'scored': time.strftime('%Y-%m-%d %H:%M:%S'),
                      'primary_model': PRIMARY_CONFIG, 'primary_answer_key': 'reviewed_labels',
                      'primary_comparison': f'{PRIMARY_CONFIG} - {BEST_YOLO}',
                      'reviewed_labels': evaluate('test', answer_key(FINAL, 'test'), thresholds),
                      'original_labels': evaluate('test', answer_key(FULL, 'test'), thresholds),
                      'label_counts': {'reviewed_labels': label_counts['test'], 'original_labels': original_test},
                      'test_class_changed': test_changed, 'trained_on': TRAINED_ON,
                      'models': {key: value for key, value in index['models'].items() if key.endswith('|test')},
                      'n_boot': N_BOOT, 'seeds': {'CystStarNet': 42, 'YOLO': YOLO_SEED},
                      'evaluator': 'cyststar_v4.tiling.coco_evaluate (whole photo, maxDets 100)',
                      'note': 'Scored once, with the count thresholds chosen on valid. Fixed before the run: the primary '
                              'model, the primary answer key (reviewed labels) and the primary comparison (the YOLO model '
                              'with the highest valid mask mAP50-95). The reviewed test labels differ from the original ones '
                              'only in the class of the listed number of labels; the review candidates came from labels and '
                              'measured colour, never from a detection model, and the review was done before any test '
                              'scoring. Unlike train and valid, the test labels got no additions of unlabelled objects, so '
                              'detections on unlabelled objects count as false positives for every model. One training '
                              'seed each; BR2 was trained on the round-2 train labels, the other four on the round-3 ones.'}
        temporary = FINAL_TEST.with_name(FINAL_TEST.name + '.tmp')
        temporary.write_text(json.dumps(final_test, indent=1, default=float, ensure_ascii=False) + '\\n', encoding='utf-8')
        temporary.replace(FINAL_TEST)
    show(final_test['reviewed_labels'], f"test ({final_test['reviewed_labels']['n_photos']}장) — 검토한 라벨 (대표)")
    show(final_test['original_labels'], f"test ({final_test['original_labels']['n_photos']}장) — 원래 라벨 (나란히)")
    print('대표 비교:', final_test['primary_comparison'])
""")

md("## 10. 결과 묶음 저장 (로컬 PC가 자동으로 받음)")
code("""
write_bundle()
""")

nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
                                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 0}
out = Path(__file__).resolve().parent.parent / (sys.argv[1] if len(sys.argv) > 1 else 'CCN_Final_Colab.ipynb')
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print(out, len(cells), 'cells')
