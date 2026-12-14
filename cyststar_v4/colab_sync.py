"""Local end of the Roboflow -> Drive -> Colab -> monitor -> local chain.

Google Drive for Desktop, signed in with the account Colab mounts, mirrors ``/content/drive/MyDrive`` on
this PC (``<letter>:\\내 드라이브``; every signed-in account gets its own letter), so the notebook and this
module only exchange plain files in one Drive folder, ``CystStarNetV4``:

- ``stage``  builds the code zip (identical bytes for an unchanged tree, so it is not uploaded again)
  and copies it, the Roboflow export zip and the notebook into the folder.
- ``status`` summarises ``runs/``: the notebook heartbeat (stage, last cell error; rewritten every 60 s)
  and the ``*_history.csv`` files the V2/V3 engines rewrite after every epoch of each fold.
- ``watch``  polls until a person is needed: bundle complete and fetched (exit 0), a cell failed
  (exit 3), the heartbeat stopped (runtime gone, exit 4), or no live heartbeat appeared (exit 5).
- ``fetch``  copies ``results_v4_bundle.zip`` off Drive, checks it against the sha256 the notebook
  wrote and unpacks it into ``results_v4/colab/<sha256[:12]>``.

Standard library only (plus ``cyststar_v2.io``), so a watch that runs for hours never imports torch.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import string
import sys
import tempfile
import time
import zipfile

from cyststar_v2.io import safe_extract_zip

WORKSPACE = Path(__file__).resolve().parent.parent
DRIVE_FOLDER = 'CystStarNetV4'
RUN_DIR = 'runs'
CODE_ZIP = 'CystStarNet_V4_workspace.zip'
NOTEBOOK = 'CystStarNetV4_Colab.ipynb'
DATA_ZIP = WORKSPACE.parent / 'Nematode.v27i.yolov12.zip'
BUNDLE = 'results_v4_bundle.zip'
HEARTBEAT = 'heartbeat.json'
FETCHED = 'FETCHED.json'
# Exactly what the notebook's source cell asserts (docs stay out, so editing notes never re-uploads the zip).
CODE_ITEMS = ('cyststar_v2', 'cyststar_v3', 'cyststar_v4', 'tests_v2', 'tests', 'tests_v4', 'results_v4/folds.json')
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
STALE_MINUTES = 15


class NotReady(RuntimeError):
    """The bundle or its sha256 has not fully reached this PC yet (Drive still syncing)."""


def default_drive(roots=None):
    """My Drive of the signed-in account that holds ``CystStarNetV4``; CYST_DRIVE overrides.

    A single signed-in account is used as is. With several, only the one already holding the project
    folder is chosen; otherwise None, so the caller must name the Colab account's drive (--drive).
    """
    if os.environ.get('CYST_DRIVE'):
        return Path(os.environ['CYST_DRIVE'])
    if roots is None:
        roots = [Path(f'{letter}:/') for letter in string.ascii_uppercase]
    drives = [root / name for root in roots for name in ('내 드라이브', 'My Drive') if (root / name).is_dir()]
    holding = [drive for drive in drives if (drive / DRIVE_FOLDER).is_dir()]
    if len(holding) == 1:
        return holding[0]
    return drives[0] if len(drives) == 1 else None


def sha256_file(path):
    # cyststar_v3.engine has the same helper but imports torch.
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build_code_zip(workspace, out_path):
    """Zip what the notebook asserts, without caches; sorted entries with fixed time stamps."""
    workspace = Path(workspace)
    files = set()
    for item in CODE_ITEMS:
        path = workspace / item
        if not path.exists():
            raise FileNotFoundError(f'{path} is missing; the notebook asserts it')
        files.update([path] if path.is_file() else
                     (p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts))
    with zipfile.ZipFile(out_path, 'w') as archive:
        for name, path in sorted((p.relative_to(workspace).as_posix(), p) for p in files):
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return Path(out_path)


def copy_if_changed(source, target):
    """Copy through a temporary name unless ``target`` already holds the same bytes; (sha256, copied)."""
    source, target = Path(source), Path(target)
    digest = sha256_file(source)
    if target.is_file() and target.stat().st_size == source.stat().st_size and sha256_file(target) == digest:
        return digest, False
    partial = target.with_name(target.name + '.partial')
    shutil.copyfile(source, partial)
    os.replace(partial, target)
    return digest, True


def stage(drive, data_zip=DATA_ZIP, workspace=WORKSPACE, folder_name=DRIVE_FOLDER, notebook=NOTEBOOK, extra=()):
    """Put the code zip, the dataset export and the notebook into ``<drive>/<folder_name>`` (default CystStarNetV4)."""
    folder = Path(drive) / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    report = {}
    with tempfile.TemporaryDirectory() as scratch:
        code_zip = build_code_zip(workspace, Path(scratch) / CODE_ZIP)
        for source in (code_zip, Path(data_zip), Path(workspace) / notebook, *(Path(e) for e in extra)):
            digest, copied = copy_if_changed(source, folder / source.name)
            report[source.name] = {'sha256': digest, 'bytes': source.stat().st_size, 'copied': copied}
    return folder, report


def _read_json(path):
    """Parsed JSON, or None while the file is absent or only partly synced."""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def read_history(path):
    """Last epoch and best AP50 (value, epoch) per mode of an engine ``*_history.csv``; None if unreadable."""
    try:
        with open(path, newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        best = {}
        for key in (rows[0] if rows else ()):
            if key.endswith('_mask_AP50'):
                scored = [(float(row[key]), int(row['epoch'])) for row in rows if row[key]]
                if scored:  # first epoch reaching the maximum, as the engines select
                    best[key[:-len('_mask_AP50')]] = max(scored, key=lambda pair: pair[0])
        return {'epoch': int(rows[-1]['epoch']), 'best_ap50': best} if rows else None
    except (OSError, csv.Error, KeyError, TypeError, ValueError):
        return None


def fold_status(fold_dir, base_epochs, refiner_epochs):
    """Phase of one OOF fold: base -> refiner_cache -> refiner -> candidates -> done."""
    fold_dir = Path(fold_dir)
    manifest = _read_json(fold_dir / 'oof_candidates' / 'manifest.json')
    if manifest and manifest.get('complete'):
        return {'phase': 'done', 'candidates': manifest.get('n_rows')}
    for phase, name, epochs, after in (('refiner', 'refiner_history.csv', refiner_epochs, 'candidates'),
                                       ('base', 'base/base_history.csv', base_epochs, 'refiner_cache')):
        history = read_history(fold_dir / name)
        if history:
            finished = epochs is not None and history['epoch'] >= int(epochs)
            return {'phase': after if finished else phase, **history, 'of': epochs}
    return {'phase': 'waiting'}


def step3_status(run_root):
    """Step 3 rows under ``step3/seed*/<row>/``: finished (valid AP50 from result.json) or epochs so far."""
    root = Path(run_root) / 'step3'
    rows = {}
    if not root.is_dir():
        return rows
    for row_dir in sorted(p for seed in root.glob('seed*') if seed.is_dir() for p in seed.iterdir() if p.is_dir()):
        name = f'{row_dir.parent.name}/{row_dir.name}'
        result = _read_json(row_dir / 'result.json')
        if isinstance(result, dict) and isinstance(result.get('valid'), dict):
            rows[name] = {'done': True, 'ap50': result['valid'].get('mask_AP50')}
            continue
        try:
            with open(row_dir / 'history.csv', newline='', encoding='utf-8') as stream:
                history = list(csv.DictReader(stream))
            scored = [(float(r['valid_AP50']), int(r['epoch'])) for r in history if r.get('valid_AP50')]
            rows[name] = {'done': False, 'epoch': int(history[-1]['epoch']) if history else 0,
                          'best': max(scored, key=lambda pair: pair[0]) if scored else None}
        except (OSError, csv.Error, KeyError, TypeError, ValueError):
            rows[name] = {'done': False, 'epoch': None, 'best': None}
    return rows


def yolo_status(run_root):
    """Ultralytics runs under ``yolo/<arm>/results.csv``: epochs done and best mask mAP50-95 (value, epoch)."""
    root = Path(run_root) / 'yolo'
    arms = {}
    if not root.is_dir():
        return arms
    for arm in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            with open(arm / 'results.csv', newline='', encoding='utf-8') as stream:
                rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(stream)]
        except (OSError, csv.Error):
            arms[arm.name] = {'epoch': 0, 'best': None}
            continue
        scored = []
        for row in rows:
            try:
                scored.append((float(row['metrics/mAP50-95(M)']), int(float(row['epoch']))))
            except (KeyError, TypeError, ValueError):
                pass
        arms[arm.name] = {'epoch': len(rows), 'best': max(scored, key=lambda pair: pair[0]) if scored else None}
    return arms


def star_status(run_root, base_epochs=None, refiner_epochs=None):
    """CystStarNet CCN arms under ``star/<arm>/``: base, then (arm A) refiner, from the engines' history CSVs."""
    root = Path(run_root) / 'star'
    arms = {}
    if not root.is_dir():
        return arms
    for arm in sorted(p for p in root.iterdir() if p.is_dir()):
        state = {'phase': 'waiting'}
        for phase, name, epochs in (('refiner', 'refiner_history.csv', refiner_epochs),
                                    ('base', 'base/base_history.csv', base_epochs)):
            history = read_history(arm / name)
            if history:
                if phase == 'base':        # arms have their own budgets (B 100, B2 50); the trainer records each
                    epochs = (_read_json(arm / 'base' / 'base_config.json') or {}).get('base_epochs') or epochs
                state = {'phase': phase, **history, 'of': epochs}
                break
        arms[arm.name] = state
    return arms


def _yolo_line(arms, epochs=None):
    parts = []
    for name, state in arms.items():
        best = f" (best mask mAP50-95 {state['best'][0]:.4f}@{state['best'][1]})" if state['best'] else ''
        parts.append(f"YOLO {name} epoch {state['epoch']}/{epochs or '?'}{best}")
    return ', '.join(parts)


def _step3_line(rows):
    done = [name for name, state in rows.items() if state['done']]
    parts = [f'Step 3 rows done {len(done)}']
    for name, state in rows.items():
        if not state['done']:
            best = f" (valid AP50 {state['best'][0]:.4f}@{state['best'][1]})" if state.get('best') else ''
            parts.append(f"{name} epoch {state['epoch'] if state['epoch'] is not None else '?'}{best}")
    return ', '.join(parts)


def snapshot(run_root, now=None, fallback_beat=None):
    """Everything ``status`` and ``watch`` read, from plain files under ``run_root``.

    ``fallback_beat`` stands in while heartbeat.json is unreadable (a rewrite still syncing).
    """
    run_root = Path(run_root)
    now = time.time() if now is None else now
    beat = _read_json(run_root / HEARTBEAT)
    if not isinstance(beat, dict) or 'time' not in beat:
        beat = fallback_beat
    plan = beat or {}
    folds = _read_json(run_root / 'results_v4' / 'folds.json')
    reference = _read_json(run_root / 'results_v4' / 'reproduce_v3.json')
    n_folds = int(folds['n_folds']) if folds else 0
    oof = {f'seed{seed}/fold{fold}': fold_status(run_root / 'oof' / f'seed{seed}' / f'fold{fold}',
                                                 plan.get('base_epochs'), plan.get('refiner_epochs'))
           for seed in plan.get('seeds', ()) for fold in range(n_folds)}
    return {'run_root': str(run_root), 'heartbeat': beat,
            'heartbeat_age_minutes': None if beat is None else (now - float(beat['time'])) / 60,
            'reference': None if reference is None else
            {key: reference.get(key) for key in ('passed', 'n_checks', 'n_failed')},
            'oof': oof, 'step2_report': (run_root / 'results_v4' / 'step2_negative_report.json').is_file(),
            'step3': step3_status(run_root), 'yolo': yolo_status(run_root),
            'star': star_status(run_root, plan.get('base_epochs'), plan.get('refiner_epochs'))}


def _phase(state):
    phase = state['phase']
    if phase == 'done':
        return f"done ({state['candidates']} candidates)"
    if phase in ('base', 'refiner'):
        best = ', '.join(f'{mode} {value:.3f}@{epoch}' for mode, (value, epoch) in state['best_ap50'].items())
        return f"{phase} {state['epoch']}/{state['of'] or '?'}" + (f' (best AP50 {best})' if best else '')
    return {'refiner_cache': 'building refiner patch cache', 'candidates': 'writing OOF candidates'}.get(phase, phase)


def progress_line(snap):
    """One line that changes only when the run moves (no ages), for the watch log."""
    beat = snap['heartbeat']
    if beat is None:
        return 'no heartbeat yet'
    parts = [f"stage '{beat.get('stage')}'"]
    if snap['reference'] is not None:
        parts.append('Step 0 gate ' + ('passed' if snap['reference']['passed'] else 'FAILED'))
    parts += [f'{name} {_phase(state)}' for name, state in snap['oof'].items()]
    if snap.get('step3'):
        parts.append(_step3_line(snap['step3']))
    if snap.get('yolo'):
        parts.append(_yolo_line(snap['yolo'], beat.get('yolo_epochs')))
    parts += [f'CystStarNet {name} {_phase(state)}' for name, state in snap.get('star', {}).items()]
    if beat.get('error'):
        parts.append(f"error: {beat['error']}")
    if beat.get('bundle_sha256'):
        parts.append(f"bundle {beat['bundle_sha256'][:12]}")
    return ' | '.join(parts)


def format_status(snap):
    beat, reference = snap['heartbeat'], snap['reference']
    lines = [f"run root: {snap['run_root']}"]
    if beat is None:
        return lines + ['heartbeat: none (not started yet, or Colab mounted another Google account)']
    lines.append(f"heartbeat: {snap['heartbeat_age_minutes']:.0f} min ago, stage '{beat.get('stage')}'")
    if beat.get('error'):
        lines.append(f"last cell error: {beat['error']}")
    lines.append('Step 0 gate: ' + ('not yet' if reference is None else
                                    f"{'passed' if reference['passed'] else 'FAILED'} "
                                    f"({reference['n_failed']} of {reference['n_checks']} checks failed)"))
    lines += [f'  {name}: {_phase(state)}' for name, state in snap['oof'].items()]
    lines.append('Step 2 report: ' + ('written' if snap['step2_report'] else 'not yet'))
    for name, state in snap.get('step3', {}).items():
        if state['done']:
            lines.append(f"  step3/{name}: done, valid AP50 {state['ap50']:.4f}")
        else:
            best = f", best valid AP50 {state['best'][0]:.4f}@{state['best'][1]}" if state.get('best') else ''
            lines.append(f"  step3/{name}: epoch {state['epoch']}{best}")
    if snap.get('yolo'):
        lines.append('  ' + _yolo_line(snap['yolo'], beat.get('yolo_epochs')))
    lines += [f'  CystStarNet {name}: {_phase(state)}' for name, state in snap.get('star', {}).items()]
    lines.append('bundle: ' + (beat['bundle_sha256'][:12] if beat.get('bundle_sha256') else 'not yet'))
    return lines


def fetch(run_root, out_root, expected=None, retries=5, retry_seconds=2., sleep=time.sleep):
    """Copy the bundle off Drive, check its sha256 and unpack it into ``out_root/<sha256[:12]>``.

    Returns (folder, fetched_now). Raises NotReady while the zip or its .sha256 is still syncing. When the
    final rename fails because the same bundle is already in place (another watch), returns (folder, False).
    """
    run_root, out_root = Path(run_root), Path(out_root)
    try:
        recorded = (run_root / (BUNDLE + '.sha256')).read_text(encoding='utf-8').split()[0]
    except (OSError, IndexError) as error:
        raise NotReady(f'{BUNDLE}.sha256 not here yet ({error})') from None
    if expected is not None and recorded != expected:
        raise NotReady(f'{BUNDLE}.sha256 still names an older bundle')
    target = out_root / recorded[:12]
    if (target / FETCHED).is_file():
        return target, False
    if target.exists():
        raise FileExistsError(f'{target} exists without {FETCHED}; move it away and fetch again')
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_root) as scratch:
        copy = Path(scratch) / BUNDLE
        try:
            shutil.copyfile(run_root / BUNDLE, copy)
        except OSError as error:
            raise NotReady(f'{BUNDLE} not readable yet ({error})') from None
        if sha256_file(copy) != recorded:
            raise NotReady(f'{BUNDLE} does not match its sha256 yet')
        unpacked = safe_extract_zip(copy, Path(scratch) / 'unpacked')
        shutil.move(str(copy), unpacked / BUNDLE)
        (unpacked / FETCHED).write_text(json.dumps({'sha256': recorded, 'source': str(run_root / BUNDLE),
                                                    'fetched': time.strftime('%Y-%m-%d %H:%M:%S')},
                                                   indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        for attempt in range(max(1, int(retries))):
            try:
                os.replace(unpacked, target)
                break
            except OSError:
                # Windows refuses the rename while a scanner holds a new file, and when another watch of the
                # same run got there first (2026-11-10: two watches raced and the second one crashed).
                done = _read_json(target / FETCHED)
                if isinstance(done, dict) and done.get('sha256') == recorded:
                    return target, False
                if attempt >= int(retries) - 1:
                    raise
                sleep(retry_seconds)
    return target, True


def watch(run_root, out_root, interval=60., stale_minutes=STALE_MINUTES, start_hours=72., log=print,
          sleep=time.sleep, clock=time.time):
    """Poll until a person is needed; return (exit code, message).

    Only what happens after the watch starts ends it: an older error, a dead runtime or a bundle that
    was already fetched waits for a live heartbeat instead. Exit 5 after ``start_hours`` without one.
    """
    started = last_live = clock()
    alive, beat, logged = False, None, None
    while True:
        now = clock()
        snap = snapshot(run_root, now, fallback_beat=beat)
        beat = snap['heartbeat']
        line = progress_line(snap)
        if beat and beat.get('bundle_sha256'):
            try:
                target, fetched = fetch(run_root, out_root, expected=beat['bundle_sha256'])
                if fetched:
                    return 0, f'bundle fetched and verified: {target}'
            except NotReady as reason:
                line += f' | waiting: {reason}'
        if line != logged:
            log(time.strftime('%m-%d %H:%M ', time.localtime(now)) + line)
            logged = line
        fresh = beat is not None and (now - float(beat['time'])) / 60 <= stale_minutes
        if fresh:
            alive, last_live = True, now
        if beat and beat.get('error') and float(beat.get('error_time') or 0) >= started:
            return 3, f"cell failed during '{beat.get('stage')}': {beat['error']}"
        # An interim bundle (stage not 'done') leaves the run going, so a later silence still counts.
        if alive and not fresh and not (beat.get('bundle_sha256') and beat.get('stage') == 'done'):
            minutes = (now - float(beat['time'])) / 60
            return 4, (f"no heartbeat for {minutes:.0f} min during '{beat.get('stage')}': Colab runtime "
                       'probably disconnected; re-run the notebook from the top (finished stages are skipped)')
        if now - last_live > start_hours * 3600:
            return 5, (f'no live heartbeat for {start_hours:g} h under {run_root}: not started, '
                       'or Colab mounted another Google account than this PC')
        sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local end of the Roboflow -> Drive -> Colab -> local chain.')
    parser.add_argument('command', choices=('stage', 'status', 'watch', 'fetch'))
    parser.add_argument('--drive', type=Path, default=default_drive(),
                        help="My Drive of the Colab account in Drive for Desktop, e.g. 'H:/내 드라이브' "
                             '(default: the only account, or the one holding CystStarNetV4; env CYST_DRIVE)')
    parser.add_argument('--data', type=Path, default=DATA_ZIP, help='stage: dataset export zip (Roboflow)')
    parser.add_argument('--folder', default=DRIVE_FOLDER, help='Drive folder of the project (default CystStarNetV4)')
    parser.add_argument('--notebook', default=NOTEBOOK, help='stage: notebook file in the workspace')
    parser.add_argument('--extra', type=Path, action='append', default=[],
                        help='stage: another file to put in the Drive folder (repeatable), e.g. a label zip')
    parser.add_argument('--out', type=Path, default=WORKSPACE / 'results_v4' / 'colab', help='fetch/watch: local folder')
    parser.add_argument('--interval', type=float, default=60., help='watch: seconds between polls')
    parser.add_argument('--stale-minutes', type=float, default=STALE_MINUTES)
    parser.add_argument('--start-hours', type=float, default=72., help='watch: give up without a live heartbeat')
    args = parser.parse_args(argv)
    if args.drive is None:
        parser.error("cannot tell which Drive for Desktop account Colab uses; pass --drive '<letter>:/내 드라이브'")
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')  # cell errors may carry characters a cp949 console lacks
    run_root = args.drive / args.folder / RUN_DIR
    if args.command == 'stage':
        folder, report = stage(args.drive, args.data, folder_name=args.folder, notebook=args.notebook, extra=args.extra)
        for name, entry in report.items():
            print(f"{folder / name}: {'uploaded' if entry['copied'] else 'unchanged'}, "
                  f"{entry['bytes']:,} bytes, sha256 {entry['sha256'][:12]}")
        return report
    if args.command == 'status':
        print('\n'.join(format_status(snapshot(run_root))))
        return None
    if args.command == 'fetch':
        target, fetched = fetch(run_root, args.out)
        print(f"{'fetched' if fetched else 'already fetched'}: {target}")
        return target
    code, message = watch(run_root, args.out, args.interval, args.stale_minutes, args.start_hours,
                          log=lambda line: print(line, flush=True))
    print(message, flush=True)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
