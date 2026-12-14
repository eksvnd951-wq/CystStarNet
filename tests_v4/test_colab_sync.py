"""Local end of the Drive chain: staging, progress from history files, watch exits, verified fetch."""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from cyststar_v4 import colab_sync as cs

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def write_history(path, epochs, ap50=None, every=5):
    """Engine-style history: AP50 only on evaluation epochs, '' elsewhere (csv.DictWriter restval)."""
    rows = [{'epoch': epoch, 'loss': 1 / epoch} for epoch in range(1, epochs + 1)]
    for row in rows:
        if ap50 and (row['epoch'] == 1 or row['epoch'] % every == 0):
            row.update(ap50(row['epoch']))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def heartbeat(run_root, time, **status):
    write_json(run_root / cs.HEARTBEAT, {'stage': 'Step 2 OOF seed42 fold0', 'error': None, 'error_time': None,
                                         'bundle_sha256': None, 'seeds': [42], 'base_epochs': 90,
                                         'refiner_epochs': 40, 'time': time, **status})


def write_bundle(run_root, files, sha=None):
    """The notebook's last cell: the zip, then '<sha256>  results_v4_bundle.zip' (``sha`` fakes a stale one)."""
    with zipfile.ZipFile(run_root / cs.BUNDLE, 'w') as archive:
        for name, text in files.items():
            archive.writestr(zipfile.ZipInfo(name, (2026, 11, 5, 0, 0, 0)), text)
    digest = hashlib.sha256((run_root / cs.BUNDLE).read_bytes()).hexdigest()
    (run_root / (cs.BUNDLE + '.sha256')).write_text(f'{sha or digest}  {cs.BUNDLE}\n', encoding='utf-8')
    return digest


class DriveTests(unittest.TestCase):
    def test_picks_the_signed_in_account_that_holds_the_project(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            os.environ.pop('CYST_DRIVE', None)
            g, h = Path(tmp) / 'G', Path(tmp) / 'H'
            (g / '내 드라이브').mkdir(parents=True)
            (h / 'My Drive').mkdir(parents=True)
            self.assertEqual(cs.default_drive([g]), g / '내 드라이브')  # a single account is used as is
            self.assertIsNone(cs.default_drive([g, h]))  # two accounts, neither holds the project
            (h / 'My Drive' / cs.DRIVE_FOLDER).mkdir()
            self.assertEqual(cs.default_drive([g, h]), h / 'My Drive')
            (g / '내 드라이브' / cs.DRIVE_FOLDER).mkdir()
            self.assertIsNone(cs.default_drive([g, h]))  # both hold it: the caller must say which
            os.environ['CYST_DRIVE'] = str(g)
            self.assertEqual(cs.default_drive([h]), g)


class StageTests(unittest.TestCase):
    def test_code_zip_is_reproducible_and_unchanged_files_are_not_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            workspace = tmp / 'workspace'
            for item in cs.CODE_ITEMS:
                path = workspace / item
                if path.suffix == '.json':
                    write_json(path, {'n_folds': 3})
                else:
                    (path / '__pycache__').mkdir(parents=True)
                    (path / 'module.py').write_text('x = 1\n', encoding='utf-8')
                    (path / '__pycache__' / 'module.cpython-311.pyc').write_bytes(b'\0')
            (workspace / 'NOTES.md').write_text('notes', encoding='utf-8')
            (workspace / cs.NOTEBOOK).write_text('{}', encoding='utf-8')
            data = tmp / 'Nematode.v27i.yolov12.zip'
            data.write_bytes(b'dataset')
            drive = tmp / 'drive'

            folder, first = cs.stage(drive, data, workspace)
            self.assertEqual(folder, drive / cs.DRIVE_FOLDER)
            self.assertTrue(all(entry['copied'] for entry in first.values()))
            with zipfile.ZipFile(folder / cs.CODE_ZIP) as archive:
                names = archive.namelist()
            self.assertTrue({'cyststar_v4/module.py', 'results_v4/folds.json'} <= set(names))
            self.assertNotIn('NOTES.md', names)
            self.assertFalse([name for name in names if '__pycache__' in name])
            self.assertEqual(names, sorted(names))

            _, second = cs.stage(drive, data, workspace)
            self.assertFalse(any(entry['copied'] for entry in second.values()))
            self.assertEqual(second[cs.CODE_ZIP]['sha256'], first[cs.CODE_ZIP]['sha256'])

            (workspace / 'cyststar_v4' / 'module.py').write_text('x = 2\n', encoding='utf-8')
            _, third = cs.stage(drive, data, workspace)
            self.assertEqual({name: entry['copied'] for name, entry in third.items()},
                             {cs.CODE_ZIP: True, data.name: False, cs.NOTEBOOK: False})

    def test_other_project_folder_and_notebook(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            workspace = tmp / 'workspace'
            for item in cs.CODE_ITEMS:
                path = workspace / item
                if path.suffix == '.json':
                    write_json(path, {'n_folds': 3})
                else:
                    path.mkdir(parents=True)
                    (path / 'module.py').write_text('x = 1\n', encoding='utf-8')
            (workspace / 'Other.ipynb').write_text('{}', encoding='utf-8')
            data = tmp / 'CCN-4-full.zip'
            data.write_bytes(b'dataset')
            folder, report = cs.stage(tmp / 'drive', data, workspace, folder_name='CCN_Tiling', notebook='Other.ipynb')
            self.assertEqual(folder, tmp / 'drive' / 'CCN_Tiling')
            self.assertEqual(set(report), {cs.CODE_ZIP, 'CCN-4-full.zip', 'Other.ipynb'})

    def test_missing_required_item_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, 'notebook asserts'):
                cs.build_code_zip(tmp, Path(tmp) / 'code.zip')


class StatusTests(unittest.TestCase):
    def test_fold_phases_and_best_ap50(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            heartbeat(run, time=1000.)
            write_json(run / 'results_v4' / 'folds.json', {'n_folds': 3})
            write_json(run / 'results_v4' / 'reproduce_v3.json', {'passed': True, 'n_checks': 40, 'n_failed': 0})
            seed = run / 'oof' / 'seed42'
            write_json(seed / 'fold0' / 'oof_candidates' / 'manifest.json', {'complete': True, 'n_rows': 1234})
            write_history(seed / 'fold1' / 'base' / 'base_history.csv', 37,
                          lambda epoch: {'base_mask_AP50': .7 if epoch in (30, 35) else .5})
            snap = cs.snapshot(run, now=1000. + 120)
            self.assertEqual(snap['heartbeat_age_minutes'], 2)
            self.assertEqual(snap['oof']['seed42/fold0'], {'phase': 'done', 'candidates': 1234})
            fold1 = snap['oof']['seed42/fold1']
            self.assertEqual((fold1['phase'], fold1['epoch'], fold1['of']), ('base', 37, 90))
            self.assertEqual(fold1['best_ap50'], {'base': (.7, 30)})  # first epoch at the maximum, as the engine keeps
            self.assertEqual(snap['oof']['seed42/fold2'], {'phase': 'waiting'})
            text = '\n'.join(cs.format_status(snap))
            self.assertIn('Step 0 gate: passed', text)
            self.assertIn('seed42/fold1: base 37/90 (best AP50 base 0.700@30)', text)

            write_history(seed / 'fold1' / 'base' / 'base_history.csv', 90)
            self.assertEqual(cs.snapshot(run)['oof']['seed42/fold1']['phase'], 'refiner_cache')
            write_history(seed / 'fold1' / 'refiner_history.csv', 12,
                          lambda epoch: {'refined_mask_AP50': .74, 'plain_refined_mask_AP50': .73})
            state = cs.snapshot(run)['oof']['seed42/fold1']
            self.assertEqual((state['phase'], state['epoch'], state['of']), ('refiner', 12, 40))
            self.assertEqual(set(state['best_ap50']), {'refined', 'plain_refined'})
            write_history(seed / 'fold1' / 'refiner_history.csv', 40)
            self.assertEqual(cs.snapshot(run)['oof']['seed42/fold1']['phase'], 'candidates')

    def test_step3_rows_done_and_in_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            heartbeat(run, 1000., stage='Step 3 D-pre')
            step3 = run / 'step3' / 'seed42'
            write_json(step3 / 'D' / 'result.json', {'name': 'D', 'valid': {'mask_AP50': .8123}})
            (step3 / 'D-pre').mkdir(parents=True)
            (step3 / 'D-pre' / 'history.csv').write_text('epoch,loss,valid_AP50\n0,,0.8089\n1,0.4,0.8101\n2,0.3,\n',
                                                         encoding='utf-8')
            (step3 / 'E').mkdir()
            (step3 / 'E' / 'history.csv').write_text('epoch,lo', encoding='utf-8')   # half synced
            snap = cs.snapshot(run, now=1060.)
            self.assertEqual(snap['step3']['seed42/D'], {'done': True, 'ap50': .8123})
            self.assertEqual(snap['step3']['seed42/D-pre'], {'done': False, 'epoch': 2, 'best': (.8101, 1)})
            line = cs.progress_line(snap)
            self.assertIn('Step 3 rows done 1', line)
            self.assertIn('seed42/D-pre epoch 2 (valid AP50 0.8101@1)', line)
            self.assertTrue(any('step3/seed42/D: done, valid AP50 0.8123' in text for text in cs.format_status(snap)))

    def test_yolo_runs_epochs_and_best_mask_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            heartbeat(run, time=1000., yolo_epochs=100)
            path = run / 'yolo' / 'full1280' / 'results.csv'
            path.parent.mkdir(parents=True)
            rows = ['                  epoch, metrics/mAP50(M), metrics/mAP50-95(M)']
            rows += [f'{e}, 0.5, {v}' for e, v in ((1, .21), (2, .35), (3, .30))]
            path.write_text('\n'.join(rows) + '\n', encoding='utf-8')
            (run / 'yolo' / 'tiles1024').mkdir()
            snap = cs.snapshot(run, now=1060.)
            self.assertEqual(snap['yolo']['full1280'], {'epoch': 3, 'best': (.35, 2)})
            self.assertEqual(snap['yolo']['tiles1024'], {'epoch': 0, 'best': None})
            self.assertIn('YOLO full1280 epoch 3/100 (best mask mAP50-95 0.3500@2)', cs.progress_line(snap))

    def test_cyststarnet_arms_report_base_then_refiner(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            heartbeat(run, time=1000., base_epochs=100, refiner_epochs=40)
            base = run / 'star' / 'A_merged' / 'base' / 'base_history.csv'
            base.parent.mkdir(parents=True)
            base.write_text('epoch,loss,base_mask_AP50\n1,3.1,0.40\n2,2.9,\n5,2.5,0.61\n', encoding='utf-8')
            (run / 'star' / 'B_twoclass').mkdir(parents=True)
            snap = cs.snapshot(run, now=1060.)
            self.assertEqual(snap['star']['A_merged']['phase'], 'base')
            self.assertEqual(snap['star']['B_twoclass'], {'phase': 'waiting'})
            self.assertIn('CystStarNet A_merged base 5/100 (best AP50 base 0.610@5)', cs.progress_line(snap))
            (base.parent / 'base_config.json').write_text('{"base_epochs": 50}', encoding='utf-8')   # the arm's own budget
            self.assertIn('CystStarNet A_merged base 5/50 ', cs.progress_line(cs.snapshot(run, now=1060.)))
            (run / 'star' / 'A_merged' / 'refiner_history.csv').write_text(
                'epoch,loss,prior_refined_mask_AP50\n1,0.9,0.66\n', encoding='utf-8')
            snap = cs.snapshot(run, now=1060.)
            self.assertIn('CystStarNet A_merged refiner 1/40', cs.progress_line(snap))
            self.assertTrue(any('CystStarNet B_twoclass: waiting' in line for line in cs.format_status(snap)))

    def test_missing_or_half_synced_files_do_not_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertTrue(cs.format_status(cs.snapshot(run))[-1].startswith('heartbeat: none'))
            (run / cs.HEARTBEAT).write_text('{"stage": "te', encoding='utf-8')
            self.assertIsNone(cs.snapshot(run)['heartbeat'])
            (run / 'history.csv').write_text('epoch,loss\n1,0.5\n2.', encoding='utf-8')
            self.assertIsNone(cs.read_history(run / 'history.csv'))


class WatchTests(unittest.TestCase):
    def run_watch(self, run, script, **kwargs):
        """Run ``watch`` on a fake clock; ``script.pop(0)(now)`` changes the files before each next poll."""
        now, log = [10_000.], []

        def sleep(seconds):
            now[0] += seconds
            if script:
                script.pop(0)(now[0])
        result = cs.watch(run, run / 'local', interval=60, log=log.append, sleep=sleep, clock=lambda: now[0],
                          **kwargs)
        return result, log

    def test_disconnect_ends_the_watch_only_after_a_live_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            heartbeat(run, time=10_000. - 3600)  # dead runtime of an earlier session: wait, do not exit
            (code, message), _ = self.run_watch(run, [lambda now: heartbeat(run, time=now)])
            self.assertEqual(code, 4)
            self.assertIn("no heartbeat for 16 min during 'Step 2 OOF seed42 fold0'", message)

    def test_only_errors_raised_after_the_start_end_the_watch(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            heartbeat(run, time=10_000., error='ValueError: old', error_time=9_000.)
            script = [lambda now: heartbeat(run, time=now, error='ValueError: old', error_time=9_000.),
                      lambda now: heartbeat(run, time=now, stage='Step 0 gate',
                                            error='ReproductionMismatch: AP50', error_time=now)]
            (code, message), _ = self.run_watch(run, script)
            self.assertEqual((code, message), (3, "cell failed during 'Step 0 gate': ReproductionMismatch: AP50"))

    def test_finished_bundle_is_fetched_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            digest = write_bundle(run, {'results_v4/step2_negative_report.json': '{}'})
            heartbeat(run, time=10_000., stage='done', bundle_sha256=digest)
            (code, message), _ = self.run_watch(run, [])
            self.assertEqual(code, 0)
            self.assertTrue((run / 'local' / digest[:12] / 'results_v4' / 'step2_negative_report.json').is_file())
            # The same bundle again is no news: a later watch waits for a new run instead.
            (code, _), _ = self.run_watch(run, [], start_hours=1)
            self.assertEqual(code, 5)

    def test_an_interim_bundle_is_fetched_and_a_later_disconnect_is_still_noticed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            digest = write_bundle(run, {'reports/valid_report_star.json': '{}'})
            heartbeat(run, time=10_000., stage='train yolo', bundle_sha256=digest)
            (code, _), _ = self.run_watch(run, [])
            self.assertEqual(code, 0)
            # Restarted watch: the run goes on with the same interim bundle, then the runtime dies.
            script = [lambda now: heartbeat(run, time=now, stage='train yolo', bundle_sha256=digest)]
            (code, message), _ = self.run_watch(run, script)
            self.assertEqual(code, 4)
            self.assertIn("during 'train yolo'", message)

    def test_waits_while_the_bundle_is_still_syncing(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            digest = write_bundle(run, {'a.json': '{}'}, sha='0' * 64)  # this PC still has the old .sha256
            heartbeat(run, time=10_000., stage='done', bundle_sha256=digest)
            (code, _), log = self.run_watch(run, [lambda now: write_bundle(run, {'a.json': '{}'})])
            self.assertEqual(code, 0)
            self.assertIn('older bundle', log[0])

    def test_gives_up_without_a_live_heartbeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            (code, message), log = self.run_watch(Path(tmp), [], start_hours=1)
            self.assertEqual(code, 5)
            self.assertIn('another Google account', message)
            self.assertEqual(len(log), 1)  # logged on change, not on every poll
            self.assertTrue(log[0].endswith('no heartbeat yet'))


class FetchTests(unittest.TestCase):
    def test_fetch_checks_the_hash_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp) / 'run', Path(tmp) / 'out'
            run.mkdir()
            with self.assertRaisesRegex(cs.NotReady, 'not here yet'):
                cs.fetch(run, out)
            write_bundle(run, {'environment.json': '{}'}, sha='f' * 64)
            with self.assertRaisesRegex(cs.NotReady, 'does not match'):
                cs.fetch(run, out)
            digest = write_bundle(run, {'environment.json': '{}'})
            (out / digest[:12]).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                cs.fetch(run, out)
            (out / digest[:12]).rmdir()
            target, fetched = cs.fetch(run, out)
            self.assertTrue(fetched)
            self.assertEqual(target, out / digest[:12])
            self.assertEqual(json.loads((target / cs.FETCHED).read_text(encoding='utf-8'))['sha256'], digest)
            self.assertTrue((target / cs.BUNDLE).is_file() and (target / 'environment.json').is_file())
            self.assertEqual(cs.fetch(run, out), (target, False))
            self.assertEqual([path.name for path in out.iterdir()], [digest[:12]])  # no scratch left behind

    def test_rename_race_and_transient_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp) / 'run', Path(tmp) / 'out'
            run.mkdir()
            digest = write_bundle(run, {'environment.json': '{}'})
            real_replace = os.replace

            def other_watch_first(source, destination):
                """Another watch completes the same fetch just before this rename (seen 2026-11-10)."""
                real_replace(source, destination)
                raise PermissionError(5, 'Access is denied')

            with patch('cyststar_v4.colab_sync.os.replace', side_effect=other_watch_first):
                self.assertEqual(cs.fetch(run, out, sleep=lambda s: None), (out / digest[:12], False))
            self.assertTrue((out / digest[:12] / cs.FETCHED).is_file())
            self.assertEqual([path.name for path in out.iterdir()], [digest[:12]])
            calls, slept = [], []

            def locked_twice(source, destination):
                calls.append(1)
                if len(calls) <= 2:
                    raise PermissionError(5, 'Access is denied')
                real_replace(source, destination)

            out2 = Path(tmp) / 'out2'
            with patch('cyststar_v4.colab_sync.os.replace', side_effect=locked_twice):
                self.assertEqual(cs.fetch(run, out2, sleep=slept.append), (out2 / digest[:12], True))
            self.assertEqual((len(calls), len(slept)), (3, 2))
            with patch('cyststar_v4.colab_sync.os.replace', side_effect=PermissionError(5, 'Access is denied')):
                with self.assertRaises(PermissionError):
                    cs.fetch(run, Path(tmp) / 'out3', retries=2, sleep=lambda s: None)


@unittest.skipUnless((ROOT / cs.NOTEBOOK).is_file(), 'notebook is not generated in this tree')
class NotebookContractTests(unittest.TestCase):
    def test_cells_compile_and_write_what_the_watcher_reads(self):
        notebook = json.loads((ROOT / cs.NOTEBOOK).read_text(encoding='utf-8'))
        sources = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
        for index, source in enumerate(sources):
            python = '\n'.join(line for line in source.splitlines() if not line.lstrip().startswith(('%', '!')))
            compile(python, f'notebook code cell {index}', 'exec')
        code = '\n'.join(sources)
        for token in ("'stage'", "'error'", "'error_time'", "'bundle_sha256'", "'seeds'", "'base_epochs'",
                      "'refiner_epochs'", "'time'", "'.sha256'", f"'{cs.HEARTBEAT}'", f"'{cs.BUNDLE}'",
                      f"'{cs.DRIVE_FOLDER}'", f"'{cs.RUN_DIR}'", f"'{cs.CODE_ZIP}'", f"'{cs.DATA_ZIP.name}'"):
            self.assertIn(token, code)


if __name__ == '__main__':
    unittest.main()
