"""Session grouping and group-aware fold assignment (pure Python, no torch)."""
import json
from pathlib import Path
import tempfile
import unittest

from cyststar_v4.groups import (SCHEMA, SESSION_GAP_SECONDS, assign_folds, build_folds, capture_stem,
                                check_folds, cross_split_report, held_out_file_names, load_folds,
                                parse_capture, session_groups, training_file_names, write_folds)


def _time_name(hhmmss, day='20260820'):
    return f'{day}_{hhmmss}_jpg.rf.{"0" * 32}.jpg'


class ParseTests(unittest.TestCase):
    def test_roboflow_suffix_and_extension_tag_are_ignored(self):
        self.assertEqual(capture_stem('20260820_155259_jpg.rf.75d5b0f08546318660855d184d498d50.jpg'), '20260820_155259')
        self.assertEqual(capture_stem('KakaoTalk_20260805_154412413_01_jpg.rf.2146d87b695f92f7a3a3659ce4f49c41.jpg'),
                         'KakaoTalk_20260805_154412413_01')
        self.assertEqual(capture_stem('20260820_155259.png'), '20260820_155259')

    def test_kakao_key_with_and_without_index(self):
        with_index = parse_capture('KakaoTalk_20260805_154412413_24_jpg.rf.6a53bdce98e1a6a0779dfb033b57a72c.jpg')
        without = parse_capture('KakaoTalk_20260805_154412413_jpg.rf.6a53bdce98e1a6a0779dfb033b57a72c.jpg')
        self.assertEqual(with_index['kind'], 'kakao')
        self.assertEqual(with_index['key'], 'KakaoTalk_20260805_154412413')
        self.assertEqual(without['key'], with_index['key'])
        self.assertEqual(with_index['timestamp'].microsecond, 413000)

    def test_time_stamp_and_unknown_pattern(self):
        info = parse_capture(_time_name('155259'))
        self.assertEqual((info['kind'], info['key']), ('time', None))
        self.assertEqual(info['timestamp'].strftime('%Y%m%d%H%M%S'), '20260820155259')
        for bad in ('IMG_0001.jpg', '2026082_155259.jpg', 'KakaoTalk_2026080_154412413_01.jpg', '202608201552591.jpg'):
            with self.assertRaises(ValueError):
                parse_capture(bad)


class GroupingTests(unittest.TestCase):
    def test_chain_joins_at_gap_and_breaks_beyond_it(self):
        names = [_time_name('100000'), _time_name('100200'), _time_name('100401'), _time_name('100200', day='20260821')]
        groups, kinds = session_groups(names, gap_seconds=120)
        self.assertEqual(groups[names[0]], groups[names[1]])          # exactly 120 s joins
        self.assertNotEqual(groups[names[1]], groups[names[2]])       # 121 s breaks
        self.assertNotEqual(groups[names[0]], groups[names[3]])       # other day
        self.assertEqual(groups[names[0]], 'session_20260820_100000')
        self.assertTrue(all(kind == 'time' for kind in kinds.values()))

    def test_chain_is_transitive_and_order_independent(self):
        names = [_time_name('100230'), _time_name('100000'), _time_name('100115')]
        groups, _ = session_groups(names, gap_seconds=120)
        self.assertEqual(len(set(groups.values())), 1)
        groups_reversed, _ = session_groups(list(reversed(names)), gap_seconds=120)
        self.assertEqual(groups, groups_reversed)

    def test_kakao_and_time_names_never_merge(self):
        kakao = 'KakaoTalk_20260820_100000123_01.jpg'
        timed = _time_name('100000')
        groups, kinds = session_groups([kakao, timed])
        self.assertNotEqual(groups[kakao], groups[timed])
        self.assertEqual((kinds[kakao], kinds[timed]), ('kakao', 'time'))

    def test_duplicates_and_negative_gap_rejected(self):
        with self.assertRaises(ValueError):
            session_groups([_time_name('100000'), _time_name('100000')])
        with self.assertRaises(ValueError):
            session_groups([_time_name('100000')], gap_seconds=-1)


class AssignmentTests(unittest.TestCase):
    def test_exhaustive_is_balanced_and_deterministic(self):
        sizes = {'a': (68, 10), 'b': (39, 8), 'c': (28, 6), 'd': (23, 5), 'e': (14, 3), 'f': (13, 3),
                 'g': (6, 2), 'h': (5, 2), 'i': (3, 1), 'j': (3, 1), 'k': (2, 1)}
        mapping, method = assign_folds(sizes, 3)
        self.assertEqual(method, 'exhaustive')
        self.assertEqual(mapping['a'], 0)
        totals = [sum(sizes[k][0] for k in sizes if mapping[k] == f) for f in range(3)]
        self.assertLessEqual(max(totals) - min(totals), 2)
        self.assertEqual(mapping, assign_folds(dict(reversed(list(sizes.items()))), 3)[0])

    def test_greedy_fallback_never_leaves_a_fold_empty(self):
        sizes = {f'g{i:02d}': (1 + i % 7, 1) for i in range(30)}
        mapping, method = assign_folds(sizes, 3)
        self.assertEqual(method, 'greedy_lpt')
        self.assertEqual(set(mapping.values()), {0, 1, 2})
        totals = [sum(sizes[k][0] for k in sizes if mapping[k] == f) for f in range(3)]
        self.assertLessEqual(max(totals) - min(totals), 7)

    def test_too_few_groups_or_bad_sizes_rejected(self):
        with self.assertRaises(ValueError):
            assign_folds({'a': (1, 1), 'b': (1, 1)}, 3)
        with self.assertRaises(ValueError):
            assign_folds({'a': (1, 0), 'b': (1, 1), 'c': (1, 1)}, 3)
        with self.assertRaises(ValueError):
            assign_folds({'a': (1, 1), 'b': (1, 1), 'c': (1, 1)}, 1)


class FoldTableTests(unittest.TestCase):
    def records(self):
        rows = []
        for i, hhmmss in enumerate(('100000', '100100', '100200', '110000', '110030', '120000', '130000')):
            rows.append({'file_name': _time_name(hhmmss), 'image_id': i + 1, 'n_objects': 5 + i, 'split': 'train'})
        for j in range(3):
            rows.append({'file_name': f'KakaoTalk_20260805_154412413_{j:02d}.jpg', 'image_id': 10 + j, 'n_objects': 4, 'split': 'train'})
        rows.append({'file_name': 'KakaoTalk_20260805_154412413.jpg', 'image_id': 13, 'n_objects': 4, 'split': 'train'})
        return rows

    def test_every_image_once_and_groups_intact(self):
        folds = build_folds(self.records(), n_folds=3)
        summary = check_folds(folds, expected_file_names=[r['file_name'] for r in self.records()])
        self.assertEqual(summary['n_images'], 11)
        self.assertEqual(summary['n_groups'], 5)   # 4 time sessions + 1 kakao bundle
        kakao = folds['groups']['KakaoTalk_20260805_154412413']
        self.assertEqual(kakao['n_images'], 4)      # suffix-less file joins the bundle
        for fold in range(3):
            held, used = set(held_out_file_names(folds, fold)), set(training_file_names(folds, fold))
            self.assertFalse(held & used)
            self.assertEqual(held | used, {r['file_name'] for r in self.records()})
        self.assertEqual(sum(row['n_images'] for row in folds['folds']), 11)
        self.assertEqual(folds['schema'], SCHEMA)
        self.assertEqual(folds['session_gap_seconds'], SESSION_GAP_SECONDS)

    def test_valid_capture_bridges_a_train_gap_but_gets_no_fold(self):
        # Train captures 130 s apart are two sessions on their own; a valid photo 117 s
        # after the first and 13 s before the second makes them one camera session.
        train = [{'file_name': _time_name('151627'), 'n_objects': 3, 'split': 'train'},
                 {'file_name': _time_name('151837'), 'n_objects': 3, 'split': 'train'},
                 {'file_name': _time_name('120000'), 'n_objects': 3, 'split': 'train'},
                 {'file_name': _time_name('130000'), 'n_objects': 3, 'split': 'train'}]
        unbridged = build_folds(train, n_folds=3)
        groups = {row['file_name']: row['group'] for row in unbridged['images']}
        self.assertNotEqual(groups[_time_name('151627')], groups[_time_name('151837')])
        bridge = {'file_name': _time_name('151824'), 'split': 'valid'}
        far = {'file_name': _time_name('090000'), 'split': 'test'}
        bridged = build_folds(train, n_folds=3, bridge_records=[bridge, far])
        groups = {row['file_name']: row['group'] for row in bridged['images']}
        self.assertEqual(groups[_time_name('151627')], groups[_time_name('151837')])
        self.assertEqual(len(bridged['images']), 4)                      # bridges get no fold row
        self.assertNotIn(bridge['file_name'], {row['file_name'] for row in bridged['images']})
        key = groups[_time_name('151627')]
        self.assertEqual(bridged['groups'][key]['bridge_captures'], [bridge])
        self.assertEqual(bridged['n_bridge_captures'], {'valid': 1, 'test': 1})
        check_folds(bridged, expected_file_names=[row['file_name'] for row in train])

    def test_bridges_must_be_valid_or_test_and_unique(self):
        train = self.records()
        with self.assertRaises(ValueError):
            build_folds(train, bridge_records=[{'file_name': _time_name('235959'), 'split': 'train'}])
        with self.assertRaises(ValueError):
            build_folds(train, bridge_records=[{'file_name': train[0]['file_name'], 'split': 'valid'}])

    def test_non_train_records_refused(self):
        rows = self.records()
        rows[0]['split'] = 'valid'
        with self.assertRaises(ValueError):
            build_folds(rows)

    def test_check_detects_straddling_group_and_duplicates(self):
        folds = build_folds(self.records(), n_folds=3)
        tampered = json.loads(json.dumps(folds))
        name = tampered['groups']['KakaoTalk_20260805_154412413']['file_names'][0]
        for row in tampered['images']:
            if row['file_name'] == name:
                row['fold'] = (row['fold'] + 1) % 3
        with self.assertRaises(ValueError):
            check_folds(tampered)
        duplicated = json.loads(json.dumps(folds))
        duplicated['images'].append(dict(duplicated['images'][0]))
        with self.assertRaises(ValueError):
            check_folds(duplicated)
        with self.assertRaises(ValueError):
            check_folds(folds, expected_file_names=['missing.jpg'])

    def test_write_and_load_roundtrip(self):
        folds = build_folds(self.records(), n_folds=3)
        with tempfile.TemporaryDirectory() as directory:
            path = write_folds(folds, Path(directory) / 'results' / 'folds.json')
            loaded = load_folds(path, expected_file_names=[r['file_name'] for r in self.records()])
            self.assertEqual(loaded, folds)
            (Path(directory) / 'bad.json').write_text(json.dumps({'schema': 'other'}), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_folds(Path(directory) / 'bad.json')


class LeakageReportTests(unittest.TestCase):
    def test_nearest_train_gap_and_shared_bundles(self):
        splits = {'train': [{'file_name': _time_name('100000')}, {'file_name': 'KakaoTalk_20260805_154412413_01.jpg'}],
                  'valid': [{'file_name': _time_name('100045')}, {'file_name': 'KakaoTalk_20260805_154412413_02.jpg'}],
                  'test': [{'file_name': _time_name('103000')}]}
        report = cross_split_report(splits, gap_seconds=120)
        self.assertEqual(report['splits']['valid']['nearest_train_gap_seconds']['min'], 45)
        self.assertEqual(report['splits']['valid']['n_within_60s'], 1)
        self.assertEqual(report['splits']['test']['n_within_gap'], 0)
        self.assertEqual(report['kakao_bundles_spanning_splits'], ['KakaoTalk_20260805_154412413'])


if __name__ == '__main__':
    unittest.main()
