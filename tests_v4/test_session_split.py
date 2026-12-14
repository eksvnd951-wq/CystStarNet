"""Session split of a new collection, name parsing for phone/Drive file names, and export restructuring."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from cyststar_v4.groups import parse_capture, session_groups
from cyststar_v4 import session_split as ss


def records_for(sessions):
    """sessions: list of (date, start 'HHMMSS', n_images, objects_per_image); 30 s apart inside a session."""
    rows = []
    for date, start, count, objects in sessions:
        base = datetime.strptime(date + start, '%Y%m%d%H%M%S')
        for i in range(count):
            stamp = base.timestamp() + 30 * i
            name = f"Resized_{datetime.fromtimestamp(stamp):%Y%m%d_%H%M%S}.JPG"
            rows.append({'file_name': name, 'n_objects': objects, 'per_class': {'0': objects}})
    return rows


class ParseTests(unittest.TestCase):
    def test_phone_and_drive_names(self):
        for name, stamp in (('Resized_20260902_144327.JPG', '20260902144327'),
                            ('Resized_20260902_094824(1).JPG', '20260902094824'),
                            ('Resized(1788501749154)_Resized_20260903_153828.JPG', '20260903153828'),
                            ('IMG_20260904_142021.jpg', '20260904142021'),
                            ('20260820_155259_jpg.rf.75d5b0f08546318660855d184d498d50.jpg', '20260820155259')):
            info = parse_capture(name)
            self.assertEqual((info['kind'], info['timestamp'].strftime('%Y%m%d%H%M%S')), ('time', stamp), name)
        with self.assertRaisesRegex(ValueError, 'several different'):
            parse_capture('20260902_144327_vs_20260903_101010.jpg')
        with self.assertRaises(ValueError):
            parse_capture('IMG_0001.jpg')

    def test_explicit_timestamps_for_unstamped_names(self):
        stamps = {'IMG_0001.jpg': datetime(2026, 9, 2, 10, 0, 0), 'IMG_0002.jpg': datetime(2026, 9, 2, 10, 1, 0)}
        groups, kinds = session_groups(list(stamps) + ['20260902_100130.jpg'], timestamps=stamps)
        self.assertEqual(len(set(groups.values())), 1)
        self.assertTrue(all(kind == 'time' for kind in kinds.values()))


class AssignTests(unittest.TestCase):
    SESSIONS = [('20260902', '090000', 12, 10), ('20260902', '110000', 8, 14), ('20260902', '140000', 15, 9),
                ('20260903', '100000', 10, 12), ('20260903', '150000', 6, 20), ('20260904', '093000', 9, 11),
                ('20260904', '130000', 7, 8), ('20260914', '140000', 11, 10), ('20260914', '162000', 5, 16)]

    def test_exhaustive_balance_groups_intact_and_deterministic(self):
        records = records_for(self.SESSIONS)
        result = ss.assign_splits(records)
        self.assertEqual(result['assignment_method'], 'exhaustive')
        self.assertEqual(result['weight'], 'objects')
        for split, target in result['target_fractions'].items():
            self.assertAlmostEqual(result['achieved'][split]['fraction'], target, delta=.06, msg=split)
        ss.check_splits(result)
        self.assertGreater(result['min_gap_between_splits_seconds'], 120)
        self.assertEqual(result, ss.assign_splits(list(reversed(records))))

    def test_holdout_date_goes_to_test_only(self):
        result = ss.assign_splits(records_for(self.SESSIONS), holdout_dates=['2026-09-14'])
        test_dates = {date for group in result['groups'].values() if group['split'] == 'test' for date in group['dates']}
        self.assertIn('2026-09-14', test_dates)
        for group in result['groups'].values():
            if '2026-09-14' in group['dates']:
                self.assertEqual(group['split'], 'test')
        with self.assertRaisesRegex(ValueError, 'not present'):
            ss.assign_splits(records_for(self.SESSIONS), holdout_dates=['2030-01-01'])

    def test_many_groups_use_local_search_and_images_weight_before_annotation(self):
        sessions = [('20260902', f'{8 + k // 4:02d}{(k % 4) * 15:02d}00', 3 + k % 5, 5 + (k * 7) % 11) for k in range(20)]
        records = records_for(sessions)
        result = ss.assign_splits(records)
        self.assertEqual(result['assignment_method'], 'greedy_local_search')
        for split, target in result['target_fractions'].items():
            self.assertAlmostEqual(result['achieved'][split]['fraction'], target, delta=.03, msg=split)
        unannotated = [{**record, 'n_objects': None} for record in records]
        self.assertEqual(ss.assign_splits(unannotated)['weight'], 'images')

    def test_too_few_sessions_refused(self):
        with self.assertRaisesRegex(ValueError, 'cannot fill'):
            ss.assign_splits(records_for(self.SESSIONS[:2]))

    def test_balance_classes_spreads_each_class(self):
        # class 0 sits in a few sessions only, so balancing the object total alone can starve a split of it
        sessions = [('20260902', '090000', 10, 0, 12), ('20260902', '110000', 8, 6, 6), ('20260902', '140000', 12, 1, 10),
                    ('20260903', '100000', 6, 8, 2), ('20260903', '150000', 9, 0, 14), ('20260904', '093000', 7, 5, 5),
                    ('20260904', '130000', 10, 1, 11), ('20260914', '140000', 5, 9, 1), ('20260914', '162000', 8, 2, 9)]
        records = []
        for date, start, count, a, b in sessions:
            base = datetime.strptime(date + start, '%Y%m%d%H%M%S')
            for i in range(count):
                name = f"Resized_{datetime.fromtimestamp(base.timestamp() + 30 * i):%Y%m%d_%H%M%S}.JPG"
                records.append({'file_name': name, 'n_objects': a + b, 'per_class': {'0': a, '1': b}})
        totals = {c: sum(r['per_class'][c] for r in records) for c in ('0', '1')}

        def worst(result):
            return max(abs(result['achieved'][s]['per_class'].get(c, 0) / totals[c] - result['target_fractions'][s])
                       for s in ss.SPLITS for c in totals)
        plain = ss.assign_splits(records)
        balanced = ss.assign_splits(records, balance_classes=True)
        self.assertFalse(plain['balance_classes'])
        self.assertTrue(balanced['balance_classes'])
        self.assertLess(worst(balanced), worst(plain))
        ss.check_splits(balanced)
        self.assertEqual(balanced, ss.assign_splits(list(reversed(records)), balance_classes=True))
        with self.assertRaisesRegex(ValueError, 'per-class'):
            ss.assign_splits([{**r, 'n_objects': None, 'per_class': None} for r in records], balance_classes=True)


class ExportTests(unittest.TestCase):
    def make_export(self, root, records):
        """A Roboflow-like export with its own random split folders."""
        root = Path(root)
        root.mkdir(parents=True)
        (root / 'data.yaml').write_text("names: ['cyst', 'female']\nnc: 2\n", encoding='utf-8')
        for i, record in enumerate(records):
            split = ('train', 'valid', 'test')[i % 3]
            (root / split / 'images').mkdir(parents=True, exist_ok=True)
            (root / split / 'labels').mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (8, 6), (200, 200, 200)).save(root / split / 'images' / record['file_name'])
            lines = ['0 0.1 0.1 0.2 0.1 0.2 0.2'] * record['n_objects'] + ['1 0.5 0.5 0.6 0.5 0.6 0.6']
            (root / split / 'labels' / (Path(record['file_name']).stem + '.txt')).write_text('\n'.join(lines) + '\n',
                                                                                             encoding='utf-8')
        return root

    @staticmethod
    def tree_hash(root):
        digest = hashlib.sha256()
        for path in sorted(Path(root).rglob('*')):
            if path.is_file():
                digest.update(str(path.relative_to(root)).encode())
                digest.update(path.read_bytes())
        return digest.hexdigest()

    def test_pooled_export_is_resplit_by_session_and_source_untouched(self):
        records = records_for(AssignTests.SESSIONS[:5])
        with tempfile.TemporaryDirectory() as directory:
            source = self.make_export(Path(directory) / 'export', records)
            before = self.tree_hash(source)
            pooled = ss.collect_yolo_export(source)
            self.assertEqual(len(pooled), len(records))
            self.assertEqual(pooled[0]['per_class'], {'0': pooled[0]['n_objects'] - 1, '1': 1})
            result = ss.assign_splits(pooled)
            counts = ss.restructure_export(source, result, Path(directory) / 'by_session')
            self.assertEqual(self.tree_hash(source), before)
            self.assertEqual(counts, {split: result['achieved'][split]['images'] for split in ss.SPLITS})
            for row in result['images']:
                self.assertTrue((Path(directory) / 'by_session' / row['split'] / 'images' / row['file_name']).exists())
            yaml_text = (Path(directory) / 'by_session' / 'data.yaml').read_text(encoding='utf-8')
            self.assertIn('names: ["cyst", "female"]', yaml_text)
            with self.assertRaises(FileExistsError):
                ss.restructure_export(source, result, Path(directory) / 'by_session')

    def test_cli_with_exif_fallback(self):
        records = records_for(AssignTests.SESSIONS[:4])
        with tempfile.TemporaryDirectory() as directory:
            images = Path(directory) / 'originals'
            images.mkdir()
            for record in records:
                Image.new('RGB', (8, 6)).save(images / record['file_name'])
            Image.new('RGB', (8, 6)).save(images / 'IMG_0001.JPG')
            with patch('cyststar_v4.session_split.exif_timestamp', return_value=datetime(2026, 9, 2, 9, 1, 0)):
                result = ss.main(['--images', str(images), '--out', str(Path(directory) / 'splits.json'), '--exif'])
            unstamped = next(row for row in result['images'] if row['file_name'] == 'IMG_0001.JPG')
            first = next(row for row in result['images'] if row['file_name'].startswith('Resized_20260902_0900'))
            self.assertEqual(unstamped['group'], first['group'])
            self.assertEqual(result['weight'], 'images')
            self.assertEqual(json.loads((Path(directory) / 'splits.json').read_text(encoding='utf-8'))['schema'], ss.SCHEMA)


if __name__ == '__main__':
    unittest.main()
