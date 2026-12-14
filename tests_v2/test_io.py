import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from cyststar_v2.io import safe_extract_zip, write_json, find_dataset_root


class IOTests(unittest.TestCase):
    def test_zip_dataset_and_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'dataset.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('sample/data.yaml', 'nc: 1\nnames: [CCN]\n')
                z.writestr('sample/train/images/', '')
            extracted = safe_extract_zip(archive, root / 'extracted')
            self.assertEqual(find_dataset_root(extracted), str(extracted / 'sample'))
            write_json(root / 'result.json', {'text': 'CCN', 'value': .5})
            self.assertEqual(json.loads((root / 'result.json').read_text()), {'text': 'CCN', 'value': .5})
            with self.assertRaises(ValueError):
                write_json(root / 'nan.json', {'value': float('nan')})

    def test_traversal_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for filename in ('../escaped.txt', '/tmp/absolute_cyststar_v2.txt'):
                archive = root / 'bad.zip'
                with zipfile.ZipFile(archive, 'w') as z:
                    z.writestr(filename, 'bad')
                with self.assertRaisesRegex(ValueError, 'Unsafe ZIP'):
                    safe_extract_zip(archive, root / 'extracted')
            info = zipfile.ZipInfo('link')
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            with zipfile.ZipFile(root / 'link.zip', 'w') as z:
                z.writestr(info, '../escaped.txt')
            with self.assertRaisesRegex(ValueError, 'Unsafe ZIP'):
                safe_extract_zip(root / 'link.zip', root / 'extracted')
            self.assertFalse((root / 'escaped.txt').exists())


if __name__ == '__main__':
    unittest.main()
