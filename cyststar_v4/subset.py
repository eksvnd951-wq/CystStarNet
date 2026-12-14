"""Index subsets of a ``CystDataset`` that keep the V2/V3 training contracts.

A fold detector must be trained with the unchanged V2 engine on a strict subset
of the train split. The subset keeps the parent's split/training flags, records,
``read_raw`` and ``__getitem__`` behaviour (so image_ids never change) and
derives its own fingerprint from the parent fingerprint plus the member file
names, so every checkpoint and cache records exactly which images were seen.
"""
from __future__ import annotations

import hashlib
import json

from torch.utils.data import Dataset

SUBSET_SCHEMA = 'cyststar_v4-subset-v1'


def subset_fingerprint(parent_fingerprint, file_names, split):
    payload = {'schema': SUBSET_SCHEMA, 'parent': str(parent_fingerprint), 'split': str(split),
               'file_names': sorted(file_names)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


class SubsetDataset(Dataset):
    def __init__(self, parent, file_names):
        names = list(file_names)
        if len(names) != len(set(names)):
            raise ValueError('Subset file names must be unique')
        lookup = {record['file_name']: index for index, record in enumerate(parent.records)}
        missing = sorted(set(names) - set(lookup))
        if missing:
            raise ValueError(f'Subset names absent from the parent dataset: {missing[:5]}')
        if not names:
            raise ValueError('Subset must contain at least one image')
        self.parent = parent
        self.indices = sorted(lookup[name] for name in names)   # parent order keeps image_ids stable
        self.file_names = [parent.records[i]['file_name'] for i in self.indices]
        self.split = parent.split
        self.training = bool(getattr(parent, 'training', False))
        self.cfg = getattr(parent, 'cfg', {})
        self.root = getattr(parent, 'root', None)
        self.records = [parent.records[i] for i in self.indices]
        self._fingerprint = subset_fingerprint(parent.fingerprint, self.file_names, self.split)

    @property
    def fingerprint(self):
        return self._fingerprint

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.parent[self.indices[index]]

    def read_raw(self, index):
        return self.parent.read_raw(self.indices[index])

    def to_coco(self):
        coco = self.parent.to_coco()
        keep = {int(record['image_id']) for record in self.records}
        images = [image for image in coco['images'] if int(image['id']) in keep]
        annotations = [ann for ann in coco['annotations'] if int(ann['image_id']) in keep]
        metadata = {**coco.get('metadata', {}), 'dataset_fingerprint': self.fingerprint,
                    'parent_fingerprint': self.parent.fingerprint, 'subset_schema': SUBSET_SCHEMA,
                    'n_subset_images': len(images)}
        return {**coco, 'images': images, 'annotations': annotations, 'metadata': metadata}
