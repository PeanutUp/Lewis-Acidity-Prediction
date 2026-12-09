"""Load FIA49k arrays and batch free-acid structures."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .prepare import checksum


def content_fingerprint(path):
    """Hash array contents independently of the NPZ container."""
    digest = hashlib.sha256()
    dtypes = {'N': '<i4', 'Z': '<i2', 'R': '<f4', 'y': '<f8', 'center_index': '<i4'}
    with np.load(path, allow_pickle=False) as data:
        for key in ('mol_id', 'N', 'Z', 'R', 'y', 'split', 'center_index'):
            digest.update((key + '\0').encode())
            values = data[key]
            digest.update(str(tuple(values.shape)).encode())
            if key in {'mol_id', 'split'}:
                for value in values:
                    encoded = str(value).encode('utf-8')
                    digest.update(len(encoded).to_bytes(8, 'little'))
                    digest.update(encoded)
            else:
                digest.update(np.ascontiguousarray(values, dtype=dtypes[key]).tobytes())
    return digest.hexdigest()


def split_indices(labels):
    labels = np.asarray(labels)
    names = {'train', 'validate', 'test', *(f'test_{i}' for i in range(2, 7))}
    if not set(labels) <= names:
        raise ValueError('Unknown official split label')
    result = {name: np.flatnonzero(labels == name) for name in sorted(set(labels))}
    if not len(result.get('train', [])) or not len(result.get('validate', [])):
        raise ValueError('Training and validation partitions must be nonempty')
    return result


class Molecules(Dataset):
    def __init__(self, path):
        self.path = Path(path)
        self.sha256 = checksum(self.path)
        self.content_sha256 = content_fingerprint(self.path)
        with np.load(self.path, allow_pickle=False) as archive:
            self.ids = archive['mol_id']
            self.y = archive['y']
            self.labels = archive['split']
            counts = archive['N']
            numbers = archive['Z']
            positions = archive['R']
            centers = archive['center_index']

        size = len(self.ids)
        if len(set(self.ids)) != size or any(a.shape != (size,) for a in (self.y, self.labels, counts, centers)):
            raise ValueError('Nonunique or unaligned molecule records')
        if (counts < 1).any() or counts.sum() != len(numbers) or positions.shape != (len(numbers), 3):
            raise ValueError('Invalid atom arrays')
        if (numbers < 1).any() or (numbers > 118).any():
            raise ValueError('Invalid atomic numbers')
        if not np.isfinite(positions).all() or not np.isfinite(self.y).all():
            raise ValueError('Nonfinite data')
        if (centers < 0).any() or (centers >= counts).any():
            raise ValueError('Invalid accepting-center index')

        self.splits = split_indices(self.labels)
        self.items = []
        offset = 0
        for index, count in enumerate(counts):
            section = slice(offset, offset + count)
            self.items.append(dict(
                z=torch.as_tensor(numbers[section], dtype=torch.long),
                r=torch.as_tensor(positions[section], dtype=torch.float32),
                center=int(centers[index]),
                y=float(self.y[index]),
                index=index,
            ))
            offset += count

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(items):
    counts = torch.tensor([len(item['z']) for item in items])
    offsets = torch.cumsum(counts, dim=0) - counts
    batch = dict(
        z=torch.cat([item['z'] for item in items]),
        r=torch.cat([item['r'] for item in items]),
        batch=torch.repeat_interleave(torch.arange(len(items)), counts),
        center=torch.tensor([item['center'] for item in items]) + offsets,
        counts=counts,
        y=torch.tensor([item['y'] for item in items]),
        index=torch.tensor([item['index'] for item in items]),
    )
    if 'pose_target' in items[0]:
        batch['pose_target'] = torch.stack([item['pose_target'] for item in items])
    return batch
