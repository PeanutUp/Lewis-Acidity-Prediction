"""Ragged molecular batches: no padding, atom cap, or implicit geometry fallback."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset
from .prepare import checksum

META = ['ca_ox_number', 'ca_period', 'ca_group', 'ligand_count']
QM = ['la-ca_loewdin_charge-PBEh3c', 'la-ca_mulliken_charge-PBEh3c',
      'la-dipole-PBEh3c', 'la-global_electrophilicity-PBEh3c',
      'la-homo_energy-PBEh3c', 'la-lumo_energy-PBEh3c']


def content_fingerprint(path):
    """Hash array contents independently of ZIP compression and container headers."""
    h=hashlib.sha256()
    dtypes={'N':'<i4','Z':'<i2','R':'<f4','y':'<f8','center_index':'<i4'}
    with np.load(path,allow_pickle=False) as data:
        for key in ['mol_id','N','Z','R','y','split','center_index']:
            h.update((key+'\0').encode())
            values=data[key]
            h.update(str(tuple(values.shape)).encode())
            if key in {'mol_id','split'}:
                for value in values:
                    encoded=str(value).encode('utf-8')
                    h.update(len(encoded).to_bytes(8,'little'));h.update(encoded)
            else:
                h.update(np.ascontiguousarray(values,dtype=dtypes[key]).tobytes())
    return h.hexdigest()


def split_indices(labels):
    labels = np.asarray(labels)
    if not set(labels) <= {'train', 'validate', 'test', *[f'test_{i}' for i in range(2, 7)]}:
        raise ValueError('Unknown official split label')
    result = {s: np.flatnonzero(labels == s) for s in sorted(set(labels))}
    if not len(result.get('train', [])) or not len(result.get('validate', [])):
        raise ValueError('Training and validation partitions must be nonempty')
    return result


class Molecules(Dataset):
    def __init__(self, path, cutoff=5.0, feature_mode='none', feature_state=None):
        if feature_mode not in {'none', 'acid-qm'}:
            raise ValueError('Unknown feature mode')
        self.path = Path(path)
        self.sha256 = checksum(self.path)
        self.content_sha256 = content_fingerprint(self.path)
        with np.load(path, allow_pickle=False) as f:
            self.ids, self.y, self.labels = f['mol_id'].copy(), f['y'].copy(), f['split'].copy()
            n, z, r, centers = f['N'], f['Z'], f['R'], f['center_index']
            if len(set(self.ids)) != len(self.ids) or len(n) != len(self.ids):
                raise ValueError('Nonunique or unaligned molecule IDs')
            if sum(n) != len(z) or r.shape != (len(z), 3) or (z < 1).any() or (z > 118).any():
                raise ValueError('Invalid atom arrays')
            if not np.isfinite(r).all() or not np.isfinite(self.y).all():
                raise ValueError('Nonfinite data')
            self.items = []
            start = 0
            for i, count in enumerate(n):
                zi = z[start:start+count].astype(np.int64)
                ri = r[start:start+count].copy()
                d2 = ((ri[:, None] - ri[None, :])**2).sum(-1)
                mask = ~np.eye(count, dtype=bool)
                if cutoff > 0:
                    mask &= d2 < cutoff**2
                edges = np.stack(np.where(mask))
                if not 0 <= centers[i] < count:
                    raise ValueError('Invalid accepting-center index')
                self.items.append(dict(z=torch.from_numpy(zi), r=torch.from_numpy(ri),
                                       edges=torch.from_numpy(edges), center=int(centers[i]),
                                       y=float(self.y[i]), index=i))
                start += count
        self.splits = split_indices(self.labels)
        self.feature_state = None
        if feature_mode != 'none':
            import pandas as pd

            source = self.path.parent/'FIA49k.csv.gz'
            metadata = pd.read_csv(source, low_memory=False).set_index('Compound', verify_integrity=True).loc[self.ids]
            if not np.allclose(metadata['fia_gas-DSDBLYP'].to_numpy(), self.y, atol=1e-8, rtol=0):
                raise ValueError('Quantum descriptor target/ID alignment differs')
            columns = QM+META
            raw = metadata[columns].to_numpy(dtype=np.float64)
            if feature_state is None:
                training = raw[self.splits['train']]
                median = np.nanmedian(np.where(np.isfinite(training), training, np.nan), axis=0)
                if not np.isfinite(median).all(): raise ValueError('Entirely missing training feature')
                filled = np.where(np.isfinite(training), training, median)
                mean, scale = filled.mean(0), filled.std(0)
                scale = np.maximum(scale, 1e-8)
                feature_state = dict(columns=columns, median=median.tolist(), mean=mean.tolist(), scale=scale.tolist(),
                                     source_sha256=checksum(source))
            if feature_state['columns'] != columns or checksum(source) != feature_state['source_sha256']:
                raise ValueError('Feature provenance differs from checkpoint')
            x = (np.where(np.isfinite(raw), raw, feature_state['median'])-feature_state['mean'])/feature_state['scale']
            for item, vector in zip(self.items, x): item['global'] = torch.tensor(vector, dtype=torch.float32)
            self.feature_state = feature_state

    def __len__(self): return len(self.ids)
    def __getitem__(self, i): return self.items[i]


def verify_geometry_alignment(primary, alternate):
    """The alternate coordinates must describe exactly the same ordered atoms."""
    with np.load(primary, allow_pickle=False) as a, np.load(alternate, allow_pickle=False) as b:
        for key in ('mol_id', 'N', 'Z', 'y', 'split', 'center_index'):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f'Geometry-source alignment differs: {key}')


class MixedGeometries(Dataset):
    """Sample a whole alternate geometry on the supplied training indices."""
    def __init__(self, primary, alternate, indices, probability):
        if not 0 < probability <= 1:
            raise ValueError('The alternate geometry probability must be in (0, 1]')
        self.primary = primary
        self.alternate = alternate
        self.indices = indices
        self.probability = probability

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        item = self.primary[index]
        if torch.rand(()).item() < self.probability:
            geometry = self.alternate[index]
            return {**item, 'r': geometry['r'], 'edges': geometry['edges']}
        return item


def collate(items):
    counts = [len(item['z']) for item in items]
    offsets = np.r_[0, np.cumsum(counts)]
    result = dict(z=torch.cat([i['z'] for i in items]), r=torch.cat([i['r'] for i in items]),
                edges=torch.cat([i['edges']+int(o) for i, o in zip(items, offsets)], dim=1),
                batch=torch.repeat_interleave(torch.arange(len(items)), torch.tensor(counts)),
                center=torch.tensor([i['center']+int(o) for i, o in zip(items, offsets)]),
                counts=torch.tensor(counts), y=torch.tensor([i['y'] for i in items]),
                index=torch.tensor([i['index'] for i in items]))
    if 'global' in items[0]: result['global'] = torch.stack([i['global'] for i in items])
    if 'response_target' in items[0]:
        result['response_target'] = torch.stack([i['response_target'] for i in items])
    if 'pose_target' in items[0]:
        result['pose_target'] = torch.stack([i['pose_target'] for i in items])
    return result
