"""Train-only geometric and energetic labels for fluoride binding."""
from pathlib import Path

import numpy as np
import torch

from .prepare import checksum

GEOMETRY = (
    'heavy_pair_distance_rms_change',
    'center_near_distance_rms_change',
    'added_f_distance',
)
ENERGY = ('fia_gas-PBEh3c',)
TARGETS = GEOMETRY + ENERGY
SUPERVISION = {'none': (), 'geometry': GEOMETRY, 'energy': ENERGY, 'both': TARGETS}


def add_training_targets(dataset, mode, response_geometry: Path):
    """Join only training IDs and scale each label using training molecules."""
    import pandas as pd

    columns = SUPERVISION[mode]
    if not columns:
        return None
    train = dataset.splits['train']
    ids = dataset.ids[train]
    geometry_columns = [name for name in columns if name in GEOMETRY]
    energy_columns = [name for name in columns if name in ENERGY]
    tables, sources = [], {}
    if geometry_columns:
        tables.append(pd.read_csv(response_geometry, usecols=['Compound', *geometry_columns])
                      .set_index('Compound', verify_integrity=True).loc[ids])
        sources['geometry'] = checksum(response_geometry)
    if energy_columns:
        path = dataset.path.parent / 'FIA49k.csv.gz'
        tables.append(pd.read_csv(path, usecols=['Compound', *energy_columns])
                      .set_index('Compound', verify_integrity=True).loc[ids])
        sources['energy'] = checksum(path)
    raw = pd.concat(tables, axis=1).loc[:, list(columns)].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite training binding-response target')

    # Compression limits the leverage of unusually distorted structures.
    n_geometry = len(geometry_columns)
    raw[:, :n_geometry] = np.log1p(raw[:, :n_geometry])
    mean, scale = raw.mean(0), raw.std(0)
    if not np.isfinite(raw).all() or np.any(scale <= 0):
        raise ValueError('Invalid geometry or degenerate training response label')
    normalized = torch.as_tensor((raw - mean) / scale, dtype=torch.float32)
    for index, target in zip(train, normalized):
        dataset.items[index]['response_target'] = target
    return dict(columns=list(columns), indices=[TARGETS.index(c) for c in columns],
                mean=mean.tolist(), scale=scale.tolist(), sources=sources,
                transform='log1p for geometry; identity for energy')
