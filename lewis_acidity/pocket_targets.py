"""Extract fluoride directions in the free-acid frame for auxiliary training."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .prepare import checksum, parse_xyz


def aligned_direction(z, acid, adduct, center, radii=None):
    """Align at the acceptor, emphasizing the original local heavy atoms."""
    free = acid.astype(float) - acid[center]
    bound = adduct.astype(float) - adduct[center]
    if radii is None:
        weights = np.exp(-np.sum(free**2, axis=1) / 9.) * (z > 1)
    else:
        scaled = np.linalg.norm(free, axis=1) / (radii[z] + radii[z[center]])
        weights = np.exp(-((np.maximum(scaled - 1.0, 0.) / .23) ** 2))
    weights[center] = 0
    u, singular, vt = np.linalg.svd((bound[:-1] * weights[:, None]).T @ free)
    fix = np.diag([1., 1., np.sign(np.linalg.det(u @ vt))])
    rotation = u @ fix @ vt
    displacement = np.sum((bound[:-1] @ rotation - free)**2, axis=1)
    rms = np.sqrt(np.sum(weights * displacement) / max(weights.sum(), 1e-8))
    vector = bound[-1] @ rotation
    reach = np.linalg.norm(vector)
    reliable = (singular[0] > 0 and singular[1] > .04 * singular[0]
                and rms < .8 and 1.0 <= reach <= 3.0)
    return np.r_[vector / max(reach, 1e-8), reliable, rms]


def prepare_targets(data, archive, output, frame='extended'):
    with np.load(data, allow_pickle=False) as record:
        ids, counts, elements, coordinates, centers = [
            record[key] for key in ('mol_id', 'N', 'Z', 'R', 'center_index')]
    starts = np.r_[0, np.cumsum(counts[:-1])]
    mapping = {mid: i for i, mid in enumerate(ids)}
    radii = None
    if frame == 'donors':
        from rdkit import Chem
        table = Chem.GetPeriodicTable()
        radii = np.asarray([0.] + [table.GetRcovalent(z) for z in range(1, 119)])
    seen = set()
    poses = np.zeros((len(ids), 5))
    with ZipFile(archive) as source:
        for chunk in sorted(source.namelist()):
            if not chunk.endswith('.json'):
                continue
            for mid, entry in json.loads(source.read(chunk)).items():
                if mid not in mapping:
                    continue
                if mid in seen:
                    raise ValueError(f'Duplicate pose record: {mid}')
                seen.add(mid)
                i = mapping[mid]
                part = slice(starts[i], starts[i] + counts[i])
                z, r = parse_xyz(entry['la-PBEh3c'])
                fz, fr = parse_xyz(entry['fa-PBEh3c'])
                if (not np.array_equal(z, elements[part]) or not np.array_equal(r, coordinates[part])
                        or not np.array_equal(fz[:-1], z) or fz[-1] != 9):
                    raise ValueError(f'Acid/adduct atom ordering or source differs: {mid}')
                poses[i] = aligned_direction(z, r, fr, centers[i], radii)
            print(chunk, len(seen), flush=True)
    if len(seen) != len(ids):
        raise ValueError('Missing adduct geometry in archive')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, mol_id=ids, pose=poses, acid_sha256=checksum(data),
                        archive_sha256=checksum(archive), frame=frame)
    print(f'{int(poses[:, 3].sum())}/{len(poses)} pass the alignment filter', flush=True)


def add_training_poses(dataset, path):
    with np.load(path, allow_pickle=False) as stored:
        if stored['acid_sha256'].item() != dataset.sha256 or not np.array_equal(stored['mol_id'], dataset.ids):
            raise ValueError('Pocket targets differ from the acid dataset')
        poses = stored['pose']
        frame = stored['frame'].item() if 'frame' in stored else 'extended'
    train = dataset.splits['train']
    if poses.shape != (len(dataset), 5) or not np.isfinite(poses[train]).all():
        raise ValueError('Invalid pocket target arrays')
    for index in train:
        dataset.items[index]['pose_target'] = torch.as_tensor(poses[index, :4], dtype=torch.float32)
    return dict(sha256=checksum(path), frame=frame, valid_training_poses=int(poses[train, 3].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--archive', type=Path, default=Path('.data/FIA49k.zip'))
    parser.add_argument('--frame', choices=['extended', 'donors'], default='extended')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare_targets(args.data, args.archive, args.output, args.frame)


if __name__ == '__main__':
    main()
