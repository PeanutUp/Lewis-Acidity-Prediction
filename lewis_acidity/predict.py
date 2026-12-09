"""Predict fluoride ion affinity and coordination direction from free-acid XYZ files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import collate
from .pocket import strongest_physical_probe
from .prepare import checksum, parse_xyz
from .train import load_checkpoint, move


def xyz_item(path, center_index):
    numbers, positions = parse_xyz(Path(path).read_text())
    if not 0 <= center_index < len(numbers):
        raise ValueError(f'{path}: accepting-center index is out of range')
    return dict(
        z=torch.as_tensor(numbers, dtype=torch.long),
        r=torch.as_tensor(positions, dtype=torch.float32),
        center=center_index,
        index=0,
        y=0.,
    )


@torch.no_grad()
def predict_files(checkpoint, xyz_paths, center_index=0, device='cpu', *, direction=False):
    paths = [Path(path) for path in xyz_paths]
    ids = [path.stem for path in paths]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Supply at least one XYZ with unique filename stems')
    model, state = load_checkpoint(checkpoint, device)
    if direction and state['model_config'].get('pocket') != 'directional':
        raise ValueError('Direction prediction requires a directional-probe checkpoint')

    items = [xyz_item(path, center_index) for path in paths]
    loader = DataLoader(items, batch_size=16, collate_fn=collate)
    affinities, directions = [], []
    for batch in loader:
        batch = move(batch, device)
        if direction:
            output, (probes, valid, log_weights) = model(batch, return_pocket=True)
            best = strongest_physical_probe(valid, log_weights)
            rows = torch.arange(len(best), device=best.device)
            has_probe = valid[:, :-1].any(dim=-1, keepdim=True)
            directions.extend(probes[rows, best].masked_fill(~has_probe, torch.nan).cpu().tolist())
        else:
            output = model(batch)
        affinities.extend((output * state['scale'] + state['mean']).cpu().tolist())

    if not np.isfinite(affinities).all():
        raise FloatingPointError('Nonfinite FIA prediction')
    frame = pd.DataFrame(dict(
        mol_id=ids,
        predicted_fia_gas_DSDBLYP_kJ_mol=affinities,
        xyz_sha256=[checksum(path) for path in paths],
    ))
    if direction:
        frame[['fluoride_direction_x', 'fluoride_direction_y', 'fluoride_direction_z']] = directions
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--xyz', type=Path, nargs='+', required=True)
    parser.add_argument('--center-index', type=int, default=0, help='Zero-based index for all supplied XYZ files')
    parser.add_argument('--direction', action='store_true', help='Include the predicted fluoride direction')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    predictions = predict_files(args.checkpoint, args.xyz, args.center_index, args.device, direction=args.direction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    provenance = dict(
        checkpoint_sha256=checksum(args.checkpoint),
        accepting_center_index=args.center_index,
        target='Gas-phase FIA at the FIA49k DSD-BLYP reference level, kJ/mol',
    )
    args.output.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(predictions.to_string(index=False))


if __name__ == '__main__':
    main()
