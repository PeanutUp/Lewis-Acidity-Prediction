"""Evaluate virtual fluoride directions against aligned adducts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .data import Molecules, collate
from .pocket import strongest_physical_probe
from .train import load_checkpoint, move


@torch.no_grad()
def evaluate(model, loader, device, targets):
    from torch_geometric.utils import to_dense_batch

    results = []
    for original in loader:
        batch = move(original, device)
        _, (directions, valid, scores) = model(batch, return_pocket=True)
        center, membership = batch['center'], batch['batch']
        relative = batch['r'] - batch['r'][center[membership]]
        nodes, present = to_dense_batch(relative, membership, batch_size=len(center))
        radius = model.pocket.covalent_radii
        reach = 1.22 * (radius[batch['z'][center]] + radius[9])
        probes = directions * reach[:, None, None]
        distances = (nodes[:, None, :, :] - probes[:, :, None, :]).norm(dim=-1)
        neighbors = present & (nodes.norm(dim=-1) > .05)
        clearance = distances.masked_fill(~neighbors[:, None], torch.inf).amin(dim=-1)
        learned = strongest_physical_probe(valid, scores)
        valid[:, -1] = False
        steric = clearance.masked_fill(~valid, -torch.inf).argmax(dim=-1)
        indices = original['index'].numpy()
        labels = torch.as_tensor(targets[indices, :3], device=device, dtype=directions.dtype)
        angle = torch.rad2deg((directions * labels[:, None]).sum(-1).clamp(-1., 1.).acos())
        row = torch.arange(len(center), device=device)
        closest = angle.masked_fill(~valid, torch.inf).amin(dim=-1)
        good = valid.any(dim=-1).cpu().numpy() & (targets[indices, 3] > .5)
        stats = torch.stack([angle[row, learned], angle[row, steric], closest], dim=-1).cpu().numpy()
        results.extend(zip(indices[good], *stats[good].T))
    return pd.DataFrame(results, columns=['index', 'learned_deg', 'clearance_deg', 'nearest_deg'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--split', choices=['validate', 'test'], default='validate')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    dataset = Molecules(args.data, cutoff=checkpoint['model_config']['cutoff'])
    matches_data = (dataset.sha256 == checkpoint['data_sha256']
                    or dataset.content_sha256 == checkpoint.get('data_content_sha256'))
    if checkpoint['model_config'].get('pocket') != 'directional' or not matches_data:
        raise ValueError('Diagnostics require a directional pocket model and its original geometry dataset')
    with np.load(args.targets, allow_pickle=False) as archive:
        if archive['acid_sha256'].item() != dataset.sha256 or not np.array_equal(archive['mol_id'], dataset.ids):
            raise ValueError('Pocket directions and checkpoint data differ')
        targets = archive['pose']
    evaluation = dataset.splits[args.split]
    loader = DataLoader(Subset(dataset, evaluation), batch_size=32, collate_fn=collate)
    matched = evaluate(model, loader, args.device, targets)
    matched['Compound'] = dataset.ids[matched['index'].to_numpy(dtype=int)]
    metadata = pd.read_csv(args.data.parent/'FIA49k.csv.gz',
                           usecols=['Compound', 'ca_class', 'denticity_class'])
    matched = matched.merge(metadata, validate='one_to_one', on='Compound')
    args.output.mkdir(parents=True, exist_ok=True)
    matched.to_csv(args.output/f'{args.split}_directions.csv', index=False)
    rows = []
    scopes = {'all': np.ones(len(matched), dtype=bool), 'P(III)': matched.ca_class.eq('P(III)'),
              'tridentate': matched.denticity_class.eq('tri')}
    for cohort, keep in scopes.items():
        subset = matched.loc[keep]
        for method in ['learned_deg', 'clearance_deg', 'nearest_deg']:
            value = subset[method]
            rows.append(dict(cohort=cohort, method=method, n=len(value), total_split=len(evaluation),
                             median_angle_deg=value.median(), within_45_deg=value.le(45).mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output/f'{args.split}_direction_summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
