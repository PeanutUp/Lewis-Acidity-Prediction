"""Evaluate a frozen checkpoint, enforcing its training data and identity manifest."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
from .binding_response import GEOMETRY
from .data import Molecules, collate, verify_geometry_alignment
from .train import load_checkpoint, predict
from .metrics import metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    p.add_argument('--evaluation-geometry', type=Path, help='Aligned alternate acid coordinates; requires --output')
    p.add_argument('--device', default='cpu')
    p.add_argument('--output',type=Path,help='Prediction directory; defaults to the run directory for best.pt')
    p.add_argument('--split', action='append', help='Evaluate only these split names')
    args = p.parse_args()
    import torch
    torch.set_num_threads(4)
    model, ckpt = load_checkpoint(args.checkpoint, args.device)
    dataset = Molecules(args.data, cutoff=ckpt['model_config']['cutoff'],
                        feature_mode=ckpt.get('feature_mode','none'), feature_state=ckpt.get('feature_state'))
    if dataset.sha256 != ckpt['data_sha256'] and dataset.content_sha256 != ckpt.get('data_content_sha256'):
        raise ValueError('Dataset fingerprint differs from training checkpoint')
    if dataset.ids[dataset.splits['train']].tolist() != ckpt['train_ids']:
        raise ValueError('Training identity manifest differs')
    if dataset.ids[dataset.splits['validate']].tolist() != ckpt['validation_ids']:
        raise ValueError('Validation identity manifest differs')
    if args.evaluation_geometry:
        if not args.output or ckpt.get('feature_mode', 'none') != 'none':
            p.error('Alternate evaluation geometry requires --output and a geometry-only checkpoint')
        verify_geometry_alignment(args.data, args.evaluation_geometry)
        dataset = Molecules(args.evaluation_geometry, cutoff=ckpt['model_config']['cutoff'])
    splits = args.split or [s for s in dataset.splits if s != 'train']
    if set(splits) - (set(dataset.splits) - {'train'}):
        p.error('--split must name a validation or test partition in the training dataset')
    rows = []
    name=args.checkpoint.name.removesuffix('.gz').removesuffix('.pt')
    out=args.output or (args.checkpoint.parent if name=='best' else args.checkpoint.parent/f'{name}_evaluation')
    out.mkdir(parents=True,exist_ok=True)
    for split in splits:
        indices = dataset.splits[split]
        loader = DataLoader(Subset(dataset, indices), batch_size=32 if ckpt['model_config']['kind']=='dimenet' else 64,
                            collate_fn=collate, num_workers=2)
        response_state = ckpt.get('binding_targets')
        responses = [] if response_state else None
        ix, _, yp = predict(model, loader, args.device, ckpt['mean'], ckpt['scale'], responses)
        frame = pd.DataFrame(dict(mol_id=dataset.ids[ix], y_true=dataset.y[ix], y_pred=yp))
        if response_state:
            physical = (np.asarray(responses)[:, response_state['indices']] *
                        response_state['scale'] + response_state['mean'])
            for column, values in zip(response_state['columns'], physical.T):
                frame['predicted_' + column] = np.expm1(values) if column in GEOMETRY else values
        vals = {r.mol_id: (r.y_true, r.y_pred) for r in frame.itertuples()}
        rows.append(dict(split=split, **metrics(vals)))
        frame.to_csv(out/f'{split}.csv', index=False)
    (out/'metrics.json').write_text(json.dumps(rows, indent=2)+'\n')
    if args.evaluation_geometry:
        (out/'geometry_provenance.json').write_text(json.dumps(dict(
            training_data_sha256=ckpt['data_sha256'], evaluation_geometry_sha256=dataset.sha256,
            evaluation_geometry=str(args.evaluation_geometry)), indent=2)+'\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__': main()
