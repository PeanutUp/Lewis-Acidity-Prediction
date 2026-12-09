"""Score a ViSNet checkpoint on its held-out FIA49k partitions."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from .data import Molecules, collate
from .metrics import metrics
from .train import load_checkpoint, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', action='append', help='Restrict evaluation to named partitions')
    args = parser.parse_args()

    torch.set_num_threads(4)
    model, state = load_checkpoint(args.checkpoint, args.device)
    dataset = Molecules(args.data)
    if dataset.sha256 != state['data_sha256'] and dataset.content_sha256 != state.get('data_content_sha256'):
        raise ValueError('Dataset fingerprint differs from training checkpoint')
    if dataset.ids[dataset.splits['train']].tolist() != state['train_ids']:
        raise ValueError('Training identity manifest differs')
    if dataset.ids[dataset.splits['validate']].tolist() != state['validation_ids']:
        raise ValueError('Validation identity manifest differs')

    held_out = [split for split in dataset.splits if split != 'train']
    splits = args.split or held_out
    if set(splits) - set(held_out):
        parser.error('--split must name a validation or test partition')

    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for split in splits:
        loader = DataLoader(Subset(dataset, dataset.splits[split]), batch_size=64, collate_fn=collate)
        indices, _, predictions = predict(model, loader, args.device, state['mean'], state['scale'])
        frame = pd.DataFrame(dict(mol_id=dataset.ids[indices], y_true=dataset.y[indices], y_pred=predictions))
        values = dict(zip(frame['mol_id'], zip(frame['y_true'], frame['y_pred'])))
        results.append(dict(split=split, **metrics(values)))
        frame.to_csv(args.output / f'{split}.csv', index=False)

    report = json.dumps(results, indent=2)
    (args.output / 'metrics.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
