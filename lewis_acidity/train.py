"""Train ViSNet with virtual fluoride probes on the official FIA49k split."""

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import l1_loss
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset

from .data import Molecules, collate
from .model import build_model
from .pocket import fluoride_direction_loss
from .pocket_targets import add_training_poses


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def load_checkpoint(path, device='cpu'):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rb') as stream:
            state = torch.load(stream, map_location=device, weights_only=True)
    else:
        state = torch.load(path, map_location=device, weights_only=True)
    model = build_model(state['model_config']).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state


@torch.no_grad()
def predict(model, loader, device, mean, scale):
    model.eval()
    indices, targets, predictions = [], [], []
    for batch in loader:
        output = model(move(batch, device)) * scale + mean
        indices.extend(batch['index'].tolist())
        targets.extend(batch['y'].tolist())
        predictions.extend(output.cpu().tolist())
    return np.asarray(indices), np.asarray(targets), np.asarray(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--hidden', type=int, default=96)
    parser.add_argument('--layers', type=int, default=5)
    parser.add_argument('--cutoff', type=float, default=5.)
    parser.add_argument('--pocket', choices=['none', 'isotropic', 'directional'], default='directional')
    parser.add_argument('--pose-targets', type=Path, help='Direction labels from aligned fluoride adducts')
    parser.add_argument('--pose-weight', type=float, default=.025)
    parser.add_argument('--ema-decay', type=float, default=.995)
    parser.add_argument('--epochs', type=int, default=48)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=.0007)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    if args.pose_targets and (args.pocket != 'directional' or not np.isfinite(args.pose_weight)
                              or args.pose_weight <= 0):
        parser.error('Direction labels require directional probes and a positive loss weight')
    if args.epochs < 1:
        parser.error('Training requires at least one epoch')
    if not 0 <= args.ema_decay < 1:
        parser.error('--ema-decay must be in [0, 1)')
    if (args.output / 'best.pt').exists():
        raise FileExistsError('Choose a new run directory')

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True

    dataset = Molecules(args.data)
    train_indices = dataset.splits['train']
    validation_indices = dataset.splits['validate']
    mean = float(dataset.y[train_indices].mean())
    scale = float(dataset.y[train_indices].std())
    if not scale > 0:
        raise ValueError('Degenerate training targets')

    config = dict(kind='visnet', hidden=args.hidden, layers=args.layers,
                  readout='sum', cutoff=args.cutoff, pocket=args.pocket, vector_norm=True)
    model = build_model(config).to(args.device)
    pose_state = add_training_poses(dataset, args.pose_targets) if args.pose_targets else None
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) if args.ema_decay else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=.5, patience=8, min_lr=1e-5,
    )
    loader_args = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers,
                       persistent_workers=args.workers > 0)
    training = DataLoader(Subset(dataset, train_indices), shuffle=True,
                          generator=torch.Generator().manual_seed(args.seed), **loader_args)
    validation = DataLoader(Subset(dataset, validation_indices), **loader_args)

    args.output.mkdir(parents=True, exist_ok=True)
    run_config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'data_sha256': dataset.sha256,
        'mean': mean,
        'scale': scale,
        'torch': str(torch.__version__),
        'numpy': str(np.__version__),
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'pose_targets_provenance': pose_state,
    }
    (args.output / 'config.json').write_text(json.dumps(run_config, indent=2) + '\n')
    np.savez_compressed(args.output / 'split_manifest.npz', mol_id=dataset.ids, split=dataset.labels)
    train_ids = dataset.ids[train_indices].tolist()
    validation_ids = dataset.ids[validation_indices].tolist()
    best_mae, best_epoch = float('inf'), 0
    with (args.output / 'history.jsonl').open('w') as history:
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            model.train()
            fia_total, direction_total, count = 0., 0., 0
            for batch in training:
                batch = move(batch, args.device)
                optimizer.zero_grad(set_to_none=True)
                direction_loss = None
                if pose_state is not None:
                    output, probes = model(batch, return_pocket=True)
                    direction_loss = fluoride_direction_loss(probes, batch['pose_target'])
                else:
                    output = model(batch)
                fia_loss = l1_loss(output, (batch['y'] - mean) / scale)
                loss = fia_loss
                if direction_loss is not None:
                    loss = loss + args.pose_weight * direction_loss
                    direction_total += direction_loss.item() * len(output)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                fia_total += fia_loss.item() * len(output) * scale
                count += len(output)

            evaluated = model if ema is None else ema.module
            _, values, predictions = predict(evaluated, validation, args.device, mean, scale)
            mae = float(np.mean(np.abs(values - predictions)))
            schedule.step(mae)
            if mae < best_mae:
                best_mae, best_epoch = mae, epoch
                pending = args.output / 'best.pt.partial'
                torch.save(dict(
                    model=evaluated.state_dict(), model_config=config, mean=mean, scale=scale,
                    epoch=epoch, validation_mae=mae, data_sha256=dataset.sha256,
                    data_content_sha256=dataset.content_sha256, train_ids=train_ids,
                    validation_ids=validation_ids, pose_targets_provenance=pose_state,
                    ema_decay=args.ema_decay, seed=args.seed,
                ), pending)
                pending.replace(args.output / 'best.pt')

            row = dict(epoch=epoch, train_mae=fia_total / count, validation_mae=mae,
                       best_validation_mae=best_mae, best_epoch=best_epoch,
                       lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic() - start)
            if pose_state is not None:
                row['training_pose_cross_entropy'] = direction_total / count
            message = json.dumps(row)
            history.write(message + '\n')
            history.flush()
            print(message, flush=True)
            if epoch - best_epoch >= args.patience:
                break


if __name__ == '__main__':
    main()
