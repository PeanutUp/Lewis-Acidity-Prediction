"""Train on the official partition; select checkpoints exclusively on validation.

Example: python -m lewis_acidity.train --output runs/radial-site-s1 --device cuda:4
Test evaluation is a separate command, so monitoring never consumes test labels.
"""
import argparse
import gzip
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset
from .binding_response import SUPERVISION, add_training_targets
from .data import MixedGeometries, Molecules, collate, verify_geometry_alignment
from .model import build_model
from .prepare import checksum


def move(batch, device): return {k: v.to(device) for k, v in batch.items()}


def read_checkpoint(path, device='cpu'):
    if str(path).endswith('.gz'):
        with gzip.open(path, 'rb') as stream:
            return torch.load(stream, map_location=device, weights_only=True)
    return torch.load(path, map_location=device, weights_only=True)


def load_checkpoint(path, device='cpu'):
    ckpt = read_checkpoint(path, device)
    model = build_model(ckpt['model_config']).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model, loader, device, mean, scale, responses=None):
    model.eval()
    indices, targets, predictions = [], [], []
    for data in loader:
        batch = move(data, device)
        if responses is None:
            pred = model(batch)
        else:
            pred, response = model(batch, return_response=True)
            responses.extend(response.cpu().tolist())
        pred = pred * scale + mean
        indices.extend(data['index'].tolist())
        targets.extend(data['y'].tolist())
        predictions.extend(pred.cpu().tolist())
    return np.asarray(indices), np.asarray(targets), np.asarray(predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--kind', choices=['egnn', 'radial', 'dimenet', 'visnet'], default='radial')
    p.add_argument('--readout', choices=['sum', 'site'], default='site')
    p.add_argument('--cutoff', type=float, default=5.)
    p.add_argument('--no-geometry', action='store_true')
    p.add_argument('--features', choices=['none', 'acid-qm'], default='none')
    p.add_argument('--binding-readout', action='store_true')
    p.add_argument('--center-messages', action='store_true',
                   help='Condition directional messages on distance to the accepting atom')
    p.add_argument('--pocket', choices=['none', 'isotropic', 'directional'], default='none')
    p.add_argument('--pose-targets', type=Path, help='Optional training directions from aligned fluoride adducts')
    p.add_argument('--pose-weight', type=float, default=.08)
    p.add_argument('--vector-norm', action='store_true', help='Normalize vector norms in ViSNet message layers')
    p.add_argument('--binding-supervision', choices=SUPERVISION, default='none')
    p.add_argument('--binding-weight', type=float, default=.2)
    p.add_argument('--response-geometry', type=Path, default=Path('reports/geometry_diagnostics.csv'))
    p.add_argument('--warm-start', type=Path, help='Standard DimeNet++ checkpoint from the same training split')
    p.add_argument('--alternate-geometry', type=Path, help='Aligned alternate free-acid coordinates for training')
    p.add_argument('--alternate-probability', type=float, default=.25)
    p.add_argument('--validate-alternate', action='store_true',
                   help='Select checkpoints on the aligned alternate validation coordinates')
    p.add_argument('--ema-decay', type=float, default=0., help='Exponential parameter averaging during training')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--patience', type=int, default=25)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if (args.binding_readout or args.warm_start) and args.kind != 'dimenet':
        p.error('The binding-response extension and warm starts require --kind dimenet')
    if args.pocket != 'none' and args.kind not in {'dimenet', 'visnet'}:
        p.error('The virtual fluoride extension requires DimeNet++ or ViSNet')
    if args.vector_norm and args.kind != 'visnet':
        p.error('--vector-norm requires --kind visnet')
    if args.binding_readout and args.pocket != 'none':
        p.error('Choose one of the binding-response and pocket extensions')
    if args.pose_targets and (args.pocket != 'directional' or args.alternate_geometry
                              or not np.isfinite(args.pose_weight) or args.pose_weight <= 0):
        p.error('Pose supervision requires a directional pocket and one aligned acid source')
    if args.center_messages and not args.binding_readout:
        p.error('Center-conditioned messages require --binding-readout')
    if args.binding_supervision != 'none' and (
        not args.binding_readout or not np.isfinite(args.binding_weight) or args.binding_weight <= 0
    ):
        p.error('Binding supervision requires the binding readout and a positive loss weight')
    if args.epochs < 1:
        p.error('Training requires at least one epoch')
    if not 0 <= args.ema_decay < 1:
        p.error('--ema-decay must be in [0, 1)')
    if args.alternate_geometry and (args.features != 'none' or args.no_geometry):
        p.error('Alternate coordinates require a geometry-only input model')
    if args.validate_alternate and not args.alternate_geometry:
        p.error('--validate-alternate requires --alternate-geometry')
    if (args.output/'best.pt').exists():
        raise FileExistsError('Choose a new run directory; existing checkpoints are never overwritten')
    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.set_device(args.device)
        torch.cuda.set_per_process_memory_fraction(.5)
        torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = Molecules(args.data, cutoff=args.cutoff, feature_mode=args.features)
    tr, va = dataset.splits['train'], dataset.splits['validate']
    mean, scale = float(dataset.y[tr].mean()), float(dataset.y[tr].std())
    if not scale > 0: raise ValueError('Degenerate training targets')
    config = dict(hidden=args.hidden, layers=args.layers, kind=args.kind,
                  readout=args.readout, cutoff=args.cutoff, geometry=not args.no_geometry,
                  global_dim=0 if dataset.feature_state is None else len(dataset.feature_state['columns']))
    if args.kind in {'dimenet', 'visnet'} and args.features != 'none':
        raise ValueError('Acid-QM fusion is implemented for the radial and EGNN models')
    if args.binding_readout:
        config['binding_readout'] = True
    if args.center_messages:
        config['center_messages'] = True
    if args.pocket != 'none':
        config['pocket'] = args.pocket
    if args.vector_norm:
        config['vector_norm'] = True
    model = build_model(config).to(args.device)
    warm_start_sha = None
    if args.warm_start:
        state = read_checkpoint(args.warm_start)
        reference_config = {k: v for k, v in config.items()
                            if k not in {'binding_readout', 'center_messages', 'pocket'}}
        if {'global_dim': 0, **state['model_config']} != reference_config:
            raise ValueError('Warm start requires matching standard DimeNet++ architecture')
        if (state['data_sha256'] != dataset.sha256
                and state.get('data_content_sha256') != dataset.content_sha256):
            raise ValueError('Warm-start fingerprint differs')
        if (state['train_ids'] != dataset.ids[tr].tolist()
                or state['validation_ids'] != dataset.ids[va].tolist()):
            raise ValueError('Warm-start partition differs')
        if state['mean'] != mean or state['scale'] != scale:
            raise ValueError('Warm-start target normalization differs')
        model.network.load_state_dict({
            key.removeprefix('network.'): value for key, value in state['model'].items()
        })
        warm_start_sha = checksum(args.warm_start)
        del state

    response_state = add_training_targets(dataset, args.binding_supervision, args.response_geometry)
    response_columns = None if response_state is None else response_state['indices']
    pose_state = None
    if args.pose_targets:
        from .pocket import fluoride_direction_loss
        from .pocket_targets import add_training_poses
        pose_state = add_training_poses(dataset, args.pose_targets)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay)) if args.ema_decay else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=8, min_lr=1e-5)
    loader_args = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=args.workers,
                       persistent_workers=args.workers > 0)
    training = Subset(dataset, tr)
    validation_data = dataset
    alternate_hash = None
    if args.alternate_geometry:
        verify_geometry_alignment(args.data, args.alternate_geometry)
        alternate = Molecules(args.alternate_geometry, cutoff=args.cutoff)
        alternate_hash = alternate.sha256
        training = MixedGeometries(dataset, alternate, tr, args.alternate_probability)
        if args.validate_alternate:
            validation_data = alternate
    train = DataLoader(training, shuffle=True,
                       generator=torch.Generator().manual_seed(args.seed), **loader_args)
    valid = DataLoader(Subset(validation_data, va), shuffle=False, **loader_args)
    run_config = {**{key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
                  'data_sha256': dataset.sha256, 'mean': mean, 'scale': scale,
                  'torch': str(torch.__version__), 'numpy': str(np.__version__),
                  'parameters': sum(x.numel() for x in model.parameters()),
                  'binding_targets': response_state, 'warm_start_sha256': warm_start_sha,
                  'pose_targets_provenance': pose_state,
                  'alternate_geometry_sha256': alternate_hash,
                  'validation_geometry_sha256': validation_data.sha256,
                  'selection': 'minimum validation MAE for the supplied split; test scoring is separate',
                  'determinism': 'seeded RNGs; CUDA index_add may have nondeterministic rounding'}
    (args.output/'config.json').write_text(json.dumps(run_config, indent=2)+'\n')
    np.savez_compressed(args.output/'split_manifest.npz', mol_id=dataset.ids, split=dataset.labels)
    best, best_epoch = float('inf'), 0
    validation_ids = dataset.ids[va].tolist()
    train_ids = dataset.ids[tr].tolist()
    with (args.output/'history.jsonl').open('w') as history:
        if args.warm_start:
            _, y, yp = predict(model, valid, args.device, mean, scale)
            row = dict(epoch=0, validation_mae=float(np.mean(abs(y-yp))), warm_start=True)
            history.write(json.dumps(row)+'\n'); history.flush(); print(json.dumps(row), flush=True)
        for epoch in range(1, args.epochs+1):
            start = time.monotonic(); model.train(); total, count = 0., 0
            auxiliary_total = 0.
            for data in train:
                batch = move(data, args.device)
                optimizer.zero_grad(set_to_none=True)
                auxiliary_weight = 0.
                if pose_state is not None:
                    pred, pocket = model(batch, return_pocket=True)
                    auxiliary = fluoride_direction_loss(pocket, batch['pose_target'])
                    auxiliary_weight = args.pose_weight
                elif response_columns is not None:
                    pred, response = model(batch, return_response=True)
                    auxiliary = torch.nn.functional.l1_loss(
                        response[:, response_columns], batch['response_target'])
                    auxiliary_weight = args.binding_weight
                else:
                    pred = model(batch)
                fia_loss = torch.nn.functional.l1_loss(pred, (batch['y']-mean)/scale)
                loss = fia_loss
                if auxiliary_weight:
                    loss = loss + auxiliary_weight * auxiliary
                    auxiliary_total += auxiliary.item() * len(pred)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
                total += fia_loss.item()*len(pred)*scale; count += len(pred)
            evaluated = model if ema is None else ema.module
            _, y, yp = predict(evaluated, valid, args.device, mean, scale)
            mae = float(np.mean(abs(y-yp)))
            schedule.step(mae)
            if mae < best:
                best, best_epoch = mae, epoch
                pending = args.output/'best.pt.partial'
                torch.save(dict(model=evaluated.state_dict(), model_config=config, mean=mean, scale=scale,
                                epoch=epoch, validation_mae=mae, data_sha256=dataset.sha256,
                                data_content_sha256=dataset.content_sha256,
                                train_ids=train_ids, validation_ids=validation_ids,
                                feature_mode=args.features, feature_state=dataset.feature_state,
                                binding_targets=response_state, warm_start_sha256=warm_start_sha,
                                pose_targets_provenance=pose_state,
                                alternate_geometry_sha256=alternate_hash, ema_decay=args.ema_decay,
                                validation_geometry_sha256=validation_data.sha256,
                                seed=args.seed), pending)
                pending.replace(args.output/'best.pt')
            row = dict(epoch=epoch, train_mae=total/count, validation_mae=mae,
                       best_validation_mae=best, best_epoch=best_epoch,
                       lr=optimizer.param_groups[0]['lr'], seconds=time.monotonic()-start)
            if response_columns is not None:
                row['training_response_mae_normalized'] = auxiliary_total/count
            if pose_state is not None:
                row['training_pose_cross_entropy'] = auxiliary_total/count
            history.write(json.dumps(row)+'\n'); history.flush(); print(json.dumps(row), flush=True)
            if epoch-best_epoch >= args.patience: break


if __name__ == '__main__': main()
