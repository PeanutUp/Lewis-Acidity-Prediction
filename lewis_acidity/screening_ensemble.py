"""Fit a single-geometry screening ensemble and score a frozen recipe."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .binding_study import aligned_files, paired_interval
from .ensemble import blend_predictions, fit_weights
from .prepare import checksum


def dataset_index(path):
    with np.load(path, allow_pickle=False) as data:
        offsets = np.r_[0, np.cumsum(data['N'][:-1])]
        return pd.DataFrame(
            dict(split=data['split'], target=data['y'], center=data['Z'][offsets + data['center_index']]),
            index=pd.Index(data['mol_id'], name='mol_id'))


def family_predictions(families, data, split):
    truth = data.loc[data.split.eq(split), 'target']
    return {name: aligned_files(directories, split, truth) for name, directories in families.items()}


def center_weights(values, truth, centers, conditioned):
    prior = np.zeros(len(values))
    prior[0] = 1.
    common = fit_weights(values, truth, prior, penalty=.15)
    local = {}
    if conditioned:
        for element in np.unique(centers):
            family = centers == element
            if family.sum() >= 100:
                weight = fit_weights(values[:, family], truth[family], common, penalty=1.0)
                local[str(int(element))] = weight.tolist()
    return dict(default=common.tolist(), by_center=local)


def fit(args):
    if not args.family:
        raise ValueError('Fitting requires a reference family and candidate families')
    families = {name: [Path(p) for p in paths] for name, *paths in args.family}
    if (len(families) != len(args.family) or any(not runs for runs in families.values())
            or set(families) & {'weighted', 'split', 'target', 'center', 'group_key'}):
        raise ValueError('Family names must be unique and each family needs at least one run')
    data = dataset_index(args.data)
    selection = data.loc[data.split.eq('validate')]
    y, z = selection.target.to_numpy(), selection.center.to_numpy()
    groups = pd.read_csv(args.scaffold_manifest).set_index('Compound', verify_integrity=True)
    groups = groups.loc[selection.index, 'group_key']
    predictions = family_predictions(families, data, 'validate')
    values = np.asarray([ensemble.y_pred for _, ensemble in predictions.values()])
    folds = list(GroupKFold(n_splits=5).split(selection, groups=groups))
    scores = {'reference': float(np.mean(abs(values[0] - y)))}
    for method in ['global', 'acceptor_element']:
        response = np.zeros(len(y))
        for training, held_out in folds:
            weights = center_weights(values[:, training], y[training], z[training], method == 'acceptor_element')
            response[held_out] = blend_predictions(values[:, held_out], z[held_out], weights)
        scores[method] = float(np.mean(abs(response - y)))
    selected = min(scores, key=scores.get)
    if selected == 'reference':
        weights = dict(default=[1.] + [0.] * (len(families) - 1), by_center={})
    else:
        weights = center_weights(values, y, z, selected == 'acceptor_element')

    # Represent the family mean with uniform shares within the family.
    def member_weights(vector):
        return [float(weight) / len(paths) for weight, paths in zip(vector, families.values()) for _ in paths]

    destination = args.recipe.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    def relative(path):
        return os.path.relpath(Path(path).resolve(), destination.parent)

    # Members that carry no signal for any accepting element need no forward pass.
    expanded = dict(default=member_weights(weights['default']),
                    by_center={k: member_weights(v) for k, v in weights['by_center'].items()})
    active = np.asarray(expanded['default']) > 0
    for vector in expanded['by_center'].values():
        active |= np.asarray(vector) > 0
    checkpoints = [run/'best.pt' for family in families.values() for run in family]
    active_paths = [path for path, keep in zip(checkpoints, active) if keep]
    active_weights = dict(default=np.asarray(expanded['default'])[active].tolist(),
                          by_center={k: np.asarray(v)[active].tolist()
                                     for k, v in expanded['by_center'].items()})
    recipe = dict(version=1, selected=selected, validation_group_cv_mae=scores,
                  models=[dict(path=relative(path), sha256=checksum(path)) for path in active_paths],
                  weights=active_weights, family_weights=weights,
                  families={name: [relative(p) for p in paths] for name, paths in families.items()},
                  data=relative(args.data), data_sha256=checksum(args.data),
                  scaffold_manifest=relative(args.scaffold_manifest))
    destination.write_text(json.dumps(recipe, indent=2) + '\n')
    print(json.dumps(dict(selected=selected, validation=scores, family_weights=weights), indent=2))


def score(args):
    recipe = json.loads(args.recipe.read_text())
    parent = args.recipe.resolve().parent
    data_path = parent / recipe['data']
    if checksum(data_path) != recipe['data_sha256']:
        raise ValueError('Scoring data differs from the validation recipe')
    data = dataset_index(data_path)
    families = {name: [parent/p for p in paths] for name, paths in recipe['families'].items()}
    reference = next(iter(families))
    groups = pd.read_csv(parent / recipe['scaffold_manifest']).set_index('Compound', verify_integrity=True)
    cols = ['Compound', 'ca_class', 'denticity_class', 'ligand_smiles']
    meta = pd.read_csv(data_path.parent/'FIA49k.csv.gz', usecols=cols).set_index('Compound', verify_integrity=True)
    data = data.join(meta, validate='one_to_one').join(groups[['group_key']], validate='one_to_one')
    seen = set(data.loc[data.split.isin(['train', 'validate']), 'group_key'].dropna())
    splits = args.split or [s for s in data.split.unique() if s.startswith('test')]
    if not set(splits) <= set(data.split.unique()) - {'train'}:
        raise ValueError('Choose validation or held-out scoring splits')
    model_columns = list(families) + ['weighted']
    results, predictions = [], []
    for split in splits:
        subset = data.loc[data.split.eq(split)].copy()
        pred = family_predictions(families, data, split)
        values = np.asarray([ensemble.y_pred for _, ensemble in pred.values()])
        for model, out in zip(model_columns[:-1], values):
            subset[model] = out
        subset['weighted'] = blend_predictions(values, subset.center, recipe['family_weights'])
        predictions.append(subset)
    combined = pd.concat(predictions)
    sections = list(combined.groupby('split'))
    external = combined.loc[combined.split.str.match(r'test_[2-6]$')]
    if len(external):
        sections.append(('external pooled', external))
    for split, subset in sections:
        cohorts = {'overall': np.ones(len(subset), dtype=bool)}
        if split == 'test':
            cohorts |= {'P(III)': subset.ca_class.eq('P(III)'), 'tridentate': subset.denticity_class.eq('tri'),
                        'unseen scaffold combinations': ~subset.group_key.isin(seen)}
        for label, select in cohorts.items():
            view = subset.loc[select]
            if len(view) < 2:
                continue
            groups = view.group_key.fillna(view.ligand_smiles).fillna(pd.Series(view.index, index=view.index))
            base = (view[reference] - view.target).abs()
            for model in model_columns:
                err = (view[model] - view.target).abs()
                gain = base - err
                (low, high), n_groups = paired_interval(gain, groups)
                results.append(dict(split=split, cohort=label, n=len(view), model=model, mae=err.mean(),
                                    gain=gain.mean(), ci95_low=low, ci95_high=high, n_groups=n_groups))
    if args.output is None:
        raise ValueError('Scoring requires --output')
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(results)
    table.to_csv(args.output/'metrics.csv', index=False)
    combined[['split', 'target', *model_columns]].to_csv(args.output/'predictions.csv.gz', compression='gzip')
    print(table.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['fit', 'score'])
    p.add_argument('--recipe', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    p.add_argument('--scaffold-manifest', type=Path, default=Path('reports/grouped_scaffold/manifest.csv'))
    p.add_argument('--family', nargs='+', action='append', metavar=('NAME', 'RUN'))
    p.add_argument('--split', action='append')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.mode == 'fit':
        fit(args)
    else:
        score(args)


if __name__ == '__main__':
    main()
