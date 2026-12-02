"""Compare frozen FIA predictions using matched molecules and ligand groups."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .binding_response import ENERGY, GEOMETRY, TARGETS
from .metrics import metrics

REFERENCE = 'fia_gas-DSDBLYP'
DISPLACEMENT = GEOMETRY[0]


def aligned_files(directories, split, truth, prefix=''):
    frames = []
    for directory in directories:
        path = Path(directory) / f'{prefix}{split}.csv'
        frame = pd.read_csv(path).set_index('mol_id', verify_integrity=True)
        if set(frame.index) != set(truth.index):
            raise ValueError(f'{path}: partition IDs differ')
        frame = frame.loc[truth.index]
        if not np.allclose(frame.y_true, truth, rtol=0, atol=1e-6):
            raise ValueError(f'{path}: FIA labels differ')
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f'{path}: nonfinite predictions')
        frames.append(frame.drop(columns='y_true'))
    if any(not frame.columns.equals(frames[0].columns) for frame in frames[1:]):
        raise ValueError('Ensemble members have different prediction columns')
    return frames, sum(frames[1:], frames[0].copy()) / len(frames)


def paired_interval(difference, group, repeats=2000, alpha=.05):
    """Resample whole ligand groups and retain molecular weighting."""
    grouped = difference.groupby(group).agg(['sum', 'size'])
    sums, sizes = grouped['sum'].to_numpy(), grouped['size'].to_numpy()
    rng = np.random.default_rng(20261201)
    # Chunking caps the memory footprint for many distinct scaffold groups.
    samples = []
    for start in range(0, repeats, 50):
        indices = rng.integers(len(sums), size=(min(50, repeats - start), len(sums)))
        samples.extend(sums[indices].sum(axis=1) / sizes[indices].sum(axis=1))
    return np.quantile(samples, [alpha / 2, 1 - alpha / 2]).tolist(), len(sums)


def compare(data, predictions, reference, displacement_threshold, variants):
    truth = data[REFERENCE]
    scopes = {
        'overall': np.ones(len(data), dtype=bool),
        **{f'denticity:{name}': data.denticity_class.eq(name) for name in ['mono', 'bi', 'tri']},
        **{f'center:{name}': data.ca_class.eq(name) for name in sorted(data.ca_class.unique())},
        'high displacement': data[DISPLACEMENT] > displacement_threshold,
        'other displacement': data[DISPLACEMENT] <= displacement_threshold,
    }
    if 'unseen_scaffold' in data:
        scopes['unseen scaffold combination'] = data.unseen_scaffold
        scopes['unseen scaffold combination, P(III)'] = data.unseen_scaffold & data.ca_class.eq('P(III)')
    reference_error = (predictions[reference].y_pred - truth).abs()
    rows, response_rows, seed_rows = [], [], []
    for name, pred in predictions.items():
        error = (pred.y_pred - truth).abs()
        for cohort, mask in scopes.items():
            actual, forecast = truth[mask], pred.y_pred[mask]
            if len(actual) < 2:
                continue
            gain = reference_error[mask] - error[mask]
            (low, high), groups = paired_interval(gain, data.loc[mask, 'group'])
            result = metrics({mid: (value, forecast[mid]) for mid, value in actual.items()})
            rows.append(dict(arm=name, cohort=cohort, seed_count=len(variants[name]), **result,
                             gain_vs_reference_kjmol=gain.mean(), ci95_low=low, ci95_high=high,
                             n_ligand_groups=groups))
        for index, member in enumerate(variants[name], start=1):
            residual = (member.y_pred - truth).abs()
            for cohort in ['overall', 'denticity:tri', 'center:P(III)', 'high displacement']:
                if cohort in scopes:
                    selected = residual[scopes[cohort]]
                    seed_rows.append(dict(arm=name, member=index, cohort=cohort,
                                          n=len(selected), mae=selected.mean()))
        for target in TARGETS:
            column = 'predicted_' + target
            if column not in pred:
                continue
            for cohort in ['overall', 'denticity:tri', 'center:P(III)', 'high displacement']:
                if cohort not in scopes:
                    continue
                mask = scopes[cohort]
                observed = data.loc[mask, target]
                forecast = pred.loc[mask, column]
                class_baseline = data.loc[mask, 'class_median_' + target]
                response_gain = (class_baseline - observed).abs() - (forecast - observed).abs()
                (low, high), groups = paired_interval(response_gain, data.loc[mask, 'group'])
                response_rows.append(dict(arm=name, cohort=cohort, target=target, n=len(observed),
                                          mae=(forecast - observed).abs().mean(),
                                          train_median_mae=(data.attrs['train_median'][target] - observed).abs().mean(),
                                          train_class_denticity_median_mae=(class_baseline - observed).abs().mean(),
                                          gain_vs_class_median=response_gain.mean(),
                                          ci95_low=low, ci95_high=high, n_ligand_groups=groups,
                                          within_class_denticity_spearman=(forecast - class_baseline)
                                          .corr(observed - class_baseline, method='spearman'),
                                          spearman=forecast.corr(observed, method='spearman')))
    return rows, response_rows, seed_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--geometry', type=Path, default=Path('reports/geometry_diagnostics.csv'))
    parser.add_argument('--scaffold-manifest', type=Path)
    parser.add_argument('--split', default='validate')
    parser.add_argument('--arm', nargs='+', action='append', metavar=('NAME', 'RUN_DIR'), required=True,
                        help='Name followed by one or more scored run directories. First arm is the reference.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    names = [arm[0] for arm in args.arm]
    if len(names) != len(set(names)) or any(len(arm) < 2 for arm in args.arm):
        parser.error('Each arm requires a unique name and at least one run directory')
    with np.load(args.data, allow_pickle=False) as source:
        ids, labels = source['mol_id'], source['split']
        train, part = ids[labels == 'train'], ids[labels == args.split]
        seen = train if args.split == 'validate' else ids[np.isin(labels, ['train', 'validate'])]
        truth = source['y'][labels == args.split]
    if not len(part) or args.split == 'train':
        parser.error('--split requires a nonempty validation or test cohort')
    columns = ['Compound', 'ca_class', 'denticity_class', 'ligand_smiles', REFERENCE, *ENERGY]
    metadata = pd.read_csv(args.data.parent / 'FIA49k.csv.gz', usecols=columns)
    geometry = pd.read_csv(args.geometry, usecols=['Compound', *GEOMETRY])
    data = metadata.set_index('Compound', verify_integrity=True).join(
        geometry.set_index('Compound', verify_integrity=True), validate='one_to_one')
    threshold = float(data.loc[train, DISPLACEMENT].quantile(.9))
    medians = data.loc[train, list(TARGETS)].median()
    grouping = ['ca_class', 'denticity_class']
    class_medians = data.loc[train].groupby(grouping)[list(TARGETS)].median()
    data = data.loc[part].copy()
    data.attrs['train_median'] = medians.to_dict()
    category = pd.MultiIndex.from_frame(data[grouping])
    for target in TARGETS:
        data['class_median_' + target] = class_medians[target].reindex(category).fillna(medians[target]).to_numpy()
    if not np.allclose(data[REFERENCE], truth, rtol=0, atol=1e-6):
        raise ValueError('Data target and metadata disagree by molecule ID')
    if args.scaffold_manifest:
        groups = pd.read_csv(args.scaffold_manifest).set_index('Compound', verify_integrity=True)
        seen_groups = set(groups.loc[seen, 'group_key'])
        data['group'] = groups.loc[part, 'group_key']
        if data.group.isna().any() or groups.loc[seen, 'group_key'].isna().any():
            raise ValueError('Incomplete scaffold assignment')
        data['unseen_scaffold'] = ~data.group.isin(seen_groups)
    else:
        data['group'] = data.ligand_smiles
    variants, predictions = {}, {}
    for name, *run_dirs in args.arm:
        variants[name], predictions[name] = aligned_files(run_dirs, args.split, data[REFERENCE])
    rows, responses, seeds = compare(data, predictions, names[0], threshold, variants)
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output / f'{args.split}_metrics.csv', index=False)
    pd.DataFrame(responses).to_csv(args.output / f'{args.split}_responses.csv', index=False)
    pd.DataFrame(seeds).to_csv(args.output / f'{args.split}_per_seed.csv', index=False)
    print(table.loc[table.cohort.isin(['overall', 'denticity:tri', 'center:P(III)', 'high displacement',
                                      'unseen scaffold combination']),
                    ['arm', 'cohort', 'n', 'mae', 'gain_vs_reference_kjmol', 'ci95_low', 'ci95_high']]
          .to_string(index=False))


if __name__ == '__main__':
    main()
