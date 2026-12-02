"""Benchmark selective quantum refinement at a fixed fraction of molecules."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .binding_response import TARGETS
from .binding_study import aligned_files, paired_interval

BUDGETS = (.05, .10, .20, .40)
PARAMS = dict(max_iter=120, learning_rate=.06, l2_regularization=4., max_leaf_nodes=9,
              min_samples_leaf=75, random_state=20261201)


def load_split(args, split):
    with np.load(args.data, allow_pickle=False) as data:
        mask = data['split'] == split
        truth = pd.Series(data['y'][mask], index=data['mol_id'][mask])
    ref_members, ref = aligned_files(args.reference, split, truth)
    _, response = aligned_files(args.response, split, truth)
    _, refinement = aligned_files([args.refinement], split, truth, prefix='delta_RDKit_LA_QM_')
    root = args.data.parent
    columns = ['ca_class', 'denticity_class', 'ligand_count']
    metadata = pd.read_csv(root / 'FIA49k.csv.gz', usecols=['Compound', *columns])
    metadata = metadata.set_index('Compound', verify_integrity=True).loc[truth.index]
    metadata['predicted_fia'] = ref.y_pred
    metadata['ensemble_spread'] = np.column_stack([frame.y_pred for frame in ref_members]).std(1)
    response = response.loc[:, ['predicted_' + name for name in TARGETS]]
    error = (ref.y_pred - truth).abs()
    benefit = error - (refinement.y_pred - truth).abs()
    groups = pd.read_csv(args.scaffold_manifest).set_index('Compound', verify_integrity=True)
    return metadata, response, error, benefit, groups.loc[truth.index, 'group_key']


def route(validation, evaluation):
    base, response, _, benefit, groups = validation
    eval_base, eval_response, error, eval_benefit, eval_groups = evaluation
    ranks = {'ensemble spread': eval_base.ensemble_spread.to_numpy()}
    for name, raw, evaluated in [
        ('free-acid features', base, eval_base),
        ('with predicted binding response', base.join(response), eval_base.join(eval_response)),
    ]:
        x = pd.get_dummies(raw)
        x_eval = pd.get_dummies(evaluated).reindex(columns=x.columns, fill_value=False)
        estimator = HistGradientBoostingRegressor(**PARAMS)
        if validation is evaluation:
            score = np.zeros(len(x))
            for train, held in GroupKFold(n_splits=5).split(x, groups=groups):
                estimator.fit(x.iloc[train], benefit.iloc[train])
                score[held] = estimator.predict(x.iloc[held])
        else:
            estimator.fit(x, benefit)
            score = estimator.predict(x_eval)
        ranks[name] = score
    rows, decisions = [], []
    for budget in BUDGETS:
        # Failures at the requested refinement step are outside this retrospective dataset.
        take = round(budget * len(error))
        rows.append(dict(budget=budget, route='random (expected)', n_refined=take,
                         mae=error.mean() - (take / len(error)) * eval_benefit.mean()))
        outcomes = {}
        for name, score in ranks.items():
            order = np.argsort(-score, kind='stable')[:take]
            refines = pd.Series(False, index=error.index)
            refines.iloc[order] = True
            outcomes[name] = error - eval_benefit.where(refines, 0.)
            rows.append(dict(budget=budget, route=name, n_refined=take,
                             n_refined_PIII=int((refines & eval_base.ca_class.eq('P(III)')).sum()),
                             n_refined_tri=int((refines & eval_base.denticity_class.eq('tri')).sum()),
                             mae=outcomes[name].mean()))
            decisions.append(pd.DataFrame(dict(mol_id=error.index, budget=budget, route=name,
                                               score=score, refine=refines.to_numpy(),
                                               absolute_error=outcomes[name].to_numpy())))
        delta = outcomes['free-acid features'] - outcomes['with predicted binding response']
        (low, high), n_groups = paired_interval(delta, eval_groups)
        (family_low, family_high), _ = paired_interval(delta, eval_groups, alpha=.05 / len(BUDGETS))
        rows[-1].update(gain_vs_free_acid_router=delta.mean(), ci95_low=low, ci95_high=high,
                        familywise_ci95_low=family_low, familywise_ci95_high=family_high,
                        n_ligand_groups=n_groups)
    return pd.DataFrame(rows), pd.concat(decisions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['validate', 'test'], default='validate')
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--scaffold-manifest', type=Path, default=Path('reports/grouped_scaffold/manifest.csv'))
    parser.add_argument('--reference', type=Path, nargs='+', required=True)
    parser.add_argument('--response', type=Path, nargs='+', required=True)
    parser.add_argument('--refinement', type=Path, default=Path('reports/refinement'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Keep the existing refinement exports intact, including their explicit names.
    validation = load_split(args, 'validate')
    evaluation = validation if args.split == 'validate' else load_split(args, 'test')
    with threadpool_limits(limits=4):
        results, decisions = route(validation, evaluation)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / f'{args.split}_routing.csv', index=False)
    decisions.to_csv(args.output / f'{args.split}_routing_decisions.csv.gz', index=False)
    ends = dict(always_free_acid=evaluation[2].mean(),
                always_refine=(evaluation[2] - evaluation[3]).mean())
    protocol = dict(split=args.split, estimator=PARAMS, **ends,
                    optimization='Rank by predicted reduction in absolute error at a fixed fraction',
                    learning='Validation labels; scaffold-group cross-fit for validation reporting',
                    evaluation='Held-out test of the supplied partition; same number of refinements per policy',
                    compute_budget='Number of molecules requiring adduct calculations, not measured runtime',
                    interval='2000 paired scaffold-group bootstrap resamples with fixed decisions; '
                    'Bonferroni coverage across the four shared budgets')
    (args.output / f'{args.split}_routing_protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
