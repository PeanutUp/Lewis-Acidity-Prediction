"""Compare the information in observed adduct geometry, charges, and FIA.

These controls require an optimized adduct at prediction time. They address the
information content of measured responses, separately from auxiliary supervision.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .binding_response import ENERGY, GEOMETRY
from .tabular import CATEGORICAL, META, QM, TARGET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('.data/la-PBEh3c.npz'))
    parser.add_argument('--diagnostics', type=Path, default=Path('reports/geometry_diagnostics.csv'))
    parser.add_argument('--site-geometry', type=Path, default=Path('reports/chemistry/center_geometry.csv'))
    parser.add_argument('--split', choices=['validate', 'test'], default='validate')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    columns = [
        'Compound', TARGET, *CATEGORICAL, *META, *QM, *ENERGY,
        'fa-ca_loewdin_charge-PBEh3c', 'fa-F_loewdin_charge-PBEh3c',
    ]
    metadata = pd.read_csv(args.data.parent / 'FIA49k.csv.gz', usecols=columns).set_index(
        'Compound', verify_integrity=True)
    with np.load(args.data, allow_pickle=False) as source:
        ids, labels = source['mol_id'], source['split']
        if not np.allclose(metadata.loc[ids, TARGET], source['y'], atol=1e-6, rtol=0):
            raise ValueError('FIA labels differ from dataset')
    selected = (labels == 'train') | (labels == args.split)
    data = metadata.loc[ids[selected]].copy()
    train = labels[selected] == 'train'
    diagnostics = pd.read_csv(args.diagnostics, usecols=['Compound', *GEOMETRY])
    site = pd.read_csv(args.site_geometry, usecols=['Compound', 'angle_sum', 'min_angle'])
    descriptors = pd.read_csv(args.data.parent / 'rdkit_descriptors.csv.gz', index_col=0)
    descriptors = descriptors.add_prefix('rdkit_')
    data = data.join(diagnostics.set_index('Compound', verify_integrity=True), validate='one_to_one')
    data = data.join(site.set_index('Compound', verify_integrity=True), validate='one_to_one')
    data = data.join(descriptors, validate='one_to_one')
    data['center_charge_change'] = data['fa-ca_loewdin_charge-PBEh3c'] - data['la-ca_loewdin_charge-PBEh3c']
    electronic = ['center_charge_change', 'fa-F_loewdin_charge-PBEh3c']
    molecular = [col for col in descriptors if data.loc[train, col].nunique() > 1]
    baseline = [*META, *QM, 'angle_sum', 'min_angle', *molecular]
    arms = {
        'acid': [],
        'acid_adduct_geometry': list(GEOMETRY),
        'acid_adduct_charge': electronic,
        'acid_adduct_geometry_charge': [*GEOMETRY, *electronic],
        'acid_adduct_energy': list(ENERGY),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    params = dict(max_iter=400, learning_rate=.05, max_leaf_nodes=31, l2_regularization=1.,
                  early_stopping=False, random_state=20261201, loss='absolute_error')
    acid, held_out = data.loc[train], data.loc[~train]
    with threadpool_limits(limits=args.threads):
        for name, response in arms.items():
            transform = ColumnTransformer([
                ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL),
                ('numeric', 'passthrough', [*baseline, *response]),
            ])
            model = HistGradientBoostingRegressor(**params)
            model.fit(transform.fit_transform(acid), acid[TARGET])
            estimate = model.predict(transform.transform(held_out))
            out = args.output / name
            out.mkdir(exist_ok=True)
            pd.DataFrame(dict(mol_id=held_out.index, y_true=held_out[TARGET].to_numpy(),
                              y_pred=estimate)).to_csv(out / f'{args.split}.csv', index=False)
            print(name, float(np.mean(abs(estimate - held_out[TARGET]))), flush=True)
    (args.output / 'protocol.json').write_text(json.dumps(dict(
        estimator=params, acid_base=[*CATEGORICAL, *baseline], response_features=arms,
        split=args.split, adduct_input='Observed PBEh-3c responses at inference for augmented arms',
        target=TARGET), indent=2) + '\n')


if __name__ == '__main__':
    main()
