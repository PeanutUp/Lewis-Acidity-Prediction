"""Convex blends of screening models, optionally conditioned on acceptor element."""
import json
from pathlib import Path

import numpy as np

from .prepare import checksum


def blend_predictions(predictions, centers, weights):
    predictions = np.asarray(predictions, dtype=float)
    centers = np.asarray(centers)
    if predictions.ndim != 2 or centers.shape != (predictions.shape[1],):
        raise ValueError('Ensemble predictions and accepting atoms must align')

    def valid_vector(values):
        vector = np.asarray(values, dtype=float)
        if (vector.shape != (len(predictions),) or not np.isfinite(vector).all()
                or np.any(vector < 0) or not np.isclose(vector.sum(), 1.)):
            raise ValueError('Ensemble weights must form a probability vector over models')
        return vector

    per_molecule = np.broadcast_to(valid_vector(weights['default']), predictions.T.shape).copy()
    for atomic_number, values in weights.get('by_center', {}).items():
        per_molecule[centers == int(atomic_number)] = valid_vector(values)
    return np.sum(predictions.T * per_molecule, axis=1)


def load_recipe(path):
    path = Path(path)
    recipe = json.loads(path.read_text())
    if recipe['version'] != 1:
        raise ValueError('Unknown ensemble recipe version')
    checkpoints = []
    for entry in recipe['models']:
        checkpoint = (path.parent / entry['path']).resolve()
        if checksum(checkpoint) != entry['sha256']:
            raise ValueError(f'Checkpoint differs from the frozen ensemble: {checkpoint}')
        checkpoints.append(checkpoint)
    return checkpoints, recipe['weights']


def fit_weights(predictions, truth, prior, penalty):
    """Estimate nonnegative weights with a smooth absolute-error objective."""
    from scipy.optimize import minimize

    x, y, prior = np.asarray(predictions, dtype=float), np.asarray(truth), np.asarray(prior)
    if len(prior) == 1:
        return prior.copy()

    def objective(w):
        residual = x.T @ w - y
        magnitude = np.hypot(residual, 1.)
        shift = w - prior
        value = magnitude.mean() + penalty * (shift @ shift)
        gradient = x @ (residual / magnitude) / len(y) + 2 * penalty * shift
        return value, gradient

    result = minimize(objective, prior, method='SLSQP', jac=True, bounds=[(0., 1.)] * len(prior),
                      constraints=[dict(type='eq', fun=lambda w: w.sum() - 1.)],
                      options=dict(ftol=1e-10, maxiter=100))
    if not result.success:
        raise RuntimeError(f'Ensemble weight fitting failed: {result.message}')
    weights = np.clip(result.x, 0., 1.)
    return weights / weights.sum()
