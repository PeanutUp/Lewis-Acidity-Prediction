"""Shared layers and checkpoint model construction."""

from torch import nn


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


def scatter_sum(x, indices, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, indices, x)


def build_model(config):
    from .vector_net import VectorNet

    options = dict(config)
    kind = options.pop('kind', 'visnet')
    if kind != 'visnet':
        raise ValueError(f'Expected a ViSNet checkpoint, received {kind!r}')
    return VectorNet(**options)
