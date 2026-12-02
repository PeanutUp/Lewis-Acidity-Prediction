"""Vector-scalar molecular model with an optional virtual-fluoride interaction."""
from torch import nn

from .model import scatter_sum


class VectorNet(nn.Module):
    def __init__(self, hidden=128, layers=4, cutoff=5., readout='sum', geometry=True,
                 pocket='none', global_dim=0, vector_norm=False, **unused):
        super().__init__()
        if readout != 'sum' or not geometry or cutoff <= 0 or global_dim:
            raise ValueError('ViSNet requires geometric inputs and sum readout')
        if pocket not in {'none', 'isotropic', 'directional'}:
            raise ValueError('Unknown virtual fluoride geometry')
        from torch_geometric.nn.models import ViSNet

        self.network = ViSNet(lmax=1, num_heads=8, hidden_channels=hidden, num_layers=layers,
                              num_rbf=32, max_z=119, cutoff=cutoff, max_num_neighbors=118,
                              vecnorm_type='max_min' if vector_norm else None)
        self.pocket = None
        if pocket != 'none':
            from .pocket import FluoridePocket
            self.pocket = FluoridePocket(hidden, pocket == 'directional', hidden, hidden)

    def forward(self, batch, return_pocket=False):
        z, r, membership = batch['z'], batch['r'], batch['batch']
        if self.pocket is None:
            return self.network(z, r, membership)[0].squeeze(-1)
        scalar, vectors = self.network.representation_model(z, r, membership)
        atomic = self.network.output_model.pre_reduce(scalar, vectors)
        atomic = self.network.prior_model(atomic * self.network.std, z)
        base = scatter_sum(atomic, membership, len(batch['counts'])).squeeze(-1) + self.network.mean
        correction, auxiliary = self.pocket(batch, scalar, vectors)
        return (base + correction, auxiliary) if return_pocket else base + correction
