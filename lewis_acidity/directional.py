"""PyG DimeNet++ and a site-conditioned binding-response readout.

No QM9 weights are used. max_num_neighbors=118 covers every atom in FIA49k
without the default 32-neighbor truncation. This is a fresh PyTorch baseline,
not a claim to reproduce the legacy TensorFlow checkpoint or training schedule.
"""
import torch
from torch import nn

from .model import mlp, scatter_sum


class DirectionalNet(nn.Module):
    def __init__(self, hidden=128, layers=4, cutoff=5., readout='sum', geometry=True,
                 binding_readout=False, center_messages=False, pocket='none', **unused):
        super().__init__()
        if readout != 'sum' or not geometry or cutoff <= 0:
            raise ValueError('DimeNet++ reference uses geometric inputs and sum readout')
        from torch_geometric.nn.models import DimeNetPlusPlus
        self.network = DimeNetPlusPlus(hidden_channels=hidden, out_channels=1, num_blocks=layers,
            int_emb_size=64, basis_emb_size=8, out_emb_channels=256,
            num_spherical=7, num_radial=6, cutoff=cutoff, max_num_neighbors=118)
        self.binding_readout = binding_readout
        self.pocket = None
        if pocket != 'none':
            if pocket not in {'isotropic', 'directional'} or binding_readout:
                raise ValueError('Choose one valid directional extension')
            from .pocket import FluoridePocket
            self.pocket = FluoridePocket(hidden, pocket == 'directional')
        self.center_messages = center_messages
        if center_messages:
            if not binding_readout:
                raise ValueError('Center-conditioned messages require the binding readout')
            self.register_buffer('site_radii', torch.linspace(0., 8., 9))
            self.site_gate = nn.Linear(2 * len(self.site_radii), hidden)
            nn.init.zeros_(self.site_gate.weight)
            nn.init.zeros_(self.site_gate.bias)
        if binding_readout:
            from .binding_response import TARGETS
            self.site_projection = nn.Sequential(nn.LayerNorm(512), mlp(512, hidden, hidden))
            self.response_head = mlp(hidden, hidden, len(TARGETS))
            self.fia_correction = mlp(hidden + len(TARGETS), hidden, 1)
            nn.init.zeros_(self.fia_correction[-1].weight)
            nn.init.zeros_(self.fia_correction[-1].bias)

    def forward(self, batch, return_response=False, return_pocket=False):
        if int(batch['z'].max()) >= 95:
            raise ValueError('PyG DimeNet atomic embedding supports Z<95')
        if not self.binding_readout and self.pocket is None:
            return self.network(batch['z'], batch['r'], batch['batch']).squeeze(-1)
        base, atoms = self.atom_outputs(batch['z'], batch['r'], batch['batch'], batch['center'])
        molecule = batch['batch']
        counts = batch['counts']
        fia = scatter_sum(base, molecule, len(counts)).squeeze(-1)
        if self.pocket is not None:
            update, auxiliary = self.pocket(batch, atoms)
            return (fia + update, auxiliary) if return_pocket else fia + update
        pooled = scatter_sum(atoms, molecule, len(counts)) / counts[:, None]
        site = self.site_projection(torch.cat([atoms[batch['center']], pooled], dim=-1))
        response = self.response_head(site)
        correction = self.fia_correction(torch.cat([site, response], dim=-1)).squeeze(-1)
        fia = fia + correction
        return (fia, response) if return_response else fia

    def atom_outputs(self, z, pos, molecule, centers):
        """Run the PyG 2.6.1 directional core and retain the final atom features.

        This forward adapts MIT-licensed PyG DimeNet++ (see THIRD_PARTY.md).
        All interaction layers, output projections and weights are shared with
        the standard model. The final projection exposes its input directly.
        """
        from torch_geometric.nn.models.dimenet import radius_graph, scatter, triplets

        net = self.network
        edges = radius_graph(pos, r=net.cutoff, batch=molecule,
                             max_num_neighbors=net.max_num_neighbors)
        i, j, idx_i, idx_j, idx_k, idx_kj, idx_ji = triplets(edges, num_nodes=len(z))
        dist = (pos[i] - pos[j]).square().sum(-1).sqrt()
        jk, ij = pos[idx_j] - pos[idx_k], pos[idx_i] - pos[idx_j]
        angle = torch.atan2(torch.cross(ij, jk, dim=1).norm(dim=-1), (ij * jk).sum(-1))
        rbf, sbf = net.rbf(dist), net.sbf(dist, angle, idx_kj)
        x = net.emb(z, rbf, i, j)
        if self.center_messages:
            radius = (pos - pos[centers[molecule]]).norm(dim=-1)
            relative = torch.exp(-(radius[:, None] - self.site_radii).square())
            # Orient the gate along j->i while keeping the scalar geometry invariant.
            gate = 1. + .1 * torch.tanh(self.site_gate(torch.cat([relative[i], relative[j]], dim=-1)))

        projected = z.new_zeros((len(z), 1), dtype=pos.dtype)
        for level, output in enumerate(net.output_blocks):
            if level:
                x = net.interaction_blocks[level - 1](x, rbf, sbf, idx_kj, idx_ji)
            if self.center_messages:
                x = x * gate
            if level < len(net.output_blocks) - 1:
                projected = projected + output(x, rbf, i, num_nodes=len(z))
        hidden = scatter(output.lin_rbf(rbf) * x, i, dim=0, dim_size=len(z), reduce='sum')
        hidden = output.lin_up(hidden)
        for linear in output.lins:
            hidden = output.act(linear(hidden))
        return projected + output.lin(hidden), hidden
