"""Encode virtual fluoride positions around the accepting atom."""
import torch
from torch import nn
from torch.nn.functional import normalize

from .model import mlp


def candidate_directions(relative, covalent_sum, mask):
    """Use donor axes, their pair normals, and the opposing mean direction."""
    distances = relative.norm(dim=-1)
    ratio = distances / covalent_sum.clamp_min(.01)
    candidates = mask & (distances > .05)
    ratio = ratio.masked_fill(~candidates, torch.inf)
    values, nearest = ratio.topk(min(5, ratio.shape[1]), largest=False)
    selected = relative.gather(1, nearest[..., None].expand(-1, -1, 3))
    donors = values <= 1.35
    # Always include the nearest atom in small or unusually open structures.
    donors[:, 0] |= values[:, 0].isfinite()
    units = normalize(selected, dim=-1) * donors[..., None]
    i, j = torch.triu_indices(units.shape[1], units.shape[1], offset=1, device=units.device)
    normals = torch.cross(units[:, i], units[:, j], dim=-1)
    normal_mask = normals.norm(dim=-1) > .08
    normals = normalize(normals, dim=-1)
    gap = -units.sum(dim=1, keepdim=True)
    open_mask = gap.norm(dim=-1) > .08
    gap = normalize(gap, dim=-1)
    directions = torch.cat((units, -units, normals, -normals, gap, torch.zeros_like(gap)), dim=1)
    valid = torch.cat((donors, donors, normal_mask, normal_mask, open_mask,
                       torch.ones_like(open_mask)), dim=1)
    return directions, valid


class FluoridePocket(nn.Module):
    def __init__(self, hidden, directional, scalar_channels=256, vector_channels=0):
        super().__init__()
        from rdkit import Chem

        period = Chem.GetPeriodicTable()
        self.register_buffer('covalent_radii', torch.tensor([0.] + [period.GetRcovalent(z) for z in range(1, 119)]))
        self.register_buffer('shells', torch.tensor([.9, 1.4, 1.9, 2.5, 3.2, 4.1, 5.3, 7.0]))
        self.directional = directional
        self.element = nn.Embedding(119, 16)
        self.project = nn.Sequential(nn.LayerNorm(scalar_channels + 16),
                                     nn.Linear(scalar_channels + 16, 24), nn.SiLU())
        self.vector = nn.Linear(vector_channels, 16, bias=False) if vector_channels else None
        self.encode = mlp(25 * len(self.shells) + 24 + (16 if self.vector else 0), hidden, hidden)
        self.attention = nn.Linear(hidden, 1)
        self.correction = mlp(hidden + 48, hidden, 1)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, batch, atom_features, vectors=None):
        from torch_geometric.utils import to_dense_batch

        z, center, membership = batch['z'], batch['center'], batch['batch']
        radial = batch['r'] - batch['r'][center[membership]]
        atom = self.project(torch.cat([atom_features, self.element(z)], dim=-1))
        covalent = self.covalent_radii[z] + self.covalent_radii[z[center[membership]]]
        nodes, present = to_dense_batch(torch.cat([radial, covalent[:, None], atom], dim=-1), membership,
                                        batch_size=len(center))
        relative, covalent_sum, features = nodes[..., :3], nodes[..., 3], nodes[..., 4:]
        directions, valid = candidate_directions(relative, covalent_sum, present)
        # Covalent radii set a reference probe distance. No true adduct coordinates are used here.
        radius = 1.22 * (self.covalent_radii[z[center]] + self.covalent_radii[9])
        squared = relative.square().sum(dim=-1)[:, None, :] + radius[:, None, None].square()
        if self.directional:
            along = torch.einsum('bdc,bac->bda', directions, relative)
            squared = squared - 2 * radius[:, None, None] * along
        else:
            squared = squared.expand(-1, directions.shape[1], -1)
        distance = squared.clamp_min(1e-8).sqrt()
        occupancies = torch.exp(-2.5 * (distance[..., None] - self.shells).square())
        occupancies = occupancies * present[:, None, :, None]
        augmented = torch.cat([features, torch.ones_like(features[..., :1])], dim=-1)
        shells = torch.einsum('bdak,bah->bdkh', occupancies, augmented).flatten(-2)
        site = atom[center]
        pieces = [shells, site[:, None].expand(-1, shells.shape[1], -1)]
        if self.vector is not None:
            local_vectors = self.vector(vectors[center, :3])
            if self.directional:
                projected = torch.einsum('bdc,bch->bdh', directions, local_vectors)
            else:
                projected = local_vectors.norm(dim=1)[:, None].expand(-1, shells.shape[1], -1)
            pieces.append(projected)
        context = self.encode(torch.cat(pieces, dim=-1))
        scores = self.attention(context).squeeze(-1).masked_fill(~valid, -1e4)
        log_weights = scores.log_softmax(dim=-1)
        pocket = (context * log_weights.exp()[..., None]).sum(dim=1)
        average = (features * present[..., None]).sum(dim=1) / batch['counts'][:, None]
        update = self.correction(torch.cat([pocket, site, average], dim=-1)).squeeze(-1)
        return update, (directions, valid, log_weights)


def strongest_physical_probe(valid, log_weights):
    """Index the highest-weight physical probe in each molecule."""
    return log_weights[:, :-1].masked_fill(~valid[:, :-1], -torch.inf).argmax(dim=-1)


def fluoride_direction_loss(auxiliary, target):
    directions, valid, log_weights = auxiliary
    physical = valid.clone()
    physical[:, -1] = False
    cosine = (directions * target[:, None, :3]).sum(dim=-1)
    distribution = (cosine / .14).masked_fill(~physical, -1e4).softmax(dim=-1)
    use = target[:, -1] * physical.any(dim=-1)
    cross_entropy = -(distribution * log_weights).sum(dim=-1)
    return (cross_entropy * use).sum() / use.sum().clamp_min(1.)
