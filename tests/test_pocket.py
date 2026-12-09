import numpy as np
import pytest
import torch

from lewis_acidity.data import collate
from lewis_acidity.model import build_model
from lewis_acidity.pocket import candidate_directions, fluoride_direction_loss
from lewis_acidity.pocket_targets import aligned_direction
from lewis_acidity.predict import predict_files


def test_center_alignment_recovers_fluoride_direction():
    z = np.array([5, 7, 8, 6])
    acid = np.array([[0., 0., 0.], [1.4, 0., 0.], [0., 1.5, 0.], [-1.4, -.4, 0.]])
    rotation = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
    adduct = np.vstack([acid, [0., 0., 1.6]]) @ rotation + [5., 3., 1.]
    pose = aligned_direction(z, acid, adduct, 0)
    np.testing.assert_allclose(pose, [0., 0., 1., 1., 0.], atol=1e-6)


def test_pocket_has_finite_control_for_a_single_atom():
    position = torch.zeros((1, 1, 3))
    directions, valid = candidate_directions(position, torch.ones((1, 1)),
                                             torch.ones((1, 1), dtype=torch.bool))
    assert valid.sum() == 1
    logits = torch.zeros_like(valid, dtype=torch.float32).masked_fill(~valid, -1e4)
    loss = fluoride_direction_loss((directions, valid, logits.log_softmax(-1)),
                                   torch.tensor([[0., 0., 1., 1.]]))
    assert loss.item() == 0.


def test_xyz_prediction_returns_a_physical_direction_when_available(tmp_path):
    for dependency in ('torch_geometric', 'torch_cluster', 'rdkit'):
        pytest.importorskip(dependency)
    config = dict(kind='visnet', pocket='directional', readout='sum', hidden=16, layers=1, cutoff=5.)
    model = build_model(config)
    checkpoint = tmp_path / 'model.pt'
    torch.save(dict(model=model.state_dict(), model_config=config, mean=0., scale=1.), checkpoint)
    acid = tmp_path / 'acid.xyz'
    acid.write_text('2\nacid\nB 0 0 0\nH 1 0 0\n')
    atom = tmp_path / 'atom.xyz'
    atom.write_text('1\natom\nB 0 0 0\n')

    outputs = predict_files([checkpoint], [acid, atom], direction=True)
    axes = ['fluoride_direction_x', 'fluoride_direction_y', 'fluoride_direction_z']
    np.testing.assert_allclose(np.abs(outputs.loc[0, axes].to_numpy(dtype=float)), [1., 0., 0.])
    assert outputs.loc[1, axes].isna().all()
    plain = predict_files([checkpoint], [acid, atom])
    np.testing.assert_allclose(outputs[plain.columns[1]], plain[plain.columns[1]])


@pytest.mark.parametrize('kind', ['dimenet', 'visnet'])
def test_virtual_fluoride_prediction_is_invariant_to_geometry_frame_and_order(kind):
    for dependency in ('torch_geometric', 'torch_cluster', 'torch_sparse', 'rdkit'):
        pytest.importorskip(dependency)
    torch.manual_seed(2)
    config = dict(kind=kind, readout='sum', hidden=16, layers=1)
    reference = build_model(config).eval()
    pocket = build_model(dict(config, pocket='directional')).eval()
    pocket.network.load_state_dict(reference.network.state_dict())
    z = torch.tensor([5, 8, 7, 6, 9])
    position = torch.tensor([[0., 0., 0.], [1.4, 0., 0.], [0., 1.6, 0.],
                             [-1.2, -.3, .08], [2.1, .7, -.5]])

    def item(numbers, r, center):
        return dict(z=numbers, r=r, center=center, y=0., index=0,
                    edges=torch.empty((2, 0), dtype=torch.long))

    raw = collate([item(z, position, 0)])
    torch.testing.assert_close(reference(raw), pocket(raw), atol=1e-6, rtol=1e-5)
    with torch.no_grad():
        pocket.pocket.correction[-1].weight.normal_(std=.05)
        permutation = torch.tensor([3, 1, 4, 2, 0])
        moved = position[permutation].roll(1, dims=1) * torch.tensor([-1., 1., 1.]) + 2.
        transformed = collate([item(z[permutation], moved, 4)])
        torch.testing.assert_close(pocket(raw), pocket(transformed), atol=1e-5, rtol=1e-5)
