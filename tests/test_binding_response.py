import numpy as np
import pandas as pd
import pytest
import torch

from lewis_acidity.binding_response import ENERGY, GEOMETRY, add_training_targets
from lewis_acidity.data import Molecules, collate
from lewis_acidity.model import build_model
from lewis_acidity.predict import predict_files, xyz_item


def test_binding_labels_join_by_id_and_remain_training_only(tmp_path):
    ids = np.array(['a', 'b', 'c', 'd'])
    data = tmp_path / 'acid.npz'
    np.savez(data, mol_id=ids, N=np.ones(4, dtype=int), Z=np.full(4, 5),
             R=np.zeros((4, 3), dtype=np.float32), y=np.arange(4, dtype=float),
             split=['train', 'validate', 'train', 'test'], center_index=np.zeros(4, dtype=int))
    geometry = tmp_path / 'geometry.csv'
    pd.DataFrame({'Compound': ['c', 'a'], **{key: [3., 1.] for key in GEOMETRY}}).to_csv(
        geometry, index=False)
    pd.DataFrame({'Compound': ['d', 'c', 'a'], ENERGY[0]: [999., 40., 20.]}).to_csv(
        tmp_path / 'FIA49k.csv.gz', index=False)
    dataset = Molecules(data)
    state = add_training_targets(dataset, 'both', geometry)
    assert state['mean'][-1] == 30.
    assert collate([dataset[i] for i in [0, 2]])['response_target'].tolist() == [
        [-1.] * 4, [1.] * 4]
    assert 'response_target' not in collate([dataset[i] for i in [1, 3]])


@pytest.mark.parametrize('center_messages', [False, True])
def test_response_forward_matches_original_then_uses_only_acid(tmp_path, center_messages):
    pytest.importorskip('torch_geometric')
    pytest.importorskip('torch_cluster')
    pytest.importorskip('torch_sparse')
    torch.manual_seed(42)
    config = dict(kind='dimenet', hidden=16, layers=1, cutoff=5., readout='sum')
    reference = build_model(config)
    with torch.no_grad():
        for output in reference.network.output_blocks:
            output.lin.weight.normal_(std=.01)
    model_config = dict(config, binding_readout=True, center_messages=center_messages)
    model = build_model(model_config)
    model.network.load_state_dict(reference.network.state_dict())
    xyz = tmp_path / 'acid.xyz'
    xyz.write_text('4\nexample\nB 0 0 0\nF 1 0 0\nH 0 1 0\nH 0 0 1\n')
    acid = xyz_item(xyz, center_index=0, cutoff=5.)
    batch = collate([acid])
    fia, response = model(batch, return_response=True)
    torch.testing.assert_close(fia, reference(batch))
    assert response.shape == (1, 4)
    response.abs().mean().backward()
    assert model.network.emb.emb.weight.grad.abs().sum() > 0
    if center_messages:
        assert model.site_gate.weight.grad.abs().sum() > 0

    with torch.no_grad():
        model.fia_correction[-1].weight.normal_(std=.01)
        expectation = model(batch).item() * 17. + 123.
        order = torch.tensor([3, 2, 0, 1])
        shifted = dict(acid, z=acid['z'][order], r=acid['r'][order].roll(1, dims=1) + 2., center=2)
        torch.testing.assert_close(model(batch), model(collate([shifted])), atol=1e-5, rtol=1e-5)
    checkpoint = tmp_path / 'binding.pt'
    torch.save(dict(model=model.state_dict(), model_config=model_config,
                    mean=123., scale=17.), checkpoint)
    prediction = predict_files([checkpoint], [xyz]).predicted_fia_gas_DSDBLYP_kJ_mol.iloc[0]
    assert prediction == pytest.approx(expectation, abs=1e-5)
