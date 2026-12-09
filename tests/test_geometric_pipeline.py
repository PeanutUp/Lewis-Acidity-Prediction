import numpy as np
import pytest
import torch

from lewis_acidity.data import Molecules, collate, content_fingerprint, split_indices
from lewis_acidity.model import build_model
from lewis_acidity.predict import predict_files, xyz_item
from lewis_acidity.prepare import parse_xyz


def test_geometry_parser_rejects_invalid_records():
    invalid = ['1\ncomment\nXx 0 0 0', '2\ncomment\nC 0 0 0', '1\ncomment\nB nan 0 0']
    for text in invalid:
        with pytest.raises(ValueError):
            parse_xyz(text)
    numbers, _ = parse_xyz('2\ncomment\nSn 0 0 0\nTe 1 0 0')
    assert numbers.tolist() == [50, 52]


def test_official_split_manifest_is_disjoint_and_reproducible():
    labels = ['train', 'test', 'validate', 'test_2', 'train']
    first, second = split_indices(labels), split_indices(labels)
    assert all(np.array_equal(first[name], second[name]) for name in first)
    assert len(set(np.concatenate(list(first.values())))) == len(labels)
    with pytest.raises(ValueError):
        split_indices(['train', 'validation_typo'])


def test_unlabeled_xyz_inference_reuses_checkpoint_scaling(tmp_path):
    pytest.importorskip('torch_geometric')
    pytest.importorskip('torch_cluster')
    torch.manual_seed(7)
    config = dict(hidden=16, layers=2, cutoff=5., kind='visnet', pocket='none')
    model = build_model(config).eval()
    checkpoint = tmp_path / 'model.pt'
    torch.save(dict(model=model.state_dict(), model_config=config, mean=123., scale=17.), checkpoint)
    xyz = tmp_path / 'acid.xyz'
    xyz.write_text('3\nexample\nB 0 0 0\nF 1 0 0\nH 0 1 0\n')
    result = predict_files(checkpoint, [xyz])
    expected = (model(collate([xyz_item(xyz, 0)])) * 17 + 123).item()
    assert result.predicted_fia_gas_DSDBLYP_kJ_mol.iloc[0] == expected
    with pytest.raises(ValueError):
        predict_files(checkpoint, [xyz, xyz])


def test_dataset_fingerprint_ignores_zip_container_but_detects_changed_values(tmp_path):
    arrays = dict(mol_id=['acid'], N=[1], Z=[5], R=[[0., 0., 0.]],
                  y=[123.], split=['train'], center_index=[0])
    first, second = tmp_path / 'a.npz', tmp_path / 'b.npz'
    np.savez(first, **arrays)
    np.savez_compressed(second, **arrays)
    assert first.read_bytes() != second.read_bytes()
    assert content_fingerprint(first) == content_fingerprint(second)
    arrays['y'][0] += 1
    np.savez_compressed(second, **arrays)
    assert content_fingerprint(first) != content_fingerprint(second)


def test_ragged_batch_preserves_accepting_atoms(tmp_path):
    path = tmp_path / 'geometry.npz'
    np.savez(path, mol_id=['a', 'b'], N=[2, 3], Z=[5, 9, 6, 15, 8],
             R=np.zeros((5, 3), dtype=np.float32), y=[200., 300.],
             split=['train', 'validate'], center_index=[0, 1])
    dataset = Molecules(path)
    batch = collate([dataset[0], dataset[1]])
    assert batch['center'].tolist() == [0, 3]
    assert batch['z'][batch['center']].tolist() == [5, 15]
    assert batch['batch'].tolist() == [0, 0, 1, 1, 1]
