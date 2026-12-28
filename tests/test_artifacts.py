import joblib
import numpy as np
import pytest
import torch

from sklearn.preprocessing import LabelEncoder, StandardScaler

from firce.classes import to_binary_label
from firce.models.feedforward_binary import FeedForwardBinary
from firce.models.feedforward_multiclass import FeedForwardMulticlass
from firce.runtime.artifacts import load_artifacts, model_name, pca_name, scaler_name
from firce.utils.config import ModelType

CPU = torch.device('cpu')


def test_names_follow_the_trainer_layout():
    assert scaler_name(ModelType.BINARY) == 'scaler_binary.pkl'
    assert pca_name('multi') == 'pca_multi.pkl'
    assert model_name(ModelType.MULTI, 'feedforward') == 'feedforward_model_multi.pt'
    assert model_name(ModelType.BINARY, 'rf') == 'rf_model_binary.pkl'


def test_load_binary_feedforward_rebuilds_model_on_device(tmp_path):
    joblib.dump(StandardScaler(), tmp_path / scaler_name('binary'))
    net = FeedForwardBinary(input_dim=4, p_drop=0.1)
    torch.save(
        {'state_dict': net.state_dict(), 'input_dim': 4, 'dropout': 0.1}, tmp_path / model_name('binary', 'feedforward')
    )

    scaler, pca, model, encoder = load_artifacts(tmp_path, ModelType.BINARY, 'feedforward', False, CPU)

    assert isinstance(model, FeedForwardBinary)
    assert not model.training
    assert pca is None
    assert encoder is None
    assert scaler is not None


def test_load_multiclass_returns_label_encoder(tmp_path):
    joblib.dump(StandardScaler(), tmp_path / scaler_name('multi'))
    joblib.dump(LabelEncoder().fit(['a', 'b', 'c']), tmp_path / 'label_encoder_multi.pkl')
    net = FeedForwardMulticlass(input_dim=4, num_classes=3)
    torch.save(
        {'state_dict': net.state_dict(), 'input_dim': 4, 'num_classes': 3, 'dropout': 0.3},
        tmp_path / model_name('multi', 'feedforward'),
    )

    _, _, model, encoder = load_artifacts(tmp_path, ModelType.MULTI, 'feedforward', False, CPU)

    assert isinstance(model, FeedForwardMulticlass)
    assert list(encoder.classes_) == ['a', 'b', 'c']


def test_load_pickled_variant_honours_use_pca(tmp_path):
    joblib.dump(StandardScaler(), tmp_path / scaler_name('binary'))
    joblib.dump(np.zeros(1), tmp_path / pca_name('binary'))
    joblib.dump({'m': 1}, tmp_path / model_name('binary', 'rf'))

    _, pca, model, _ = load_artifacts(tmp_path, 'binary', 'rf', True, CPU)

    assert pca is not None
    assert model == {'m': 1}


@pytest.mark.parametrize(('raw', 'expected'), [('Benign', 0), ('attack', 1), ('1', 1), (0, 0), (1.0, 1), ('0.0', 0)])
def test_to_binary_label_accepts(raw, expected):
    assert to_binary_label(raw) == expected


@pytest.mark.parametrize('raw', ['weird', 2, None, float('nan')])
def test_to_binary_label_rejects_unmapped(raw):
    with pytest.raises(ValueError, match='Bad BinLabel'):
        to_binary_label(raw)
