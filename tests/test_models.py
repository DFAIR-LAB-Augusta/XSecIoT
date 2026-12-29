import inspect
import sys

import numpy as np
import pandas as pd
import pytest

from sklearn.tree import DecisionTreeClassifier

from fire.models import (
    _binary_table,
    _explain_with_lime,
    _explain_with_shap,
    _multi_table,
    _parse_args,
    run_binary_classification,
    run_multiclass_classification,
)


def test_parse_args_defaults(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'data.csv'])
    args = _parse_args()

    assert args.aggregated_file == 'data.csv'
    assert not args.unsw
    assert not args.pca
    assert not args.shap
    assert not args.lime


def test_parse_args_xai_flags(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['prog', 'data.csv', '--shap', '--lime', '--pca'])
    args = _parse_args()

    assert args.shap
    assert args.lime
    assert args.pca


def test_run_binary_classification_does_not_collide_with_firce_artifact_dir():
    # fire.models.run_binary_classification (legacy Keras-based) used to write
    # to the same 'binary_models/<dataset>' directory firce.ce_model_training's
    # train_ce_binary uses, with overlapping filenames (scaler_binary.pkl,
    # rf_model_binary.pkl, etc.) - see xseciot issue #126. Namespaced away
    # instead of removed, since fire.simulations still expects to be able to
    # read the un-suffixed 'binary_models' path (firce's own convention).
    source = inspect.getsource(run_binary_classification)
    assert "os.path.join(os.getcwd(), 'binary_models_legacy_fire', dataset_name)" in source
    assert "os.path.join(os.getcwd(), 'binary_models', dataset_name)" not in source


def test_run_multiclass_classification_does_not_collide_with_firce_artifact_dir():
    source = inspect.getsource(run_multiclass_classification)
    assert "os.path.join(os.getcwd(), 'multi_class_models_legacy_fire', dataset_name)" in source
    assert "os.path.join(os.getcwd(), 'multi_class_models', dataset_name)" not in source


def _make_xai_fixture():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(40, 4))
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(5, 4))
    model = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
    return model, X_train, X_test


def test_explain_with_lime_writes_instance_html(tmp_path):
    model, X_train, X_test = _make_xai_fixture()

    _explain_with_lime(
        model,
        X_train,
        X_test,
        feature_names=['f0', 'f1', 'f2', 'f3'],
        class_names=['Benign', 'Attack'],
        outputPath=str(tmp_path),
        output_prefix='lime_test',
    )

    assert (tmp_path / 'lime_test_instance.html').exists()


def test_explain_with_shap_writes_summary_png(tmp_path):
    model, X_train, _ = _make_xai_fixture()

    _explain_with_shap(
        model,
        X_train[:10],
        outputPath=str(tmp_path),
        feature_names=['f0', 'f1', 'f2', 'f3'],
        model_type='tree',
        output_prefix='shap_test',
    )

    assert (tmp_path / 'shap_test_summary.png').exists()


def _make_multiclass_fixture_csv(tmp_path, n_per_class=12):
    rng = np.random.default_rng(0)
    rows = []
    for label, offset in [('Benign', 0.0), ('PortScan', 3.0), ('XMasAttack', -3.0)]:
        for _ in range(n_per_class):
            rows.append({
                'flow_duration': rng.normal(offset, 1.0),
                'tot_fwd_pkt': rng.normal(offset, 1.0),
                'tot_bwd_pkts': rng.normal(offset, 1.0),
                'totlen_fwd_pkts': rng.normal(offset, 1.0),
                'totlen_bwd_pkts': rng.normal(offset, 1.0),
                'Label': label,
            })
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)
    dataset_dir = tmp_path / 'dataset'
    dataset_dir.mkdir()
    csv_path = dataset_dir / 'aggregated.csv'
    df.to_csv(csv_path, index=False)
    return csv_path


def test_run_multiclass_classification_no_pca_does_not_crash(tmp_path, monkeypatch):
    pytest.importorskip('xgboost')
    pytest.importorskip('tensorflow')
    monkeypatch.chdir(tmp_path)
    csv_path = _make_multiclass_fixture_csv(tmp_path)

    run_multiclass_classification(str(csv_path), isUNSW=False, isPCA=False)

    models_dir = tmp_path / 'multi_class_models_legacy_fire' / 'dataset'
    assert (models_dir / 'random_forest_multi.pkl').exists()
    assert (models_dir / 'feedforward_multi.pkl').exists()
    assert (models_dir / 'scaler_multi.pkl').exists()
    assert not (models_dir / 'pca_multi.pkl').exists()


def test_run_multiclass_classification_with_pca_writes_pca_artifact(tmp_path, monkeypatch):
    pytest.importorskip('xgboost')
    pytest.importorskip('tensorflow')
    monkeypatch.chdir(tmp_path)
    csv_path = _make_multiclass_fixture_csv(tmp_path)

    run_multiclass_classification(str(csv_path), isUNSW=False, isPCA=True)

    models_dir = tmp_path / 'multi_class_models_legacy_fire' / 'dataset'
    assert (models_dir / 'pca_multi.pkl').exists()
    assert (models_dir / 'random_forest_multi.pkl').exists()


def _make_binary_fixture_csv(tmp_path, n_per_class=15):
    rng = np.random.default_rng(1)
    rows = []
    for label, offset in [('Benign', 0.0), ('PortScan', 3.0)]:
        for _ in range(n_per_class):
            rows.append({
                'flow_duration': rng.normal(offset, 1.0),
                'tot_fwd_pkt': rng.normal(offset, 1.0),
                'tot_bwd_pkts': rng.normal(offset, 1.0),
                'totlen_fwd_pkts': rng.normal(offset, 1.0),
                'totlen_bwd_pkts': rng.normal(offset, 1.0),
                'Label': label,
            })
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=0).reset_index(drop=True)
    dataset_dir = tmp_path / 'bindataset'
    dataset_dir.mkdir()
    csv_path = dataset_dir / 'aggregated.csv'
    df.to_csv(csv_path, index=False)
    return csv_path


def test_run_binary_classification_writes_expected_artifacts(tmp_path, monkeypatch):
    pytest.importorskip('xgboost')
    pytest.importorskip('tensorflow')
    monkeypatch.chdir(tmp_path)
    csv_path = _make_binary_fixture_csv(tmp_path)

    run_binary_classification(str(csv_path), isUNSW=False, isPCA=False)

    models_dir = tmp_path / 'binary_models_legacy_fire' / 'bindataset'
    for filename in (
        'scaler_binary.pkl',
        'feedforward_model_binary.pkl',
        'xgb_model_binary.pkl',
        'svm_model_binary.pkl',
        'dt_model_binary.pkl',
        'knn_model_binary.pkl',
        'rf_model_binary.pkl',
    ):
        assert (models_dir / filename).exists(), filename
    assert not (models_dir / 'pca_binary.pkl').exists()


def _table_params(table):
    return {
        name: (spec.filename, type(spec.estimator).__name__, spec.estimator.get_params())
        for name, spec in table.items()
    }


def test_binary_estimator_table_is_pinned():
    table = _table_params(_binary_table())
    assert list(table) == ['rf', 'knn', 'dt', 'svm']
    assert [v[0] for v in table.values()] == [
        'rf_model_binary.pkl',
        'knn_model_binary.pkl',
        'dt_model_binary.pkl',
        'svm_model_binary.pkl',
    ]
    assert table['rf'][1] == 'RandomForestClassifier'
    assert table['rf'][2]['random_state'] == 42
    assert table['knn'][1] == 'KNeighborsClassifier'
    assert table['knn'][2]['n_neighbors'] == 5
    assert table['dt'][1] == 'DecisionTreeClassifier'
    assert table['dt'][2]['random_state'] == 42
    svm = table['svm'][2]
    assert table['svm'][1] == 'SVC'
    assert (svm['kernel'], svm['C'], svm['random_state'], svm['probability']) == ('poly', 1, 0, True)


def test_multi_estimator_table_is_pinned():
    table = _table_params(_multi_table())
    assert list(table) == ['rf', 'knn', 'dt', 'svm']
    assert [v[0] for v in table.values()] == [
        'random_forest_multi.pkl',
        'knearest_multi.pkl',
        'decision_tree_multi.pkl',
        'svm_multi.pkl',
    ]
    assert table['rf'][2]['random_state'] == 42
    assert table['knn'][2]['n_neighbors'] == 4
    assert table['dt'][2]['max_depth'] == 54
    assert table['dt'][2]['random_state'] is None
    svm = table['svm'][2]
    assert (svm['kernel'], svm['C'], svm['gamma'], svm['random_state'], svm['probability']) == ('rbf', 1, 0.1, 0, True)
