# fire.models

import argparse
import logging
import os
import sys

from typing import Any, NamedTuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from lime.lime_tabular import LimeTabularExplainer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)
np.random.seed(42)


def _parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.
    """
    parser = argparse.ArgumentParser(description='Model training pipeline for fire (Step 2)')
    parser.add_argument('aggregated_file', type=str, help='Path to the aggregated data CSV file')
    parser.add_argument('--unsw', action='store_true', help='Use multiclass labels')
    parser.add_argument('--pca', action='store_true', help='Enable PCA for feature reduction')
    parser.add_argument('--shap', action='store_true', help='Enable SHAP for XAI')
    parser.add_argument('--lime', action='store_true', help='Enable LIME for XAI')
    return parser.parse_args()


def _explain_with_lime(
    model, X_train, X_test, feature_names, class_names, outputPath, output_prefix='lime_plot'
) -> None:
    explainer = LimeTabularExplainer(
        training_data=X_train, feature_names=feature_names, class_names=class_names, mode='classification'
    )
    exp = explainer.explain_instance(X_test[0], model.predict_proba)
    exp.save_to_file(os.path.join(outputPath, f'{output_prefix}_instance.html'))
    print(f'LIME explanation saved to {os.path.join(outputPath, f"{output_prefix}_instance.html")}')


def _explain_with_shap(
    model, X_sample, outputPath, feature_names, model_type='tree', output_prefix='shap_plot'
) -> None:
    """
    Generate and save SHAP explanations for a given model and data sample.
    model_type can be "tree" for XGBoost/RandomForest or "kernel" for others.
    """
    if model_type == 'tree':
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    else:
        explainer = shap.KernelExplainer(
            lambda x: model.predict_proba(x), X_sample
        )  # Nparray wrapped to avoid TypeErrors
        shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list) and len(shap_values) > 1:
        for i, class_shap_values in enumerate(shap_values):
            plt.figure()
            shap.summary_plot(class_shap_values, X_sample, feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(outputPath, f'{output_prefix}_class{i}summary.png'))
            plt.close()
            print(f'SHAP summary for class {i} {os.path.join(outputPath, f"{output_prefix}_class{i}_summary.png")}')
    else:
        plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(outputPath, f'{output_prefix}_summary.png'))
        plt.close()
        print(f'SHAP summary saved to {os.path.join(outputPath, f"{output_prefix}_summary.png")}')


def run_feature_engineering(aggregated_file: str) -> tuple[StandardScaler, PCA, np.ndarray]:
    """
    Performs scaling and PCA on the aggregated data.
    Saves the scaler and PCA objects to the 'feature_engineering' folder.
    Returns the scaler, PCA object, and the PCA-transformed features.
    """
    data = pd.read_csv(aggregated_file)
    X = data.drop(
        columns=[
            'BinLabel',
            'Label',
            'src_ip',
            'dst_ip',
            'start_time',
            'end_time_x',
            'end_time_y',
            'time_diff',
            'time_diff_seconds',
            'Attack',
            'start_time_x',
            'start_time_y',
        ],
        errors='ignore',
    )

    if X.isna().any().any():
        X = X.fillna(X.mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=0.95)
    X_pca = pca.fit_transform(X_scaled)

    dataset_name = os.path.basename(os.path.dirname(aggregated_file))
    fe_dir = os.path.join(os.getcwd(), 'feature_engineering', dataset_name)
    os.makedirs(fe_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(fe_dir, 'scaler.pkl'))
    joblib.dump(pca, os.path.join(fe_dir, 'pca.pkl'))
    print('Scaler and PCA objects saved in', fe_dir)
    return scaler, pca, X_pca


_NON_FEATURE_COLUMNS = [
    'BinLabel',
    'Label',
    'src_ip',
    'dst_ip',
    'start_time',
    'end_time_x',
    'end_time_y',
    'time_diff',
    'time_diff_seconds',
    'Attack',
    'start_time_x',
    'start_time_y',
]


class _Spec(NamedTuple):
    """One sklearn model's estimator plus the labels and artifact filename that differ per model."""

    start: str
    cv_label: str
    report_label: str
    filename: str
    estimator: Any


def _binary_table() -> dict[str, _Spec]:
    return {
        'rf': _Spec(
            'Random Forest',
            'Random Forest',
            'Random Forest',
            'rf_model_binary.pkl',
            RandomForestClassifier(random_state=42),
        ),
        'knn': _Spec('KNN', 'KNN', 'KNN', 'knn_model_binary.pkl', KNeighborsClassifier(n_neighbors=5)),
        'dt': _Spec(
            'DT', 'Decision Tree', 'Decision Tree', 'dt_model_binary.pkl', DecisionTreeClassifier(random_state=42)
        ),
        'svm': _Spec(
            'SVM', 'SVM', 'SVM', 'svm_model_binary.pkl', SVC(kernel='poly', C=1, random_state=0, probability=True)
        ),
    }


def _multi_table() -> dict[str, _Spec]:
    return {
        'rf': _Spec(
            'RF Multiclass',
            'Random Forest (multi)',
            'RF (multi)',
            'random_forest_multi.pkl',
            RandomForestClassifier(random_state=42),
        ),
        'knn': _Spec(
            'KNN Multiclass',
            'KNN (multi)',
            'KNN (multi)',
            'knearest_multi.pkl',
            KNeighborsClassifier(n_neighbors=4),
        ),
        'dt': _Spec(
            'DT Multiclass',
            'Decision Tree (multi)',
            'Decision Tree (multi)',
            'decision_tree_multi.pkl',
            DecisionTreeClassifier(max_depth=54),
        ),
        'svm': _Spec(
            'SVM Multiclass',
            'SVM (multi)',
            'SVM (multi)',
            'svm_multi.pkl',
            SVC(kernel='rbf', C=1, gamma=0.1, random_state=0, probability=True),
        ),
    }


def _load_features(data: pd.DataFrame) -> pd.DataFrame:
    X = data.drop(columns=_NON_FEATURE_COLUMNS, errors='ignore')
    print('Checking for NaN values in features:', file=sys.stderr, flush=True)
    print(X.isna().sum())
    print('Any NaN in X:', X.isna().any().any(), file=sys.stderr, flush=True)
    if X.isna().any().any():
        print('Found NaN values, filling with column means.')
        X = X.fillna(X.mean())
    return X


def _fit_and_report(spec, X_all, y_all, split, report_kwargs):
    """Cross-validate, fit and print the confusion matrix and report for one table entry."""
    X_train, X_test, y_train, y_test = split
    print(f'Starting {spec.start}', file=sys.stderr, flush=True)
    model = spec.estimator
    cv_scores = cross_val_score(model, X_all, y_all, cv=5, scoring='accuracy')
    print(f'{spec.cv_label} CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f'{spec.report_label} Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    print(f'{spec.report_label} Classification Report:')
    print(classification_report(y_test, y_pred, **report_kwargs))
    return model


def _explain_models(models, X_train, X_test, feature_names, class_names, output_dir, suffix) -> None:
    """SHAP then LIME for each (name, model); KNN uses the kernel explainer on a smaller sample."""
    for name, model in models:
        kernel = name == 'knn'
        _explain_with_shap(
            model,
            X_test[: 50 if kernel else 100],
            outputPath=output_dir,
            model_type='kernel' if kernel else 'tree',
            output_prefix=f'{name}_{suffix}',
            feature_names=feature_names,
        )
        _explain_with_lime(
            model, X_train, X_test, feature_names, class_names, outputPath=output_dir, output_prefix=f'{name}_{suffix}'
        )


def _train_binary_xgb(xgb, X_train, y_train, X_test, y_test):
    print('Starting XGBoost', file=sys.stderr, flush=True)
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=[f'f_{i}' for i in range(X_train.shape[1])])
    params = {'objective': 'binary:logistic', 'learning_rate': 0.1, 'max_depth': 8, 'random_state': 42}
    xgb_model = xgb.train(params, dtrain=dtrain)
    dtest = xgb.DMatrix(X_test, feature_names=[f'f_{i}' for i in range(X_test.shape[1])])
    y_pred_xgb = (xgb_model.predict(dtest) > 0.5).astype(int)
    print(f'XGBoost Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}')
    print('XGBoost Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred_xgb))
    print('XGBoost Classification Report:')
    print(classification_report(y_test, y_pred_xgb, target_names=['Benign', 'Attack']))
    return xgb_model


def _train_binary_fnn(X_train, y_train, X_test, y_test):
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    print('Starting FNN', file=sys.stderr, flush=True)
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid'),
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=0)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'Feedforward NN - Loss: {loss:.4f}, Accuracy: {acc:.4f}')
    return model


def run_binary_classification(aggregated_file: str, isUNSW: bool, isPCA: bool) -> None:
    """
    Loads aggregated data, performs scaling and PCA, then trains and evaluates
    multiple binary classifiers using the 'BinLabel' column as the target.
    Trained models and transformation objects are saved in the 'binary_models_legacy_fire' folder
    (namespaced away from firce.ce_model_training's 'binary_models' to avoid artifact collisions -
    the two pipelines use overlapping filenames for the same dataset).
    """
    import xgboost as xgb

    from tensorflow import random as tfr

    tfr.set_seed(42)

    print(f'Agg Data Path: {aggregated_file}')
    data = pd.read_csv(aggregated_file)
    print(f'IsUNSW: {isUNSW}', file=sys.stderr, flush=True)

    # For UNSW runs, the dataset already has a binary 'Label' (Benign vs Attack)
    if isUNSW:
        data['BinLabel'] = data['Label']

    # Otherwise derive BinLabel if needed
    if 'BinLabel' not in data.columns and 'Label' in data.columns:
        data['BinLabel'] = data['Label'].apply(lambda x: 0 if x == 'Benign' else 1)
    X = _load_features(data)
    y = data['BinLabel']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = None
    if isPCA:
        print('Starting PCA', file=sys.stderr, flush=True)
        pca = PCA(n_components=0.95)
        X_final = pca.fit_transform(X_scaled)
        print('PCA Explained Variance Ratio:', pca.explained_variance_ratio_)
        feature_names = [f'f{i}' for i in range(X_final.shape[1])]
    else:
        print('Starting Scaling (No PCA)', file=sys.stderr, flush=True)
        X_final = X_scaled
        feature_names = X.columns.tolist()
    split = train_test_split(X_final, y, test_size=0.2, random_state=42)
    X_train, X_test, y_train, y_test = split

    report_kwargs = {'target_names': ['Benign', 'Attack']}
    fitted = {
        name: _fit_and_report(spec, X_final, y, split, report_kwargs) for name, spec in _binary_table().items()
    }
    xgb_model = _train_binary_xgb(xgb, X_train, y_train, X_test, y_test)
    feedforward_model_bin = _train_binary_fnn(X_train, y_train, X_test, y_test)

    dataset_name = os.path.basename(os.path.dirname(aggregated_file))
    binary_models_dir = os.path.join(os.getcwd(), 'binary_models_legacy_fire', dataset_name)
    os.makedirs(binary_models_dir, exist_ok=True)
    xai_output_dir = os.path.join(binary_models_dir, 'xai')
    os.makedirs(xai_output_dir, exist_ok=True)

    xgb_sklearn_model = xgb.XGBClassifier()
    # needed because current xgb_model is native API
    xgb_sklearn_model.fit(X_train, y_train)
    _explain_models(
        [
            ('rf', fitted['rf']),
            ('xgb', xgb_sklearn_model),
            ('dt', fitted['dt']),
            ('knn', fitted['knn']),
        ],
        X_train,
        X_test,
        feature_names,
        ['Benign', 'Attack'],
        xai_output_dir,
        'binary',
    )

    for name, spec in _binary_table().items():
        joblib.dump(fitted[name], os.path.join(binary_models_dir, spec.filename))
    joblib.dump(xgb_model, os.path.join(binary_models_dir, 'xgb_model_binary.pkl'))
    joblib.dump(feedforward_model_bin, os.path.join(binary_models_dir, 'feedforward_model_binary.pkl'))
    joblib.dump(scaler, os.path.join(binary_models_dir, 'scaler_binary.pkl'))
    if pca is not None:
        joblib.dump(pca, os.path.join(binary_models_dir, 'pca_binary.pkl'))
    print('Binary models and transformation objects saved in', binary_models_dir)


def _train_multi_xgb(xgb, X_final, y, label_encoder):
    print('Starting XGBoost Multiclass', file=sys.stderr, flush=True)
    y_encoded = label_encoder.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(X_final, y_encoded, test_size=0.2, random_state=42)
    xgb_multi = xgb.XGBClassifier(
        objective='multi:softmax', num_class=len(label_encoder.classes_), eval_metric='mlogloss', random_state=42
    )
    xgb_multi.fit(X_train, y_train)
    cv_scores = cross_val_score(xgb_multi, X_final, y_encoded, cv=5, scoring='accuracy')
    print(f'XGBoost (multi) CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')
    y_pred_labels = label_encoder.inverse_transform(xgb_multi.predict(X_test))
    y_test_labels = label_encoder.inverse_transform(y_test)

    present_labels = np.unique(y_test_labels)
    print('XGBoost (multi) Classification Report:')
    print(
        classification_report(
            y_test_labels, y_pred_labels, labels=present_labels, target_names=[str(label) for label in present_labels]
        )
    )
    print('XGBoost (multi) Confusion Matrix:')
    print(confusion_matrix(y_test_labels, y_pred_labels, labels=present_labels))
    return xgb_multi


def _train_multi_fnn(X_final, y, label_encoder):
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.utils import to_categorical

    print('Starting FNN Multiclass', file=sys.stderr, flush=True)
    y_categorical = to_categorical(label_encoder.fit_transform(y))
    X_train, X_test, y_train, y_test = train_test_split(X_final, y_categorical, test_size=0.2, random_state=42)
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(y_categorical.shape[1], activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=0)
    y_pred_ff = np.argmax(model.predict(X_test), axis=1)
    y_test_ff = np.argmax(y_test, axis=1)
    # Dynamically compute target names from the test labels.
    target_names_ff = sorted(np.unique(y_test_ff.astype(str)))
    print('Feedforward NN (multi) Confusion Matrix:')
    print(confusion_matrix(y_test_ff, y_pred_ff))
    print('Feedforward NN (multi) Classification Report:')
    print(
        classification_report(y_test_ff, y_pred_ff, labels=sorted(np.unique(y_test_ff)), target_names=target_names_ff)
    )
    return model


def run_multiclass_classification(aggregated_file: str, isUNSW: bool, isPCA: bool) -> None:
    """
    Loads aggregated data, performs scaling and PCA, then trains and evaluates
    several multi-class classifiers using the 'Label' column as the target (or
    'Attack' for UNSW). Trained models and transformation objects are saved in the
    'multi_class_models_legacy_fire' folder (namespaced away from
    firce.ce_model_training's 'multi_class_models' to avoid artifact collisions -
    the two pipelines use overlapping filenames for the same dataset).
    """
    import xgboost as xgb

    from tensorflow import random as tfr

    tfr.set_seed(42)

    print('Starting Multiclass', file=sys.stderr, flush=True)
    data = pd.read_csv(aggregated_file)

    if 'BinLabel' not in data.columns and 'Label' in data.columns:
        data['BinLabel'] = data['Label'].apply(lambda x: 0 if x == 'Benign' else 1)

    y1 = data['Label'] if not isUNSW else data['Attack']
    multiclassLabels = sorted(y1.unique().tolist())
    print('Unique classes in target:', multiclassLabels)

    X1 = data.drop(columns=_NON_FEATURE_COLUMNS, errors='ignore')
    print('Checking for NaN values in features:')
    print(X1.isna().sum())
    print('Any NaN in X:', X1.isna().any().any())
    if X1.isna().any().any():
        print('Found NaN values, filling with column means.')
        X1 = X1.fillna(X1.mean())

    scaler1 = StandardScaler()
    X1_final = scaler1.fit_transform(X1)
    pca1 = None
    if isPCA:
        pca1 = PCA(n_components=0.95)
        X1_final = pca1.fit_transform(X1_final)

    split = train_test_split(X1_final, y1, test_size=0.2, random_state=42)
    X_train_multi, X_test_multi, _, _ = split
    report_kwargs = {'labels': multiclassLabels, 'target_names': multiclassLabels}
    fitted = {
        name: _fit_and_report(spec, X1_final, y1, split, report_kwargs) for name, spec in _multi_table().items()
    }
    label_encoder = LabelEncoder()
    xgb_multi = _train_multi_xgb(xgb, X1_final, y1, label_encoder)
    feedforward_model = _train_multi_fnn(X1_final, y1, label_encoder)

    dataset_name = os.path.basename(os.path.dirname(aggregated_file))
    multi_models_dir = os.path.join(os.getcwd(), 'multi_class_models_legacy_fire', dataset_name)
    os.makedirs(multi_models_dir, exist_ok=True)
    xai_output_dir = os.path.join(multi_models_dir, 'xai')
    os.makedirs(xai_output_dir, exist_ok=True)

    feature_names_multi = X1.columns.tolist() if not isPCA else [f'f{i}' for i in range(X1_final.shape[1])]
    class_names_multi = list(label_encoder.classes_) if isUNSW else sorted(data['Label'].unique())
    _explain_models(
        [('rf', fitted['rf']), ('xgb', xgb_multi), ('dt', fitted['dt']), ('knn', fitted['knn'])],
        X_train_multi,
        X_test_multi,
        feature_names_multi,
        class_names_multi,
        xai_output_dir,
        'multi',
    )

    for name, spec in _multi_table().items():
        joblib.dump(fitted[name], os.path.join(multi_models_dir, spec.filename))
    joblib.dump(xgb_multi, os.path.join(multi_models_dir, 'xgboost_multi.pkl'))
    joblib.dump(feedforward_model, os.path.join(multi_models_dir, 'feedforward_multi.pkl'))
    joblib.dump(scaler1, os.path.join(multi_models_dir, 'scaler_multi.pkl'))
    if pca1 is not None:
        joblib.dump(pca1, os.path.join(multi_models_dir, 'pca_multi.pkl'))
    print('Multi-class models and transformation objects saved in', multi_models_dir)


if __name__ == '__main__':
    args = _parse_args()

    run_binary_classification(args.aggregated_file, args.unsw, args.pca)
    run_multiclass_classification(args.aggregated_file, args.unsw, args.pca)
    if args.pca:
        run_feature_engineering(args.aggregated_file)
