import numpy as np

from src.data.schema import POLICY_ORDER
from src.features.encoding import FEATURE_COLUMNS, to_X_y
from src.models.train import load_model, load_model_metadata


def test_to_X_y_shapes_and_order(small_modeling_dataset):
    X, y, le = to_X_y(small_modeling_dataset)
    assert X.shape == (len(small_modeling_dataset), len(FEATURE_COLUMNS))
    assert y.shape == (len(small_modeling_dataset),)
    assert list(le.classes_) == POLICY_ORDER
    assert set(np.unique(y)) <= {0, 1, 2}


def test_to_X_y_missing_column_raises(small_modeling_dataset):
    import pytest

    bad = small_modeling_dataset.drop(columns=["stakes"])
    with pytest.raises(ValueError):
        to_X_y(bad)


def test_models_train_and_predict(trained_models_dir, small_modeling_dataset):
    X, y, _ = to_X_y(small_modeling_dataset)
    for name in ("logistic_regression", "decision_tree"):
        model = load_model(name, trained_models_dir)
        preds = model.predict(X)
        proba = model.predict_proba(X)
        assert preds.shape == y.shape
        assert proba.shape == (len(y), len(POLICY_ORDER))
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_model_metadata_saved(trained_models_dir):
    meta = load_model_metadata("logistic_regression", trained_models_dir)
    assert meta["feature_columns"] == FEATURE_COLUMNS
    assert meta["policy_order"] == POLICY_ORDER


def test_missing_profile_defaults_to_neutral(small_modeling_dataset):
    from src.features.encoding import BASELINE_FEATURE_COLUMNS, PROFILE_FEATURES

    no_profile = small_modeling_dataset.drop(columns=PROFILE_FEATURES)
    X, _, _ = to_X_y(no_profile)
    assert X.shape[1] == len(FEATURE_COLUMNS)
    idx = FEATURE_COLUMNS.index("automation_comfort")
    assert np.allclose(X[:, idx], 3.0)
    Xb, _, _ = to_X_y(small_modeling_dataset, feature_columns=BASELINE_FEATURE_COLUMNS)
    assert Xb.shape[1] == 4
