from __future__ import annotations

import pandas as pd
import pytest

from src.data.actions import get_actions, actions_to_dataframe
from src.data.loader import build_modeling_dataset
from src.data.synthetic import generate_synthetic_preferences
from src.features.encoding import to_X_y
from src.models.train import MODEL_REGISTRY, save_model, train_model


@pytest.fixture(scope="session")
def actions_df() -> pd.DataFrame:
    return actions_to_dataframe()


@pytest.fixture(scope="session")
def small_preferences_and_participants():
    actions = get_actions()
    prefs, participants = generate_synthetic_preferences(actions, n_participants=9, seed=1)
    return prefs, participants


@pytest.fixture(scope="session")
def small_modeling_dataset(actions_df, small_preferences_and_participants):
    prefs, _ = small_preferences_and_participants
    return build_modeling_dataset(prefs, actions_df)


@pytest.fixture(scope="session")
def trained_models_dir(tmp_path_factory, small_modeling_dataset):
    models_dir = tmp_path_factory.mktemp("models")
    X, y, _ = to_X_y(small_modeling_dataset)
    for name in MODEL_REGISTRY:
        model = train_model(name, X, y, seed=1)
        save_model(model, name, models_dir)
    return models_dir
