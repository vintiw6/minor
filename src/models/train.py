"""Model training for the two interpretable policy models.

Both models are deliberately simple/shallow (Section 13): a multiclass
logistic regression and a shallow decision tree, trained on exactly the four
interpretable features (see src/features/encoding.py for why `application`
is excluded).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.data.schema import POLICY_ORDER
from src.features.encoding import FEATURE_COLUMNS

MODEL_REGISTRY = {
    "logistic_regression": lambda seed: LogisticRegression(
        max_iter=2000,
        random_state=seed,
    ),
    "decision_tree": lambda seed: DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=15,
        random_state=seed,
    ),
}


def train_model(name: str, X: np.ndarray, y: np.ndarray, seed: int = 42):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}.")
    model = MODEL_REGISTRY[name](seed)
    model.fit(X, y)
    return model


def save_model(model, name: str, models_dir: Path, extra_metadata: dict | None = None) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "name": name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "policy_order": POLICY_ORDER,
        "sklearn_params": model.get_params(),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    meta_path = models_dir / f"{name}.meta.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return model_path


def load_model(name: str, models_dir: Path):
    model_path = models_dir / f"{name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model at {model_path}. Run training first.")
    return joblib.load(model_path)


def load_model_metadata(name: str, models_dir: Path) -> dict:
    meta_path = models_dir / f"{name}.meta.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def main() -> None:
    from config import settings
    from src.data.loader import load_actions, load_synthetic_preferences, build_modeling_dataset
    from src.data.validation import validate_actions, validate_preferences
    from src.features.encoding import to_X_y
    from src.models.splitting import participant_aware_split

    actions_df = load_actions()
    prefs_df = load_synthetic_preferences()
    validate_actions(actions_df)
    clean_prefs, _ = validate_preferences(prefs_df, actions_df)
    dataset = build_modeling_dataset(clean_prefs, actions_df)

    train_df, test_df = participant_aware_split(dataset, test_size=0.2, seed=settings.random_seed)
    X_train, y_train, _ = to_X_y(train_df)
    X_test, y_test, _ = to_X_y(test_df)

    for name in MODEL_REGISTRY:
        model = train_model(name, X_train, y_train, seed=settings.random_seed)
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        save_model(
            model, name, settings.models_dir,
            extra_metadata={
                "n_train": len(train_df),
                "n_test": len(test_df),
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
            },
        )
        print(f"{name}: train_acc={train_acc:.3f} test_acc={test_acc:.3f} "
              f"(n_train={len(train_df)}, n_test={len(test_df)})")

    # Persist the split for reproducible downstream evaluation.
    train_df.to_csv(settings.processed_data_dir / "train_split.csv", index=False)
    test_df.to_csv(settings.processed_data_dir / "test_split.csv", index=False)
    print(f"\nSaved models to {settings.models_dir}")


if __name__ == "__main__":
    main()
