"""Model training. CORE models (LR, decision tree) stay interpretable and keep their
original names so existing interpret/rules code works. EXTRA models are accuracy
benchmarks. Hyper-parameters are tuned with participant-grouped CV on macro-F1.

Core + extra models are PERSONALIZED (action features + person profile + interactions,
see src/features/encoding.py). The *_baseline models use the 4 action features only
(the original population-level design) and are reported for comparison."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data.schema import POLICY_ORDER
from src.features.encoding import BASELINE_FEATURE_COLUMNS, FEATURE_COLUMNS

def _lr(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, C=10.0, random_state=seed))


def _dt(seed):
    return DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=seed)


MODEL_REGISTRY = {  # core / interpretable, personalized (main models)
    "logistic_regression": _lr,
    "decision_tree": _dt,
}
BASELINE_MODELS = {  # same algorithms, action features only (population-level baseline)
    "logistic_regression_baseline": _lr,
    "decision_tree_baseline": _dt,
}
EXTRA_MODELS = {  # benchmarks
    "logistic_interactions": lambda seed: make_pipeline(
        PolynomialFeatures(2, interaction_only=True, include_bias=False), StandardScaler(),
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=-1),
    "gradient_boosting": lambda seed: HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, random_state=seed),
}
ALL_MODELS = {**MODEL_REGISTRY, **BASELINE_MODELS, **EXTRA_MODELS}


def feature_columns_for(name: str) -> list[str]:
    """Input columns a model (or its *_calibrated copy) was trained on."""
    base = name.removesuffix("_calibrated")
    return list(BASELINE_FEATURE_COLUMNS if base.endswith("_baseline") else FEATURE_COLUMNS)


_LR_GRID = {"logisticregression__C": [0.1, 1, 10, 100], "logisticregression__class_weight": [None, "balanced"]}
_DT_GRID = {"max_depth": [4, 6, 8, 10, 12], "min_samples_leaf": [5, 20, 50],
            "class_weight": [None, "balanced"]}
GRIDS = {
    "logistic_regression": _LR_GRID,
    "decision_tree": _DT_GRID,
    "logistic_regression_baseline": _LR_GRID,
    "decision_tree_baseline": _DT_GRID,
    "logistic_interactions": {"logisticregression__C": [0.1, 1, 10]},
    "random_forest": {"max_depth": [8, 12, None], "min_samples_leaf": [1, 5]},
    "gradient_boosting": {"learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
}


def train_model(name: str, X: np.ndarray, y: np.ndarray, seed: int = 42):
    if name not in ALL_MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(ALL_MODELS)}.")
    model = ALL_MODELS[name](seed)
    model.fit(X, y)
    return model


def tune_model(name: str, X, y, groups, seed: int = 42, k: int = 5):
    """Grouped-CV grid search on macro-F1. Returns (best_fitted_model, best_params, cv_f1)."""
    gs = GridSearchCV(ALL_MODELS[name](seed), GRIDS[name], cv=GroupKFold(k),
                      scoring="f1_macro", n_jobs=-1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_, float(gs.best_score_)


def calibrate_model(model, X, y, groups, k: int = 5, method: str = "sigmoid"):
    """Probability calibration so the confidence threshold is meaningful. Saved under a
    separate name (e.g. 'decision_tree_calibrated'): wrapper hides coef_/tree_ internals."""
    splits = list(GroupKFold(k).split(X, y, groups))
    cal = CalibratedClassifierCV(model, method=method, cv=splits)
    cal.fit(X, y)
    return cal


def save_model(model, name: str, models_dir: Path, extra_metadata: dict | None = None) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    joblib.dump(model, model_path)
    metadata = {
        "name": name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": feature_columns_for(name),
        "policy_order": POLICY_ORDER,
        "sklearn_params": model.get_params() if hasattr(model, "get_params") else {},
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    (models_dir / f"{name}.meta.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return model_path


def load_model(name: str, models_dir: Path):
    p = models_dir / f"{name}.joblib"
    if not p.exists():
        raise FileNotFoundError(f"No trained model at {p}. Run training first.")
    return joblib.load(p)


def load_model_metadata(name: str, models_dir: Path) -> dict:
    p = models_dir / f"{name}.meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    import pandas as pd
    from config import settings
    from src.data.loader import load_actions, load_training_preferences, build_modeling_dataset
    from src.data.validation import validate_actions, validate_preferences
    from src.evaluation.metrics import classification_metrics, unsafe_auto_rate
    from src.features.encoding import to_X_y
    from src.models.splitting import participant_aware_split

    actions_df = load_actions()
    prefs_df = load_training_preferences()
    validate_actions(actions_df)
    clean_prefs, _ = validate_preferences(prefs_df, actions_df)
    dataset = build_modeling_dataset(clean_prefs, actions_df)

    train_df, test_df = participant_aware_split(dataset, test_size=0.2, seed=settings.random_seed)
    groups = train_df["participant_id"].to_numpy()

    summary = []
    for name in ALL_MODELS:
        cols = feature_columns_for(name)
        X_tr, y_tr, _ = to_X_y(train_df, feature_columns=cols)
        X_te, y_te, _ = to_X_y(test_df, feature_columns=cols)
        model, params, cv_f1 = tune_model(name, X_tr, y_tr, groups, seed=settings.random_seed)
        pred = model.predict(X_te)
        m = classification_metrics(y_te, pred)
        m["unsafe_auto_rate"] = unsafe_auto_rate(y_te, pred)
        save_model(model, name, settings.models_dir, extra_metadata={
            "n_train": len(train_df), "n_test": len(test_df), "best_params": params,
            "cv_f1_macro": cv_f1, "test_metrics": m,
            "train_accuracy": model.score(X_tr, y_tr), "test_accuracy": m["accuracy"]})
        if name in MODEL_REGISTRY or name in BASELINE_MODELS:  # calibrated copy for the policy engine
            cal = calibrate_model(model, X_tr, y_tr, groups)
            save_model(cal, f"{name}_calibrated", settings.models_dir,
                       extra_metadata={"base_model": name})
        summary.append({"model": name, "cv_f1": cv_f1, **m})
        print(f"{name:30s} cv_f1={cv_f1:.3f} test_acc={m['accuracy']:.3f} "
              f"f1={m['f1_macro']:.3f} recall={m['recall_macro']:.3f} unsafe_auto={m['unsafe_auto_rate']:.3f}")

    pd.DataFrame(summary).to_csv(settings.tables_dir / "model_tuning_summary.csv", index=False)
    train_df.to_csv(settings.processed_data_dir / "train_split.csv", index=False)
    test_df.to_csv(settings.processed_data_dir / "test_split.csv", index=False)
    print(f"\nSaved models to {settings.models_dir}")


if __name__ == "__main__":
    main()