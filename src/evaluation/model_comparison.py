"""Evaluates the core models on the same held-out test split, producing
the comparison artifacts described in Sections 15-16: a metrics table,
confusion matrices, and per-application breakdowns.

Uses the tuned models saved by `run.py train` (trains them if missing).
Rows: the personalized core models + their 4-feature *_baseline versions.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import settings
from src.data.loader import build_modeling_dataset, load_actions, load_training_preferences
from src.data.validation import validate_actions, validate_preferences
from src.evaluation.metrics import classification_metrics, confusion_df, mean_confidence
from src.features.encoding import to_X_y
from src.models.splitting import participant_aware_split
from src.models.train import (BASELINE_MODELS, MODEL_REGISTRY, feature_columns_for, load_model,
                              save_model, train_model)


def load_clean_modeling_dataset() -> pd.DataFrame:
    actions_df = load_actions()
    prefs_df = load_training_preferences()
    validate_actions(actions_df)
    clean_prefs, _ = validate_preferences(prefs_df, actions_df)
    return build_modeling_dataset(clean_prefs, actions_df)


def plot_confusion_matrix(cm_df: pd.DataFrame, title: str, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(title)
    ax.set_xlabel("Predicted policy")
    ax.set_ylabel("True policy")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def per_application_metrics(model, test_df: pd.DataFrame, feature_columns=None) -> pd.DataFrame:
    rows = []
    for app, sub in test_df.groupby("application"):
        X, y, _ = to_X_y(sub, feature_columns=feature_columns)
        if len(X) == 0:
            continue
        y_pred = model.predict(X)
        m = classification_metrics(y, y_pred)
        m["application"] = app
        rows.append(m)
    return pd.DataFrame(rows)


def run_comparison() -> pd.DataFrame:
    dataset = load_clean_modeling_dataset()
    train_df, test_df = participant_aware_split(dataset, test_size=0.2, seed=settings.random_seed)

    results = []
    for name in [*MODEL_REGISTRY, *BASELINE_MODELS]:
        cols = feature_columns_for(name)
        X_train, y_train, _ = to_X_y(train_df, feature_columns=cols)
        X_test, y_test, _ = to_X_y(test_df, feature_columns=cols)
        try:
            model = load_model(name, settings.models_dir)
            if getattr(model, "n_features_in_", len(cols)) != len(cols):
                raise FileNotFoundError("stale model (different feature set)")
        except FileNotFoundError:
            model = train_model(name, X_train, y_train, seed=settings.random_seed)
            save_model(model, name, settings.models_dir,
                       extra_metadata={"n_train": len(train_df), "n_test": len(test_df)})

        y_pred = model.predict(X_test)
        proba = model.predict_proba(X_test)
        metrics = classification_metrics(y_test, y_pred)
        metrics["mean_confidence"] = mean_confidence(proba, y_pred)
        metrics["model"] = name
        results.append(metrics)

        cm = confusion_df(y_test, y_pred)
        cm.to_csv(settings.tables_dir / f"confusion_matrix_{name}.csv")
        plot_confusion_matrix(cm, f"Confusion Matrix — {name}",
                               settings.figures_dir / f"confusion_matrix_{name}.png")

        per_app = per_application_metrics(model, test_df, feature_columns=cols)
        per_app.to_csv(settings.tables_dir / f"per_application_metrics_{name}.csv", index=False)

    comparison = pd.DataFrame(results).set_index("model")
    comparison = comparison[["accuracy", "precision_macro", "recall_macro", "f1_macro",
                              "mean_confidence", "n_samples"]]
    comparison.to_csv(settings.tables_dir / "model_comparison.csv")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    comparison[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].plot(kind="bar", ax=ax)
    ax.axhline(0.9, color="grey", lw=0.8, ls="--")
    ax.set_title("Personalized models vs 4-feature baselines (held-out participants)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Metric")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig.savefig(settings.figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    return comparison


def main() -> None:
    comparison = run_comparison()
    print("=== Model Comparison (held-out, participant-aware test split) ===")
    print(comparison.round(3).to_string())
    print(f"\nSaved table to {settings.tables_dir / 'model_comparison.csv'}")
    print(f"Saved figure to {settings.figures_dir / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
