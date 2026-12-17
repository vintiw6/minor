"""Cross-app generalization evaluation (Section 17 / synopsis Objective 2).

Two complementary analyses:
  1. Per-application evaluation of a model trained on ALL applications —
     does accuracy hold up uniformly across email/calendar/notion?
  2. Leave-one-app-out generalization — train on two applications, test on
     the third held-out one, for every combination. If accuracy holds up,
     that's evidence the learned boundary is app-agnostic; if it drops
     sharply for a given held-out app, that app's delegation boundary may
     be genuinely different.
"""
from __future__ import annotations

import pandas as pd

from src.evaluation.metrics import classification_metrics
from src.features.encoding import to_X_y
from src.models.splitting import cross_app_splits
from src.models.train import BASELINE_MODELS, MODEL_REGISTRY, feature_columns_for, train_model


def per_application_evaluation(model, dataset: pd.DataFrame, feature_columns=None) -> pd.DataFrame:
    rows = []
    X_all, y_all, _ = to_X_y(dataset, feature_columns=feature_columns)
    overall = classification_metrics(y_all, model.predict(X_all))
    overall["application"] = "ALL"
    rows.append(overall)
    for app, sub in dataset.groupby("application"):
        X, y, _ = to_X_y(sub, feature_columns=feature_columns)
        m = classification_metrics(y, model.predict(X))
        m["application"] = app
        rows.append(m)
    return pd.DataFrame(rows).set_index("application")


def leave_one_app_out(dataset: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rows = []
    for model_name in [*MODEL_REGISTRY, *BASELINE_MODELS]:
        cols = feature_columns_for(model_name)
        for train_df, test_df, held_out_app in cross_app_splits(dataset):
            X_train, y_train, _ = to_X_y(train_df, feature_columns=cols)
            X_test, y_test, _ = to_X_y(test_df, feature_columns=cols)
            model = train_model(model_name, X_train, y_train, seed=seed)
            y_pred = model.predict(X_test)
            m = classification_metrics(y_test, y_pred)
            m["model"] = model_name
            m["held_out_application"] = held_out_app
            m["train_applications"] = ",".join(
                sorted(set(train_df["application"]))
            )
            rows.append(m)
    return pd.DataFrame(rows)


def main() -> None:
    from config import settings
    from src.evaluation.model_comparison import load_clean_modeling_dataset
    from src.models.train import load_model

    dataset = load_clean_modeling_dataset()

    print("=== Per-application evaluation (model trained on ALL apps) ===")
    for model_name in MODEL_REGISTRY:
        model = load_model(model_name, settings.models_dir)
        per_app = per_application_evaluation(model, dataset, feature_columns_for(model_name))
        per_app.to_csv(settings.tables_dir / f"cross_app_per_application_{model_name}.csv")
        print(f"\n-- {model_name} --")
        print(per_app.round(3).to_string())

    print("\n=== Leave-one-application-out generalization ===")
    loao = leave_one_app_out(dataset, seed=settings.random_seed)
    loao.to_csv(settings.tables_dir / "cross_app_leave_one_out.csv", index=False)
    print(loao.round(3).to_string(index=False))

    print(f"\nSaved cross-app tables to {settings.tables_dir}")


if __name__ == "__main__":
    main()
