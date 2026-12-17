"""Model interpretability artifacts (Section 16).

Produces, for each trained model:
  * Logistic Regression: per-class coefficients + a plain-language summary
    of which features push toward ASK_FIRST vs AUTO_EXECUTE.
  * Decision Tree: feature importances, exported text rules, and a rendered
    tree diagram.

All natural-language statements are generated FROM the fitted model's
actual coefficients/importances — never hard-coded — so they only appear if
the data actually supports them.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import export_text, plot_tree

from src.data.schema import POLICY_ORDER
from src.features.encoding import FEATURE_COLUMNS


def _final_estimator(model):
    """The LR may be wrapped in a (StandardScaler, LogisticRegression) pipeline."""
    return model.steps[-1][1] if hasattr(model, "steps") else model


def _names(model, feature_names):
    if feature_names:
        return list(feature_names)
    n = getattr(_final_estimator(model), "n_features_in_", len(FEATURE_COLUMNS))
    return FEATURE_COLUMNS[:n]


def logistic_regression_coefficients(model, feature_names=None) -> pd.DataFrame:
    """Returns a tidy dataframe: one row per (policy_class, feature) with
    the fitted coefficient. Positive => higher feature value pushes toward
    that class relative to the others. With a scaler pipeline, coefficients
    are per standard deviation of the feature (so they are comparable).
    """
    lr = _final_estimator(model)
    names = _names(model, feature_names)
    coef = lr.coef_  # shape (n_classes, n_features) for multinomial
    classes = [POLICY_ORDER[c] for c in lr.classes_]
    rows = []
    for class_idx, class_name in enumerate(classes):
        for feat_idx, feat in enumerate(names):
            rows.append({
                "policy_class": class_name,
                "feature": feat,
                "coefficient": coef[class_idx, feat_idx],
            })
    return pd.DataFrame(rows)


def logistic_regression_summary(coef_df: pd.DataFrame, min_abs_coef: float = 0.05) -> list[str]:
    """Plain-language statements derived from ASK_FIRST-class coefficients."""
    ask_rows = coef_df[coef_df["policy_class"] == "ASK_FIRST"].set_index("feature")
    statements = []
    direction_phrase = {
        "reversibility": ("Higher reversibility", "lower reversibility"),
        "third_party_visibility": ("Higher third-party visibility", "lower third-party visibility"),
        "stakes": ("Higher stakes", "lower stakes"),
        "ambiguity": ("Higher ambiguity", "lower ambiguity"),
        "automation_comfort": ("Higher self-reported comfort with automation", "lower comfort with automation"),
        "undo_concern": ("Higher concern about undoing actions", "lower concern about undoing actions"),
        "privacy_concern": ("Higher privacy concern", "lower privacy concern"),
        "stakes_concern": ("Higher concern about consequences", "lower concern about consequences"),
        "clarity_need": ("Higher need for clear instructions", "lower need for clear instructions"),
        "personal_risk_index": ("A higher personal risk index (concern-weighted action risk)",
                                "a lower personal risk index"),
    }
    for feat in ask_rows.index:
        if feat not in direction_phrase:
            # interaction term, e.g. privacy_concern_x_visibility
            a, _, b = feat.partition("_x_")
            direction_phrase[feat] = (f"A higher {a.replace('_', ' ')} combined with higher {b.replace('_', ' ')}",
                                      f"a lower {a.replace('_', ' ')} x {b.replace('_', ' ')} combination")
        coef = ask_rows.loc[feat, "coefficient"]
        if abs(coef) < min_abs_coef:
            continue
        pos_phrase, neg_phrase = direction_phrase[feat]
        if coef > 0:
            statements.append(
                f"{pos_phrase} increases the model's predicted likelihood of ASK_FIRST "
                f"(coefficient={coef:.3f})."
            )
        else:
            statements.append(
                f"{neg_phrase} increases the model's predicted likelihood of ASK_FIRST "
                f"(coefficient={coef:.3f})."
            )
    return statements


def decision_tree_feature_importance(model, feature_names=None) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": _names(model, feature_names),
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def decision_tree_rules(model, feature_names=None) -> str:
    return export_text(model, feature_names=_names(model, feature_names))


def plot_decision_tree(model, out_path, feature_names=None, max_depth: int = 3):
    """Draws the top `max_depth` levels (the full tuned tree is too deep to read)."""
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=_names(model, feature_names),
        max_depth=max_depth,
        class_names=POLICY_ORDER,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_coefficient_heatmap(coef_df: pd.DataFrame, out_path):
    pivot = coef_df.pivot(index="feature", columns="policy_class", values="coefficient")
    pivot = pivot.reindex(columns=[p for p in POLICY_ORDER if p in pivot.columns])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(pivot) + 1.5))
    import seaborn as sns

    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Logistic Regression Coefficients by Policy Class")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    from config import settings
    from src.models.train import load_model, load_model_metadata

    settings.rules_dir.mkdir(parents=True, exist_ok=True)

    lr = load_model("logistic_regression", settings.models_dir)
    lr_names = load_model_metadata("logistic_regression", settings.models_dir).get("feature_columns")
    coef_df = logistic_regression_coefficients(lr, lr_names)
    coef_df.to_csv(settings.tables_dir / "logistic_regression_coefficients.csv", index=False)
    plot_coefficient_heatmap(coef_df, settings.figures_dir / "logistic_regression_coefficients.png")

    statements = logistic_regression_summary(coef_df)
    (settings.rules_dir / "logistic_regression_statements.txt").write_text(
        "\n".join(statements), encoding="utf-8"
    )
    print("=== Logistic Regression: feature effects on ASK_FIRST ===")
    for s in statements:
        print(f"  - {s}")

    dt = load_model("decision_tree", settings.models_dir)
    dt_names = load_model_metadata("decision_tree", settings.models_dir).get("feature_columns")
    importance_df = decision_tree_feature_importance(dt, dt_names)
    importance_df.to_csv(settings.tables_dir / "decision_tree_feature_importance.csv", index=False)
    plot_decision_tree(dt, settings.figures_dir / "decision_tree.png", dt_names)

    rules_text = decision_tree_rules(dt, dt_names)
    (settings.rules_dir / "decision_tree_rules.txt").write_text(rules_text, encoding="utf-8")
    print("\n=== Decision Tree: feature importance ===")
    print(importance_df.to_string(index=False))
    print(f"\nSaved rules to {settings.rules_dir / 'decision_tree_rules.txt'}")


if __name__ == "__main__":
    main()
