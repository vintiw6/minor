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


def logistic_regression_coefficients(model) -> pd.DataFrame:
    """Returns a tidy dataframe: one row per (policy_class, feature) with
    the fitted coefficient. Positive => higher feature value pushes toward
    that class relative to the others.
    """
    coef = model.coef_  # shape (n_classes, n_features) for multinomial
    classes = [POLICY_ORDER[c] for c in model.classes_]
    rows = []
    for class_idx, class_name in enumerate(classes):
        for feat_idx, feat in enumerate(FEATURE_COLUMNS):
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
    }
    for feat in FEATURE_COLUMNS:
        if feat not in ask_rows.index:
            continue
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


def decision_tree_feature_importance(model) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def decision_tree_rules(model) -> str:
    return export_text(model, feature_names=FEATURE_COLUMNS)


def plot_decision_tree(model, out_path):
    fig, ax = plt.subplots(figsize=(16, 9))
    plot_tree(
        model,
        feature_names=FEATURE_COLUMNS,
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
    fig, ax = plt.subplots(figsize=(6, 4))
    import seaborn as sns

    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Logistic Regression Coefficients by Policy Class")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    from config import settings
    from src.models.train import load_model

    settings.rules_dir.mkdir(parents=True, exist_ok=True)

    lr = load_model("logistic_regression", settings.models_dir)
    coef_df = logistic_regression_coefficients(lr)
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
    importance_df = decision_tree_feature_importance(dt)
    importance_df.to_csv(settings.tables_dir / "decision_tree_feature_importance.csv", index=False)
    plot_decision_tree(dt, settings.figures_dir / "decision_tree.png")

    rules_text = decision_tree_rules(dt)
    (settings.rules_dir / "decision_tree_rules.txt").write_text(rules_text, encoding="utf-8")
    print("\n=== Decision Tree: feature importance ===")
    print(importance_df.to_string(index=False))
    print(f"\nSaved rules to {settings.rules_dir / 'decision_tree_rules.txt'}")


if __name__ == "__main__":
    main()
