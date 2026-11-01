"""Exploratory Data Analysis (Section 12).

Generates all EDA figures into results/figures/ and a text summary into
results/reports/eda_summary.txt. Designed to be called both from the
Streamlit app and from notebooks/05_eda.ipynb — the notebook should import
and call these functions rather than duplicating plotting code.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.schema import FEATURE_NAMES, POLICY_ORDER

sns.set_theme(style="whitegrid")


def plot_policy_distribution(df: pd.DataFrame, out_path, label_col: str = "policy_preference"):
    counts = df[label_col].value_counts().reindex(POLICY_ORDER).fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", ax=ax, color=["#2a9d8f", "#e9c46a", "#e76f51"])
    ax.set_title("Overall Policy Distribution")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Number of responses")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return counts


def plot_feature_distributions(df: pd.DataFrame, out_path):
    fig, axes = plt.subplots(1, len(FEATURE_NAMES), figsize=(4 * len(FEATURE_NAMES), 4))
    for ax, feat in zip(axes, FEATURE_NAMES):
        df[feat].value_counts().sort_index().plot(kind="bar", ax=ax, color="#457b9d")
        ax.set_title(feat.replace("_", " ").title())
        ax.set_xlabel("Level (0=Low, 1=Medium, 2=High)")
        ax.set_ylabel("Count")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_policy_by_application(df: pd.DataFrame, out_path, label_col: str = "policy_preference"):
    cross = pd.crosstab(df["application"], df[label_col], normalize="index").reindex(columns=POLICY_ORDER)
    fig, ax = plt.subplots(figsize=(7, 4))
    cross.plot(kind="bar", stacked=True, ax=ax, color=["#2a9d8f", "#e9c46a", "#e76f51"])
    ax.set_title("Policy Distribution by Application")
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Application")
    ax.legend(title="Policy", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cross


def plot_feature_policy_heatmap(df: pd.DataFrame, out_path, label_col: str = "policy_preference"):
    """For each feature, the mean policy 'risk index' (0=Auto,1=Notify,2=Ask)
    at each feature level — a compact way to see whether each feature
    trends the way the synopsis hypothesizes.
    """
    policy_to_idx = {p: i for i, p in enumerate(POLICY_ORDER)}
    df = df.copy()
    df["_policy_idx"] = df[label_col].map(policy_to_idx)

    rows = []
    for feat in FEATURE_NAMES:
        for level, group in df.groupby(feat):
            rows.append({"feature": feat, "level": level, "mean_policy_index": group["_policy_idx"].mean()})
    table = pd.DataFrame(rows)
    pivot = table.pivot(index="feature", columns="level", values="mean_policy_index")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=2, ax=ax,
                cbar_kws={"label": "Mean policy index (0=Auto, 1=Notify, 2=Ask)"})
    ax.set_title("Feature Level vs. Mean Policy Strictness")
    ax.set_xlabel("Feature level (0=Low, 1=Medium, 2=High)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return pivot


def correlation_summary(df: pd.DataFrame, label_col: str = "policy_preference") -> pd.DataFrame:
    policy_to_idx = {p: i for i, p in enumerate(POLICY_ORDER)}
    df = df.copy()
    df["_policy_idx"] = df[label_col].map(policy_to_idx)
    corr = df[FEATURE_NAMES + ["_policy_idx"]].corr()["_policy_idx"].drop("_policy_idx")
    return corr.sort_values(ascending=False).rename("correlation_with_ask_first_direction")


def run_full_eda(df: pd.DataFrame, figures_dir, reports_dir, label_col: str = "policy_preference") -> str:
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    policy_counts = plot_policy_distribution(df, figures_dir / "eda_policy_distribution.png", label_col)
    plot_feature_distributions(df, figures_dir / "eda_feature_distributions.png")
    app_cross = plot_policy_by_application(df, figures_dir / "eda_policy_by_application.png", label_col)
    heatmap_pivot = plot_feature_policy_heatmap(df, figures_dir / "eda_feature_policy_heatmap.png", label_col)
    corr = correlation_summary(df, label_col)

    lines = [
        "=== EDA Summary ===",
        f"Total rows: {len(df)}",
        "",
        "Policy distribution:",
        policy_counts.to_string(),
        "",
        "Policy distribution by application (row-normalized):",
        app_cross.round(3).to_string(),
        "",
        "Mean policy index (0=Auto,1=Notify,2=Ask) by feature level:",
        heatmap_pivot.round(3).to_string(),
        "",
        "Correlation of each feature with the Auto->Notify->Ask ordering:",
        corr.round(3).to_string(),
        "",
        "Interpretation (only reported if actually observed above):",
    ]
    for feat, value in corr.items():
        direction = "positively" if value > 0.05 else ("negatively" if value < -0.05 else "not clearly")
        lines.append(
            f"  - {feat} is {direction} associated with stricter policies (ASK_FIRST) "
            f"(r={value:.2f})."
        )

    summary = "\n".join(lines)
    (reports_dir / "eda_summary.txt").write_text(summary, encoding="utf-8")
    return summary


def main() -> None:
    from config import settings
    from src.evaluation.model_comparison import load_clean_modeling_dataset

    dataset = load_clean_modeling_dataset()
    summary = run_full_eda(dataset, settings.figures_dir, settings.reports_dir)
    print(summary)
    print(f"\nFigures saved to {settings.figures_dir}")


if __name__ == "__main__":
    main()
