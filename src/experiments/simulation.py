"""Baseline-comparison experiment framework (Section 27).

IMPORTANT (Section 36 research-integrity rule): this module produces
SIMULATION RESULTS computed from the held-out test split of the (synthetic
or real) preference dataset, using a documented, literature-inspired cost
model — NOT a real human user study. Every output is labeled accordingly.
If/when a live deployment with real users is run, replace
`simulated_time_cost_seconds` and `simulated_trust_score` with actual
measurements and rename the columns to drop the `simulated_` prefix.

Metrics computed per policy (always-ask / always-auto / learned):
  * unwanted_auto_rate — fraction of actions the policy let happen without
    asking (AUTO_EXECUTE or NOTIFY) where the participant's actual recorded
    preference was ASK_FIRST. This is the "unwanted action / error" metric.
  * unnecessary_ask_rate — fraction of actions the policy held for
    confirmation where the participant's actual preference was
    AUTO_EXECUTE. This is friction, not an error.
  * simulated_time_cost_seconds — sum of a fixed, documented per-policy time
    cost (see TIME_COST_SECONDS) as a stand-in for task completion time.
  * simulated_trust_score — a simple deterministic proxy in [0, 1]:
    1 - 0.7*unwanted_auto_rate - 0.3*unnecessary_ask_rate. Weighted more
    against unwanted autonomous actions than against extra confirmations,
    reflecting that over-automation is the more costly failure mode
    (matches the synopsis's framing in Section 1).
"""
from __future__ import annotations

import pandas as pd

from src.data.schema import Policy
from src.experiments.baselines import get_all_policies
from src.features.encoding import ACTION_FEATURES, PROFILE_FEATURES

TIME_COST_SECONDS = {
    Policy.AUTO_EXECUTE.value: 1.0,   # no user interaction
    Policy.NOTIFY.value: 1.5,         # brief glance at a notification
    Policy.ASK_FIRST.value: 8.0,      # reading + explicit confirmation
}


def _row_features(row: pd.Series) -> dict:
    """Action features + the participant's profile scales when the row has them."""
    feats = {f: row[f] for f in ACTION_FEATURES}
    feats.update({f: row[f] for f in PROFILE_FEATURES if f in row.index and pd.notna(row[f])})
    return feats


def run_experiment(test_df: pd.DataFrame, engine=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs every baseline over every row of `test_df` (which must have the
    four feature columns plus the ground-truth `policy_preference`).
    Returns (per_action_df, summary_df).
    """
    policies = get_all_policies(engine)
    rows = []

    for _, row in test_df.iterrows():
        features = _row_features(row)
        true_policy = row["policy_preference"]
        for policy_obj in policies:
            decision = policy_obj.decide(features)
            rows.append({
                "action_id": row.get("action_id"),
                "application": row.get("application"),
                "true_policy": true_policy,
                "policy_name": policy_obj.name,
                "predicted_policy": decision.policy,
                "time_cost_seconds": TIME_COST_SECONDS[decision.policy],
                "unwanted_auto": (
                    decision.policy in (Policy.AUTO_EXECUTE.value, Policy.NOTIFY.value)
                    and true_policy == Policy.ASK_FIRST.value
                ),
                "unnecessary_ask": (
                    decision.policy == Policy.ASK_FIRST.value
                    and true_policy == Policy.AUTO_EXECUTE.value
                ),
                "matched_preference": decision.policy == true_policy,
            })

    per_action = pd.DataFrame(rows)

    summary_rows = []
    for name, group in per_action.groupby("policy_name"):
        n = len(group)
        unwanted_auto_rate = group["unwanted_auto"].mean()
        unnecessary_ask_rate = group["unnecessary_ask"].mean()
        trust_score = 1 - 0.7 * unwanted_auto_rate - 0.3 * unnecessary_ask_rate
        summary_rows.append({
            "policy_name": name,
            "n_actions": n,
            "accuracy_vs_participant_preference": group["matched_preference"].mean(),
            "unwanted_auto_rate": unwanted_auto_rate,
            "unnecessary_ask_rate": unnecessary_ask_rate,
            "simulated_time_cost_seconds_total": group["time_cost_seconds"].sum(),
            "simulated_time_cost_seconds_mean": group["time_cost_seconds"].mean(),
            "simulated_trust_score": max(0.0, trust_score),
        })

    summary = pd.DataFrame(summary_rows).set_index("policy_name")
    order = ["always_ask", "always_auto", "learned_policy"]
    summary = summary.reindex([o for o in order if o in summary.index])
    return per_action, summary


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from config import settings
    from src.evaluation.model_comparison import load_clean_modeling_dataset
    from src.models.splitting import participant_aware_split
    from src.policy.engine import PolicyEngine

    dataset = load_clean_modeling_dataset()
    _, test_df = participant_aware_split(dataset, test_size=0.2, seed=settings.random_seed)

    engine = PolicyEngine(model_name=settings.default_model)
    per_action, summary = run_experiment(test_df, engine)

    print("=" * 70)
    print("SIMULATION RESULTS (synthetic held-out test data, NOT a human study)")
    print("=" * 70)
    print(summary.round(3).to_string())

    per_action.to_csv(settings.tables_dir / "baseline_experiment_per_action.csv", index=False)
    summary.to_csv(settings.tables_dir / "baseline_experiment_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    summary["unwanted_auto_rate"].plot(kind="bar", ax=axes[0], color="indianred")
    axes[0].set_title("Unwanted Auto-Executed Actions\n(lower is better)")
    axes[0].set_ylabel("Rate")

    summary["simulated_time_cost_seconds_mean"].plot(kind="bar", ax=axes[1], color="steelblue")
    axes[1].set_title("Simulated Time Cost per Action\n(lower is better)")
    axes[1].set_ylabel("Seconds")

    summary["simulated_trust_score"].plot(kind="bar", ax=axes[2], color="seagreen")
    axes[2].set_title("Simulated Trust Score\n(higher is better)")
    axes[2].set_ylabel("Score")

    for ax in axes:
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("SIMULATION RESULTS — Baseline Policy Comparison (not a human study)")
    plt.tight_layout()
    fig.savefig(settings.figures_dir / "baseline_comparison.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved tables to {settings.tables_dir}")
    print(f"Saved figure to {settings.figures_dir / 'baseline_comparison.png'}")


if __name__ == "__main__":
    main()
