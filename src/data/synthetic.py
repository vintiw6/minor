"""Synthetic preference-data generator.

This is for pipeline development, testing, and debugging ONLY. It must never
be presented as real participant research (see docs/RESEARCH_INTEGRITY.md).
Every record produced here is tagged `source=SYNTHETIC`.

Design (documented, not arbitrary):
  1. Each action gets a deterministic "risk score" from its four features:
         risk = w_rev * (2 - reversibility)
              + w_vis * third_party_visibility
              + w_stakes * stakes
              + w_amb * ambiguity
     i.e. higher stakes/visibility/ambiguity and lower reversibility all push
     the risk score up, matching the hypotheses in the project synopsis.
  2. Each simulated participant has a risk-tolerance archetype (conservative /
     moderate / automation_friendly) which shifts the thresholds used to map
     risk -> policy, plus a per-participant random offset so participants
     within an archetype still differ (individual differences).
  3. Gaussian noise is added to the score, and a small independent label-flip
     probability is applied, so the data is learnable but not perfectly
     separable — like real human judgment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import Action, DataSource, Policy

# ---------------------------------------------------------------------------
# Risk-score weights and thresholds (documented constants, not tuned to a
# target accuracy — chosen to reflect the synopsis's stated hypotheses).
# ---------------------------------------------------------------------------
W_REVERSIBILITY = 1.2  # weight on (2 - reversibility), i.e. irreversibility
W_VISIBILITY = 1.1
W_STAKES = 1.4
W_AMBIGUITY = 0.9

# Base thresholds (moderate archetype, no individual offset) on a 0..9.2 scale
THRESHOLD_AUTO_NOTIFY = 3.0
THRESHOLD_NOTIFY_ASK = 6.0

ARCHETYPES = {
    # name -> (mean_shift, sd_of_individual_shift)
    # positive shift = more cautious (raises effective risk, i.e. lowers the
    # bar for NOTIFY/ASK_FIRST); negative = more automation-friendly.
    "conservative": (1.6, 0.5),
    "moderate": (0.0, 0.5),
    "automation_friendly": (-1.6, 0.5),
}

NOISE_SD = 0.9  # gaussian noise added to each individual judgment
LABEL_FLIP_PROB = 0.05  # probability of a one-step "mistake" (human inconsistency)

_TOP_FEATURE_TEMPLATES = {
    "stakes": "The consequences if this went wrong felt too significant to skip a look.",
    "third_party_visibility": "Other people would see the result, so I wanted a say in it.",
    "reversibility": "It would be hard to undo, so I preferred a review.",
    "ambiguity": "The request wasn't fully clear to me, so I wanted to check first.",
}
_LOW_RISK_REASONS = [
    "This is routine and low-stakes, fine to just happen automatically.",
    "Nothing important is at risk here, no need to be involved.",
    "Purely a personal/organizational action, doesn't need my attention.",
]


def _risk_score(action: Action) -> float:
    return (
        W_REVERSIBILITY * (2 - action.reversibility)
        + W_VISIBILITY * action.third_party_visibility
        + W_STAKES * action.stakes
        + W_AMBIGUITY * action.ambiguity
    )


def _dominant_feature(action: Action) -> str:
    contributions = {
        "reversibility": W_REVERSIBILITY * (2 - action.reversibility),
        "third_party_visibility": W_VISIBILITY * action.third_party_visibility,
        "stakes": W_STAKES * action.stakes,
        "ambiguity": W_AMBIGUITY * action.ambiguity,
    }
    return max(contributions, key=contributions.get)


def make_participants(n_participants: int, rng: np.random.Generator) -> pd.DataFrame:
    archetype_names = list(ARCHETYPES.keys())
    rows = []
    for i in range(n_participants):
        archetype = archetype_names[i % len(archetype_names)]
        mean_shift, sd = ARCHETYPES[archetype]
        individual_shift = rng.normal(mean_shift, sd)
        rows.append(
            {
                "participant_id": f"SYN_P{i + 1:03d}",
                "archetype": archetype,
                "individual_shift": round(float(individual_shift), 3),
            }
        )
    return pd.DataFrame(rows)


def _policy_from_score(score: float) -> Policy:
    if score < THRESHOLD_AUTO_NOTIFY:
        return Policy.AUTO_EXECUTE
    if score < THRESHOLD_NOTIFY_ASK:
        return Policy.NOTIFY
    return Policy.ASK_FIRST


def _flip_one_step(policy: Policy, rng: np.random.Generator) -> Policy:
    order = [Policy.AUTO_EXECUTE, Policy.NOTIFY, Policy.ASK_FIRST]
    idx = order.index(policy)
    direction = rng.choice([-1, 1])
    new_idx = min(max(idx + direction, 0), len(order) - 1)
    return order[new_idx]


def generate_synthetic_preferences(
    actions: list[Action],
    n_participants: int = 45,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (preferences_df, participants_df)."""
    rng = np.random.default_rng(seed)
    participants = make_participants(n_participants, rng)

    rows = []
    for _, p in participants.iterrows():
        for action in actions:
            base_score = _risk_score(action)
            noisy_score = base_score + p["individual_shift"] + rng.normal(0, NOISE_SD)
            policy = _policy_from_score(noisy_score)

            if rng.random() < LABEL_FLIP_PROB:
                policy = _flip_one_step(policy, rng)

            if base_score >= THRESHOLD_NOTIFY_ASK - 1 and policy != Policy.AUTO_EXECUTE:
                reason = _TOP_FEATURE_TEMPLATES[_dominant_feature(action)]
            elif policy == Policy.AUTO_EXECUTE:
                reason = rng.choice(_LOW_RISK_REASONS)
            else:
                reason = _TOP_FEATURE_TEMPLATES[_dominant_feature(action)]

            rows.append(
                {
                    "participant_id": p["participant_id"],
                    "action_id": action.action_id,
                    "policy_preference": policy.value,
                    "reasoning": reason,
                    "source": DataSource.SYNTHETIC.value,
                }
            )

    preferences = pd.DataFrame(rows)
    preferences["timestamp"] = pd.Timestamp.utcnow()
    return preferences, participants


def main() -> None:
    from config import settings
    from src.data.actions import get_actions

    actions = get_actions()
    preferences, participants = generate_synthetic_preferences(
        actions, n_participants=45, seed=settings.random_seed
    )

    pref_path = settings.synthetic_data_dir / "preferences_synthetic.csv"
    part_path = settings.synthetic_data_dir / "participants_synthetic.csv"
    preferences.to_csv(pref_path, index=False)
    participants.to_csv(part_path, index=False)

    print(f"Generated {len(preferences)} synthetic preference records "
          f"from {len(participants)} simulated participants over {len(actions)} actions.")
    print(f"Saved to:\n  {pref_path}\n  {part_path}")
    print("\nPolicy distribution:")
    print(preferences["policy_preference"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
