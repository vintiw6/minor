"""Synthetic preference-data generator (v2). SYNTHETIC ONLY - never present as real
participant research (docs/RESEARCH_INTEGRITY.md). Every record has source=SYNTHETIC.

v2 changes: 8 archetypes with their OWN feature weights (people differ in *what* they
care about, not only how cautious they are), a non-linear stakes x visibility term,
tunable noise / flip probability.

v3 changes: 1000 participants by default, lower response noise, and a synthetic
PERSON PROFILE per participant: five short self-report scales (3 Likert items each,
1-5) that a real questionnaire could collect (see PROFILE_SCALES). Each scale is a
noisy measurement of one of the participant's latent traits; the models use the
scale means as extra features. The traits drive the labels, the scales only
*measure* them (with item noise), so the profile never leaks the label directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import Action, DataSource, Policy

# Base weights (population level)
W_REVERSIBILITY, W_VISIBILITY, W_STAKES, W_AMBIGUITY = 1.2, 1.1, 1.4, 0.9
INTERACTION_W = 0.35                 # stakes * visibility / 2 (non-linear effect)
THRESHOLD_AUTO_NOTIFY = 3.0
THRESHOLD_NOTIFY_ASK = 6.0
NOISE_SD = 0.3
LABEL_FLIP_PROB = 0.01
N_PARTICIPANTS = 1000
ITEMS_PER_SCALE = 3
ITEM_NOISE_SD = 0.4   # per-item measurement noise on the 1-5 Likert scale

# name -> (mean_shift, sd_shift, (m_rev, m_vis, m_stakes, m_amb) weight multipliers)
ARCHETYPES = {
    "conservative":        (1.6, 0.5, (1.0, 1.0, 1.0, 1.0)),
    "moderate":            (0.0, 0.5, (1.0, 1.0, 1.0, 1.0)),
    "automation_friendly": (-1.6, 0.5, (1.0, 1.0, 1.0, 1.0)),
    "privacy_first":       (0.6, 0.5, (0.8, 1.9, 1.0, 0.8)),
    "stakes_averse":       (0.9, 0.5, (0.8, 0.8, 1.8, 0.8)),
    "ambiguity_averse":    (0.5, 0.5, (0.8, 0.8, 1.0, 1.9)),
    "irreversible_averse": (0.5, 0.5, (1.9, 0.9, 1.0, 0.7)),
    "delegator":           (-2.4, 0.5, (0.6, 0.7, 0.8, 0.6)),
}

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


# Profile scale -> (latent trait column, how the trait maps onto the 1-5 scale).
# automation_comfort is HIGH when the person's risk shift is LOW (they delegate more).
PROFILE_SCALES = {
    "automation_comfort": ("individual_shift", lambda t: 3.0 - t / 1.2),
    "undo_concern": ("w_rev", lambda t: 3.0 + (t - 1.0) * 2.5),
    "privacy_concern": ("w_vis", lambda t: 3.0 + (t - 1.0) * 2.5),
    "stakes_concern": ("w_stakes", lambda t: 3.0 + (t - 1.0) * 2.5),
    "clarity_need": ("w_amb", lambda t: 3.0 + (t - 1.0) * 2.5),
}


def add_profile_scales(participants: pd.DataFrame, rng: np.random.Generator,
                       item_noise_sd: float = ITEM_NOISE_SD) -> pd.DataFrame:
    """Simulates answers to ITEMS_PER_SCALE Likert items (1-5) per profile scale and
    stores each item plus the scale mean (the model feature)."""
    out = participants.copy()
    for scale, (trait, to_scale) in PROFILE_SCALES.items():
        centre = to_scale(out[trait].to_numpy(float))
        items = []
        for k in range(1, ITEMS_PER_SCALE + 1):
            item = np.clip(np.rint(centre + rng.normal(0, item_noise_sd, len(out))), 1, 5)
            out[f"{scale}_q{k}"] = item.astype(int)
            items.append(item)
        out[scale] = np.round(np.mean(items, axis=0), 3)
    return out


def _risk_score(action: Action, w=None) -> float:
    m = w if w is not None else (1.0, 1.0, 1.0, 1.0)
    return (
        W_REVERSIBILITY * m[0] * (2 - action.reversibility)
        + W_VISIBILITY * m[1] * action.third_party_visibility
        + W_STAKES * m[2] * action.stakes
        + W_AMBIGUITY * m[3] * action.ambiguity
        + INTERACTION_W * action.stakes * action.third_party_visibility / 2
    )


def _dominant_feature(action: Action) -> str:
    c = {
        "reversibility": W_REVERSIBILITY * (2 - action.reversibility),
        "third_party_visibility": W_VISIBILITY * action.third_party_visibility,
        "stakes": W_STAKES * action.stakes,
        "ambiguity": W_AMBIGUITY * action.ambiguity,
    }
    return max(c, key=c.get)


def make_participants(n_participants: int, rng: np.random.Generator) -> pd.DataFrame:
    names = list(ARCHETYPES)
    rows = []
    for i in range(n_participants):
        arch = names[i % len(names)]
        mean_shift, sd, mult = ARCHETYPES[arch]
        w = np.array(mult) * rng.normal(1.0, 0.12, 4)  # per-person weight jitter
        rows.append({
            "participant_id": f"SYN_P{i + 1:03d}",
            "archetype": arch,
            "individual_shift": round(float(rng.normal(mean_shift, sd)), 3),
            "w_rev": round(float(w[0]), 3), "w_vis": round(float(w[1]), 3),
            "w_stakes": round(float(w[2]), 3), "w_amb": round(float(w[3]), 3),
        })
    return add_profile_scales(pd.DataFrame(rows), rng)


def _policy_from_score(score: float) -> Policy:
    if score < THRESHOLD_AUTO_NOTIFY:
        return Policy.AUTO_EXECUTE
    if score < THRESHOLD_NOTIFY_ASK:
        return Policy.NOTIFY
    return Policy.ASK_FIRST


def _flip_one_step(policy: Policy, rng: np.random.Generator) -> Policy:
    order = [Policy.AUTO_EXECUTE, Policy.NOTIFY, Policy.ASK_FIRST]
    idx = order.index(policy) + int(rng.choice([-1, 1]))
    return order[min(max(idx, 0), 2)]


def generate_synthetic_preferences(
    actions: list[Action],
    n_participants: int = N_PARTICIPANTS,
    seed: int = 42,
    noise_sd: float = NOISE_SD,
    flip_prob: float = LABEL_FLIP_PROB,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (preferences_df, participants_df)."""
    rng = np.random.default_rng(seed)
    participants = make_participants(n_participants, rng)
    profile_cols = list(PROFILE_SCALES)
    rows = []
    for _, p in participants.iterrows():
        w = (p["w_rev"], p["w_vis"], p["w_stakes"], p["w_amb"])
        for action in actions:
            base = _risk_score(action, w)
            policy = _policy_from_score(base + p["individual_shift"] + rng.normal(0, noise_sd))
            if rng.random() < flip_prob:
                policy = _flip_one_step(policy, rng)
            if policy == Policy.AUTO_EXECUTE:
                reason = str(rng.choice(_LOW_RISK_REASONS))
            else:
                reason = _TOP_FEATURE_TEMPLATES[_dominant_feature(action)]
            rows.append({
                "participant_id": p["participant_id"],
                "action_id": action.action_id,
                "policy_preference": policy.value,
                "reasoning": reason,
                "source": DataSource.SYNTHETIC.value,
                **{c: p[c] for c in profile_cols},  # self-reported profile (constant per person)
            })
    prefs = pd.DataFrame(rows)
    prefs["timestamp"] = pd.Timestamp.now(tz="UTC")
    return prefs, participants


def main() -> None:
    from config import settings
    from src.data.actions import get_actions

    actions = get_actions()
    prefs, parts = generate_synthetic_preferences(actions, n_participants=N_PARTICIPANTS, seed=settings.random_seed)
    pref_path = settings.synthetic_data_dir / "preferences_synthetic.csv"
    part_path = settings.synthetic_data_dir / "participants_synthetic.csv"
    prefs.to_csv(pref_path, index=False)
    parts.to_csv(part_path, index=False)
    print(f"Generated {len(prefs)} records from {len(parts)} participants over {len(actions)} actions.")
    print(f"Saved to:\n  {pref_path}\n  {part_path}\n")
    print(prefs["policy_preference"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()