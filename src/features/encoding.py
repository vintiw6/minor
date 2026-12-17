"""Feature encoding for the ML pipeline.

Design decision (see docs/ASSUMPTIONS.md): the model is trained ONLY on the
four interpretable, app-agnostic features:

    reversibility, third_party_visibility, stakes, ambiguity

`application` is deliberately NOT used as a model input. The project's
central research question is whether a single, app-agnostic delegation
boundary generalizes across email/calendar/notion (Section 17). Feeding
`application` into the model would let it "cheat" by memorizing an
app-specific boundary instead of learning one from the interpretable
features, which would defeat that research question. `application` is
still used for grouping and stratifying (per-app evaluation, cross-app
train/test splits, EDA breakdowns) — just not as a predictor.

Personalized models (v3). People label the SAME action differently, so action
features alone cap accuracy at ~76-80% however much data there is. The main
models therefore also see a short PERSON PROFILE (five self-report scales, 1-5)
and four profile x action interaction terms (e.g. privacy_concern x visibility),
plus their unweighted sum (personal_risk_index).
Still app-agnostic: no `application` input. The original 4-feature population
model is kept as a reported baseline (BASELINE_FEATURE_COLUMNS).

Rows without a profile (e.g. older real responses) get the neutral midpoint 3.0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.data.schema import FEATURE_NAMES, POLICY_ORDER

ACTION_FEATURES = list(FEATURE_NAMES)  # ["reversibility", "third_party_visibility", "stakes", "ambiguity"]
PROFILE_FEATURES = ["automation_comfort", "undo_concern", "privacy_concern", "stakes_concern", "clarity_need"]
NEUTRAL_PROFILE = {f: 3.0 for f in PROFILE_FEATURES}

# interaction name -> (profile scale, action feature, use (2 - value) i.e. "risk" direction)
INTERACTIONS = {
    "undo_concern_x_irreversibility": ("undo_concern", "reversibility", True),
    "privacy_concern_x_visibility": ("privacy_concern", "third_party_visibility", False),
    "stakes_concern_x_stakes": ("stakes_concern", "stakes", False),
    "clarity_need_x_ambiguity": ("clarity_need", "ambiguity", False),
}
INTERACTION_FEATURES = list(INTERACTIONS)
# Fixed (unweighted) sum of the four interaction terms: "how risky is this action
# for THIS person". Lets the decision tree split on overall personal risk in one step.
RISK_INDEX = "personal_risk_index"

FEATURE_COLUMNS = ACTION_FEATURES + PROFILE_FEATURES + INTERACTION_FEATURES + [RISK_INDEX]  # personalized (main) models
BASELINE_FEATURE_COLUMNS = list(ACTION_FEATURES)                            # population baseline models


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy with profile columns present (neutral 3.0 where missing) and
    the interaction terms computed."""
    out = df.copy()
    for f in PROFILE_FEATURES:
        if f not in out.columns:
            out[f] = NEUTRAL_PROFILE[f]
        out[f] = pd.to_numeric(out[f], errors="coerce").fillna(NEUTRAL_PROFILE[f]).clip(1, 5)
    for name, (prof, act, invert) in INTERACTIONS.items():
        if act in out.columns:
            a = out[act].astype(float)
            out[name] = out[prof] * ((2 - a) if invert else a)
    if all(n in out.columns for n in INTERACTION_FEATURES):
        out[RISK_INDEX] = out[INTERACTION_FEATURES].sum(axis=1)
    return out


def feature_row(action_features: dict, profile: dict | None = None,
                feature_columns: list[str] | None = None) -> list[float]:
    """One model-input row from an action's 4 features + an optional person profile."""
    row = add_derived_features(pd.DataFrame([{**NEUTRAL_PROFILE, **(profile or {}), **action_features}]))
    return row[feature_columns or FEATURE_COLUMNS].iloc[0].astype(float).tolist()


def get_label_encoder() -> LabelEncoder:
    """A LabelEncoder pre-fit with the fixed, documented class order."""
    le = LabelEncoder()
    le.classes_ = np.array(POLICY_ORDER)
    return le


def to_X_y(df: pd.DataFrame, label_col: str = "policy_preference",
           feature_columns: list[str] | None = None):
    """Extracts (X, y) as numpy arrays from a modeling dataframe.

    X columns are `feature_columns` (default FEATURE_COLUMNS), in that fixed order.
    y is label-encoded using the fixed POLICY_ORDER (0=AUTO_EXECUTE,
    1=NOTIFY, 2=ASK_FIRST) so results are reproducible and comparable
    across models/runs.
    """
    cols = feature_columns or FEATURE_COLUMNS
    missing = set(ACTION_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Dataframe missing feature columns: {missing}")

    X = add_derived_features(df)[cols].to_numpy(dtype=float)
    le = get_label_encoder()
    y = le.transform(df[label_col].astype(str))
    return X, y, le


def action_to_feature_row(action) -> dict:
    """Accepts either a src.data.schema.Action or a dict-like with the four
    feature attributes and returns a single-row feature dict usable with
    pandas / sklearn.
    """
    if hasattr(action, "reversibility"):
        return {
            "reversibility": action.reversibility,
            "third_party_visibility": action.third_party_visibility,
            "stakes": action.stakes,
            "ambiguity": action.ambiguity,
        }
    return {k: action[k] for k in ACTION_FEATURES}
