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
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.data.schema import FEATURE_NAMES, POLICY_ORDER

FEATURE_COLUMNS = list(FEATURE_NAMES)  # ["reversibility", "third_party_visibility", "stakes", "ambiguity"]


def get_label_encoder() -> LabelEncoder:
    """A LabelEncoder pre-fit with the fixed, documented class order."""
    le = LabelEncoder()
    le.classes_ = np.array(POLICY_ORDER)
    return le


def to_X_y(df: pd.DataFrame, label_col: str = "policy_preference"):
    """Extracts (X, y) as numpy arrays from a modeling dataframe.

    X columns are always FEATURE_COLUMNS, in that fixed order.
    y is label-encoded using the fixed POLICY_ORDER (0=AUTO_EXECUTE,
    1=NOTIFY, 2=ASK_FIRST) so results are reproducible and comparable
    across models/runs.
    """
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataframe missing feature columns: {missing}")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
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
    return {k: action[k] for k in FEATURE_COLUMNS}
