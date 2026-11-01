"""Train/test splitting utilities.

The modeling dataset has multiple rows per participant (one per action they
labeled). A naive random row-level split can put the same participant's
other responses in both train and test, letting the model partly memorize
participant-specific behavior rather than learn the general feature ->
policy relationship. We therefore default to a *participant-aware*
(grouped) split, so an entire participant's responses land on only one side
of the split. This is documented explicitly per Section 14 of the spec.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def participant_aware_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    group_col: str = "participant_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits so that all rows for a given participant stay on one side.

    This avoids leakage of participant-specific labeling style between
    train and test. Falls back to a plain row-level split with a warning if
    `group_col` isn't present (e.g. a dataset with no participant tracking).
    """
    if group_col not in df.columns:
        from sklearn.model_selection import train_test_split

        print(f"[splitting] '{group_col}' not found — falling back to a random row split "
              "(document this limitation if used for a final reported result).")
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed)
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    groups = df[group_col].to_numpy()
    train_idx, test_idx = next(gss.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df[group_col]) & set(test_df[group_col])
    assert not overlap, f"Participant leakage detected: {overlap}"
    return train_df, test_df


def cross_app_splits(df: pd.DataFrame, app_col: str = "application"):
    """Yields (train_df, test_df, held_out_app) for each leave-one-app-out
    split, used for cross-app generalization evaluation (Section 17):
    train on two applications, test on the third.
    """
    apps = sorted(df[app_col].unique())
    for held_out in apps:
        train_df = df[df[app_col] != held_out].reset_index(drop=True)
        test_df = df[df[app_col] == held_out].reset_index(drop=True)
        yield train_df, test_df, held_out
