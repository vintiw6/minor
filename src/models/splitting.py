"""Train/test splitting. Participant-aware (grouped) so no participant appears on both sides."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def participant_aware_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42,
                            group_col: str = "participant_id"):
    if group_col not in df.columns:
        from sklearn.model_selection import train_test_split
        print(f"[splitting] '{group_col}' not found - random row split (document if reported).")
        tr, te = train_test_split(df, test_size=test_size, random_state=seed)
        return tr.reset_index(drop=True), te.reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr_i, te_i = next(gss.split(df, groups=df[group_col].to_numpy()))
    tr, te = df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)
    overlap = set(tr[group_col]) & set(te[group_col])
    assert not overlap, f"Participant leakage detected: {overlap}"
    return tr, te


def grouped_kfold(df: pd.DataFrame, k: int = 5, group_col: str = "participant_id"):
    """Yields (train_df, test_df) for k participant-grouped folds. Report mean +/- std."""
    for tr_i, te_i in GroupKFold(k).split(df, groups=df[group_col].to_numpy()):
        yield df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)


def cross_app_splits(df: pd.DataFrame, app_col: str = "application"):
    """Leave-one-application-out: yields (train_df, test_df, held_out_app)."""
    for held_out in sorted(df[app_col].unique()):
        yield (df[df[app_col] != held_out].reset_index(drop=True),
               df[df[app_col] == held_out].reset_index(drop=True), held_out)