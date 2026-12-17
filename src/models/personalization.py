"""Personalization experiment: each participant answers K calibration actions; their mean
label on those becomes an extra feature. Test = OTHER actions of held-out participants.
Report separately - it breaks the app-agnostic, population-level design.
Run: python -m src.models.personalization"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.encoding import BASELINE_FEATURE_COLUMNS, FEATURE_COLUMNS, add_derived_features, get_label_encoder


def add_calibration_features(df, k=6, seed=42, label_col="policy_preference"):
    rng = np.random.default_rng(seed)
    ids = df["action_id"].unique()
    calib_ids = set(rng.choice(ids, size=min(k, len(ids)), replace=False))
    y = get_label_encoder().transform(df[label_col].astype(str))
    d = df.assign(_y=y)
    c = d[d.action_id.isin(calib_ids)].groupby("participant_id")["_y"].agg(calib_mean="mean", calib_max="max")
    d = d[~d.action_id.isin(calib_ids)].join(c, on="participant_id")  # evaluate on non-calibration actions
    return d.reset_index(drop=True)


def main(k: int = 6) -> None:
    from config import settings
    from src.data.loader import load_actions, load_training_preferences, build_modeling_dataset

    df = build_modeling_dataset(load_training_preferences(), load_actions())
    d = add_derived_features(add_calibration_features(df, k=k, seed=settings.random_seed))
    y, g = d["_y"].to_numpy(), d["participant_id"].to_numpy()
    calib = ["calib_mean", "calib_max"]
    sets = {"action features only": BASELINE_FEATURE_COLUMNS,
            "action + calibration": BASELINE_FEATURE_COLUMNS + calib,
            "action + profile (main)": FEATURE_COLUMNS,
            "action + profile + calibration": FEATURE_COLUMNS + calib}
    makers = {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=10, class_weight="balanced")),
              "HGB": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05)}
    rows = []
    for sname, cols in sets.items():
        X = d[cols].to_numpy(float)
        for mname, mk in makers.items():
            accs, f1s, recs = [], [], []
            for tr, te in GroupKFold(5).split(X, y, g):
                m = mk().fit(X[tr], y[tr]); p = m.predict(X[te])
                accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
                recs.append(recall_score(y[te], p, average="macro"))
            rows.append({"features": sname, "model": mname, "accuracy": np.mean(accs),
                         "f1_macro": np.mean(f1s), "recall_macro": np.mean(recs)})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(settings.tables_dir / "personalization.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()