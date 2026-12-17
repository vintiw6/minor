"""Robustness curve: grouped-CV macro-F1 vs synthetic label noise. Run: python -m src.evaluation.noise_sweep"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate

from src.models.train import ALL_MODELS


def main(noise_levels=(0.3, 0.6, 0.9, 1.2, 1.5), n_participants=200) -> None:
    from config import settings
    from src.data.actions import get_actions
    from src.data.loader import load_actions, build_modeling_dataset
    from src.data.synthetic import generate_synthetic_preferences
    from src.features.encoding import to_X_y

    actions_df, actions = load_actions(), get_actions()
    rows = []
    for nz in noise_levels:
        prefs, _ = generate_synthetic_preferences(actions, n_participants, settings.random_seed, noise_sd=nz)
        X, y, _ = to_X_y(build_modeling_dataset(prefs, actions_df))
        groups = prefs["participant_id"].to_numpy()  # same row order as dataset assumed; verify
        for name, mk in ALL_MODELS.items():
            r = cross_validate(mk(settings.random_seed), X, y, groups=groups, cv=GroupKFold(5),
                               scoring=["accuracy", "f1_macro", "recall_macro"])
            rows.append({"noise_sd": nz, "model": name,
                         **{k[5:]: r[k].mean() for k in r if k.startswith("test_")}})
    out = pd.DataFrame(rows)
    out.to_csv(settings.tables_dir / "noise_sweep.csv", index=False)
    print(out.pivot(index="noise_sd", columns="model", values="f1_macro").round(3))


if __name__ == "__main__":
    main()