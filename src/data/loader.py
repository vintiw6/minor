"""Loading utilities for actions and preference data (synthetic or real).

Real participant data (including Google Forms CSV exports) can be dropped
into data/raw/ and loaded with `load_real_preferences()` WITHOUT modifying
any source code — column names are matched case-insensitively against a set
of known aliases, and free-text policy answers (e.g. "Auto-Execute",
"Ask first", "notify me") are normalized to the canonical policy labels.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.data.schema import POLICY_ORDER

# Column name aliases -> canonical name. Matched case-insensitively after
# stripping whitespace/punctuation. Extend this if a new survey export uses
# different headers — no code changes needed elsewhere.
COLUMN_ALIASES = {
    "participant_id": {"participant_id", "participant", "respondent_id", "respondent", "id"},
    "action_id": {"action_id", "action", "item_id", "scenario_id"},
    "policy_preference": {
        "policy_preference", "policy", "preference", "choice", "response",
        "how would you like this handled", "your choice",
    },
    "reasoning": {"reasoning", "reason", "why did you choose this", "comment", "notes"},
    "timestamp": {"timestamp", "submitted_at", "time", "date"},
}

# Free-text -> canonical policy label normalization.
_POLICY_TEXT_MAP = {
    "auto": "AUTO_EXECUTE",
    "auto_execute": "AUTO_EXECUTE",
    "auto-execute": "AUTO_EXECUTE",
    "autoexecute": "AUTO_EXECUTE",
    "automatic": "AUTO_EXECUTE",
    "automatically": "AUTO_EXECUTE",
    "notify": "NOTIFY",
    "notify me": "NOTIFY",
    "execute and notify": "NOTIFY",
    "ask": "ASK_FIRST",
    "ask_first": "ASK_FIRST",
    "ask-first": "ASK_FIRST",
    "askfirst": "ASK_FIRST",
    "ask first": "ASK_FIRST",
    "confirm": "ASK_FIRST",
    "ask before": "ASK_FIRST",
}


def _normalize_header(col: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", col.strip().lower()).strip()


def _build_rename_map(columns: list[str]) -> dict[str, str]:
    normalized = {c: _normalize_header(c) for c in columns}
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for original, norm in normalized.items():
            if norm in aliases:
                rename[original] = canonical
                break
    return rename


def normalize_policy_text(value: str) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    upper = text.upper().replace("-", "_").replace(" ", "_")
    if upper in POLICY_ORDER:
        return upper
    key = re.sub(r"[^a-z ]", "", text.strip().lower())
    return _POLICY_TEXT_MAP.get(key)


def load_actions(regenerate_if_missing: bool = True) -> pd.DataFrame:
    from config import settings

    path = settings.processed_data_dir / "actions.csv"
    if not path.exists():
        if not regenerate_if_missing:
            raise FileNotFoundError(f"{path} not found")
        from src.data.actions import main as regenerate

        regenerate()
    return pd.read_csv(path)


def load_synthetic_preferences(regenerate_if_missing: bool = True) -> pd.DataFrame:
    from config import settings

    path = settings.synthetic_data_dir / "preferences_synthetic.csv"
    if not path.exists():
        if not regenerate_if_missing:
            raise FileNotFoundError(f"{path} not found")
        from src.data.synthetic import main as regenerate

        regenerate()
    return pd.read_csv(path)


def load_real_preferences(path: str | Path) -> pd.DataFrame:
    """Loads a real (or Google-Forms-exported) preference CSV into the
    canonical schema. Raises with a clear message if required columns
    cannot be matched.
    """
    from src.data.schema import DataSource

    df = pd.read_csv(path)
    rename_map = _build_rename_map(list(df.columns))
    df = df.rename(columns=rename_map)

    required = {"participant_id", "action_id", "policy_preference"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Could not find columns for {missing} in {path}. "
            f"Found columns: {list(df.columns)}. "
            "Add the header text to COLUMN_ALIASES in src/data/loader.py if needed."
        )

    df["policy_preference"] = df["policy_preference"].map(normalize_policy_text)
    df["source"] = DataSource.REAL.value
    if "reasoning" not in df.columns:
        df["reasoning"] = None
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp.utcnow()
    return df


# Real-participant files in data/raw/ that feed training (both long format:
# one row per participant x action). Google Forms exports are converted into
# google_forms_responses.csv by `python run.py import-forms <export.csv>`.
REAL_DATA_FILES = ["preference_study_responses.csv", "google_forms_responses.csv"]


def load_all_real_preferences() -> pd.DataFrame:
    """Every real response collected so far (in-app study + imported Google Forms)."""
    from config import settings

    frames = []
    for name in REAL_DATA_FILES:
        path = settings.raw_data_dir / name
        if path.exists() and path.stat().st_size > 0:
            df = load_real_preferences(path)
            if len(df):
                frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["participant_id", "action_id", "policy_preference", "reasoning",
                                     "timestamp", "source"])
    out = pd.concat(frames, ignore_index=True)
    out["participant_id"] = out["participant_id"].astype(str)
    return out


def load_training_preferences(mode: str | None = None) -> pd.DataFrame:
    """The preference data the models learn from, per settings.training_data."""
    from config import settings

    mode = (mode or settings.training_data).lower()
    frames = []
    if mode in ("both", "synthetic"):
        frames.append(load_synthetic_preferences())
    if mode in ("both", "real"):
        real = load_all_real_preferences()
        if mode == "real" and real.empty:
            raise ValueError("TRAINING_DATA=real but there are no real responses in data/raw/ yet. "
                             "Import some with: python run.py import-forms <export.csv>")
        if len(real):
            frames.append(real)
    out = pd.concat(frames, ignore_index=True)
    out["participant_id"] = out["participant_id"].astype(str)
    return out


def build_modeling_dataset(preferences_df: pd.DataFrame, actions_df: pd.DataFrame) -> pd.DataFrame:
    """Merges validated preferences with action features into one modeling
    table: one row per (participant, action) response with feature columns.
    """
    merged = preferences_df.merge(
        actions_df[
            ["action_id", "application", "action_type", "description",
             "reversibility", "third_party_visibility", "stakes", "ambiguity"]
        ],
        on="action_id",
        how="inner",
    )
    return merged


def main() -> None:
    from config import settings
    from src.data.validation import validate_actions, validate_preferences

    actions_df = load_actions()
    prefs_df = load_training_preferences()

    validate_actions(actions_df)
    clean_prefs, _ = validate_preferences(prefs_df, actions_df)

    dataset = build_modeling_dataset(clean_prefs, actions_df)
    out_path = settings.processed_data_dir / "modeling_dataset.csv"
    dataset.to_csv(out_path, index=False)
    print(f"Built modeling dataset with {len(dataset)} rows -> {out_path}")
    print(dataset["policy_preference"].value_counts())


if __name__ == "__main__":
    main()
