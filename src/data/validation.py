"""Data validation stage (Section 11 of the project spec).

Validates a preference dataset (real or synthetic) merged with the action
catalog. Never silently drops rows — every removal is recorded in the
returned ValidationReport so it can be printed / saved for the record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.data.schema import FEATURE_NAMES, POLICY_ORDER

REQUIRED_PREFERENCE_COLUMNS = {"participant_id", "action_id", "policy_preference"}
REQUIRED_ACTION_COLUMNS = {
    "action_id", "application", "action_type", "description",
    *FEATURE_NAMES,
}


@dataclass
class ValidationReport:
    n_input_rows: int = 0
    n_output_rows: int = 0
    issues: list[str] = field(default_factory=list)
    removed_examples: dict[str, pd.DataFrame] = field(default_factory=dict)

    def add(self, message: str, removed: pd.DataFrame | None = None, key: str | None = None) -> None:
        self.issues.append(message)
        if removed is not None and len(removed) > 0 and key is not None:
            self.removed_examples[key] = removed

    def summary(self) -> str:
        lines = [
            "=== Data Validation Report ===",
            f"Input rows:  {self.n_input_rows}",
            f"Output rows: {self.n_output_rows}",
            f"Rows removed: {self.n_input_rows - self.n_output_rows}",
            "",
        ]
        if self.issues:
            lines.append("Issues found:")
            lines.extend(f"  - {msg}" for msg in self.issues)
        else:
            lines.append("No issues found.")
        return "\n".join(lines)


def validate_actions(actions_df: pd.DataFrame) -> ValidationReport:
    report = ValidationReport(n_input_rows=len(actions_df))
    df = actions_df.copy()

    missing_cols = REQUIRED_ACTION_COLUMNS - set(df.columns)
    if missing_cols:
        report.add(f"Missing required action columns: {sorted(missing_cols)}")
        report.n_output_rows = 0
        return report

    dupes = df[df.duplicated(subset=["action_id"], keep=False)]
    if len(dupes) > 0:
        report.add(f"{len(dupes)} rows with duplicate action_id removed", dupes, "duplicate_action_id")
        df = df.drop_duplicates(subset=["action_id"], keep="first")

    for feat in FEATURE_NAMES:
        bad = df[~df[feat].isin([0, 1, 2])]
        if len(bad) > 0:
            report.add(
                f"{len(bad)} actions with invalid '{feat}' value (must be 0/1/2) removed",
                bad, f"invalid_{feat}",
            )
            df = df[df[feat].isin([0, 1, 2])]

    missing = df[df[["action_id", "application", "action_type", "description"]].isna().any(axis=1)]
    if len(missing) > 0:
        report.add(f"{len(missing)} actions with missing core fields removed", missing, "missing_core")
        df = df.dropna(subset=["action_id", "application", "action_type", "description"])

    report.n_output_rows = len(df)
    return report


def validate_preferences(
    preferences_df: pd.DataFrame, actions_df: pd.DataFrame
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validates preference rows against a (pre-validated) action catalog.

    Returns (clean_df, report). Nothing is silently dropped without a
    corresponding entry in the report.
    """
    report = ValidationReport(n_input_rows=len(preferences_df))
    df = preferences_df.copy()

    missing_cols = REQUIRED_PREFERENCE_COLUMNS - set(df.columns)
    if missing_cols:
        report.add(f"Missing required preference columns: {sorted(missing_cols)}")
        report.n_output_rows = 0
        return df.iloc[0:0], report

    missing_vals = df[df[["participant_id", "action_id", "policy_preference"]].isna().any(axis=1)]
    if len(missing_vals) > 0:
        report.add(f"{len(missing_vals)} rows with missing participant/action/policy removed",
                    missing_vals, "missing_values")
        df = df.dropna(subset=["participant_id", "action_id", "policy_preference"])

    df["policy_preference"] = df["policy_preference"].astype(str).str.strip().str.upper()
    invalid_policy = df[~df["policy_preference"].isin(POLICY_ORDER)]
    if len(invalid_policy) > 0:
        report.add(
            f"{len(invalid_policy)} rows with invalid policy label removed "
            f"(must be one of {POLICY_ORDER})",
            invalid_policy, "invalid_policy",
        )
        df = df[df["policy_preference"].isin(POLICY_ORDER)]

    known_actions = set(actions_df["action_id"])
    unknown = df[~df["action_id"].isin(known_actions)]
    if len(unknown) > 0:
        report.add(
            f"{len(unknown)} rows reference an action_id not in the action catalog, removed",
            unknown, "unknown_action_id",
        )
        df = df[df["action_id"].isin(known_actions)]

    dupes = df[df.duplicated(subset=["participant_id", "action_id"], keep=False)]
    if len(dupes) > 0:
        report.add(
            f"{len(dupes)} rows are duplicate participant/action responses, "
            "keeping the most recent",
            dupes, "duplicate_participant_action",
        )
        if "timestamp" in df.columns:
            df = df.sort_values("timestamp").drop_duplicates(
                subset=["participant_id", "action_id"], keep="last"
            )
        else:
            df = df.drop_duplicates(subset=["participant_id", "action_id"], keep="first")

    class_counts = df["policy_preference"].value_counts()
    if len(class_counts) > 0:
        imbalance_ratio = class_counts.max() / max(class_counts.min(), 1)
        if imbalance_ratio > 4:
            report.add(
                f"Class imbalance detected: {class_counts.to_dict()} "
                f"(max/min ratio={imbalance_ratio:.1f}). Rows NOT removed — "
                "handle via stratified split / class weights downstream."
            )

    report.n_output_rows = len(df)
    return df.reset_index(drop=True), report


def main() -> None:
    from config import settings

    actions_path = settings.processed_data_dir / "actions.csv"
    prefs_path = settings.synthetic_data_dir / "preferences_synthetic.csv"

    actions_df = pd.read_csv(actions_path)
    prefs_df = pd.read_csv(prefs_path)

    action_report = validate_actions(actions_df)
    print(action_report.summary())
    print()

    clean_prefs, pref_report = validate_preferences(prefs_df, actions_df)
    print(pref_report.summary())

    out_path = settings.processed_data_dir / "preferences_clean.csv"
    clean_prefs.to_csv(out_path, index=False)
    print(f"\nSaved {len(clean_prefs)} validated preference rows to {out_path}")

    report_path = settings.reports_dir / "validation_report.txt"
    report_path.write_text(action_report.summary() + "\n\n" + pref_report.summary(), encoding="utf-8")
    print(f"Saved validation report to {report_path}")


if __name__ == "__main__":
    main()
