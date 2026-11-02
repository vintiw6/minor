
"""Short, one-time preference elicitation study.

15 fixed scenarios, approximately 5 minutes.
Responses are saved to data/raw/preference_study_responses.csv
with source=REAL, compatible with load_real_preferences().
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from app.components.cached import get_actions_df
from config import settings


RESPONSES_PATH = settings.raw_data_dir / "preference_study_responses.csv"
TOTAL_SCENARIOS = 15

POLICY_OPTIONS = {
    "AUTO-EXECUTE — just do it, no need to tell me first": "AUTO_EXECUTE",
    "NOTIFY — do it, but tell me afterwards": "NOTIFY",
    "ASK-FIRST — check with me before doing it": "ASK_FIRST",
}


def _get_scenarios() -> pd.DataFrame:
    """Return the same 15 scenarios for every participant."""
    actions_df = get_actions_df().reset_index(drop=True)

    if actions_df.empty:
        return actions_df

    # Deterministically distribute 15 scenarios across the action dataset.
    # Every participant receives exactly the same scenarios in the same order.
    if len(actions_df) <= TOTAL_SCENARIOS:
        return actions_df.copy()

    indices = [
        round(i * (len(actions_df) - 1) / (TOTAL_SCENARIOS - 1))
        for i in range(TOTAL_SCENARIOS)
    ]

    return actions_df.iloc[indices].reset_index(drop=True)


def _get_completed_participants() -> set[str]:
    """Read participant IDs that have already completed the survey."""
    if not RESPONSES_PATH.exists():
        return set()

    try:
        df = pd.read_csv(RESPONSES_PATH)

        if "participant_id" not in df.columns:
            return set()

        if "source" in df.columns:
            df = df[df["source"] == "REAL"]

        # A participant is complete if they have submitted all 15 scenarios.
        completed = (
            df.groupby("participant_id")["action_id"]
            .nunique()
        )

        return set(completed[completed >= TOTAL_SCENARIOS].index.astype(str))

    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        return set()


def _save_responses(
    participant_id: str,
    scenarios: pd.DataFrame,
    answers: dict,
) -> None:
    """Append all 15 responses together."""
    RESPONSES_PATH.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat()

    rows = []

    for idx, action in scenarios.iterrows():
        rows.append({
            "participant_id": participant_id,
            "action_id": action["action_id"],
            "policy_preference": answers[str(idx)],
            "reasoning": "",
            "timestamp": timestamp,
            "source": "REAL",
        })

    fieldnames = [
        "participant_id",
        "action_id",
        "policy_preference",
        "reasoning",
        "timestamp",
        "source",
    ]

    file_exists = RESPONSES_PATH.exists() and RESPONSES_PATH.stat().st_size > 0

    with open(RESPONSES_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)


def _reset_survey_state():
    """Reset survey-specific session state."""
    st.session_state.study_index = 0
    st.session_state.study_answers = {}
    st.session_state.study_started = False
    st.session_state.study_completed = False
    st.session_state.participant_id = ""


def render():
    st.header("Preference Study")

    st.caption(
        "Help us understand how people want AI agents to handle tasks "
        "across applications. This survey takes approximately 5 minutes "
        "and contains 15 scenarios."
    )

    scenarios = _get_scenarios()

    if scenarios.empty:
        st.error("No actions are available for the preference study.")
        return

    # Initialize session state.
    defaults = {
        "participant_id": "",
        "study_index": 0,
        "study_answers": {},
        "study_started": False,
        "study_completed": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Ensure exactly 15 scenarios are available.
    total = len(scenarios)

    # -------------------------
    # Completion screen
    # -------------------------
    if st.session_state.study_completed:
        st.success("Survey submitted successfully!")
        st.subheader("Thank you for participating.")
        st.write(
            "Your 15 responses have been recorded as real participant data."
        )
        st.caption("You have completed this survey.")

        return

    # -------------------------
    # Participant ID screen
    # -------------------------
    if not st.session_state.study_started:
        st.subheader("Before you begin")

        st.write(
            "You will see 15 everyday actions an AI agent might perform. "
            "For each action, select how you would prefer the agent to behave."
        )

        st.info(
            "No personal information is required. "
            "Use a unique participant ID or pseudonym."
        )

        pid = st.text_input(
            "Participant ID",
            placeholder="Example: P001",
        ).strip()

        if st.button(
            "Start survey",
            type="primary",
            disabled=not pid,
        ):
            if pid in _get_completed_participants():
                st.error(
                    "This participant ID has already completed the survey. "
                    "Please use your original submission."
                )
                return

            st.session_state.participant_id = pid
            st.session_state.study_started = True
            st.session_state.study_index = 0
            st.session_state.study_answers = {}

            st.rerun()

        return

    # -------------------------
    # Survey screen
    # -------------------------
    idx = st.session_state.study_index
    participant_id = st.session_state.participant_id

    st.caption(f"Participant: {participant_id}")

    st.progress(
        (idx + 1) / total,
        text=f"Scenario {idx + 1} of {total}",
    )

    action = scenarios.iloc[idx]

    with st.container(border=True):
        st.subheader(action["description"])

        col1, col2 = st.columns(2)

        col1.markdown(f"**Application:** {action['application']}")
        col2.markdown(f"**Action type:** {action['action_type']}")

    st.write("**How would you prefer the AI agent to handle this?**")

    answer_key = str(idx)
    previous_answer = st.session_state.study_answers.get(answer_key)

    policy_values = list(POLICY_OPTIONS.values())

    selected_index = (
        policy_values.index(previous_answer)
        if previous_answer in policy_values
        else None
    )

    selected_policy = st.radio(
        "Choose your preference:",
        options=policy_values,
        format_func=lambda value: next(
            label for label, policy in POLICY_OPTIONS.items()
            if policy == value
        ),
        index=selected_index,
        key=f"policy_{idx}",
    )

    # Save current answer in session state.
    if selected_policy:
        st.session_state.study_answers[answer_key] = selected_policy

    st.divider()

    # -------------------------
    # Navigation
    # -------------------------
    col_back, col_next = st.columns([1, 1])

    with col_back:
        if st.button(
            "← Back",
            disabled=idx == 0,
            width="stretch",
        ):
            st.session_state.study_index -= 1
            st.rerun()

    with col_next:
        if idx < total - 1:
            if st.button(
                "Next →",
                type="primary",
                disabled=answer_key not in st.session_state.study_answers,
                width="stretch",
            ):
                st.session_state.study_index += 1
                st.rerun()

        else:
            if st.button(
                "Submit survey",
                type="primary",
                disabled=len(st.session_state.study_answers) != total,
                width="stretch",
            ):
                # Final duplicate check immediately before saving.
                if participant_id in _get_completed_participants():
                    st.error(
                        "This participant ID has already submitted the survey."
                    )
                    return

                _save_responses(
                    participant_id,
                    scenarios,
                    st.session_state.study_answers,
                )

                st.session_state.study_completed = True
                st.rerun()

    st.caption(
        "Your responses are saved only when you submit the completed survey."
    )
