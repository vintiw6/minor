"""The preference elicitation interface (Section 10). Real participants use
this page; responses are appended to data/raw/preference_study_responses.csv
tagged source=REAL, which src/data/loader.load_real_preferences() can read
directly (or you can export it and re-load through the same function).
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from app.components.cached import get_actions_df
from config import settings

RESPONSES_PATH = settings.raw_data_dir / "preference_study_responses.csv"
POLICY_OPTIONS = {
    "AUTO-EXECUTE — just do it, no need to tell me first": "AUTO_EXECUTE",
    "NOTIFY — do it, but tell me afterwards": "NOTIFY",
    "ASK-FIRST — check with me before doing it": "ASK_FIRST",
}


def _append_response(row: dict) -> None:
    RESPONSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not RESPONSES_PATH.exists()
    with open(RESPONSES_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def render():
    st.header("Preference Study")
    st.caption(
        "For each action below, choose how you'd want an AI agent to handle it on your behalf. "
        "Your responses are saved to `data/raw/preference_study_responses.csv` as real "
        "participant data (source=REAL)."
    )

    actions_df = get_actions_df().reset_index(drop=True)

    if "participant_id" not in st.session_state:
        st.session_state.participant_id = ""
    if "study_index" not in st.session_state:
        st.session_state.study_index = 0

    if not st.session_state.participant_id:
        pid = st.text_input(
            "Enter a participant ID (any pseudonym — no personal information needed)",
        )
        if st.button("Start", disabled=not pid):
            st.session_state.participant_id = pid
            st.rerun()
        return

    st.write(f"Participant: **{st.session_state.participant_id}**")
    idx = st.session_state.study_index
    total = len(actions_df)

    if idx >= total:
        st.success(f"You've labeled all {total} actions. Thank you!")
        if RESPONSES_PATH.exists():
            with open(RESPONSES_PATH, "rb") as f:
                st.download_button("Download your responses (CSV)", f, file_name="preference_responses.csv")
        if st.button("Start over as a new participant"):
            st.session_state.participant_id = ""
            st.session_state.study_index = 0
            st.rerun()
        return

    st.progress(idx / total, text=f"Action {idx + 1} of {total}")
    action = actions_df.iloc[idx]

    with st.container(border=True):
        st.subheader(action["description"])
        c1, c2 = st.columns(2)
        c1.markdown(f"**Application:** {action['application']}")
        c2.markdown(f"**Action type:** {action['action_type']}")

    choice = st.radio("How should the agent handle this?", list(POLICY_OPTIONS.keys()), index=None, key=f"choice_{idx}")
    reasoning = st.text_area("Why did you choose this? (optional)", key=f"reason_{idx}")

    col_a, col_b = st.columns([1, 5])
    with col_a:
        if st.button("Submit & Next", disabled=choice is None, type="primary"):
            _append_response({
                "participant_id": st.session_state.participant_id,
                "action_id": action["action_id"],
                "policy_preference": POLICY_OPTIONS[choice],
                "reasoning": reasoning,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "REAL",
            })
            st.session_state.study_index += 1
            st.rerun()
    with col_b:
        if st.button("Skip"):
            st.session_state.study_index += 1
            st.rerun()
