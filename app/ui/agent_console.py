"""The cross-app agent console (Section 25). Demonstrates the full pipeline:
request -> planned actions -> features -> predicted policy -> confidence ->
reason -> execution.
"""
from __future__ import annotations

import streamlit as st

from app.components.cached import get_agent, models_are_trained

DEMO_REQUEST = (
    "Create a Notion task to prepare the presentation, "
    "schedule a meeting with the team, "
    "and send them an email with the meeting details."
)

STATUS_BADGE = {
    "executed": "✅ Auto-executed",
    "executed_notified": "🔔 Executed + notified",
    "executed_after_confirmation": "✅ Executed (after your confirmation)",
    "pending_confirmation": "⏸️ Waiting for your confirmation",
    "denied": "🚫 Denied by you",
}


def _render_trace(i: int, trace):
    action = trace.action
    decision = trace.decision
    with st.container(border=True):
        st.markdown(f"**Action {i}: {action.application} → {action.action_type}**")
        st.caption(action.description)

        cols = st.columns(4)
        for col, feat in zip(cols, trace.features.items()):
            name, value = feat
            label = {0: "Low", 1: "Medium", 2: "High"}[value]
            col.metric(name.replace("_", " ").title(), label)

        if trace.feature_notes:
            st.caption("Feature estimation notes: " + "; ".join(trace.feature_notes))

        c1, c2 = st.columns([1, 2])
        c1.markdown(f"**Prediction:** `{decision.policy}`")
        c1.markdown(f"**Confidence:** {decision.confidence:.0%}")
        c2.markdown(f"**Reason:** {decision.reason}")

        st.markdown(f"**Status:** {STATUS_BADGE.get(trace.status, trace.status)}")

        if trace.status == "pending_confirmation":
            b1, b2 = st.columns(2)
            if b1.button("✅ Confirm & execute", key=f"confirm_{action.action_id}"):
                agent = get_agent()
                agent.confirm(trace)
                st.rerun()
            if b2.button("🚫 Deny", key=f"deny_{action.action_id}"):
                agent = get_agent()
                agent.deny(trace)
                st.rerun()
        elif trace.execution:
            st.success(trace.execution.message)


def render():
    st.header("Cross-App Agent")
    st.caption(
        "Enter a multi-step request spanning email, calendar, and Notion. The agent plans "
        "the individual actions, estimates their features, and applies the learned policy."
    )

    if not models_are_trained():
        st.warning("No trained models found. Run `python run.py train` first.")
        return

    if "agent_traces" not in st.session_state:
        st.session_state.agent_traces = []

    request = st.text_area("Your request", value=DEMO_REQUEST, height=100)

    if st.button("Run agent", type="primary"):
        agent = get_agent()
        st.session_state.agent_traces = agent.process(request)

    if st.session_state.agent_traces:
        st.divider()
        for i, trace in enumerate(st.session_state.agent_traces, 1):
            _render_trace(i, trace)
    else:
        st.info("Enter a request and click 'Run agent' to see the pipeline in action.")
