"""Streamlit entry point. Run with:  streamlit run app/main.py"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.ui import agent_console, dashboard, experiments, explainability, preference_study
from config import settings

st.set_page_config(page_title="Cross-App Task Delegation", page_icon="🤖", layout="wide")

PAGES = {
    "Dashboard": dashboard,
    "Preference Study": preference_study,
    "Agent": agent_console,
    "Experiments": experiments,
    "Model Explainability": explainability,
}

with st.sidebar:
    st.title("Cross-App Delegation")
    st.caption("Understanding user preferences for agentic task automation")
    page_name = st.radio("Section", list(PAGES.keys()))
    st.divider()
    st.caption(f"Integration mode: **{settings.integration_mode}**")
    st.caption(f"Default model: **{settings.default_model}**")
    if settings.integration_mode == "real" and not settings.notion_configured:
        st.caption("⚠️ Notion credentials not set — Notion actions will use the mock integration.")

PAGES[page_name].render()
