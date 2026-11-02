"""Streamlit entry point. Run with:  python run.py app  (or streamlit run app/main.py)

The agent is the home page; the research pages (dashboard, preference
study, experiments, explainability) live in a separate "Research" section
of the navigation.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.ui import agent_console, dashboard, experiments, explainability, preference_study
from config import settings

st.set_page_config(page_title="Agent", page_icon="🤖", layout="wide")

agent_page = st.Page(agent_console.render, title="Agent", icon="🤖", url_path="agent", default=True)
research_pages = [
    st.Page(dashboard.render, title="Dashboard", icon="📊", url_path="dashboard"),
    st.Page(preference_study.render, title="Preference Study", icon="📝", url_path="study"),
    st.Page(experiments.render, title="Experiments", icon="🧪", url_path="experiments"),
    st.Page(explainability.render, title="Model Explainability", icon="🔍", url_path="explainability"),
]

page = st.navigation({"": [agent_page], "Research": research_pages})

if page.title != agent_page.title:
    with st.sidebar:
        st.caption(f"Policy model: **{settings.default_model}**")
        st.caption("Request understanding: **" + (f"Gemini ({settings.gemini_model})" if settings.use_gemini
                                                    else "keyword rules") + "**")
        st.caption(f"Integrations: **{'your Google account' if settings.use_real_google else 'practice (mock)'}**")

page.run()
