"""Streamlit entry point. Run with:  python run.py app  (or streamlit run app/main.py)

The app is a single page: the agent (the use case). Research statistics are not
shown in the app; they are saved as plots in results/plots/ (python run.py plots).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.ui import agent_console

st.set_page_config(page_title="Delegate · cross-app agent", page_icon="🤖", layout="centered",
                   initial_sidebar_state="collapsed")
agent_console.render()
