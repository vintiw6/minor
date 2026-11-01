"""Cached data/model loaders shared across every Streamlit page. Centralizing
these avoids re-reading CSVs or re-loading models on every widget rerun.
"""
from __future__ import annotations

import streamlit as st

from config import settings


@st.cache_data(show_spinner=False)
def get_actions_df():
    from src.data.loader import load_actions

    return load_actions()


@st.cache_data(show_spinner=False)
def get_clean_modeling_dataset():
    from src.evaluation.model_comparison import load_clean_modeling_dataset

    return load_clean_modeling_dataset()


@st.cache_resource(show_spinner=False)
def get_policy_engine(model_name: str | None = None):
    from src.policy.engine import PolicyEngine

    return PolicyEngine(model_name=model_name or settings.default_model)


@st.cache_resource(show_spinner=False)
def get_agent(model_name: str | None = None):
    from src.agent.orchestrator import CrossAppAgent

    return CrossAppAgent(policy_engine=get_policy_engine(model_name))


def models_are_trained() -> bool:
    return (settings.models_dir / "logistic_regression.joblib").exists() and \
           (settings.models_dir / "decision_tree.joblib").exists()
