from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.cached import models_are_trained
from config import settings


def render():
    st.header("Experiments")
    st.warning(
        "⚠️ SIMULATION RESULTS — computed on held-out synthetic (or currently loaded) "
        "preference data using a documented cost model, NOT a real human user study. "
        "See docs/RESEARCH_INTEGRITY.md.",
        icon="⚠️",
    )

    if not models_are_trained():
        st.warning("No trained models found. Run `python run.py train` first.")
        return

    summary_path = settings.tables_dir / "baseline_experiment_summary.csv"
    if not summary_path.exists():
        st.info("Run `python run.py experiment` to generate baseline comparison results.")
        return

    summary = pd.read_csv(summary_path, index_col=0)
    st.subheader("Baseline vs. Learned Policy")
    st.dataframe(summary.round(3), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption("Unwanted auto-executed actions (lower is better)")
        st.bar_chart(summary["unwanted_auto_rate"])
    with col2:
        st.caption("Simulated time cost per action, seconds (lower is better)")
        st.bar_chart(summary["simulated_time_cost_seconds_mean"])
    with col3:
        st.caption("Simulated trust score (higher is better)")
        st.bar_chart(summary["simulated_trust_score"])

    comparison_path = settings.tables_dir / "model_comparison.csv"
    if comparison_path.exists():
        st.subheader("Model Comparison (Logistic Regression vs Decision Tree)")
        comparison = pd.read_csv(comparison_path, index_col=0)
        st.dataframe(comparison.round(3), use_container_width=True)

    cross_app_path = settings.tables_dir / "cross_app_leave_one_out.csv"
    if cross_app_path.exists():
        st.subheader("Cross-App Generalization (leave-one-application-out)")
        cross_app = pd.read_csv(cross_app_path)
        st.dataframe(cross_app.round(3), use_container_width=True)
