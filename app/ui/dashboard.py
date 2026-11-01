from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.cached import get_actions_df, get_clean_modeling_dataset, models_are_trained
from config import settings


def render():
    st.header("Dashboard")
    st.caption(
        "A snapshot of the current dataset and model state. Run "
        "`python run.py train` if the models below say 'not trained yet'."
    )

    if not models_are_trained():
        st.warning(
            "No trained models found in `models/`. Run `python run.py train` "
            "from the project root, then reload this page."
        )
        return

    actions_df = get_actions_df()
    dataset = get_clean_modeling_dataset()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Actions in catalog", len(actions_df))
    col2.metric("Preference records", len(dataset))
    col3.metric("Applications", dataset["application"].nunique())
    col4.metric("Current default model", settings.default_model)

    st.subheader("Policy distribution (current dataset)")
    counts = dataset["policy_preference"].value_counts()
    st.bar_chart(counts)

    comparison_path = settings.tables_dir / "model_comparison.csv"
    if comparison_path.exists():
        st.subheader("Model performance (held-out test split)")
        comparison = pd.read_csv(comparison_path, index_col=0)
        st.dataframe(comparison.round(3), use_container_width=True)
    else:
        st.info("Run `python run.py evaluate` to generate the model comparison table.")

    st.subheader("Data source")
    source_counts = dataset["source"].value_counts() if "source" in dataset.columns else None
    if source_counts is not None:
        st.write(source_counts)
        if (source_counts.index == "SYNTHETIC").any():
            st.caption(
                "⚠️ This dataset includes SYNTHETIC data generated for pipeline "
                "development/testing — see docs/RESEARCH_INTEGRITY.md. It is not "
                "real participant research."
            )
