from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.cached import models_are_trained
from config import settings


def render():
    st.header("Model Explainability")

    if not models_are_trained():
        st.warning("No trained models found. Run `python run.py train` first.")
        return

    tab1, tab2, tab3 = st.tabs(["Logistic Regression", "Decision Tree", "Design Rules"])

    with tab1:
        coef_path = settings.tables_dir / "logistic_regression_coefficients.csv"
        fig_path = settings.figures_dir / "logistic_regression_coefficients.png"
        statements_path = settings.rules_dir / "logistic_regression_statements.txt"
        if coef_path.exists():
            st.subheader("Coefficients by policy class")
            st.dataframe(pd.read_csv(coef_path), use_container_width=True)
        if fig_path.exists():
            st.image(str(fig_path))
        if statements_path.exists():
            st.subheader("Feature-effect statements (derived from the fitted model)")
            for line in statements_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    st.markdown(f"- {line}")
        if not coef_path.exists():
            st.info("Run `python run.py interpret` to generate these artifacts.")

    with tab2:
        importance_path = settings.tables_dir / "decision_tree_feature_importance.csv"
        tree_fig_path = settings.figures_dir / "decision_tree.png"
        rules_path = settings.rules_dir / "decision_tree_rules.txt"
        if importance_path.exists():
            st.subheader("Feature importance")
            st.dataframe(pd.read_csv(importance_path), use_container_width=True)
        if tree_fig_path.exists():
            st.subheader("Tree diagram")
            st.image(str(tree_fig_path))
        if rules_path.exists():
            st.subheader("Exported text rules")
            st.code(rules_path.read_text(encoding="utf-8"))
        if not importance_path.exists():
            st.info("Run `python run.py interpret` to generate these artifacts.")

    with tab3:
        rules_md_path = settings.rules_dir / "design_rules.md"
        if rules_md_path.exists():
            st.subheader("Ranked, evidence-backed design rules")
            st.markdown(rules_md_path.read_text(encoding="utf-8"))
        else:
            st.info("Run `python run.py rules` to generate ranked design rules.")
