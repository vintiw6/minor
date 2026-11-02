#!/usr/bin/env python
"""Unified CLI entry point for the whole pipeline.

Usage:
    python run.py <command>

Commands:
    actions      Regenerate data/processed/actions.csv from src/data/actions.py
    synthetic    Generate synthetic preference data (data/synthetic/)
    validate     Validate actions + preferences, save a validation report
    dataset      Build the merged modeling dataset (data/processed/modeling_dataset.csv)
    eda          Run EDA, save figures + summary to results/
    train        Train both models, save to models/
    evaluate     Full model comparison + confusion matrices + per-app metrics
    interpret    Coefficients, feature importance, tree diagram, statements
    crossapp     Cross-app (leave-one-app-out) generalization evaluation
    rules        Extract & rank design rules from the decision tree
    experiment   Baseline-vs-learned-policy simulation experiment
    agent        Run the CLI agent demo scenario
    google-auth  Sign in to Google once (Gmail drafts, Calendar, Tasks) for real mode
    form         Generate a Google Form for the preference study  [--n 10]
    import-forms Import a Google Forms response CSV               <responses.csv>
    all          Run the full pipeline end-to-end, in order
    app          Launch the Streamlit UI
"""
from __future__ import annotations

import subprocess
import sys


def _run_module(module: str, args: list[str] | None = None) -> None:
    result = subprocess.run([sys.executable, "-m", module, *(args or [])])
    if result.returncode != 0:
        sys.exit(result.returncode)


COMMANDS = {
    "actions": "src.data.actions",
    "synthetic": "src.data.synthetic",
    "validate": "src.data.validation",
    "dataset": "src.data.loader",
    "eda": "src.evaluation.eda",
    "train": "src.models.train",
    "evaluate": "src.evaluation.model_comparison",
    "interpret": "src.evaluation.interpretability",
    "crossapp": "src.evaluation.cross_app",
    "rules": "src.evaluation.design_rules",
    "experiment": "src.experiments.simulation",
    "agent": "src.agent.orchestrator",
    "google-auth": "src.integrations.google_auth",
}

# Commands that take their own arguments: name -> (module, leading args).
ARG_COMMANDS = {
    "form": ("src.data.google_forms", ["form"]),
    "import-forms": ("src.data.google_forms", ["import"]),
}

PIPELINE_ORDER = [
    "actions", "synthetic", "validate", "dataset", "eda",
    "train", "evaluate", "interpret", "crossapp", "rules", "experiment", "agent",
]


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] in ARG_COMMANDS:
        module, lead = ARG_COMMANDS[sys.argv[1]]
        _run_module(module, lead + sys.argv[2:])
        return

    if len(sys.argv) != 2 or sys.argv[1] not in {*COMMANDS, "all", "app"}:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]

    if command == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app/main.py"])
        return

    if command == "all":
        for step in PIPELINE_ORDER:
            print(f"\n{'=' * 70}\nSTEP: {step}\n{'=' * 70}")
            _run_module(COMMANDS[step])
        return

    _run_module(COMMANDS[command])



if __name__ == "__main__":
    main()
