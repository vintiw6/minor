"""Shared classification metrics used across model comparison, cross-app
evaluation, and the Streamlit explainability views.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.schema import POLICY_ORDER


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "n_samples": int(len(y_true)),
    }


def confusion_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    labels = list(range(len(POLICY_ORDER)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true_{p}" for p in POLICY_ORDER],
                         columns=[f"pred_{p}" for p in POLICY_ORDER])


def mean_confidence(proba: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean predicted probability assigned to the predicted class."""
    return float(np.mean(proba[np.arange(len(y_pred)), y_pred]))


def calibration_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    """Simple reliability table: bins predictions by max predicted
    probability and reports the actual accuracy within each bin.
    """
    y_pred = proba.argmax(axis=1)
    confidence = proba[np.arange(len(y_pred)), y_pred]
    correct = (y_pred == y_true).astype(int)

    bins = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.digitize(confidence, bins[1:-1])

    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append({
            "confidence_bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}",
            "n": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()),
            "empirical_accuracy": float(correct[mask].mean()),
        })
    return pd.DataFrame(rows)
