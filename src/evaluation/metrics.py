"""Shared classification metrics (model comparison, cross-app eval, Streamlit views)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from src.data.schema import POLICY_ORDER


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "n_samples": int(len(y_true)),
    }


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    labels = list(range(len(POLICY_ORDER)))
    rep = classification_report(y_true, y_pred, labels=labels, target_names=POLICY_ORDER,
                                output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def unsafe_auto_rate(y_true, y_pred) -> float:
    """Of actions the model would AUTO-execute, share where the user wanted NOTIFY/ASK (0=AUTO)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n_auto = (y_pred == 0).sum()
    return float(((y_pred == 0) & (y_true > 0)).sum() / n_auto) if n_auto else 0.0


def unnecessary_ask_rate(y_true, y_pred) -> float:
    """Of ASK_FIRST predictions, share where the user wanted AUTO."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n_ask = (y_pred == 2).sum()
    return float(((y_pred == 2) & (y_true == 0)).sum() / n_ask) if n_ask else 0.0


def confusion_df(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(POLICY_ORDER))))
    return pd.DataFrame(cm, index=[f"true_{p}" for p in POLICY_ORDER],
                        columns=[f"pred_{p}" for p in POLICY_ORDER])


def mean_confidence(proba: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(proba[np.arange(len(y_pred)), y_pred]))


def calibration_table(y_true, proba, n_bins: int = 5) -> pd.DataFrame:
    y_pred = proba.argmax(axis=1)
    conf = proba[np.arange(len(y_pred)), y_pred]
    correct = (y_pred == y_true).astype(int)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(conf, bins[1:-1])
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            rows.append({"confidence_bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}", "n": int(m.sum()),
                         "mean_confidence": float(conf[m].mean()),
                         "empirical_accuracy": float(correct[m].mean())})
    return pd.DataFrame(rows)


def threshold_sweep(y_true, proba, thresholds=(0.4, 0.5, 0.6, 0.7, 0.8)) -> pd.DataFrame:
    """Applies the ASK_FIRST confidence fallback at each threshold: accuracy vs safety."""
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = proba.argmax(1).copy()
        fallback = proba.max(1) < t
        pred[fallback] = 2
        rows.append({"threshold": t, "fallback_rate": float(fallback.mean()),
                     **classification_metrics(y_true, pred),
                     "unsafe_auto_rate": unsafe_auto_rate(y_true, pred),
                     "unnecessary_ask_rate": unnecessary_ask_rate(y_true, pred)})
    return pd.DataFrame(rows)