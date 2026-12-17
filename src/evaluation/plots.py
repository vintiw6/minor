"""Statistics plots for the report. Saves PNGs to results/plots/ (plus an index).

Run after the pipeline (python run.py all):  python run.py plots

Reads the tables the pipeline already wrote; also computes two curves itself:
  * learning curve  - accuracy vs number of participants
  * noise curve     - accuracy vs synthetic response noise
All numbers come from SYNTHETIC data (docs/RESEARCH_INTEGRITY.md); every figure says so.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from config import settings

# ---- Palette: dataviz-skill reference palette (light mode), fixed slot order ----
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4
MUTED = "#b8b8b8"                                         # de-emphasized (baselines)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
DIVERGING = {"pos": "#ec4647", "neg": "#257de0"}           # red = toward ASK_FIRST, blue = away
POLICIES = ["AUTO_EXECUTE", "NOTIFY", "ASK_FIRST"]
POLICY_LABEL = {"AUTO_EXECUTE": "Auto-execute", "NOTIFY": "Notify", "ASK_FIRST": "Ask first"}
MODEL_LABEL = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "logistic_regression_baseline": "LR baseline (4 features)",
    "decision_tree_baseline": "DT baseline (4 features)",
    "logistic_interactions": "LR + interactions",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
FOOTNOTE = "Synthetic data (1000 simulated participants) - not real participant results."

OUT = settings.results_dir / "plots"
INDEX: list[tuple[str, str]] = []


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
        "font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlepad": 12,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def _save(fig, name: str, caption: str):
    fig.text(0.01, 0.005, FOOTNOTE, fontsize=7.5, color=TEXT_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    INDEX.append((name, caption))
    print(f"  saved {name}")


def _table(name: str) -> pd.DataFrame:
    return pd.read_csv(settings.tables_dir / name)


def _bar_labels(ax, bars, fmt="{:.2f}", inside=False):
    for b in bars:
        w = b.get_width()
        ax.text(w - 0.005 if inside else w + 0.005, b.get_y() + b.get_height() / 2, fmt.format(w),
                va="center", ha="right" if inside else "left", fontsize=8, color=TEXT)


# ----------------------------------------------------------------------------- plots
def headline_metrics():
    df = _table("model_comparison.csv").set_index("model")
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    names = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    models = [m for m in MODEL_LABEL if m in df.index][:4]
    colors = [SERIES[0], SERIES[1], MUTED, "#8a8a8a"]
    fig, ax = plt.subplots(figsize=(9, 5))
    h = 0.19
    y = np.arange(len(metrics))
    for i, (m, c) in enumerate(zip(models, colors)):
        bars = ax.barh(y + (1.5 - i) * h, df.loc[m, metrics], height=h - 0.02, color=c,
                       label=MODEL_LABEL[m], edgecolor="white", linewidth=1)
        _bar_labels(ax, bars, "{:.3f}")
    ax.axvline(0.9, color=TEXT_2, lw=1, ls="--")
    ax.text(0.9, len(metrics) - 0.35, " 0.90 target", color=TEXT_2, fontsize=8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Score on held-out participants")
    ax.set_title("Personalized models clear 0.90; action-only baselines stay near 0.80")
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, -0.28))
    _save(fig, "01_headline_metrics.png", "Accuracy / precision / recall / F1: personalized models vs 4-feature baselines.")


def all_models():
    df = _table("model_tuning_summary.csv").sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [MUTED if m.endswith("_baseline") else SERIES[0] for m in df.model]
    bars = ax.barh([MODEL_LABEL.get(m, m) for m in df.model], df.f1_macro, color=colors, height=0.6)
    for b in bars:
        ax.text(b.get_width() - 0.004, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}",
                va="center", ha="right", fontsize=8, color="white" if b.get_facecolor()[2] > 0.8 else TEXT)
    ax.scatter(df.accuracy, range(len(df)), marker="|", s=220, color=TEXT, zorder=3, label="Accuracy")
    ax.axvline(0.9, color=TEXT_2, lw=1, ls="--")
    ax.set_xlim(0.6, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro-F1 (bars) · accuracy (tick)")
    ax.set_title("Every model that sees the person profile scores ~0.90 F1")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="Personalized (action + profile)"),
                       Patch(color=MUTED, label="Baseline (action features only)"),
                       ax.collections[0]], loc="lower right")
    _save(fig, "02_all_models.png", "Macro-F1 and accuracy of all seven tuned models.")


def confusion_matrices():
    models = ["logistic_regression", "decision_tree", "logistic_regression_baseline", "decision_tree_baseline"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax, m in zip(axes, models):
        cm = pd.read_csv(settings.tables_dir / f"confusion_matrix_{m}.csv", index_col=0)
        norm = cm.div(cm.sum(axis=1), axis=0).to_numpy()
        ax.imshow(norm, cmap=BLUE_RAMP, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{norm[i, j]:.0%}\n({cm.iat[i, j]})", ha="center", va="center", fontsize=8.5,
                        color="white" if norm[i, j] > 0.55 else TEXT)
        def lab(c):
            c = c.removeprefix("pred_").removeprefix("true_")
            return POLICY_LABEL.get(c, c)
        ax.set_xticks(range(3), [lab(c) for c in cm.columns], fontsize=8.5)
        ax.set_yticks(range(3), [lab(c) for c in cm.index], fontsize=8.5)
        ax.grid(False)
        ax.set_title(MODEL_LABEL[m], fontsize=10.5)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("True policy")
    fig.suptitle("Confusion matrices (row %), held-out participants", x=0.01, ha="left", fontweight="bold")
    _save(fig, "03_confusion_matrices.png", "Row-normalized confusion matrices for the four core models.")


def cross_app():
    df = _table("cross_app_leave_one_out.csv")
    apps = sorted(df.held_out_application.unique())
    models = ["logistic_regression", "decision_tree", "logistic_regression_baseline", "decision_tree_baseline"]
    colors = [SERIES[0], SERIES[1], MUTED, "#8a8a8a"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.2
    x = np.arange(len(apps))
    for i, (m, c) in enumerate(zip(models, colors)):
        vals = [df[(df.model == m) & (df.held_out_application == a)].accuracy.iloc[0] for a in apps]
        bars = ax.bar(x + (i - 1.5) * w, vals, w - 0.02, color=c, label=MODEL_LABEL[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"Held out: {a}" for a in apps])
    ax.set_ylim(0.5, 1.0)
    ax.axhline(0.9, color=TEXT_2, lw=1, ls="--")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Accuracy on the unseen app")
    ax.set_title("Trained on two apps, tested on the third: the boundary transfers")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _save(fig, "04_cross_app_generalization.png", "Leave-one-application-out accuracy.")


def per_application():
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    for i, (m, c) in enumerate([("logistic_regression", SERIES[0]), ("decision_tree", SERIES[1])]):
        df = _table(f"per_application_metrics_{m}.csv")
        x = np.arange(len(df))
        bars = ax.bar(x + (i - 0.5) * w, df.f1_macro, w - 0.03, color=c, label=MODEL_LABEL[m])
        for b, v in zip(bars, df.f1_macro):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, [a.title() for a in df.application])
    ax.set_ylim(0.6, 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Macro-F1 (test split)")
    ax.set_title("Performance is even across Gmail, Calendar and Tasks")
    ax.legend(loc="lower right")
    _save(fig, "05_per_application.png", "Macro-F1 per application for the main models.")


def _personalized_vs_baseline_scores(prefs, actions_df, seed):
    from sklearn.metrics import accuracy_score, f1_score
    from src.data.loader import build_modeling_dataset
    from src.features.encoding import BASELINE_FEATURE_COLUMNS, FEATURE_COLUMNS, to_X_y
    from src.models.splitting import participant_aware_split
    from src.models.train import train_model

    d = build_modeling_dataset(prefs, actions_df)
    tr, te = participant_aware_split(d, 0.2, seed)
    out = {}
    for key, name, cols in (("personalized", "logistic_regression", FEATURE_COLUMNS),
                            ("baseline", "logistic_regression_baseline", BASELINE_FEATURE_COLUMNS)):
        Xtr, ytr, _ = to_X_y(tr, feature_columns=cols)
        Xte, yte, _ = to_X_y(te, feature_columns=cols)
        p = train_model(name, Xtr, ytr, seed).predict(Xte)
        out[key] = (accuracy_score(yte, p), f1_score(yte, p, average="macro"))
    return out


def learning_curve(sizes=(25, 50, 100, 200, 400, 700, 1000), seeds=(1, 2, 3)):
    from src.data.actions import get_actions
    from src.data.loader import load_actions
    from src.data.synthetic import generate_synthetic_preferences

    actions, actions_df = get_actions(), load_actions()
    rows = []
    for n in sizes:
        for s in seeds:
            prefs, _ = generate_synthetic_preferences(actions, n_participants=n, seed=s)
            for k, (acc, f1) in _personalized_vs_baseline_scores(prefs, actions_df, s).items():
                rows.append({"n_participants": n, "model": k, "seed": s, "accuracy": acc, "f1_macro": f1})
    df = pd.DataFrame(rows)
    df.to_csv(settings.tables_dir / "learning_curve.csv", index=False)
    g = df.groupby(["model", "n_participants"]).accuracy.agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for k, c, label in (("personalized", SERIES[0], "Personalized (action + profile)"),
                        ("baseline", "#8a8a8a", "Baseline (action features only)")):
        s = g[g.model == k]
        ax.plot(s.n_participants, s["mean"], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.fill_between(s.n_participants, s["mean"] - s["std"], s["mean"] + s["std"], color=c, alpha=0.15, lw=0)
        ax.text(s.n_participants.iloc[-1] * 1.04, s["mean"].iloc[-1], f"{label}\n{s['mean'].iloc[-1]:.2f}",
                va="center", fontsize=8.5, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks(list(sizes), [str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlim(sizes[0] * 0.85, sizes[-1] * 3.2)
    ax.axhline(0.9, color=TEXT_2, lw=1, ls="--")
    ax.set_xlabel("Number of participants (log scale)")
    ax.set_ylabel("Test accuracy (mean ± sd, 3 seeds)")
    ax.set_title("Knowing the person adds ~13 points at every size; more people alone does not")
    _save(fig, "06_learning_curve.png", "Accuracy vs number of participants (personalized vs baseline LR).")


def noise_curve(levels=(0.3, 0.5, 0.7, 0.9, 1.2), n=400):
    from src.data.actions import get_actions
    from src.data.loader import load_actions
    from src.data.synthetic import generate_synthetic_preferences

    actions, actions_df = get_actions(), load_actions()
    rows = []
    for nz in levels:
        prefs, _ = generate_synthetic_preferences(actions, n_participants=n, seed=settings.random_seed, noise_sd=nz)
        for k, (acc, f1) in _personalized_vs_baseline_scores(prefs, actions_df, settings.random_seed).items():
            rows.append({"noise_sd": nz, "model": k, "accuracy": acc, "f1_macro": f1})
    df = pd.DataFrame(rows)
    df.to_csv(settings.tables_dir / "noise_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for k, c, label in (("personalized", SERIES[0], "Personalized"), ("baseline", "#8a8a8a", "Baseline")):
        s = df[df.model == k]
        ax.plot(s.noise_sd, s.f1_macro, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.text(s.noise_sd.iloc[-1] + 0.03, s.f1_macro.iloc[-1], f"{label} {s.f1_macro.iloc[-1]:.2f}",
                va="center", fontsize=8.5)
    ax.axvline(settings_noise(), color=TEXT_2, lw=1, ls=":")
    ax.text(settings_noise(), ax.get_ylim()[0] + 0.01, " current setting", color=TEXT_2, fontsize=8)
    ax.set_xlim(levels[0] - 0.05, levels[-1] + 0.3)
    ax.set_xlabel("Response noise (sd added to each simulated answer)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Robustness: scores fall as answers get noisier, the profile gain persists")
    _save(fig, "07_noise_robustness.png", "Macro-F1 vs synthetic response noise.")


def settings_noise() -> float:
    from src.data.synthetic import NOISE_SD
    return NOISE_SD


def personalization():
    path = settings.tables_dir / "personalization.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df = df[df.model == "LR"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    colors = [MUTED, MUTED, SERIES[0], SERIES[0]]
    bars = ax.barh(df.features, df.accuracy, color=colors[:len(df)], height=0.6)
    _bar_labels(ax, bars)
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy (5-fold participant-grouped CV, logistic regression)")
    ax.set_title("What the model needs to know about the person")
    _save(fig, "08_personalization_study.png", "Accuracy by feature set: action only, + calibration answers, + profile.")


def feature_importance():
    df = _table("decision_tree_feature_importance.csv").sort_values("importance")
    df = df[df.importance > 0.001]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.barh(df.feature.str.replace("_", " "), df.importance, color=SERIES[0], height=0.6)
    _bar_labels(ax, bars, "{:.1%}")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of impurity reduction")
    ax.set_title("Decision tree: what drives the delegation decision")
    _save(fig, "09_feature_importance.png", "Decision-tree feature importance.")


def lr_coefficients():
    df = _table("logistic_regression_coefficients.csv")
    df = df[df.policy_class == "ASK_FIRST"].sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = [DIVERGING["pos"] if c > 0 else DIVERGING["neg"] for c in df.coefficient]
    ax.barh(df.feature.str.replace("_", " "), df.coefficient, color=colors, height=0.6)
    for y, v in enumerate(df.coefficient):
        ax.text(v + (0.05 if v >= 0 else -0.05), y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8)
    ax.axvline(0, color=TEXT_2, lw=1)
    lim = df.coefficient.abs().max() * 1.25
    ax.set_xlim(-lim, lim)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Coefficient for ASK_FIRST (per standard deviation)")
    ax.set_title("Logistic regression: red pushes toward Ask first, blue away")
    _save(fig, "10_lr_coefficients.png", "Standardized LR coefficients for the ASK_FIRST class.")


def policy_distribution():
    df = pd.read_csv(settings.processed_data_dir / "modeling_dataset.csv")
    groups = [("All actions", df)] + [(a.title(), s) for a, s in df.groupby("application")]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for y, (name, sub) in enumerate(groups):
        share = sub.policy_preference.value_counts(normalize=True).reindex(POLICIES).fillna(0)
        left = 0
        for p, c in zip(POLICIES, SERIES):
            ax.barh(y, share[p], left=left, color=c, edgecolor="white", linewidth=2, height=0.6,
                    label=POLICY_LABEL[p] if y == 0 else None)
            if share[p] > 0.06:
                ax.text(left + share[p] / 2, y, f"{share[p]:.0%}", ha="center", va="center", fontsize=8.5,
                        color=TEXT)
            left += share[p]
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(False)
    ax.set_title("How participants want actions handled")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, "11_policy_distribution.png", "Share of each delegation policy, overall and per app.")


def profile_effect():
    df = pd.read_csv(settings.processed_data_dir / "modeling_dataset.csv")
    if "automation_comfort" not in df.columns:
        return
    df["comfort_bin"] = pd.cut(df.automation_comfort, [0.9, 2, 3, 4, 5.1], labels=["1-2", "2-3", "3-4", "4-5"])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for stakes, c, label in ((0, SERIES[0], "Low stakes"), (1, SERIES[1], "Medium stakes"), (2, SERIES[2], "High stakes")):
        s = df[df.stakes == stakes].groupby("comfort_bin", observed=True).policy_preference.apply(
            lambda x: (x == "ASK_FIRST").mean())
        ax.plot(range(len(s)), s.values, color=c, lw=2, marker="o", ms=7, mec="white", mew=1.5)
        ax.text(-0.1, s.values[0], label, va="center", ha="right", fontsize=8.5)
    ax.set_xticks(range(4), ["1-2", "2-3", "3-4", "4-5"])
    ax.set_xlim(-0.9, 3.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Self-reported automation comfort (profile scale)")
    ax.set_ylabel("Share choosing 'Ask first'")
    ax.set_title("Same action, different people: comfort with automation changes the answer")
    _save(fig, "12_profile_effect.png", "ASK_FIRST rate by automation comfort, split by stakes.")


def simulation():
    df = _table("baseline_experiment_summary.csv").set_index("policy_name")
    order = ["always_ask", "always_auto", "learned_policy"]
    labels = ["Always ask", "Always auto", "Learned policy"]
    panels = [("accuracy_vs_participant_preference", "Matches the user's preference", "{:.0%}"),
              ("unwanted_auto_rate", "Acted when it should have asked", "{:.1%}"),
              ("simulated_time_cost_seconds_mean", "Simulated seconds per action", "{:.1f}s")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (col, title, fmt) in zip(axes, panels):
        vals = df.loc[order, col]
        colors = [MUTED, MUTED, SERIES[0]]
        bars = ax.bar(labels, vals, color=colors, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, vals.max() * 1.18)
    fig.suptitle("Simulated agent: learned policy vs fixed rules", x=0.01, ha="left", fontweight="bold")
    _save(fig, "13_simulation_experiment.png", "Baseline experiment: preference match, unwanted auto-execution, time cost.")


def reliability():
    from sklearn.calibration import calibration_curve
    from src.features.encoding import to_X_y
    from src.models.train import load_model

    test = pd.read_csv(settings.processed_data_dir / "test_split.csv")
    X, y, _ = to_X_y(test)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
    for name, c in (("logistic_regression_calibrated", SERIES[0]), ("decision_tree_calibrated", SERIES[1])):
        model = load_model(name, settings.models_dir)
        proba = model.predict_proba(X)
        conf, correct = proba.max(axis=1), (proba.argmax(axis=1) == y)
        frac, mean = calibration_curve(correct, conf, n_bins=8, strategy="quantile")
        ax.plot(mean, frac, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5,
                label=MODEL_LABEL[name.removesuffix("_calibrated")])
    ax.axvspan(0, settings.confidence_threshold, color=GRID, alpha=0.6, lw=0)
    ax.text(0.02, 0.95, f"below {settings.confidence_threshold:.1f}:\nalways Ask first", fontsize=8, color=TEXT_2, va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Model confidence")
    ax.set_ylabel("Actual share correct")
    ax.set_title("Calibration: when the models are unsure, they are usually still right")
    ax.legend(loc="lower right")
    _save(fig, "14_confidence_calibration.png", "Reliability diagram of the calibrated models + safety threshold.")


def write_index():
    lines = ["# Result plots", "", FOOTNOTE, "", "Regenerate with `python run.py plots`.", ""]
    for name, caption in INDEX:
        lines += [f"## {name}", caption, "", f"![{name}]({name})", ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _style()
    print(f"Writing plots to {OUT}")
    for fn in (headline_metrics, all_models, confusion_matrices, cross_app, per_application,
               learning_curve, noise_curve, personalization, feature_importance, lr_coefficients,
               policy_distribution, profile_effect, simulation, reliability):
        fn()
    write_index()
    print(f"Done: {len(INDEX)} plots + README.md index.")


if __name__ == "__main__":
    main()
