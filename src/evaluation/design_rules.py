"""Design-rule extraction (Section 28).

Walks the fitted decision tree's leaves to produce human-readable
"IF ... THEN policy" rules, each annotated with the evidence that supports
it: how many training examples reached that leaf (support) and what
fraction of them agreed with the leaf's majority policy (purity/confidence).
Only rules actually present in the fitted tree are reported — nothing here
is hand-written.
"""
from __future__ import annotations

import pandas as pd
from sklearn.tree import _tree

from src.data.schema import POLICY_ORDER
from src.features.encoding import ACTION_FEATURES, FEATURE_COLUMNS

_FEATURE_PHRASE = {
    "reversibility": "reversibility",
    "third_party_visibility": "third-party visibility",
    "stakes": "stakes",
    "ambiguity": "ambiguity",
}


def _continuous_phrase(feature: str, lo: float, hi: float) -> str:
    """Profile scales (1-5) and interaction terms are continuous: state the bound."""
    name = feature.replace("_x_", " x ").replace("_", " ")
    if lo == float("-inf"):
        return f"{name} <= {hi:.2f}"
    if hi == float("inf"):
        return f"{name} > {lo:.2f}"
    return f"{lo:.2f} < {name} <= {hi:.2f}"


def _levels_to_phrase(feature: str, levels: set[int]) -> str:
    phrase = _FEATURE_PHRASE[feature]
    label = {0: "Low", 1: "Medium", 2: "High"}
    if levels == {0}:
        return f"{phrase} is Low"
    if levels == {1}:
        return f"{phrase} is Medium"
    if levels == {2}:
        return f"{phrase} is High"
    ordered = " or ".join(label[v] for v in sorted(levels))
    return f"{phrase} is {ordered}"


def extract_rules_from_tree(model, feature_names=None, class_names=None) -> pd.DataFrame:
    """Walks every root->leaf path, merging bounds on the same feature that
    is split on more than once along a path (a single feature can appear at
    both the 0.5 and 1.5 thresholds since values are 0/1/2), so each rule's
    condition lists every feature at most once.
    """
    feature_names = feature_names or FEATURE_COLUMNS
    class_names = class_names or POLICY_ORDER

    tree_ = model.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    rules = []

    def recurse(node, bounds):
        # bounds: {feature: (lower_exclusive, upper_inclusive)}
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            lo, hi = bounds.get(name, (float("-inf"), float("inf")))

            left_bounds = dict(bounds)
            left_bounds[name] = (lo, min(hi, threshold))
            recurse(tree_.children_left[node], left_bounds)

            right_bounds = dict(bounds)
            right_bounds[name] = (max(lo, threshold), hi)
            recurse(tree_.children_right[node], right_bounds)
        else:
            proportions = tree_.value[node][0]
            n_samples = int(tree_.n_node_samples[node])
            majority_idx = int(proportions.argmax())
            purity = float(proportions[majority_idx])

            conditions = []
            for feat in feature_names:
                if feat not in bounds:
                    continue
                lo, hi = bounds[feat]
                if feat not in ACTION_FEATURES:
                    conditions.append(_continuous_phrase(feat, lo, hi))
                    continue
                levels = {v for v in (0, 1, 2) if lo < v <= hi}
                if levels and levels != {0, 1, 2}:
                    conditions.append(_levels_to_phrase(feat, levels))

            rules.append({
                "condition": " AND ".join(conditions) if conditions else "(always)",
                "predicted_policy": class_names[majority_idx],
                "support_n": n_samples,
                "confidence": round(purity, 3),
            })

    recurse(0, {})
    df = pd.DataFrame(rules)
    return df.sort_values(["support_n", "confidence"], ascending=False).reset_index(drop=True)


def rank_rules(rules_df: pd.DataFrame, min_support: int = 5, min_confidence: float = 0.6) -> pd.DataFrame:
    filtered = rules_df[
        (rules_df["support_n"] >= min_support) & (rules_df["confidence"] >= min_confidence)
    ].copy()
    filtered["evidence"] = filtered.apply(
        lambda r: f"Decision Tree leaf: n={r['support_n']}, confidence={r['confidence']:.0%}", axis=1
    )
    return filtered.sort_values(["confidence", "support_n"], ascending=False).reset_index(drop=True)


def to_markdown_table(ranked_df: pd.DataFrame) -> str:
    lines = ["| Condition | Predicted Policy | Support | Confidence | Evidence |",
             "|---|---|---|---|---|"]
    for _, r in ranked_df.iterrows():
        lines.append(
            f"| {r['condition']} | {r['predicted_policy']} | {r['support_n']} | "
            f"{r['confidence']:.0%} | {r['evidence']} |"
        )
    return "\n".join(lines)


def main() -> None:
    from config import settings
    from src.models.train import load_model, load_model_metadata

    model = load_model("decision_tree", settings.models_dir)
    names = load_model_metadata("decision_tree", settings.models_dir).get("feature_columns")
    rules_df = extract_rules_from_tree(model, feature_names=names)
    rules_df.to_csv(settings.rules_dir / "all_tree_rules.csv", index=False)

    ranked = rank_rules(rules_df)
    ranked.to_csv(settings.rules_dir / "ranked_design_rules.csv", index=False)

    md = to_markdown_table(ranked)
    (settings.rules_dir / "design_rules.md").write_text(md, encoding="utf-8")

    print(f"Extracted {len(rules_df)} leaf rules, {len(ranked)} passed the "
          f"support/confidence ranking filter.\n")
    print(md)
    print(f"\nSaved to {settings.rules_dir}")


if __name__ == "__main__":
    main()
