"""The policy engine (Section 18) + safety fallback (Section 19).

This is the ONLY place that turns a model prediction into a delegation
decision. It loads the already-trained model from disk (via
src.models.train.load_model) rather than re-implementing any decision logic,
and it is the single place where the conservative confidence fallback is
applied — that fallback is a system safety mechanism layered on top of the
model, not something the model itself was trained to do.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from config import settings
from src.data.schema import FEATURE_DESCRIPTIONS, POLICY_ORDER, Policy
from src.features.encoding import ACTION_FEATURES, NEUTRAL_PROFILE, PROFILE_FEATURES, feature_row
from src.models.train import feature_columns_for, load_model, load_model_metadata

FEATURE_COLUMNS = ACTION_FEATURES  # the per-action inputs a caller must supply

_FEATURE_LABELS = {
    "reversibility": {0: "low reversibility (hard to undo)", 1: "medium reversibility", 2: "high reversibility (easy to undo)"},
    "third_party_visibility": {0: "low third-party visibility (private)", 1: "medium third-party visibility", 2: "high third-party visibility (external/visible)"},
    "stakes": {0: "low stakes", 1: "medium stakes", 2: "high stakes"},
    "ambiguity": {0: "low ambiguity (clearly specified)", 1: "medium ambiguity", 2: "high ambiguity (under-specified)"},
}


@dataclass
class PolicyDecision:
    policy: str
    confidence: float
    reason: str
    raw_model_policy: str
    raw_model_confidence: float
    fallback_triggered: bool
    model_used: str
    feature_values: dict = field(default_factory=dict)
    probabilities: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "policy": self.policy,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "raw_model_policy": self.raw_model_policy,
            "raw_model_confidence": round(self.raw_model_confidence, 4),
            "fallback_triggered": self.fallback_triggered,
            "model_used": self.model_used,
            "feature_values": self.feature_values,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
        }


def _explain(features: dict, predicted_policy: str) -> str:
    """Builds a human-readable reason from the feature values themselves —
    the same style used in the synopsis's example ("high stakes, high
    third-party visibility, and low reversibility").
    """
    # Which features are "notable" for this decision: extremes (0 or 2).
    notable = []
    for feat in FEATURE_COLUMNS:
        level = features[feat]
        if predicted_policy == Policy.ASK_FIRST.value and level in (0, 2):
            # For ASK_FIRST, "risky" extremes matter most.
            if (feat == "reversibility" and level == 0) or (feat != "reversibility" and level == 2):
                notable.append(_FEATURE_LABELS[feat][level])
        elif predicted_policy == Policy.AUTO_EXECUTE.value:
            if (feat == "reversibility" and level == 2) or (feat != "reversibility" and level == 0):
                notable.append(_FEATURE_LABELS[feat][level])

    if not notable:
        notable = [_FEATURE_LABELS[f][features[f]] for f in FEATURE_COLUMNS]

    joined = ", ".join(notable[:-1]) + (f", and {notable[-1]}" if len(notable) > 1 else notable[0])
    return f"The action has {joined}."


class PolicyEngine:
    """Loads a trained model once and turns feature dicts into decisions."""

    def __init__(self, model_name: str | None = None, models_dir=None,
                 confidence_threshold: float | None = None, profile: dict | None = None):
        """`profile`: the user's self-report scales (1-5, see PROFILE_FEATURES). Missing
        scales default to the neutral midpoint 3.0, i.e. an "average" user."""
        self.model_name = model_name or settings.default_model
        self.models_dir = models_dir or settings.models_dir
        self.confidence_threshold = (
            confidence_threshold if confidence_threshold is not None else settings.confidence_threshold
        )
        self.model = load_model(self.model_name, self.models_dir)
        self.metadata = load_model_metadata(self.model_name, self.models_dir)
        self.profile = {**NEUTRAL_PROFILE, **(profile or {})}
        self.input_columns = self.metadata.get("feature_columns") or feature_columns_for(self.model_name)
        n_in = getattr(self.model, "n_features_in_", None)
        if n_in is not None and n_in != len(self.input_columns):  # metadata from an older run
            self.input_columns = ACTION_FEATURES if n_in == len(ACTION_FEATURES) else feature_columns_for(self.model_name)

    def decide(self, features: dict, profile: dict | None = None) -> PolicyDecision:
        """`features`: the action's 4 features (0/1/2). Profile scales may be passed in
        `profile` or inside `features`; otherwise the engine's profile is used."""
        missing = [f for f in FEATURE_COLUMNS if f not in features]
        if missing:
            # Missing features: cannot trust the model at all -> conservative fallback.
            return PolicyDecision(
                policy=Policy.ASK_FIRST.value,
                confidence=0.0,
                reason=f"Missing required feature(s) {missing}; cannot score this action safely.",
                raw_model_policy="UNKNOWN",
                raw_model_confidence=0.0,
                fallback_triggered=True,
                model_used=self.model_name,
                feature_values=features,
            )

        invalid = [f for f in FEATURE_COLUMNS if features[f] not in (0, 1, 2)]
        if invalid:
            return PolicyDecision(
                policy=Policy.ASK_FIRST.value,
                confidence=0.0,
                reason=f"Feature(s) {invalid} outside the valid 0/1/2 range; treated as out-of-distribution.",
                raw_model_policy="UNKNOWN",
                raw_model_confidence=0.0,
                fallback_triggered=True,
                model_used=self.model_name,
                feature_values=features,
            )

        person = {**self.profile, **{k: features[k] for k in PROFILE_FEATURES if k in features}, **(profile or {})}
        action = {f: features[f] for f in FEATURE_COLUMNS}
        X = np.array([feature_row(action, person, self.input_columns)], dtype=float)
        proba = self.model.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))
        raw_policy = POLICY_ORDER[pred_idx]
        raw_confidence = float(proba[pred_idx])
        probabilities = {POLICY_ORDER[i]: float(p) for i, p in enumerate(proba)}

        fallback = raw_confidence < self.confidence_threshold
        if fallback:
            final_policy = Policy.ASK_FIRST.value
            reason = (
                f"Model confidence ({raw_confidence:.2f}) is below the safety threshold "
                f"({self.confidence_threshold:.2f}), so the action is held for confirmation "
                f"regardless of the raw prediction ({raw_policy}). This is a system safety "
                "fallback, not a learned behavior."
            )
        else:
            final_policy = raw_policy
            reason = _explain(features, final_policy)

        return PolicyDecision(
            policy=final_policy,
            confidence=raw_confidence,
            reason=reason,
            raw_model_policy=raw_policy,
            raw_model_confidence=raw_confidence,
            fallback_triggered=fallback,
            model_used=self.model_name,
            feature_values=features,
            probabilities=probabilities,
        )


def main() -> None:
    engine = PolicyEngine()
    examples = [
        {"reversibility": 2, "third_party_visibility": 0, "stakes": 0, "ambiguity": 0},
        {"reversibility": 1, "third_party_visibility": 1, "stakes": 1, "ambiguity": 1},
        {"reversibility": 0, "third_party_visibility": 2, "stakes": 2, "ambiguity": 1},
    ]
    for feats in examples:
        decision = engine.decide(feats)
        print(feats)
        print(f"  -> {decision.policy} (confidence={decision.confidence:.2f})")
        print(f"     {decision.reason}\n")


if __name__ == "__main__":
    main()
