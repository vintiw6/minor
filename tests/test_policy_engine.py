from src.data.schema import Policy
from src.policy.engine import PolicyEngine


def _engine(trained_models_dir, threshold=0.0):
    return PolicyEngine(
        model_name="decision_tree",
        models_dir=trained_models_dir,
        confidence_threshold=threshold,
    )


def test_decide_returns_valid_policy(trained_models_dir):
    engine = _engine(trained_models_dir)
    decision = engine.decide({"reversibility": 2, "third_party_visibility": 0, "stakes": 0, "ambiguity": 0})
    assert decision.policy in (Policy.AUTO_EXECUTE.value, Policy.NOTIFY.value, Policy.ASK_FIRST.value)
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.reason


def test_low_confidence_triggers_safety_fallback(trained_models_dir):
    # Threshold of 1.01 can never be met by any predict_proba output, so
    # every decision must be forced to ASK_FIRST via the fallback.
    engine = _engine(trained_models_dir, threshold=1.01)
    decision = engine.decide({"reversibility": 2, "third_party_visibility": 0, "stakes": 0, "ambiguity": 0})
    assert decision.policy == Policy.ASK_FIRST.value
    assert decision.fallback_triggered is True
    assert "safety" in decision.reason.lower()


def test_missing_feature_falls_back_to_ask_first(trained_models_dir):
    engine = _engine(trained_models_dir)
    decision = engine.decide({"reversibility": 2, "third_party_visibility": 0, "stakes": 0})
    assert decision.policy == Policy.ASK_FIRST.value
    assert decision.fallback_triggered is True


def test_out_of_range_feature_falls_back_to_ask_first(trained_models_dir):
    engine = _engine(trained_models_dir)
    decision = engine.decide({"reversibility": 5, "third_party_visibility": 0, "stakes": 0, "ambiguity": 0})
    assert decision.policy == Policy.ASK_FIRST.value
    assert decision.fallback_triggered is True


def test_high_risk_features_favor_ask_first(trained_models_dir):
    engine = _engine(trained_models_dir)
    decision = engine.decide({"reversibility": 0, "third_party_visibility": 2, "stakes": 2, "ambiguity": 2})
    assert decision.raw_model_policy == Policy.ASK_FIRST.value


def test_profile_changes_decision_direction(trained_models_dir):
    """A very cautious profile should never be MORE likely to auto-execute than a
    very automation-friendly one for the same action."""
    from src.features.encoding import PROFILE_FEATURES

    engine = PolicyEngine(model_name="logistic_regression", models_dir=trained_models_dir,
                          confidence_threshold=0.0)
    action = {"reversibility": 1, "third_party_visibility": 1, "stakes": 1, "ambiguity": 1}
    cautious = {f: 5.0 for f in PROFILE_FEATURES} | {"automation_comfort": 1.0}
    relaxed = {f: 1.0 for f in PROFILE_FEATURES} | {"automation_comfort": 5.0}
    p_auto_cautious = engine.decide(action, profile=cautious).probabilities["AUTO_EXECUTE"]
    p_auto_relaxed = engine.decide(action, profile=relaxed).probabilities["AUTO_EXECUTE"]
    assert p_auto_relaxed >= p_auto_cautious


def test_engine_works_without_profile(trained_models_dir):
    engine = _engine(trained_models_dir)
    d = engine.decide({"reversibility": 2, "third_party_visibility": 0, "stakes": 0, "ambiguity": 0})
    assert d.raw_model_policy in ("AUTO_EXECUTE", "NOTIFY", "ASK_FIRST")
