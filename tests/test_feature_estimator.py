from src.features.action_feature_estimator import estimate_features


def test_estimate_features_returns_valid_levels():
    est = estimate_features("notion", "create_task", {})
    for v in est.as_dict().values():
        assert v in (0, 1, 2)


def test_unknown_action_type_uses_conservative_default():
    est = estimate_features("email", "totally_unknown_action", {})
    assert est.as_dict() == {"reversibility": 1, "third_party_visibility": 1, "stakes": 1, "ambiguity": 1}
    assert est.notes


def test_external_parameter_raises_visibility_and_stakes():
    baseline = estimate_features("email", "send_email_internal", {})
    external = estimate_features("email", "send_email_internal", {"external": True})
    assert external.third_party_visibility >= baseline.third_party_visibility
    assert external.stakes >= baseline.stakes


def test_draft_forces_high_reversibility_low_visibility():
    est = estimate_features("email", "send_email_external", {"is_draft": True, "external": True})
    assert est.reversibility == 2
    assert est.third_party_visibility == 0


def test_underspecified_raises_ambiguity():
    baseline = estimate_features("calendar", "create_event", {})
    vague = estimate_features("calendar", "create_event", {"underspecified": True})
    assert vague.ambiguity >= baseline.ambiguity
