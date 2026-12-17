from src.data.schema import DataSource, POLICY_ORDER


def test_synthetic_preferences_labeled_as_synthetic(small_preferences_and_participants):
    prefs, participants = small_preferences_and_participants
    assert (prefs["source"] == DataSource.SYNTHETIC.value).all()


def test_synthetic_covers_all_policies(small_preferences_and_participants):
    prefs, _ = small_preferences_and_participants
    assert set(prefs["policy_preference"].unique()) <= set(POLICY_ORDER)
    assert set(prefs["policy_preference"].unique()) == set(POLICY_ORDER)


def test_synthetic_participants_have_distinct_archetypes(small_preferences_and_participants):
    _, participants = small_preferences_and_participants
    from src.data.synthetic import ARCHETYPES

    assert set(participants["archetype"]) == set(ARCHETYPES)


def test_synthetic_profile_scales_in_range(small_preferences_and_participants):
    from src.features.encoding import PROFILE_FEATURES

    prefs, participants = small_preferences_and_participants
    for col in PROFILE_FEATURES:
        assert participants[col].between(1, 5).all()
        assert col in prefs.columns


def test_higher_stakes_shifts_distribution_toward_ask_first():
    """Sanity check on the risk-score design: within the same participant
    pool, higher-stakes actions should be judged ASK_FIRST more often than
    lower-stakes actions (Section 8 requirement)."""
    from src.data.actions import get_actions
    from src.data.synthetic import generate_synthetic_preferences

    actions = get_actions()
    prefs, _ = generate_synthetic_preferences(actions, n_participants=30, seed=7)

    action_by_id = {a.action_id: a for a in actions}
    prefs = prefs.copy()
    prefs["stakes"] = prefs["action_id"].map(lambda aid: action_by_id[aid].stakes)

    ask_rate_low = (prefs[prefs["stakes"] == 0]["policy_preference"] == "ASK_FIRST").mean()
    ask_rate_high = (prefs[prefs["stakes"] == 2]["policy_preference"] == "ASK_FIRST").mean()
    assert ask_rate_high > ask_rate_low
