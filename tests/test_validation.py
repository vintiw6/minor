import pandas as pd

from src.data.validation import validate_actions, validate_preferences


def test_validate_actions_passes_clean_data(actions_df):
    report = validate_actions(actions_df)
    assert report.n_output_rows == report.n_input_rows
    assert report.issues == []


def test_validate_actions_flags_invalid_feature_value(actions_df):
    df = actions_df.copy()
    df.loc[0, "stakes"] = 9
    report = validate_actions(df)
    assert report.n_output_rows == report.n_input_rows - 1
    assert any("invalid 'stakes'" in i for i in report.issues)


def test_validate_actions_flags_duplicate_id(actions_df):
    df = pd.concat([actions_df, actions_df.iloc[[0]]], ignore_index=True)
    report = validate_actions(df)
    assert report.n_output_rows == len(actions_df)


def test_validate_preferences_removes_invalid_policy(actions_df):
    prefs = pd.DataFrame({
        "participant_id": ["p1", "p2"],
        "action_id": [actions_df.iloc[0]["action_id"], actions_df.iloc[1]["action_id"]],
        "policy_preference": ["AUTO_EXECUTE", "NOT_A_POLICY"],
    })
    clean, report = validate_preferences(prefs, actions_df)
    assert len(clean) == 1
    assert any("invalid policy label" in i for i in report.issues)


def test_validate_preferences_removes_unknown_action_id(actions_df):
    prefs = pd.DataFrame({
        "participant_id": ["p1"],
        "action_id": ["does_not_exist"],
        "policy_preference": ["ASK_FIRST"],
    })
    clean, report = validate_preferences(prefs, actions_df)
    assert len(clean) == 0
    assert any("not in the action catalog" in i for i in report.issues)


def test_validate_preferences_dedupes_participant_action(actions_df):
    aid = actions_df.iloc[0]["action_id"]
    prefs = pd.DataFrame({
        "participant_id": ["p1", "p1"],
        "action_id": [aid, aid],
        "policy_preference": ["AUTO_EXECUTE", "ASK_FIRST"],
    })
    clean, report = validate_preferences(prefs, actions_df)
    assert len(clean) == 1
    assert any("duplicate participant/action" in i for i in report.issues)


def test_validate_preferences_normalizes_case(actions_df):
    aid = actions_df.iloc[0]["action_id"]
    prefs = pd.DataFrame({
        "participant_id": ["p1"],
        "action_id": [aid],
        "policy_preference": ["ask_first"],
    })
    clean, _ = validate_preferences(prefs, actions_df)
    assert clean.iloc[0]["policy_preference"] == "ASK_FIRST"
