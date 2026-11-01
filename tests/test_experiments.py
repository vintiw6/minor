import pandas as pd

from src.data.schema import Policy
from src.experiments.baselines import AlwaysAskPolicy, AlwaysAutoPolicy
from src.experiments.simulation import run_experiment


def test_always_ask_baseline_always_asks():
    baseline = AlwaysAskPolicy()
    decision = baseline.decide({"reversibility": 2, "third_party_visibility": 0, "stakes": 0, "ambiguity": 0})
    assert decision.policy == Policy.ASK_FIRST.value


def test_always_auto_baseline_always_autos():
    baseline = AlwaysAutoPolicy()
    decision = baseline.decide({"reversibility": 0, "third_party_visibility": 2, "stakes": 2, "ambiguity": 2})
    assert decision.policy == Policy.AUTO_EXECUTE.value


def test_run_experiment_computes_unwanted_auto_rate(trained_models_dir):
    from src.policy.engine import PolicyEngine

    df = pd.DataFrame([
        {"action_id": "a1", "application": "email", "reversibility": 0, "third_party_visibility": 2,
         "stakes": 2, "ambiguity": 2, "policy_preference": "ASK_FIRST"},
        {"action_id": "a2", "application": "email", "reversibility": 2, "third_party_visibility": 0,
         "stakes": 0, "ambiguity": 0, "policy_preference": "AUTO_EXECUTE"},
    ])
    engine = PolicyEngine(model_name="decision_tree", models_dir=trained_models_dir, confidence_threshold=0.0)
    per_action, summary = run_experiment(df, engine)

    always_auto_row = summary.loc["always_auto"]
    # always_auto executes a1 without asking, but the participant wanted ASK_FIRST -> unwanted.
    assert always_auto_row["unwanted_auto_rate"] == 0.5

    always_ask_row = summary.loc["always_ask"]
    # always_ask asks for a2, but participant wanted AUTO_EXECUTE -> unnecessary ask.
    assert always_ask_row["unnecessary_ask_rate"] == 0.5

    assert set(per_action["policy_name"].unique()) == {"always_ask", "always_auto", "learned_policy"}
