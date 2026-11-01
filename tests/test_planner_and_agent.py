import pytest

from src.agent.orchestrator import CrossAppAgent
from src.agent.planner import plan
from src.policy.engine import PolicyEngine


def test_planner_splits_demo_request_into_three_actions():
    request = (
        "Create a Notion task to prepare the presentation, "
        "schedule a meeting with the team, "
        "and send them an email with the meeting details."
    )
    actions = plan(request)
    assert [a.application for a in actions] == ["notion", "calendar", "email"]


def test_planner_handles_external_email_keyword():
    actions = plan("Send an email to the client confirming the contract change.")
    assert len(actions) == 1
    assert actions[0].application == "email"
    assert actions[0].parameters["external"] is True


@pytest.fixture()
def isolated_agent(tmp_path, monkeypatch, trained_models_dir):
    from config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    engine = PolicyEngine(model_name="decision_tree", models_dir=trained_models_dir, confidence_threshold=0.0)
    return CrossAppAgent(policy_engine=engine)


def test_agent_processes_multi_action_request(isolated_agent):
    request = "Create a Notion task to prepare the presentation."
    traces = isolated_agent.process(request)
    assert len(traces) == 1
    trace = traces[0]
    assert trace.status in ("executed", "executed_notified", "pending_confirmation")
    assert trace.decision.policy in ("AUTO_EXECUTE", "NOTIFY", "ASK_FIRST")


def test_agent_confirm_executes_pending_action(isolated_agent, monkeypatch):
    # Force ASK_FIRST by cranking the confidence threshold impossibly high.
    isolated_agent.policy_engine.confidence_threshold = 1.01
    traces = isolated_agent.process("Create a Notion task to prepare the presentation.")
    trace = traces[0]
    assert trace.status == "pending_confirmation"
    assert trace.execution is None

    confirmed = isolated_agent.confirm(trace)
    assert confirmed.status == "executed_after_confirmation"
    assert confirmed.execution.success is True
