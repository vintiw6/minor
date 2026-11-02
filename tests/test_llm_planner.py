"""Gemini planner: schema conversion, validation, and fallback to keyword rules.

A fake client stands in for the Gemini API, so no key or network is needed.
"""
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from src.agent.llm_planner import GeminiPlanner, catalog_types
from src.agent.orchestrator import CrossAppAgent

NOW = datetime(2026, 11, 3, 12, 0)


class FakeClient:
    def __init__(self, payload=None, error=None):
        self.payload, self.error, self.calls = payload, error, []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return SimpleNamespace(text=json.dumps(self.payload))


def _planner(payload=None, error=None):
    return GeminiPlanner(api_key="x", model="gemini-test", client=FakeClient(payload, error))


DEMO_PAYLOAD = {"actions": [
    {"source_text": "Create a task to prepare the presentation", "application": "tasks",
     "action_type": "create_task", "title": "Prepare the presentation",
     "external": False, "underspecified": False, "irreversible": False},
    {"source_text": "schedule a meeting with the team tomorrow at 3pm", "application": "calendar",
     "action_type": "create_event", "title": "Team meeting", "attendees": ["the team"],
     "start": "2026-11-04T15:00:00", "has_time": True, "duration_minutes": 30,
     "external": False, "underspecified": False, "irreversible": False},
    {"source_text": "send them an email with the meeting details", "application": "email",
     "action_type": "send_email_internal", "recipients": ["the team"], "subject": "Team meeting tomorrow at 3pm",
     "body": "Hi all, we're meeting tomorrow at 3pm.", "external": False, "underspecified": False,
     "irreversible": False},
]}


def test_gemini_answer_becomes_agent_actions():
    result = _planner(DEMO_PAYLOAD).plan("demo", now=NOW)
    assert [a.application for a in result.actions] == ["tasks", "calendar", "email"]
    event = result.actions[1].parameters
    assert event["start"] == "2026-11-04T15:00:00"
    assert event["time"] == "Wed 04 Nov, 3:00 PM"
    email = result.actions[2].parameters
    assert email["to"] == ["the team"] and email["body"].startswith("Hi all")
    assert result.actions[0].description == "Create a task to prepare the presentation"


def test_request_and_context_are_sent_with_schema_restricted_to_catalog():
    planner = _planner({"actions": []})
    planner.plan("book a call with Alex", now=NOW)
    call = planner.client.calls[0]
    assert call["contents"] == "book a call with Alex"
    assert "Tuesday 03 November 2026" in call["config"].system_instruction
    enum = call["config"].response_json_schema["properties"]["actions"]["items"]["properties"]["action_type"]["enum"]
    assert set(enum) == {t for types in catalog_types().values() for t in types}
    assert call["config"].temperature == 0


def test_unknown_or_mismatched_action_types_are_dropped():
    payload = {"actions": [
        {"source_text": "x", "application": "email", "action_type": "create_task",
         "external": False, "underspecified": False, "irreversible": False},
        {"source_text": "y", "application": "tasks", "action_type": "create_task", "title": "Y",
         "external": False, "underspecified": False, "irreversible": False},
    ]}
    result = _planner(payload).plan("x and y", now=NOW)
    assert [a.parameters["title"] for a in result.actions] == ["Y"]
    assert len(result.dropped) == 1


def test_external_internal_email_is_upgraded_and_missing_recipient_is_underspecified():
    payload = {"actions": [{"source_text": "email the client", "application": "email",
                            "action_type": "send_email_internal", "recipients": [], "subject": "Hi",
                            "external": True, "underspecified": False, "irreversible": False}]}
    action = _planner(payload).plan("email the client", now=NOW).actions[0]
    assert action.action_type == "send_email_external"
    assert action.parameters["underspecified"] is True


def test_recurring_event_gets_rrule_and_plain_english():
    payload = {"actions": [{"source_text": "standup every weekday at 10", "application": "calendar",
                            "action_type": "create_event", "title": "Standup", "start": "2026-11-04T10:00:00",
                            "has_time": True, "recurrence_rrule": "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR",
                            "external": False, "underspecified": False, "irreversible": False}]}
    p = _planner(payload).plan("standup", now=NOW).actions[0].parameters
    assert p["recurrence"] == ["RRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"]
    assert p["repeats"] == "every weekday"


# ---- orchestrator fallback ----

@pytest.fixture()
def agent_with(trained_models_dir, tmp_path, monkeypatch):
    from config import settings
    from src.integrations.factory import reset_cache
    from src.policy.engine import PolicyEngine

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "integration_mode", "mock")
    reset_cache()
    engine = PolicyEngine(model_name="decision_tree", models_dir=trained_models_dir, confidence_threshold=0.0)
    return lambda planner: CrossAppAgent(policy_engine=engine, llm_planner=planner)


def test_agent_uses_gemini_when_available(agent_with):
    agent = agent_with(_planner(DEMO_PAYLOAD))
    traces = agent.process("demo")
    assert agent.last_plan_info.planner == "gemini"
    assert agent.last_plan_info.model == "gemini-test"
    assert len(traces) == 3


def test_agent_falls_back_to_keywords_when_gemini_fails(agent_with):
    agent = agent_with(_planner(error=RuntimeError("429 quota exceeded")))
    traces = agent.process("remind me to call the bank tomorrow")
    assert agent.last_plan_info.planner == "keyword"
    assert "quota" in agent.last_plan_info.fallback_reason
    assert traces[0].action.application == "tasks"


def test_agent_falls_back_when_gemini_returns_nothing_usable(agent_with):
    payload = {"actions": [{"source_text": "x", "application": "email", "action_type": "nonsense",
                            "external": False, "underspecified": False, "irreversible": False}]}
    agent = agent_with(_planner(payload))
    traces = agent.process("book a call with Alex on friday at 2pm")
    assert agent.last_plan_info.planner == "keyword"
    assert traces[0].action.action_type == "create_event"


class FlakyClient(FakeClient):
    """First model is overloaded; the backup answers."""

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model})
        if model == "primary":
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return SimpleNamespace(text=json.dumps(self.payload))


def test_overloaded_model_switches_to_backup_model():
    planner = GeminiPlanner(api_key="x", model="primary", fallback_models=["backup"],
                            client=FlakyClient(DEMO_PAYLOAD))
    result = planner.plan("demo", now=NOW)
    assert [c["model"] for c in planner.client.calls] == ["primary", "backup"]
    assert result.model == "backup" and len(result.actions) == 3


def test_non_retryable_error_does_not_try_other_models():
    client = FakeClient(error=RuntimeError("400 API key not valid"))
    planner = GeminiPlanner(api_key="x", model="primary", fallback_models=["backup"], client=client)
    with pytest.raises(RuntimeError, match="API key not valid"):
        planner.plan("demo", now=NOW)
    assert len(client.calls) == 1
