import pytest

from src.agent.orchestrator import CrossAppAgent
from src.agent.planner import plan
from src.policy.engine import PolicyEngine


def test_planner_splits_demo_request_into_three_actions():
    request = (
        "Create a task to prepare the presentation, "
        "schedule a meeting with the team, "
        "and send them an email with the meeting details."
    )
    actions = plan(request)
    assert [a.application for a in actions] == ["tasks", "calendar", "email"]


def test_planner_handles_external_email_keyword():
    actions = plan("Send an email to the client confirming the contract change.")
    assert len(actions) == 1
    assert actions[0].application == "email"
    assert actions[0].parameters["external"] is True


@pytest.mark.parametrize("request_text, recipients, subject", [
    ("send an email to aditya about the budget", ["Aditya"], "The budget"),
    ("email Bob about the budget review", ["Bob"], "The budget review"),
    ("send Priya an email saying the report is ready", ["Priya"], "The report is ready"),
    ("mail rahul@example.com regarding the invoice", ["rahul@example.com"], "The invoice"),
    ("Send an email to the client confirming the contract change.", ["the client"], "Confirming the contract change"),
])
def test_planner_extracts_email_recipient_and_subject(request_text, recipients, subject):
    action = plan(request_text)[0]
    assert action.parameters["to"] == recipients
    assert action.parameters["subject"] == subject
    assert action.parameters["underspecified"] is False


def test_planner_treats_compose_verbs_as_draft_and_strips_relation_words():
    action = plan("create a mail to notify my friend aditya")[0]
    assert action.action_type == "draft_email"
    assert action.parameters["to"] == ["Aditya"]
    # No topic given -> the agent would have to guess the content.
    assert action.parameters["underspecified"] is True


def test_planner_flags_email_without_recipient_as_underspecified():
    action = plan("send them an email")[0]
    assert action.parameters["to"] == []
    assert action.parameters["underspecified"] is True


def test_planner_resolves_pronoun_to_earlier_meeting_attendees():
    actions = plan("schedule a meeting with Alice at 3pm, and send them an email with the agenda")
    assert actions[1].parameters["to"] == ["Alice"]
    assert actions[1].parameters["subject"] == "The agenda"


@pytest.fixture()
def isolated_agent(tmp_path, monkeypatch, trained_models_dir):
    from config import settings

    from src.integrations.factory import reset_cache

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "integration_mode", "mock")  # never touch a real Google account in tests
    monkeypatch.setattr(settings, "planner", "keyword")  # never call Gemini in tests
    reset_cache()
    engine = PolicyEngine(model_name="decision_tree", models_dir=trained_models_dir, confidence_threshold=0.0)
    return CrossAppAgent(policy_engine=engine)


def test_agent_processes_multi_action_request(isolated_agent):
    request = "Create a task to prepare the presentation."
    traces = isolated_agent.process(request)
    assert len(traces) == 1
    trace = traces[0]
    assert trace.status in ("executed", "executed_notified", "pending_confirmation")
    assert trace.decision.policy in ("AUTO_EXECUTE", "NOTIFY", "ASK_FIRST")


def test_agent_confirm_executes_pending_action(isolated_agent, monkeypatch):
    # Force ASK_FIRST by cranking the confidence threshold impossibly high.
    isolated_agent.policy_engine.confidence_threshold = 1.01
    traces = isolated_agent.process("Create a task to prepare the presentation.")
    trace = traces[0]
    assert trace.status == "pending_confirmation"
    assert trace.execution is None

    confirmed = isolated_agent.confirm(trace)
    assert confirmed.status == "executed_after_confirmation"
    assert confirmed.execution.success is True


# ---- broader everyday phrasing (keyword planner) ----

@pytest.mark.parametrize("request_text, app, action_type", [
    ("let the team know the launch is delayed", "email", "send_email_internal"),
    ("tell my manager I'll be late tomorrow", "email", "send_email_internal"),
    ("shoot Priya a quick note about the budget", "email", "send_email_internal"),
    ("follow up with the client about the invoice", "email", "send_email_external"),
    ("reply to Bob saying I'm in", "email", "reply_email"),
    ("forward the invoice to accounts@example.com", "email", "forward_email"),
    ("archive the newsletter emails", "email", "archive_email"),
    ("unsubscribe from the marketing emails", "email", "unsubscribe"),
    ("mark all emails from HR as read", "email", "mark_as_read"),
    ("remind Bob about the deadline", "email", "send_email_internal"),
    ("book a call with Alex on Friday at 2pm", "calendar", "create_event"),
    ("arrange lunch with Meera tomorrow at 1pm", "calendar", "create_event"),
    ("block 2 hours tomorrow morning for deep work", "calendar", "create_event"),
    ("push the design review to Thursday", "calendar", "change_event_time"),
    ("call off the sync with marketing", "calendar", "cancel_event"),
    ("invite bob@example.com to the planning meeting", "calendar", "add_attendee"),
    ("remove Bob from the standup", "calendar", "remove_attendee"),
    ("rename the standup to daily sync", "calendar", "change_event_title"),
    ("add a reminder 15 minutes before the standup", "calendar", "add_reminder"),
    ("remind me to call the bank tomorrow", "tasks", "create_task"),
    ("don't forget to buy groceries", "tasks", "create_task"),
    ("I need to finish the report by Friday", "tasks", "create_task"),
    ("add pay rent to my list", "tasks", "create_task"),
    ("tick off buy groceries", "tasks", "complete_task"),
    ("push the deadline for the report to Monday", "tasks", "change_due_date"),
    ("make prepare slides high priority", "tasks", "change_priority"),
    ("assign the slides task to Neha", "tasks", "assign_task"),
])
def test_planner_understands_everyday_phrasing(request_text, app, action_type):
    actions = plan(request_text)
    assert len(actions) == 1
    assert (actions[0].application, actions[0].action_type) == (app, action_type)


def test_planner_keeps_name_lists_together_but_splits_on_new_verbs():
    actions = plan("email Alice and Mark about the offsite")
    assert len(actions) == 1 and actions[0].parameters["to"] == ["Alice", "Mark"]

    actions = plan("remind me to prepare the deck; also book a call with the client on friday")
    assert [a.application for a in actions] == ["tasks", "calendar"]


def test_planner_strips_polite_lead_ins():
    actions = plan("Could you please schedule a meeting with Alice tomorrow at 11am about the roadmap")
    assert actions[0].action_type == "create_event"
    assert actions[0].parameters["title"] == "Roadmap"
    assert actions[0].parameters["attendees"] == ["Alice"]


def test_planner_repeating_event_and_rename_keep_their_words():
    standup = plan("add a standup at 10am every weekday")[0].parameters
    assert standup["recurrence"] == ["RRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"]
    assert plan("rename the standup to daily sync")[0].parameters["new_title"] == "Daily sync"
