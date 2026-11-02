"""Google integrations and the date/task parsing that feeds them.

The Google API client is replaced with a MagicMock, so these tests check the
requests we'd send (and how results are reported) without any network
access or Google account.
"""
import base64
from datetime import date, datetime, time
from unittest.mock import MagicMock

from src.agent.action import AgentAction
from src.agent.planner import plan
from src.agent.timeparse import parse_when
from src.integrations.gmail_drafts import GmailDraftIntegration
from src.integrations.google_calendar import GoogleCalendarIntegration
from src.integrations.google_tasks import GoogleTasksIntegration

NOW = datetime(2026, 11, 2, 12, 0)  # a Monday


# ---- date/time parsing ----

def test_parse_when_tomorrow_at_3pm():
    when = parse_when("schedule a meeting tomorrow at 3pm", NOW)
    assert when.day == date(2026, 11, 3)
    assert when.at == time(15, 0)


def test_parse_when_weekday_and_duration():
    when = parse_when("on friday at 11:30 am for 1 hour", NOW)
    assert when.day == date(2026, 11, 6)
    assert when.at == time(11, 30)
    assert when.duration_minutes == 60


def test_parse_when_time_only_already_passed_rolls_to_tomorrow():
    assert parse_when("at 9am", NOW).start(NOW) == datetime(2026, 11, 3, 9, 0)


def test_parse_when_nothing_found():
    assert not parse_when("send them an email", NOW).found


# ---- planner: tasks ----

def test_planner_creates_task_with_due_date_from_note_phrasing():
    action = plan("add a note to buy milk by friday")[0]
    assert action.application == "tasks"
    assert action.action_type == "create_task"
    assert action.parameters["title"] == "Buy milk"
    assert action.parameters["due_date"] is not None


def test_planner_completes_named_task():
    action = plan("mark the task prepare the presentation as done")[0]
    assert action.action_type == "complete_task"
    assert action.parameters["title"] == "Prepare the presentation"


def test_planner_note_in_an_email_is_still_an_email():
    assert plan("send Bob a note about lunch")[0].application == "email"


def test_planner_email_carries_meeting_details_from_earlier_event():
    actions = plan("schedule a meeting with the team tomorrow at 3pm, and send them an email with the meeting details")
    body = actions[1].parameters["body"]
    assert "Meeting with the team" in body and "3:00 PM" in body


# ---- Google Tasks ----

def _tasks_integration():
    integration = GoogleTasksIntegration.__new__(GoogleTasksIntegration)
    integration.service = MagicMock()
    integration.tasklist = "@default"
    return integration


def test_google_tasks_create_sends_title_and_due_date():
    integration = _tasks_integration()
    integration.service.tasks.return_value.insert.return_value.execute.return_value = {
        "id": "t1", "title": "Buy milk", "due": "2026-11-06T00:00:00.000Z", "status": "needsAction",
        "webViewLink": "https://tasks.google.com/task/t1",
    }
    action = AgentAction(application="tasks", action_type="create_task", description="add a note to buy milk",
                         parameters={"title": "Buy milk", "due_date": "2026-11-06"})
    result = integration.execute(action)

    body = integration.service.tasks.return_value.insert.call_args.kwargs["body"]
    assert body["title"] == "Buy milk"
    assert body["due"] == "2026-11-06T00:00:00.000Z"
    assert result.success and result.mode == "real"
    assert result.details["link"] == "https://tasks.google.com/task/t1"


def test_google_tasks_complete_reports_missing_task():
    integration = _tasks_integration()
    integration.service.tasks.return_value.list.return_value.execute.return_value = {"items": []}
    action = AgentAction(application="tasks", action_type="complete_task", description="mark x done",
                         parameters={"title": "Nonexistent"})
    result = integration.execute(action)
    assert result.success is False
    assert "No task matching" in result.message


def test_google_tasks_api_error_is_reported_not_raised():
    integration = _tasks_integration()
    integration.service.tasks.return_value.insert.return_value.execute.side_effect = RuntimeError("quota")
    action = AgentAction(application="tasks", action_type="create_task", description="x", parameters={"title": "x"})
    result = integration.execute(action)
    assert result.success is False and "quota" in result.message


# ---- Google Calendar ----

def _calendar_integration():
    integration = GoogleCalendarIntegration.__new__(GoogleCalendarIntegration)
    integration.service = MagicMock()
    integration.calendar_id = "primary"
    integration._timezone = "Asia/Kolkata"
    integration._default_timezone = "Asia/Kolkata"
    return integration


def test_google_calendar_create_never_emails_guests_and_only_invites_addresses():
    integration = _calendar_integration()
    integration.service.events.return_value.insert.return_value.execute.return_value = {
        "id": "e1", "summary": "Budget", "htmlLink": "https://calendar.google.com/e1",
        "start": {"dateTime": "2026-11-06T11:00:00+05:30"},
    }
    action = AgentAction(application="calendar", action_type="create_event", description="meet",
                         parameters={"title": "Budget", "attendees": ["rahul@example.com", "the team"],
                                     "start": "2026-11-06T11:00:00", "duration_minutes": 60})
    result = integration.execute(action)

    kwargs = integration.service.events.return_value.insert.call_args.kwargs
    assert kwargs["sendUpdates"] == "none"
    assert kwargs["body"]["attendees"] == [{"email": "rahul@example.com"}]
    assert "the team" in kwargs["body"]["description"]
    assert kwargs["body"]["end"]["dateTime"] == "2026-11-06T12:00:00"
    assert result.success and result.details["link"] == "https://calendar.google.com/e1"


def test_google_calendar_create_without_time_says_it_guessed():
    integration = _calendar_integration()
    integration.service.events.return_value.insert.return_value.execute.return_value = {"id": "e2", "summary": "Meeting"}
    action = AgentAction(application="calendar", action_type="create_event", description="meet",
                         parameters={"title": "Meeting", "attendees": []})
    result = integration.execute(action)
    assert result.details["time_guessed"] is True
    assert "tomorrow at 10:00" in result.message


# ---- Gmail ----

def test_gmail_send_becomes_a_draft_with_only_real_addresses():
    integration = GmailDraftIntegration.__new__(GmailDraftIntegration)
    integration.service = MagicMock()
    drafts = integration.service.users.return_value.drafts.return_value
    drafts.create.return_value.execute.return_value = {"id": "d1", "message": {"id": "m1"}}

    action = AgentAction(application="email", action_type="send_email_internal", description="email them",
                         parameters={"to": ["bob@example.com", "Aditya"], "subject": "Hi", "body": "Hello"})
    result = integration.execute(action)

    raw = drafts.create.call_args.kwargs["body"]["message"]["raw"]
    mime = base64.urlsafe_b64decode(raw).decode()
    assert "To: bob@example.com" in mime and "Aditya" not in mime
    drafts.send.assert_not_called()
    assert result.success and result.details["draft_only"] is True
    assert result.details["missing_addresses"] == ["Aditya"]
    assert "sending is turned off" in result.message


def test_google_calendar_repeating_event_and_invite_existing_event():
    integration = _calendar_integration()
    events = integration.service.events.return_value
    events.insert.return_value.execute.return_value = {"id": "e3", "summary": "Standup"}
    create = AgentAction(application="calendar", action_type="create_event", description="standup",
                         parameters={"title": "Standup", "start": "2026-11-04T10:00:00",
                                     "recurrence": ["RRULE:FREQ=DAILY"]})
    integration.execute(create)
    assert events.insert.call_args.kwargs["body"]["recurrence"] == ["RRULE:FREQ=DAILY"]

    events.list.return_value.execute.return_value = {"items": [
        {"id": "e3", "summary": "Standup", "attendees": [{"email": "a@example.com"}]}]}
    events.patch.return_value.execute.return_value = {"id": "e3", "summary": "Standup"}
    invite = AgentAction(application="calendar", action_type="add_attendee", description="invite",
                         parameters={"title": "standup", "attendees": ["bob@example.com", "Neha"]})
    result = integration.execute(invite)
    kwargs = events.patch.call_args.kwargs
    assert kwargs["body"]["attendees"] == [{"email": "a@example.com"}, {"email": "bob@example.com"}]
    assert kwargs["sendUpdates"] == "none"
    assert result.success


def test_google_calendar_cancels_every_event_on_a_day():
    integration = _calendar_integration()
    events = integration.service.events.return_value
    events.list.return_value.execute.return_value = {"items": [
        {"id": "a", "summary": "Standup"}, {"id": "b", "summary": "Design review"}, {"id": "c", "summary": "1:1"}]}
    action = AgentAction(application="calendar", action_type="cancel_event", description="remove all meetings from nov 4th",
                         parameters={"title": None, "all_matching": True, "on_date": "2026-11-04"})

    assert [i["title"] for i in integration.preview(action)] == ["Standup", "Design review", "1:1"]
    result = integration.execute(action)

    list_kwargs = events.list.call_args.kwargs
    assert list_kwargs["timeMin"].startswith("2026-11-04T00:00:00") and list_kwargs["timeMax"].startswith("2026-11-05")
    assert "q" not in list_kwargs
    assert [c.kwargs["eventId"] for c in events.delete.call_args_list] == ["a", "b", "c"]
    assert all(c.kwargs["sendUpdates"] == "none" for c in events.delete.call_args_list)
    assert result.success and result.details["cancelled"] == ["Standup", "Design review", "1:1"]


def test_google_calendar_refuses_to_clear_without_a_day():
    integration = _calendar_integration()
    action = AgentAction(application="calendar", action_type="cancel_event", description="cancel all meetings",
                         parameters={"all_matching": True})
    result = integration.execute(action)
    assert result.success is False and "Say which day" in result.message
    integration.service.events.return_value.delete.assert_not_called()


def test_planner_reads_bulk_cancel_and_keeps_remove_person_separate():
    a = plan("remove all meetings from nov 4th")[0]
    assert (a.action_type, a.parameters["all_matching"], a.parameters["title"]) == ("cancel_event", True, None)
    assert a.parameters["on_date"].endswith("-11-04")
    assert plan("cancel all standups on friday")[0].parameters["title"] == "standup"
    assert plan("remove Bob from the standup")[0].action_type == "remove_attendee"
