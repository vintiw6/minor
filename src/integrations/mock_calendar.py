"""Mock calendar integration — no credentials needed, always available."""
from __future__ import annotations

from src.agent.action import AgentAction
from src.integrations.base import BaseCalendarIntegration, ExecutionResult
from src.integrations.mock_store import MockStore


class MockCalendarIntegration(BaseCalendarIntegration):
    mode = "mock"

    def __init__(self):
        self.store = MockStore("calendar_mock")

    def execute(self, action: AgentAction) -> ExecutionResult:
        params = action.parameters
        record = {
            "action_id": action.action_id,
            "action_type": action.action_type,
            "title": params.get("title"),
            "time": params.get("time"),
            "attendees": params.get("attendees", []),
            "description": action.description,
        }
        self.store.append(record)

        verb = {
            "create_event": "Created event",
            "modify_event": "Modified event",
            "cancel_event": "Cancelled event",
            "move_event": "Moved event",
            "add_attendee": "Added attendee to",
            "remove_attendee": "Removed attendee from",
            "change_event_title": "Renamed event",
            "change_event_time": "Rescheduled event",
            "add_reminder": "Added reminder to",
        }.get(action.action_type, "Updated event")

        message = f"[MOCK CALENDAR] {verb} — {action.description}"
        if params.get("all_matching"):
            day = params.get("on_date") or "(no day given)"
            kind = f" {params['title']}" if params.get("title") else ""
            message = f"[MOCK CALENDAR] Cancelled all{kind} events on {day} — {action.description}"
        return ExecutionResult(
            success=True,
            action_id=action.action_id,
            application="calendar",
            action_type=action.action_type,
            message=message,
            mode=self.mode,
            details=record,
        )
