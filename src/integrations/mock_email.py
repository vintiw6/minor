"""Mock email integration — no credentials needed, always available."""
from __future__ import annotations

from src.agent.action import AgentAction
from src.integrations.base import BaseEmailIntegration, ExecutionResult
from src.integrations.mock_store import MockStore


class MockEmailIntegration(BaseEmailIntegration):
    mode = "mock"

    def __init__(self):
        self.store = MockStore("email_mock")

    def execute(self, action: AgentAction) -> ExecutionResult:
        params = action.parameters
        record = {
            "action_id": action.action_id,
            "action_type": action.action_type,
            "to": params.get("to") or params.get("recipients"),
            "subject": params.get("subject"),
            "body": params.get("body"),
            "description": action.description,
        }
        self.store.append(record)

        verb = {
            "send_email_external": "Sent",
            "send_email_internal": "Sent",
            "reply_email": "Replied to",
            "forward_email": "Forwarded",
            "draft_email": "Drafted",
            "archive_email": "Archived",
            "delete_email": "Deleted",
            "add_label": "Labeled",
            "unsubscribe": "Unsubscribed from",
            "mark_as_read": "Marked as read:",
        }.get(action.action_type, "Processed")

        message = f"[MOCK EMAIL] {verb} — {action.description}"
        return ExecutionResult(
            success=True,
            action_id=action.action_id,
            application="email",
            action_type=action.action_type,
            message=message,
            mode=self.mode,
            details=record,
        )
