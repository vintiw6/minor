"""Mock Notion (task tracker) integration — no credentials needed."""
from __future__ import annotations

from src.agent.action import AgentAction
from src.integrations.base import BaseTaskIntegration, ExecutionResult
from src.integrations.mock_store import MockStore


class MockNotionIntegration(BaseTaskIntegration):
    mode = "mock"

    def __init__(self):
        self.store = MockStore("notion_mock")

    def execute(self, action: AgentAction) -> ExecutionResult:
        params = action.parameters
        record = {
            "action_id": action.action_id,
            "action_type": action.action_type,
            "title": params.get("title"),
            "status": params.get("status"),
            "priority": params.get("priority"),
            "due_date": params.get("due_date"),
            "assignee": params.get("assignee"),
            "description": action.description,
        }
        self.store.append(record)

        verb = {
            "create_task": "Created task",
            "complete_task": "Completed task",
            "change_status": "Changed status of task",
            "change_priority": "Changed priority of task",
            "change_due_date": "Changed due date of task",
            "delete_task": "Deleted task",
            "assign_task": "Assigned task",
            "move_task": "Moved task",
            "edit_description": "Edited description of task",
        }.get(action.action_type, "Updated task")

        message = f"[MOCK NOTION] {verb} — {action.description}"
        return ExecutionResult(
            success=True,
            action_id=action.action_id,
            application="notion",
            action_type=action.action_type,
            message=message,
            mode=self.mode,
            details=record,
        )
