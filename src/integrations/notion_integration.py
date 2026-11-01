"""Real Notion API integration (Section 23).

Requires NOTION_API_KEY and NOTION_DATABASE_ID (see .env.example and
docs/NOTION_SETUP.md). Only instantiated by the integration factory when
INTEGRATION_MODE=real AND both are present — the rest of the app never has
to know whether it's talking to this or the mock.

Expected database schema (property names, case-sensitive):
    Name        (title)
    Status      (status or select)   — values like "Not started"/"In progress"/"Done"
    Priority    (select)             — e.g. "Low"/"Medium"/"High"/"Critical"
    Due Date    (date)
    Assignee    (rich_text)          — kept as plain text to avoid requiring
                                        workspace-specific user IDs

If your database uses different property names, adjust PROPERTY_MAP below —
no other code needs to change.
"""
from __future__ import annotations

from src.agent.action import AgentAction
from src.integrations.base import BaseTaskIntegration, ExecutionResult

PROPERTY_MAP = {
    "title": "Name",
    "status": "Status",
    "priority": "Priority",
    "due_date": "Due Date",
    "assignee": "Assignee",
}


class NotionIntegration(BaseTaskIntegration):
    mode = "real"

    def __init__(self):
        from config import settings

        if not settings.notion_configured:
            raise RuntimeError(
                "NotionIntegration requires NOTION_API_KEY and NOTION_DATABASE_ID. "
                "See docs/NOTION_SETUP.md."
            )
        try:
            from notion_client import Client
        except ImportError as e:
            raise RuntimeError(
                "The 'notion-client' package is required for real Notion mode. "
                "Install it with: pip install notion-client"
            ) from e

        self.client = Client(auth=settings.notion_api_key)
        self.database_id = settings.notion_database_id

    def _find_page_by_title(self, title: str) -> str | None:
        results = self.client.databases.query(
            database_id=self.database_id,
            filter={"property": PROPERTY_MAP["title"], "title": {"equals": title}},
        )
        pages = results.get("results", [])
        return pages[0]["id"] if pages else None

    def execute(self, action: AgentAction) -> ExecutionResult:
        params = action.parameters
        try:
            if action.action_type == "create_task":
                properties = {
                    PROPERTY_MAP["title"]: {"title": [{"text": {"content": params.get("title", "Untitled task")}}]},
                }
                if params.get("due_date"):
                    properties[PROPERTY_MAP["due_date"]] = {"date": {"start": params["due_date"]}}
                if params.get("priority"):
                    properties[PROPERTY_MAP["priority"]] = {"select": {"name": params["priority"]}}

                page = self.client.pages.create(
                    parent={"database_id": self.database_id}, properties=properties
                )
                return ExecutionResult(
                    success=True, action_id=action.action_id, application="notion",
                    action_type=action.action_type,
                    message=f"[NOTION] Created task '{params.get('title')}'",
                    mode=self.mode, details={"page_id": page["id"]},
                )

            # All other action types operate on an existing page, matched by title.
            page_id = self._find_page_by_title(params.get("title", ""))
            if page_id is None:
                return ExecutionResult(
                    success=False, action_id=action.action_id, application="notion",
                    action_type=action.action_type,
                    message=f"[NOTION] Could not find task titled '{params.get('title')}'",
                    mode=self.mode,
                )

            if action.action_type == "delete_task":
                self.client.pages.update(page_id=page_id, archived=True)
                message = f"[NOTION] Archived (deleted) task '{params.get('title')}'"
            elif action.action_type in ("change_status", "complete_task"):
                status = params.get("status", "Done" if action.action_type == "complete_task" else "")
                self.client.pages.update(
                    page_id=page_id, properties={PROPERTY_MAP["status"]: {"select": {"name": status}}}
                )
                message = f"[NOTION] Set status of '{params.get('title')}' to '{status}'"
            elif action.action_type == "change_priority":
                self.client.pages.update(
                    page_id=page_id,
                    properties={PROPERTY_MAP["priority"]: {"select": {"name": params.get("priority")}}},
                )
                message = f"[NOTION] Set priority of '{params.get('title')}' to '{params.get('priority')}'"
            elif action.action_type == "change_due_date":
                self.client.pages.update(
                    page_id=page_id,
                    properties={PROPERTY_MAP["due_date"]: {"date": {"start": params.get("due_date")}}},
                )
                message = f"[NOTION] Set due date of '{params.get('title')}' to '{params.get('due_date')}'"
            elif action.action_type == "assign_task":
                self.client.pages.update(
                    page_id=page_id,
                    properties={PROPERTY_MAP["assignee"]: {"rich_text": [{"text": {"content": params.get("assignee", "")}}]}},
                )
                message = f"[NOTION] Assigned '{params.get('title')}' to {params.get('assignee')}"
            else:
                message = f"[NOTION] Action type '{action.action_type}' not implemented for real mode"
                return ExecutionResult(
                    success=False, action_id=action.action_id, application="notion",
                    action_type=action.action_type, message=message, mode=self.mode,
                )

            return ExecutionResult(
                success=True, action_id=action.action_id, application="notion",
                action_type=action.action_type, message=message, mode=self.mode,
                details={"page_id": page_id},
            )
        except Exception as e:  # Real API calls can fail for many external reasons.
            return ExecutionResult(
                success=False, action_id=action.action_id, application="notion",
                action_type=action.action_type,
                message=f"[NOTION] API error: {e}", mode=self.mode,
            )
