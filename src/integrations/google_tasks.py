"""Real Google Tasks integration (replaces the old Notion integration).

Only instantiated by the integration factory when INTEGRATION_MODE=real and
the user has signed in with `python run.py google-auth`.

Google Tasks has no priority or assignee fields, so `change_priority` and
`assign_task` are recorded as a line in the task's notes instead — the
change is still visible in the Tasks app, just not as a structured field.
"""
from __future__ import annotations

from src.agent.action import AgentAction
from src.integrations.base import BaseTaskIntegration, ExecutionResult
from src.integrations.google_auth import build_service

TASKS_WEB_URL = "https://tasks.google.com/"


class GoogleTasksIntegration(BaseTaskIntegration):
    mode = "real"

    def __init__(self):
        from config import settings

        self.service = build_service("tasks", "v1")
        self.tasklist = settings.google_tasklist_id

    # ---- helpers ----
    def _result(self, action: AgentAction, success: bool, message: str, task: dict | None = None,
                **details) -> ExecutionResult:
        if task:
            details.update({
                "task_id": task.get("id"),
                "title": task.get("title"),
                "notes": task.get("notes"),
                "due_date": (task.get("due") or "")[:10] or None,
                "status": "Done" if task.get("status") == "completed" else "To do",
                "link": task.get("webViewLink") or TASKS_WEB_URL,
            })
        return ExecutionResult(
            success=success, action_id=action.action_id, application="tasks",
            action_type=action.action_type, message=f"[GOOGLE TASKS] {message}",
            mode=self.mode, details=details,
        )

    def _find(self, title: str) -> dict | None:
        items = self.service.tasks().list(
            tasklist=self.tasklist, showCompleted=True, showHidden=True, maxResults=100,
        ).execute().get("items", [])
        wanted = (title or "").strip().lower()
        exact = [t for t in items if t.get("title", "").strip().lower() == wanted]
        if exact:
            return exact[0]
        partial = [t for t in items if wanted and wanted in t.get("title", "").lower()]
        return partial[0] if partial else None

    @staticmethod
    def _due(date_str: str | None) -> str | None:
        # The Tasks API stores due *dates* only; the time part is ignored.
        return f"{date_str}T00:00:00.000Z" if date_str else None

    def _append_note(self, task: dict, line: str) -> dict:
        notes = (task.get("notes") or "").rstrip()
        body = {"notes": f"{notes}\n{line}".strip()}
        return self.service.tasks().patch(tasklist=self.tasklist, task=task["id"], body=body).execute()

    # ---- execute ----
    def execute(self, action: AgentAction) -> ExecutionResult:
        p = action.parameters
        title = p.get("title") or "Untitled task"
        try:
            if action.action_type == "create_task":
                body = {"title": title, "notes": p.get("notes") or f"Created by the cross-app agent from: “{action.description}”"}
                if p.get("due_date"):
                    body["due"] = self._due(p["due_date"])
                task = self.service.tasks().insert(tasklist=self.tasklist, body=body).execute()
                return self._result(action, True, f"Created task “{title}”", task)

            task = self._find(title)
            if task is None:
                return self._result(action, False, f"No task matching “{title}” was found in your Google Tasks.")

            tasks = self.service.tasks()
            if action.action_type == "delete_task":
                tasks.delete(tasklist=self.tasklist, task=task["id"]).execute()
                return self._result(action, True, f"Deleted task “{task['title']}”", task, status="Deleted")
            if action.action_type in ("complete_task", "change_status"):
                done = action.action_type == "complete_task" or str(p.get("status", "")).lower() in ("done", "completed")
                task = tasks.patch(tasklist=self.tasklist, task=task["id"],
                                   body={"status": "completed" if done else "needsAction"}).execute()
                return self._result(action, True, f"Marked “{task['title']}” as {'done' if done else 'to do'}", task)
            if action.action_type == "change_due_date":
                task = tasks.patch(tasklist=self.tasklist, task=task["id"],
                                   body={"due": self._due(p.get("due_date"))}).execute()
                return self._result(action, True, f"Set due date of “{task['title']}” to {p.get('due_date') or 'none'}", task)
            if action.action_type == "edit_description":
                task = tasks.patch(tasklist=self.tasklist, task=task["id"],
                                   body={"notes": p.get("notes") or p.get("description") or ""}).execute()
                return self._result(action, True, f"Updated notes of “{task['title']}”", task)
            if action.action_type == "change_priority":
                task = self._append_note(task, f"Priority: {p.get('priority', 'unspecified')}")
                return self._result(action, True, f"Noted priority on “{task['title']}” (Google Tasks has no priority field)", task)
            if action.action_type == "assign_task":
                task = self._append_note(task, f"Assigned to: {p.get('assignee', 'unspecified')}")
                return self._result(action, True, f"Noted assignee on “{task['title']}” (Google Tasks has no assignee field)", task)
            return self._result(action, False, f"'{action.action_type}' isn't supported by Google Tasks.")
        except Exception as e:  # Real API calls can fail for many external reasons.
            return self._result(action, False, f"API error: {e}")

    def recent(self, limit: int = 5) -> list[dict]:
        items = self.service.tasks().list(
            tasklist=self.tasklist, showCompleted=False, maxResults=limit,
        ).execute().get("items", [])
        return [{"title": t.get("title") or "(untitled)", "due": (t.get("due") or "")[:10],
                 "link": t.get("webViewLink") or TASKS_WEB_URL} for t in items]
