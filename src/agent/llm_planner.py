"""Gemini-based action planner — reads what the user means, nothing more.

Same contract as the keyword planner (`plan(request) -> list[AgentAction]`),
so nothing downstream changes. Division of labour is deliberate:

    Gemini            understands the request: which app, which action,
                      recipients, times, titles, a draft email body, and
                      whether the request is external / under-specified /
                      irreversible (the same flags the keyword planner sets).
    Learned policy    still decides AUTO_EXECUTE / NOTIFY / ASK_FIRST from the
                      four features. The LLM never decides how much autonomy
                      an action gets — that is the project's research model.

Gemini must answer in a fixed JSON schema whose `action_type` is restricted
to the action catalog (src/data/actions.py). Anything that still fails
validation is dropped; if nothing valid comes back, or the API call fails,
the orchestrator falls back to the keyword planner.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache

from src.agent.action import AgentAction
from src.agent.timeparse import describe_datetime, describe_rrule

_TYPE_HELP = {
    "email": {
        "send_email_internal": "send a new email to colleagues/friends (inside the user's circle)",
        "send_email_external": "send a new email to someone outside the organisation (client, vendor, candidate, ...)",
        "draft_email": "write/compose an email but do NOT send it",
        "reply_email": "reply to an existing email",
        "forward_email": "forward an existing email to someone",
        "archive_email": "archive emails", "delete_email": "delete emails",
        "mark_as_read": "mark emails as read", "add_label": "label/tag/file emails",
        "unsubscribe": "unsubscribe from a mailing list or newsletter",
    },
    "calendar": {
        "create_event": "create a new meeting/call/event/time block",
        "change_event_time": "reschedule/postpone/move an existing event",
        "move_event": "move an existing event (same as change_event_time)",
        "cancel_event": "cancel/call off an existing event", "delete_event": "delete an event",
        "add_attendee": "invite someone to an existing event",
        "remove_attendee": "remove someone from an existing event",
        "change_event_title": "rename an existing event",
        "add_reminder": "add a reminder/alert to an existing event",
        "modify_event": "other change to an existing event",
    },
    "tasks": {
        "create_task": "add a to-do/task/note/reminder for the user (\"remind me to ...\", \"I need to ...\")",
        "complete_task": "mark a task as done", "delete_task": "delete/remove a task",
        "change_due_date": "change a task's deadline", "change_priority": "change a task's priority",
        "assign_task": "assign a task to someone", "change_status": "set a task to in progress / to do",
        "edit_description": "change a task's notes/description", "move_task": "move a task to another list",
    },
}


@lru_cache(maxsize=1)
def catalog_types() -> dict[str, set[str]]:
    """App -> action types the policy model has examples of (single source of truth)."""
    from src.data.actions import get_actions

    out: dict[str, set[str]] = {}
    for a in get_actions():
        out.setdefault(a.application.value, set()).add(a.action_type)
    return out


def _schema() -> dict:
    all_types = sorted({t for types in catalog_types().values() for t in types})
    s = {"type": "string"}
    s_list = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_text": {**s, "description": "The exact words of the request this action comes from."},
                        "application": {"type": "string", "enum": sorted(catalog_types())},
                        "action_type": {"type": "string", "enum": all_types},
                        "recipients": {**s_list, "description": "Email recipients: names or addresses exactly as given."},
                        "subject": s,
                        "body": {**s, "description": "A short, ready-to-send email body in the user's voice."},
                        "target": {**s, "description": "Which existing emails/events/tasks this acts on."},
                        "from_sender": s,
                        "label": s,
                        "title": {**s, "description": "Event or task title (for changes: the existing item's title). "
                                                         "Leave empty when acting on all items of a day."},
                        "on_date": {**s, "description": "For changes to EXISTING events: the day they are on, YYYY-MM-DD."},
                        "all_matching": {"type": "boolean", "description": "True when the user means every matching "
                                         "existing item, e.g. 'all meetings on Nov 4', 'clear my calendar tomorrow'."},
                        "new_title": s,
                        "attendees": s_list,
                        "start": {**s, "description": "Local start date-time, ISO 8601 without zone, e.g. 2026-11-04T15:00:00."},
                        "has_time": {"type": "boolean", "description": "True only if the user gave a time of day."},
                        "duration_minutes": {"type": "integer"},
                        "recurrence_rrule": {**s, "description": "RFC 5545 RRULE if the event repeats, e.g. RRULE:FREQ=WEEKLY;BYDAY=MO"},
                        "minutes_before": {"type": "integer"},
                        "due_date": {**s, "description": "Task due date, YYYY-MM-DD."},
                        "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                        "assignee": s,
                        "notes": s,
                        "status": s,
                        "external": {"type": "boolean"},
                        "underspecified": {"type": "boolean"},
                        "irreversible": {"type": "boolean"},
                    },
                    "required": ["source_text", "application", "action_type", "external", "underspecified", "irreversible"],
                },
            },
            "not_understood": {**s, "description": "Anything in the request these apps can't do, in one sentence."},
        },
        "required": ["actions"],
    }


def _system_prompt(now: datetime, timezone: str) -> str:
    lines = [
        "You turn a user's request to a personal assistant agent into a list of concrete actions",
        "in three apps: Gmail (application 'email'), Google Calendar ('calendar') and Google Tasks ('tasks').",
        f"Now is {now:%A %d %B %Y, %H:%M} ({timezone}). Resolve relative dates ('tomorrow', 'next Friday',",
        "'in 2 hours', 'EOD' = 17:00) against this. Never invent a year, time or date the user didn't imply.",
        "",
        "Allowed action types (application -> action_type: meaning):",
    ]
    for app, types in _TYPE_HELP.items():
        for t, meaning in types.items():
            if t in catalog_types().get(app, set()):
                lines.append(f"  {app} -> {t}: {meaning}")
    lines += [
        "",
        "Rules:",
        "- One action per distinct step, in the order the user wants them done. Only include steps the user asked for.",
        "- 'remind me to X' / 'I need to X' / 'don't forget X' / 'add X to my list' are tasks.create_task, not calendar events.",
        "  'remind <someone else> about X' is an email to that person.",
        "- Resolve pronouns (them/her/him/everyone) to the attendees of an earlier step in the same request.",
        "- Keep names exactly as written; never invent email addresses.",
        "- For emails write a concise subject and a short, polite body (2-4 sentences) conveying what the user wants said.",
        "  If an earlier step created an event and the email is about it, include its title, date/time and attendees.",
        "- For new events: give a short natural title ('Call with Alex', 'Design review'); default duration 30 minutes",
        "  (60 for lunch/dinner) unless stated. has_time=false if no time of day was given.",
        "- For changes to existing items, 'title' is how the existing event/task is called, e.g. 'standup'.",
        "  If the user names the day of an existing event, put it in on_date (not start; start is a NEW time).",
        "- 'remove/delete/cancel/clear ALL meetings/events on <day>' is ONE calendar cancel_event with",
        "  all_matching=true and on_date=<day>; title only if they named a kind ('all standups') else empty.",
        "  'Remove <person> from <meeting>' is remove_attendee.",
        "- external = true when someone outside the user's organisation is involved (client, customer, vendor,",
        "  candidate, investor, press, ...) or an unknown external address.",
        "- underspecified = true when information needed to do it well is missing or vague (no recipient,",
        "  no topic, no time for a meeting, 'sometime', 'soon').",
        "- irreversible = true only for permanent deletion or similar can't-undo requests.",
        "- If nothing in the request maps to these apps, return an empty actions list and explain in not_understood.",
    ]
    return "\n".join(lines)


@dataclass
class GeminiPlanResult:
    actions: list[AgentAction]
    not_understood: str | None = None
    dropped: list[str] = field(default_factory=list)
    model: str | None = None  # the model that actually answered (may be a backup)


# Errors worth retrying on another model: overloaded, timed out, rate-limited,
# or the model isn't offered to this key.
_RETRY_ON = ("503", "504", "429", "404", "500", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED",
             "NOT_FOUND", "INTERNAL")


def _clean_str(value) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _to_action(item: dict, today: date) -> AgentAction:
    app = item.get("application")
    action_type = item.get("action_type")
    allowed = catalog_types().get(app or "", set())
    if action_type not in allowed:
        raise ValueError(f"'{app}/{action_type}' is not a known action")

    risk = {
        "external": bool(item.get("external")),
        "underspecified": bool(item.get("underspecified")),
        "irreversible_hint": bool(item.get("irreversible")),
    }
    description = _clean_str(item.get("source_text")) or f"{app} {action_type}"
    params: dict = {}

    if app == "email":
        recipients = [r.strip() for r in item.get("recipients") or [] if r and r.strip()]
        if action_type == "send_email_internal" and risk["external"]:
            action_type = "send_email_external"
        if action_type in ("send_email_internal", "send_email_external", "draft_email", "reply_email", "forward_email"):
            params = {"to": recipients, "recipients": recipients, "subject": _clean_str(item.get("subject")),
                      "body": _clean_str(item.get("body")), "is_draft": action_type == "draft_email"}
            if not recipients or not params["subject"]:
                risk["underspecified"] = True
        else:
            params = {"target": _clean_str(item.get("target")) or description,
                      "from": _clean_str(item.get("from_sender")), "label": _clean_str(item.get("label"))}

    elif app == "calendar":
        start = None
        if _clean_str(item.get("start")):
            try:
                start = datetime.fromisoformat(item["start"].replace("Z", "")).replace(tzinfo=None)
            except ValueError:
                start = None
        has_time = bool(item.get("has_time")) and start is not None
        rrule = _clean_str(item.get("recurrence_rrule"))
        if rrule and not rrule.upper().startswith("RRULE:"):
            rrule = "RRULE:" + rrule
        repeats = describe_rrule(rrule)
        params = {
            "title": _clean_str(item.get("title")) or _clean_str(item.get("target")) or "Event",
            "attendees": [a.strip() for a in item.get("attendees") or [] if a and a.strip()],
            "start": start.isoformat() if start else None,
            "time": describe_datetime(start, has_time, repeats) if start else None,
            "duration_minutes": int(item.get("duration_minutes") or 30),
        }
        if rrule and action_type == "create_event":
            params["recurrence"] = [rrule]
            params["repeats"] = repeats
        if item.get("new_title"):
            params["new_title"] = _clean_str(item["new_title"])
        if action_type == "add_reminder":
            params["minutes_before"] = int(item.get("minutes_before") or 10)
        on_date = _clean_str(item.get("on_date"))
        if on_date:
            try:
                params["on_date"] = date.fromisoformat(on_date[:10]).isoformat()
            except ValueError:
                pass
        if item.get("all_matching") and action_type in ("cancel_event", "delete_event"):
            params["all_matching"] = True
            params["bulk"] = True
            if not _clean_str(item.get("title")):
                params["title"] = None
            if not params.get("on_date") and start:
                params["on_date"] = start.date().isoformat()
            if not params.get("on_date"):
                risk["underspecified"] = True
        if action_type in ("create_event", "change_event_time", "move_event") and not start:
            risk["underspecified"] = True

    else:  # tasks
        due = _clean_str(item.get("due_date"))
        if due:
            try:
                due = date.fromisoformat(due[:10]).isoformat()
            except ValueError:
                due = None
        params = {"title": _clean_str(item.get("title")) or _clean_str(item.get("target")) or description,
                  "due_date": due}
        for key in ("notes", "priority", "assignee", "status"):
            if _clean_str(item.get(key)):
                params[key] = _clean_str(item[key])
        if action_type == "change_due_date" and not due:
            risk["underspecified"] = True

    params.update(risk)
    return AgentAction(application=app, action_type=action_type, description=description, parameters=params)


class GeminiPlanner:
    """Calls Gemini with a JSON schema and converts the answer to AgentActions."""

    def __init__(self, api_key: str, model: str, timezone: str = "UTC", client=None,
                 fallback_models: list[str] | None = None):
        self.model = model
        self.models = [model] + [m for m in (fallback_models or []) if m and m != model]
        self.timezone = timezone
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))
        self.client = client

    def plan(self, request: str, now: datetime | None = None) -> GeminiPlanResult:
        from google.genai import types

        now = now or datetime.now()
        config = types.GenerateContentConfig(
            system_instruction=_system_prompt(now, self.timezone),
            response_mime_type="application/json",
            response_json_schema=_schema(),
            temperature=0,
        )
        response, used, errors = None, None, []
        for model in self.models:
            try:
                response = self.client.models.generate_content(model=model, contents=request, config=config)
                used = model
                break
            except Exception as e:
                errors.append(f"{model}: {str(e)[:160]}")
                if not any(code in str(e) for code in _RETRY_ON):
                    break  # e.g. invalid key — another model won't help
        if response is None:
            raise RuntimeError("; ".join(errors))
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response")
        data = json.loads(text)

        actions, dropped = [], []
        for item in data.get("actions") or []:
            try:
                actions.append(_to_action(item, now.date()))
            except (ValueError, TypeError, KeyError) as e:
                dropped.append(f"{item.get('source_text') or item}: {e}")
        return GeminiPlanResult(actions=actions, not_understood=_clean_str(data.get("not_understood")),
                                dropped=dropped, model=used)
