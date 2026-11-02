"""Real Google Calendar integration.

Safety defaults:
  * Invitations are never emailed (`sendUpdates="none"`): guests with an
    email address are added to the event, but Google won't notify them —
    you can send the invites yourself from Calendar after reviewing.
  * Attendees given only by name ("the team", "Bob") can't be invited, so
    they're listed in the event description instead.
  * No time in the request -> the event goes in tomorrow at 10:00 and the
    result says so, rather than silently guessing.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from src.agent.action import AgentAction
from src.integrations.base import BaseCalendarIntegration, ExecutionResult
from src.integrations.google_auth import build_service

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


class GoogleCalendarIntegration(BaseCalendarIntegration):
    mode = "real"

    def __init__(self):
        from config import settings

        self.service = build_service("calendar", "v3")
        self.calendar_id = settings.google_calendar_id
        self._timezone = None
        self._default_timezone = settings.google_timezone

    @property
    def timezone(self) -> str:
        # events.list reports the calendar's own time zone; use it so "3pm"
        # means 3pm where the user's calendar lives.
        if self._timezone is None:
            try:
                resp = self.service.events().list(calendarId=self.calendar_id, maxResults=1).execute()
                self._timezone = resp.get("timeZone") or self._default_timezone
            except Exception:
                self._timezone = self._default_timezone
        return self._timezone

    def _result(self, action: AgentAction, success: bool, message: str, event: dict | None = None,
                **details) -> ExecutionResult:
        if event:
            start = event.get("start", {}).get("dateTime") or event.get("start", {}).get("date")
            details.update({
                "event_id": event.get("id"),
                "title": event.get("summary"),
                "time": _pretty(start),
                "attendees": [a.get("email") for a in event.get("attendees", [])],
                "link": event.get("htmlLink"),
            })
        return ExecutionResult(
            success=success, action_id=action.action_id, application="calendar",
            action_type=action.action_type, message=f"[GOOGLE CALENDAR] {message}",
            mode=self.mode, details=details,
        )

    def _day_bounds(self, day_iso: str) -> tuple[str, str]:
        try:
            tz = ZoneInfo(self.timezone)
        except Exception:
            tz = ZoneInfo("UTC")
        start = datetime.combine(date.fromisoformat(day_iso), time.min, tzinfo=tz)
        return start.isoformat(), (start + timedelta(days=1)).isoformat()

    def _matching(self, params: dict, limit: int = 50) -> list[dict]:
        """Existing events the action refers to: by title and/or the day they're on."""
        query = (params.get("title") or "").strip()
        kwargs = {"calendarId": self.calendar_id, "singleEvents": True, "orderBy": "startTime", "maxResults": limit}
        if params.get("on_date"):
            kwargs["timeMin"], kwargs["timeMax"] = self._day_bounds(params["on_date"])
        else:
            kwargs["timeMin"] = datetime.utcnow().isoformat() + "Z"
        if query:
            kwargs["q"] = query
        items = self.service.events().list(**kwargs).execute().get("items", [])
        # Google's text search also matches descriptions/attendees; prefer events whose title matches.
        if query:
            titled = [e for e in items if query.lower() in (e.get("summary") or "").lower()]
            items = titled or items
        return items

    def _find(self, params: dict) -> dict | None:
        items = self._matching(params, limit=5)
        return items[0] if items else None

    def preview(self, action: AgentAction) -> list[dict] | None:
        """For a bulk cancel: which events would be removed (shown before you confirm)."""
        p = action.parameters
        if action.action_type not in ("cancel_event", "delete_event") or not p.get("all_matching") or not p.get("on_date"):
            return None
        return [{"title": e.get("summary") or "(no title)",
                 "when": _pretty(e.get("start", {}).get("dateTime") or e.get("start", {}).get("date"))}
                for e in self._matching(p)]

    def _times(self, params: dict) -> tuple[dict, dict, bool]:
        guessed = not params.get("start")
        start = (datetime.fromisoformat(params["start"]) if params.get("start")
                 else (datetime.now() + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0))
        end = start + timedelta(minutes=int(params.get("duration_minutes") or 30))
        tz = self.timezone
        return ({"dateTime": start.isoformat(), "timeZone": tz},
                {"dateTime": end.isoformat(), "timeZone": tz}, guessed)

    def execute(self, action: AgentAction) -> ExecutionResult:
        p = action.parameters
        events = self.service.events()
        try:
            if action.action_type == "create_event":
                start, end, guessed = self._times(p)
                names = p.get("attendees") or []
                emails = [n for n in names if _EMAIL.fullmatch(n)]
                others = [n for n in names if n not in emails]
                description = f"Created by the cross-app agent from: “{action.description}”"
                if others:
                    description += f"\nPeople mentioned (no email address, not invited): {', '.join(others)}"
                body = {"summary": p.get("title") or "Meeting", "description": description,
                        "start": start, "end": end}
                if emails:
                    body["attendees"] = [{"email": e} for e in emails]
                if p.get("recurrence"):
                    body["recurrence"] = list(p["recurrence"])
                event = events.insert(calendarId=self.calendar_id, body=body, sendUpdates="none").execute()
                note = " (no time given, so it was placed tomorrow at 10:00)" if guessed else ""
                return self._result(action, True, f"Created “{event.get('summary')}”{note}", event,
                                    time_guessed=guessed)

            if action.action_type in ("cancel_event", "delete_event") and p.get("all_matching"):
                return self._cancel_many(action)

            event = self._find(p)
            if event is None:
                where = f" on {_pretty(p['on_date'])}" if p.get("on_date") else ""
                return self._result(action, False, f"No upcoming event matching “{p.get('title')}”{where} was found.")

            if action.action_type in ("cancel_event", "delete_event"):
                events.delete(calendarId=self.calendar_id, eventId=event["id"], sendUpdates="none").execute()
                return self._result(action, True, f"Cancelled “{event.get('summary')}”", event)
            if action.action_type in ("change_event_time", "move_event"):
                if not p.get("start"):
                    return self._result(action, False, "No new time was given, so the event wasn't moved.", event)
                start, end, _ = self._times(p)
                event = events.patch(calendarId=self.calendar_id, eventId=event["id"],
                                     body={"start": start, "end": end}, sendUpdates="none").execute()
                return self._result(action, True, f"Moved “{event.get('summary')}”", event)
            if action.action_type == "change_event_title":
                if not p.get("new_title"):
                    return self._result(action, False, "No new name was given.", event)
                old = event.get("summary")
                event = events.patch(calendarId=self.calendar_id, eventId=event["id"],
                                     body={"summary": p["new_title"]}, sendUpdates="none").execute()
                return self._result(action, True, f"Renamed “{old}” to “{event.get('summary')}”", event)
            if action.action_type == "add_reminder":
                minutes = int(p.get("minutes_before") or 10)
                event = events.patch(calendarId=self.calendar_id, eventId=event["id"], body={
                    "reminders": {"useDefault": False, "overrides": [{"method": "popup", "minutes": minutes}]},
                }).execute()
                return self._result(action, True, f"Added a {minutes}-minute reminder to “{event.get('summary')}”", event)
            if action.action_type in ("add_attendee", "remove_attendee"):
                names = p.get("attendees") or []
                emails = [n for n in names if _EMAIL.fullmatch(n)]
                if not emails:
                    return self._result(action, False, f"{', '.join(names) or 'Nobody'} has no email address, "
                                                       "so the guest list wasn't changed.", event)
                current = event.get("attendees", [])
                if action.action_type == "add_attendee":
                    known = {a.get("email") for a in current}
                    updated = current + [{"email": e} for e in emails if e not in known]
                    verb = f"Added {', '.join(emails)} to"
                else:
                    updated = [a for a in current if a.get("email") not in emails]
                    verb = f"Removed {', '.join(emails)} from"
                event = events.patch(calendarId=self.calendar_id, eventId=event["id"],
                                     body={"attendees": updated}, sendUpdates="none").execute()
                return self._result(action, True, f"{verb} “{event.get('summary')}” (guests not emailed)", event)
            return self._result(action, False, f"'{action.action_type}' isn't supported for Google Calendar yet.")
        except Exception as e:  # Real API calls can fail for many external reasons.
            return self._result(action, False, f"API error: {e}")

    def _cancel_many(self, action: AgentAction) -> ExecutionResult:
        p = action.parameters
        if not p.get("on_date"):
            # Safety: "cancel all meetings" with no day could wipe the whole calendar.
            return self._result(action, False, "Say which day to clear (e.g. 'all meetings on Nov 4'); "
                                               "nothing was cancelled.")
        day = _pretty(p["on_date"])
        kind = f" “{p['title']}”" if p.get("title") else ""
        targets = self._matching(p)
        if not targets:
            return self._result(action, False, f"No{kind} events found on {day}; nothing to cancel.")
        cancelled, failed = [], []
        for event in targets:
            try:
                self.service.events().delete(calendarId=self.calendar_id, eventId=event["id"],
                                             sendUpdates="none").execute()
                cancelled.append(event.get("summary") or "(no title)")
            except Exception as e:
                failed.append(f"{event.get('summary') or '(no title)'} ({str(e)[:80]})")
        d = date.fromisoformat(p["on_date"])
        message = f"Cancelled {len(cancelled)}{kind} event{'s' if len(cancelled) != 1 else ''} on {day}"
        if cancelled:
            message += ": " + ", ".join(cancelled)
        if failed:
            message += f". Couldn't cancel: {', '.join(failed)}"
        return self._result(action, bool(cancelled), message, cancelled=cancelled, failed=failed,
                            link=f"https://calendar.google.com/calendar/r/day/{d.year}/{d.month}/{d.day}")

    def recent(self, limit: int = 5) -> list[dict]:
        now = datetime.utcnow().isoformat() + "Z"
        items = self.service.events().list(
            calendarId=self.calendar_id, timeMin=now, singleEvents=True, orderBy="startTime",
            maxResults=limit,
        ).execute().get("items", [])
        return [{"title": e.get("summary") or "(no title)",
                 "when": _pretty(e.get("start", {}).get("dateTime") or e.get("start", {}).get("date")),
                 "link": e.get("htmlLink")} for e in items]


def _pretty(value: str | None) -> str | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if len(value) <= 10:
        return dt.strftime("%a %d %b")
    return dt.strftime("%a %d %b, %I:%M %p").replace(" 0", " ")
