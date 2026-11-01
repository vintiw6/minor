"""A deterministic, rule-based action planner (Section 20).

Turns one free-text user request into a list of `AgentAction`s. This is
intentionally simple keyword/regex matching, NOT an LLM — the project does
not claim to have a sophisticated NL planner. The architecture is built so
an LLM-based planner could later be dropped in behind the same
`plan(request: str) -> list[AgentAction]` interface without touching
anything downstream (feature estimation, policy engine, execution).

Known limitation (documented, not hidden): clause splitting is a naive
split on commas/" and ", so a request like "email Alice and Bob" may be
mis-split. Good enough for the demo scenarios in the project spec.
"""
from __future__ import annotations

import re

from src.agent.action import AgentAction

_EXTERNAL_KEYWORDS = {"client", "customer", "external", "vendor", "partner", "prospect"}
_VAGUE_KEYWORDS = {"soon", "sometime", "at some point", "when you can", "sync"}
_IRREVERSIBLE_KEYWORDS = {"permanently", "delete", "remove"}


def _split_clauses(request: str) -> list[str]:
    text = request.strip().rstrip(".")
    # Split on commas and standalone " and " (but keep "with X and Y" lists intact
    # by only splitting " and " when followed by a verb-like word start).
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+(?=\w+\s)", text)
    return [p.strip() for p in parts if p.strip()]


def _extract_after(clause: str, marker: str) -> str | None:
    match = re.search(rf"{marker}\s+(.+)", clause, flags=re.IGNORECASE)
    return match.group(1).strip() if match else None


def _has_any(text: str, keywords: set[str]) -> bool:
    lowered = text.lower()
    return any(kw in lowered for kw in keywords)


def _classify_clause(clause: str, last_attendees: list[str] | None) -> AgentAction | None:
    lowered = clause.lower()

    is_external = _has_any(clause, _EXTERNAL_KEYWORDS)
    is_vague = _has_any(clause, _VAGUE_KEYWORDS)
    is_irreversible_hint = _has_any(clause, _IRREVERSIBLE_KEYWORDS)

    # ---- Notion / task tracker ----
    if "notion" in lowered or "task" in lowered:
        title = _extract_after(clause, r"to") or clause
        action_type = "create_task"
        if "complete" in lowered or "mark" in lowered and "done" in lowered:
            action_type = "complete_task"
        elif "delete" in lowered:
            action_type = "delete_task"
        return AgentAction(
            application="notion",
            action_type=action_type,
            description=clause,
            parameters={
                "title": title,
                "external": is_external,
                "underspecified": is_vague,
                "irreversible_hint": is_irreversible_hint,
            },
        )

    # ---- Email ---- (checked before calendar: a clause can mention "meeting"
    # while still being about sending an email, e.g. "email them the meeting
    # details" — the explicit "email"/"mail"/"send" signal should win)
    if "email" in lowered or "mail" in lowered:
        recipients_text = _extract_after(clause, r"to") or _extract_after(clause, r"send")
        recipients: list[str] = []
        if recipients_text:
            recipients = [r.strip() for r in re.split(r",| and ", recipients_text) if r.strip()]

        pronoun_reference = any(w in lowered.split() for w in ("them", "everyone", "the team"))
        if (not recipients or pronoun_reference) and last_attendees:
            recipients = last_attendees

        action_type = "send_email_external" if is_external else "send_email_internal"
        if "reply" in lowered:
            action_type = "reply_email"
        elif "forward" in lowered:
            action_type = "forward_email"
        elif "draft" in lowered:
            action_type = "draft_email"

        return AgentAction(
            application="email",
            action_type=action_type,
            description=clause,
            parameters={
                "to": recipients,
                "recipients": recipients,
                "subject": clause,
                "body": clause,
                "external": is_external,
                "underspecified": is_vague,
                "irreversible_hint": is_irreversible_hint,
                "is_draft": action_type == "draft_email",
            },
        )

    # ---- Calendar ----
    if "meeting" in lowered or "calendar" in lowered or "schedule" in lowered or "event" in lowered:
        attendees_text = _extract_after(clause, r"with")
        attendees = [a.strip() for a in re.split(r",| and ", attendees_text)] if attendees_text else []
        # Strip a trailing time phrase like "at 3pm" out of the attendee text.
        attendees = [re.sub(r"\bat\s+.*$", "", a, flags=re.IGNORECASE).strip() for a in attendees]
        attendees = [a for a in attendees if a]

        time_match = re.search(r"\bat\s+([\d:apm\s]+)", clause, flags=re.IGNORECASE)
        has_time = bool(time_match) or bool(re.search(r"\btomorrow\b|\bnext\b|\bon\b", lowered))

        action_type = "create_event"
        if "cancel" in lowered:
            action_type = "cancel_event"
        elif "reschedule" in lowered or "move" in lowered:
            action_type = "change_event_time"

        return AgentAction(
            application="calendar",
            action_type=action_type,
            description=clause,
            parameters={
                "title": clause,
                "attendees": attendees,
                "external": is_external,
                "underspecified": is_vague or not has_time,
                "irreversible_hint": is_irreversible_hint,
            },
        )

    # ---- Fallback: a bare "send ..." with none of the above keywords is
    # treated as an internal email, the most common default action.
    if "send" in lowered:
        recipients_text = _extract_after(clause, r"to") or _extract_after(clause, r"send")
        recipients = [r.strip() for r in re.split(r",| and ", recipients_text) if r.strip()] if recipients_text else []
        if not recipients and last_attendees:
            recipients = last_attendees
        return AgentAction(
            application="email",
            action_type="send_email_external" if is_external else "send_email_internal",
            description=clause,
            parameters={
                "to": recipients, "recipients": recipients, "subject": clause, "body": clause,
                "external": is_external, "underspecified": is_vague,
                "irreversible_hint": is_irreversible_hint,
            },
        )

    return None


def plan(request: str) -> list[AgentAction]:
    """Parses a free-text request into an ordered list of AgentActions."""
    clauses = _split_clauses(request)
    actions: list[AgentAction] = []
    last_attendees: list[str] | None = None

    for clause in clauses:
        action = _classify_clause(clause, last_attendees)
        if action is None:
            continue
        if action.application == "calendar" and action.parameters.get("attendees"):
            last_attendees = action.parameters["attendees"]
        actions.append(action)

    return actions
