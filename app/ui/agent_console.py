"""The agent page — the centre of the app (Section 25).

A chat: the user types a request, the agent replies with one card per step.
Each card leads with what happened in plain words, then what the agent
understood and why it acted (or is asking); the technical pipeline
(risk scores, model probabilities) lives in a "Details" dropdown.
"""
from __future__ import annotations

from datetime import date

import streamlit as st

from app.components.cached import get_agent, models_are_trained
from config import settings
from src.integrations.factory import get_integration, last_errors

DEMO_REQUEST = (
    "Create a task to prepare the presentation, "
    "schedule a meeting with the team tomorrow at 3pm, "
    "and send them an email with the meeting details."
)

APP_INFO = {
    "email": ("📧", "Gmail"),
    "calendar": ("📅", "Google Calendar"),
    "tasks": ("🗒️", "Google Tasks"),
}

POLICY_INFO = {
    "AUTO_EXECUTE": ("🟢", "Auto-execute", "Low risk: the agent does it without asking."),
    "NOTIFY": ("🟡", "Do it & notify", "Moderate risk: the agent does it and tells you afterwards."),
    "ASK_FIRST": ("🔴", "Ask first", "Risky or uncertain: nothing happens until you confirm."),
}

LEVEL = {0: "Low", 1: "Medium", 2: "High"}

_COMPOSE_TYPES = {"send_email_internal", "send_email_external", "draft_email", "reply_email", "forward_email"}


def _humanize(action_type: str) -> str:
    return action_type.replace("_", " ").capitalize()


def _fmt_list(values) -> str:
    if not values:
        return ""
    if isinstance(values, (list, tuple)):
        return ", ".join(str(v) for v in values)
    return str(values)


def _understood(action) -> tuple[list[tuple[str, str]], list[str]]:
    """What the planner extracted from the request, plus warnings about gaps."""
    p = action.parameters
    fields: list[tuple[str, str]] = []
    warnings: list[str] = []

    t = action.action_type
    if action.application == "email" and t in _COMPOSE_TYPES:
        to = p.get("to") or p.get("recipients") or []
        fields.append(("To", _fmt_list(to) or "— none found —"))
        fields.append(("Subject", p.get("subject") or "—"))
        fields.append(("Body", p.get("body") or "—"))
        if not to:
            warnings.append("No recipient could be identified, so the agent doesn't know who to email.")
        elif any(len(str(r).split()) > 3 for r in to):
            warnings.append("The recipient looks like a phrase, not a name or address, so it was probably mis-read.")
        if not p.get("subject"):
            warnings.append("No topic was found, so the agent doesn't know what the email should say.")
    elif action.application == "email":
        fields.append(("Emails", p.get("target") or "—"))
        if p.get("from"):
            fields.append(("From", p["from"]))
        if p.get("label"):
            fields.append(("Label", p["label"]))
    elif action.application == "calendar":
        attendees = p.get("attendees") or []
        if p.get("all_matching"):
            fields.append(("Events", f"all {p['title'] + ' ' if p.get('title') else ''}events"))
            fields.append(("Day", _pretty_day(p.get("on_date"))))
            if not p.get("on_date"):
                warnings.append("No day was given, so nothing will be cancelled. Say which day, e.g. 'on Nov 4'.")
        else:
            fields.append(("Event", p.get("title") or "—"))
            if p.get("on_date"):
                fields.append(("On", _pretty_day(p["on_date"])))
        if t in ("create_event", "add_attendee", "remove_attendee") or attendees:
            label = {"add_attendee": "Invite", "remove_attendee": "Remove"}.get(t, "Attendees")
            fields.append((label, _fmt_list(attendees) or "— none found —"))
        if t in ("create_event", "change_event_time", "move_event") or p.get("time"):
            fields.append(("New time" if t != "create_event" else "Time", p.get("time") or "— not specified —"))
        if p.get("repeats"):
            fields.append(("Repeats", p["repeats"]))
        if p.get("new_title"):
            fields.append(("New name", p["new_title"]))
        if t == "add_reminder":
            fields.append(("Reminder", f"{p.get('minutes_before', 10)} minutes before"))
        if t == "create_event" and not attendees:
            warnings.append("No attendees were identified.")
        if t in ("add_attendee", "remove_attendee") and not attendees:
            warnings.append("It's not clear who to add or remove.")
        if not p.get("start") and t == "create_event":
            warnings.append("No date or time was given, so the event will be placed tomorrow at 10:00.")
        if not p.get("start") and t in ("change_event_time", "move_event"):
            warnings.append("No new time was given, so the event can't be moved.")
    elif action.application == "tasks":
        fields.append(("Task", p.get("title") or "—"))
        if p.get("due_date") or t in ("create_task", "change_due_date"):
            fields.append(("Due date", p.get("due_date") or "— not specified —"))
        for key, label in (("priority", "Priority"), ("assignee", "Assign to"), ("status", "Status"), ("notes", "Notes")):
            if p.get(key):
                fields.append((label, p[key]))
        if t == "change_due_date" and not p.get("due_date"):
            warnings.append("No new due date was given.")

    flags = [name for name, key in (("external party", "external"), ("vague or missing details", "underspecified"),
                                    ("irreversible", "irreversible_hint")) if p.get(key)]
    if flags:
        fields.append(("Flags", ", ".join(flags)))
    return fields, warnings


def _timeline(trace) -> str:
    """A one-line plan -> score -> decide -> execute progress trail."""
    decision_icon, decision_label, _ = POLICY_INFO.get(trace.decision.policy, ("•", trace.decision.policy, ""))
    final = {
        "executed": "✅ Executed",
        "executed_notified": "✅ Executed + 🔔 notified you",
        "executed_after_confirmation": "✅ Executed after your OK",
        "pending_confirmation": "⏸️ Waiting for you",
        "denied": "🚫 Cancelled, nothing done",
    }.get(trace.status, trace.status)
    steps = ["① Planned", "② Risk scored", f"③ Decided: {decision_icon} {decision_label}", f"④ {final}"]
    return "  →  ".join(steps)


def _headline(trace) -> str:
    """One plain sentence saying what happened to this action."""
    action = trace.action
    phrase = _action_phrase(action)

    if trace.status == "pending_confirmation":
        if action.application == "email" and action.action_type in _COMPOSE_TYPES and settings.use_real_google:
            return f"⏸️ **Needs your OK** to {phrase} (it will be saved as a Gmail draft)."
        return f"⏸️ **Needs your OK** to {phrase}."
    if trace.status == "denied":
        return "🚫 **Cancelled.** Nothing was done."
    if trace.execution is not None and not trace.execution.success:
        return f"❌ **Failed.** {trace.execution.message.split('] ', 1)[-1]}"
    if trace.execution is not None and trace.execution.mode == "real":
        bell = " You've been notified." if trace.status == "executed_notified" else ""
        return f"✅ **Done.** {trace.execution.message.split('] ', 1)[-1]}.{bell}"
    if trace.status == "executed_notified":
        return f"🔔 **Done, and you've been notified:** {phrase}."
    return f"✅ **Done:** {phrase}."


def _action_phrase(action) -> str:
    """'invite Rahul to “design review”' — what this action does, in plain words."""
    p, t = action.parameters, action.action_type
    title = f"“{p.get('title') or action.description}”"
    who = _fmt_list(p.get("to") or p.get("attendees")) or "someone"
    target = p.get("target") or action.description
    phrases = {
        "send_email_internal": f"send an email to {who}",
        "send_email_external": f"send an email to {who}",
        "draft_email": f"write a draft email to {who}",
        "reply_email": f"reply to {who}",
        "forward_email": f"forward “{p.get('subject') or 'the email'}” to {who}",
        "archive_email": f"archive {target}",
        "delete_email": f"delete {target}",
        "mark_as_read": f"mark {target} as read",
        "add_label": f"label {target}" + (f" as “{p['label']}”" if p.get("label") else ""),
        "unsubscribe": f"unsubscribe from {target}",
        "create_event": f"create {title}" + (f" on {p['time']}" if p.get("time") else ""),
        "change_event_time": f"move {title}" + (f" to {p['time']}" if p.get("time") else ""),
        "move_event": f"move {title}" + (f" to {p['time']}" if p.get("time") else ""),
        "cancel_event": (f"cancel all{' “' + p['title'] + '”' if p.get('title') else ''} events on "
                         f"{_pretty_day(p.get('on_date'))}") if p.get("all_matching") else f"cancel {title}",
        "delete_event": f"delete {title}",
        "add_attendee": f"invite {who} to {title}",
        "remove_attendee": f"remove {who} from {title}",
        "change_event_title": f"rename {title} to “{p.get('new_title') or '?'}”",
        "add_reminder": f"add a {p.get('minutes_before', 10)}-minute reminder to {title}",
        "create_task": f"add the task {title}" + (f" due {p['due_date']}" if p.get("due_date") else ""),
        "complete_task": f"mark {title} as done",
        "delete_task": f"delete the task {title}",
        "change_due_date": f"set {title} due {p.get('due_date') or '?'}",
        "change_priority": f"set {title} to {p.get('priority', 'high').lower()} priority",
        "assign_task": f"assign {title} to {p.get('assignee') or 'someone'}",
        "change_status": f"set {title} to {p.get('status') or 'a new status'}",
        "edit_description": f"update the notes on {title}",
    }
    return phrases.get(t, f"{_humanize(t).lower()} {title}")


def _render_details(trace):
    """Everything technical, tucked into a dropdown."""
    action, decision = trace.action, trace.decision
    p_icon, p_label, p_meaning = POLICY_INFO.get(decision.policy, ("•", decision.policy, ""))

    with st.expander("Details"):
        st.markdown(f"**From your request:** “{action.description}”")
        st.markdown(f"**Steps:** {_timeline(trace)}")
        st.markdown(f"**Decision:** {p_icon} {p_label} ({decision.confidence:.0%} confidence). {p_meaning}")
        st.markdown("**Risk scores**")
        cols = st.columns(4)
        for col, (name, value) in zip(cols, trace.features.items()):
            col.metric(name.replace("_", " ").title(), LEVEL[value])
        if trace.feature_notes:
            st.caption("Notes: " + "; ".join(trace.feature_notes))

        probs = getattr(decision, "probabilities", None) or {}
        st.caption(
            f"Model `{decision.model_used}` · raw prediction `{decision.raw_model_policy}`"
            + (" · " + " · ".join(f"{k} {v:.0%}" for k, v in probs.items()) if probs else "")
            + (" · safety fallback applied" if decision.fallback_triggered else "")
        )
        if trace.execution is not None:
            st.caption(
                f"{trace.execution.mode} mode · recorded {trace.execution.executed_at} · "
                f"id `{trace.execution.action_id}`"
            )


def _pretty_day(day_iso: str | None) -> str:
    if not day_iso:
        return "— not specified —"
    try:
        return date.fromisoformat(day_iso).strftime("%a %d %b %Y")
    except ValueError:
        return day_iso


def _render_preview(action):
    """Before a bulk change is confirmed, list exactly what it will touch."""
    integration = get_integration(action.application)
    if not hasattr(integration, "preview"):
        return
    try:
        items = integration.preview(action)
    except Exception as e:
        st.caption(f"Couldn't load a preview: {e}")
        return
    if items is None:
        return
    if not items:
        st.info("Nothing matches on that day, so confirming won't change anything.")
        return
    st.markdown(f"**This will cancel {len(items)} event{'s' if len(items) != 1 else ''}:**  \n"
                + "  \n".join(f"• {i['title']}" + (f" · {i['when']}" if i.get("when") else "") for i in items))


def _render_understood(action, fields):
    """Compact 'what the agent understood': one line, plus the email body as a quote."""
    body = None
    line = []
    for k, v in fields:
        if k == "Body" and v not in ("—", None):
            body = str(v)
            continue
        if k == "Body":
            continue
        line.append(f"**{k}:** {v}")
    if line:
        st.markdown("<small>" + " · ".join(line) + "</small>", unsafe_allow_html=True)
    if body:
        st.markdown("\n".join("> " + ln for ln in body.splitlines() or [body]))


def _render_trace(trace):
    action = trace.action
    icon, app_label = APP_INFO.get(action.application, ("⚙️", action.application.title()))

    with st.container(border=True):
        st.caption(f"{icon} {app_label} · {_humanize(action.action_type)}")
        st.markdown(_headline(trace))

        fields, warnings = _understood(action)
        _render_understood(action, fields)
        st.caption(f"Why: {trace.decision.reason}")
        for w in warnings:
            st.warning(w, icon="⚠️")

        link = (trace.execution.details or {}).get("link") if trace.execution else None
        if trace.status == "pending_confirmation":
            _render_preview(action)
            b1, b2, _ = st.columns([1, 1, 2])
            if b1.button("✅ Confirm", key=f"confirm_{action.action_id}", type="primary", width="stretch"):
                with st.spinner("Working…"):
                    get_agent().confirm(trace)
                st.rerun()
            if b2.button("Deny", key=f"deny_{action.action_id}", width="stretch"):
                get_agent().deny(trace)
                st.rerun()
        elif link and trace.execution.success:
            st.link_button(f"Open in {app_label} ↗", link)

        _render_details(trace)


def _summary_line(traces) -> str:
    ran = [t for t in traces if t.execution is not None]
    done = sum(t.execution.success for t in ran)
    failed = len(ran) - done
    waiting = sum(t.status == "pending_confirmation" for t in traces)
    denied = sum(t.status == "denied" for t in traces)
    parts = [f"{done} done"] if done else []
    if waiting:
        parts.append(f"{waiting} waiting for you")
    if failed:
        parts.append(f"{failed} failed")
    if denied:
        parts.append(f"{denied} denied")
    return " · ".join(parts)


def _plan_note(info) -> str | None:
    if info is None or info.planner == "gemini":
        return None
    if info.fallback_reason:
        return "Gemini was unavailable, so I used simple keyword matching for this one."
    return None


def _render_turn(turn):
    with st.chat_message("user"):
        st.markdown(turn["request"])
    with st.chat_message("assistant", avatar="🤖"):
        traces, info = turn["traces"], turn.get("info")
        if not traces:
            if info is not None and info.not_understood:
                st.markdown(f"I couldn't do that with Gmail, Calendar or Tasks: {info.not_understood}")
            else:
                st.markdown("I couldn't find anything to do in that request. Try something like "
                            "*“remind me to…”*, *“book a call with…”* or *“email Priya about…”*.")
            return
        n = len(traces)
        st.markdown(f"Here's what I'll do ({n} step{'s' if n != 1 else ''}) — {_summary_line(traces)}.")
        note = _plan_note(info)
        if note:
            st.caption(note)
        if info is not None and info.not_understood:
            st.caption(f"Not handled: {info.not_understood}")
        for trace in traces:
            _render_trace(trace)


def _render_status():
    """One quiet line: where actions go and how requests are read."""
    if settings.use_real_google:
        where = "🟢 Connected to your Google account"
    elif settings.integration_mode == "real":
        where = "⚠️ Not signed in to Google — using practice mode (run `python run.py google-auth`)"
    else:
        where = "🧪 Practice mode — nothing leaves this computer"
    st.caption(where)
    for app, err in last_errors.items():
        st.error(f"{APP_INFO.get(app, ('', app))[1]} couldn't connect, so practice mode was used: {err}")


def _render_sidebar():
    with st.sidebar:
        if st.session_state.get("agent_history"):
            if st.button("＋ New conversation", width="stretch"):
                st.session_state.agent_history = []
                st.rerun()
        if not settings.use_real_google:
            st.caption("Connect your Google account to see your tasks, events and drafts here. "
                       "See `docs/GOOGLE_SETUP.md`.")
            return
        head, button = st.columns([3, 1], vertical_alignment="center")
        head.markdown("**Your Google account**")
        button.button("↻", key="refresh_live", help="Refresh")
        for app, label, extra in (("tasks", "Open tasks", "due"), ("calendar", "Coming up", "when"),
                                  ("email", "Latest drafts", "to")):
            icon, _ = APP_INFO[app]
            st.markdown(f"<small><b>{icon} {label}</b></small>", unsafe_allow_html=True)
            integration = get_integration(app)
            if not hasattr(integration, "recent"):
                st.caption("Not connected.")
                continue
            try:
                items = integration.recent()
            except Exception as e:
                st.caption(f"Couldn't load: {str(e)[:80]}")
                continue
            if not items:
                st.caption("Nothing here.")
            lines = []
            for item in items:
                sub = f" · {item[extra]}" if item.get(extra) else ""
                title = f"[{item['title']}]({item['link']})" if item.get("link") else item["title"]
                lines.append(f"{title}<small>{sub}</small>")
            if lines:
                st.markdown("  \n".join(lines), unsafe_allow_html=True)


EXAMPLES = [
    ("🗒️", "Remind me to call mom tomorrow evening"),
    ("📅", "Book a call with Alex on Friday at 2pm about the budget"),
    ("📧", "Ask Priya if she's free for lunch on Thursday"),
    ("✨", DEMO_REQUEST),
]


def _run(request: str) -> None:
    agent = get_agent()
    with st.spinner("Working on it…"):
        traces = agent.process(request)
    st.session_state.agent_history.append({"request": request, "traces": traces, "info": agent.last_plan_info})


def render():
    st.set_page_config(page_title="Agent", page_icon="🤖", layout="centered")
    st.session_state.setdefault("agent_history", [])
    _render_sidebar()

    if not models_are_trained():
        st.title("🤖 Agent")
        st.warning("No trained models found. Run `python run.py train` first.")
        return

    prompt = st.chat_input("Tell me what to do across Gmail, Calendar and Tasks…")
    history = st.session_state.agent_history

    if not history and not prompt:
        st.title("What can I do for you?")
        st.markdown("I can handle your **email**, **calendar** and **to-dos**. Safe things I just do; "
                    "anything risky, I'll check with you first.")
        _render_status()
        st.write("")
        for i, (icon, text) in enumerate(EXAMPLES):
            if st.button(f"{icon}  {text}", key=f"example_{i}", width="stretch"):
                _run(text)
                st.rerun()
        return

    st.title("🤖 Agent")
    _render_status()
    if prompt:
        _run(prompt)
    for turn in st.session_state.agent_history:
        _render_turn(turn)
