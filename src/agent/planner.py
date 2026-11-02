"""A deterministic, rule-based action planner (Section 20).

Turns one free-text user request into a list of `AgentAction`s. This is
intentionally keyword/regex matching, NOT an LLM — the project does not
claim to have a sophisticated NL planner. The architecture is built so an
LLM-based planner could later be dropped in behind the same
`plan(request: str) -> list[AgentAction]` interface without touching
anything downstream (feature estimation, policy engine, execution).

How a request is understood:
  1. Split into clauses on ";", "then", "also", "after that", and on commas
     / "and" only when an action verb follows ("email Alice and Bob" stays
     one clause, "book a call and email Bob" becomes two).
  2. Strip polite lead-ins ("please", "can you", "I'd like you to" ...).
  3. Pick the app from the leading verb ("remind me" -> Tasks, "tell X" ->
     Gmail, "book" -> Calendar). Ambiguous verbs ("add", "move", "cancel",
     "delete") are resolved by the nouns in the clause ("email", "task",
     "meeting" ...).
  4. Pick the action type within the app and extract its parameters
     (recipients, topic, title, time, attendees, due date, ...).

Known limitations (documented, not hidden): no coreference beyond
"them/her/him" pointing at the most recent meeting's attendees; titles for
existing items are matched by text, so "the thing from yesterday" won't
resolve; a lowercase name that is also a verb ("mark") right after "and"
can split a clause.
"""
from __future__ import annotations

import re

from src.agent.action import AgentAction
from src.agent.timeparse import parse_when, strip_phrases

# ---------------------------------------------------------------------------
# Risk signals (feed the feature estimator)
# ---------------------------------------------------------------------------
_EXTERNAL_KEYWORDS = {
    "client", "customer", "external", "vendor", "partner", "prospect", "investor", "supplier",
    "recruiter", "candidate", "agency", "contractor", "press", "journalist", "landlord", "lawyer",
}
_VAGUE_KEYWORDS = {"soon", "sometime", "some time", "at some point", "when you can", "whenever",
                   "later", "at some stage", "-ish", "something like"}
_IRREVERSIBLE_KEYWORDS = {"permanently", "for good", "forever", "delete", "trash", "erase", "wipe"}

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
_LEAD_IN = re.compile(
    r"^(?:(?:hey|hi|ok|okay|please|pls|kindly|also|then|and|now|quickly|just|go\s+ahead\s+and|"
    r"can\s+you|could\s+you|would\s+you|will\s+you|would\s+you\s+mind|i\s+want\s+you\s+to|"
    r"i'?d\s+like\s+you\s+to|i\s+would\s+like\s+you\s+to|help\s+me|i\s+want\s+to|i'?d\s+like\s+to|"
    r"let'?s|lets|make\s+sure\s+(?:to|you)|remember\s+to|try\s+to)\b[\s,]*)+",
    re.IGNORECASE,
)

# Verbs that begin a new action — used to decide where "and"/"," split a request.
_ACTION_VERBS = {
    # email
    "email", "e-mail", "mail", "send", "reply", "respond", "forward", "fwd", "write", "message",
    "tell", "inform", "notify", "ping", "shoot", "drop", "thank", "cc", "let", "follow",
    "unsubscribe", "archive", "text", "update",
    # calendar
    "schedule", "book", "arrange", "organise", "organize", "set", "plan", "reschedule",
    "postpone", "push", "move", "shift", "cancel", "call", "invite", "block", "rename", "catch",
    "meet", "host", "put", "delay", "bring",
    # tasks
    "remind", "add", "create", "make", "jot", "note", "tick", "check", "cross", "mark",
    "complete", "finish", "delete", "remove", "assign", "don't", "dont", "need", "clear",
    # politeness that starts a new clause
    "please", "also", "then",
}

_EMAIL_NOUNS = {"email", "emails", "e-mail", "e-mails", "mail", "mails", "inbox", "newsletter",
                "newsletters", "spam", "draft", "drafts", "gmail", "message", "messages", "reply"}
_TASK_NOUNS = {"task", "tasks", "todo", "todos", "to-do", "to-dos", "note", "notes", "reminder",
               "reminders", "list", "checklist", "deadline", "priority"}
_CAL_NOUNS = {
    "meeting": "Meeting", "meetings": "Meeting", "call": "Call", "calls": "Call", "event": "Event",
    "events": "Event", "calendar": "Event", "appointment": "Appointment", "standup": "Standup",
    "stand-up": "Standup", "sync": "Sync", "1:1": "1:1", "one-on-one": "1:1", "1-on-1": "1:1",
    "lunch": "Lunch", "dinner": "Dinner", "breakfast": "Breakfast", "coffee": "Coffee",
    "interview": "Interview", "demo": "Demo", "webinar": "Webinar", "session": "Session",
    "huddle": "Huddle", "catch-up": "Catch-up", "catchup": "Catch-up", "workshop": "Workshop",
    "retro": "Retro", "retrospective": "Retro", "offsite": "Offsite", "party": "Party",
    "class": "Class", "review": "Review", "check-in": "Check-in", "presentation": "Presentation",
}
# Nouns that only signal Calendar when nothing more specific is present.
_WEAK_CAL_NOUNS = {"review", "presentation", "session", "class", "party"}

_COMPOSE_WORDS = {"write", "create", "compose", "prepare", "make"}
_EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")

# Verbs whose object is the person being written to ("notify Aditya", "to tell Bob").
_RECIPIENT_VERBS = {
    "notify", "inform", "tell", "remind", "ask", "ping", "update", "thank", "invite", "let",
    "congratulate", "contact", "message", "email", "e-mail", "mail", "warn", "alert", "cc",
    "text", "write", "reply", "respond",
}
# Relationship filler stripped from "my friend Aditya" -> "Aditya".
_RELATION_WORDS = {
    "my", "our", "friend", "colleague", "coworker", "co-worker", "boss", "manager", "teammate",
    "buddy", "dear", "pal",
}
# Words that end a recipient phrase ("Bob about the budget" -> "Bob").
_RECIPIENT_STOP_WORDS = {
    "about", "regarding", "re", "that", "saying", "with", "on", "at", "for", "to", "know",
    "tomorrow", "today", "tonight", "asap", "so", "if", "when", "because", "an", "a",
    "i", "i'm", "im", "i'll", "ill", "i've", "we", "we're", "we'll", "it", "it's", "its", "he",
    "she", "they", "there", "this", "these", "the", "is", "are", "was", "will", "has", "have",
    "can", "can't", "won't", "please", "quickly", "back", "how", "what", "whether", "why",
}
# "-ing" words that are nouns, not the start of a topic ("the meeting details").
_ING_NOUNS = {
    "meeting", "morning", "evening", "briefing", "building", "thing", "something", "nothing",
    "anything", "everything", "wedding", "booking", "pricing", "funding", "training",
    "planning", "marketing", "hiring", "onboarding", "offering", "setting", "settings",
    "spring", "string", "ring", "king", "wing", "ceiling", "earning", "earnings", "warning",
    "landing", "listing", "posting", "reading", "recording", "screening", "shopping", "parking",
}
_PRONOUN_RECIPIENTS = {"them", "him", "her", "everyone", "everybody", "all", "the team", "team",
                       "the group", "attendees", "the attendees", "the guests"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9:'-]+", text.lower()))


def _has_any(text: str, keywords: set[str]) -> bool:
    lowered = text.lower()
    return any(re.search(rf"(?<![a-z]){re.escape(kw)}(?![a-z])", lowered) for kw in keywords)


def _cap(text: str | None) -> str | None:
    if not text:
        return text
    return text[:1].upper() + text[1:]


def _clean_title(text: str) -> str:
    text = re.sub(r"^(?:to|for|about)\s+(?=\w+\s)", "", text.strip(" ,.;:'\"“”"), flags=re.IGNORECASE)
    text = re.sub(r"^(?:the|a|an|my|our|new|this|that)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:task|to-?do|item|note|reminder)$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:task|to-?do|note|reminder)\s+(?:called|named|titled)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:by|on|at|before|for|to|in|from|off)$", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:from|off|on|in|to)\s+(?:my|the)\s+(?:google\s+)?(?:tasks|task list|to-?do list|"
                  r"to-?dos|list|checklist|notes)$", "", text, flags=re.IGNORECASE)
    return _cap(text.strip(" ,.;:'\"“”")) or ""


def _strip_lead_in(clause: str) -> str:
    return _LEAD_IN.sub("", clause.strip()).strip()


def _split_clauses(request: str) -> list[str]:
    text = re.sub(r"\b([ap])\.m\.", r"\1m", request.strip(), flags=re.IGNORECASE)
    text = text.rstrip(".!? ")
    # Hard boundaries: these always start a new step.
    pieces = re.split(
        r"\s*(?:;|\n+|[.!?]\s+(?=[A-Za-z])|,?\s+(?:and\s+)?then\s+|,?\s+also\s+|"
        r",?\s+after\s+that,?\s+|,?\s+afterwards,?\s+|,?\s+and\s+finally\s+|,?\s+plus\s+)\s*",
        text, flags=re.IGNORECASE,
    )
    # Soft boundaries: "," / "and" only when an action verb follows (lowercase,
    # so a capitalised name like "Mark" isn't mistaken for the verb "mark").
    verbs = "|".join(sorted((re.escape(v) for v in _ACTION_VERBS), key=len, reverse=True))
    soft = re.compile(rf"\s*(?:,\s*(?:and\s+)?|\s+and\s+)(?=(?:{verbs})\b)")
    clauses: list[str] = []
    for piece in pieces:
        clauses.extend(p for p in soft.split(piece) if p and p.strip())
    return [c.strip(" ,") for c in clauses if c.strip(" ,")]


# ---------------------------------------------------------------------------
# Intent detection: which app does this clause belong to?
# ---------------------------------------------------------------------------
_TASK_LEAD = re.compile(
    r"^(?:remind\s+(?:me|us|myself)\b|don'?t\s+(?:let\s+me\s+)?forget\b|dont\s+forget\b|"
    r"(?:i|we)\s+(?:need|have|must|should|gotta|got|ought)\s+(?:to\s+)?|(?:i|we)'?ve\s+got\s+to\b|"
    r"(?:jot|write|note|put)\s+down\b|jot\b|note\s*:|make\s+a\s+note\b|take\s+a\s+note\b|"
    r"(?:tick|check|cross)\s+off\b|todo\s*:|to-?do\s*:|assign\b|set\s+(?:a\s+)?reminder\b)",
    re.IGNORECASE,
)
_EMAIL_LEAD = re.compile(
    r"^(?:e-?mail|mail|reply|respond|forward|fwd|message|tell|inform|notify|ping|shoot|thank|"
    r"cc|bcc|unsubscribe|archive|text|congratulate|contact|update\s+(?!the\s+(?:task|meeting|event|"
    r"description|priority|due))|let\s+.+?\s+know\b|follow\s+up\b|get\s+back\s+to\b|"
    r"write\s+(?:to|back|an?\s+(?:e-?mail|mail|message|reply|note\s+to))\b|"
    r"drop\s+\S+(?:\s+\S+)?\s+an?\s+(?:line|note|message|e-?mail|mail)\b|"
    r"remind\s+(?!me\b|us\b|myself\b)|ask\s+(?!for\b)|send\s+(?!me\b|myself\b))",
    re.IGNORECASE,
)
_CAL_LEAD = re.compile(
    r"^(?:schedule|book|arrange|organi[sz]e|reschedule|postpone|invite|block|host|meet|"
    r"set\s+up|call\s+off|catch\s+up|plan\s+an?\s|put\s+(?:a|an)\s+\S+\s+(?:in|on)\s+(?:my\s+)?calendar|"
    r"bring\s+forward|delay|prepone|uninvite|rename)\b",
    re.IGNORECASE,
)
# Verbs whose app depends on what they act on.
_AMBIGUOUS_DEFAULTS = {
    "add": "tasks", "create": "tasks", "make": "tasks", "put": "tasks", "set": "tasks",
    "delete": "tasks", "remove": "tasks", "mark": "tasks", "complete": "tasks", "finish": "tasks",
    "clear": "tasks", "drop": "tasks", "edit": "tasks", "change": "tasks", "update": "tasks",
    "push": "calendar", "move": "calendar", "shift": "calendar", "cancel": "calendar",
    "send": "email", "write": "email", "draft": "email", "compose": "email",
}


def _nouns_app(lowered: str) -> str | None:
    words = _words(lowered)
    if words & _EMAIL_NOUNS - {"message", "reply"} or _EMAIL_ADDRESS.search(lowered) and "invite" not in words:
        return "email"
    cal_strong = {w for w in words if w in _CAL_NOUNS and w not in _WEAK_CAL_NOUNS} or (
        {"catch up"} if "catch up" in lowered else set())
    if words & _TASK_NOUNS:
        # "add a reminder to the standup" is about the meeting, not a to-do.
        if cal_strong and words & {"reminder", "reminders"} and not words & (_TASK_NOUNS - {"reminder", "reminders"}):
            return "calendar"
        return "tasks"
    if cal_strong:
        return "calendar"
    if words & {"message", "reply"}:
        return "email"
    if words & set(_CAL_NOUNS):
        return "calendar"
    return None


def _detect_app(clause: str) -> str | None:
    lowered = clause.lower()
    if _TASK_LEAD.match(lowered):
        return "tasks"
    if _EMAIL_LEAD.match(lowered):
        return "email"
    if _CAL_LEAD.match(lowered):
        # "set up a reminder" / "block ... on my to-do list" are still tasks.
        if lowered.startswith("set up") and _words(lowered) & {"reminder", "task", "to-do", "todo"}:
            return "tasks"
        return "calendar"
    first = lowered.split()[0] if lowered.split() else ""
    by_nouns = _nouns_app(lowered)
    if by_nouns:
        return by_nouns
    return _AMBIGUOUS_DEFAULTS.get(first)


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------
def _is_topic_ing(word: str) -> bool:
    return word.endswith("ing") and len(word) > 4 and word not in _ING_NOUNS


def _clean_recipient_phrase(phrase: str) -> list[str]:
    """Turns e.g. 'notify my friend aditya' into ['Aditya']; returns [] if no
    recipient can be found at the start of the phrase."""
    words = phrase.strip().rstrip(".!?").split()
    while words and words[0].lower() in _RECIPIENT_VERBS:
        words = words[1:]
    kept: list[str] = []
    for i, w in enumerate(words):
        lw = w.lower().strip(",")
        if lw == "the" and i == 0:
            kept.append(w)  # "the team", "the client"
            continue
        if lw in _RECIPIENT_STOP_WORDS or _is_topic_ing(lw) or lw in ("email", "e-mail", "mail", "message", "line", "note"):
            break
        if i > 0 and lw.endswith("'s") is False and lw in ("i'd", "you", "your"):
            break
        kept.append(w)
        if lw.endswith(","):
            continue
    if not kept:
        return []

    names = []
    for part in re.split(r",|\s+and\s+|\s*&\s*", " ".join(kept)):
        part = part.strip()
        if not part or part.lower() in ("an", "a", "the"):
            continue
        if part.lower() in _PRONOUN_RECIPIENTS:
            names.append(part.lower())
            continue
        stripped = [w for w in part.split() if w.lower() not in _RELATION_WORDS]
        if not stripped:
            names.append(part)  # e.g. "my boss" -> keep as-is, no name to extract
            continue
        name = " ".join(stripped)
        if name.lower().startswith("the "):
            names.append(name)  # "the client" / "the team" stay lowercase descriptions
        elif _EMAIL_ADDRESS.fullmatch(name):
            names.append(name)
        else:
            names.append(" ".join(w if not w.islower() else w.capitalize() for w in stripped))
    return names


def _extract_recipients(clause: str) -> list[str]:
    addresses = _EMAIL_ADDRESS.findall(clause)
    if addresses:
        return addresses

    patterns = (
        r"\blet\s+(.+?)\s+know\b",                                               # let the team know
        r"\bfollow\s+up\s+with\s+(.+)",                                          # follow up with the client
        r"\bget\s+back\s+to\s+(.+)",                                             # get back to Bob
        r"\b(?:send|shoot|drop|give|write)\s+(.+?)\s+an?\s+(?:quick\s+|short\s+|brief\s+)?"
        r"(?:e-?mail|mail|message|note|line|text|update|reminder|reply)\b",       # shoot Priya a note
        r"\b(?:to|cc)\s+(.+)",                                                   # ... to Bob
        r"\b(?:e-?mail|mail|message|notify|inform|tell|remind|ping|thank|text|ask|update|"
        r"congratulate|contact)\s+(?!an?\b|the\s+(?:e-?mail|mail)\b)(.+)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, clause, flags=re.IGNORECASE):
            names = _clean_recipient_phrase(match.group(1))
            if names:
                return names
    return []


def _extract_topic(clause: str, recipients: list[str]) -> str | None:
    clause = re.sub(r"\s+(?:via|by|over|through)\s+(?:e-?mail|mail|gmail)\b", "", clause, flags=re.IGNORECASE)
    m = re.search(r"\blet\s+.+?\s+know\s+(?:that\s+|about\s+|whether\s+|if\s+)?(.+)$", clause, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    m = re.search(r"\bforward\s+(?:the\s+|my\s+|this\s+|that\s+)?(.+?)\s+(?:e-?mail\s+)?to\s+", clause, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"\bthank\s+.+?\s+for\s+(.+)$", clause, flags=re.IGNORECASE)
    if m:
        return f"Thank you for {m.group(1).strip().rstrip('.')}"
    if re.match(r"^thank\b", clause, flags=re.IGNORECASE):
        return "Thank you"
    m = re.search(r"\b(?:about|regarding|re:|saying|that|with|asking|on the topic of)\s+(.+)$", clause, flags=re.IGNORECASE)
    if m:
        topic = m.group(1).strip().rstrip(".")
        if re.match(r"^asking\b", m.group(0), flags=re.IGNORECASE):
            topic = "Asking " + topic
        return topic
    words = clause.split()
    for i, w in enumerate(words[:-1]):
        if _is_topic_ing(w.lower()):  # "... confirming the contract change"
            return " ".join(words[i:]).rstrip(".")
    # "tell my manager I'll be late": the rest after the recipient is the message.
    m = re.match(r"^(?:tell|inform|notify|ping|message|text|remind|ask|update)\s+(.+)$", clause, flags=re.IGNORECASE)
    if m and recipients:
        rest = m.group(1)
        for r in recipients:
            rest = re.sub(rf"^(?:my\s+|our\s+)?(?:friend\s+|colleague\s+|boss\s+|manager\s+)?{re.escape(r)}\b",
                          "", rest, flags=re.IGNORECASE).strip(" ,")
        rest = re.sub(r"^(?:my\s+|our\s+)?(?:boss|manager|friend|colleague|team)\b", "", rest, flags=re.IGNORECASE).strip(" ,")
        if rest and len(rest.split()) >= 2:
            return rest.rstrip(".")
    return None


def _meeting_summary(event: dict) -> str:
    lines = [f"Meeting: {event.get('title') or 'Meeting'}"]
    if event.get("time"):
        lines.append(f"When: {event['time']}")
    if event.get("attendees"):
        lines.append(f"With: {', '.join(event['attendees'])}")
    return "\n".join(lines)


def _email_type(lowered: str) -> str:
    words = _words(lowered)
    if words & {"unsubscribe"}:
        return "unsubscribe"
    if words & {"archive"}:
        return "archive_email"
    if re.search(r"\bmark\b.*\b(?:as\s+)?(?:read|seen)\b", lowered):
        return "mark_as_read"
    if words & {"label", "tag", "categorize", "categorise"} or re.search(r"\bfile\s+.+\s+under\b", lowered):
        return "add_label"
    if words & {"delete", "trash", "bin", "erase"} or re.search(r"\bget\s+rid\s+of\b", lowered):
        return "delete_email"
    if words & {"reply", "respond"} or re.search(r"\bwrite\s+back\b|\bget\s+back\s+to\b", lowered):
        return "reply_email"
    if words & {"forward", "fwd"}:
        return "forward_email"
    if words & {"draft"} or (words & _COMPOSE_WORDS and "send" not in words):
        # "write/create a mail ..." asks for the email to be composed, not sent.
        return "draft_email"
    return "send_email_internal"


_COMPOSE_TYPES = {"send_email_internal", "send_email_external", "draft_email", "reply_email", "forward_email"}


def _email_action(clause: str, ctx: dict, risk: dict) -> AgentAction:
    lowered = clause.lower()
    action_type = _email_type(lowered)

    if action_type not in _COMPOSE_TYPES:
        # Inbox housekeeping: what matters is *which* emails.
        target = re.sub(r"^(?:archive|unsubscribe\s+(?:me\s+)?from|mark|label|tag|delete|trash|bin|erase|"
                        r"get\s+rid\s+of|file)\s+", "", clause, flags=re.IGNORECASE)
        target = re.sub(r"\s+as\s+(?:read|seen)$", "", target, flags=re.IGNORECASE)
        sender = re.search(r"\bfrom\s+(.+?)(?:\s+(?:as|that|which|older|before|since|in)\b|$)", clause,
                           flags=re.IGNORECASE)
        label = re.search(r"\b(?:as|under|with)\s+[\"“']?([\w -]+?)[\"”']?$", clause, flags=re.IGNORECASE)
        return AgentAction(
            application="email", action_type=action_type, description=clause,
            parameters={
                "target": target.strip() or clause,
                "from": sender.group(1) if sender else None,
                "label": label.group(1) if action_type == "add_label" and label else None,
                "external": risk["external"],
                "underspecified": risk["vague"] or not target.strip(),
                "irreversible_hint": risk["irreversible"],
            },
        )

    last_attendees = ctx.get("last_attendees")
    last_event = ctx.get("last_event")

    recipients = _extract_recipients(clause)
    if action_type == "forward_email":
        m = re.search(r"\bto\s+(.+)$", clause, flags=re.IGNORECASE)
        recipients = _clean_recipient_phrase(m.group(1)) if m else recipients
    refers_to_group = not recipients or any(r in _PRONOUN_RECIPIENTS for r in recipients)
    if refers_to_group and last_attendees:
        recipients = list(last_attendees)
    else:
        # "them"/"her" with nobody earlier in the request to refer to; group
        # descriptions like "the team" are kept as written.
        recipients = [r for r in recipients if r not in {"them", "him", "her", "all"}]

    topic = _extract_topic(clause, recipients)
    body = topic
    # Cross-app hand-off: "email them the meeting details" after scheduling a
    # meeting fills the email with that meeting's actual title/time/attendees.
    words = _words(lowered)
    if last_event and (words & {"meeting", "event", "invite", "details", "call", "time", "it"}
                       or not topic or re.search(r"\bknow\b", lowered)):
        summary = _meeting_summary(last_event)
        body = f"{_cap(topic)}\n\n{summary}" if topic and "detail" not in topic.lower() else summary
        topic = topic if topic and "detail" not in topic.lower() else f"{last_event.get('title') or 'Meeting'}"

    is_external = risk["external"]
    if action_type == "send_email_internal" and is_external:
        action_type = "send_email_external"

    return AgentAction(
        application="email",
        action_type=action_type,
        description=clause,
        parameters={
            "to": recipients,
            "recipients": recipients,
            "subject": _cap(topic),
            "body": body,
            "external": is_external,
            # No recipient or no topic means the agent would have to guess.
            "underspecified": risk["vague"] or not recipients or not topic,
            "irreversible_hint": risk["irreversible"],
            "is_draft": action_type == "draft_email",
        },
    )


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
_CAL_VERB_PREFIX = re.compile(
    r"^(?:schedule|book|arrange|organi[sz]e|set\s+up|plan|add|create|make|put|host|have|hold|"
    r"reschedule|postpone|push(?:\s+back)?|move|shift|delay|prepone|bring\s+forward|cancel|call\s+off|"
    r"scrap|drop|delete|remove|rename|retitle|change|update|invite|uninvite|block(?:\s+out)?|"
    r"catch\s+up|meet)\s+(?:back\s+)?(?:up\s+)?",
    re.IGNORECASE,
)


_BULK_RE = re.compile(
    r"\b(?:remove|delete|cancel|clear|drop|scrap|wipe|call\s+off|get\s+rid\s+of)\s+(?:all|every|each|any)\b|"
    r"\b(?:clear|wipe|free\s+up|empty)\s+(?:my\s+|the\s+)?(?:calendar|schedule|day|diary)\b|"
    r"\b(?:remove|delete|cancel|clear)\s+(?:my\s+|the\s+)?(?:meetings|events|calls|appointments)\b",
    re.IGNORECASE,
)
_GENERIC_EVENT_WORDS = {"meeting", "meetings", "event", "events", "call", "calls", "appointment", "appointments",
                        "everything", "calendar", "schedule", "day", "diary", "my", "the", "of", "things", "stuff"}


def _calendar_type(lowered: str, has_time: bool) -> str:
    if _BULK_RE.search(lowered):
        return "cancel_event"
    m = re.search(r"\b(?:uninvite|remove|drop|take)\s+(.+?)\s+(?:from|off)\s+", lowered)
    if m and not (_words(m.group(1)) & set(_CAL_NOUNS)):
        return "remove_attendee"
    if re.search(r"\binvite\b|\badd\s+.+?\s+to\s+(?:the|my|our|this|tomorrow'?s|today'?s)\b", lowered) and not has_time:
        return "add_attendee"
    if re.search(r"\b(?:rename|retitle)\b|\bchange\s+the\s+(?:name|title)\b", lowered):
        return "change_event_title"
    if re.search(r"\breminder\b|\bremind\s+me\s+.*\bbefore\b|\balert\s+me\b", lowered):
        return "add_reminder"
    if re.search(r"\b(?:reschedule|postpone|push|move|shift|delay|prepone)\b|\bbring\s+forward\b|"
                 r"\bchange\s+the\s+time\b", lowered):
        return "change_event_time"
    if re.search(r"\b(?:cancel|scrap|delete)\b|\bcall\s+off\b|\bremove\b", lowered):
        return "cancel_event"
    return "create_event"


def _event_kind(lowered: str) -> str | None:
    if "catch up" in lowered or "catch-up" in lowered:
        return "Catch-up"
    best = None
    for word in re.findall(r"[a-z0-9:'-]+", lowered):
        if word in _CAL_NOUNS:
            if best is None or (best in _WEAK_CAL_NOUNS and word not in _WEAK_CAL_NOUNS):
                best = word
    return _CAL_NOUNS.get(best) if best else None


def _attendees_from(text: str) -> list[str]:
    m = re.search(r"\bwith\s+(.+)$", text, flags=re.IGNORECASE)
    if not m:
        return []
    part = re.split(r"\b(?:about|regarding|re|to\s+discuss|to\s+talk|for|on|at|in|over|to|via|so|because)\b",
                    m.group(1), flags=re.IGNORECASE)[0]
    return [_cap(a.strip(" .")) if not a.strip().lower().startswith(("the ", "my ", "our ")) and "@" not in a
            else a.strip(" .") for a in re.split(r",|\s+and\s+|\s*&\s*", part) if a.strip(" .")]


def _existing_event_title(text: str) -> str:
    title = _CAL_VERB_PREFIX.sub("", text.strip())
    title = re.sub(r"\s+(?:to|until|till|by|for|from)$", "", title.strip(), flags=re.IGNORECASE)
    title = re.sub(r"^(?:the|my|our|this|that|today'?s|tomorrow'?s)\s+", "", title, flags=re.IGNORECASE)
    return title.strip(" ,.") or text


def _calendar_action(clause: str, risk: dict) -> AgentAction:
    lowered = clause.lower()
    when = parse_when(clause)
    without_time = strip_phrases(clause, when.matched)
    action_type = _calendar_type(lowered, when.found)
    params: dict = {}

    if action_type == "add_attendee":
        m = re.search(r"\b(?:invite|add)\s+(.+?)\s+(?:to|for|into)\s+(.+)$", without_time, flags=re.IGNORECASE)
        people = m.group(1) if m else ""
        params["attendees"] = [a.strip() for a in re.split(r",|\s+and\s+", people) if a.strip()]
        params["title"] = _existing_event_title(m.group(2)) if m else _existing_event_title(without_time)
    elif action_type == "remove_attendee":
        m = re.search(r"\b(?:uninvite|remove|drop|take)\s+(.+?)\s+(?:from|off)\s+(.+)$", without_time, flags=re.IGNORECASE)
        params["attendees"] = [a.strip() for a in re.split(r",|\s+and\s+", m.group(1))] if m else []
        params["title"] = _existing_event_title(m.group(2)) if m else _existing_event_title(without_time)
    elif action_type == "change_event_title":
        # Use the original text: a new name like "daily sync" isn't a repeat rule.
        m = re.search(r"\b(?:rename|retitle)\s+(.+?)\s+(?:to|as)\s+(.+)$", clause, flags=re.IGNORECASE) or \
            re.search(r"\bchange\s+the\s+(?:name|title)\s+of\s+(.+?)\s+to\s+(.+)$", clause, flags=re.IGNORECASE)
        params["title"] = _existing_event_title(m.group(1)) if m else _existing_event_title(without_time)
        params["new_title"] = _cap(m.group(2).strip(" .\"'“”")) if m else None
    elif action_type == "add_reminder":
        m = re.search(r"\breminders?\s+(?:to|for|before|on|about|ahead\s+of)?\s*(.+)$", without_time,
                      flags=re.IGNORECASE) or re.search(r"\b(?:before|for|to)\s+(.+)$", without_time, flags=re.IGNORECASE)
        params["title"] = _existing_event_title(m.group(1)) if m else _existing_event_title(without_time)
        params["minutes_before"] = when.offset_minutes or 10
    elif action_type == "cancel_event" and _BULK_RE.search(lowered):
        # "remove all meetings from nov 4th" / "clear my calendar tomorrow"
        m = re.search(r"\b(?:all|every|each|any)\s+(?:of\s+)?(?:my\s+|the\s+)?(.*)$", without_time, flags=re.IGNORECASE)
        rest = m.group(1) if m else ""  # "clear my calendar" names no particular kind of event
        rest = re.split(r"\b(?:on|from|for|in|at|of)\b", rest, flags=re.IGNORECASE)[0]
        kind = [w for w in re.findall(r"[a-z0-9:'-]+", rest.lower()) if w not in _GENERIC_EVENT_WORDS]
        params["title"] = " ".join(kind).rstrip("s") or None  # "standups" -> "standup"
        params["all_matching"] = True
        params["bulk"] = True
        params["on_date"] = when.day.isoformat() if when.day else None
        params["attendees"] = []
        if when.day is None:
            risk = {**risk, "vague": True}  # "cancel all meetings" with no day is too broad
    elif action_type in ("cancel_event", "change_event_time"):
        params["title"] = _existing_event_title(without_time)
        params["attendees"] = _attendees_from(without_time)
        if action_type == "cancel_event" and when.day:
            params["on_date"] = when.day.isoformat()
    else:
        attendees = _attendees_from(without_time)
        if not attendees:
            m = re.search(r"\binvite\s+(.+?)\s+(?:to|for)\b", without_time, flags=re.IGNORECASE)
            if m:
                attendees = [a.strip() for a in re.split(r",|\s+and\s+", m.group(1)) if a.strip()]
        kind = _event_kind(lowered)
        topic = None
        m = re.search(r"\b(?:about|regarding|re:|to\s+discuss|to\s+talk\s+about|to\s+go\s+over|to\s+review|"
                      r"for|called|titled|named)\s+(.+)$", without_time, flags=re.IGNORECASE)
        if m:
            topic = re.split(r"\s+with\s+", m.group(1).strip(" ."), flags=re.IGNORECASE)[0]
            if topic.lower() in ("it", "this", "that", "the meeting", "a meeting", "the call"):
                topic = None
        if topic:
            title = _clean_title(topic)
        elif kind:
            title = f"{kind} with {', '.join(attendees)}" if attendees else kind
        else:
            title = _cap(_existing_event_title(without_time)) or "Event"
        params.update({"title": title, "attendees": attendees})
        if when.recurrence:
            params["recurrence"] = [when.recurrence]
            params["repeats"] = when.recurrence_text

    # A date in a cancel request says which day to look on, not a new time.
    start = when.start() if action_type != "cancel_event" else None
    params.update({
        "start": start.isoformat() if start else None,
        "time": (when.describe() or None) if start else None,
        "duration_minutes": when.duration_minutes or (60 if "lunch" in lowered or "dinner" in lowered else 30),
        "external": risk["external"],
        "underspecified": risk["vague"] or (action_type in ("create_event", "change_event_time") and not when.found),
        "irreversible_hint": risk["irreversible"],
    })
    params.setdefault("attendees", [])
    return AgentAction(application="calendar", action_type=action_type, description=clause, parameters=params)


# ---------------------------------------------------------------------------
# Google Tasks
# ---------------------------------------------------------------------------
_PRIORITY_WORDS = {"urgent": "High", "important": "High", "top": "High", "high": "High", "critical": "High",
                   "medium": "Medium", "normal": "Medium", "low": "Low"}


def _task_type(lowered: str) -> str:
    if re.match(r"^(?:remind\s+(?:me|us)|don'?t\s+(?:let\s+me\s+)?forget|dont\s+forget|"
                r"(?:i|we)\s+(?:need|have|must|should|gotta|got|ought)|jot|note\s*:|make\s+a\s+note|"
                r"take\s+a\s+note|(?:write|put)\s+down|set\s+(?:a\s+)?reminder)", lowered):
        return "create_task"
    if re.match(r"^(?:assign|give|hand\s+(?:off|over)|delegate)\b", lowered):
        return "assign_task"
    if re.search(r"\bpriority\b|\b(?:urgent|important|critical)\b", lowered):
        return "change_priority"
    if re.match(r"^(?:tick|check|cross)\s+off\b|^(?:complete|finish|close)\b", lowered) or \
            re.search(r"\bmark\b.*\b(?:as\s+)?(?:done|complete|completed|finished)\b|\bis\s+done\b", lowered):
        return "complete_task"
    if re.search(r"\bmark\b.*\b(?:as\s+)?(?:in\s+progress|started|not\s+done|undone|incomplete|to\s+do)\b", lowered):
        return "change_status"
    if re.match(r"^(?:delete|remove|clear|drop|scrap|get\s+rid\s+of)\b", lowered):
        return "delete_task"
    if re.search(r"\bdeadline\b|\bdue\s+date\b|\bdue\b", lowered) or \
            re.match(r"^(?:push|move|postpone|extend|shift|delay|reschedule)\b", lowered):
        return "change_due_date"
    if re.search(r"\b(?:description|details|notes?)\s+(?:of|on|for|to)\b|^(?:edit|update|change)\s+", lowered) and \
            not re.match(r"^(?:add|create|make)\s+(?:a\s+)?(?:new\s+)?(?:task|note|to-?do)\b", lowered):
        return "edit_description"
    return "create_task"


def _task_title(text: str, action_type: str) -> str:
    patterns: list[str] = [
        r"\b(?:called|named|titled)\s+[\"'“]?(.+?)[\"'”]?$",
        r"[\"“](.+?)[\"”]",
    ]
    if action_type == "create_task":
        patterns += [
            r"^remind\s+(?:me|us|myself)\s+(?:to\s+|about\s+|that\s+)?(.+)$",
            r"^(?:don'?t|dont)\s+(?:let\s+me\s+)?forget\s+(?:to\s+|about\s+)?(.+)$",
            r"^(?:i|we)\s+(?:need|have|must|should|gotta|got|ought)\s+(?:to\s+)?(.+)$",
            r"^(?:jot|write|note|put)\s+down\s*:?\s*(.+)$",
            r"^jot\s*:?\s*(.+)$",
            r"^(?:note|todo|to-?do)\s*:\s*(.+)$",
            r"^(?:make|take)\s+a\s+note\s+(?:to\s+|about\s+|of\s+|that\s+|:\s*)?(.+)$",
            r"^set\s+(?:a\s+)?reminder\s+(?:to\s+|for\s+|about\s+)?(.+)$",
            r"^(?:add|put)\s+(.+?)\s+(?:to|on|in)\s+(?:my\s+|the\s+)?(?:google\s+)?(?:tasks|task\s+list|"
            r"to-?do\s+list|to-?dos|list|checklist|notes)\b",
            r"\b(?:task|note|to-?do|reminder)\s+(?:to|for|about|:)\s+(.+)$",
            r"^(?:add|create|make)\s+(?:a\s+|an\s+)?(?:new\s+)?(?:task|note|to-?do|reminder)\s*:?\s*(.+)$",
            r"^(?:add|create)\s+(.+)$",
            r"\bto\s+(.+)$",
        ]
    elif action_type == "complete_task":
        patterns += [
            r"^(?:tick|check|cross)\s+off\s+(.+)$",
            r"^mark\s+(.+?)\s+(?:as\s+)?(?:done|complete|completed|finished)$",
            r"^(?:complete|finish|close)\s+(.+)$",
            r"^(.+?)\s+is\s+done$",
        ]
    elif action_type == "change_status":
        patterns += [r"^mark\s+(.+?)\s+(?:as\s+)?(?:in\s+progress|started|not\s+done|undone|incomplete|to\s+do)$"]
    elif action_type == "delete_task":
        patterns += [r"^(?:delete|remove|clear|drop|scrap|get\s+rid\s+of)\s+(.+)$"]
    elif action_type == "change_priority":
        patterns += [
            r"^(?:make|mark|set)\s+(.+?)\s+(?:as\s+)?(?:a\s+)?(?:high|low|medium|top|normal)?[\s-]*(?:priority|urgent|important|critical)$",
            r"\bpriority\s+(?:of|on|for)\s+(.+?)\s+to\s+\w+$",
            r"^(?:prioriti[sz]e)\s+(.+)$",
        ]
    elif action_type == "assign_task":
        patterns += [r"^(?:assign|give|hand\s+(?:off|over)|delegate)\s+(.+?)\s+to\s+.+$"]
    elif action_type == "change_due_date":
        patterns += [
            r"\b(?:deadline|due\s+date)\s+(?:for|of|on)\s+(.+?)(?:\s+(?:to|until|till))?$",
            r"^(?:push|move|postpone|extend|shift|delay|reschedule)\s+(.+?)(?:\s+(?:to|until|till|back))?$",
            r"^(?:make\s+)?(.+?)\s+(?:is\s+)?due$",
        ]
    elif action_type == "edit_description":
        patterns += [
            r"\b(?:description|details|notes?)\s+(?:of|on|for|to)\s+(.+?)(?:\s+(?:to|saying|with)\s+.+)?$",
            r"^(?:edit|update|change)\s+(.+?)(?:\s+(?:to|saying|with)\s+.+)?$",
        ]
    for pattern in patterns:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m and m.group(1).strip():
            title = _clean_title(m.group(1))
            if title:
                return title
    return _clean_title(text)


def _task_action(clause: str, risk: dict) -> AgentAction:
    lowered = clause.lower()
    action_type = _task_type(lowered)
    when = parse_when(clause)
    without_time = strip_phrases(clause, when.matched)
    title = _task_title(without_time, action_type)
    due = when.start()

    params: dict = {
        "title": title,
        "due_date": due.date().isoformat() if due else None,
        "external": risk["external"],
        "underspecified": risk["vague"] or not title or title.lower() == without_time.lower(),
        "irreversible_hint": risk["irreversible"],
    }
    if when.at is not None and action_type == "create_task":
        # Google Tasks only stores a due *date*; keep the time visible in the notes.
        params["notes"] = f"Due {when.describe()}"
    if action_type == "change_priority":
        level = next((v for k, v in _PRIORITY_WORDS.items() if re.search(rf"\b{k}\b", lowered)), "High")
        params["priority"] = level
    if action_type == "assign_task":
        m = re.search(r"\bto\s+(.+)$", without_time, flags=re.IGNORECASE)
        params["assignee"] = _cap(m.group(1).strip(" .")) if m else None
        params["underspecified"] = params["underspecified"] or not params["assignee"]
    if action_type == "change_status":
        params["status"] = "In progress" if re.search(r"progress|started", lowered) else "To do"
    if action_type == "edit_description":
        m = re.search(r"\b(?:to|saying|with)\s+[\"“']?(.+?)[\"”']?$", without_time, flags=re.IGNORECASE)
        params["notes"] = m.group(1) if m else None
    if action_type == "change_due_date" and not due:
        params["underspecified"] = True
    return AgentAction(application="tasks", action_type=action_type, description=clause, parameters=params)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _classify_clause(clause: str, ctx: dict) -> AgentAction | None:
    core = _strip_lead_in(clause)
    if not core:
        return None
    risk = {
        "external": _has_any(core, _EXTERNAL_KEYWORDS),
        "vague": _has_any(core, _VAGUE_KEYWORDS),
        "irreversible": _has_any(core, _IRREVERSIBLE_KEYWORDS),
    }
    app = _detect_app(core)
    if app == "tasks":
        return _task_action(core, risk)
    if app == "email":
        return _email_action(core, ctx, risk)
    if app == "calendar":
        return _calendar_action(core, risk)
    return None


def plan(request: str) -> list[AgentAction]:
    """Parses a free-text request into an ordered list of AgentActions."""
    actions: list[AgentAction] = []
    ctx: dict = {"last_attendees": None, "last_event": None}

    for clause in _split_clauses(request):
        action = _classify_clause(clause, ctx)
        if action is None:
            continue
        if action.application == "calendar" and action.action_type == "create_event":
            ctx["last_event"] = action.parameters
            if action.parameters.get("attendees"):
                ctx["last_attendees"] = action.parameters["attendees"]
        actions.append(action)

    return actions
