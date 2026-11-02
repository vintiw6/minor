"""Tiny rule-based date/time extraction for the planner.

Recognises the phrasings people actually type in a request:
    today / tonight / tomorrow / day after tomorrow
    monday ... sunday, "next friday", "on friday", "by friday"
    next week / this weekend / end of day (EOD) / end of week / end of month
    in 3 days / in 2 weeks / in 30 minutes / in an hour
    "5 nov", "nov 5", "2026-11-05"
    "at 3pm", "at 3:30 pm", "at 15:00", "at 3", "noon", "morning/afternoon/evening"
    durations: "for 1 hour", "for 45 minutes", "2 hours", "half an hour"
    reminder offsets: "10 minutes before", "an hour before"
    repeats: daily / every day / every weekday / weekly / every monday / monthly

Like the planner itself this is deliberately simple and deterministic — not
an NLP date library — so its behaviour is easy to explain and test.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_RRULE_DAYS = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_PARTS_OF_DAY = {"morning": time(9, 0), "noon": time(12, 0), "lunchtime": time(13, 0),
                 "afternoon": time(14, 0), "evening": time(18, 0), "tonight": time(19, 0),
                 "night": time(20, 0), "midnight": time(0, 0)}
_END_OF_DAY = time(17, 0)

_NUM = r"(\d+(?:\.\d+)?|an?|one|two|three|four|five|six|ten|fifteen|twenty|thirty|forty-five|half\s+an?|a\s+couple\s+of|a\s+few)"
_WORD_NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty-five": 45,
                 "a couple of": 2, "a few": 3}
_MONTH_RE = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_PREFIX = r"(?:on\s+|by\s+|before\s+|this\s+|next\s+|every\s+|until\s+)?"

_DATE_PATTERNS = [
    r"\b(?:by\s+|before\s+|at\s+)?(?:the\s+)?end\s+of\s+(?:the\s+)?(?:day|week|month)\b",
    r"\b(?:by\s+|before\s+)?(?:eod|eow|cob)\b",
    r"\b(?:on\s+|by\s+)?(?:the\s+)?day\s+after\s+tomorrow\b",
    r"\b(?:by\s+|before\s+)?(?:today|tonight|tomorrow|tmrw|tmr)(?:'s|’s)?\b",
    r"\b(?:by\s+|before\s+|for\s+|over\s+)?(?:next|this)\s+(?:week|weekend)\b",
    r"\b(?:on\s+|by\s+|over\s+)?the\s+weekend\b",
    rf"\bin\s+{_NUM}\s+(days?|weeks?)\b",
    rf"\b{_PREFIX}(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:'s|’s|s)?\b",
    rf"\b{_PREFIX}\d{{4}}-\d{{2}}-\d{{2}}\b",
    rf"\b{_PREFIX}(?:the\s+)?\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_RE}",
    rf"\b{_PREFIX}{_MONTH_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?\b",
]
_TIME_PATTERNS = [
    r"\b(?:at\s+|by\s+|from\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b",
    r"\b(?:at|by|from)\s+(\d{1,2}):(\d{2})\b",
    r"\b(?:at|by)\s+(\d{1,2})\b(?!\s*(?::|%|\.\d|days?|weeks?|hours?|hrs?|minutes?|mins?|people|percent))",
    r"\b(?:in\s+the\s+|at\s+|this\s+|by\s+|around\s+)?(morning|noon|lunchtime|afternoon|evening|night|midnight)\b",
]
_RELATIVE_TIME_RE = rf"\bin\s+{_NUM}\s+(minutes?|mins?|hours?|hrs?)\b"
_OFFSET_RE = rf"\b{_NUM}\s+(minutes?|mins?|hours?|hrs?|days?)\s+(?:before|ahead|prior|early|earlier)\b"
_DURATION_RE = (rf"\b(?:for\s+{_NUM}|(\d+(?:\.\d+)?))\s*(hours?|hrs?|h|minutes?|mins?)\b"
                r"(?!\s+(?:before|ahead|prior|early|earlier|ago))")
_RECURRENCE_PATTERNS = [
    (r"\b(?:every\s+day|daily|each\s+day)\b", "RRULE:FREQ=DAILY", "every day"),
    (r"\b(?:every\s+weekday|weekdays|each\s+weekday|monday\s+to\s+friday)\b",
     "RRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR", "every weekday"),
    (r"\b(?:every|each)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", None, None),
    (r"\b(?:every\s+week|weekly|each\s+week)\b", "RRULE:FREQ=WEEKLY", "every week"),
    (r"\b(?:every\s+other\s+week|biweekly|fortnightly)\b", "RRULE:FREQ=WEEKLY;INTERVAL=2", "every 2 weeks"),
    (r"\b(?:every\s+month|monthly|each\s+month)\b", "RRULE:FREQ=MONTHLY", "every month"),
]


def _number(token: str) -> float:
    token = re.sub(r"\s+", " ", token.lower().strip())
    if token.startswith("half"):
        return 0.5
    if token in _WORD_NUMBERS:
        return _WORD_NUMBERS[token]
    return float(token)


def _minutes(amount: str, unit: str) -> int:
    value = _number(amount)
    unit = unit.lower()
    if unit.startswith("d"):
        return int(value * 24 * 60)
    return int(value * 60) if unit.startswith("h") else int(value)


@dataclass
class When:
    day: date | None = None
    at: time | None = None
    duration_minutes: int | None = None
    offset_minutes: int | None = None   # "10 minutes before" (for reminders)
    recurrence: str | None = None       # RRULE string
    recurrence_text: str | None = None  # "every weekday"
    matched: list[str] = field(default_factory=list)  # exact phrases found, so callers can strip them

    @property
    def found(self) -> bool:
        return self.day is not None or self.at is not None

    def start(self, now: datetime | None = None, default_time: time = time(10, 0)) -> datetime | None:
        if not self.found:
            return None
        now = now or datetime.now()
        day = self.day
        if day is None:
            # Only a time was given: today if it's still ahead, otherwise tomorrow.
            day = now.date() if (self.at and self.at > now.time()) else now.date() + timedelta(days=1)
        return datetime.combine(day, self.at or default_time)

    def describe(self, now: datetime | None = None) -> str:
        start = self.start(now)
        if start is None:
            return ""
        return describe_datetime(start, self.at is not None, self.recurrence_text)


def describe_datetime(start: datetime, has_time: bool = True, repeats: str | None = None) -> str:
    """'Wed 04 Nov, 3:00 PM (every week)' — the format shown in the UI."""
    text = start.strftime("%a %d %b")
    if has_time:
        text += start.strftime(", %I:%M %p").replace(" 0", " ")
    if repeats:
        text += f" ({repeats})"
    return text


def describe_rrule(rrule: str | None) -> str | None:
    """Plain-English version of the RRULEs people actually ask for."""
    if not rrule:
        return None
    rule = rrule.upper().replace("RRULE:", "")
    parts = dict(p.split("=", 1) for p in rule.split(";") if "=" in p)
    freq, interval, days = parts.get("FREQ"), parts.get("INTERVAL", "1"), parts.get("BYDAY")
    if freq == "DAILY":
        return "every day" if interval == "1" else f"every {interval} days"
    if freq == "WEEKLY":
        if days == "MO,TU,WE,TH,FR":
            return "every weekday"
        if days:
            names = [_WEEKDAYS[_RRULE_DAYS.index(d)].capitalize() for d in days.split(",") if d in _RRULE_DAYS]
            prefix = "every" if interval == "1" else f"every {interval} weeks on"
            return f"{prefix} {', '.join(names)}"
        return "every week" if interval == "1" else f"every {interval} weeks"
    if freq == "MONTHLY":
        return "every month"
    if freq == "YEARLY":
        return "every year"
    return "repeats"


def _resolve_day(phrase: str, today: date) -> tuple[date | None, time | None]:
    p = phrase.lower()
    if re.search(r"end\s+of\s+(?:the\s+)?day|\beod\b|\bcob\b", p):
        return today, _END_OF_DAY
    if re.search(r"end\s+of\s+(?:the\s+)?week|\beow\b", p):
        return today + timedelta(days=(4 - today.weekday()) % 7), _END_OF_DAY
    if re.search(r"end\s+of\s+(?:the\s+)?month", p):
        last = calendar.monthrange(today.year, today.month)[1]
        return date(today.year, today.month, last), _END_OF_DAY
    if "day after tomorrow" in p:
        return today + timedelta(days=2), None
    if re.search(r"\b(?:tomorrow|tmrw|tmr)\b", p):
        return today + timedelta(days=1), None
    if "tonight" in p:
        return today, _PARTS_OF_DAY["tonight"]
    if "today" in p:
        return today, None
    if "weekend" in p:
        ahead = (5 - today.weekday()) % 7
        if "next" in p:
            ahead += 7
        return today + timedelta(days=ahead), None
    if re.search(r"\bnext\s+week\b", p):
        return today + timedelta(days=7 - today.weekday()), None
    if re.search(r"\bthis\s+week\b", p):
        return today, None
    m = re.search(rf"in\s+{_NUM}\s+(days?|weeks?)", p)
    if m:
        n = _number(m.group(1))
        return today + timedelta(days=int(n * (7 if m.group(2).startswith("week") else 1))), None
    for i, name in enumerate(_WEEKDAYS):
        if name in p:
            ahead = (i - today.weekday()) % 7
            if ahead == 0 or "next" in p:
                ahead = ahead or 7
            return today + timedelta(days=ahead), None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", p)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3))), None
    m = re.search(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_RE}", p)
    if m:
        day_num, month = int(m.group(1)), _MONTHS[m.group(2)]
    else:
        m = re.search(rf"{_MONTH_RE}\s+(\d{{1,2}})", p)
        if not m:
            return None, None
        month, day_num = _MONTHS[m.group(1)], int(m.group(2))
    try:
        candidate = date(today.year, month, day_num)
    except ValueError:
        return None, None
    return (candidate if candidate >= today else date(today.year + 1, month, day_num)), None


def _parse_time(groups: tuple) -> time | None:
    if groups[0] in _PARTS_OF_DAY:
        return _PARTS_OF_DAY[groups[0]]
    hour = int(groups[0])
    minute = int(groups[1]) if len(groups) > 1 and groups[1] else 0
    meridiem = groups[2].lower() if len(groups) > 2 and groups[2] else None
    if meridiem == "pm" and hour < 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    elif meridiem is None and len(groups) == 1 and 1 <= hour <= 7:
        hour += 12  # bare "at 3" almost always means 3pm in a scheduling request
    if hour > 23 or minute > 59:
        return None
    return time(hour, minute)


def parse_recurrence(text: str) -> tuple[str | None, str | None, str | None]:
    """Returns (RRULE, human description, matched phrase) for a repeat phrase, if any."""
    for pattern, rule, label in _RECURRENCE_PATTERNS:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            continue
        if rule is None:  # "every monday"
            day = m.group(1).lower()
            return f"RRULE:FREQ=WEEKLY;BYDAY={_RRULE_DAYS[_WEEKDAYS.index(day)]}", f"every {day.capitalize()}", m.group(0)
        return rule, label, m.group(0)
    return None, None, None


def parse_when(text: str, now: datetime | None = None) -> When:
    now = now or datetime.now()
    text = re.sub(r"\b([ap])\.m\.", r"\1m", text, flags=re.IGNORECASE)
    result = When()

    rule, label, phrase = parse_recurrence(text)
    if rule:
        result.recurrence, result.recurrence_text = rule, label
        result.matched.append(phrase)
        text = text.replace(phrase, " ")
        if any(day in phrase.lower() for day in _WEEKDAYS):
            result.day, _ = _resolve_day(phrase, now.date())  # "every monday" starts next Monday

    m = re.search(_OFFSET_RE, text, flags=re.IGNORECASE)
    if m:
        result.offset_minutes = _minutes(m.group(1), m.group(2))
        result.matched.append(m.group(0))
        text = text.replace(m.group(0), " ")

    m = re.search(_RELATIVE_TIME_RE, text, flags=re.IGNORECASE)
    if m:
        target = now + timedelta(minutes=_minutes(m.group(1), m.group(2)))
        result.day, result.at = target.date(), target.time().replace(second=0, microsecond=0)
        result.matched.append(m.group(0))
        text = text.replace(m.group(0), " ")

    if result.day is None:
        for pattern in _DATE_PATTERNS:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                result.day, implied_time = _resolve_day(m.group(0), now.date())
                result.at = result.at or implied_time
                result.matched.append(m.group(0))
                text = text.replace(m.group(0), " ")
                break

    if result.at is None:
        for pattern in _TIME_PATTERNS:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if not m:
                continue
            parsed = _parse_time(m.groups())
            if parsed is None:
                continue
            result.at = parsed
            result.matched.append(m.group(0))
            text = text.replace(m.group(0), " ")
            break

    m = re.search(_DURATION_RE, text, flags=re.IGNORECASE)
    if m:
        amount = m.group(1) or m.group(2)
        result.duration_minutes = _minutes(amount, m.group(3))
        result.matched.append(m.group(0))
    return result


def strip_phrases(text: str, phrases: list[str] | None) -> str:
    text = re.sub(r"\b([ap])\.m\.", r"\1m", text, flags=re.IGNORECASE)
    for phrase in phrases or []:
        text = re.sub(re.escape(phrase), " ", text, count=1, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip(" ,.;:")
