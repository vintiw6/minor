"""Integration factory (Sections 22-24): switches mock <-> real per
application through configuration alone. Real mode (your Google account:
Gmail drafts, Google Calendar, Google Tasks) is only attempted when
INTEGRATION_MODE=real AND you've signed in with `python run.py google-auth`;
otherwise — or if the Google client fails to start — it transparently falls
back to mock so the project never crashes for lack of credentials.
"""
from __future__ import annotations

from src.integrations.base import BaseIntegration
from src.integrations.mock_calendar import MockCalendarIntegration
from src.integrations.mock_email import MockEmailIntegration
from src.integrations.mock_tasks import MockTasksIntegration

_MOCKS = {
    "email": MockEmailIntegration,
    "calendar": MockCalendarIntegration,
    "tasks": MockTasksIntegration,
}

_cache: dict[tuple[str, bool], BaseIntegration] = {}
last_errors: dict[str, str] = {}  # why real mode fell back to mock, per app (shown in the UI)


def _real(application: str) -> BaseIntegration:
    if application == "email":
        from src.integrations.gmail_drafts import GmailDraftIntegration
        return GmailDraftIntegration()
    if application == "calendar":
        from src.integrations.google_calendar import GoogleCalendarIntegration
        return GoogleCalendarIntegration()
    from src.integrations.google_tasks import GoogleTasksIntegration
    return GoogleTasksIntegration()


def get_integration(application: str) -> BaseIntegration:
    from config import settings

    if application not in _MOCKS:
        raise ValueError(f"Unknown application '{application}'")

    use_real = settings.use_real_google
    key = (application, use_real)
    if key in _cache:
        return _cache[key]

    integration: BaseIntegration
    if use_real:
        try:
            integration = _real(application)
            last_errors.pop(application, None)
        except Exception as e:
            print(f"[integrations] Real {application} mode failed ({e}); falling back to mock.")
            last_errors[application] = str(e)
            integration = _MOCKS[application]()
    else:
        integration = _MOCKS[application]()

    _cache[key] = integration
    return integration


def reset_cache() -> None:
    _cache.clear()
    last_errors.clear()
