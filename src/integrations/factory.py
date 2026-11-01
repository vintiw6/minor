"""Integration factory (Sections 22-24): switches mock <-> real per
application through configuration alone. Real mode is only ever attempted
when credentials are actually present; otherwise it transparently falls
back to mock so the project never crashes for lack of API keys.
"""
from __future__ import annotations

from src.integrations.base import BaseIntegration
from src.integrations.mock_calendar import MockCalendarIntegration
from src.integrations.mock_email import MockEmailIntegration
from src.integrations.mock_notion import MockNotionIntegration

_cache: dict[str, BaseIntegration] = {}


def get_integration(application: str) -> BaseIntegration:
    from config import settings

    if application in _cache:
        return _cache[application]

    integration: BaseIntegration
    if application == "notion":
        if settings.integration_mode == "real" and settings.notion_configured:
            try:
                from src.integrations.notion_integration import NotionIntegration

                integration = NotionIntegration()
            except Exception as e:
                print(f"[integrations] Real Notion mode failed ({e}); falling back to mock.")
                integration = MockNotionIntegration()
        else:
            integration = MockNotionIntegration()
    elif application == "email":
        # Real email mode is a documented extension point (Section 24) —
        # not implemented here since it requires OAuth, which must never
        # block the rest of the project. Mock is always used for now.
        integration = MockEmailIntegration()
    elif application == "calendar":
        integration = MockCalendarIntegration()
    else:
        raise ValueError(f"Unknown application '{application}'")

    _cache[application] = integration
    return integration


def reset_cache() -> None:
    _cache.clear()
