import pytest

from src.agent.action import AgentAction
from src.integrations.mock_calendar import MockCalendarIntegration
from src.integrations.mock_email import MockEmailIntegration
from src.integrations.mock_notion import MockNotionIntegration


@pytest.fixture(autouse=True)
def isolate_mock_state(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)


def test_mock_email_execute_succeeds():
    integration = MockEmailIntegration()
    action = AgentAction(application="email", action_type="send_email_internal",
                          description="Send status update", parameters={"to": ["a@b.com"]})
    result = integration.execute(action)
    assert result.success is True
    assert result.mode == "mock"
    assert result.application == "email"


def test_mock_calendar_execute_succeeds():
    integration = MockCalendarIntegration()
    action = AgentAction(application="calendar", action_type="create_event",
                          description="Team sync", parameters={"attendees": ["a", "b"]})
    result = integration.execute(action)
    assert result.success is True


def test_mock_notion_execute_succeeds_and_persists(tmp_path, monkeypatch):
    from config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    integration = MockNotionIntegration()
    action = AgentAction(application="notion", action_type="create_task",
                          description="Prep slides", parameters={"title": "Prep slides"})
    result = integration.execute(action)
    assert result.success is True
    assert len(integration.store.all()) == 1
