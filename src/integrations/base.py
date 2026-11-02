"""Abstract integration interfaces (Section 22).

    BaseIntegration
        ├── BaseEmailIntegration
        ├── BaseCalendarIntegration
        └── BaseTaskIntegration
                └── (Google Tasks is one concrete implementation; another task
                    tracker can be added by subclassing BaseTaskIntegration
                    without touching the agent or ML pipeline.)

Every concrete integration (mock or real) implements `execute()` and
returns an `ExecutionResult`. The agent never talks to a mock/real API
directly — only through this interface — so swapping mock <-> real is a
config change, not a code change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.agent.action import AgentAction


@dataclass
class ExecutionResult:
    success: bool
    action_id: str
    application: str
    action_type: str
    message: str
    mode: str  # "mock" | "real"
    executed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "success": self.success,
            "action_id": self.action_id,
            "application": self.application,
            "action_type": self.action_type,
            "message": self.message,
            "mode": self.mode,
            "executed_at": self.executed_at,
            "details": self.details,
        }


class BaseIntegration(ABC):
    application: str = "base"
    mode: str = "mock"

    @abstractmethod
    def execute(self, action: AgentAction) -> ExecutionResult:
        ...

    def supports(self, action_type: str) -> bool:
        return True


class BaseEmailIntegration(BaseIntegration):
    application = "email"


class BaseCalendarIntegration(BaseIntegration):
    application = "calendar"


class BaseTaskIntegration(BaseIntegration):
    application = "tasks"
