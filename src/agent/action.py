"""The standard internal action representation (Section 21).

Every integration converts its native operation into an `AgentAction`, and
every planned action flows through this same shape regardless of which
application it targets. This is what makes cross-app comparison possible:
the policy engine and evaluation code never need to know that "notion" and
"email" are different products, only that they produce `AgentAction`s with
the same four fields.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentAction:
    application: str  # "email" | "calendar" | "notion"
    action_type: str  # e.g. "send_email", "create_event", "create_task"
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    action_id: str = field(default_factory=lambda: f"act_{uuid.uuid4().hex[:8]}")

    def as_dict(self) -> dict:
        return {
            "action_id": self.action_id,
            "application": self.application,
            "action_type": self.action_type,
            "description": self.description,
            "parameters": self.parameters,
        }
