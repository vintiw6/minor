"""Canonical data schema for the Cross-App Task Delegation project.

This is the single source of truth for:
  * the three application domains
  * the three delegation policies
  * the four interpretable action features and their 0/1/2 encoding
  * the Action record and PreferenceResponse record shapes

Every other module (dataset generation, validation, EDA, ML, policy engine,
agent) should import these definitions rather than re-declaring them.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Application(str, Enum):
    EMAIL = "email"
    CALENDAR = "calendar"
    TASKS = "tasks"  # Google Tasks (replaced Notion)


class Policy(str, Enum):
    AUTO_EXECUTE = "AUTO_EXECUTE"
    NOTIFY = "NOTIFY"
    ASK_FIRST = "ASK_FIRST"


# Canonical, ordered list of policy labels. Used to fix label order for
# scikit-learn (LabelEncoder / class ordering) and for chart axes.
POLICY_ORDER = [Policy.AUTO_EXECUTE.value, Policy.NOTIFY.value, Policy.ASK_FIRST.value]


class DataSource(str, Enum):
    """Marks whether a preference record is real participant data or
    generated for pipeline development. See docs/RESEARCH_INTEGRITY.md.
    """

    SYNTHETIC = "SYNTHETIC"
    REAL = "REAL"


# ---------------------------------------------------------------------------
# Feature encoding
# ---------------------------------------------------------------------------
# All four features share the same interpretable 3-point ordinal scale:
#   0 = Low, 1 = Medium, 2 = High
# The meaning of "low/medium/high" is feature-specific and documented below
# and in docs/FEATURE_DEFINITIONS.md. This mapping must stay in sync with
# that document.

FEATURE_LEVELS = {0: "Low", 1: "Medium", 2: "High"}
FEATURE_NAMES = ["reversibility", "third_party_visibility", "stakes", "ambiguity"]

FEATURE_DESCRIPTIONS = {
    "reversibility": (
        "How easily the action's effects can be undone. "
        "0=Low reversibility (hard/impossible to undo, e.g. a sent email), "
        "1=Medium (undoable with some effort/visible trace, e.g. editing a shared doc), "
        "2=High reversibility (trivially undoable, e.g. archiving, moving a personal reminder)."
    ),
    "third_party_visibility": (
        "How visible the action is to people other than the user. "
        "0=Low (private, only the user ever sees it), "
        "1=Medium (visible to a small known internal group, e.g. a coworker or team), "
        "2=High (visible to external parties, clients, or a wide audience)."
    ),
    "stakes": (
        "The consequence/importance of the action if it turns out wrong. "
        "0=Low stakes (trivial, easily shrugged off), "
        "1=Medium (some real but recoverable consequence), "
        "2=High stakes (financial, relational, legal, or reputational consequence)."
    ),
    "ambiguity": (
        "How much interpretation/judgment the action required from the request. "
        "0=Low ambiguity (fully specified, one obvious interpretation), "
        "1=Medium (mostly clear, minor judgment calls needed), "
        "2=High ambiguity (under-specified, multiple reasonable interpretations)."
    ),
}


class Action(BaseModel):
    """A single agent-executable action scenario."""

    action_id: str = Field(..., description="Stable unique id, e.g. 'email_003'")
    application: Application
    action_type: str = Field(..., description="e.g. 'send_email', 'create_task'")
    description: str = Field(..., description="Human-readable scenario description")

    reversibility: int = Field(..., ge=0, le=2)
    third_party_visibility: int = Field(..., ge=0, le=2)
    stakes: int = Field(..., ge=0, le=2)
    ambiguity: int = Field(..., ge=0, le=2)

    # Design-time expected policy: the scenario author's a-priori intuition,
    # used only to sanity-check dataset design and as a heuristic fallback.
    # It is NEVER used as the ML ground-truth label — that comes from
    # PreferenceResponse records (synthetic or real participants).
    expected_policy: Optional[Policy] = None
    reasoning: Optional[str] = Field(
        default=None, description="Why this action received these feature values"
    )

    @field_validator("reversibility", "third_party_visibility", "stakes", "ambiguity")
    @classmethod
    def _check_level(cls, v: int) -> int:
        if v not in (0, 1, 2):
            raise ValueError("feature values must be 0 (Low), 1 (Medium), or 2 (High)")
        return v

    def feature_vector(self) -> list[int]:
        return [self.reversibility, self.third_party_visibility, self.stakes, self.ambiguity]


class PreferenceResponse(BaseModel):
    """One participant's (real or synthetic) policy preference for one action."""

    participant_id: str
    action_id: str
    policy_preference: Policy
    reasoning: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    source: DataSource = DataSource.SYNTHETIC

    @field_validator("policy_preference", mode="before")
    @classmethod
    def _normalize_policy(cls, v):
        if isinstance(v, str):
            v = v.strip().upper().replace("-", "_").replace(" ", "_")
        return v
