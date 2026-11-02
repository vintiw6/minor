"""Heuristic feature estimation for the cross-app AGENT.

The trained ML model only ever sees the four numeric features
(reversibility, third_party_visibility, stakes, ambiguity). But when the
agent plans a *new* action from a free-text user request, nothing has
labeled those features yet — something has to estimate them first. That is
this module's job: it is a deterministic, explainable heuristic (Section 20:
"a rule-based action planner is acceptable for the initial version"), kept
completely separate from the learned policy model so the ML component can
later be swapped or retrained without touching this estimator.

The base table is derived directly from the hand-designed action catalog
(src/data/actions.py) by averaging feature values per (application,
action_type), so there is a single source of truth for "what a typical
send_email looks like" rather than a second hard-coded copy. Parameter-based
adjustments then nudge the estimate for the specifics of one request (e.g.
an external recipient raises visibility and stakes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from src.data.schema import FEATURE_NAMES

DEFAULT_UNKNOWN_FEATURES = {
    "reversibility": 1,
    "third_party_visibility": 1,
    "stakes": 1,
    "ambiguity": 1,
}  # Conservative (medium/medium) fallback for action types never seen before.


@lru_cache(maxsize=1)
def _base_table() -> dict[tuple[str, str], dict[str, int]]:
    from src.data.actions import get_actions

    df = pd.DataFrame([a.model_dump() for a in get_actions()])
    grouped = df.groupby(["application", "action_type"])[FEATURE_NAMES].mean().round().astype(int)
    return {idx: row.to_dict() for idx, row in grouped.iterrows()}


@dataclass
class FeatureEstimate:
    reversibility: int
    third_party_visibility: int
    stakes: int
    ambiguity: int
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "reversibility": self.reversibility,
            "third_party_visibility": self.third_party_visibility,
            "stakes": self.stakes,
            "ambiguity": self.ambiguity,
        }


def _clip(v: int) -> int:
    return max(0, min(2, v))


def estimate_features(application: str, action_type: str, parameters: dict | None = None) -> FeatureEstimate:
    parameters = parameters or {}
    table = _base_table()
    base = table.get((application, action_type))
    notes = []
    if base is None:
        base = dict(DEFAULT_UNKNOWN_FEATURES)
        notes.append(
            f"No prior examples of {application}/{action_type}; using conservative default."
        )

    rev, vis, stakes, amb = base["reversibility"], base["third_party_visibility"], base["stakes"], base["ambiguity"]

    is_external = bool(parameters.get("external"))
    if is_external:
        if vis < 2:
            vis = 2
            notes.append("Recipient/attendee is external -> raised third-party visibility to High.")
        if stakes < 1:
            stakes = 1
            notes.append("External party involved -> raised stakes to at least Medium.")

    recipients = parameters.get("recipients") or parameters.get("attendees") or []
    if isinstance(recipients, (list, tuple)) and len(recipients) >= 5:
        vis = _clip(vis + 1)
        notes.append(f"Large recipient/attendee list ({len(recipients)}) -> raised visibility.")

    if parameters.get("is_draft"):
        rev = 2
        vis = 0
        notes.append("Action is a draft only (not sent/executed) -> High reversibility, Low visibility.")

    if parameters.get("underspecified") or parameters.get("vague"):
        amb = _clip(amb + 1)
        notes.append("Request left key details unspecified -> raised ambiguity.")

    if parameters.get("bulk"):
        stakes = _clip(stakes + 1)
        notes.append("Acts on several items at once (e.g. all events on a day) -> raised stakes.")

    if parameters.get("irreversible_hint"):
        rev = 0
        notes.append("Action explicitly flagged as irreversible (e.g. permanent delete).")

    return FeatureEstimate(
        reversibility=_clip(rev),
        third_party_visibility=_clip(vis),
        stakes=_clip(stakes),
        ambiguity=_clip(amb),
        notes=notes,
    )
