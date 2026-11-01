"""Baseline delegation policies (Section 26), used as comparison points for
the learned policy in the experiment framework.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.data.schema import Policy
from src.policy.engine import PolicyEngine


@dataclass
class BaselineDecision:
    policy: str
    reason: str


class AlwaysAskPolicy:
    name = "always_ask"

    def decide(self, features: dict) -> BaselineDecision:
        return BaselineDecision(Policy.ASK_FIRST.value, "Baseline: every action requires confirmation.")


class AlwaysAutoPolicy:
    name = "always_auto"

    def decide(self, features: dict) -> BaselineDecision:
        return BaselineDecision(Policy.AUTO_EXECUTE.value, "Baseline: every action executes automatically.")


class LearnedPolicyWrapper:
    """Adapts PolicyEngine to the same `decide(features) -> BaselineDecision`
    interface as the fixed baselines, so all three can be compared uniformly.
    """

    name = "learned_policy"

    def __init__(self, engine: PolicyEngine | None = None):
        self.engine = engine or PolicyEngine()

    def decide(self, features: dict) -> BaselineDecision:
        d = self.engine.decide(features)
        return BaselineDecision(d.policy, d.reason)


def get_all_policies(engine: PolicyEngine | None = None) -> list:
    return [AlwaysAskPolicy(), AlwaysAutoPolicy(), LearnedPolicyWrapper(engine)]
