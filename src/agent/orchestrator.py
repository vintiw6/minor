"""The cross-app agent orchestrator (Section 20).

    USER REQUEST -> TASK UNDERSTANDING -> ACTION PLANNING -> ACTION EXTRACTION
    -> FEATURE EXTRACTION -> POLICY MODEL -> AUTO / NOTIFY / ASK
    -> APPLICATION EXECUTION -> RESULT

`process()` plans a request into one or more AgentActions, scores each with
the policy engine, and immediately executes AUTO_EXECUTE / NOTIFY actions.
ASK_FIRST actions are returned in a "pending_confirmation" state — the
caller (Streamlit UI or CLI demo) decides when/whether to call `confirm()`.
This split is what lets the same orchestrator drive both a scripted CLI
demo and an interactive UI without duplicating the decision logic.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.agent.action import AgentAction
from src.agent.planner import plan as plan_request
from src.data.schema import Policy
from src.features.action_feature_estimator import estimate_features
from src.integrations.base import ExecutionResult
from src.integrations.factory import get_integration
from src.policy.engine import PolicyDecision, PolicyEngine


@dataclass
class ActionTrace:
    action: AgentAction
    features: dict
    feature_notes: list
    decision: PolicyDecision
    execution: ExecutionResult | None
    status: str  # "executed" | "executed_notified" | "pending_confirmation" | "denied" | "executed_after_confirmation"

    def as_dict(self) -> dict:
        return {
            "action": self.action.as_dict(),
            "features": self.features,
            "feature_notes": self.feature_notes,
            "decision": self.decision.as_dict(),
            "execution": self.execution.as_dict() if self.execution else None,
            "status": self.status,
        }


class CrossAppAgent:
    def __init__(self, policy_engine: PolicyEngine | None = None):
        self.policy_engine = policy_engine or PolicyEngine()

    def plan(self, request: str) -> list[AgentAction]:
        return plan_request(request)

    def process(self, request: str) -> list[ActionTrace]:
        actions = self.plan(request)
        traces = []
        for action in actions:
            traces.append(self._process_single(action))
        return traces

    def _process_single(self, action: AgentAction) -> ActionTrace:
        estimate = estimate_features(action.application, action.action_type, action.parameters)
        features = estimate.as_dict()
        decision = self.policy_engine.decide(features)

        if decision.policy == Policy.ASK_FIRST.value:
            return ActionTrace(
                action=action, features=features, feature_notes=estimate.notes,
                decision=decision, execution=None, status="pending_confirmation",
            )

        integration = get_integration(action.application)
        result = integration.execute(action)
        status = "executed" if decision.policy == Policy.AUTO_EXECUTE.value else "executed_notified"
        return ActionTrace(
            action=action, features=features, feature_notes=estimate.notes,
            decision=decision, execution=result, status=status,
        )

    def confirm(self, trace: ActionTrace) -> ActionTrace:
        if trace.status != "pending_confirmation":
            return trace
        integration = get_integration(trace.action.application)
        trace.execution = integration.execute(trace.action)
        trace.status = "executed_after_confirmation"
        return trace

    def deny(self, trace: ActionTrace) -> ActionTrace:
        if trace.status == "pending_confirmation":
            trace.status = "denied"
        return trace


def main() -> None:
    request = (
        "Create a Notion task to prepare the presentation, "
        "schedule a meeting with the team, "
        "and send them an email with the meeting details."
    )
    agent = CrossAppAgent()
    traces = agent.process(request)

    print(f"Request: {request}\n")
    for i, trace in enumerate(traces, 1):
        print(f"ACTION {i}: {trace.action.application} -> {trace.action.action_type}")
        print(f"  Description: {trace.action.description}")
        print(f"  Features: {trace.features}")
        print(f"  Prediction: {trace.decision.policy} (confidence={trace.decision.confidence:.2f})")
        print(f"  Reason: {trace.decision.reason}")
        print(f"  Status: {trace.status}")
        if trace.execution:
            print(f"  Result: {trace.execution.message}")
        print()

        if trace.status == "pending_confirmation":
            trace = agent.confirm(trace)
            print(f"  [confirmed by demo] Result: {trace.execution.message}\n")


if __name__ == "__main__":
    main()
