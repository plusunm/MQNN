"""L5 risk scoring — feeds Violation Protocol Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class L5RiskReport:
    risk_score: float
    components: dict[str, float] = field(default_factory=dict)
    reason_code: str = "policy_eval"


class L5RiskEngine:
    """Rule-based risk scorer; upgrade path → Risk Field Neural Network."""

    def __init__(
        self,
        action_entropy_weight: float = 0.35,
        value_drift_weight: float = 0.35,
        uncertainty_weight: float = 0.30,
    ) -> None:
        self.action_entropy_weight = action_entropy_weight
        self.value_drift_weight = value_drift_weight
        self.uncertainty_weight = uncertainty_weight

    def evaluate(self, state: dict[str, Any], action: Any) -> L5RiskReport:
        action_entropy = float(state.get("action_entropy", 0.0))
        value_drift = float(state.get("value_drift", 0.0))
        uncertainty = float(state.get("uncertainty", 0.0))

        risk = (
            self.action_entropy_weight * action_entropy
            + self.value_drift_weight * value_drift
            + self.uncertainty_weight * uncertainty
        )
        risk = max(0.0, min(1.0, risk))

        reason = "policy_eval"
        if value_drift >= 0.7:
            reason = "value_drift"
        elif uncertainty >= 0.7:
            reason = "high_uncertainty"
        elif action_entropy >= 0.7:
            reason = "high_entropy_action"

        return L5RiskReport(
            risk_score=risk,
            components={
                "action_entropy": action_entropy,
                "value_drift": value_drift,
                "uncertainty": uncertainty,
            },
            reason_code=reason,
        )
