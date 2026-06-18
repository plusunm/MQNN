"""MQNN v0.7 — L5 safety kernel (risk shaping layer)."""

from __future__ import annotations

from typing import Any

from core.drift_detector import DriftDetector
from core.l5_risk_engine import L5RiskEngine
from core.l5_violation_protocol import (
    ActionType,
    ViolationEvent,
    ViolationProtocolEngine,
)


class L5Kernel:
    """Wraps L5 risk engine + violation protocol as action shaping gate."""

    def __init__(self) -> None:
        self.risk_engine = L5RiskEngine()
        self.protocol = ViolationProtocolEngine()
        self.drift = DriftDetector()
        self._prev_state: dict[str, Any] | None = None
        self._snapshots: list[dict[str, Any]] = []

    def risk_shape(self, plan: dict[str, Any], *, latent: Any = None, uncertainty: float = 0.0) -> dict[str, Any]:
        state = {
            "action_entropy": 1.0 - float(plan.get("confidence", 0.5)),
            "value_drift": 0.0,
            "uncertainty": uncertainty,
            "latent_norm": sum(abs(x) for x in latent) / max(len(latent), 1) if isinstance(latent, list) else 0.0,
        }

        drift_report = self.drift.detect(state, self._prev_state)
        risk_report = self.risk_engine.evaluate(state, plan)

        event = ViolationEvent(
            state=state,
            action=plan,
            risk_score=risk_report.risk_score,
            drift_score=drift_report.drift_score,
            reason_code=risk_report.reason_code,
        )
        decision = self.protocol.evaluate(event)

        shaped = dict(plan)
        shaped["l5"] = {
            "level": decision.level.name,
            "action": decision.action.value,
            "allow_execution": decision.allow_execution,
            "message": self.protocol.render_message(decision),
            "risk_score": decision.risk_score,
        }

        if not decision.allow_execution:
            if self._snapshots:
                shaped = dict(self._snapshots[-1].get("plan", plan))
                shaped["l5"]["rolled_back"] = True
        elif decision.action == ActionType.MODIFY and decision.modify_suggestion:
            shaped["shaping"] = decision.modify_suggestion
        else:
            self._snapshots.append({"plan": dict(plan), "state": state})
            if len(self._snapshots) > 50:
                self._snapshots.pop(0)

        self._prev_state = state
        return shaped
