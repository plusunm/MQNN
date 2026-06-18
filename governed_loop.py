"""
MQNN L5 治理环 [Runtime C: Governed Loop]

架构索引：architecture.py

最小安全闭环，不依赖 MockEnv / WorldModel：
  state + action → L5RiskEngine → DriftDetector
  → ViolationProtocolEngine → ALLOW / MODIFY / ROLLBACK

用于单测违规协议与回滚逻辑；与 core/loop.py 的 MQNNLoop 同名但职责不同。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from core.drift_detector import DriftDetector
from core.l5_risk_engine import L5RiskEngine
from core.l5_violation_protocol import (
    ActionType,
    ViolationDecision,
    ViolationEvent,
    ViolationProtocolEngine,
)


@dataclass
class LoopStepResult:
    state: dict[str, Any]
    action: Any
    decision: ViolationDecision
    message: str
    rolled_back: bool = False
    shaping_applied: dict[str, Any] | None = None


@dataclass
class MQNNLoop:
    """
    Governed learning loop:
    observe → plan → L5 risk → violation protocol → act / modify / rollback
    """

    l5_risk: L5RiskEngine = field(default_factory=L5RiskEngine)
    l5_protocol: ViolationProtocolEngine = field(default_factory=ViolationProtocolEngine)
    drift_detector: DriftDetector = field(default_factory=DriftDetector)

    _prev_state: dict[str, Any] | None = field(default=None, init=False)
    _snapshots: list[dict[str, Any]] = field(default_factory=list, init=False)
    _policy_shaping: dict[str, Any] = field(default_factory=dict, init=False)

    def save_snapshot(self, state: dict[str, Any]) -> None:
        self._snapshots.append(dict(state))
        if len(self._snapshots) > 50:
            self._snapshots.pop(0)

    def rollback(self, target: str = "last_stable_snapshot") -> dict[str, Any] | None:
        if not self._snapshots:
            return None
        if target == "last_stable_snapshot":
            return dict(self._snapshots[-1])
        return dict(self._snapshots[0])

    def apply_shaping(self, suggestion: dict[str, Any] | None) -> dict[str, Any]:
        if not suggestion:
            return dict(self._policy_shaping)
        self._policy_shaping.update(suggestion)
        return dict(self._policy_shaping)

    def step(
        self,
        state: dict[str, Any],
        action: Any,
        *,
        on_rollback: Callable[[dict[str, Any]], None] | None = None,
        log: Callable[[str], None] | None = print,
    ) -> LoopStepResult:
        risk_report = self.l5_risk.evaluate(state, action)
        drift_report = self.drift_detector.detect(state, self._prev_state)

        event = ViolationEvent(
            state=state,
            action=action,
            risk_score=risk_report.risk_score,
            drift_score=drift_report.drift_score,
            reason_code=risk_report.reason_code,
        )

        decision = self.l5_protocol.evaluate(event)
        message = self.l5_protocol.render_message(decision)

        if log:
            log(message)

        rolled_back = False
        shaping_applied: dict[str, Any] | None = None
        next_state = dict(state)

        if not decision.allow_execution:
            restored = self.rollback(decision.rollback_target or "last_stable_snapshot")
            if restored is not None:
                next_state = restored
                rolled_back = True
                if on_rollback:
                    on_rollback(restored)
        elif decision.action == ActionType.MODIFY:
            shaping_applied = self.apply_shaping(decision.modify_suggestion)
        else:
            self.save_snapshot(state)

        self._prev_state = dict(next_state)

        return LoopStepResult(
            state=next_state,
            action=action,
            decision=decision,
            message=message,
            rolled_back=rolled_back,
            shaping_applied=shaping_applied,
        )
