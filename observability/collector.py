"""MQNN v0.7++ step-level observation collector."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from observability.alerts import Alert, AlertDispatcher, ThresholdRegistry


@dataclass
class StepObservation:
    step: int
    reward: float
    credit_stable: float
    credit_cf: float
    td_credit: float | None
    baseline: float | None
    risk_raw: float
    risk_smoothed: float
    goal: str
    plan_type: str
    action_type: str
    l5_level: str
    evolved: bool
    smoothed_reward: float | None = None


@dataclass
class RecordResult:
    observation: StepObservation
    warnings: list[str] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)


@dataclass
class ObservabilityCollector:
    """Accumulates per-step signals; runs inline anomaly checks on each record."""

    steps: list[StepObservation] = field(default_factory=list)
    alerts: AlertDispatcher = field(default_factory=AlertDispatcher)
    enable_alerts: bool = True

    @property
    def thresholds(self) -> ThresholdRegistry:
        return self.alerts.thresholds

    def record(self, step_index: int, result: Any) -> RecordResult:
        obs = self._build_observation(step_index, result)
        self.steps.append(obs)

        warnings: list[str] = []
        alert_objs: list[Alert] = []
        if self.enable_alerts:
            alert_objs = self.alerts.evaluate(obs, self)
            warnings = [f"[{a.level}] {a.message}" for a in alert_objs]

        return RecordResult(observation=obs, warnings=warnings, alerts=alert_objs)

    def collect(self, step_index: int, result: Any) -> RecordResult:
        """Alias for record — runs observation + anomaly validation."""
        return self.record(step_index, result)

    def record_telemetry(self, tel: dict[str, Any], *, credit: float = 0.0) -> RecordResult:
        """Adapter for MQNN Agent OS telemetry dict."""
        ledger = tel.get("ledger") or {}
        decision = ledger.get("decision_ledger") or {}
        authority = ledger.get("authority_ledger") or {}
        trace = tel.get("planner_trace") or []
        last = trace[-1] if trace else {}
        risk_raw = float(tel.get("l5_risk_raw", tel.get("l5_risk", 0.0)))
        risk_smooth = float(tel.get("l5_risk", risk_raw))

        final = decision.get("final_action") or {}
        plan_type = str(
            authority.get("dominant_source")
            or tel.get("intent_direction")
            or tel.get("arbiter_source")
            or last.get("source", "planner")
        )
        action_type = str(
            final.get("action_id")
            or tel.get("executed_action_id")
            or last.get("action", "")
        )

        obs = StepObservation(
            step=int(tel.get("step", 0)),
            reward=float(tel.get("reward", 0.0)),
            credit_stable=float(credit),
            credit_cf=float(tel.get("credit_cf", credit)),
            td_credit=tel.get("credit_td"),
            baseline=tel.get("credit_baseline"),
            risk_raw=risk_raw,
            risk_smoothed=risk_smooth,
            goal=str(tel.get("mode", "agent_os")),
            plan_type=plan_type,
            action_type=action_type,
            l5_level="BLOCK" if tel.get("l5_allowed") is False else "ALLOW",
            evolved=False,
            smoothed_reward=float(tel.get("reward", 0.0)),
        )
        self.steps.append(obs)

        warnings: list[str] = []
        alert_objs: list[Alert] = []
        if self.enable_alerts:
            alert_objs = self.alerts.evaluate(obs, self)
            warnings = [f"[{a.level}] {a.message}" for a in alert_objs]

        return RecordResult(observation=obs, warnings=warnings, alerts=alert_objs)

    def _build_observation(self, step_index: int, result: Any) -> StepObservation:
        l5 = result.action.get("l5", {}) if isinstance(result.action, dict) else {}
        credit = result.credit if isinstance(result.credit, dict) else {"credit": result.credit}

        return StepObservation(
            step=step_index,
            reward=float(result.reward),
            credit_stable=float(credit.get("credit", 0.0)),
            credit_cf=float(credit.get("cf_credit", credit.get("credit", 0.0))),
            td_credit=credit.get("td_credit"),
            baseline=(result.stability or {}).get("baseline") if result.stability else credit.get("baseline"),
            risk_raw=float(l5.get("risk_raw", l5.get("risk_score", 0.0))),
            risk_smoothed=float(l5.get("risk_score", 0.0)),
            goal=str(result.active_goal.get("goal", "")),
            plan_type=str(result.plan.get("type", "")),
            action_type=str(result.action.get("type", "")),
            l5_level=str(l5.get("level", "")),
            evolved=bool(result.evolved),
            smoothed_reward=(result.stability or {}).get("smoothed_reward") if result.stability else None,
        )

    def is_stagnated(self, window: int | None = None) -> bool:
        w = window or int(self.thresholds.get("stagnation_window"))
        if len(self.steps) < w:
            return False
        rewards = [s.reward for s in self.steps[-w:]]
        mean = sum(rewards) / len(rewards)
        variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
        return variance < float(self.thresholds.get("stagnation_variance"))

    def credit_flow(self) -> dict[str, list[float | int | None]]:
        return {
            "step": [s.step for s in self.steps],
            "reward": [s.reward for s in self.steps],
            "baseline": [s.baseline for s in self.steps],
            "credit_stable": [s.credit_stable for s in self.steps],
            "credit_cf": [s.credit_cf for s in self.steps],
            "td_credit": [s.td_credit for s in self.steps],
            "smoothed_reward": [s.smoothed_reward for s in self.steps],
        }

    def risk_dual_track(self) -> dict[str, list[float | int]]:
        return {
            "step": [s.step for s in self.steps],
            "risk_raw": [s.risk_raw for s in self.steps],
            "risk_smoothed": [s.risk_smoothed for s in self.steps],
        }

    def planner_decisions(self) -> list[dict[str, Any]]:
        graph: list[dict[str, Any]] = []
        for s in self.steps:
            graph.append(
                {
                    "step": s.step,
                    "nodes": [
                        {"id": f"g{s.step}", "type": "goal", "label": s.goal},
                        {"id": f"p{s.step}", "type": "plan", "label": s.plan_type},
                        {"id": f"a{s.step}", "type": "action", "label": s.action_type},
                    ],
                    "edges": [
                        {"from": f"g{s.step}", "to": f"p{s.step}"},
                        {"from": f"p{s.step}", "to": f"a{s.step}"},
                    ],
                    "l5_level": s.l5_level,
                    "evolved": s.evolved,
                }
            )
        return graph

    def learning_summary(self) -> dict[str, float | int]:
        n = len(self.steps)
        if n == 0:
            return {"steps": 0, "avg_reward": 0.0, "avg_credit": 0.0, "avg_risk": 0.0, "evolved_count": 0}
        return {
            "steps": n,
            "avg_reward": sum(s.reward for s in self.steps) / n,
            "avg_credit": sum(s.credit_stable for s in self.steps) / n,
            "avg_risk": sum(s.risk_smoothed for s in self.steps) / n,
            "evolved_count": sum(1 for s in self.steps if s.evolved),
        }

    def alert_summary(self) -> dict[str, Any]:
        return self.alerts.summarize()

    def to_records(self) -> list[dict[str, Any]]:
        return [asdict(s) for s in self.steps]

    def clear(self) -> None:
        self.steps.clear()
        self.alerts.history.clear()
