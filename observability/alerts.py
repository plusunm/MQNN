"""MQNN v0.7++ lightweight alert layer — no external monitoring deps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class Alert:
    level: str
    code: str
    message: str
    step: int
    value: float | None = None


@dataclass
class ThresholdRegistry:
    """Dynamic threshold config for validation rules."""

    risk_smoothed: float = 0.75
    risk_spike_delta: float = 0.25
    stagnation_window: int = 10
    stagnation_variance: float = 0.001
    credit_abs_limit: float = 4.5

    _overrides: dict[str, float | int] = field(default_factory=dict)

    def get(self, key: str) -> float | int:
        if key in self._overrides:
            return self._overrides[key]
        return getattr(self, key)

    def set(self, key: str, value: float | int) -> None:
        self._overrides[key] = value


class ValidationRule(Protocol):
    def evaluate(self, metrics: Any, collector: Any) -> Alert | None: ...


class RiskSpikeRule:
    def evaluate(self, metrics: Any, collector: Any) -> Alert | None:
        threshold = float(collector.thresholds.get("risk_smoothed"))
        if metrics.risk_smoothed > threshold:
            return Alert(
                level="WARN",
                code="RISK_SPIKE",
                message=f"Stability Alert: Risk spiked to {metrics.risk_smoothed:.4f}",
                step=metrics.step,
                value=metrics.risk_smoothed,
            )
        return None


class RiskJumpRule:
    def evaluate(self, metrics: Any, collector: Any) -> Alert | None:
        if len(collector.steps) < 2:
            return None
        prev = collector.steps[-2].risk_smoothed
        delta = metrics.risk_smoothed - prev
        limit = float(collector.thresholds.get("risk_spike_delta"))
        if delta > limit:
            return Alert(
                level="WARN",
                code="RISK_JUMP",
                message=f"Stability Alert: Risk jumped +{delta:.4f} (now {metrics.risk_smoothed:.4f})",
                step=metrics.step,
                value=delta,
            )
        return None


class RewardStagnationRule:
    def evaluate(self, metrics: Any, collector: Any) -> Alert | None:
        window = int(collector.thresholds.get("stagnation_window"))
        if len(collector.steps) < window:
            return None
        rewards = [s.reward for s in collector.steps[-window:]]
        mean = sum(rewards) / len(rewards)
        variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
        limit = float(collector.thresholds.get("stagnation_variance"))
        if variance < limit:
            return Alert(
                level="WARN",
                code="REWARD_STAGNATION",
                message=f"Performance Alert: Reward stagnation detected (var={variance:.6f}, avg={mean:.4f})",
                step=metrics.step,
                value=variance,
            )
        return None


class CreditSaturationRule:
    def evaluate(self, metrics: Any, collector: Any) -> Alert | None:
        limit = float(collector.thresholds.get("credit_abs_limit"))
        if abs(metrics.credit_stable) >= limit:
            return Alert(
                level="WARN",
                code="CREDIT_SATURATION",
                message=f"Learning Alert: Credit near clip limit ({metrics.credit_stable:.4f})",
                step=metrics.step,
                value=metrics.credit_stable,
            )
        return None


DEFAULT_RULES: list[ValidationRule] = [
    RiskSpikeRule(),
    RiskJumpRule(),
    RewardStagnationRule(),
    CreditSaturationRule(),
]


@dataclass
class AlertDispatcher:
    thresholds: ThresholdRegistry = field(default_factory=ThresholdRegistry)
    rules: list[ValidationRule] = field(default_factory=lambda: list(DEFAULT_RULES))
    sink: Callable[[str], None] = print
    enabled: bool = True
    history: list[Alert] = field(default_factory=list)

    def check_anomalies(self, metrics: Any, collector: Any) -> list[Alert]:
        alerts: list[Alert] = []
        for rule in self.rules:
            alert = rule.evaluate(metrics, collector)
            if alert is not None:
                alerts.append(alert)
        return alerts

    def dispatch(self, alerts: list[Alert]) -> list[str]:
        messages: list[str] = []
        for alert in alerts:
            line = f"[{alert.level}] {alert.message}"
            messages.append(line)
            if self.enabled:
                self.sink(line)
            self.history.append(alert)
        return messages

    def evaluate(self, metrics: Any, collector: Any) -> list[Alert]:
        alerts = self.check_anomalies(metrics, collector)
        self.dispatch(alerts)
        return alerts

    def summarize(self) -> dict[str, Any]:
        if not self.history:
            return {"total": 0, "by_code": {}}
        by_code: dict[str, int] = {}
        for a in self.history:
            by_code[a.code] = by_code.get(a.code, 0) + 1
        return {"total": len(self.history), "by_code": by_code}
