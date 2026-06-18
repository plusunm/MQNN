"""MQNN v0.7+ core stabilizers (stdlib-only)."""

from __future__ import annotations


class EMA:
    def __init__(self, tau: float = 0.9) -> None:
        self.tau = tau
        self.value: float | None = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = x
        else:
            self.value = self.tau * self.value + (1 - self.tau) * x
        return self.value


class BaselineTracker:
    def __init__(self, alpha: float = 0.95) -> None:
        self.alpha = alpha
        self.value = 0.0

    def update(self, reward: float) -> float:
        self.value = self.alpha * self.value + (1 - self.alpha) * reward
        return self.value


class RiskSmoother:
    def __init__(self, inertia: float = 0.85) -> None:
        self.inertia = inertia
        self.prev = 0.0

    def smooth(self, risk: float) -> float:
        self.prev = self.inertia * self.prev + (1 - self.inertia) * risk
        return self.prev


class IdentityDriftGate:
    """Patch-level drift gate — distinct from core.drift_detector.DriftDetector."""

    def __init__(self, threshold: float = 0.75) -> None:
        self.threshold = threshold

    def check(self, drift_score: float) -> bool:
        return drift_score > self.threshold
