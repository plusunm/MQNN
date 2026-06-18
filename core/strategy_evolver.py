"""MQNN v0.7 — Strategy Evolution Engine."""

from __future__ import annotations

import copy
import random
from typing import Any, Protocol


class MutablePolicy(Protocol):
    def clone(self) -> Any: ...
    def mutate(self, noise_scale: float) -> None: ...


class SimplePolicy:
    """Lightweight policy without torch — weights are plain floats."""

    def __init__(self, weights: list[float] | None = None) -> None:
        self.weights: list[float] = list(weights or [0.0, 0.0, 0.0])

    def clone(self) -> SimplePolicy:
        return SimplePolicy(weights=list(self.weights))

    def mutate(self, noise_scale: float) -> None:
        self.weights = [w + random.gauss(0.0, noise_scale) for w in self.weights]


class StrategyEvolver:
    """
    MQNN v0.7 Strategy Evolution System
    policy 不再是 static → evolutionary selection loop
    """

    def __init__(self) -> None:
        self.past_strategies: list[Any] = []
        self._performance_log: list[float] = []

    def mutate(self, policy: Any, performance_signal: float) -> Any:
        perf = max(0.0, min(1.0, float(performance_signal)))
        noise_scale = 0.1 + (1.0 - perf)

        if hasattr(policy, "clone") and hasattr(policy, "mutate"):
            new_policy = policy.clone()
            new_policy.mutate(noise_scale)
        else:
            new_policy = copy.deepcopy(policy)
            try:
                import torch  # noqa: PLC0415

                for p in new_policy.parameters():
                    if p.requires_grad:
                        p.data += torch.randn_like(p) * noise_scale
            except (ImportError, AttributeError):
                if isinstance(new_policy, dict) and "weights" in new_policy:
                    new_policy = {
                        "weights": [
                            w + random.gauss(0.0, noise_scale)
                            for w in new_policy["weights"]
                        ]
                    }

        self.past_strategies.append(new_policy)
        self._performance_log.append(perf)
        return new_policy

    def select_best(self) -> Any | None:
        return self.past_strategies[-1] if self.past_strategies else None

    def performance_drop_detected(self, window: int = 5, threshold: float = 0.3) -> bool:
        if len(self._performance_log) < window:
            return False
        recent = self._performance_log[-window:]
        return (sum(recent) / len(recent)) < threshold

    def record_performance(self, signal: float) -> None:
        self._performance_log.append(max(0.0, min(1.0, float(signal))))
