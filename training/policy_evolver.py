"""Policy evolution hook for Agent OS PPOPolicy — wraps core.strategy_evolver."""

from __future__ import annotations

from core.strategy_evolver import StrategyEvolver
from training.ppo import PPOPolicy


class AgentPolicyEvolver:
    """Minimal evolver bridge for main-path PPOPolicy (no new policy system)."""

    def __init__(self, policy: PPOPolicy, drop_threshold: float = 0.35) -> None:
        self.policy = policy
        self.evolver = StrategyEvolver()
        self.drop_threshold = drop_threshold
        self.evolve_count = 0
        self._snapshot: dict | None = None

    def record(self, mean_reward: float) -> None:
        signal = max(0.0, min(1.0, (float(mean_reward) + 1.0) / 2.0))
        self.evolver.record_performance(signal)

    def maybe_evolve(self, mean_reward: float) -> bool:
        self.record(mean_reward)
        if not self.evolver.performance_drop_detected(threshold=self.drop_threshold):
            return False
        self._snapshot = self.policy.snapshot()
        self.policy.apply_noise(scale=0.015)
        self.evolve_count += 1
        return True

    def restore(self) -> bool:
        if self._snapshot is None:
            return False
        self.policy.load_snapshot(self._snapshot)
        return True
