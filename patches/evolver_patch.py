"""MQNN v0.7+ stable strategy evolution."""

from __future__ import annotations

import copy
import random
from typing import Any

from patches.stability_config import StabilityConfig


class StableStrategyEvolver:
    """Gradual policy evolution with stability penalty and EMA merge."""

    def __init__(self, base_policy: dict[str, float]) -> None:
        self.policy = copy.deepcopy(base_policy)
        self.best_policy = copy.deepcopy(base_policy)
        self.best_score = float("-inf")

    def mutate(self, policy: dict[str, float]) -> dict[str, float]:
        new_policy = copy.deepcopy(policy)
        weight = StabilityConfig.STABILITY_WEIGHT
        span = StabilityConfig.EVOLVER_MUTATION

        for key in new_policy:
            noise = random.uniform(-span, span)
            new_policy[key] += noise * weight

        return new_policy

    def evaluate(self, policy: dict[str, float], score: float) -> float:
        stability_penalty = sum(abs(v) for v in policy.values()) * 0.01
        final_score = score - stability_penalty

        if final_score > self.best_score:
            self.best_score = final_score
            self.best_policy = copy.deepcopy(policy)

        return final_score

    def step(self, reward_score: float) -> dict[str, float]:
        mutated = self.mutate(self.policy)
        self.evaluate(mutated, reward_score)

        ema = StabilityConfig.EVOLVER_EMA
        for key in self.policy:
            self.policy[key] = ema * self.policy[key] + (1 - ema) * mutated[key]

        return dict(self.policy)


def policy_to_dict(weights: list[float]) -> dict[str, float]:
    return {f"w{i}": w for i, w in enumerate(weights)}


def dict_to_policy(d: dict[str, float], size: int) -> list[float]:
    return [d.get(f"w{i}", 0.0) for i in range(size)]
