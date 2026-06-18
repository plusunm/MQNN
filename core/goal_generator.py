"""MQNN v0.7 — Autonomous Goal Generator."""

from __future__ import annotations

import random
from typing import Any, Protocol


class WorldModelLike(Protocol):
    def encode(self, state: Any) -> tuple[Any, float]: ...


class MemoryLike(Protocol):
    def recent_outcomes(self, latent: Any, limit: int = 5) -> list[dict[str, Any]]: ...


class GoalGenerator:
    """
    MQNN v0.7 Autonomous Goal System
    从「被动执行」→「主动生成目标」
    """

    def __init__(self, world_model: WorldModelLike, memory: MemoryLike) -> None:
        self.world_model = world_model
        self.memory = memory

    def generate_goals(self, latent_state: Any) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        candidates.extend(self._from_memory(latent_state))
        candidates.extend(self._from_uncertainty(latent_state))
        candidates.extend(self._random_goals())
        return self._rank(candidates)

    def _from_memory(self, latent: Any) -> list[dict[str, Any]]:
        outcomes = self.memory.recent_outcomes(latent)
        goals: list[dict[str, Any]] = []

        successes = [o for o in outcomes if o.get("reward", 0.0) > 0.5]
        failures = [o for o in outcomes if o.get("reward", 0.0) <= 0.5]

        if successes:
            goals.append({"goal": "repeat_success_pattern", "score": 0.7, "source": "memory"})
        if failures:
            goals.append({"goal": "improve_past_failure", "score": 0.8, "source": "memory"})

        if not goals:
            goals.append({"goal": "build_experience_base", "score": 0.5, "source": "memory"})

        return goals

    def _from_uncertainty(self, latent: Any) -> list[dict[str, Any]]:
        _, uncertainty = self.world_model.encode(latent)
        score = min(1.0, 0.5 + uncertainty * 0.5)
        return [{"goal": "reduce_world_model_uncertainty", "score": score, "source": "curiosity"}]

    def _random_goals(self) -> list[dict[str, Any]]:
        return [{"goal": "novel_state_exploration", "score": random.random(), "source": "explore"}]

    def _rank(self, goals: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(goals, key=lambda x: x["score"], reverse=True)
