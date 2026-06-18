"""Optional goal signal for Runtime A — reads GoalGenerator logic without merging Runtime B."""

from __future__ import annotations

import random
from typing import Any

from core.state import Latent


class GoalSignalAdapter:
    """Lightweight motivation signal for SemanticKernel (MemorySystem + Latent only)."""

    def __init__(self, memory: Any) -> None:
        self._memory = memory

    def top_goal(self, latent: Latent) -> dict[str, Any] | None:
        goals: list[dict[str, Any]] = []
        goals.extend(self._from_memory(latent))
        goals.extend(self._from_uncertainty(latent))
        goals.extend(self._random_goals())
        if not goals:
            return None
        return sorted(goals, key=lambda x: float(x["score"]), reverse=True)[0]

    def _from_memory(self, latent: Latent) -> list[dict[str, Any]]:
        nodes = self._memory.retrieve(latent, top_k=5)
        goals: list[dict[str, Any]] = []
        successes = [n for n in nodes if float(n.reward) > 0.5]
        failures = [n for n in nodes if float(n.reward) <= 0.5]
        if successes:
            goals.append({"goal": "repeat_success_pattern", "score": 0.7, "source": "memory"})
        if failures:
            goals.append({"goal": "improve_past_failure", "score": 0.8, "source": "memory"})
        if not goals:
            goals.append({"goal": "build_experience_base", "score": 0.5, "source": "memory"})
        return goals

    def _from_uncertainty(self, latent: Latent) -> list[dict[str, Any]]:
        score = min(1.0, 0.5 + float(latent.uncertainty) * 0.5)
        return [{"goal": "reduce_world_model_uncertainty", "score": score, "source": "curiosity"}]

    def _random_goals(self) -> list[dict[str, Any]]:
        return [{"goal": "novel_state_exploration", "score": random.random(), "source": "explore"}]
