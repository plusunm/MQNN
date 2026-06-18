"""Reward composition — task + consistency + exploration + epistemic."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.state import Latent


@dataclass
class RewardWeights:
    task: float = 1.0
    consistency: float = 0.1
    exploration: float = 0.05
    epistemic: float = 0.15

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "consistency": self.consistency,
            "exploration": self.exploration,
            "epistemic": self.epistemic,
        }

    def update(self, data: dict) -> None:
        for k in ("task", "consistency", "exploration", "epistemic"):
            if k in data:
                setattr(self, k, float(data[k]))

    def clamp_update(self, data: dict, bounds: dict | None = None) -> dict:
        """Apply weight updates with optional [min, max] clamping."""
        b = bounds or {}
        lo = float(b.get("min", 0.0))
        hi = float(b.get("max", 5.0))
        for k in ("task", "consistency", "exploration", "epistemic"):
            if k in data:
                v = max(lo, min(hi, float(data[k])))
                setattr(self, k, v)
        return self.as_dict()


class RewardSystem:
    def __init__(self, weights: RewardWeights | None = None) -> None:
        self.weights = weights or RewardWeights()
        self._prev_action_idx: int | None = None

    def compute(
        self,
        task_reward: float,
        latent: Latent,
        next_latent: Latent,
        epistemic: float,
        action_index: int,
        entropy: float,
        anchor: np.ndarray,
        exploration_scale: float = 1.0,
    ) -> tuple[float, float, float, float, float]:
        consistency = -float(np.linalg.norm(next_latent.vector - anchor)) * 0.02
        exploration = float(entropy) * 0.01 * max(0.0, exploration_scale) if self._prev_action_idx != action_index else 0.0
        self._prev_action_idx = action_index
        total = (
            self.weights.task * task_reward
            + self.weights.consistency * consistency
            + self.weights.exploration * exploration
            + self.weights.epistemic * epistemic
        )
        return task_reward, consistency, exploration, epistemic, total
