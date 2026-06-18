"""Runtime evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Evaluator:
    rewards: List[float] = field(default_factory=list)
    losses: List[float] = field(default_factory=list)

    def record(self, reward: float, loss: float) -> None:
        self.rewards.append(reward)
        self.losses.append(loss)
        if len(self.rewards) > 2000:
            self.rewards = self.rewards[-2000:]
            self.losses = self.losses[-2000:]

    def mean_reward(self, n: int = 100) -> float:
        if not self.rewards:
            return 0.0
        chunk = self.rewards[-n:]
        return sum(chunk) / len(chunk)

    def mean_loss(self, n: int = 100) -> float:
        if not self.losses:
            return 0.0
        chunk = self.losses[-n:]
        return sum(chunk) / len(chunk)

    def summary(self) -> dict:
        return {
            "mean_reward_100": self.mean_reward(100),
            "mean_loss_100": self.mean_loss(100),
            "steps": len(self.rewards),
        }
