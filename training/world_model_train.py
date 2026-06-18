"""World model training harness."""

from __future__ import annotations

from core.state import Transition
from core.world_model import WorldModel


class WorldModelTrainer:
    def __init__(self, world_model: WorldModel) -> None:
        self.wm = world_model
        self.history: list[float] = []

    def train_step(self, transition: Transition) -> float:
        loss = self.wm.train_from_transition(transition)
        self.history.append(loss)
        if len(self.history) > 500:
            self.history = self.history[-500:]
        return loss

    def mean_loss(self, window: int = 50) -> float:
        if not self.history:
            return 0.0
        chunk = self.history[-window:]
        return float(sum(chunk) / len(chunk))
