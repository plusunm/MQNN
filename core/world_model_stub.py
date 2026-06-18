"""MQNN v0.7 — World model stub [Runtime B only]

⚠️ 勿通过 core.world_model.WorldModel 工厂创建。
认知环 import：from core.world_model_stub import WorldModel
或：from core import StubWorldModel
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class WorldModel:
    latent_dim: int = 8

    _train_steps: int = field(default=0, init=False)

    def encode(self, state: Any) -> tuple[list[float], float]:
        if isinstance(state, dict):
            raw = state.get("features", state.get("obs", [0.0]))
        elif isinstance(state, (list, tuple)):
            raw = state
        else:
            raw = [float(hash(str(state)) % 100) / 100.0]

        latent = [float(x) for x in raw[: self.latent_dim]]
        while len(latent) < self.latent_dim:
            latent.append(0.0)

        uncertainty = min(1.0, sum(abs(x) for x in latent) / max(self.latent_dim, 1))
        return latent, uncertainty

    def train(self, batch: dict[str, Any] | None = None) -> dict[str, Any]:
        self._train_steps += 1
        return {"train_steps": self._train_steps, "loss": 0.0}
