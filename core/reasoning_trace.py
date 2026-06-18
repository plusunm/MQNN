"""MQNN v0.7 — Self-explanation reasoning trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReasoningTrace:
    steps: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        latent: Any,
        action: Any,
        credit: dict[str, Any],
        world_model: Any,
        *,
        goal: dict[str, Any] | None = None,
    ) -> None:
        self.steps.append(
            {
                "latent": latent,
                "action": action,
                "credit": credit,
                "goal": goal,
                "world_model_steps": getattr(world_model, "_train_steps", 0),
            }
        )

    def latest(self) -> dict[str, Any] | None:
        return self.steps[-1] if self.steps else None
