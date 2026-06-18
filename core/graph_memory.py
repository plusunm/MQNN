"""MQNN v0.7 — Graph memory for causal reasoning [Runtime B only]

认知环 B 专用。Agent OS 主路径使用 core.memory.MemorySystem。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraphMemory:
    events: list[dict[str, Any]] = field(default_factory=list)

    def retrieve_subgraph(self, latent: Any, k: int = 5) -> list[dict[str, Any]]:
        if not self.events:
            return []
        return self.events[-k:]

    def recent_outcomes(self, latent: Any, limit: int = 5) -> list[dict[str, Any]]:
        return [
            {"reward": e.get("reward", 0.0), "action": e.get("action")}
            for e in self.events[-limit:]
        ]

    def add_event(self, latent: Any, action: Any, obs: Any, reward: float = 0.0) -> None:
        self.events.append(
            {"latent": latent, "action": action, "obs": obs, "reward": reward}
        )
