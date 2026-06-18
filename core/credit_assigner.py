"""MQNN v0.7 — Counterfactual credit stub (cognitive loop B only).

Agent OS 主路径请使用 core.credit.CreditAssigner。
"""

from __future__ import annotations

from typing import Any


class CognitiveCreditAssigner:
    """Lightweight credit for cognitive_loop — no world_model rollout."""

    def counterfactual_credit(
        self,
        latent: Any,
        action: Any,
        next_latent: Any,
        reward: float,
    ) -> dict[str, Any]:
        latent_delta = 0.0
        if isinstance(latent, list) and isinstance(next_latent, list):
            n = min(len(latent), len(next_latent))
            latent_delta = sum(abs(latent[i] - next_latent[i]) for i in range(n)) / max(n, 1)

        credit = reward - 0.1 * latent_delta
        return {
            "credit": credit,
            "reward": reward,
            "latent_delta": latent_delta,
            "action": action,
        }


# Backward-compatible alias for cognitive_loop imports.
CreditAssigner = CognitiveCreditAssigner
