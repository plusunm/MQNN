"""Linear policy-gradient policy over discrete actions (PPOPolicy name is historical)."""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from core.state import Action, Latent


class PPOPolicy:
    """Linear PG over latent → action logits. Not full clipped PPO."""
    ACTION_NAMES = ("idle", "explore", "exploit", "reflect")

    def __init__(self, latent_dim: int = 16, seed: int = 11) -> None:
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(seed)
        self.w = self.rng.normal(0, 0.05, (len(self.ACTION_NAMES), latent_dim)).astype(np.float32)
        self.b = np.zeros(len(self.ACTION_NAMES), dtype=np.float32)
        self.last_loss = 0.0
        self.last_entropy = 0.0
        self.last_update_meta: dict[str, Any] | None = None

    def logits(self, latent: Latent) -> np.ndarray:
        return (self.w @ latent.vector + self.b).astype(np.float32)

    def log_prob(self, latent: Latent, action_index: int) -> float:
        lg = self.logits(latent)
        lg = lg - lg.max()
        exp = np.exp(lg)
        probs = exp / (exp.sum() + 1e-8)
        idx = int(np.clip(action_index, 0, len(probs) - 1))
        return float(np.log(probs[idx] + 1e-8))

    def sample(self, latent: Latent, explore: float = 0.0) -> Tuple[Action, float, float]:
        lg = self.logits(latent)
        if explore > 0:
            lg = lg + self.rng.normal(0, explore, lg.shape)
        lg = lg - lg.max()
        exp = np.exp(lg)
        probs = exp / (exp.sum() + 1e-8)
        idx = int(self.rng.choice(len(probs), p=probs))
        entropy = float(-np.sum(probs * np.log(probs + 1e-8)))
        log_p = float(np.log(probs[idx] + 1e-8))
        self.last_entropy = entropy
        action = Action(
            action_id=self.ACTION_NAMES[idx],
            index=idx,
            logits=lg,
            confidence=float(probs[idx]),
        )
        return action, log_p, entropy

    def update_executed(
        self,
        latent: Latent,
        executed_action_index: int,
        credit: float,
        reward: float,
        lr: float = 0.02,
    ) -> float:
        """Bind policy gradient to the action that was actually executed."""
        w_before = self.w.copy()
        b_before = self.b.copy()
        log_p = self.log_prob(latent, executed_action_index)
        adv = credit + 0.5 * reward
        loss = -adv * log_p
        self.w += lr * adv * 0.001
        self.b += lr * adv * 0.01
        self.last_loss = float(loss)
        self.last_update_meta = {
            "log_prob_used": "executed_action",
            "log_prob_value": log_p,
            "executed_index": int(executed_action_index),
            "executed_action_id": self.ACTION_NAMES[int(executed_action_index)],
            "delta_param": {
                "w_norm": float(np.linalg.norm(self.w - w_before)),
                "b_norm": float(np.linalg.norm(self.b - b_before)),
            },
        }
        return self.last_loss

    def update(self, credit: float, reward: float, lr: float = 0.02) -> float:
        """Legacy path — prefer update_executed with latent + executed index."""
        self.last_update_meta = {"log_prob_used": "legacy_unbound", "log_prob_value": 0.0}
        return 0.0

    def update_batch(
        self,
        credits: list[float],
        rewards: list[float],
        *,
        latents: list[Latent] | None = None,
        action_indices: list[int] | None = None,
        lr: float = 0.005,
    ) -> float:
        if not credits:
            return 0.0
        total = 0.0
        n = min(len(credits), len(rewards))
        if latents is not None and action_indices is not None:
            m = min(n, len(latents), len(action_indices))
            for i in range(m):
                total += self.update_executed(latents[i], action_indices[i], credits[i], rewards[i], lr=lr)
            return total / max(m, 1)
        for i in range(n):
            total += self.update(credits[i], rewards[i], lr=lr)
        return total / max(n, 1)

    def apply_noise(self, scale: float = 0.01) -> None:
        self.w += self.rng.normal(0, scale, self.w.shape).astype(np.float32)
        self.b += self.rng.normal(0, scale, self.b.shape).astype(np.float32)

    def snapshot(self) -> dict:
        return {"w": self.w.copy(), "b": self.b.copy()}

    def load_snapshot(self, snap: dict) -> None:
        self.w = snap["w"].copy()
        self.b = snap["b"].copy()
