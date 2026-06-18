"""Offline RL — transition buffer + batch credit replay for Agent OS."""

from __future__ import annotations

from typing import List

from core.state import Transition
from core.world_model import WorldModel
from training.ppo import PPOPolicy


class OfflineRL:
    def __init__(self, policy: PPOPolicy, world_model: WorldModel) -> None:
        self.policy = policy
        self.wm = world_model
        self.buffer: List[Transition] = []

    def ingest(self, transition: Transition) -> None:
        self.buffer.append(transition)
        if len(self.buffer) > 2000:
            self.buffer = self.buffer[-2000:]

    def apply_batch_credits(self, credits: List[float], *, lr: float = 0.005) -> float:
        """Align batch credits from CreditAssigner with buffered transitions."""
        if not credits or not self.buffer:
            return 0.0
        n = min(len(credits), len(self.buffer))
        batch = self.buffer[-n:]
        credit_tail = credits[-n:]
        rewards = [tr.total_reward for tr in batch]
        for credit_val, tr in zip(credit_tail, batch):
            tr.credit = float(credit_val)
        return self.policy.update_batch(
            credit_tail,
            rewards,
            latents=[tr.latent for tr in batch],
            action_indices=[tr.action.index for tr in batch],
            lr=lr,
        )

    def train_epoch(self, batch_size: int = 16) -> float:
        if len(self.buffer) < batch_size:
            return 0.0
        batch = self.buffer[-batch_size:]
        credits = [tr.credit for tr in batch]
        rewards = [tr.total_reward for tr in batch]
        for tr in batch:
            self.wm.train_from_transition(tr)
        return self.policy.update_batch(
            credits,
            rewards,
            latents=[tr.latent for tr in batch],
            action_indices=[tr.action.index for tr in batch],
            lr=0.005,
        )
