"""Credit assignment — Agent OS 唯一主入口 [Runtime A]

单步 assign + trajectory batch TD(λ) + multi-action counterfactual.
认知环 B 请使用 core.credit_assigner.CognitiveCreditAssigner，勿 import 本模块到 cognitive_loop 之外混用。

稳定化：内嵌 patches.credit_patch.StableCreditProcessor（与 loop 遥测共用同一 baseline/clip 逻辑）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

from core.state import Action, Latent
from core.world_model import WorldModel
from patches.credit_patch import StableCreditProcessor

_ALT_ACTIONS = (
    Action(action_id="idle", index=0),
    Action(action_id="explore", index=1),
    Action(action_id="exploit", index=2),
    Action(action_id="reflect", index=3),
)


@dataclass
class _TrajectoryStep:
    reward: float
    done: bool
    step_credit: float


class CreditAssigner:
    """Agent OS credit engine — single-step assign + optional trajectory batch."""

    def __init__(
        self,
        gamma: float = 0.95,
        lambda_: float = 0.92,
        lr: float = 0.12,
        cf_weight: float = 0.08,
        max_trajectory: int = 512,
        cf_max_alts: int = 3,
    ) -> None:
        self.gamma = gamma
        self.lambda_ = lambda_
        self.lr = lr
        self.cf_weight = cf_weight
        self.max_trajectory = max_trajectory
        self.cf_max_alts = max(0, int(cf_max_alts))
        self.eligibility = 0.0
        self.last_value = 0.0
        self.last_credit = 0.0
        self.last_raw_credit = 0.0
        self.trajectory_score = 0.0
        self.last_stable_meta: dict[str, float] | None = None
        self._trajectory: List[_TrajectoryStep] = []
        self._stable = StableCreditProcessor()
        self._reward_window: List[float] = []

    @property
    def trajectory(self) -> List[_TrajectoryStep]:
        return self._trajectory

    @property
    def baseline(self) -> float:
        return self._stable.baseline

    def reset_episode(self) -> None:
        self.eligibility = 0.0
        self.last_value = 0.0

    def clear_trajectory(self) -> None:
        self._trajectory.clear()

    def _counterfactual_advantage(
        self,
        latent: Latent,
        action: Action,
        reward: float,
        world_model: WorldModel,
    ) -> float:
        alts = [a for a in _ALT_ACTIONS if a.index != action.index]
        if self.cf_max_alts > 0:
            alts = alts[: self.cf_max_alts]

        alt_values: List[float] = []
        for alt in alts:
            _, alt_v = world_model.predict(latent, alt)
            alt_values.append(float(alt_v))
        if not alt_values:
            _, alt_v = world_model.predict(latent, _ALT_ACTIONS[0])
            alt_values.append(float(alt_v))
        baseline = sum(alt_values) / len(alt_values)
        return reward - baseline

    def _stabilize(self, reward: float, raw_credit: float) -> dict[str, float]:
        self._reward_window.append(reward)
        if len(self._reward_window) > 50:
            self._reward_window.pop(0)
        meta = self._stable.process_step(reward, raw_credit, self._reward_window)
        self.last_stable_meta = meta
        return meta

    def assign(
        self,
        latent: Latent,
        action: Action,
        reward: float,
        next_latent: Latent,
        world_model: WorldModel,
        *,
        done: bool = False,
    ) -> float:
        _, pred_v = world_model.predict(latent, action)
        counterfactual = self._counterfactual_advantage(latent, action, reward, world_model)

        td_error = reward + self.gamma * pred_v - self.last_value
        self.eligibility = self.gamma * self.lambda_ * self.eligibility + 1.0
        raw_credit = self.lr * td_error * self.eligibility + self.cf_weight * counterfactual
        self.last_value = pred_v
        self.last_raw_credit = float(raw_credit)

        stable = self._stabilize(reward, self.last_raw_credit)
        self.last_credit = float(stable["credit"])

        self.trajectory_score = 0.99 * self.trajectory_score + 0.01 * reward
        self._trajectory.append(
            _TrajectoryStep(reward=reward, done=done, step_credit=self.last_credit)
        )
        if len(self._trajectory) > self.max_trajectory:
            self._trajectory.pop(0)

        return self.last_credit

    def compute_batch_credits(self, world_model: WorldModel | None = None) -> List[float]:
        """TD(λ) reverse pass over buffered trajectory with mean/std normalization."""
        del world_model  # reserved for rollout counterfactual extension
        if not self._trajectory:
            return []

        n = len(self._trajectory)
        credits = [0.0] * n
        g_return = 0.0
        eligibility = 1.0

        for t in reversed(range(n)):
            step = self._trajectory[t]
            g_return = step.reward + self.gamma * g_return * (0.0 if step.done else 1.0)
            credits[t] = g_return * eligibility
            eligibility *= self.gamma * self.lambda_

        mean_c = sum(credits) / n
        credits = [c - mean_c for c in credits]
        var = sum(c * c for c in credits) / max(n, 1)
        std = var**0.5
        if std > 1e-6:
            credits = [c / std for c in credits]

        return credits

    def get_training_targets(self, credits: List[float] | None = None) -> dict[str, Any]:
        batch = credits if credits is not None else self.compute_batch_credits()
        return {"credits": batch, "advantages": batch}
