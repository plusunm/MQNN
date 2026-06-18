"""MQNN v0.7+ stable credit processing."""

from __future__ import annotations

from patches.stability_config import StabilityConfig
from patches.stabilizers import BaselineTracker


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class StableCreditProcessor:
    def __init__(self) -> None:
        self.baseline_tracker = BaselineTracker(alpha=StabilityConfig.BASELINE_ALPHA)

    @property
    def baseline(self) -> float:
        return self.baseline_tracker.value

    def update_baseline(self, rewards: list[float]) -> float:
        if not rewards:
            return self.baseline_tracker.value
        return self.baseline_tracker.update(_mean(rewards))

    def compute_advantage(self, rewards: list[float]) -> list[float]:
        baseline = self.update_baseline(rewards)
        clip = StabilityConfig.CREDIT_CLIP
        return [max(-clip, min(clip, r - baseline)) for r in rewards]

    def mix_credit(self, td_credit: float, cf_credit: float) -> float:
        w_td = StabilityConfig.CREDIT_TD_WEIGHT
        w_cf = StabilityConfig.CREDIT_CF_WEIGHT
        return w_td * td_credit + w_cf * cf_credit

    def process_step(
        self,
        reward: float,
        cf_credit: float,
        reward_history: list[float],
    ) -> dict[str, float]:
        history = reward_history + [reward]
        advantages = self.compute_advantage(history)
        td_credit = advantages[-1] if advantages else reward - self.baseline
        mixed = self.mix_credit(td_credit, cf_credit)
        clip = StabilityConfig.CREDIT_CLIP
        stable_credit = max(-clip, min(clip, mixed))
        return {
            "credit": stable_credit,
            "td_credit": td_credit,
            "cf_credit": cf_credit,
            "baseline": self.baseline,
            "advantage": advantages[-1] if advantages else td_credit,
        }
