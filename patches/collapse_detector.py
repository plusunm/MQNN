"""Latent posterior collapse detector — Agent OS patch layer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CollapseReport:
    collapsed: bool
    score: float
    variance: float
    reason: str = ""


class LatentCollapseDetector:
    """Detect collapse when recent latent vectors lose effective dimensionality."""

    def __init__(
        self,
        window: int = 32,
        min_variance: float = 1e-4,
        min_spread: float = 0.02,
    ) -> None:
        self.window = window
        self.min_variance = min_variance
        self.min_spread = min_spread
        self.last_report = CollapseReport(collapsed=False, score=0.0, variance=1.0)

    def check(self, latent_history: list[np.ndarray]) -> CollapseReport:
        if len(latent_history) < 4:
            self.last_report = CollapseReport(
                collapsed=False, score=0.0, variance=1.0, reason="insufficient_history"
            )
            return self.last_report

        chunk = np.stack(latent_history[-self.window :], axis=0).astype(np.float32)
        var = float(np.var(chunk))
        spread = float(np.mean(np.std(chunk, axis=0)))
        collapsed = var < self.min_variance or spread < self.min_spread
        score = float(np.clip(1.0 - spread / (self.min_spread + 1e-8), 0.0, 1.0))

        reason = "ok"
        if var < self.min_variance:
            reason = "low_variance"
        elif spread < self.min_spread:
            reason = "low_spread"

        self.last_report = CollapseReport(
            collapsed=collapsed,
            score=score,
            variance=var,
            reason=reason,
        )
        return self.last_report
