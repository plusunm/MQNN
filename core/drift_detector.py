"""Drift detection — feeds L5 violation protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DriftReport:
    drift_score: float
    signals: dict[str, bool]


class DriftDetector:
    def detect(self, state: dict[str, Any], prev_state: dict[str, Any] | None) -> DriftReport:
        if prev_state is None:
            return DriftReport(drift_score=0.0, signals={})

        signals: dict[str, bool] = {}
        for key in ("policy_params", "value_estimates", "world_model_latent"):
            if key in state and key in prev_state and state[key] != prev_state[key]:
                signals[f"{key}_changed"] = True

        latent_delta = abs(
            float(state.get("latent_norm", 0.0)) - float(prev_state.get("latent_norm", 0.0))
        )
        if latent_delta > 0.5:
            signals["latent_jump"] = True

        drift_score = min(1.0, len(signals) * 0.25 + latent_delta * 0.5)
        return DriftReport(drift_score=drift_score, signals=signals)
