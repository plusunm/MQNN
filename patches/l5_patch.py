"""MQNN v0.7+ stable L5 risk shaping."""

from __future__ import annotations

from typing import Any

from core.l5_violation_kernel import L5Kernel
from patches.stability_config import StabilityConfig
from patches.stabilizers import RiskSmoother


class StableL5Kernel:
    """Wraps L5Kernel with risk inertia + soft numeric gating."""

    def __init__(
        self,
        base_kernel: L5Kernel | None = None,
        risk_smoother: RiskSmoother | None = None,
    ) -> None:
        self.kernel = base_kernel or L5Kernel()
        self.smoother = risk_smoother or RiskSmoother(inertia=StabilityConfig.RISK_INERTIA)

    def risk_shape(
        self,
        plan: dict[str, Any],
        *,
        latent: Any = None,
        uncertainty: float = 0.0,
    ) -> dict[str, Any]:
        action = self.kernel.risk_shape(plan, latent=latent, uncertainty=uncertainty)
        raw_risk = float(action.get("l5", {}).get("risk_score", 0.0))
        risk = self.smoother.smooth(raw_risk)

        modulated = dict(action)
        for key, value in modulated.items():
            if isinstance(value, (int, float)) and key not in ("l5",):
                modulated[key] = float(value) * (1.0 - risk * 0.5)

        l5_meta = dict(modulated.get("l5", {}))
        l5_meta["risk_score"] = risk
        l5_meta["risk_raw"] = raw_risk
        l5_meta["soft_gated"] = True
        modulated["l5"] = l5_meta

        if self.should_block(risk) and not l5_meta.get("allow_execution", True):
            l5_meta["blocked"] = True

        return modulated

    def should_block(self, risk: float) -> bool:
        return risk > StabilityConfig.BLOCK_RISK_THRESHOLD
