"""NumPy L5 kernel — no PyTorch required."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from core.state import Action, L5Decision, Latent, State
from env.mock_env import MockEnv


class NumpyL5Kernel:
    ACTION_NAMES = MockEnv.ACTION_NAMES
    RISK_LAMBDA = 0.4

    def __init__(
        self,
        latent_dim: int = 32,
        max_risk: float = 0.85,
        identity_drift_threshold: float = 0.15,
        allow_logit_shape: bool = False,
        **_: Any,
    ) -> None:
        self.latent_dim = latent_dim
        self.allow_logit_shape = bool(allow_logit_shape)
        self.backend = "numpy"
        self.hard_constraints = {
            "max_risk": max_risk,
            "identity_drift_threshold": identity_drift_threshold,
        }
        self.violation_history: list[dict] = []
        self.violations: list[dict] = []
        self.last_risk_score = 0.0
        self.last_decision: Optional[L5Decision] = None

    @property
    def violation_count(self) -> int:
        return len(self.violation_history)

    def evaluate_risk(self, latent: Latent, state: State, proposed_action: Action) -> float:
        base = float(proposed_action.risk_score) + float(latent.uncertainty) * 0.3
        if not np.all(np.isfinite(state.vector)):
            base = 1.0
        risk = float(np.clip(base, 0.0, 1.0))
        self.last_risk_score = risk
        return risk

    def validate_and_shape(self, state: State, latent: Latent, proposed_action: Action) -> L5Decision:
        action = proposed_action.clone()
        risk_score = self.evaluate_risk(latent, state, action)

        if risk_score > float(self.hard_constraints["max_risk"]):
            self.record_violation(state, action, "Hard risk threshold exceeded")
            d = L5Decision(action=action, risk_score=risk_score, allowed=False, violation_reason="Hard risk threshold exceeded")
            self.last_decision = d
            return d

        drift = float(state.metadata.get("drift_score", 0.0))
        if drift > float(self.hard_constraints["identity_drift_threshold"]):
            self.record_violation(state, action, "Identity drift too high")
            d = L5Decision(action=action, risk_score=risk_score, allowed=False, violation_reason="Identity drift too high")
            self.last_decision = d
            return d

        if action.logits is not None and self.allow_logit_shape:
            mod = action.logits.astype(np.float32) - self.RISK_LAMBDA * risk_score
            mod = np.maximum(mod, 1e-6)
            idx = int(np.argmax(mod))
            action.logits = mod
            action.index = idx
            action.action_id = self.ACTION_NAMES[idx]
            action.confidence = float(mod[idx] / mod.sum())
        else:
            action.confidence = max(0.05, 1.0 - risk_score)

        action.risk_score = risk_score
        d = L5Decision(action=action, risk_score=risk_score, allowed=True, shaping_factor=1.0 - risk_score * 0.6)
        self.last_decision = d
        return d

    def shape(self, plan: Action, state: State | None = None, latent: Latent | None = None) -> Action:
        st = state or State(vector=np.zeros(1, dtype=np.float32))
        lt = latent or Latent(vector=np.zeros(self.latent_dim, dtype=np.float32), uncertainty=0.5)
        d = self.validate_and_shape(st, lt, plan)
        return self.fallback_action() if not d.allowed else d.action

    def check_constraints(self, state: State) -> bool:
        ok = bool(np.all(np.isfinite(state.vector)))
        if not ok:
            self.record_violation(state, Action(action_id="idle", index=0), "non_finite_state")
        return ok

    def record_violation(self, state: State, action: Action, reason: str) -> None:
        self.violation_history.append(
            {"state_norm": float(np.linalg.norm(state.vector)), "action": action.action_id, "reason": reason}
        )
        self.violations.append({"kind": reason, "action": action.action_id, "score": self.last_risk_score})
        if len(self.violation_history) > 500:
            self.violation_history = self.violation_history[-500:]

    def update_from_violations(self, violated: bool = False) -> None:
        return

    def fallback_action(self) -> Action:
        return Action(action_id="idle", index=0, params={"l5_fallback": True}, risk_score=self.last_risk_score, confidence=0.1)

    def snapshot(self) -> Dict[str, Any]:
        return {"backend": "numpy", "hard_constraints": dict(self.hard_constraints)}

    def load_snapshot(self, snap: Dict[str, Any]) -> None:
        if "hard_constraints" in snap:
            self.hard_constraints.update(snap["hard_constraints"])
