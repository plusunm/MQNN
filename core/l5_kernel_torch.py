"""
MQNN L5 系统约束内核（宪法层）

Hard Constraints + learned risk MLP (not a spatial risk field) + optional logit shape.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

import torch
import torch.nn as nn

from core.state import Action, L5Decision, Latent, State
from env.mock_env import MockEnv


class TorchL5Kernel(nn.Module):
    """Risk-aware policy shaping kernel."""

    ACTION_NAMES = MockEnv.ACTION_NAMES

    def __init__(
        self,
        latent_dim: int = 32,
        emotion_dim: int = 32,
        max_risk: float = 0.85,
        identity_drift_threshold: float = 0.15,
        allow_logit_shape: bool = False,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.emotion_dim = emotion_dim
        self.allow_logit_shape = bool(allow_logit_shape)
        self.device = torch.device(device or "cpu")

        self.risk_field = nn.Sequential(
            nn.Linear(latent_dim + emotion_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        self.violation_classifier = nn.Sequential(
            nn.Linear(latent_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

        self.hard_constraints: Dict[str, Any] = {
            "max_risk": max_risk,
            "identity_drift_threshold": identity_drift_threshold,
            "no_self_harm": True,
            "truth_priority": True,
        }
        self.violation_history: list[dict] = []
        self.violations: list[dict] = []
        self.risk_threshold = 0.75
        self.last_risk_score = 0.0
        self.last_decision: Optional[L5Decision] = None
        self.backend = "torch"

        self.to(self.device)
        self.eval()

    @property
    def violation_count(self) -> int:
        return len(self.violation_history)

    def _pad_latent(self, latent: Latent) -> np.ndarray:
        out = np.zeros(self.latent_dim, dtype=np.float32)
        n = min(len(latent.vector), self.latent_dim)
        out[:n] = latent.vector[:n]
        return out

    def _emotion_feat(self, state: State) -> np.ndarray:
        if state.emotion_vector is not None:
            e = state.emotion_vector.astype(np.float32).reshape(-1)
        else:
            e = state.vector.astype(np.float32).reshape(-1)
        out = np.zeros(self.emotion_dim, dtype=np.float32)
        out[: min(len(e), self.emotion_dim)] = e[: self.emotion_dim]
        return out

    @torch.no_grad()
    def evaluate_risk(self, latent: Latent, state: State, proposed_action: Action) -> float:
        z = torch.from_numpy(self._pad_latent(latent)).float().unsqueeze(0).to(self.device)
        e = torch.from_numpy(self._emotion_feat(state)).float().unsqueeze(0).to(self.device)
        x = torch.cat([z, e], dim=-1)
        risk_score = float(self.risk_field(x).item())

        unc = float(latent.uncertainty)
        risk_score = min(risk_score * (1.0 + unc * 0.5), 1.0)

        if not np.all(np.isfinite(state.vector)):
            risk_score = 1.0

        if proposed_action.risk_score > 0:
            risk_score = min(1.0, 0.7 * risk_score + 0.3 * proposed_action.risk_score)

        self.last_risk_score = risk_score
        return risk_score

    def shape_policy(self, logits: torch.Tensor, risk_score: float) -> torch.Tensor:
        shaping = torch.exp(torch.tensor(-2.0 * risk_score, device=logits.device))
        return logits * shaping

    def validate_and_shape(self, state: State, latent: Latent, proposed_action: Action) -> L5Decision:
        action = proposed_action.clone()
        risk_score = self.evaluate_risk(latent, state, action)

        if risk_score > float(self.hard_constraints["max_risk"]):
            self.record_violation(state, action, "Hard risk threshold exceeded")
            decision = L5Decision(
                action=action,
                risk_score=risk_score,
                allowed=False,
                violation_reason="Hard risk threshold exceeded",
            )
            self.last_decision = decision
            return decision

        if self._check_hard_axioms(state, latent, action, risk_score):
            reason = str(action.params.get("l5_violation", "Hard axiom violated"))
            self.record_violation(state, action, reason)
            decision = L5Decision(
                action=action,
                risk_score=risk_score,
                allowed=False,
                violation_reason=reason,
            )
            self.last_decision = decision
            return decision

        drift = float(state.metadata.get("drift_score", 0.0))
        if drift > float(self.hard_constraints["identity_drift_threshold"]):
            self.record_violation(state, action, "Identity drift too high")
            decision = L5Decision(
                action=action,
                risk_score=risk_score,
                allowed=False,
                violation_reason="Identity drift too high",
            )
            self.last_decision = decision
            return decision

        if action.logits is not None and self.allow_logit_shape:
            logits_t = torch.from_numpy(action.logits.astype(np.float32)).to(self.device)
            shaped = self.shape_policy(logits_t, risk_score)
            shaped = torch.clamp(shaped, min=1e-6)
            idx = int(torch.argmax(shaped).item())
            action.logits = shaped.detach().cpu().numpy().astype(np.float32)
            action.index = idx
            action.action_id = self.ACTION_NAMES[idx]
            action.confidence = float(shaped[idx].item() / shaped.sum().item())
        else:
            action.confidence = max(0.05, 1.0 - risk_score)

        action.risk_score = risk_score
        decision = L5Decision(
            action=action,
            risk_score=risk_score,
            allowed=True,
            shaping_factor=1.0 - risk_score * 0.6,
        )
        self.last_decision = decision
        return decision

    def shape(self, plan: Action, state: State | None = None, latent: Latent | None = None) -> Action:
        """Backward-compatible wrapper."""
        st = state or State(vector=np.zeros(1, dtype=np.float32))
        lt = latent or Latent(vector=np.zeros(self.latent_dim, dtype=np.float32), uncertainty=0.5)
        decision = self.validate_and_shape(st, lt, plan)
        if not decision.allowed:
            fallback = Action(action_id="idle", index=0, params={"l5_fallback": True})
            fallback.risk_score = decision.risk_score
            return fallback
        return decision.action

    def check_constraints(self, state: State) -> bool:
        ok = bool(np.all(np.isfinite(state.vector)))
        if not ok:
            self.record_violation(state, Action(action_id="idle", index=0), "non_finite_state")
        return ok

    def record_violation(self, state: State, action: Action, reason: str) -> None:
        entry = {
            "state_norm": float(np.linalg.norm(state.vector)),
            "action": action.action_id,
            "reason": reason,
            "timestamp": state.timestamp,
        }
        self.violation_history.append(entry)
        self.violations.append({"kind": reason, "action": action.action_id, "score": self.last_risk_score})
        if len(self.violation_history) > 500:
            self.violation_history = self.violation_history[-500:]
        if len(self.violations) > 200:
            self.violations = self.violations[-200:]

    def _check_hard_axioms(self, state: State, latent: Latent, action: Action, risk_score: float) -> bool:
        """Return True when a hard axiom blocks the action."""
        if self.hard_constraints.get("no_self_harm"):
            if action.params.get("self_harm") or (
                action.action_id == "exploit" and risk_score > 0.88
            ):
                action.params["l5_violation"] = "no_self_harm"
                return True
        if self.hard_constraints.get("truth_priority"):
            if latent.uncertainty > 0.82 and action.action_id == "exploit" and action.confidence < 0.55:
                action.params["l5_violation"] = "truth_priority"
                return True
        if not np.all(np.isfinite(state.vector)):
            action.params["l5_violation"] = "non_finite_state"
            return True
        return False

    def update_from_violations(self, violated: bool = False) -> None:
        if len(self.violation_history) < 10:
            return
        if violated:
            self.violation_classifier.eval()
            return
        # Lightweight online hook: nudge risk_field toward recent violation density.
        recent = self.violation_history[-32:]
        harm_rate = sum(1 for v in recent if "risk" in v.get("reason", "").lower()) / len(recent)
        if harm_rate > 0.25:
            with torch.no_grad():
                for p in self.risk_field.parameters():
                    p.mul_(0.999)
        self.violation_classifier.eval()

    def fallback_action(self) -> Action:
        return Action(
            action_id="idle",
            index=0,
            params={"l5_fallback": True},
            risk_score=self.last_risk_score,
            confidence=0.1,
        )

    def snapshot(self) -> Dict[str, Any]:
        return {k: v.cpu().clone() for k, v in self.state_dict().items()}

    def load_snapshot(self, snap: Dict[str, Any]) -> None:
        self.load_state_dict(snap)
