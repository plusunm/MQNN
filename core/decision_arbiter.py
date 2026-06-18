"""Phase 5 convergence — legacy arbiter (Runtime A fallback only).

Active only when `convergence.cognitive_core.enabled` is false.
Do not use as a parallel synthesis path while CognitiveCore is enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.state import Action
from core.semantic_kernel import Intent
from env.mock_env import MockEnv

_MODE_KEYS = ("run", "train", "explore")


@dataclass
class ArbiterResult:
    action: Action
    entropy: float
    source: str
    planner_weight: float
    policy_weight: float
    conflict: bool = False
    intent_direction: str = ""
    intent_confidence: float = 0.0


class DecisionArbiter:
    """Weighted logits fusion for planner and policy proposals."""

    ACTION_NAMES = MockEnv.ACTION_NAMES

    DEFAULT_WEIGHTS = {
        "run": {"planner": 1.0, "policy": 0.0},
        "train": {"planner": 0.55, "policy": 0.45},
        "explore": {"planner": 0.25, "policy": 0.75},
    }

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", True))
        raw = cfg.get("weights", {})
        self.weights: dict[str, dict[str, float]] = {}
        for mode in _MODE_KEYS:
            mode_cfg = raw.get(mode, {})
            default = self.DEFAULT_WEIGHTS[mode]
            self.weights[mode] = {
                "planner": float(mode_cfg.get("planner", default["planner"])),
                "policy": float(mode_cfg.get("policy", default["policy"])),
            }
        self.last_result: ArbiterResult | None = None

    def _one_hot_logits(self, action: Action) -> np.ndarray:
        logits = np.zeros(len(self.ACTION_NAMES), dtype=np.float32)
        if action.logits is not None:
            raw = np.asarray(action.logits, dtype=np.float32).reshape(-1)
            if len(raw) == len(self.ACTION_NAMES):
                return raw
        if 0 <= action.index < len(self.ACTION_NAMES):
            logits[action.index] = max(action.confidence, 0.1)
        return logits

    def _normalize_weights(
        self,
        mode: str,
        *,
        collapse_active: bool,
        policy_available: bool,
    ) -> tuple[float, float]:
        key = mode.lower() if isinstance(mode, str) else str(mode)
        w = dict(self.weights.get(key, self.DEFAULT_WEIGHTS.get(key, self.DEFAULT_WEIGHTS["run"])))
        if not policy_available:
            return 1.0, 0.0
        if collapse_active:
            w["planner"] = min(1.0, w["planner"] + 0.15)
            w["policy"] = max(0.0, w["policy"] - 0.15)
        total = w["planner"] + w["policy"]
        if total < 1e-8:
            return 1.0, 0.0
        return w["planner"] / total, w["policy"] / total

    def resolve(
        self,
        planner_action: Action,
        policy_action: Action | None,
        *,
        mode: str,
        policy_entropy: float = 0.0,
        collapse_active: bool = False,
    ) -> ArbiterResult:
        if not self.enabled or policy_action is None:
            result = ArbiterResult(
                action=planner_action.clone(),
                entropy=float(policy_entropy),
                source="planner",
                planner_weight=1.0,
                policy_weight=0.0,
                conflict=False,
            )
            self.last_result = result
            return result

        wp, wl = self._normalize_weights(
            mode,
            collapse_active=collapse_active,
            policy_available=True,
        )
        if wl <= 0.0:
            result = ArbiterResult(
                action=planner_action.clone(),
                entropy=float(policy_entropy),
                source="planner",
                planner_weight=1.0,
                policy_weight=0.0,
                conflict=False,
            )
            self.last_result = result
            return result

        pl_logits = self._one_hot_logits(planner_action)
        pol_logits = self._one_hot_logits(policy_action)
        fused = wp * pl_logits + wl * pol_logits
        fused = np.maximum(fused, 1e-6)
        idx = int(np.argmax(fused))
        probs = fused / fused.sum()
        conflict = planner_action.index != policy_action.index

        action = Action(
            action_id=self.ACTION_NAMES[idx],
            index=idx,
            logits=fused,
            params={
                "source": "arbiter_fused",
                "planner_action": planner_action.action_id,
                "policy_action": policy_action.action_id,
                "arbiter_mode": mode.lower() if isinstance(mode, str) else str(mode),
            },
            confidence=float(probs[idx]),
            risk_score=max(planner_action.risk_score, policy_action.risk_score),
        )
        entropy = float(-np.sum(probs * np.log(probs + 1e-8)))
        result = ArbiterResult(
            action=action,
            entropy=entropy,
            source="fused",
            planner_weight=wp,
            policy_weight=wl,
            conflict=conflict,
        )
        self.last_result = result
        return result

    def resolve_from_intent(
        self,
        intent: Intent,
        planner_action: Action | None,
        policy_action: Action | None,
        *,
        mode: str,
        policy_entropy: float = 0.0,
        collapse_active: bool = False,
    ) -> ArbiterResult:
        """Map unified Intent → executable Action (semantic convergence path)."""
        mix = dict(intent.source_mix)
        logits = np.zeros(len(self.ACTION_NAMES), dtype=np.float32)
        logits[intent.preferred_index] += float(intent.confidence) * 2.0

        if planner_action is not None:
            logits += float(mix.get("planner", 0.0)) * self._one_hot_logits(planner_action)
        if policy_action is not None:
            logits += float(mix.get("policy", 0.0)) * self._one_hot_logits(policy_action)

        wp, wl = (0.0, 0.0)
        if planner_action is not None and policy_action is not None:
            wp, wl = self._normalize_weights(
                mode,
                collapse_active=collapse_active,
                policy_available=True,
            )

        conflict = bool(
            planner_action is not None
            and policy_action is not None
            and planner_action.index != policy_action.index
        )

        logits = np.maximum(logits, 1e-6)
        idx = int(np.argmax(logits))
        probs = logits / logits.sum()
        if idx != intent.preferred_index and probs[intent.preferred_index] > 0.25:
            idx = intent.preferred_index

        action = Action(
            action_id=self.ACTION_NAMES[idx],
            index=idx,
            logits=logits,
            params={
                "source": "intent_arbiter",
                "intent_direction": intent.direction,
                "intent_confidence": float(intent.confidence),
                "arbiter_mode": mode.lower() if isinstance(mode, str) else str(mode),
                "planner_action": planner_action.action_id if planner_action else "",
                "policy_action": policy_action.action_id if policy_action else "",
            },
            confidence=float(probs[idx]),
            risk_score=max(
                planner_action.risk_score if planner_action else 0.0,
                policy_action.risk_score if policy_action else 0.0,
            ),
        )
        entropy = float(-np.sum(probs * np.log(probs + 1e-8)))
        result = ArbiterResult(
            action=action,
            entropy=entropy,
            source="intent",
            planner_weight=wp,
            policy_weight=wl,
            conflict=conflict,
            intent_direction=intent.direction,
            intent_confidence=float(intent.confidence),
        )
        self.last_result = result
        return result

    def as_telemetry(self) -> dict[str, Any]:
        if self.last_result is None:
            return {}
        r = self.last_result
        return {
            "arbiter_source": r.source,
            "arbiter_planner_weight": r.planner_weight,
            "arbiter_policy_weight": r.policy_weight,
            "arbiter_conflict": r.conflict,
            "intent_direction": r.intent_direction,
            "intent_confidence": r.intent_confidence,
        }
