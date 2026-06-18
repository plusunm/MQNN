"""Phase 7 Semantic Convergence — intent annotation layer (Runtime A)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from core.state import Action

IntentDirection = Literal["RUN", "EXPLORE", "CORRECT", "AVOID"]

DIRECTION_TO_ACTION = {
    "RUN": "exploit",
    "EXPLORE": "explore",
    "CORRECT": "reflect",
    "AVOID": "idle",
}

GOAL_TO_DIRECTION: dict[str, IntentDirection] = {
    "repeat_success_pattern": "RUN",
    "improve_past_failure": "CORRECT",
    "reduce_world_model_uncertainty": "EXPLORE",
    "novel_state_exploration": "EXPLORE",
    "build_experience_base": "EXPLORE",
}


@dataclass
class Intent:
    direction: IntentDirection
    confidence: float
    source_mix: dict[str, float]
    reasoning: str
    active_goal: dict[str, Any] | None = None
    preferred_action_id: str = "explore"
    preferred_index: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SemanticKernel:
    """
    Annotation-only semantic layer — proposals in, Intent out.
    Does not execute actions; CognitiveCore consumes Intent as a weighted hint.
    """

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", True))
        mix = cfg.get("source_mix", {})
        self.default_mix = {
            "planner": float(mix.get("planner", 0.35)),
            "policy": float(mix.get("policy", 0.35)),
            "goal": float(mix.get("goal", 0.2)),
            "mcts": float(mix.get("mcts", 0.1)),
        }
        self.last_intent: Intent | None = None

    def synthesize(
        self,
        *,
        planner: Action | None,
        policy: Action | None,
        goal: dict[str, Any] | None,
        mcts: Action | None,
        mode: str = "run",
        uncertainty: float = 0.0,
        memory_size: int = 0,
    ) -> Intent:
        direction = self._resolve_direction(goal, uncertainty)
        confidence = self._estimate_confidence(planner, policy, goal, uncertainty, memory_size)
        source_mix = dict(self.default_mix)
        if goal is None:
            source_mix["goal"] = 0.0
            total = sum(source_mix.values()) or 1.0
            source_mix = {k: v / total for k, v in source_mix.items()}
        if mcts is None:
            source_mix["mcts"] = 0.0
            total = sum(source_mix.values()) or 1.0
            source_mix = {k: v / total for k, v in source_mix.items()}

        preferred_action_id = DIRECTION_TO_ACTION[direction]
        from env.mock_env import MockEnv

        preferred_index = MockEnv.ACTION_NAMES.index(preferred_action_id)

        reasoning_parts = [f"mode={mode}", f"direction={direction}", "annotation_only"]
        if goal:
            reasoning_parts.append(f"goal={goal.get('goal', '')}")
        if planner and policy and planner.index != policy.index:
            reasoning_parts.append("proposal_conflict")

        intent = Intent(
            direction=direction,
            confidence=confidence,
            source_mix=source_mix,
            reasoning=";".join(reasoning_parts),
            active_goal=goal,
            preferred_action_id=preferred_action_id,
            preferred_index=preferred_index,
        )
        self.last_intent = intent
        return intent

    @staticmethod
    def _resolve_direction(
        goal: dict[str, Any] | None,
        uncertainty: float,
    ) -> IntentDirection:
        if goal:
            gname = str(goal.get("goal", ""))
            if gname in GOAL_TO_DIRECTION:
                return GOAL_TO_DIRECTION[gname]
        if uncertainty > 0.7:
            return "EXPLORE"
        return "RUN"

    def _estimate_confidence(
        self,
        planner: Action | None,
        policy: Action | None,
        goal: dict[str, Any] | None,
        uncertainty: float,
        memory_size: int,
    ) -> float:
        parts: list[float] = []
        if planner:
            parts.append(float(planner.confidence))
        if policy:
            parts.append(float(policy.confidence))
        if goal:
            parts.append(float(goal.get("score", 0.5)))
        base = sum(parts) / len(parts) if parts else 0.5
        mem_boost = min(0.15, memory_size * 0.02)
        unc_penalty = uncertainty * 0.25
        return float(max(0.05, min(1.0, base + mem_boost - unc_penalty)))

    def as_telemetry(self) -> dict[str, Any]:
        if self.last_intent is None:
            return {}
        d = self.last_intent.to_dict()
        return {
            "intent_direction": d["direction"],
            "intent_confidence": d["confidence"],
            "intent_reasoning": d["reasoning"],
            "intent_source_mix": d["source_mix"],
            "intent_preferred_action": d["preferred_action_id"],
        }
