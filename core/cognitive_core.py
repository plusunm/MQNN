"""Phase 8 — Cognitive Core: single decision sovereignty node (Runtime A).

All proposals in; one CognitiveDecision out. Arbiter is legacy-only when core is enabled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from core.semantic_kernel import GOAL_TO_DIRECTION, DIRECTION_TO_ACTION, Intent
from core.state import Action
from env.mock_env import MockEnv


@dataclass
class CognitiveDecision:
    action: Action
    dominant_source: str
    confidence: float
    conflict_map: dict[str, float]
    decision_margin: float
    conflict_entropy: float
    core_confidence: float
    entropy: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CognitiveCore:
    """Unique decision sovereignty — proposals are inputs only."""

    ACTION_NAMES = MockEnv.ACTION_NAMES
    SOURCES = ("planner", "policy", "semantic", "mcts", "goal")

    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", True))
        w = cfg.get("proposal_weights", {})
        self.proposal_weights = {
            "planner": float(w.get("planner", 0.25)),
            "policy": float(w.get("policy", 0.25)),
            "semantic": float(w.get("semantic", 0.25)),
            "mcts": float(w.get("mcts", 0.1)),
            "goal": float(w.get("goal", 0.15)),
        }
        self.last_decision: CognitiveDecision | None = None

    @staticmethod
    def _action_vector(action: Action | None) -> np.ndarray:
        vec = np.zeros(len(MockEnv.ACTION_NAMES), dtype=np.float32)
        if action is None:
            return vec
        if action.logits is not None:
            raw = np.asarray(action.logits, dtype=np.float32).reshape(-1)
            if len(raw) == len(vec):
                return np.maximum(raw, 0.0)
        if 0 <= action.index < len(vec):
            vec[action.index] = max(float(action.confidence), 0.1)
        return vec

    @staticmethod
    def _goal_vector(goal: dict[str, Any] | None) -> np.ndarray:
        vec = np.zeros(len(MockEnv.ACTION_NAMES), dtype=np.float32)
        if not goal:
            return vec
        gname = str(goal.get("goal", ""))
        direction = GOAL_TO_DIRECTION.get(gname, "EXPLORE")
        aid = DIRECTION_TO_ACTION.get(direction, "explore")
        if aid in MockEnv.ACTION_NAMES:
            idx = MockEnv.ACTION_NAMES.index(aid)
            vec[idx] = float(goal.get("score", 0.5))
        return vec

    @staticmethod
    def _semantic_vector(intent: Intent | None) -> np.ndarray:
        vec = np.zeros(len(MockEnv.ACTION_NAMES), dtype=np.float32)
        if intent is None:
            return vec
        vec[intent.preferred_index] = max(float(intent.confidence), 0.1)
        return vec

    def resolve(
        self,
        *,
        planner: Action | None,
        policy: Action | None,
        goal: dict[str, Any] | None,
        mcts: Action | None,
        semantic_intent: Intent | None,
        mode: str = "run",
    ) -> CognitiveDecision:
        """Aggregate proposal vectors → single directive (mode is telemetry-only)."""
        vecs = {
            "planner": self._action_vector(planner),
            "policy": self._action_vector(policy),
            "mcts": self._action_vector(mcts),
            "semantic": self._semantic_vector(semantic_intent),
            "goal": self._goal_vector(goal),
        }

        total = np.zeros(len(self.ACTION_NAMES), dtype=np.float32)
        contributions: dict[str, np.ndarray] = {}
        for src, vec in vecs.items():
            w = float(self.proposal_weights.get(src, 0.0))
            contrib = w * vec
            contributions[src] = contrib
            total += contrib

        total = np.maximum(total, 1e-8)
        idx = int(np.argmax(total))
        sorted_scores = np.sort(total)[::-1]
        margin = float((sorted_scores[0] - sorted_scores[1]) / (sorted_scores[0] + 1e-8))
        probs = total / total.sum()
        ent = float(-np.sum(probs * np.log(probs + 1e-8)))

        dominant = "semantic"
        best_contrib = -1.0
        for src, contrib in contributions.items():
            val = float(contrib[idx])
            if val > best_contrib:
                best_contrib = val
                dominant = src

        conflict_map: dict[str, float] = {}
        source_votes: list[float] = []
        for src, action in (
            ("planner", planner),
            ("policy", policy),
            ("mcts", mcts),
            ("semantic", None),
            ("goal", None),
        ):
            if src == "semantic" and semantic_intent is not None:
                agree = 1.0 if semantic_intent.preferred_index == idx else 0.0
            elif src == "goal" and goal is not None:
                gvec = self._goal_vector(goal)
                agree = 1.0 if int(np.argmax(gvec)) == idx else 0.0
            elif action is not None:
                agree = 1.0 if action.index == idx else 0.0
            else:
                agree = 0.0
            conflict_map[src] = agree
            source_votes.append(agree)

        vote_probs = np.array(source_votes, dtype=np.float32)
        if vote_probs.sum() > 0:
            vote_probs = vote_probs / vote_probs.sum()
            conflict_entropy = float(-np.sum(vote_probs * np.log(vote_probs + 1e-8)))
        else:
            conflict_entropy = 0.0

        core_confidence = float(probs[idx])
        action = Action(
            action_id=self.ACTION_NAMES[idx],
            index=idx,
            logits=total,
            params={
                "source": "cognitive_core",
                "dominant_source": dominant,
                "core_mode": mode,
                "decision_margin": margin,
            },
            confidence=core_confidence,
            risk_score=max(
                planner.risk_score if planner else 0.0,
                policy.risk_score if policy else 0.0,
            ),
        )

        decision = CognitiveDecision(
            action=action,
            dominant_source=dominant,
            confidence=core_confidence,
            conflict_map=conflict_map,
            decision_margin=margin,
            conflict_entropy=conflict_entropy,
            core_confidence=core_confidence,
            entropy=ent,
        )
        self.last_decision = decision
        return decision

    def as_telemetry(self) -> dict[str, Any]:
        if self.last_decision is None:
            return {}
        d = self.last_decision
        return {
            "authority_core": "cognitive_core",
            "core_dominant_source": d.dominant_source,
            "core_confidence": d.core_confidence,
            "decision_margin": d.decision_margin,
            "conflict_entropy": d.conflict_entropy,
            "core_conflict_map": d.conflict_map,
        }
