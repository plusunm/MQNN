"""MQNN Ledger OS — Decision / Control Authority / Learning Causality ledgers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from core.state import Action


def action_brief(action: Action | None) -> dict[str, Any] | None:
    if action is None:
        return None
    out: dict[str, Any] = {
        "action_id": action.action_id,
        "index": int(action.index),
        "confidence": float(action.confidence),
        "risk_score": float(action.risk_score),
        "source": str(action.params.get("source", "")),
    }
    if action.logits is not None:
        out["logits"] = [float(x) for x in action.logits.reshape(-1)]
    return out


@dataclass
class DecisionLedgerEntry:
    step: int
    intent: dict[str, Any] | None
    planner_action: dict[str, Any] | None
    policy_action: dict[str, Any] | None
    mcts_action: dict[str, Any] | None
    core_action: dict[str, Any] | None
    arbiter_action: dict[str, Any] | None
    l5_action: dict[str, Any] | None
    final_action: dict[str, Any] | None
    source_weights: dict[str, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ControlAuthorityEntry:
    step: int
    authority_core: str
    dominant_source: str
    intent_direction: str
    intent_confidence: float
    core_confidence: float
    decision_margin: float
    conflict_entropy: float
    override_by_l5: bool
    argmax_weight: float
    conflict_level: float
    weight_distribution: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LearningCausalityEntry:
    step: int
    executed_action: dict[str, Any] | None
    sampled_action: dict[str, Any] | None
    log_prob_used: str
    log_prob_value: float
    credit_source: str
    delta_param: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepLedgerBundle:
    decision: DecisionLedgerEntry
    authority: ControlAuthorityEntry
    learning: LearningCausalityEntry

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_ledger": self.decision.to_dict(),
            "authority_ledger": self.authority.to_dict(),
            "learning_ledger": self.learning.to_dict(),
        }


class LedgerRecorder:
    """Append-only three-ledger recorder for Runtime A."""

    def __init__(self, max_history: int = 500) -> None:
        self.max_history = max_history
        self.decision_history: list[DecisionLedgerEntry] = []
        self.authority_history: list[ControlAuthorityEntry] = []
        self.learning_history: list[LearningCausalityEntry] = []
        self.last_bundle: StepLedgerBundle | None = None
        self._governance = GovernanceTracker()

    def clear(self) -> None:
        self.decision_history.clear()
        self.authority_history.clear()
        self.learning_history.clear()
        self.last_bundle = None
        self._governance.clear()

    def _append(self, bundle: StepLedgerBundle) -> StepLedgerBundle:
        self.decision_history.append(bundle.decision)
        self.authority_history.append(bundle.authority)
        self.learning_history.append(bundle.learning)
        for hist in (self.decision_history, self.authority_history, self.learning_history):
            if len(hist) > self.max_history:
                del hist[: len(hist) - self.max_history]
        self.last_bundle = bundle
        return bundle

    @staticmethod
    def _reason(
        *,
        arb_conflict: bool,
        l5_allowed: bool,
        l5_violation: str | None,
        arbiter_source: str,
        l5_changed: bool,
        intent_reason: str = "",
    ) -> str:
        parts: list[str] = [f"arbiter={arbiter_source}"]
        if intent_reason:
            parts.append(f"intent={intent_reason}")
        if arb_conflict:
            parts.append("planner_policy_conflict")
        if not l5_allowed:
            parts.append(f"l5_denied:{l5_violation or 'unknown'}")
        elif l5_changed:
            parts.append("l5_shaped")
        return ";".join(parts)

    @staticmethod
    def _authority_from_core(
        step: int,
        *,
        intent: dict[str, Any] | None,
        core_meta: dict[str, Any],
        final_action: Action,
        core_action: Action,
        l5_overrode: bool,
    ) -> ControlAuthorityEntry:
        intent_direction = str((intent or {}).get("direction", ""))
        intent_confidence = float((intent or {}).get("confidence", 0.0))
        conflict_map = core_meta.get("conflict_map") or {}
        conflict_level = 1.0 - float(np.mean(list(conflict_map.values()))) if conflict_map else 0.0
        dist = {k: float(v) for k, v in conflict_map.items()}
        dist["l5"] = 1.0 if l5_overrode else 0.0
        total = sum(dist.values()) or 1.0
        dist = {k: v / total for k, v in dist.items()}
        return ControlAuthorityEntry(
            step=step,
            authority_core="cognitive_core",
            dominant_source=str(core_meta.get("dominant_source", "semantic")),
            intent_direction=intent_direction,
            intent_confidence=intent_confidence,
            core_confidence=float(core_meta.get("core_confidence", 0.0)),
            decision_margin=float(core_meta.get("decision_margin", 0.0)),
            conflict_entropy=float(core_meta.get("conflict_entropy", 0.0)),
            override_by_l5=bool(l5_overrode),
            argmax_weight=float(core_meta.get("core_confidence", 0.0)),
            conflict_level=float(conflict_level),
            weight_distribution=dist,
        )

    @staticmethod
    def _authority(
        step: int,
        *,
        intent: dict[str, Any] | None,
        planner_action: Action | None,
        policy_action: Action | None,
        mcts_action: Action | None,
        arbiter_action: Action | None,
        l5_action: Action | None,
        final_action: Action,
        planner_weight: float,
        policy_weight: float,
        arb_conflict: bool,
        l5_changed: bool,
        l5_overrode: bool,
    ) -> ControlAuthorityEntry:
        intent_direction = str((intent or {}).get("direction", ""))
        intent_confidence = float((intent or {}).get("confidence", 0.0))
        conflict_level = 1.0 if arb_conflict else 0.0
        if mcts_action is not None and planner_action is not None:
            if mcts_action.index != planner_action.index:
                conflict_level = max(conflict_level, 0.5)

        if l5_overrode or (l5_action is not None and final_action.index != (arbiter_action or final_action).index):
            dist = {"semantic": 0.0, "planner": 0.0, "policy": 0.0, "mcts": 0.0, "l5": 1.0}
            return ControlAuthorityEntry(
                step=step,
                authority_core="legacy",
                dominant_source="l5",
                intent_direction=intent_direction,
                intent_confidence=intent_confidence,
                core_confidence=0.0,
                decision_margin=0.0,
                conflict_entropy=0.0,
                override_by_l5=True,
                argmax_weight=1.0,
                conflict_level=conflict_level,
                weight_distribution=dist,
            )

        mix = (intent or {}).get("source_mix") or {}
        sem_w = float(mix.get("planner", 0.0) + mix.get("policy", 0.0) + mix.get("goal", 0.0) + mix.get("mcts", 0.0))
        if intent and sem_w > 0:
            dist = {
                "semantic": max(sem_w, intent_confidence),
                "planner": float(mix.get("planner", planner_weight)),
                "policy": float(mix.get("policy", policy_weight)),
                "mcts": float(mix.get("mcts", 0.0)),
                "l5": 0.0,
            }
            total = sum(dist.values()) or 1.0
            dist = {k: v / total for k, v in dist.items()}
            dominant = max(dist, key=dist.get)  # type: ignore[arg-type]
            return ControlAuthorityEntry(
                step=step,
                authority_core="legacy",
                dominant_source=dominant,
                intent_direction=intent_direction,
                intent_confidence=intent_confidence,
                core_confidence=0.0,
                decision_margin=0.0,
                conflict_entropy=0.0,
                override_by_l5=False,
                argmax_weight=float(dist[dominant]),
                conflict_level=float(conflict_level),
                weight_distribution=dist,
            )

        mcts_w = 0.0
        if mcts_action is not None and mcts_action.index == final_action.index:
            mcts_w = 0.15

        pl_w = planner_weight
        pol_w = policy_weight
        if l5_changed:
            pl_w *= 0.85
            pol_w *= 0.85
            mcts_w = max(mcts_w * 0.85, 0.0)

        dist = {
            "planner": float(pl_w),
            "policy": float(pol_w),
            "mcts": float(mcts_w),
            "l5": 0.0,
        }
        total = sum(dist.values()) or 1.0
        dist = {k: v / total for k, v in dist.items()}
        dominant = max(dist, key=dist.get)  # type: ignore[arg-type]
        return ControlAuthorityEntry(
            step=step,
            authority_core="legacy",
            dominant_source=dominant,
            intent_direction=intent_direction,
            intent_confidence=intent_confidence,
            core_confidence=0.0,
            decision_margin=0.0,
            conflict_entropy=0.0,
            override_by_l5=False,
            argmax_weight=float(dist[dominant]),
            conflict_level=float(conflict_level),
            weight_distribution=dist,
        )

    def record_step(
        self,
        step: int,
        *,
        intent: dict[str, Any] | None,
        planner_action: Action | None,
        policy_action: Action | None,
        mcts_action: Action | None,
        arbiter_action: Action | None,
        l5_action: Action | None,
        final_action: Action,
        planner_weight: float,
        policy_weight: float,
        mcts_weight: float,
        arb_conflict: bool,
        l5_allowed: bool,
        l5_violation: str | None,
        arbiter_source: str,
        learning_meta: dict[str, Any] | None = None,
        core_action: Action | None = None,
        core_meta: dict[str, Any] | None = None,
    ) -> StepLedgerBundle:
        arb = core_action or arbiter_action or final_action
        l5_changed = l5_action is not None and l5_action.index != arb.index
        l5_overrode = not l5_allowed or (
            l5_action is not None
            and final_action.params.get("l5_fallback")
        ) or (core_action is not None and final_action.index != core_action.index)

        reason_parts = [f"authority={core_meta.get('authority_core', 'legacy') if core_meta else 'legacy'}"]
        if core_meta:
            reason_parts.append(f"core={core_meta.get('dominant_source', '')}")
        reason_parts.append(
            self._reason(
                arb_conflict=arb_conflict,
                l5_allowed=l5_allowed,
                l5_violation=l5_violation,
                arbiter_source=arbiter_source,
                l5_changed=l5_changed,
                intent_reason=str((intent or {}).get("reasoning", "")),
            )
        )

        decision = DecisionLedgerEntry(
            step=step,
            intent=intent,
            planner_action=action_brief(planner_action),
            policy_action=action_brief(policy_action),
            mcts_action=action_brief(mcts_action),
            core_action=action_brief(core_action),
            arbiter_action=action_brief(arbiter_action),
            l5_action=action_brief(l5_action),
            final_action=action_brief(final_action),
            source_weights={
                "planner": float(planner_weight),
                "policy": float(policy_weight),
                "mcts": float(mcts_weight),
                "goal": float((intent or {}).get("source_mix", {}).get("goal", 0.0)),
            },
            reason=";".join(reason_parts),
        )

        if core_meta and core_action is not None:
            authority = self._authority_from_core(
                step,
                intent=intent,
                core_meta=core_meta,
                final_action=final_action,
                core_action=core_action,
                l5_overrode=l5_overrode,
            )
        else:
            authority = self._authority(
            step,
            intent=intent,
            planner_action=planner_action,
            policy_action=policy_action,
            mcts_action=mcts_action,
            arbiter_action=arbiter_action,
            l5_action=l5_action,
            final_action=final_action,
            planner_weight=planner_weight,
            policy_weight=policy_weight,
            arb_conflict=arb_conflict,
            l5_changed=l5_changed,
            l5_overrode=l5_overrode,
            )

        meta = learning_meta or {}
        learning = LearningCausalityEntry(
            step=step,
            executed_action=action_brief(final_action),
            sampled_action=action_brief(policy_action),
            log_prob_used=str(meta.get("log_prob_used", "executed_action")),
            log_prob_value=float(meta.get("log_prob_value", 0.0)),
            credit_source=str(meta.get("credit_source", "final_action")),
            delta_param=meta.get("delta_param"),
        )

        dominant = None
        if core_meta:
            dominant = str(core_meta.get("dominant_source", ""))
        elif authority.dominant_source:
            dominant = str(authority.dominant_source)

        self._governance.record(
            l5_overrode=l5_overrode,
            core_action=core_action,
            final_action=final_action,
            policy_action=policy_action,
            dominant_source=dominant,
        )

        return self._append(StepLedgerBundle(decision=decision, authority=authority, learning=learning))

    def export_governance(
        self,
        *,
        v21_unlock_max: float = 0.10,
        l5_tune_min: float = 0.15,
    ) -> dict[str, Any]:
        """Control-plateau observability — read-only, no control feedback."""
        snap = self._governance.snapshot(
            v21_unlock_max=v21_unlock_max,
            l5_tune_min=l5_tune_min,
        )
        snap["architecture_status"] = "ARCHITECTURE_FROZEN"
        snap["architecture_phase"] = "CONTROL_PLATEAU"
        return snap

    def export_recent(self, n: int = 20) -> dict[str, list[dict[str, Any]]]:
        return {
            "decision_ledger": [e.to_dict() for e in self.decision_history[-n:]],
            "authority_ledger": [e.to_dict() for e in self.authority_history[-n:]],
            "learning_ledger": [e.to_dict() for e in self.learning_history[-n:]],
        }


class GovernanceTracker:
    """Rolling governance metrics for Control Plateau phase (observability only)."""

    def __init__(self) -> None:
        self.total_steps = 0
        self.l5_substitution_steps = 0
        self.core_match_steps = 0
        self.core_tracked_steps = 0
        self.sampled_tracked_steps = 0
        self.sampled_match_steps = 0
        self.policy_drift_sum = 0.0
        self.dominant_source_counts: dict[str, int] = {}

    def clear(self) -> None:
        self.total_steps = 0
        self.l5_substitution_steps = 0
        self.core_match_steps = 0
        self.core_tracked_steps = 0
        self.sampled_tracked_steps = 0
        self.sampled_match_steps = 0
        self.policy_drift_sum = 0.0
        self.dominant_source_counts.clear()

    def record(
        self,
        *,
        l5_overrode: bool,
        core_action: Action | None,
        final_action: Action,
        policy_action: Action | None,
        dominant_source: str | None,
    ) -> None:
        self.total_steps += 1
        if l5_overrode:
            self.l5_substitution_steps += 1
        if core_action is not None:
            self.core_tracked_steps += 1
            if int(core_action.index) == int(final_action.index):
                self.core_match_steps += 1
        if policy_action is not None:
            self.sampled_tracked_steps += 1
            delta = abs(int(policy_action.index) - int(final_action.index))
            self.policy_drift_sum += float(delta)
            if delta == 0:
                self.sampled_match_steps += 1
        if dominant_source:
            key = dominant_source.strip()
            if key:
                self.dominant_source_counts[key] = self.dominant_source_counts.get(key, 0) + 1

    def snapshot(
        self,
        *,
        v21_unlock_max: float = 0.10,
        l5_tune_min: float = 0.15,
    ) -> dict[str, Any]:
        total = max(self.total_steps, 1)
        sub_rate = float(self.l5_substitution_steps) / float(total)
        core_rate = (
            float(self.core_match_steps) / float(self.core_tracked_steps)
            if self.core_tracked_steps > 0
            else 1.0
        )
        sampled_rate = (
            float(self.sampled_match_steps) / float(self.sampled_tracked_steps)
            if self.sampled_tracked_steps > 0
            else 1.0
        )
        drift = (
            float(self.policy_drift_sum) / float(self.sampled_tracked_steps)
            if self.sampled_tracked_steps > 0
            else 0.0
        )
        return {
            "total_steps": self.total_steps,
            "l5_substitution_rate": sub_rate,
            "core_vs_executed_match_rate": core_rate,
            "sampled_vs_executed_match_rate": sampled_rate,
            "policy_alignment_drift": drift,
            "dominant_source_distribution": dict(self.dominant_source_counts),
            "governance_flags": {
                "v21_learning_unlock_hint": sub_rate < v21_unlock_max,
                "l5_tune_recommended": sub_rate > l5_tune_min,
            },
        }
