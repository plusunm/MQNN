"""MQNN Frontend OS — canonical step schema serializer (Telemetry Protocol Layer)."""

from __future__ import annotations

import time
from typing import Any

SCHEMA_VERSION = "1.0"


def _action_label(action: dict[str, Any] | None) -> str | None:
    if not action:
        return None
    return str(action.get("action_id", ""))


def _proposal_from_action(source: str, action: dict[str, Any] | None) -> dict[str, Any] | None:
    if not action:
        return None
    conf = float(action.get("confidence", 0.0))
    idx = int(action.get("index", 0))
    return {
        "source": source,
        "source_zh": _SOURCE_ZH.get(source, source),
        "action": action.get("action_id"),
        "index": idx,
        "logit": conf,
        "confidence": conf,
        "risk_score": float(action.get("risk_score", 0.0)),
    }


_SOURCE_ZH = {
    "planner": "规划器",
    "policy": "策略",
    "mcts": "MCTS",
    "semantic": "语义核",
    "goal": "目标信号",
    "core": "认知核",
    "arbiter": "遗留仲裁",
}


def _core_scores_from_action(core_action: dict[str, Any] | None, action_names: list[str] | None = None) -> dict[str, float]:
    if not core_action:
        return {}
    logits = core_action.get("logits")
    if isinstance(logits, list) and logits:
        if action_names is None:
            try:
                from env.mock_env import MockEnv

                action_names = list(MockEnv.ACTION_NAMES)
            except Exception:
                action_names = [f"A{i}" for i in range(len(logits))]
        return {
            str(action_names[i] if i < len(action_names) else f"A{i}"): float(v)
            for i, v in enumerate(logits)
        }
    aid = str(core_action.get("action_id", "A"))
    conf = float(core_action.get("confidence", 0.0))
    return {aid: conf}


def _l5_decision_label(allowed: bool, core_id: str | None, final_id: str | None, violation: str | None) -> str:
    if not allowed:
        return "deny"
    if core_id and final_id and core_id != final_id:
        return "substitute"
    if violation:
        return "fallback"
    return "pass"


def serialize_step(raw: dict[str, Any]) -> dict[str, Any]:
    """Map flat loop telemetry → canonical Frontend OS step schema."""
    step_id = int(raw.get("step", 0))
    ledger = raw.get("ledger") or {}
    decision = ledger.get("decision_ledger") or {}
    authority = ledger.get("authority_ledger") or {}
    learning_ldg = ledger.get("learning_ledger") or {}

    intent = decision.get("intent") or {}
    planner_a = decision.get("planner_action")
    policy_a = decision.get("policy_action")
    mcts_a = decision.get("mcts_action")
    core_a = decision.get("core_action")
    l5_a = decision.get("l5_action")
    final_a = decision.get("final_action")

    proposals: list[dict[str, Any]] = []
    for src, act in (
        ("planner", planner_a),
        ("policy", policy_a),
        ("mcts", mcts_a),
    ):
        p = _proposal_from_action(src, act)
        if p:
            proposals.append(p)

    core_id = _action_label(core_a)
    final_id = _action_label(final_a)
    l5_allowed = bool(raw.get("l5_allowed", True))
    violation = decision.get("reason", "") if isinstance(decision.get("reason"), str) else ""
    l5_violation = raw.get("l5_violation") or violation
    substituted = bool(core_id and final_id and core_id != final_id)

    mem_nodes = raw.get("memory_nodes") or []
    top_similar = [str(n.get("id", n.get("node_id", ""))) for n in mem_nodes[:5]]

    gov = raw.get("governance") or {}
    conflict_map = raw.get("core_conflict_map") or authority.get("weight_distribution") or {}

    canonical: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "step_id": step_id,
        "timestamp": int(time.time()),
        "mode": raw.get("mode", "run"),
        "mode_zh": _MODE_ZH.get(str(raw.get("mode", "run")), "运行"),
        "paused": bool(raw.get("paused", False)),
        "input": {
            "observation_dim": len(raw.get("latent") or []),
            "latent_2d": raw.get("latent_2d") or [0.0, 0.0],
            "uncertainty": float(raw.get("uncertainty", 0.0)),
            "goal": str(intent.get("preferred_action") or intent.get("direction") or ""),
            "goal_zh": str(intent.get("direction") or ""),
        },
        "proposals": proposals,
        "semantic": {
            "annotation": str(intent.get("reasoning") or raw.get("intent_reasoning") or ""),
            "direction": str(intent.get("direction") or raw.get("intent_direction") or ""),
            "direction_zh": _DIRECTION_ZH.get(str(intent.get("direction") or ""), ""),
            "confidence": float(intent.get("confidence") or raw.get("intent_confidence") or 0.0),
            "source_mix": intent.get("source_mix") or raw.get("intent_source_mix") or {},
            "preferred_action": str(intent.get("preferred_action") or raw.get("intent_preferred_action") or ""),
            "weight": float((decision.get("source_weights") or {}).get("semantic", 0.25)),
        },
        "core": {
            "fusion_type": "weighted_argmax",
            "fusion_type_zh": "加权极大化融合",
            "enabled": raw.get("authority_core") == "cognitive_core",
            "dominant_source": str(raw.get("core_dominant_source") or authority.get("dominant_source") or ""),
            "dominant_source_zh": _SOURCE_ZH.get(
                str(raw.get("core_dominant_source") or authority.get("dominant_source") or ""), ""
            ),
            "scores": _core_scores_from_action(core_a),
            "selected_action": core_id,
            "confidence": float(raw.get("core_confidence") or authority.get("core_confidence") or 0.0),
            "decision_margin": float(raw.get("decision_margin") or authority.get("decision_margin") or 0.0),
            "conflict_entropy": float(raw.get("conflict_entropy") or authority.get("conflict_entropy") or 0.0),
            "conflict_map": conflict_map,
        },
        "l5": {
            "risk_raw": float(raw.get("l5_risk_raw", 0.0)),
            "risk": float(raw.get("l5_risk", 0.0)),
            "allowed": l5_allowed,
            "decision": _l5_decision_label(l5_allowed, core_id, final_id, l5_violation),
            "decision_zh": _L5_DECISION_ZH.get(
                _l5_decision_label(l5_allowed, core_id, final_id, l5_violation), "通过"
            ),
            "substitution": substituted,
            "override_by_l5": bool(authority.get("override_by_l5", substituted)),
            "allow_logit_shape": False,
            "action_before": core_id,
            "action_after": _action_label(l5_a) or final_id,
            "violation": l5_violation or None,
        },
        "execution": {
            "final_action": final_id,
            "final_index": int(final_a.get("index", 0)) if final_a else 0,
            "sampled_action": raw.get("sampled_action_id"),
            "was_substituted": substituted,
            "execution_authority": str(raw.get("execution_authority") or ""),
            "env_reward": float(raw.get("task_reward", raw.get("reward", 0.0))),
            "total_reward": float(raw.get("reward", 0.0)),
            "cumulative_reward": float(raw.get("total_reward", 0.0)),
            "rollbacks": int(raw.get("rollbacks", 0)),
            "violations": int(raw.get("violations", 0)),
        },
        "learning": {
            "credit": float(raw.get("credit_stable", 0.0)),
            "baseline": float(raw.get("credit_baseline", 0.0)),
            "td_credit": float(raw.get("credit_td") or raw.get("credit_stable") or 0.0),
            "cf_credit": float(raw.get("credit_cf") or 0.0),
            "td_error": float(raw.get("credit_td", 0.0)) - float(raw.get("credit_baseline", 0.0)),
            "policy_update": bool(raw.get("policy_loss") is not None and float(raw.get("policy_loss", 0)) != 0),
            "policy_loss": float(raw.get("policy_loss", 0.0)),
            "wm_loss": float(raw.get("wm_loss", 0.0)),
            "log_prob_used": str(learning_ldg.get("log_prob_used") or "executed_action"),
            "log_prob_used_zh": "仅执行动作",
            "executed_only": True,
        },
        "memory": {
            "retrieved_nodes": len(mem_nodes),
            "top_similar": top_similar,
            "nodes": mem_nodes[:20],
            "edges": (raw.get("memory_edges") or [])[:30],
            "retrieval_type": "cosine_on",
            "retrieval_type_zh": "余弦全扫描 O(n)",
        },
        "world_model": {
            "factory": {
                "entry": str(raw.get("wm_factory", {}).get("entry", "core.world_model.WorldModel")),
                "entry_zh": str(raw.get("wm_factory", {}).get("entry_zh", "世界模型工厂")),
                "module": str(raw.get("wm_factory", {}).get("module", "core/world_model.py")),
                "implementation": str(raw.get("wm_factory", {}).get("implementation", "")),
                "backend": str(raw.get("wm_factory", {}).get("backend", raw.get("backend", ""))),
                "obs_dim": int(raw.get("wm_factory", {}).get("obs_dim", 0)),
                "latent_dim": int(raw.get("wm_factory", {}).get("latent_dim", 0)),
                "action_dim": int(raw.get("wm_factory", {}).get("action_dim", 4)),
                "kl_beta": float(raw.get("wm_factory", {}).get("kl_beta", 0.0)),
                "ema_tau": float(raw.get("wm_factory", {}).get("ema_tau", 0.0)),
                "train_steps": int(raw.get("wm_factory", {}).get("train_steps", 0)),
                "capabilities": raw.get("wm_factory", {}).get("capabilities", []),
                "capabilities_zh": raw.get("wm_factory", {}).get("capabilities_zh", []),
                "metrics": raw.get("wm_factory", {}).get("metrics", {}),
                "ema_norm": float(raw.get("wm_factory", {}).get("ema_norm", 0.0)),
                "imagined_horizon": int(raw.get("wm_factory", {}).get("imagined_horizon", 0)),
                "imagined_returns": raw.get("wm_factory", {}).get("imagined_returns", []),
                "epistemic_reward": float(raw.get("wm_factory", {}).get("epistemic_reward", 0.0)),
                "posterior_norm": float(raw.get("wm_factory", {}).get("posterior_norm", 0.0)),
                "prior_norm": float(raw.get("wm_factory", {}).get("prior_norm", 0.0)),
            },
            "uncertainty": float(raw.get("uncertainty", 0.0)),
            "drift": float(raw.get("drift", 0.0)),
            "wm_loss": float(raw.get("wm_loss", 0.0)),
            "latent_dim": len(raw.get("latent") or []),
            "latent_trajectory": raw.get("latent_trajectory") or [],
            "collapse_score": float(raw.get("latent_collapse_score", 0.0)),
            "collapsed": bool(raw.get("latent_collapsed", False)),
            "collapse_reason": str(raw.get("latent_collapse_reason") or ""),
        },
        "telemetry": {
            "l5_substitution_rate": float(gov.get("l5_substitution_rate", 0.0)),
            "core_match": float(gov.get("core_vs_executed_match_rate", 0.0)),
            "sampled_match": float(gov.get("sampled_vs_executed_match_rate", 0.0)),
            "drift": float(gov.get("policy_alignment_drift", raw.get("drift", 0.0))),
            "dominant_source_distribution": gov.get("dominant_source_distribution") or {},
            "governance_flags": gov.get("governance_flags") or [],
            "architecture_status": str(raw.get("architecture_status", "")),
            "architecture_phase": str(raw.get("architecture_phase", "")),
            "scorecard": raw.get("scorecard") or {},
        },
        "audit": {
            "ledger": ledger,
            "ledger_recent": raw.get("ledger_recent") or [],
            "planner_trace": raw.get("planner_trace") or [],
            "reward_history": raw.get("reward_history") or [],
            "entropy_history": raw.get("entropy_history") or [],
        },
    }
    return canonical


_MODE_ZH = {"run": "运行", "train": "训练", "explore": "探索"}
_DIRECTION_ZH = {
    "EXPLORE": "探索",
    "EXPLOIT": "利用",
    "RECOVER": "恢复",
    "IDLE": "空闲",
}
_L5_DECISION_ZH = {
    "pass": "通过",
    "deny": "拒绝",
    "fallback": "回退",
    "substitute": "替换",
}


def decompose_events(canonical: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one canonical step into ordered WebSocket phase events."""
    step_id = canonical.get("step_id", 0)
    ts = canonical.get("timestamp", int(time.time()))
    base = {"schema_version": SCHEMA_VERSION, "step_id": step_id, "timestamp": ts}

    return [
        {**base, "event": "step_start", "data": {"mode": canonical.get("mode_zh"), "input": canonical.get("input")}},
        {**base, "event": "proposal", "data": canonical.get("proposals", [])},
        {**base, "event": "semantic", "data": canonical.get("semantic", {})},
        {**base, "event": "core_fusion", "data": canonical.get("core", {})},
        {**base, "event": "l5_gate", "data": canonical.get("l5", {})},
        {**base, "event": "execution", "data": canonical.get("execution", {})},
        {**base, "event": "learning_update", "data": canonical.get("learning", {})},
        {**base, "event": "memory", "data": canonical.get("memory", {})},
        {**base, "event": "world_model", "data": canonical.get("world_model", {})},
        {**base, "event": "telemetry", "data": canonical.get("telemetry", {})},
        {**base, "event": "step_end", "data": canonical},
    ]


def wrap_snapshot(raw: dict[str, Any], *, emit_events: bool = False) -> dict[str, Any]:
    """Full Frontend OS wire message."""
    canonical = serialize_step(raw)
    msg: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event": "step_snapshot",
        "timestamp": canonical["timestamp"],
        "step_id": canonical["step_id"],
        "canonical": canonical,
    }
    if emit_events:
        msg["events"] = decompose_events(canonical)
    return msg
