"""
MQNN Agent OS v1 — 主心跳 [Runtime A: Agent OS]

完整架构见：architecture.py

单步流水线 (step_once)：
  1. env.observe()                         # L1 感知
  2. world_model.encode()                # L3.5 潜编码
  3. memory.retrieve()                     # L2 记忆检索
  4. world_model.rollout + planner.decide  # L3 想象 + 决策
  5. l5.validate_and_shape()             # L5 约束整形
  6. buffer.commit()                       # L1 执行缓冲
  7. env.step()                            # L1 环境反馈
  8. rewards.compute + credit.assign       # 多层奖励 + 信用
  9. [TRAIN] wm_trainer + policy.update    # L4 学习
 10. drift check → rollback               # L5 漂移回滚
 11. telemetry → observability             # 可观测性

模式：RUN / TRAIN / EXPLORE
"""

from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

from core.buffer import ExecutionBuffer
from core.credit import CreditAssigner
from core.cognitive_core import CognitiveCore
from core.decision_arbiter import DecisionArbiter
from core.goal_signal_adapter import GoalSignalAdapter
from core.l5_kernel import L5Kernel
from core.semantic_kernel import SemanticKernel
from core.memory import MemorySystem
from core.planner import Planner
from core.state import Telemetry, Transition
from core.world_model import WorldModel
from env.mock_env import MockEnv
from training.evaluator import Evaluator
from training.offline_rl import OfflineRL
from training.ppo import PPOPolicy
from training.world_model_train import WorldModelTrainer
from utils.latent_viz import project_2d
from utils.ledger_os import LedgerRecorder
from utils.reward_system import RewardSystem, RewardWeights
from observability.collector import ObservabilityCollector
from patches.collapse_detector import LatentCollapseDetector
from patches.collapse_controller import CollapseController
from patches.budget_guard import BudgetGuard
from patches.stabilizers import RiskSmoother
from core.import_policy import enforce_module

enforce_module(__name__)


class RunMode(str, Enum):
    RUN = "run"
    TRAIN = "train"
    EXPLORE = "explore"


class MQNNLoop:
    def __init__(self, config: dict) -> None:
        self.cfg = config
        obs_dim = int(config.get("obs_dim", 32))
        latent_dim = int(config.get("latent_dim", 16))
        action_dim = int(config.get("action_dim", 4))
        rw = config.get("reward_weights", {})
        backend = str(config.get("backend", "auto"))

        train_cfg = config.get("train", {})
        episode_max = train_cfg.get("episode_max_steps", 200)
        self.env = MockEnv(
            obs_dim=obs_dim,
            max_episode_steps=int(episode_max) if episode_max is not None else None,
        )
        wm_cfg = config.get("world_model", {})
        self.world_model = WorldModel(
            obs_dim,
            latent_dim,
            action_dim,
            backend=backend,
            kl_beta=float(wm_cfg.get("kl_beta", 0.8)),
            lr=float(wm_cfg.get("lr", 1e-3)),
            ema_tau=float(wm_cfg.get("ema_tau", 0.005)),
        )
        self.planner = Planner()
        self._planner_use_mcts = bool(config.get("planner", {}).get("use_mcts", False))
        self._mcts_simulations = int(config.get("planner", {}).get("mcts_simulations", 8))
        conv_cfg = config.get("convergence", {})
        self._execution_authority = str(conv_cfg.get("execution_authority", "core_veto_l5"))
        self._arbiter = DecisionArbiter(conv_cfg.get("arbiter", {}))
        self._semantic = SemanticKernel(conv_cfg.get("semantic", {}))
        self._cognitive_core = CognitiveCore(conv_cfg.get("cognitive_core", {}))
        self._semantic_goal_enabled = bool(conv_cfg.get("semantic", {}).get("enable_goal_signal", True))
        gov_cfg = conv_cfg.get("governance", {})
        self._gov_v21_max = float(gov_cfg.get("v21_unlock_substitution_rate_max", 0.10))
        self._gov_l5_tune_min = float(gov_cfg.get("l5_tune_substitution_rate_min", 0.15))
        self._budget = BudgetGuard(conv_cfg.get("budget", {}))
        self._collapse_ctrl = CollapseController(conv_cfg.get("collapse", {}))
        self._exploration_scale = 1.0
        self._collapse_train_blocked = False
        l5_cfg = config.get("l5", {})
        self.l5 = L5Kernel(
            latent_dim=latent_dim,
            backend=backend,
            max_risk=float(l5_cfg.get("max_risk", 0.85)),
            identity_drift_threshold=float(l5_cfg.get("identity_drift_threshold", 0.15)),
            allow_logit_shape=bool(l5_cfg.get("allow_logit_shape", False)),
        )
        self.backend_name = getattr(self.world_model, "backend", backend)
        credit_cfg = config.get("credit", {})
        self.credit = CreditAssigner(
            gamma=float(credit_cfg.get("gamma", 0.95)),
            lambda_=float(credit_cfg.get("lambda", 0.92)),
            lr=float(credit_cfg.get("lr", 0.12)),
            cf_weight=float(credit_cfg.get("cf_weight", 0.08)),
            cf_max_alts=int(credit_cfg.get("cf_max_alts", 3)),
        )
        self.memory = MemorySystem()
        self._goal_signal = GoalSignalAdapter(self.memory) if self._semantic_goal_enabled else None
        self.buffer = ExecutionBuffer()
        self.policy = PPOPolicy(latent_dim)
        self.wm_trainer = WorldModelTrainer(self.world_model)
        self.offline_rl = OfflineRL(self.policy, self.world_model)
        self.evaluator = Evaluator()
        self.rewards = RewardSystem(RewardWeights(**rw) if rw else None)

        self.mode = RunMode.RUN
        self.paused = True
        self.running = False
        self.step_count = 0
        self.total_reward = 0.0
        self.rollback_count = 0
        self.drift_threshold = float(config.get("drift_similarity_threshold", 0.82))
        self.snapshot_interval = int(config.get("snapshot_interval", 20))
        self.latent_history: List[np.ndarray] = []
        self.telemetry_history: List[dict] = []
        self.entropy_history: List[float] = []
        self.latest_telemetry: dict = {}
        self._lock = threading.RLock()
        self.state = self.env.reset()
        self.observability = ObservabilityCollector()
        self._risk_smoother = RiskSmoother()
        self._collapse_detector = LatentCollapseDetector()
        self._ledger = LedgerRecorder()

    def start(self) -> None:
        self.paused = False
        self.running = True

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False
        self.running = True

    def reset(self) -> None:
        with self._lock:
            self.env.reset()
            self.state = self.env.observe()
            self.step_count = 0
            self.total_reward = 0.0
            self.latent_history.clear()
            self.planner.trace.clear()
            self.observability.clear()
            self._ledger.clear()

    def set_mode(self, mode: str) -> None:
        self.mode = RunMode(mode.lower())
        if self.mode == RunMode.EXPLORE:
            self.planner.set_entropy(0.85)
        elif self.mode == RunMode.TRAIN:
            self.planner.set_entropy(0.2)
        else:
            self.planner.set_entropy(0.0)

    def set_reward_weights(self, weights: dict) -> dict:
        bounds = self.cfg.get("reward_weights_bounds", {})
        return self.rewards.weights.clamp_update(weights, bounds)

    def rollback(self) -> bool:
        snap = self.buffer.rollback()
        if snap is None:
            return False
        with self._lock:
            self.world_model.load_snapshot(snap["world_model"])
            self.policy.load_snapshot(snap["policy"])
            self.state = snap["state"].clone()
            self.rollback_count += 1
        return True

    def step_once(self) -> None:
        state = self.env.observe()
        latent, uncertainty = self.world_model.encode(state)
        anchor = self.world_model.ema_latent
        state.metadata["drift_score"] = 1.0 - _cosine(latent.vector, anchor)

        mem_nodes = self.memory.retrieve(latent)
        imagined = self.world_model.rollout(latent, self.planner, horizon=3)
        mcts_sims = self._budget.allow_mcts(self._mcts_simulations)
        mcts_action = None
        mcts_weight = 0.0
        if self._planner_use_mcts and mcts_sims > 0:
            mcts_action = self.planner.rollout_mcts(latent, mem_nodes, simulations=mcts_sims)
            if mcts_action is not None:
                mcts_weight = 0.15
        if self._planner_use_mcts and mcts_sims > 0:
            planner_plan = self.planner.decide_with_mcts(
                latent, mem_nodes, imagined, simulations=mcts_sims
            )
        else:
            planner_plan = self.planner.decide(latent, mem_nodes, imagined)

        policy_plan = None
        policy_entropy = self.policy.last_entropy
        if self.mode == RunMode.EXPLORE:
            policy_plan, _, policy_entropy = self.policy.sample(latent, explore=0.8)
        elif self.mode == RunMode.TRAIN:
            policy_plan, _, policy_entropy = self.policy.sample(latent, explore=0.15)

        active_goal = self._goal_signal.top_goal(latent) if self._goal_signal else None
        intent = self._semantic.synthesize(
            planner=planner_plan,
            policy=policy_plan,
            goal=active_goal,
            mcts=mcts_action,
            mode=self.mode.value,
            uncertainty=float(uncertainty),
            memory_size=len(mem_nodes),
        )

        core_decision = None
        arb = None
        arbiter_action = None
        if self._cognitive_core.enabled:
            core_decision = self._cognitive_core.resolve(
                planner=planner_plan,
                policy=policy_plan,
                goal=active_goal,
                mcts=mcts_action,
                semantic_intent=intent,
                mode=self.mode.value,
            )
            plan = core_decision.action
            entropy = core_decision.entropy
        else:
            if self._semantic.enabled:
                arb = self._arbiter.resolve_from_intent(
                    intent,
                    planner_plan,
                    policy_plan,
                    mode=self.mode.value,
                    policy_entropy=policy_entropy,
                    collapse_active=self._collapse_ctrl.is_active,
                )
            else:
                arb = self._arbiter.resolve(
                    planner_plan,
                    policy_plan,
                    mode=self.mode.value,
                    policy_entropy=policy_entropy,
                    collapse_active=self._collapse_ctrl.is_active,
                )
            plan = arb.action
            entropy = arb.entropy
            arbiter_action = plan.clone()

        l5_decision = self.l5.validate_and_shape(state, latent, plan)
        if not l5_decision.allowed:
            self.rollback()
            l5_action = l5_decision.action.clone()
            plan = self.l5.fallback_action()
        else:
            l5_action = l5_decision.action.clone()
            plan = l5_decision.action

        action = self.buffer.commit(plan)
        next_state, task_reward = self.env.step(action)
        next_latent, _ = self.world_model.encode(next_state)

        epistemic = self.world_model.epistemic_reward(latent, next_latent)
        task_r, cons_r, exp_r, epi_r, total_r = self.rewards.compute(
            task_reward,
            latent,
            next_latent,
            epistemic,
            action.index,
            entropy,
            anchor,
            exploration_scale=self._exploration_scale,
        )

        done = bool(getattr(self.env, "done", False))
        credit = self.credit.assign(
            latent, action, total_r, next_latent, self.world_model, done=done
        )

        transition = Transition(
            state=state,
            action=action,
            next_state=next_state,
            reward=total_r,
            latent=latent,
            next_latent=next_latent,
            credit=credit,
            task_reward=task_r,
            consistency_reward=cons_r,
            exploration_reward=exp_r,
            epistemic_reward=epi_r,
            total_reward=total_r,
            step=self.step_count,
        )

        wm_loss = 0.0
        policy_loss = 0.0
        train_allowed = (
            self.mode == RunMode.TRAIN
            and not self._collapse_train_blocked
            and self._budget.allow_train()
        )
        if train_allowed:
            wm_loss = self.wm_trainer.train_step(transition)
            policy_loss = self.policy.update_executed(
                latent, action.index, credit, total_r
            )
            self._budget.record_train()
            self.offline_rl.ingest(transition)
            if self.step_count % 10 == 0:
                self.offline_rl.train_epoch()

        if done:
            self.env.reset()
            self.credit.reset_episode()

        self.memory.update(next_latent, action, total_r, self.step_count)
        self.world_model.update_ema(next_latent.vector)
        self.latent_history.append(next_latent.vector.copy())
        if len(self.latent_history) > 120:
            self.latent_history = self.latent_history[-120:]

        drift = 1.0 - _cosine(next_latent.vector, anchor)
        if (
            self.step_count >= self.snapshot_interval
            and _cosine(next_latent.vector, anchor) < self.drift_threshold
        ):
            self.rollback()
        elif self.step_count % self.snapshot_interval == 0:
            self.buffer.push_checkpoint(
                {
                    "world_model": self.world_model.snapshot(),
                    "policy": self.policy.snapshot(),
                    "state": next_state.clone(),
                    "step": self.step_count,
                }
            )

        if not self.l5.check_constraints(next_state):
            self.l5.update_from_violations(violated=True)
            self.rollback()
        elif self.mode == RunMode.TRAIN and self.step_count % 20 == 0:
            self.l5.update_from_violations()

        self.state = next_state
        self.step_count += 1
        self.total_reward += total_r
        self.evaluator.record(total_r, wm_loss or self.world_model.last_loss)
        self.entropy_history.append(float(entropy))
        if len(self.entropy_history) > 200:
            self.entropy_history = self.entropy_history[-200:]

        learning_meta: dict[str, Any] = {
            "log_prob_used": "executed_action",
            "log_prob_value": self.policy.log_prob(latent, action.index),
            "credit_source": "final_action",
            "sampled_action_id": policy_plan.action_id if policy_plan else None,
            "sampled_action_index": int(policy_plan.index) if policy_plan else None,
            "executed_action_id": action.action_id,
            "executed_action_index": int(action.index),
            "l5_risk_hint_obs": float(getattr(self.l5, "last_risk_score", 0.0)),
            "delta_param": (
                (self.policy.last_update_meta or {}).get("delta_param")
                if train_allowed
                else None
            ),
        }
        core_meta = None
        if core_decision is not None:
            core_meta = {
                "authority_core": "cognitive_core",
                "dominant_source": core_decision.dominant_source,
                "core_confidence": core_decision.core_confidence,
                "decision_margin": core_decision.decision_margin,
                "conflict_entropy": core_decision.conflict_entropy,
                "conflict_map": core_decision.conflict_map,
            }
        ledger_bundle = self._ledger.record_step(
            self.step_count,
            intent=intent.to_dict(),
            planner_action=planner_plan.clone(),
            policy_action=policy_plan.clone() if policy_plan else None,
            mcts_action=mcts_action.clone() if mcts_action else None,
            core_action=core_decision.action.clone() if core_decision else None,
            arbiter_action=arbiter_action if arb is not None else None,
            l5_action=l5_action,
            final_action=action,
            planner_weight=float(
                core_decision.conflict_map.get("planner", 0.0)
                if core_decision
                else (arb.planner_weight if arb else 1.0)
            ),
            policy_weight=float(
                core_decision.conflict_map.get("policy", 0.0)
                if core_decision
                else (arb.policy_weight if arb else 0.0)
            ),
            mcts_weight=mcts_weight,
            arb_conflict=bool(
                core_decision.conflict_entropy > 0.5
                if core_decision
                else (arb.conflict if arb else False)
            ),
            l5_allowed=bool(l5_decision.allowed),
            l5_violation=l5_decision.violation_reason,
            arbiter_source="cognitive_core" if core_decision else str(arb.source if arb else "planner"),
            learning_meta=learning_meta,
            core_meta=core_meta,
        )

        latent_2d = project_2d(self.latent_history[-20:])
        mem_n, mem_e = self.memory.graph_export()
        tel = Telemetry(
            step=self.step_count,
            mode=self.mode.value,
            paused=self.paused,
            reward=total_r,
            total_reward=self.total_reward,
            task_reward=task_r,
            consistency_reward=cons_r,
            exploration_reward=exp_r,
            epistemic_reward=epi_r,
            latent=next_latent.vector.tolist(),
            latent_2d=latent_2d[-1] if latent_2d else [0.0, 0.0],
            uncertainty=uncertainty,
            drift=drift,
            entropy=float(entropy),
            policy_loss=float(policy_loss or self.policy.last_loss),
            wm_loss=float(wm_loss or self.world_model.last_loss),
            memory_nodes=mem_n,
            memory_edges=mem_e,
            planner_trace=[
                {
                    "step": p.step,
                    "action": p.action_id,
                    "confidence": p.confidence,
                    "source": p.source,
                    "imagined_return": p.imagined_return,
                }
                for p in self.planner.trace[-10:]
            ],
            violations=self.l5.violation_count,
            rollbacks=self.rollback_count,
        )
        payload = tel.to_dict()
        risk_raw = float(l5_decision.risk_score)
        risk_smooth = self._risk_smoother.smooth(risk_raw)
        payload["l5_risk_raw"] = risk_raw
        payload["l5_risk"] = risk_smooth
        payload["l5_allowed"] = l5_decision.allowed
        payload["backend"] = self.backend_name
        wm = self.world_model
        wm_metrics = wm.metrics() if hasattr(wm, "metrics") else {}
        post_vec = getattr(latent, "posterior", None)
        prior_vec = getattr(latent, "prior", None)
        if post_vec is None:
            post_vec = latent.vector
        if prior_vec is None:
            prior_vec = wm.ema_latent
        payload["wm_factory"] = {
            "entry": "core.world_model.WorldModel",
            "entry_zh": "世界模型工厂（Runtime A 唯一入口）",
            "module": "core/world_model.py",
            "implementation": wm.__class__.__name__,
            "backend": str(getattr(wm, "backend", self.backend_name)),
            "obs_dim": int(getattr(wm, "obs_dim", len(state.vector))),
            "latent_dim": int(getattr(wm, "latent_dim", len(latent.vector))),
            "action_dim": int(getattr(wm, "action_dim", 4)),
            "kl_beta": float(getattr(wm, "kl_beta", 0.0)),
            "ema_tau": float(getattr(wm, "ema_tau", 0.0)),
            "train_steps": int(getattr(wm, "train_steps", 0)),
            "capabilities": ["encode", "stochastic_sample", "predict", "rollout", "reward_head", "epistemic_reward", "train"],
            "capabilities_zh": ["潜编码", "随机采样", "状态预测", "想象推演", "奖励头", "认知奖励", "单步训练"],
            "metrics": wm_metrics,
            "ema_norm": float(np.linalg.norm(wm.ema_latent)),
            "imagined_horizon": len(imagined),
            "imagined_returns": [float(x[2]) for x in imagined[:5]],
            "epistemic_reward": float(epi_r),
            "posterior_norm": float(np.linalg.norm(post_vec)),
            "prior_norm": float(np.linalg.norm(prior_vec)),
        }
        collapse = self._collapse_detector.check(self.latent_history)
        collapse_ctrl = self._collapse_ctrl.react(collapse)
        self._collapse_train_blocked = collapse_ctrl.block_train
        self._exploration_scale = collapse_ctrl.exploration_scale
        payload["latent_collapse_score"] = collapse.score
        payload["latent_collapsed"] = collapse.collapsed
        payload["latent_collapse_reason"] = collapse.reason
        payload.update(self._collapse_ctrl.as_telemetry())
        if core_decision is not None:
            payload.update(self._cognitive_core.as_telemetry())
        elif arb is not None:
            payload.update(self._arbiter.as_telemetry())
        payload.update(self._semantic.as_telemetry())
        payload.update(self._budget.as_telemetry())
        payload["ledger"] = ledger_bundle.to_dict()
        payload["ledger_recent"] = self._ledger.export_recent(10)
        payload["governance"] = self._ledger.export_governance(
            v21_unlock_max=self._gov_v21_max,
            l5_tune_min=self._gov_l5_tune_min,
        )
        payload["architecture_status"] = "ARCHITECTURE_FROZEN"
        payload["architecture_phase"] = "CONTROL_PLATEAU"
        sc = self.cfg.get("scorecard", {})
        payload["scorecard"] = {
            "completion_score": int(sc.get("completion_score", 70)),
            "convergence_score": int(sc.get("convergence_score", 78)),
        }
        payload["name_truth"] = {
            "ppo": "Linear Policy Gradient",
            "mcts": "UCB Action Scorer",
            "l5": "Safety Substitution Gate",
            "cognitive_core": "Weighted Synthesis Engine",
        }
        if not self._cognitive_core.enabled:
            payload["architecture_warning"] = (
                "cognitive_core disabled: legacy arbiter path active (non-production)"
            )
        payload["executed_action_id"] = action.action_id
        payload["sampled_action_id"] = policy_plan.action_id if policy_plan else None
        payload["execution_authority"] = self._execution_authority
        payload["reward_history"] = self.evaluator.rewards[-100:]
        payload["loss_history"] = self.evaluator.losses[-100:]
        payload["entropy_history"] = self.entropy_history[-100:]
        payload["latent_trajectory"] = latent_2d

        stable_credit = self.credit.last_stable_meta or {
            "credit": float(credit),
            "baseline": self.credit.baseline,
            "td_credit": float(credit),
            "cf_credit": float(credit),
            "advantage": float(credit),
        }
        obs_record = self.observability.record_telemetry(payload, credit=stable_credit["credit"])
        payload["credit_stable"] = stable_credit["credit"]
        payload["credit_baseline"] = stable_credit.get("baseline", 0.0)
        payload["credit_td"] = stable_credit.get("td_credit")
        payload["credit_cf"] = stable_credit.get("cf_credit")
        payload["warnings"] = obs_record.warnings
        payload["alert_summary"] = self.observability.alert_summary()

        self.latest_telemetry = payload
        with self._lock:
            self.telemetry_history.append(payload)
            if len(self.telemetry_history) > 500:
                self.telemetry_history = self.telemetry_history[-500:]

    def run_background(self, sleep_s: float = 0.05) -> None:
        self.running = True
        while self.running:
            if not self.paused:
                try:
                    self.step_once()
                except Exception as exc:
                    self.latest_telemetry = {"error": str(exc), "step": self.step_count}
            time.sleep(sleep_s)

    def get_telemetry(self) -> dict:
        tel = self.latest_telemetry
        if tel:
            return dict(tel)
        return {"step": self.step_count, "paused": self.paused}


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return 1.0
    return float(np.dot(a, b) / (na * nb))
