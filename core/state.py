"""
统一数据协议层 — MQNN 全模块通信契约

架构索引：architecture.py

类型映射：
  State      → L1 环境观测向量 (vector)
  Latent     → L3.5 世界模型潜表示 (vector + uncertainty)
  Action     → L3 规划输出 / L5 整形后动作 (index + risk_score)
  Transition → 单步学习记录 (state, action, next_state, rewards, credit)
  Telemetry  → 可观测性推送载荷 (loop → WebSocket → Dashboard)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time
import uuid

import numpy as np


def new_id() -> str:
    return str(uuid.uuid4())[:8]


@dataclass
class State:
    vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    version: str = field(default_factory=new_id)
    emotion_vector: Optional[np.ndarray] = None
    identity_snapshot: Dict[str, Any] = field(default_factory=dict)

    def clone(self) -> State:
        return State(
            vector=self.vector.copy(),
            metadata=dict(self.metadata),
            timestamp=self.timestamp,
            version=self.version,
            emotion_vector=self.emotion_vector.copy() if self.emotion_vector is not None else None,
            identity_snapshot=dict(self.identity_snapshot),
        )


@dataclass
class Latent:
    vector: np.ndarray
    uncertainty: float
    posterior: Optional[np.ndarray] = None
    prior: Optional[np.ndarray] = None

    def clone(self) -> Latent:
        return Latent(
            vector=self.vector.copy(),
            uncertainty=self.uncertainty,
            posterior=self.posterior.copy() if self.posterior is not None else None,
            prior=self.prior.copy() if self.prior is not None else None,
        )


@dataclass
class Action:
    action_id: str
    index: int
    params: Dict[str, Any] = field(default_factory=dict)
    logits: Optional[np.ndarray] = None
    risk_score: float = 0.0
    confidence: float = 1.0

    def clone(self) -> Action:
        return Action(
            action_id=self.action_id,
            index=self.index,
            params=dict(self.params),
            logits=self.logits.copy() if self.logits is not None else None,
            risk_score=self.risk_score,
            confidence=self.confidence,
        )


@dataclass
class Transition:
    state: State
    action: Action
    next_state: State
    reward: float
    latent: Latent
    next_latent: Latent
    credit: float = 0.0
    task_reward: float = 0.0
    consistency_reward: float = 0.0
    exploration_reward: float = 0.0
    epistemic_reward: float = 0.0
    total_reward: float = 0.0
    step: int = 0


@dataclass
class MemoryNode:
    node_id: str
    latent: np.ndarray
    reward: float
    step: int
    action_id: str


@dataclass
class MemoryEdge:
    source: str
    target: str
    weight: float


@dataclass
class PlannerStep:
    step: int
    action_id: str
    confidence: float
    source: str
    imagined_return: float


@dataclass
class L5Decision:
    action: Action
    risk_score: float
    allowed: bool
    shaping_factor: float = 1.0
    violation_reason: Optional[str] = None


@dataclass
class Telemetry:
    step: int
    mode: str
    paused: bool
    reward: float
    total_reward: float
    task_reward: float
    consistency_reward: float
    exploration_reward: float
    epistemic_reward: float
    latent: List[float]
    latent_2d: List[float]
    uncertainty: float
    drift: float
    entropy: float
    policy_loss: float
    wm_loss: float
    memory_nodes: List[Dict[str, Any]]
    memory_edges: List[Dict[str, Any]]
    planner_trace: List[Dict[str, Any]]
    violations: int
    rollbacks: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "mode": self.mode,
            "paused": self.paused,
            "reward": self.reward,
            "total_reward": self.total_reward,
            "task_reward": self.task_reward,
            "consistency_reward": self.consistency_reward,
            "exploration_reward": self.exploration_reward,
            "epistemic_reward": self.epistemic_reward,
            "latent": self.latent,
            "latent_2d": self.latent_2d,
            "uncertainty": self.uncertainty,
            "drift": self.drift,
            "entropy": self.entropy,
            "policy_loss": self.policy_loss,
            "wm_loss": self.wm_loss,
            "memory_nodes": self.memory_nodes,
            "memory_edges": self.memory_edges,
            "planner_trace": self.planner_trace,
            "violations": self.violations,
            "rollbacks": self.rollbacks,
        }
