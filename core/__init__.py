"""
MQNN v0.7 认知核心导出 + L5 违规协议

架构索引：architecture.py

本包包含两套并行模块（勿混用 import）：

  [Agent OS 生产线]
    loop.MQNNLoop, state, buffer, memory, planner, credit
    world_model (factory), l5_kernel (factory)

  [v0.7 认知 / 治理线]
    cognitive_loop.CognitiveLoop, goal_generator, mcts_planner
    graph_memory, credit_assigner, strategy_evolver
    l5_violation_protocol, l5_violation_kernel, drift_detector
"""

from core.credit import CreditAssigner as MainCreditAssigner
from core.credit_assigner import CognitiveCreditAssigner
from core.goal_generator import GoalGenerator
from core.graph_memory import GraphMemory
from core.l5_violation_kernel import L5Kernel as ViolationL5Kernel
from core.l5_violation_protocol import (
    ActionType,
    ViolationDecision,
    ViolationEvent,
    ViolationLevel,
    ViolationProtocolEngine,
)
from core.cognitive_loop import CognitiveLoop, CognitiveStepResult
from core.mcts_planner import MCTSPlanner
from core.reasoning_trace import ReasoningTrace
from core.strategy_evolver import SimplePolicy, StrategyEvolver
from core.world_model_stub import WorldModel as StubWorldModel

__all__ = [
    "ActionType",
    "MainCreditAssigner",
    "CognitiveCreditAssigner",
    "CognitiveLoop",
    "CognitiveStepResult",
    "GoalGenerator",
    "GraphMemory",
    "MCTSPlanner",
    "ReasoningTrace",
    "SimplePolicy",
    "StrategyEvolver",
    "StubWorldModel",
    "ViolationDecision",
    "ViolationEvent",
    "ViolationL5Kernel",
    "ViolationLevel",
    "ViolationProtocolEngine",
]
