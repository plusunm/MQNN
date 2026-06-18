"""MQNN v0.7+ stability patch bundle.

架构：稳定性补丁层（跨 Runtime A / B 共用）
  StabilityConfig   → 全局阈值常量
  stabilizers       → EMA / RiskSmoother / IdentityDriftGate
  credit_patch      → 信用 baseline + clip
  trace_patch       → 规划轨迹平滑
  evolver_patch     → 渐进策略变异
  l5_patch          → 风险惯性门控
  StabilityBundle   → 一键绑定上述组件

详见：architecture.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

from core.l5_violation_kernel import L5Kernel
from core.strategy_evolver import SimplePolicy
from patches.collapse_detector import CollapseReport, LatentCollapseDetector
from patches.credit_patch import StableCreditProcessor
from patches.evolver_patch import StableStrategyEvolver, dict_to_policy, policy_to_dict
from patches.l5_patch import StableL5Kernel
from patches.stabilizers import EMA, IdentityDriftGate, RiskSmoother
from patches.stability_config import StabilityConfig
from patches.trace_patch import StableTrace


@dataclass
class StabilityBundle:
    credit: StableCreditProcessor = field(default_factory=StableCreditProcessor)
    l5: StableL5Kernel = field(default_factory=lambda: StableL5Kernel(L5Kernel()))
    trace: StableTrace = field(default_factory=StableTrace)
    reward_ema: EMA = field(default_factory=lambda: EMA(tau=StabilityConfig.EMA_TAU))
    drift_gate: IdentityDriftGate = field(
        default_factory=lambda: IdentityDriftGate(StabilityConfig.IDENTITY_DRIFT_THRESHOLD)
    )
    evolver: StableStrategyEvolver | None = None

    def bind_policy(self, policy: SimplePolicy) -> StableStrategyEvolver:
        self.evolver = StableStrategyEvolver(policy_to_dict(policy.weights))
        return self.evolver

    def apply_evolver_step(self, policy: SimplePolicy, reward_score: float) -> SimplePolicy:
        if self.evolver is None:
            self.bind_policy(policy)
        assert self.evolver is not None
        updated = self.evolver.step(reward_score)
        return SimplePolicy(weights=dict_to_policy(updated, len(policy.weights)))
