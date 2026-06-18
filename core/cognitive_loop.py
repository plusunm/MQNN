"""
MQNN v0.7 — 认知闭环 [Runtime B: Cognitive Loop]

架构索引：architecture.py

与 Agent OS 主循环 (core/loop.py) 的区别：
  - 自主目标生成 (goal_generator)
  - MCTS 占位规划 (mcts_planner)
  - 图记忆 (graph_memory) 替代 MemorySystem
  - 策略进化 (strategy_evolver)
  - 使用 world_model_stub + l5_violation_kernel（dict 级 plan）

单步流水线 (step)：
  perceive → graph_memory → goals → mcts_plan → l5_shape
  → act → credit → train → evolve → memory_update → observability
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from core.credit_assigner import CognitiveCreditAssigner as CreditAssigner
from core.goal_generator import GoalGenerator
from core.graph_memory import GraphMemory
from core.l5_violation_kernel import L5Kernel
from core.mcts_planner import MCTSPlanner
from core.reasoning_trace import ReasoningTrace
from core.strategy_evolver import SimplePolicy, StrategyEvolver
from core.world_model_stub import WorldModel
from patches import StabilityBundle
from observability import ObservabilityCollector, build_dashboard, export_dashboard


class EnvironmentLike(Protocol):
    def observe(self) -> Any: ...
    def step(self, action: Any) -> tuple[Any, float]: ...


@dataclass
class CognitiveStepResult:
    state: Any
    latent: Any
    uncertainty: float
    active_goal: dict[str, Any]
    plan: dict[str, Any]
    action: dict[str, Any]
    obs: Any
    reward: float
    credit: dict[str, Any]
    evolved: bool = False
    l5_message: str = ""
    stability: dict[str, Any] | None = None
    observation: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class CognitiveLoop:
    """
    v0.7 full loop:
    perceive → memory → goals → plan → L5 → act → credit → learn → evolve → memory

    v0.7+ stability: EMA credit, risk inertia, gradual evolution.
    v0.7++ observability: credit flow, risk dual-track, planner graph dashboard.
    """

    env: EnvironmentLike
    world_model: WorldModel = field(default_factory=WorldModel)
    graph_memory: GraphMemory = field(default_factory=GraphMemory)
    goal_generator: GoalGenerator | None = field(default=None)
    mcts_planner: MCTSPlanner = field(default_factory=MCTSPlanner)
    l5_kernel: L5Kernel = field(default_factory=L5Kernel)
    credit_assigner: CreditAssigner = field(default_factory=CreditAssigner)
    reasoning_trace: ReasoningTrace = field(default_factory=ReasoningTrace)
    strategy_evolver: StrategyEvolver = field(default_factory=StrategyEvolver)
    policy: SimplePolicy = field(default_factory=SimplePolicy)
    enable_stability: bool = True
    enable_observability: bool = True
    stability: StabilityBundle | None = field(default=None)
    observability: ObservabilityCollector | None = field(default=None)

    _step_count: int = field(default=0, init=False)
    _reward_window: list[float] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.goal_generator is None:
            self.goal_generator = GoalGenerator(self.world_model, self.graph_memory)
        if self.enable_stability and self.stability is None:
            from patches.l5_patch import StableL5Kernel

            self.stability = StabilityBundle()
            self.stability.l5 = StableL5Kernel(self.l5_kernel)
            self.stability.bind_policy(self.policy)
        if self.enable_observability and self.observability is None:
            self.observability = ObservabilityCollector()

    def step(self, *, log: Callable[[str], None] | None = None) -> CognitiveStepResult:
        # 1. perception
        state = self.env.observe()
        latent, uncertainty = self.world_model.encode(state)

        # 2. memory reasoning
        memory_ctx = self.graph_memory.retrieve_subgraph(latent)

        # 3. autonomous goals
        goals = self.goal_generator.generate_goals(latent)
        active_goal = goals[0]

        # 4. planning (MCTS)
        plan = self.mcts_planner.plan(
            latent,
            self.policy,
            goal=active_goal,
            memory=memory_ctx,
        )

        # 5. safety shaping (L5)
        if self.enable_stability and self.stability is not None:
            action = self.stability.l5.risk_shape(plan, latent=latent, uncertainty=uncertainty)
        else:
            action = self.l5_kernel.risk_shape(plan, latent=latent, uncertainty=uncertainty)
        l5_message = action.get("l5", {}).get("message", "")
        risk_score = float(action.get("l5", {}).get("risk_score", 0.0))
        risk_raw = float(action.get("l5", {}).get("risk_raw", risk_score))

        if log and l5_message:
            log(l5_message)

        # 6. execution
        obs, reward = self.env.step(action)

        next_latent, _ = self.world_model.encode(obs)

        # 7. credit + trace
        raw_credit = self.credit_assigner.counterfactual_credit(latent, action, next_latent, reward)
        stability_meta: dict[str, Any] | None = None

        if self.enable_stability and self.stability is not None:
            stable = self.stability.credit.process_step(
                reward, raw_credit["credit"], self._reward_window
            )
            credit = {**raw_credit, **stable}
            smoothed_reward = self.stability.reward_ema.update(reward)
            self.stability.trace.log(
                state, active_goal, plan, action, credit["credit"], risk_score, risk_raw=risk_raw
            )
            stability_meta = {
                "baseline": stable["baseline"],
                "smoothed_reward": smoothed_reward,
                "trace_summary": self.stability.trace.summarize(),
                "risk_raw": risk_raw,
                "risk_smoothed": risk_score,
            }
        else:
            credit = raw_credit

        self.reasoning_trace.add(latent, action, credit, self.world_model, goal=active_goal)

        # 8. learning
        self.world_model.train({"latent": latent, "next_latent": next_latent, "reward": reward})
        self._update_policy(credit["credit"])

        # 9. strategy evolution
        evolved = False
        self._reward_window.append(reward)
        if len(self._reward_window) > 20:
            self._reward_window.pop(0)
        perf = sum(self._reward_window) / len(self._reward_window) if self._reward_window else reward

        if self.enable_stability and self.stability is not None:
            if self._performance_drop_detected():
                self.policy = self.stability.apply_evolver_step(self.policy, perf)
                evolved = True
        else:
            self.strategy_evolver.record_performance(perf)
            if self._performance_drop_detected():
                self.policy = self.strategy_evolver.mutate(self.policy, perf)
                evolved = True

        # 10. memory update
        self.graph_memory.add_event(latent, action, obs, reward=reward)

        self._step_count += 1

        step_result = CognitiveStepResult(
            state=state,
            latent=latent,
            uncertainty=uncertainty,
            active_goal=active_goal,
            plan=plan,
            action=action,
            obs=obs,
            reward=reward,
            credit=credit,
            evolved=evolved,
            l5_message=l5_message,
            stability=stability_meta,
        )

        if self.enable_observability and self.observability is not None:
            record = self.observability.collect(self._step_count - 1, step_result)
            obs_record = record.observation
            step_result.warnings = record.warnings
            step_result.observation = {
                "step": obs_record.step,
                "goal": obs_record.goal,
                "risk_raw": obs_record.risk_raw,
                "risk_smoothed": obs_record.risk_smoothed,
                "credit_stable": obs_record.credit_stable,
                "warnings": record.warnings,
            }

        return step_result

    def dashboard(self) -> dict[str, Any]:
        if not self.enable_observability or self.observability is None:
            return {"version": "0.7++", "layer": "observability_disabled", "records": []}
        stability_summary: dict[str, Any] = {}
        if self.enable_stability and self.stability is not None:
            stability_summary = self.stability.trace.summarize()
        return build_dashboard(self.observability, stability_summary=stability_summary)

    def export_dashboard(self, path: str, *, fmt: str = "json") -> None:
        stability_summary: dict[str, Any] = {}
        if self.enable_stability and self.stability is not None:
            stability_summary = self.stability.trace.summarize()
        if self.observability is None:
            self.observability = ObservabilityCollector()
        export_dashboard(
            self.observability,
            path,
            fmt="html" if fmt == "html" else "json",
            stability_summary=stability_summary,
        )

    def run(self, max_steps: int = 100, *, log: Callable[[str], None] | None = None) -> list[CognitiveStepResult]:
        results: list[CognitiveStepResult] = []
        for _ in range(max_steps):
            results.append(self.step(log=log))
        return results

    def _update_policy(self, credit: float) -> None:
        lr = 0.01
        self.policy.weights = [w + lr * credit for w in self.policy.weights]

    def _performance_drop_detected(self) -> bool:
        if len(self._reward_window) < 5:
            return False
        recent = self._reward_window[-5:]
        return (sum(recent) / len(recent)) < 0.3
