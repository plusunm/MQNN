"""Latent planner — Agent OS proposal generator [Runtime A]

Heuristic + imagination rollout weighted decision proposals.
UCB scorer extension: `rollout_mcts()` delegates to `mcts_planner.UCBActionScorer` (not tree search).
"""

from __future__ import annotations

import random
from typing import Any, List, Optional

import numpy as np

from core.state import Action, Latent, MemoryNode, PlannerStep
from env.mock_env import MockEnv


class Planner:
    ACTION_NAMES = MockEnv.ACTION_NAMES

    def __init__(self, seed: int = 42, explore_entropy: float = 0.0) -> None:
        self.rng = random.Random(seed)
        self.explore_entropy = explore_entropy
        self.trace: List[PlannerStep] = []
        self.last_imagined_return = 0.0

    def set_entropy(self, value: float) -> None:
        self.explore_entropy = max(0.0, min(1.0, value))

    def propose(self, latent: Latent) -> Action:
        idx = self.rng.randrange(len(self.ACTION_NAMES))
        return Action(
            action_id=self.ACTION_NAMES[idx],
            index=idx,
            params={"phase": "rollout"},
            confidence=1.0 - latent.uncertainty,
        )

    def decide(
        self,
        latent: Latent,
        memory: List[MemoryNode],
        imagined: Optional[list] = None,
    ) -> Action:
        trust = 1.0 - min(latent.uncertainty, 0.95)
        logits = np.ones(len(self.ACTION_NAMES), dtype=np.float32)

        if memory:
            best = max(memory, key=lambda n: n.reward)
            if best.action_id in self.ACTION_NAMES:
                bi = self.ACTION_NAMES.index(best.action_id)
                logits[bi] += 1.5 + best.reward

        if imagined:
            returns = [r for _, _, r in imagined]
            self.last_imagined_return = float(sum(returns))
            for action, _, r in imagined:
                if action.action_id in self.ACTION_NAMES:
                    ai = self.ACTION_NAMES.index(action.action_id)
                    logits[ai] += r

        if self.explore_entropy > 0:
            logits += self.rng.random() * self.explore_entropy * 2.0

        logits *= trust
        probs = logits / (logits.sum() + 1e-8)
        idx = int(np.argmax(probs))
        if self.explore_entropy > 0.5 and self.rng.random() < self.explore_entropy:
            idx = self.rng.randrange(len(self.ACTION_NAMES))

        action = Action(
            action_id=self.ACTION_NAMES[idx],
            index=idx,
            logits=logits,
            params={"source": "imagination" if imagined else "heuristic"},
            confidence=float(probs[idx]),
            risk_score=float(1.0 - trust) * 0.5,
        )
        self.trace.append(
            PlannerStep(
                step=len(self.trace),
                action_id=action.action_id,
                confidence=action.confidence,
                source=str(action.params.get("source", "heuristic")),
                imagined_return=self.last_imagined_return,
            )
        )
        if len(self.trace) > 100:
            self.trace = self.trace[-100:]
        return action

    def rollout_mcts(
        self,
        latent: Latent,
        memory: List[MemoryNode],
        mcts_planner: Any | None = None,
        *,
        simulations: int = 8,
    ) -> Action | None:
        """UCB scorer entry — returns candidate Action proposal for loop/Core fusion."""
        from core.mcts_planner import MCTSPlanner

        mcts = mcts_planner or MCTSPlanner()
        mem_ctx = [
            {"action_id": n.action_id, "reward": n.reward, "step": n.step}
            for n in memory[:8]
        ]
        latent_key = latent.vector.tolist() if hasattr(latent, "vector") else latent
        plan = mcts.plan(
            latent_key,
            policy=self,
            memory=mem_ctx,
            simulations=simulations,
            action_names=tuple(self.ACTION_NAMES),
        )
        name_map = {"idle": "idle", "explore": "explore", "exploit": "exploit", "reflect": "reflect", "refine": "reflect"}
        action_id = name_map.get(str(plan.get("type", "explore")), "explore")
        if action_id not in self.ACTION_NAMES:
            return None
        idx = self.ACTION_NAMES.index(action_id)
        return Action(
            action_id=action_id,
            index=idx,
            params={"source": "mcts", "simulations": simulations},
            confidence=float(plan.get("confidence", 0.5)),
        )

    def decide_with_mcts(
        self,
        latent: Latent,
        memory: List[MemoryNode],
        imagined: Optional[list] = None,
        *,
        mcts_planner: Any | None = None,
        simulations: int = 8,
    ) -> Action:
        """decide() + rollout_mcts() logits 融合，不重写 decide 本体。"""
        mcts_action = self.rollout_mcts(latent, memory, mcts_planner, simulations=simulations)
        action = self.decide(latent, memory, imagined)
        if mcts_action is None or mcts_action.index == action.index:
            return action
        # 轻量融合：MCTS 与启发式不一致时，按 confidence 抽样
        if self.rng.random() < mcts_action.confidence * 0.35:
            action = mcts_action
            action.params["source"] = "mcts+imagination"
            if self.trace:
                self.trace[-1] = PlannerStep(
                    step=self.trace[-1].step,
                    action_id=action.action_id,
                    confidence=action.confidence,
                    source="mcts+imagination",
                    imagined_return=self.last_imagined_return,
                )
        return action
