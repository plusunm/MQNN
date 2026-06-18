"""Tests for MQNN v0.7 autonomous cognitive loop."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.cognitive_loop import CognitiveLoop
from core.goal_generator import GoalGenerator
from core.graph_memory import GraphMemory
from core.strategy_evolver import SimplePolicy, StrategyEvolver
from core.world_model_stub import WorldModel


class FakeEnv:
    def __init__(self) -> None:
        self._step = 0

    def observe(self) -> dict:
        return {"features": [0.1 * self._step, 0.2, 0.3], "step": self._step}

    def step(self, action: dict) -> tuple[dict, float]:
        self._step += 1
        reward = 0.8 if action.get("type") == "explore" else 0.2
        return {"features": [0.1 * self._step, 0.2, 0.3], "step": self._step}, reward


class TestGoalGenerator(unittest.TestCase):
    def test_generates_ranked_goals(self) -> None:
        wm = WorldModel()
        mem = GraphMemory()
        mem.add_event([0.1], {"type": "a"}, {}, reward=0.1)
        gen = GoalGenerator(wm, mem)

        goals = gen.generate_goals([0.1, 0.2])
        self.assertGreaterEqual(len(goals), 2)
        self.assertGreaterEqual(goals[0]["score"], goals[-1]["score"])


class TestCognitiveLoop(unittest.TestCase):
    def test_single_step_runs_full_pipeline(self) -> None:
        loop = CognitiveLoop(env=FakeEnv())
        result = loop.step(log=None)

        self.assertIsNotNone(result.active_goal)
        self.assertIn("goal", result.active_goal)
        self.assertIn("type", result.action)
        self.assertIsInstance(result.credit, dict)


class TestStrategyEvolver(unittest.TestCase):
    def test_mutate_creates_new_policy(self) -> None:
        evolver = StrategyEvolver()
        policy = SimplePolicy([1.0, 2.0, 3.0])
        mutated = evolver.mutate(policy, performance_signal=0.2)

        self.assertIsNot(mutated, policy)
        self.assertNotEqual(mutated.weights, policy.weights)


if __name__ == "__main__":
    unittest.main()
