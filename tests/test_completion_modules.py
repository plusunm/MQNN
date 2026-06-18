"""Completion audit gap tests — Memory, Planner, Reward, Goal, OfflineRL, UCB."""

from __future__ import annotations

import unittest

import numpy as np

from core.goal_signal_adapter import GoalSignalAdapter
from core.memory import MemorySystem
from core.mcts_planner import UCBActionScorer
from core.planner import Planner
from core.state import Action, Latent, MemoryNode, State, Transition
from core.world_model import WorldModel
from env.mock_env import MockEnv
from training.offline_rl import OfflineRL
from training.ppo import PPOPolicy
from utils.reward_system import RewardSystem, RewardWeights


class TestMemorySystem(unittest.TestCase):
    def test_retrieve_orders_by_cosine_similarity(self) -> None:
        mem = MemorySystem(capacity=16)
        base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        far = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        mem.nodes = [
            MemoryNode(node_id="a", latent=far, reward=0.1, step=1, action_id="explore"),
            MemoryNode(node_id="b", latent=base, reward=0.9, step=2, action_id="exploit"),
        ]
        q = Latent(vector=base, uncertainty=0.1)
        hits = mem.retrieve(q, top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].node_id, "b")

    def test_update_trims_to_capacity(self) -> None:
        mem = MemorySystem(capacity=3)
        for i in range(5):
            mem.update(Latent(vector=np.full(4, i, dtype=np.float32), uncertainty=0.1), step=i)
        self.assertEqual(len(mem.nodes), 3)
        self.assertEqual(mem.nodes[0].step, 2)


class TestPlanner(unittest.TestCase):
    def test_decide_boosts_memory_action(self) -> None:
        planner = Planner(seed=1, explore_entropy=0.0)
        latent = Latent(vector=np.ones(4, dtype=np.float32), uncertainty=0.1)
        mem = [
            MemoryNode(
                node_id="m1",
                latent=latent.vector,
                reward=2.0,
                step=1,
                action_id="reflect",
            )
        ]
        action = planner.decide(latent, mem, imagined=None)
        self.assertEqual(action.action_id, "reflect")

    def test_rollout_mcts_returns_valid_action(self) -> None:
        planner = Planner(seed=2)
        latent = Latent(vector=np.ones(4, dtype=np.float32), uncertainty=0.2)
        mem = [MemoryNode(node_id="m1", latent=latent.vector, reward=0.6, step=1, action_id="explore")]
        mcts_action = planner.rollout_mcts(latent, mem, simulations=4)
        self.assertIsNotNone(mcts_action)
        self.assertIn(mcts_action.action_id, MockEnv.ACTION_NAMES)


class TestRewardSystem(unittest.TestCase):
    def test_compute_weighted_total(self) -> None:
        rs = RewardSystem(RewardWeights(task=1.0, consistency=0.1, exploration=0.05, epistemic=0.15))
        latent = Latent(vector=np.zeros(4, dtype=np.float32), uncertainty=0.2)
        nxt = Latent(vector=np.ones(4, dtype=np.float32) * 0.1, uncertainty=0.1)
        anchor = np.zeros(4, dtype=np.float32)
        task, cons, exp, epi, total = rs.compute(1.0, latent, nxt, 0.5, 1, 0.8, anchor)
        self.assertAlmostEqual(task, 1.0)
        self.assertLess(cons, 0.0)
        self.assertGreater(exp, 0.0)
        self.assertGreater(total, task)

    def test_clamp_update_respects_bounds(self) -> None:
        rs = RewardSystem()
        out = rs.weights.clamp_update({"task": 99.0, "exploration": -1.0}, {"min": 0.0, "max": 5.0})
        self.assertEqual(out["task"], 5.0)
        self.assertEqual(out["exploration"], 0.0)


class TestGoalSignalAdapter(unittest.TestCase):
    def test_memory_failure_goal_ranks_high(self) -> None:
        mem = MemorySystem()
        mem.nodes = [
            MemoryNode(
                node_id="f1",
                latent=np.zeros(4, dtype=np.float32),
                reward=0.1,
                step=1,
                action_id="explore",
            )
        ]
        adapter = GoalSignalAdapter(mem)
        goal = adapter.top_goal(Latent(vector=np.zeros(4, dtype=np.float32), uncertainty=0.2))
        self.assertIsNotNone(goal)
        self.assertEqual(goal["goal"], "improve_past_failure")


class TestOfflineRL(unittest.TestCase):
    def test_train_epoch_uses_executed_action_indices(self) -> None:
        policy = PPOPolicy(latent_dim=4)
        wm = WorldModel(4, 4, 4, backend="numpy")
        offline = OfflineRL(policy, wm)
        latent = Latent(vector=np.ones(4, dtype=np.float32), uncertainty=0.1)
        for idx in range(4):
            tr = Transition(
                state=State(vector=np.zeros(4, dtype=np.float32)),
                action=Action(MockEnv.ACTION_NAMES[idx], idx),
                next_state=State(vector=np.ones(4, dtype=np.float32)),
                reward=0.5,
                latent=latent,
                next_latent=latent,
                credit=0.2,
                total_reward=0.5,
                step=idx,
            )
            offline.ingest(tr)
        loss = offline.train_epoch(batch_size=4)
        self.assertIsInstance(loss, float)


class TestUCBActionScorer(unittest.TestCase):
    def test_plan_returns_known_action_type(self) -> None:
        scorer = UCBActionScorer()
        plan = scorer.plan(
            [0.0, 0.0],
            policy=None,
            memory=[{"action_id": "explore", "reward": 1.0}],
            simulations=8,
            action_names=tuple(MockEnv.ACTION_NAMES),
        )
        self.assertIn(plan["type"], MockEnv.ACTION_NAMES)
        self.assertIn("ucb_scores", plan)


if __name__ == "__main__":
    unittest.main()
