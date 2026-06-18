"""Ledger OS unit tests."""

import unittest

import numpy as np
import yaml
from pathlib import Path

from core.loop import MQNNLoop, RunMode
from core.state import Action, Latent
from training.ppo import PPOPolicy
from utils.ledger_os import LedgerRecorder


class TestLedgerOS(unittest.TestCase):
    def test_ppo_binds_executed_action(self):
        policy = PPOPolicy(latent_dim=4)
        latent = Latent(vector=np.ones(4, dtype=np.float32), uncertainty=0.1)
        sampled, _, _ = policy.sample(latent, explore=0.5)
        executed_index = (sampled.index + 1) % 4
        policy.update_executed(latent, executed_index, credit=0.5, reward=1.0)
        meta = policy.last_update_meta or {}
        self.assertEqual(meta.get("log_prob_used"), "executed_action")
        self.assertEqual(meta.get("executed_index"), executed_index)
        self.assertNotEqual(meta.get("executed_index"), sampled.index)

    def test_ledger_recorder_three_books(self):
        rec = LedgerRecorder()
        bundle = rec.record_step(
            1,
            intent={"direction": "EXPLORE", "confidence": 0.8, "source_mix": {}, "reasoning": "test"},
            planner_action=Action("explore", 1),
            policy_action=Action("exploit", 2),
            mcts_action=None,
            core_action=Action("explore", 1),
            arbiter_action=None,
            l5_action=Action("explore", 1),
            final_action=Action("explore", 1),
            planner_weight=0.55,
            policy_weight=0.45,
            mcts_weight=0.0,
            arb_conflict=True,
            l5_allowed=True,
            l5_violation=None,
            arbiter_source="cognitive_core",
            core_meta={
                "authority_core": "cognitive_core",
                "dominant_source": "semantic",
                "core_confidence": 0.8,
                "decision_margin": 0.2,
                "conflict_entropy": 0.5,
                "conflict_map": {"planner": 1.0, "policy": 0.0},
            },
            learning_meta={
                "log_prob_used": "executed_action",
                "log_prob_value": -0.5,
                "credit_source": "final_action",
            },
        )
        d = bundle.decision.to_dict()
        self.assertEqual(d["final_action"]["action_id"], "explore")
        self.assertIn("core=", d["reason"])
        self.assertEqual(bundle.authority.authority_core, "cognitive_core")
        self.assertEqual(bundle.learning.log_prob_used, "executed_action")

    def test_loop_emits_ledger_payload(self):
        cfg = yaml.safe_load(
            Path(__file__).resolve().parents[1].joinpath("config/default.yaml").read_text(encoding="utf-8")
        )
        cfg["backend"] = "numpy"
        loop = MQNNLoop(cfg)
        loop.set_mode(RunMode.TRAIN.value)
        loop.step_once()
        tel = loop.get_telemetry()
        self.assertIn("ledger", tel)
        self.assertIn("decision_ledger", tel["ledger"])
        self.assertIn("intent", tel["ledger"]["decision_ledger"])
        self.assertIn("authority_ledger", tel["ledger"])
        self.assertIn("learning_ledger", tel["ledger"])
        self.assertEqual(tel["ledger"]["learning_ledger"]["log_prob_used"], "executed_action")
        self.assertEqual(tel["executed_action_id"], tel["ledger"]["decision_ledger"]["final_action"]["action_id"])
        self.assertEqual(tel.get("authority_core"), "cognitive_core")
        self.assertEqual(tel["ledger"]["learning_ledger"]["log_prob_used"], "executed_action")

    def test_governance_metrics_after_steps(self):
        rec = LedgerRecorder()
        for i in range(5):
            core = Action("explore", 1)
            final = Action("explore", 1) if i < 4 else Action("idle", 0)
            rec.record_step(
                i + 1,
                intent={"direction": "EXPLORE", "confidence": 0.8, "source_mix": {}, "reasoning": "t"},
                planner_action=Action("explore", 1),
                policy_action=Action("exploit", 2),
                mcts_action=None,
                core_action=core,
                arbiter_action=None,
                l5_action=final,
                final_action=final,
                planner_weight=0.5,
                policy_weight=0.5,
                mcts_weight=0.0,
                arb_conflict=False,
                l5_allowed=True,
                l5_violation=None,
                arbiter_source="cognitive_core",
                core_meta={
                    "authority_core": "cognitive_core",
                    "dominant_source": "planner",
                    "core_confidence": 0.8,
                    "decision_margin": 0.2,
                    "conflict_entropy": 0.1,
                    "conflict_map": {},
                },
            )
        gov = rec.export_governance()
        self.assertEqual(gov["total_steps"], 5)
        self.assertAlmostEqual(gov["core_vs_executed_match_rate"], 0.8, places=5)
        self.assertGreater(gov["policy_alignment_drift"], 0.0)
        self.assertIn("planner", gov["dominant_source_distribution"])
        self.assertEqual(gov["architecture_status"], "ARCHITECTURE_FROZEN")

    def test_loop_exports_governance(self):
        cfg = yaml.safe_load(
            Path(__file__).resolve().parents[1].joinpath("config/default.yaml").read_text(encoding="utf-8")
        )
        cfg["backend"] = "numpy"
        loop = MQNNLoop(cfg)
        loop.set_mode(RunMode.TRAIN.value)
        for _ in range(3):
            loop.step_once()
        tel = loop.get_telemetry()
        self.assertEqual(tel.get("architecture_status"), "ARCHITECTURE_FROZEN")
        self.assertEqual(tel.get("architecture_phase"), "CONTROL_PLATEAU")
        self.assertIn("governance", tel)
        self.assertIn("l5_substitution_rate", tel["governance"])
        self.assertIn("governance_flags", tel["governance"])
        self.assertIn("name_truth", tel)
        self.assertEqual(tel.get("scorecard", {}).get("completion_score"), 70)
        self.assertEqual(tel.get("scorecard", {}).get("convergence_score"), 78)


if __name__ == "__main__":
    unittest.main()
