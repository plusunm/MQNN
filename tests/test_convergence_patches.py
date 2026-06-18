"""Convergence v2.0 patch verification tests."""

import unittest

import yaml
from pathlib import Path

from core.cognitive_core import CognitiveCore
from core.l5_kernel_numpy import NumpyL5Kernel
from core.loop import MQNNLoop, RunMode
from core.semantic_kernel import SemanticKernel
from core.state import Action, Latent, State


class TestConvergencePatches(unittest.TestCase):
    def test_semantic_kernel_annotation_only(self):
        kernel = SemanticKernel({"enabled": True})
        intent = kernel.synthesize(
            planner=Action("reflect", 3, confidence=0.9),
            policy=Action("explore", 1, confidence=0.9),
            goal=None,
            mcts=Action("explore", 1),
            mode="explore",
            uncertainty=0.2,
        )
        self.assertIn("annotation_only", intent.reasoning)
        self.assertEqual(intent.direction, "RUN")

    def test_core_ignores_l5_risk_hint(self):
        core = CognitiveCore({"enabled": True})
        intent = SemanticKernel().synthesize(
            planner=Action("exploit", 2, confidence=0.9),
            policy=None,
            goal=None,
            mcts=None,
            mode="run",
        )
        decision = core.resolve(
            planner=Action("exploit", 2, confidence=0.9),
            policy=None,
            goal=None,
            mcts=None,
            semantic_intent=intent,
        )
        self.assertEqual(decision.action.index, 2)

    def test_l5_veto_only_preserves_index(self):
        l5 = NumpyL5Kernel(latent_dim=4, allow_logit_shape=False)
        state = State(vector=[0.1, 0.2, 0.3, 0.4], metadata={"drift_score": 0.0})
        latent = Latent(vector=[0.1, 0.2, 0.3, 0.4], uncertainty=0.1)
        proposed = Action(
            action_id="explore",
            index=1,
            logits=[0.1, 0.9, 0.2, 0.1],
            confidence=0.9,
            risk_score=0.1,
        )
        decision = l5.validate_and_shape(state, latent, proposed)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.action.index, 1)

    def test_loop_single_synthesis_path(self):
        cfg = yaml.safe_load(
            Path(__file__).resolve().parents[1].joinpath("config/default.yaml").read_text(encoding="utf-8")
        )
        cfg["backend"] = "numpy"
        cfg["convergence"]["cognitive_core"]["enabled"] = True
        loop = MQNNLoop(cfg)
        loop.set_mode(RunMode.TRAIN.value)
        loop.step_once()
        tel = loop.get_telemetry()
        self.assertEqual(tel.get("authority_core"), "cognitive_core")
        self.assertEqual(tel.get("execution_authority"), "core_veto_l5")
        ledger = tel["ledger"]["decision_ledger"]
        self.assertIn("core_action", ledger)
        self.assertIsNone(ledger.get("arbiter_action"))
        learning = tel["ledger"]["learning_ledger"]
        self.assertEqual(learning["log_prob_used"], "executed_action")
        if learning.get("sampled_action"):
            self.assertIn("action_id", learning["sampled_action"])


if __name__ == "__main__":
    unittest.main()
