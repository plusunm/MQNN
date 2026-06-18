"""Phase 8 Cognitive Core tests."""

import unittest

import numpy as np
import yaml
from pathlib import Path

from core.cognitive_core import CognitiveCore
from core.loop import MQNNLoop, RunMode
from core.semantic_kernel import SemanticKernel
from core.state import Action


class TestCognitiveCore(unittest.TestCase):
    def test_single_dominant_source(self):
        core = CognitiveCore({"enabled": True})
        intent = SemanticKernel().synthesize(
            planner=Action("explore", 1, confidence=0.7),
            policy=Action("exploit", 2, confidence=0.6),
            goal={"goal": "reduce_world_model_uncertainty", "score": 0.9},
            mcts=None,
            mode="train",
            uncertainty=0.2,
        )
        decision = core.resolve(
            planner=Action("explore", 1, confidence=0.7),
            policy=Action("exploit", 2, confidence=0.6),
            goal={"goal": "reduce_world_model_uncertainty", "score": 0.9},
            mcts=None,
            semantic_intent=intent,
            mode="train",
        )
        self.assertIn(decision.dominant_source, CognitiveCore.SOURCES)
        self.assertEqual(decision.action.params.get("source"), "cognitive_core")
        self.assertGreaterEqual(decision.decision_margin, 0.0)

    def test_loop_uses_cognitive_core(self):
        cfg = yaml.safe_load(
            Path(__file__).resolve().parents[1].joinpath("config/default.yaml").read_text(encoding="utf-8")
        )
        cfg["backend"] = "numpy"
        loop = MQNNLoop(cfg)
        loop.set_mode(RunMode.TRAIN.value)
        loop.step_once()
        tel = loop.get_telemetry()
        self.assertEqual(tel.get("authority_core"), "cognitive_core")
        self.assertIn("core_dominant_source", tel)
        self.assertIn("core_action", tel["ledger"]["decision_ledger"])
        self.assertEqual(tel["ledger"]["authority_ledger"]["authority_core"], "cognitive_core")
        self.assertIn("decision_margin", tel["ledger"]["authority_ledger"])
        self.assertIn("override_by_l5", tel["ledger"]["authority_ledger"])


if __name__ == "__main__":
    unittest.main()
