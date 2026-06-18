"""Phase 7 Semantic Kernel tests."""

import unittest

import numpy as np

from core.decision_arbiter import DecisionArbiter
from core.semantic_kernel import SemanticKernel
from core.state import Action, Latent


class TestSemanticKernel(unittest.TestCase):
    def test_synthesize_intent(self):
        kernel = SemanticKernel({"enabled": True})
        intent = kernel.synthesize(
            planner=Action("explore", 1, confidence=0.7),
            policy=Action("exploit", 2, confidence=0.6),
            goal={"goal": "reduce_world_model_uncertainty", "score": 0.9},
            mcts=None,
            mode="train",
            uncertainty=0.3,
            memory_size=4,
        )
        self.assertIn(intent.direction, ("RUN", "EXPLORE", "CORRECT", "AVOID"))
        self.assertGreater(intent.confidence, 0.0)
        self.assertIn("planner", intent.source_mix)

    def test_arbiter_resolve_from_intent(self):
        kernel = SemanticKernel()
        arb = DecisionArbiter()
        intent = kernel.synthesize(
            planner=Action("idle", 0),
            policy=Action("explore", 1),
            goal=None,
            mcts=None,
            mode="explore",
            uncertainty=0.8,
        )
        result = arb.resolve_from_intent(
            intent,
            Action("idle", 0),
            Action("explore", 1),
            mode="explore",
        )
        self.assertEqual(result.source, "intent")
        self.assertEqual(result.intent_direction, intent.direction)


if __name__ == "__main__":
    unittest.main()
