"""Phase 5 decision arbiter unit tests."""

import unittest

from core.decision_arbiter import DecisionArbiter
from core.state import Action


class TestDecisionArbiter(unittest.TestCase):
    def test_run_mode_planner_only(self):
        arb = DecisionArbiter({"enabled": True})
        planner = Action("explore", 1, logits=[0.1, 0.9, 0.2, 0.3])
        policy = Action("exploit", 2, logits=[0.2, 0.1, 0.9, 0.1])
        result = arb.resolve(planner, policy, mode="run")
        self.assertEqual(result.source, "planner")
        self.assertEqual(result.action.index, planner.index)

    def test_train_fuses_logits(self):
        arb = DecisionArbiter({"enabled": True})
        planner = Action("explore", 1, logits=[0.1, 0.9, 0.2, 0.3])
        policy = Action("exploit", 2, logits=[0.2, 0.1, 0.9, 0.1])
        result = arb.resolve(planner, policy, mode="train")
        self.assertEqual(result.source, "fused")
        self.assertTrue(result.conflict)


if __name__ == "__main__":
    unittest.main()
