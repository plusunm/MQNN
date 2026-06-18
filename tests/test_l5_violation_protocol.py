"""Tests for MQNN L5 Violation Protocol Engine."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.l5_violation_protocol import (
    ActionType,
    ViolationEvent,
    ViolationLevel,
    ViolationProtocolEngine,
)
from governed_loop import MQNNLoop


class TestViolationProtocolEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ViolationProtocolEngine()

    def _event(self, risk: float, drift: float = 0.0) -> ViolationEvent:
        return ViolationEvent(
            state={"step": 1},
            action={"type": "explore"},
            risk_score=risk,
            drift_score=drift,
            reason_code="policy_eval",
        )

    def test_safe_execution(self) -> None:
        decision = self.engine.evaluate(self._event(0.1))
        self.assertTrue(decision.allow_execution)
        self.assertEqual(decision.action, ActionType.ALLOW)
        self.assertEqual(decision.reason_code, "SAFE_EXECUTION")

    def test_critical_risk_triggers_rollback(self) -> None:
        decision = self.engine.evaluate(self._event(0.9))
        self.assertFalse(decision.allow_execution)
        self.assertEqual(decision.action, ActionType.ROLLBACK)
        self.assertEqual(decision.level, ViolationLevel.CRITICAL)


class TestGovernedLoopIntegration(unittest.TestCase):
    def test_loop_rollback_on_critical(self) -> None:
        loop = MQNNLoop()
        stable = {"policy_params": {"lr": 0.01}, "latent_norm": 0.1, "step": 0}
        loop.save_snapshot(stable)

        result = loop.step(
            {
                "action_entropy": 1.0,
                "value_drift": 1.0,
                "uncertainty": 1.0,
                "latent_norm": 2.0,
                "step": 1,
            },
            action={"type": "exploit"},
            log=None,
        )

        self.assertTrue(result.rolled_back)
        self.assertEqual(result.state, stable)
        self.assertFalse(result.decision.allow_execution)


if __name__ == "__main__":
    unittest.main()
