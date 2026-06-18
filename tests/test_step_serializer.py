"""Tests for Frontend OS step serializer."""

from __future__ import annotations

import unittest

from utils.step_serializer import SCHEMA_VERSION, decompose_events, serialize_step, wrap_snapshot


class TestStepSerializer(unittest.TestCase):
    def test_serialize_minimal(self) -> None:
        raw = {
            "step": 1,
            "mode": "train",
            "ledger": {
                "decision_ledger": {
                    "intent": {"direction": "EXPLORE", "confidence": 0.8, "reasoning": "test"},
                    "planner_action": {"action_id": "explore", "index": 1, "confidence": 0.7, "risk_score": 0.1},
                    "core_action": {"action_id": "explore", "index": 1, "confidence": 0.71, "logits": [0.1, 0.71, 0.2, 0.05]},
                    "final_action": {"action_id": "explore", "index": 1, "confidence": 0.71},
                    "source_weights": {"semantic": 0.25},
                },
                "authority_ledger": {"dominant_source": "planner", "core_confidence": 0.71},
                "learning_ledger": {"log_prob_used": "executed_action"},
            },
            "l5_allowed": True,
            "l5_risk": 0.23,
            "authority_core": "cognitive_core",
            "core_dominant_source": "planner",
            "governance": {"l5_substitution_rate": 0.0, "core_vs_executed_match_rate": 1.0},
        }
        c = serialize_step(raw)
        self.assertEqual(c["schema_version"], SCHEMA_VERSION)
        self.assertEqual(c["step_id"], 1)
        self.assertEqual(c["mode_zh"], "训练")
        self.assertEqual(len(c["proposals"]), 1)
        self.assertEqual(c["core"]["selected_action"], "explore")
        self.assertIn("explore", c["core"]["scores"])
        self.assertEqual(c["l5"]["decision"], "pass")

    def test_decompose_events_order(self) -> None:
        c = serialize_step({"step": 2, "ledger": {}})
        events = decompose_events(c)
        self.assertEqual(events[0]["event"], "step_start")
        self.assertEqual(events[-1]["event"], "step_end")

    def test_wrap_snapshot(self) -> None:
        msg = wrap_snapshot({"step": 3, "ledger": {}}, emit_events=True)
        self.assertEqual(msg["event"], "step_snapshot")
        self.assertIn("canonical", msg)
        self.assertIn("events", msg)


if __name__ == "__main__":
    unittest.main()
