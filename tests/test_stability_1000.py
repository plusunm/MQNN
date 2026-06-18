"""Phase 4 acceptance — stability harness for mqnn_v1 Agent OS."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from PROJECT_GUARD import bootstrap

bootstrap()

from core.loop import MQNNLoop, RunMode
from training.train_mqnn import MQNNTrainer
from utils.config_loader import load_config
from utils.train_config import apply_harness_config


class TestStabilityHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = apply_harness_config(load_config())
        cls.cfg.setdefault("train", {})
        cls.cfg["train"]["max_rollbacks"] = 100

    def test_agent_os_1000_steps_train_mode(self) -> None:
        if not os.environ.get("MQNN_LONG_TEST"):
            self.skipTest("long harness: set MQNN_LONG_TEST=1 to run 1000-step test")
        loop = MQNNLoop(self.cfg)
        trainer = MQNNTrainer(loop, self.cfg)
        report = trainer.run_steps(1000)

        self.assertFalse(report.errors, msg=str(report.errors))
        self.assertGreaterEqual(report.steps, 1000)
        self.assertLessEqual(report.rollbacks, self.cfg["train"]["max_rollbacks"])
        self.assertEqual(report.backend, "numpy")

        tel = loop.get_telemetry()
        self.assertNotIn("error", tel)
        self.assertEqual(loop.mode, RunMode.TRAIN)

    def test_credit_batch_pipeline(self) -> None:
        loop = MQNNLoop(self.cfg)
        loop.set_mode(RunMode.TRAIN.value)
        loop.observability.enable_alerts = False
        loop.reset()

        for _ in range(32):
            loop.step_once()

        credits = loop.credit.compute_batch_credits(loop.world_model)
        self.assertGreater(len(credits), 0)
        targets = loop.credit.get_training_targets(credits)
        self.assertIn("advantages", targets)
        self.assertEqual(len(targets["credits"]), len(credits))
        self.assertIsNotNone(loop.credit.last_stable_meta)

    def test_torch_backend_smoke_10_steps(self) -> None:
        if not os.environ.get("MQNN_TORCH_TEST"):
            self.skipTest("torch smoke: set MQNN_TORCH_TEST=1 to run")
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")

        cfg = load_config()
        cfg["backend"] = "torch"
        cfg.setdefault("credit", {})["cf_max_alts"] = 1
        cfg.setdefault("train", {})["max_rollbacks"] = 20

        loop = MQNNLoop(cfg)
        trainer = MQNNTrainer(loop, cfg)
        report = trainer.run_steps(10)

        self.assertFalse(report.errors, msg=str(report.errors))
        self.assertGreaterEqual(report.steps, 10)
        self.assertEqual(getattr(loop, "backend_name", ""), "torch")


if __name__ == "__main__":
    unittest.main()
