"""MQNN headless training orchestrator — wraps MQNNLoop without duplicating the heartbeat."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.loop import MQNNLoop, RunMode
from training.policy_evolver import AgentPolicyEvolver
from utils.train_config import apply_harness_config


@dataclass
class TrainReport:
    steps: int = 0
    rollbacks: int = 0
    mean_reward: float = 0.0
    mean_wm_loss: float = 0.0
    backend: str = "unknown"
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and self.steps > 0


class MQNNTrainer:
    """Self-learning shell around the existing Agent OS loop."""

    def __init__(self, loop: MQNNLoop, config: dict | None = None) -> None:
        self.loop = loop
        self.cfg = config or loop.cfg
        train_cfg = self.cfg.get("train", {})
        evolver_cfg = self.cfg.get("evolver", {})
        self.eval_every = int(train_cfg.get("eval_every", 100))
        self.batch_credit_every = int(train_cfg.get("batch_credit_every", 16))
        self.max_rollbacks = int(train_cfg.get("max_rollbacks", 80))
        self.enable_evolver = bool(evolver_cfg.get("enable_in_train", False))
        self._evolver: AgentPolicyEvolver | None = None
        if self.enable_evolver:
            self._evolver = AgentPolicyEvolver(
                self.loop.policy,
                drop_threshold=float(evolver_cfg.get("drop_threshold", 0.35)),
            )

    def run_steps(self, steps: int) -> TrainReport:
        report = TrainReport(backend=str(getattr(self.loop, "backend_name", "auto")))
        self.loop.set_mode(RunMode.TRAIN.value)
        self.loop.paused = False
        # Headless train: skip per-step alert printing (major I/O bottleneck on Windows).
        self.loop.observability.enable_alerts = False
        self.loop.observability.alerts.enabled = False
        self.loop.reset()

        for _ in range(steps):
            try:
                self.loop.step_once()
            except Exception as exc:
                report.errors.append(str(exc))
                break

            report.steps = self.loop.step_count
            report.rollbacks = self.loop.rollback_count

            if self.loop.rollback_count > self.max_rollbacks:
                report.errors.append(
                    f"rollback budget exceeded ({self.loop.rollback_count}>{self.max_rollbacks})"
                )
                break

            if self.loop.step_count % self.batch_credit_every == 0:
                credits = self.loop.credit.compute_batch_credits(self.loop.world_model)
                if credits:
                    self.loop.offline_rl.apply_batch_credits(credits)
                    self.loop.credit.clear_trajectory()

            if self.loop.step_count % self.eval_every == 0:
                self._log_progress(report)
                if self._evolver is not None and self.loop._budget.allow_evolver():
                    evolved = self._evolver.maybe_evolve(report.mean_reward)
                    if evolved:
                        self.loop._budget.record_evolver()
                        print(f"[train] policy evolved (count={self._evolver.evolve_count})")

        report.mean_reward = self.loop.evaluator.mean_reward(min(100, report.steps or 1))
        report.mean_wm_loss = self.loop.evaluator.mean_loss(min(100, report.steps or 1))
        return report

    def _log_progress(self, report: TrainReport) -> None:
        tel = self.loop.get_telemetry()
        print(
            f"[train] step={report.steps} "
            f"reward={tel.get('reward', 0.0):.4f} "
            f"total={tel.get('total_reward', 0.0):.2f} "
            f"drift={tel.get('drift', 0.0):.4f} "
            f"rollbacks={report.rollbacks} "
            f"wm_loss={tel.get('wm_loss', 0.0):.4f}"
        )


def run_headless_train(config: dict, steps: int | None = None, *, harness: bool = True) -> int:
    """Entry helper for `main.py --train`."""
    cfg = apply_harness_config(config) if harness else config
    train_cfg = cfg.get("train", {})
    total = int(steps if steps is not None else train_cfg.get("steps", 1000))

    loop = MQNNLoop(cfg)
    trainer = MQNNTrainer(loop, cfg)
    report = trainer.run_steps(total)

    print("=" * 60)
    print("MQNN headless train finished")
    print(f"  backend:      {report.backend}")
    print(f"  steps:        {report.steps}/{total}")
    print(f"  rollbacks:    {report.rollbacks}")
    print(f"  mean_reward:  {report.mean_reward:.4f}")
    print(f"  mean_wm_loss: {report.mean_wm_loss:.4f}")
    if report.errors:
        print(f"  errors:       {report.errors}")
    print("=" * 60)

    return 0 if report.ok and report.steps >= total else 1
