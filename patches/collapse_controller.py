"""Phase 5 collapse control — telemetry → train block + exploration dampening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from patches.collapse_detector import CollapseReport


@dataclass
class CollapseControl:
    active: bool
    block_train: bool
    exploration_scale: float
    reason: str = ""


class CollapseController:
    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.block_train_on_collapse = bool(cfg.get("block_train_on_collapse", True))
        self.exploration_scale_on_collapse = float(cfg.get("exploration_scale_on_collapse", 0.3))
        self.recovery_steps = int(cfg.get("recovery_steps", 8))
        self._active = False
        self._recovery_left = 0
        self.last_control = CollapseControl(
            active=False,
            block_train=False,
            exploration_scale=1.0,
        )

    @property
    def is_active(self) -> bool:
        return self._active

    def react(self, report: CollapseReport) -> CollapseControl:
        if report.collapsed:
            self._active = True
            self._recovery_left = self.recovery_steps
            control = CollapseControl(
                active=True,
                block_train=self.block_train_on_collapse,
                exploration_scale=self.exploration_scale_on_collapse,
                reason=report.reason,
            )
        elif self._recovery_left > 0:
            self._recovery_left -= 1
            scale = 0.5 + 0.5 * (self._recovery_left / max(self.recovery_steps, 1))
            control = CollapseControl(
                active=True,
                block_train=False,
                exploration_scale=scale,
                reason="recovering",
            )
            if self._recovery_left <= 0:
                self._active = False
        else:
            self._active = False
            control = CollapseControl(
                active=False,
                block_train=False,
                exploration_scale=1.0,
                reason=report.reason,
            )

        self.last_control = control
        return control

    def as_telemetry(self) -> dict[str, Any]:
        c = self.last_control
        return {
            "collapse_control_active": c.active,
            "collapse_train_blocked": c.block_train,
            "collapse_exploration_scale": c.exploration_scale,
            "collapse_control_reason": c.reason,
        }
