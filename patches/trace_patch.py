"""MQNN v0.7+ structured reasoning trace."""

from __future__ import annotations

from typing import Any


class StableTrace:
    def __init__(self) -> None:
        self.traces: list[dict[str, Any]] = []

    def log(
        self,
        state: Any,
        goal: dict[str, Any],
        plan: dict[str, Any],
        action: dict[str, Any],
        credit: float,
        risk: float,
        *,
        risk_raw: float | None = None,
    ) -> None:
        self.traces.append(
            {
                "state": state,
                "goal": goal,
                "plan": plan,
                "action": action,
                "credit": credit,
                "risk": risk,
                "risk_raw": risk_raw if risk_raw is not None else risk,
            }
        )

    def summarize(self) -> dict[str, float | int]:
        n = len(self.traces)
        if n == 0:
            return {
                "steps": 0,
                "avg_credit": 0.0,
                "avg_risk": 0.0,
                "avg_risk_raw": 0.0,
            }
        return {
            "steps": n,
            "avg_credit": sum(t["credit"] for t in self.traces) / n,
            "avg_risk": sum(t["risk"] for t in self.traces) / n,
            "avg_risk_raw": sum(t["risk_raw"] for t in self.traces) / n,
        }
