"""MQNN v0.7++ dashboard JSON builder."""

from __future__ import annotations

from typing import Any

MQNN_VERSION = "0.7.3"


def build_dashboard(
    collector: ObservabilityCollector,
    *,
    stability_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    learning = collector.learning_summary()
    return {
        "version": MQNN_VERSION,
        "layer": "v0.7++_observability",
        "meta": {
            "total_steps": learning["steps"],
            "evolved_count": learning["evolved_count"],
        },
        "credit_flow": collector.credit_flow(),
        "risk_track": collector.risk_dual_track(),
        "planner_graph": collector.planner_decisions(),
        "stability_summary": stability_summary or {},
        "alert_summary": collector.alert_summary(),
        "thresholds": {
            "risk_smoothed": collector.thresholds.get("risk_smoothed"),
            "stagnation_window": collector.thresholds.get("stagnation_window"),
        },
        "learning_summary": learning,
        "records": collector.to_records(),
    }
