"""UCB action scorer for planner proposals [Runtime A extension]

Not a full MCTS tree search — memory-stat UCB only.
Historical class name: MCTSPlanner.
"""

from __future__ import annotations

import math
import random
from typing import Any


class MCTSPlanner:
    def plan(
        self,
        latent: Any,
        policy: Any,
        *,
        goal: dict[str, Any] | None = None,
        memory: list[dict[str, Any]] | None = None,
        simulations: int = 16,
        action_names: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        names = action_names or ("explore", "exploit", "reflect")
        ucb = self._ucb_scores(names, memory or [], simulations=simulations)
        best_name = max(ucb, key=ucb.get)
        memory_bias = len(memory or []) * 0.01
        return {
            "type": best_name,
            "goal": (goal or {}).get("goal", "default"),
            "confidence": min(1.0, 0.5 + memory_bias + ucb[best_name] * 0.1),
            "simulations": simulations,
            "ucb_scores": ucb,
        }

    def _ucb_scores(
        self,
        action_names: tuple[str, ...],
        memory: list[dict[str, Any]],
        *,
        simulations: int,
    ) -> dict[str, float]:
        counts = {name: 1.0 for name in action_names}
        values = {name: 0.0 for name in action_names}

        for item in memory:
            aid = str(item.get("action_id", ""))
            if aid not in counts:
                continue
            values[aid] += float(item.get("reward", 0.0))
            counts[aid] += 1.0

        total = sum(counts.values()) + float(simulations)
        scores: dict[str, float] = {}
        for name in action_names:
            exploit = values[name] / counts[name]
            explore = math.sqrt(2.0 * math.log(total + 1.0) / counts[name])
            scores[name] = exploit + explore + random.uniform(-0.01, 0.01)
        return scores


# Historical alias — not Monte Carlo Tree Search.
UCBActionScorer = MCTSPlanner
