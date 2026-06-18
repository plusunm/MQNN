"""Phase 5 budget guards — cap MCTS sims, train steps, evolver mutations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BudgetSnapshot:
    mcts_simulations_used: int = 0
    train_steps_used: int = 0
    evolver_mutations_used: int = 0
    mcts_blocked: bool = False
    train_blocked: bool = False
    evolver_blocked: bool = False


class BudgetGuard:
    def __init__(self, config: dict | None = None) -> None:
        cfg = config or {}
        self.max_mcts_simulations = int(cfg.get("max_mcts_simulations", 16))
        self.max_train_steps = int(cfg.get("max_train_steps", 0))  # 0 = unlimited
        self.max_evolver_mutations = int(cfg.get("max_evolver_mutations", 20))
        self.mcts_sim_budget_per_step = int(cfg.get("mcts_sim_budget_per_step", 16))
        self._mcts_used_session = 0
        self._train_used_session = 0
        self._evolver_used_session = 0
        self.last_snapshot = BudgetSnapshot()

    def allow_mcts(self, requested: int) -> int:
        if self.max_mcts_simulations > 0 and self._mcts_used_session >= self.max_mcts_simulations:
            self.last_snapshot.mcts_blocked = True
            return 0
        cap = min(requested, self.mcts_sim_budget_per_step)
        if self.max_mcts_simulations > 0:
            remaining = self.max_mcts_simulations - self._mcts_used_session
            cap = min(cap, max(0, remaining))
        self._mcts_used_session += cap
        self.last_snapshot.mcts_simulations_used = self._mcts_used_session
        self.last_snapshot.mcts_blocked = cap <= 0
        return cap

    def allow_train(self) -> bool:
        if self.max_train_steps <= 0:
            self.last_snapshot.train_blocked = False
            return True
        ok = self._train_used_session < self.max_train_steps
        self.last_snapshot.train_blocked = not ok
        return ok

    def record_train(self) -> None:
        self._train_used_session += 1
        self.last_snapshot.train_steps_used = self._train_used_session

    def allow_evolver(self) -> bool:
        ok = self._evolver_used_session < self.max_evolver_mutations
        self.last_snapshot.evolver_blocked = not ok
        return ok

    def record_evolver(self) -> None:
        self._evolver_used_session += 1
        self.last_snapshot.evolver_mutations_used = self._evolver_used_session

    def as_telemetry(self) -> dict[str, Any]:
        s = self.last_snapshot
        return {
            "budget_mcts_used": s.mcts_simulations_used,
            "budget_train_used": s.train_steps_used,
            "budget_evolver_used": s.evolver_mutations_used,
            "budget_mcts_blocked": s.mcts_blocked,
            "budget_train_blocked": s.train_blocked,
            "budget_evolver_blocked": s.evolver_blocked,
        }
