"""Train / harness config helpers — single place for acceptance vs production backends."""

from __future__ import annotations

from copy import deepcopy


def apply_harness_config(config: dict) -> dict:
    """Return a copy tuned for fast stable acceptance (numpy, minimal CF, no alert I/O)."""
    cfg = deepcopy(config)
    train = cfg.setdefault("train", {})
    harness_backend = train.get("harness_backend", "numpy")
    cfg["backend"] = harness_backend
    credit = cfg.setdefault("credit", {})
    credit["cf_max_alts"] = int(train.get("cf_max_alts", credit.get("cf_max_alts", 1)))
    train["eval_every"] = int(train.get("eval_every", 200))
    train["batch_credit_every"] = int(train.get("batch_credit_every", 32))
    return cfg


def apply_production_config(config: dict) -> dict:
    """Return a copy for normal Agent OS runtime (respects backend: auto)."""
    return deepcopy(config)
