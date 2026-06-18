"""MQNN import and agent write policy — convergence layer."""

from __future__ import annotations

import sys
from pathlib import Path

from PROJECT_GUARD import TRUSTED_ROOT, assert_safe_import

# Flat imports (core.*, api.*) resolve under TRUSTED_ROOT — allowed.
ALLOWED_TOP_LEVEL = frozenset(
    {"core", "api", "patches", "observability", "training", "utils", "env", "tests", "PROJECT_GUARD"}
)

WRITE_POLICY = {
    "allowed_dirs": [
        "mqnn_v1/core",
        "mqnn_v1/api",
        "mqnn_v1/patches",
        "mqnn_v1/training",
        "mqnn_v1/observability",
        "mqnn_v1/utils",
        "mqnn_v1/config",
        "mqnn_v1/tests",
        "mqnn_v1/frontend",
    ],
    "forbidden_dirs": [
        "mqnn_runtime",
        "_legacy_backup",
        "root",
    ],
    "single_entrypoint": "mqnn_v1/main.py",
}


def validate_import(module_name: str) -> None:
    """Reject imports outside the trusted mqnn_v1 package surface."""
    if module_name in ("__main__", "architecture", "governed_loop"):
        return
    root_name = module_name.split(".", 1)[0]
    if root_name in ALLOWED_TOP_LEVEL or module_name.startswith("mqnn_v1."):
        return
    raise ImportError(f"[MQNN POLICY] Untrusted import namespace: {module_name}")


def validate_module_file(file_path: str | None) -> None:
    """Ensure module file is not loaded from a frozen legacy path."""
    if not file_path:
        return
    assert_safe_import(file_path)
    resolved = Path(file_path).resolve()
    trusted = TRUSTED_ROOT.resolve()
    if trusted not in resolved.parents and resolved.parent != trusted:
        raise ImportError(f"[MQNN POLICY] Module outside trusted root: {file_path}")


def enforce_module(module_name: str) -> None:
    """Validate namespace and file location for the calling module."""
    validate_import(module_name)
    mod = sys.modules.get(module_name)
    if mod is not None:
        validate_module_file(getattr(mod, "__file__", None))
