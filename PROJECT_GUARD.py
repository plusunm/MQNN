"""MQNN Project Convergence Guard — single source of truth enforcement."""

from __future__ import annotations

import sys
from pathlib import Path

TRUSTED_ROOT = Path(r"D:\完美版\mqnn_v1").resolve()

FORBIDDEN_PATHS = [
    Path(r"D:\完美版\loop.py"),
    Path(r"D:\完美版\state.py"),
    Path(r"D:\完美版\identity_drift.py"),
    Path(r"D:\完美版\run_mqnn.py"),
    Path(r"D:\完美版\mqnn_runtime"),
    Path(r"D:\完美版\_legacy_backup"),
]

FORBIDDEN_PATH_FRAGMENTS = (
    "mqnn_runtime",
    "_legacy_backup",
    r"D:\完美版\loop.py",
    r"D:\完美版\state.py",
    r"D:\完美版\identity_drift.py",
    r"D:\完美版\run_mqnn.py",
)

VALID_ENTRYPOINT = TRUSTED_ROOT / "main.py"


def assert_safe_import(path: str) -> None:
    """Raise if path resolves to a frozen legacy module."""
    normalized = str(Path(path).resolve())
    for forbidden in FORBIDDEN_PATHS:
        fp = str(forbidden.resolve())
        if normalized == fp or normalized.startswith(fp + "\\") or normalized.startswith(fp + "/"):
            raise RuntimeError(f"[MQNN GUARD] Forbidden legacy module: {path}")


def sanitize_sys_path() -> None:
    """Remove legacy directories from import search path."""
    cleaned: list[str] = []
    for entry in sys.path:
        norm = entry.replace("/", "\\").lower()
        if any(frag.replace("/", "\\").lower() in norm for frag in FORBIDDEN_PATH_FRAGMENTS):
            continue
        if norm.endswith(r"d:\完美版") or norm.endswith("d:\\完美版"):
            continue
        cleaned.append(entry)
    root = str(TRUSTED_ROOT)
    if root not in cleaned:
        cleaned.insert(0, root)
    sys.path[:] = cleaned


def assert_trusted_cwd() -> None:
    """Ensure process is not launched with legacy cwd on sys.path."""
    sanitize_sys_path()


def bootstrap() -> None:
    """Call once at process entry before any project imports."""
    assert_trusted_cwd()
    if not TRUSTED_ROOT.is_dir():
        raise RuntimeError(f"[MQNN GUARD] Trusted root missing: {TRUSTED_ROOT}")
    if not VALID_ENTRYPOINT.is_file():
        raise RuntimeError(f"[MQNN GUARD] Valid entrypoint missing: {VALID_ENTRYPOINT}")
