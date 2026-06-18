"""L5 约束内核工厂 — auto fallback to NumPy when PyTorch unavailable.

架构：L5 系统约束层
  - torch/numpy → validate_and_shape(State, Latent, Action)  [Agent OS 生产线]
  - violation   → l5_violation_kernel.py + l5_violation_protocol.py  [v0.7 治理线]

详见：architecture.py
"""

from __future__ import annotations

from typing import Any


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def create_l5_kernel(latent_dim: int = 32, backend: str = "auto", **kwargs: Any):
    mode = backend.lower()
    if mode == "auto":
        mode = "torch" if _torch_available() else "numpy"

    if mode == "torch":
        from core.l5_kernel_torch import TorchL5Kernel

        return TorchL5Kernel(latent_dim=latent_dim, **kwargs)

    from core.l5_kernel_numpy import NumpyL5Kernel

    return NumpyL5Kernel(latent_dim=latent_dim, **kwargs)


class L5Kernel:
    def __new__(cls, latent_dim: int = 32, backend: str = "auto", **kwargs: Any):
        return create_l5_kernel(latent_dim=latent_dim, backend=backend, **kwargs)
