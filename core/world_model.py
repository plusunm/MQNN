"""World model factory — Agent OS 唯一 WM 入口 [Runtime A]

架构：L3.5 潜空间世界模型
  - torch  → core/world_model_torch.py  (RSSM + KL + EMA)
  - numpy  → core/world_model_numpy.py  (无 PyTorch 降级)

⚠️ 本工厂 **不** 创建 world_model_stub.py。
   Stub 仅用于认知环 B：from core.world_model_stub import WorldModel as StubWorldModel

主 loop import：from core.world_model import WorldModel
"""

from __future__ import annotations

from typing import Any


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_backend(backend: str = "auto", *, harness: bool = False) -> str:
    """Resolve backend string; harness mode forces numpy for fast acceptance."""
    if harness:
        return "numpy"
    mode = backend.lower()
    if mode == "auto":
        return "torch" if _torch_available() else "numpy"
    return mode


def create_world_model(
    obs_dim: int = 32,
    latent_dim: int = 32,
    action_dim: int = 4,
    backend: str = "auto",
    *,
    harness: bool = False,
    **kwargs: Any,
):
    mode = resolve_backend(backend, harness=harness)

    if mode == "torch":
        from core.world_model_torch import TorchWorldModel

        return TorchWorldModel(obs_dim, latent_dim, action_dim, **kwargs)

    from core.world_model_numpy import NumpyWorldModel

    return NumpyWorldModel(obs_dim, latent_dim, action_dim, **kwargs)


class WorldModel:
    """Factory — returns TorchWorldModel or NumpyWorldModel (never stub)."""

    def __new__(
        cls,
        obs_dim: int = 32,
        latent_dim: int = 32,
        action_dim: int = 4,
        backend: str = "auto",
        harness: bool = False,
        **kwargs: Any,
    ):
        return create_world_model(
            obs_dim, latent_dim, action_dim, backend=backend, harness=harness, **kwargs
        )
