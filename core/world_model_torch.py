"""
MQNN RSSM World Model — Production MVP (v0.5/v0.6).

PyTorch RSSM + KL stabilization + uncertainty + reconstruction + EMA target network.
Facade `WorldModel` bridges numpy State/Latent datatypes used by the runtime loop.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.state import Action, Latent, State, Transition


# ---------------------------------------------------------------------------
# RSSM building blocks
# ---------------------------------------------------------------------------


class StateEncoder(nn.Module):
    def __init__(self, state_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim * 2),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.net(state)
        mean, logvar = torch.chunk(x, 2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 2.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mean + eps * std
        uncertainty = torch.mean(std, dim=-1, keepdim=True)
        return z, uncertainty, mean, logvar


class RSSMDynamics(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int) -> None:
        super().__init__()
        self.rnn = nn.GRUCell(latent_dim + action_dim, latent_dim)
        self.prior = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim * 2),
        )

    def forward(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([latent, action], dim=-1)
        h = self.rnn(x, latent)
        prior = self.prior(h)
        mean, logvar = torch.chunk(prior, 2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 2.0)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        next_latent = mean + eps * std
        return next_latent, mean, logvar


class RewardHead(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class UncertaintyHead(nn.Module):
    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class RSSMCore(nn.Module):
    """Torch RSSM core — training_step + imagination rollout."""

    def __init__(self, state_dim: int, action_dim: int, latent_dim: int = 128, kl_beta: float = 0.8) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.kl_beta = kl_beta
        self.encoder = StateEncoder(state_dim, latent_dim)
        self.dynamics = RSSMDynamics(latent_dim, action_dim)
        self.reward_head = RewardHead(latent_dim)
        self.uncertainty_head = UncertaintyHead(latent_dim)

    def kl_loss(
        self,
        post_mean: torch.Tensor,
        post_logvar: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_logvar: torch.Tensor,
    ) -> torch.Tensor:
        kl = -0.5 * torch.sum(
            1
            + (post_logvar - prior_logvar)
            - ((post_mean - prior_mean) ** 2 + torch.exp(post_logvar)) / torch.exp(prior_logvar),
            dim=-1,
        )
        return torch.mean(kl)

    def consistency_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(z1, z2)

    def training_step(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        reward: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        z, _unc, post_mean, post_logvar = self.encoder(state)
        next_z_pred, prior_mean, prior_logvar = self.dynamics(z, action)
        z_next, _, next_mean, next_logvar = self.encoder(next_state)

        recon_loss = self.consistency_loss(next_z_pred, z_next.detach())
        kl = self.kl_loss(post_mean, post_logvar, prior_mean, prior_logvar)
        reward_pred = self.reward_head(next_z_pred)
        reward_loss = F.mse_loss(reward_pred, reward)

        total_loss = recon_loss + self.kl_beta * kl + 0.5 * reward_loss
        return {
            "loss": total_loss,
            "recon": recon_loss,
            "kl": kl,
            "reward_loss": reward_loss,
        }

    @torch.no_grad()
    def imagine_step(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        next_z, _, _ = self.dynamics(latent, action)
        reward = self.reward_head(next_z)
        uncertainty = self.uncertainty_head(next_z)
        return next_z, reward, uncertainty


@torch.no_grad()
def ema_update(target_model: nn.Module, source_model: nn.Module, tau: float = 0.005) -> None:
    for tp, sp in zip(target_model.parameters(), source_model.parameters()):
        tp.data.mul_(1.0 - tau)
        tp.data.add_(tau * sp.data)


# ---------------------------------------------------------------------------
# Runtime facade (numpy ↔ torch)
# ---------------------------------------------------------------------------


class TorchWorldModel:
    """
    MQNN runtime world model wrapper.

    Keeps loop/planner/credit API stable while using RSSMCore internally.
    """

    def __init__(
        self,
        obs_dim: int = 32,
        latent_dim: int = 32,
        action_dim: int = 4,
        kl_beta: float = 0.8,
        lr: float = 1e-3,
        ema_tau: float = 0.005,
        seed: int = 7,
        device: str | torch.device | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.kl_beta = kl_beta
        self.ema_tau = ema_tau
        self.train_steps = 0
        self.last_loss = 0.0
        self._ema = np.zeros(latent_dim, dtype=np.float32)

        torch.manual_seed(seed)
        self.device = torch.device(device or "cpu")
        self.model = RSSMCore(obs_dim, action_dim, latent_dim, kl_beta).to(self.device)
        self.target = deepcopy(self.model).to(self.device)
        self.target.eval()
        for p in self.target.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self._last_metrics: Dict[str, float] = {}
        self.backend = "torch"

    @property
    def ema_latent(self) -> np.ndarray:
        return self._ema.copy()

    def _pad_state(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(self.obs_dim, dtype=np.float32)
        n = min(len(vec), self.obs_dim)
        out[:n] = vec[:n]
        return out

    def _state_tensor(self, state: State) -> torch.Tensor:
        arr = self._pad_state(state.vector)
        return torch.from_numpy(arr).float().unsqueeze(0).to(self.device)

    def _action_tensor(self, action: Action) -> torch.Tensor:
        one_hot = torch.zeros(1, self.action_dim, device=self.device)
        idx = int(action.index) % self.action_dim
        one_hot[0, idx] = 1.0
        return one_hot

    def _latent_tensor(self, latent: Latent) -> torch.Tensor:
        z = latent.vector.astype(np.float32)
        if z.shape[0] != self.latent_dim:
            padded = np.zeros(self.latent_dim, dtype=np.float32)
            padded[: min(len(z), self.latent_dim)] = z[: self.latent_dim]
            z = padded
        return torch.from_numpy(z).float().unsqueeze(0).to(self.device)

    def _to_latent(
        self,
        z: torch.Tensor,
        uncertainty: torch.Tensor,
        post_mean: torch.Tensor | None = None,
        prior_mean: torch.Tensor | None = None,
    ) -> Latent:
        vec = z.detach().cpu().numpy().reshape(-1).astype(np.float32)
        unc = float(uncertainty.detach().cpu().mean().item())
        post = post_mean.detach().cpu().numpy().reshape(-1).astype(np.float32) if post_mean is not None else None
        prior = prior_mean.detach().cpu().numpy().reshape(-1).astype(np.float32) if prior_mean is not None else None
        if prior is None and np.any(self._ema):
            prior = self._ema.copy()
        return Latent(vector=vec, uncertainty=unc, posterior=post, prior=prior)

    @torch.no_grad()
    def encode(self, state: State) -> Tuple[Latent, float]:
        self.model.eval()
        st = self._state_tensor(state)
        z, uncertainty, mean, _logvar = self.model.encoder(st)
        prior = torch.from_numpy(self._ema).float().unsqueeze(0).to(self.device) if np.any(self._ema) else mean * 0.5
        latent = self._to_latent(z, uncertainty, mean, prior)
        return latent, latent.uncertainty

    @torch.no_grad()
    def predict(self, latent: Latent, action: Action) -> Tuple[Latent, float]:
        self.model.eval()
        z = self._latent_tensor(latent)
        act = self._action_tensor(action)
        next_z, prior_mean, prior_logvar = self.model.dynamics(z, act)
        reward_pred = self.model.reward_head(next_z)
        uncertainty = self.model.uncertainty_head(next_z)
        prior = prior_mean
        next_latent = self._to_latent(next_z, uncertainty, next_z, prior)
        return next_latent, float(reward_pred.item())

    def rollout(
        self,
        latent: Latent,
        planner,
        horizon: int = 3,
    ) -> List[Tuple[Action, Latent, float]]:
        self.model.eval()
        traj: List[Tuple[Action, Latent, float]] = []
        cur = latent.clone()
        with torch.no_grad():
            z = self._latent_tensor(cur)
            for _ in range(horizon):
                action = planner.propose(cur)
                act = self._action_tensor(action)
                next_z, reward, uncertainty = self.model.imagine_step(z, act)
                nxt = self._to_latent(next_z, uncertainty, next_z, next_z)
                traj.append((action, nxt, float(reward.item())))
                z = next_z
                cur = nxt
        return traj

    def epistemic_reward(self, latent: Latent, next_latent: Latent) -> float:
        pred, _ = self.predict(latent, Action(action_id="idle", index=0))
        err = float(np.linalg.norm(pred.vector - next_latent.vector))
        return float(np.clip(err * 0.12, 0.0, 0.6))

    def train_from_transition(self, transition: Transition) -> float:
        """Full RSSM training step with KL + recon + reward loss."""
        self.model.train()
        st = self._state_tensor(transition.state)
        nst = self._state_tensor(transition.next_state)
        act = self._action_tensor(transition.action)
        rew = torch.tensor([[transition.total_reward]], dtype=torch.float32, device=self.device)

        metrics = self.model.training_step(st, act, nst, rew)
        loss = metrics["loss"]

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        ema_update(self.target, self.model, tau=self.ema_tau)

        self.last_loss = float(loss.detach().cpu().item())
        self._last_metrics = {k: float(v.detach().cpu().item()) for k, v in metrics.items()}
        self.train_steps += 1
        self._ema = (
            0.05 * transition.next_latent.vector[: self.latent_dim] + 0.95 * self._ema
        ).astype(np.float32)
        return self.last_loss

    def train(
        self,
        latent: Latent,
        action: Action,
        next_latent: Latent,
        credit: float = 1.0,
    ) -> float:
        """Backward-compatible train hook (uses latent-only transition stub)."""
        stub_state = State(vector=np.zeros(self.obs_dim, dtype=np.float32))
        transition = Transition(
            state=stub_state,
            action=action,
            next_state=stub_state,
            reward=0.0,
            latent=latent,
            next_latent=next_latent,
            credit=credit,
            total_reward=0.0,
        )
        return self.train_from_transition(transition)

    def update_ema(self, sample: np.ndarray, alpha: float = 0.05) -> None:
        s = sample.astype(np.float32).reshape(-1)
        if s.shape[0] != self.latent_dim:
            padded = np.zeros(self.latent_dim, dtype=np.float32)
            padded[: min(len(s), self.latent_dim)] = s[: self.latent_dim]
            s = padded
        self._ema = (alpha * s + (1.0 - alpha) * self._ema).astype(np.float32)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "model": {k: v.cpu().clone() for k, v in self.model.state_dict().items()},
            "target": {k: v.cpu().clone() for k, v in self.target.state_dict().items()},
            "optimizer": self.optimizer.state_dict(),
            "ema": self._ema.copy(),
            "train_steps": self.train_steps,
            "last_loss": self.last_loss,
        }

    def load_snapshot(self, snap: Dict[str, Any]) -> None:
        if "model" in snap:
            self.model.load_state_dict(snap["model"])
            if "target" in snap:
                self.target.load_state_dict(snap["target"])
            else:
                self.target.load_state_dict(snap["model"])
            if "optimizer" in snap:
                self.optimizer.load_state_dict(snap["optimizer"])
        else:
            # legacy numpy snapshot — re-init only ema
            if "ema" in snap:
                self._ema = snap["ema"].copy()
        self.train_steps = int(snap.get("train_steps", 0))
        self.last_loss = float(snap.get("last_loss", 0.0))

    def metrics(self) -> Dict[str, float]:
        return dict(self._last_metrics)
