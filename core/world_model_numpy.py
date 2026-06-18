"""NumPy RSSM stub — runs without PyTorch (network install fallback)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from core.state import Action, Latent, State, Transition


class NumpyWorldModel:
    def __init__(
        self,
        obs_dim: int = 32,
        latent_dim: int = 32,
        action_dim: int = 4,
        kl_beta: float = 0.8,
        lr: float = 1e-3,
        ema_tau: float = 0.005,
        seed: int = 7,
        **_: Any,
    ) -> None:
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.kl_beta = kl_beta
        self.ema_tau = ema_tau
        self.backend = "numpy"
        self.rng = np.random.default_rng(seed)
        scale = 1.0 / max(np.sqrt(obs_dim), 1.0)
        self.encoder_w = self.rng.normal(0, scale, (latent_dim, obs_dim)).astype(np.float32)
        self.encoder_b = np.zeros(latent_dim, dtype=np.float32)
        self.dynamics_w = np.eye(latent_dim, dtype=np.float32) * 0.92
        self.action_embed = self.rng.normal(0, 0.06, (latent_dim, action_dim)).astype(np.float32)
        self.reward_head_w = self.rng.normal(0, 0.05, latent_dim).astype(np.float32)
        self._ema = np.zeros(latent_dim, dtype=np.float32)
        self.last_loss = 0.0
        self.train_steps = 0
        self._last_metrics: Dict[str, float] = {}

    @property
    def ema_latent(self) -> np.ndarray:
        return self._ema.copy()

    def encode(self, state: State) -> Tuple[Latent, float]:
        obs = self._pad(state.vector)
        posterior = np.tanh(self.encoder_w @ obs + self.encoder_b).astype(np.float32)
        prior = self._ema if np.any(self._ema) else posterior * 0.5
        kl = float(np.mean((posterior - prior) ** 2))
        uncertainty = float(np.clip(kl + 0.04, 0.01, 1.0))
        return Latent(
            vector=posterior,
            uncertainty=uncertainty,
            posterior=posterior.copy(),
            prior=prior.copy(),
        ), uncertainty

    def predict(self, latent: Latent, action: Action) -> Tuple[Latent, float]:
        act = self.action_embed[:, action.index % self.action_dim]
        noise = self.rng.normal(0, 0.015, self.latent_dim).astype(np.float32)
        nxt = np.tanh(self.dynamics_w @ latent.vector + act + noise).astype(np.float32)
        pred_r = float(np.tanh(self.reward_head_w @ nxt))
        return Latent(vector=nxt, uncertainty=max(latent.uncertainty * 0.96, 0.01)), pred_r

    def rollout(self, latent: Latent, planner, horizon: int = 3) -> List[Tuple[Action, Latent, float]]:
        traj: List[Tuple[Action, Latent, float]] = []
        cur = latent.clone()
        for _ in range(horizon):
            action = planner.propose(cur)
            nxt, pred_r = self.predict(cur, action)
            traj.append((action, nxt, pred_r))
            cur = nxt
        return traj

    def epistemic_reward(self, latent: Latent, next_latent: Latent) -> float:
        pred, _ = self.predict(latent, Action(action_id="idle", index=0))
        err = float(np.linalg.norm(pred.vector - next_latent.vector))
        return float(np.clip(err * 0.12, 0.0, 0.6))

    def train_from_transition(self, transition: Transition) -> float:
        target = transition.next_latent.vector
        pred, _ = self.predict(transition.latent, transition.action)
        recon = float(np.mean((pred.vector - target) ** 2))
        kl = 0.0
        if transition.latent.posterior is not None and transition.latent.prior is not None:
            kl = float(np.mean((transition.latent.posterior - transition.latent.prior) ** 2))
        loss = recon + self.kl_beta * 0.01 * kl
        lr = 0.008 * max(transition.credit, 0.01)
        grad = target - pred.vector
        self.dynamics_w += lr * 0.05 * np.outer(grad, transition.latent.vector)
        self._ema = (0.05 * target[: self.latent_dim] + 0.95 * self._ema).astype(np.float32)
        self.last_loss = loss
        self.train_steps += 1
        self._last_metrics = {"recon": recon, "kl": kl, "loss": loss}
        return loss

    def train(self, latent: Latent, action: Action, next_latent: Latent, credit: float = 1.0) -> float:
        t = Transition(
            state=State(vector=np.zeros(self.obs_dim, dtype=np.float32)),
            action=action,
            next_state=State(vector=np.zeros(self.obs_dim, dtype=np.float32)),
            reward=0.0,
            latent=latent,
            next_latent=next_latent,
            credit=credit,
        )
        return self.train_from_transition(t)

    def update_ema(self, sample: np.ndarray, alpha: float = 0.05) -> None:
        s = sample.astype(np.float32).reshape(-1)
        out = np.zeros(self.latent_dim, dtype=np.float32)
        out[: min(len(s), self.latent_dim)] = s[: self.latent_dim]
        self._ema = (alpha * out + (1.0 - alpha) * self._ema).astype(np.float32)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "backend": "numpy",
            "encoder_w": self.encoder_w.copy(),
            "encoder_b": self.encoder_b.copy(),
            "dynamics_w": self.dynamics_w.copy(),
            "ema": self._ema.copy(),
            "train_steps": self.train_steps,
        }

    def load_snapshot(self, snap: Dict[str, Any]) -> None:
        if snap.get("backend") == "numpy" or "encoder_w" in snap:
            self.encoder_w = snap["encoder_w"].copy()
            self.encoder_b = snap["encoder_b"].copy()
            self.dynamics_w = snap["dynamics_w"].copy()
            self._ema = snap.get("ema", self._ema).copy()
        elif "ema" in snap:
            self._ema = snap["ema"].copy()
        self.train_steps = int(snap.get("train_steps", 0))

    def metrics(self) -> Dict[str, float]:
        return dict(self._last_metrics)

    def _pad(self, obs: np.ndarray) -> np.ndarray:
        out = np.zeros(self.obs_dim, dtype=np.float32)
        n = min(len(obs), self.obs_dim)
        out[:n] = obs[:n]
        return out
