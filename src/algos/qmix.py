"""CleanRL-style QMIX (Rashid et al., 2018) with IGM & Monotonicity Bottleneck Diagnostics (RQ4).

Implements:
  - Decentralised per-agent utility networks Q_i(o_t^i, a_t^i) (parameter-shared with agent-ID).
  - Hypernetwork mixing network Q_tot(s_t, Q_1, ..., Q_N) enforcing non-negative weights
    |W_1(s_t)| >= 0, |W_2(s_t)| >= 0 so dQ_tot / dQ_i >= 0 (sufficient condition for IGM).
  - Real PyTorch mechanistic diagnostics:
      * Bellman TD-error mean & std
      * Mixing hypernetwork weight distributions |W_1(s)|, |W_2(s)|
      * Exact PyTorch autograd Jacobian dQ_tot / dQ_i (min, mean, fraction near zero)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.algos.ippo import _ortho_init
from src.envs.telemetry import EpisodeTelemetry
from src.utils.logger import ExperimentLogger
from src.utils.seeding import get_device, set_global_seed


class AgentQNetwork(nn.Module):
    """Decentralised per-agent Q-value network Q_i(o_t^i, e_i, a_t^i)."""

    def __init__(self, obs_in_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(obs_in_dim, hidden_dim)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.ReLU(),
            _ortho_init(nn.Linear(hidden_dim, act_dim), std=0.1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)  # [..., act_dim]


class QMIXMixer(nn.Module):
    """QMIX monotonic hypernetwork mixer enforcing dQ_tot / dQ_i >= 0."""

    def __init__(
        self,
        num_agents: int,
        state_dim: int,
        embed_dim: int = 32,
        hypernet_hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_agents = int(num_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(embed_dim)

        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_hidden_dim),
            nn.ReLU(),
            nn.Linear(hypernet_hidden_dim, num_agents * embed_dim),
        )
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)

        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_hidden_dim),
            nn.ReLU(),
            nn.Linear(hypernet_hidden_dim, embed_dim),
        )
        self.hyper_v = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(
        self, agent_qs: torch.Tensor, states: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix per-agent Q-values `[B, N]` conditioned on global state `[B, S]`."""
        bs = agent_qs.shape[0]
        q_in = agent_qs.view(bs, 1, self.num_agents)  # [B, 1, N]

        w1 = torch.abs(self.hyper_w1(states)).view(bs, self.num_agents, self.embed_dim)
        b1 = self.hyper_b1(states).view(bs, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(q_in, w1) + b1)  # [B, 1, E]

        w2 = torch.abs(self.hyper_w2(states)).view(bs, self.embed_dim, 1)
        v = self.hyper_v(states).view(bs, 1, 1)
        q_tot = (torch.bmm(hidden, w2) + v).view(bs)  # [B]

        if return_weights:
            return q_tot, w1, w2
        return q_tot

    def compute_monotonicity_jacobian(
        self, agent_qs: torch.Tensor, states: torch.Tensor
    ) -> np.ndarray:
        """Compute exact PyTorch autograd Jacobian dQ_tot / dQ_i of shape [B, N]."""
        q_req = agent_qs.detach().clone().requires_grad_(True)
        q_tot = self.forward(q_req, states.detach())
        grads = torch.autograd.grad(
            outputs=q_tot.sum(), inputs=q_req, create_graph=False, retain_graph=False
        )[0]
        return grads.detach().cpu().numpy()


@dataclass
class QMIXConfig:
    """Hyperparameters for off-policy QMIX."""

    gamma: float = 0.99
    hidden_dim: int = 128
    mixer_embed_dim: int = 32
    hypernet_hidden_dim: int = 64
    lr: float = 5e-4
    max_grad_norm: float = 5.0
    buffer_episodes: int = 500
    batch_episodes: int = 16
    target_update_interval: int = 20
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 150
    total_episodes: int = 200
    updates_per_episode: int = 4
    device: str = "auto"

    @classmethod
    def from_yaml(cls, algo_cfg: Dict[str, Any], smoke_test: bool = False) -> "QMIXConfig":
        common = algo_cfg["common"]
        qm = algo_cfg["qmix"]
        return cls(
            gamma=float(common["gamma"]),
            hidden_dim=int(common["hidden_dim"]),
            device=str(common.get("device", "auto")),
            lr=float(qm["lr"]),
            buffer_episodes=int(qm["buffer_episodes"]),
            batch_episodes=int(qm["smoke_batch_episodes"] if smoke_test else qm["batch_episodes"]),
            target_update_interval=int(4 if smoke_test else qm["target_update_interval"]),
            eps_start=float(qm["eps_start"]),
            eps_end=float(qm["eps_end"]),
            eps_decay_episodes=int(6 if smoke_test else qm["eps_decay_episodes"]),
            mixer_embed_dim=int(qm["mixer_embed_dim"]),
            hypernet_hidden_dim=int(qm["hypernet_hidden_dim"]),
            total_episodes=int(qm["smoke_total_episodes"] if smoke_test else qm["total_episodes"]),
        )


class EpisodeReplayBuffer:
    """Off-policy episode replay buffer storing joint transitions for QMIX."""

    def __init__(self, max_episodes: int = 500) -> None:
        self.buffer: Deque[Dict[str, np.ndarray]] = deque(maxlen=max_episodes)

    def push(self, episode: Dict[str, np.ndarray]) -> None:
        self.buffer.append(episode)

    def __len__(self) -> int:
        return len(self.buffer)

    def sample_transitions(
        self, batch_episodes: int, rng: np.random.Generator
    ) -> Dict[str, np.ndarray]:
        """Sample `batch_episodes` episodes and flatten their time steps into a training batch."""
        n = min(batch_episodes, len(self.buffer))
        indices = rng.choice(len(self.buffer), size=n, replace=False)
        keys = ("obs", "state", "act", "rew", "next_obs", "next_state", "done")
        return {
            k: np.concatenate([self.buffer[int(i)][k] for i in indices], axis=0)
            for k in keys
        }


class QMIXAgent:
    """CTDE QMIX agent: decentralised argmax Q_i execution + centralised QMIXMixer training."""

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        cfg: QMIXConfig,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.num_agents = len(agent_ids)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.cfg = cfg
        self.device = get_device(cfg.device)

        self.obs_in_dim = obs_dim + self.num_agents
        self.q_net = AgentQNetwork(self.obs_in_dim, act_dim, cfg.hidden_dim).to(self.device)
        self.target_q_net = AgentQNetwork(self.obs_in_dim, act_dim, cfg.hidden_dim).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())

        self.mixer = QMIXMixer(
            num_agents=self.num_agents,
            state_dim=state_dim,
            embed_dim=cfg.mixer_embed_dim,
            hypernet_hidden_dim=cfg.hypernet_hidden_dim,
        ).to(self.device)
        self.target_mixer = QMIXMixer(
            num_agents=self.num_agents,
            state_dim=state_dim,
            embed_dim=cfg.mixer_embed_dim,
            hypernet_hidden_dim=cfg.hypernet_hidden_dim,
        ).to(self.device)
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        self.params = list(self.q_net.parameters()) + list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=cfg.lr, eps=1e-5)

    def encode_obs_batch(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """Stack `[N, obs_dim + N]` encoded local observations with agent-ID one-hot."""
        rows = []
        for idx, a in enumerate(self.agent_ids):
            oh = np.zeros(self.num_agents, dtype=np.float32)
            oh[idx] = 1.0
            rows.append(np.concatenate([obs_dict[a], oh]).astype(np.float32))
        return np.stack(rows, axis=0)

    @torch.no_grad()
    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        epsilon: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, int]:
        """Decentralised epsilon-greedy action selection via local Q_i(o_t^i, a)."""
        obs_mat = self.encode_obs_batch(obs_dict)
        q_vals = self.q_net(torch.as_tensor(obs_mat, dtype=torch.float32, device=self.device))
        greedy = torch.argmax(q_vals, dim=-1).cpu().numpy()

        actions: Dict[str, int] = {}
        for idx, a in enumerate(self.agent_ids):
            if epsilon > 0.0 and rng is not None and rng.random() < epsilon:
                actions[a] = int(rng.integers(0, self.act_dim))
            else:
                actions[a] = int(greedy[idx])
        return actions

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        """Deterministic evaluation interface compatible with `evaluate_controller`."""
        return self.act(obs, epsilon=0.0)

    def update_targets(self) -> None:
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def save(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_ids": self.agent_ids,
                "obs_dim": self.obs_dim,
                "state_dim": self.state_dim,
                "act_dim": self.act_dim,
                "q_net": self.q_net.state_dict(),
                "mixer": self.mixer.state_dict(),
            },
            ckpt_path,
        )
        return ckpt_path


class QMIXTrainer:
    """Off-policy QMIX trainer logging Bellman TD-error, mixer weights & Jacobian dQ_tot/dQ_i."""

    def __init__(
        self,
        env_factory: Callable[[int], Any],
        cfg: QMIXConfig,
        seed: int = 0,
        logger: Optional[ExperimentLogger] = None,
    ) -> None:
        self.env_factory = env_factory
        self.cfg = cfg
        self.seed = int(seed)
        self.logger = logger
        self.rng = np.random.default_rng(seed)

        set_global_seed(self.seed)
        probe_env = self.env_factory(self.seed)
        probe_env.reset(seed=self.seed)
        agent_ids = list(probe_env.possible_agents)
        obs_dim = int(probe_env.observation_spaces[agent_ids[0]].shape[0])
        state_dim = int(probe_env.get_global_state().shape[0])
        act_dim = int(probe_env.action_spaces[agent_ids[0]].n)
        probe_env.close()

        self.agent = QMIXAgent(
            agent_ids=agent_ids,
            obs_dim=obs_dim,
            state_dim=state_dim,
            act_dim=act_dim,
            cfg=cfg,
        )
        self.replay = EpisodeReplayBuffer(max_episodes=cfg.buffer_episodes)
        self.last_w1_samples: np.ndarray = np.array([], dtype=np.float32)
        self.last_w2_samples: np.ndarray = np.array([], dtype=np.float32)
        self.last_jacobian_samples: np.ndarray = np.array([], dtype=np.float32)

    def _epsilon_for_episode(self, ep: int) -> float:
        frac = min(1.0, float(ep - 1) / max(1, self.cfg.eps_decay_episodes))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def _run_episode(self, ep_idx: int, epsilon: float) -> Tuple[Dict[str, np.ndarray], EpisodeTelemetry]:
        ep_seed = self.seed * 1000 + ep_idx
        env = self.env_factory(ep_seed)
        obs, _ = env.reset(seed=ep_seed)
        state = env.get_global_state()

        obs_list, state_list, act_list, rew_list = [], [], [], []
        next_obs_list, next_state_list, done_list = [], [], []

        while env.agents:
            obs_mat = self.agent.encode_obs_batch(obs)
            actions = self.agent.act(obs, epsilon=epsilon, rng=self.rng)
            act_vec = np.array([actions[a] for a in self.agent.agent_ids], dtype=np.int64)

            next_obs, rewards, terms, truncs, _ = env.step(actions)
            next_state = env.get_global_state()
            done_flag = 1.0 if (all(terms.values()) or all(truncs.values())) else 0.0
            team_rew = float(rewards[self.agent.agent_ids[0]])

            obs_list.append(obs_mat)
            state_list.append(state)
            act_list.append(act_vec)
            rew_list.append(team_rew)
            next_obs_list.append(self.agent.encode_obs_batch(next_obs))
            next_state_list.append(next_state)
            done_list.append(done_flag)

            obs, state = next_obs, next_state
            if done_flag > 0.5:
                break

        telem = env.get_episode_telemetry()
        env.close()

        episode_data = {
            "obs": np.asarray(obs_list, dtype=np.float32),           # [T, N, obs_in]
            "state": np.asarray(state_list, dtype=np.float32),       # [T, S]
            "act": np.asarray(act_list, dtype=np.int64),             # [T, N]
            "rew": np.asarray(rew_list, dtype=np.float32),           # [T]
            "next_obs": np.asarray(next_obs_list, dtype=np.float32), # [T, N, obs_in]
            "next_state": np.asarray(next_state_list, dtype=np.float32),
            "done": np.asarray(done_list, dtype=np.float32),         # [T]
        }
        return episode_data, telem

    def _qmix_update(self) -> Dict[str, float]:
        """Run off-policy Double-QMIX TD updates and log mixer weights & monotonicity Jacobian."""
        device = self.agent.device
        td_errs, q_tots, q_is = [], [], []
        w1_means, w1_stds, w2_means, w2_stds = [], [], [], []
        jac_means, jac_mins, jac_near_zero = [], [], []

        for _ in range(self.cfg.updates_per_episode):
            batch = self.replay.sample_transitions(self.cfg.batch_episodes, self.rng)
            obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
            state_t = torch.as_tensor(batch["state"], dtype=torch.float32, device=device)
            act_t = torch.as_tensor(batch["act"], dtype=torch.int64, device=device)
            rew_t = torch.as_tensor(batch["rew"], dtype=torch.float32, device=device)
            next_obs_t = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=device)
            next_state_t = torch.as_tensor(batch["next_state"], dtype=torch.float32, device=device)
            done_t = torch.as_tensor(batch["done"], dtype=torch.float32, device=device)

            # Chosen Q_i(o_t^i, a_t^i): [B, N]
            q_all = self.agent.q_net(obs_t)  # [B, N, A]
            chosen_q = q_all.gather(-1, act_t.unsqueeze(-1)).squeeze(-1)  # [B, N]
            q_tot, w1, w2 = self.agent.mixer(chosen_q, state_t, return_weights=True)

            # Double-QMIX target: select argmax with online Q_net, evaluate with target Q_net
            with torch.no_grad():
                next_q_online = self.agent.q_net(next_obs_t)
                next_best_a = torch.argmax(next_q_online, dim=-1, keepdim=True)
                next_q_target = self.agent.target_q_net(next_obs_t).gather(-1, next_best_a).squeeze(-1)
                target_q_tot = self.agent.target_mixer(next_q_target, next_state_t)
                td_target = rew_t + self.cfg.gamma * (1.0 - done_t) * target_q_tot

            td_error = q_tot - td_target
            loss = F.smooth_l1_loss(q_tot, td_target)

            self.agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.agent.params, self.cfg.max_grad_norm)
            self.agent.optimizer.step()

            # Exact autograd Jacobian dQ_tot / dQ_i (RQ4 monotonicity diagnostic)
            jac = self.agent.mixer.compute_monotonicity_jacobian(chosen_q, state_t)

            td_errs.append(float(td_error.detach().abs().mean().item()))
            q_tots.append(float(q_tot.detach().mean().item()))
            q_is.append(float(chosen_q.detach().mean().item()))
            w1_np = w1.detach().cpu().numpy().reshape(-1)
            w2_np = w2.detach().cpu().numpy().reshape(-1)
            w1_means.append(float(w1_np.mean()))
            w1_stds.append(float(w1_np.std()))
            w2_means.append(float(w2_np.mean()))
            w2_stds.append(float(w2_np.std()))
            jac_means.append(float(jac.mean()))
            jac_mins.append(float(jac.min()))
            jac_near_zero.append(float(np.mean(jac < 1e-3)))

            self.last_w1_samples = w1_np[:2000]
            self.last_w2_samples = w2_np[:2000]
            self.last_jacobian_samples = jac.reshape(-1)[:2000]

        return {
            "bellman_td_error_mean": float(np.mean(td_errs)),
            "q_tot_mean": float(np.mean(q_tots)),
            "q_i_mean": float(np.mean(q_is)),
            "w1_mean": float(np.mean(w1_means)),
            "w1_std": float(np.mean(w1_stds)),
            "w2_mean": float(np.mean(w2_means)),
            "w2_std": float(np.mean(w2_stds)),
            "dq_tot_dq_i_mean": float(np.mean(jac_means)),
            "dq_tot_dq_i_min": float(np.min(jac_mins)),
            "dq_tot_dq_i_frac_near_zero": float(np.mean(jac_near_zero)),
        }

    def train(self, checkpoint_path: Optional[str | Path] = None) -> Tuple[pd.DataFrame, List[EpisodeTelemetry]]:
        """Run off-policy QMIX training loop and return (diagnostics_df, episode_telemetries)."""
        rows: List[Dict[str, Any]] = []
        telems: List[EpisodeTelemetry] = []

        for ep in range(1, self.cfg.total_episodes + 1):
            eps = self._epsilon_for_episode(ep)
            ep_data, telem = self._run_episode(ep, epsilon=eps)
            self.replay.push(ep_data)
            telems.append(telem)

            if len(self.replay) >= min(2, self.cfg.batch_episodes):
                stats = self._qmix_update()
            else:
                stats = {
                    "bellman_td_error_mean": float("nan"),
                    "q_tot_mean": float("nan"),
                    "q_i_mean": float("nan"),
                    "w1_mean": float("nan"),
                    "w1_std": float("nan"),
                    "w2_mean": float("nan"),
                    "w2_std": float("nan"),
                    "dq_tot_dq_i_mean": float("nan"),
                    "dq_tot_dq_i_min": float("nan"),
                    "dq_tot_dq_i_frac_near_zero": float("nan"),
                }

            if ep % self.cfg.target_update_interval == 0:
                self.agent.update_targets()

            row = {
                "episode": ep,
                "seed": self.seed,
                "epsilon": eps,
                "rollout_return_disc": telem.episode_return_discounted,
                "rollout_travel_time_sec": telem.avg_travel_time_sec,
                "rollout_queue_length": telem.avg_queue_length,
                "rollout_safety_violations": telem.safety_violation_count,
                **stats,
            }
            rows.append(row)
            if self.logger is not None:
                self.logger.log_diagnostics(row, step=ep)

        if checkpoint_path is not None:
            self.agent.save(checkpoint_path)

        return pd.DataFrame(rows), telems
