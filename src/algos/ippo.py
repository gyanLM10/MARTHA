"""CleanRL-style Independent PPO (IPPO) with parameter-sharing ablation and RQ1 diagnostics.

Each agent i learns a decentralised policy pi_{theta_i}(a_t^i | o_t^i) and a local
decentralised critic V_{phi_i}(o_t^i) using only its local observation o_t^i (strictly
no global state s_t). Logs real PyTorch mechanistic diagnostics per update:
  - Schulman-unbiased KL divergence D_KL(pi_old || pi_new)
  - PPO ratio clip fraction & max ratio deviation
  - TD-error drift & critic explained variance
  - Exact empirical policy-gradient variance Tr(Cov(g_theta)) across minibatches
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.envs.telemetry import EpisodeTelemetry
from src.utils.diagnostics import (
    compute_explained_variance,
    compute_kl_and_clip_diagnostics,
    compute_policy_gradient_variance,
)
from src.utils.logger import ExperimentLogger
from src.utils.seeding import get_device, set_global_seed


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class DiscreteActor(nn.Module):
    """Decentralised MLP policy pi_theta(a_t^i | o_t^i)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, act_dim), std=0.01),
        )

    def logits(self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        raw = self.net(obs)
        if action_mask is not None:
            # Mask invalid actions with large negative logit (preserves gradient on valid actions)
            valid = action_mask > 0.5
            # Guard against all-zero mask
            has_valid = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(has_valid, valid, torch.ones_like(valid))
            raw = raw.masked_fill(~safe_valid, -1e8)
        return raw

    def dist(self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> Categorical:
        return Categorical(logits=self.logits(obs, action_mask))


class LocalCritic(nn.Module):
    """Decentralised value function V_phi(o_t^i)."""

    def __init__(self, obs_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


@dataclass
class IPPOConfig:
    """Hyperparameters for IPPO training."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    hidden_dim: int = 128
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    num_minibatches: int = 4
    rollout_episodes_per_update: int = 2
    total_updates: int = 100
    parameter_sharing: bool = True
    use_action_mask: bool = False
    device: str = "auto"

    @classmethod
    def from_yaml(
        cls,
        algo_cfg: Dict[str, Any],
        smoke_test: bool = False,
        parameter_sharing: Optional[bool] = None,
    ) -> "IPPOConfig":
        common = algo_cfg["common"]
        ippo = algo_cfg["ippo"]
        return cls(
            gamma=float(common["gamma"]),
            gae_lambda=float(common["gae_lambda"]),
            hidden_dim=int(common["hidden_dim"]),
            max_grad_norm=float(common["max_grad_norm"]),
            device=str(common.get("device", "auto")),
            lr_actor=float(ippo["lr_actor"]),
            lr_critic=float(ippo["lr_critic"]),
            clip_eps=float(ippo["clip_eps"]),
            entropy_coef=float(ippo["entropy_coef"]),
            value_coef=float(ippo["value_coef"]),
            ppo_epochs=int(ippo["ppo_epochs"]),
            num_minibatches=int(ippo["num_minibatches"]),
            rollout_episodes_per_update=int(
                ippo["smoke_rollout_episodes_per_update"]
                if smoke_test
                else ippo["rollout_episodes_per_update"]
            ),
            total_updates=int(
                ippo["smoke_total_updates"] if smoke_test else ippo["total_updates"]
            ),
            parameter_sharing=(
                bool(ippo["parameter_sharing"])
                if parameter_sharing is None
                else bool(parameter_sharing)
            ),
        )


class IPPOAgent:
    """Decentralised IPPO policy & value networks (supports parameter sharing or independent nets)."""

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int,
        act_dim: int,
        cfg: IPPOConfig,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.num_agents = len(agent_ids)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.cfg = cfg
        self.device = get_device(cfg.device)
        self.parameter_sharing = bool(cfg.parameter_sharing)

        # For parameter sharing, append normalised one-hot agent ID to local obs
        self.net_obs_dim = obs_dim + self.num_agents if self.parameter_sharing else obs_dim

        if self.parameter_sharing:
            self.shared_actor = DiscreteActor(self.net_obs_dim, act_dim, cfg.hidden_dim).to(self.device)
            self.shared_critic = LocalCritic(self.net_obs_dim, cfg.hidden_dim).to(self.device)
            self.actor_opt = torch.optim.Adam(self.shared_actor.parameters(), lr=cfg.lr_actor, eps=1e-5)
            self.critic_opt = torch.optim.Adam(self.shared_critic.parameters(), lr=cfg.lr_critic, eps=1e-5)
        else:
            self.actors = nn.ModuleDict(
                {a: DiscreteActor(obs_dim, act_dim, cfg.hidden_dim).to(self.device) for a in self.agent_ids}
            )
            self.critics = nn.ModuleDict(
                {a: LocalCritic(obs_dim, cfg.hidden_dim).to(self.device) for a in self.agent_ids}
            )
            self.actor_opts = {
                a: torch.optim.Adam(self.actors[a].parameters(), lr=cfg.lr_actor, eps=1e-5)
                for a in self.agent_ids
            }
            self.critic_opts = {
                a: torch.optim.Adam(self.critics[a].parameters(), lr=cfg.lr_critic, eps=1e-5)
                for a in self.agent_ids
            }

    def _encode_obs(self, obs_np: np.ndarray, agent_idx: int) -> np.ndarray:
        if not self.parameter_sharing:
            return obs_np.astype(np.float32)
        oh = np.zeros(self.num_agents, dtype=np.float32)
        oh[agent_idx] = 1.0
        return np.concatenate([obs_np, oh]).astype(np.float32)

    def _get_actor_critic(self, agent_id: str) -> Tuple[DiscreteActor, LocalCritic]:
        if self.parameter_sharing:
            return self.shared_actor, self.shared_critic
        return self.actors[agent_id], self.critics[agent_id]

    @torch.no_grad()
    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, float]]:
        """Sample (or take greedy) decentralised actions using only local observations o_t^i."""
        actions: Dict[str, int] = {}
        logprobs: Dict[str, float] = {}
        values: Dict[str, float] = {}

        for idx, a in enumerate(self.agent_ids):
            if a not in obs_dict:
                continue
            actor, critic = self._get_actor_critic(a)
            o_t = torch.as_tensor(
                self._encode_obs(obs_dict[a], idx), dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            mask_t = None
            if self.cfg.use_action_mask and infos and a in infos and "action_mask" in infos[a]:
                mask_t = torch.as_tensor(
                    infos[a]["action_mask"], dtype=torch.float32, device=self.device
                ).unsqueeze(0)

            dist = actor.dist(o_t, mask_t)
            if deterministic:
                act_t = torch.argmax(dist.logits, dim=-1)
            else:
                act_t = dist.sample()

            actions[a] = int(act_t.item())
            logprobs[a] = float(dist.log_prob(act_t).item())
            values[a] = float(critic(o_t).item())

        return actions, logprobs, values

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        """Execute the learned stochastic Dec-POMDP policy pi_theta(a_i | o_i)."""
        actions, _, _ = self.act(obs, infos=infos, deterministic=False)
        return actions

    def save(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        state: Dict[str, Any] = {
            "agent_ids": self.agent_ids,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "parameter_sharing": self.parameter_sharing,
        }
        if self.parameter_sharing:
            state["shared_actor"] = self.shared_actor.state_dict()
            state["shared_critic"] = self.shared_critic.state_dict()
        else:
            state["actors"] = self.actors.state_dict()
            state["critics"] = self.critics.state_dict()
        torch.save(state, ckpt_path)
        return ckpt_path


class IPPOTrainer:
    """On-policy IPPO trainer with real PyTorch RQ1 non-stationarity diagnostics."""

    def __init__(
        self,
        env_factory: Callable[[int], Any],
        cfg: IPPOConfig,
        seed: int = 0,
        logger: Optional[ExperimentLogger] = None,
    ) -> None:
        self.env_factory = env_factory
        self.cfg = cfg
        self.seed = int(seed)
        self.logger = logger

        set_global_seed(self.seed)
        probe_env = self.env_factory(self.seed)
        probe_env.reset(seed=self.seed)
        agent_ids = list(probe_env.possible_agents)
        obs_dim = int(probe_env.observation_spaces[agent_ids[0]].shape[0])
        act_dim = int(probe_env.action_spaces[agent_ids[0]].n)
        probe_env.close()

        self.agent = IPPOAgent(agent_ids=agent_ids, obs_dim=obs_dim, act_dim=act_dim, cfg=cfg)
        self._prev_td_error_mean: Optional[float] = None

    def _collect_rollouts(
        self, update_idx: int
    ) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[EpisodeTelemetry]]:
        """Collect `rollout_episodes_per_update` full episodes and compute per-agent GAE."""
        per_agent_obs: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}
        per_agent_act: Dict[str, List[int]] = {a: [] for a in self.agent.agent_ids}
        per_agent_logp: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
        per_agent_val: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
        per_agent_adv: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
        per_agent_ret: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
        per_agent_td: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
        per_agent_mask: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}
        ep_telemetries: List[EpisodeTelemetry] = []

        for ep_i in range(self.cfg.rollout_episodes_per_update):
            ep_seed = self.seed * 1000 + update_idx * 10 + ep_i
            env = self.env_factory(ep_seed)
            obs, infos = env.reset(seed=ep_seed)

            ep_obs: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}
            ep_act: Dict[str, List[int]] = {a: [] for a in self.agent.agent_ids}
            ep_logp: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_val: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_rew: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_done: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_mask: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}

            while env.agents:
                actions, logprobs, values = self.agent.act(obs, infos=infos, deterministic=False)
                for idx, a in enumerate(self.agent.agent_ids):
                    ep_obs[a].append(self.agent._encode_obs(obs[a], idx))
                    ep_act[a].append(actions[a])
                    ep_logp[a].append(logprobs[a])
                    ep_val[a].append(values[a])
                    mask_arr = (
                        infos[a]["action_mask"].astype(np.float32)
                        if (infos and a in infos and "action_mask" in infos[a])
                        else np.ones(self.agent.act_dim, dtype=np.float32)
                    )
                    ep_mask[a].append(mask_arr)

                next_obs, rewards, terms, truncs, next_infos = env.step(actions)
                done_flag = 1.0 if (all(terms.values()) or all(truncs.values())) else 0.0
                for a in self.agent.agent_ids:
                    ep_rew[a].append(float(rewards[a]))
                    ep_done[a].append(done_flag)

                obs, infos = next_obs, next_infos
                if done_flag > 0.5:
                    break

            ep_telemetries.append(env.get_episode_telemetry())
            env.close()

            # Compute per-agent GAE(lambda) and 1-step TD errors delta_t^i
            gamma = self.cfg.gamma
            lam = self.cfg.gae_lambda
            for a in self.agent.agent_ids:
                T = len(ep_rew[a])
                advs = np.zeros(T, dtype=np.float32)
                tds = np.zeros(T, dtype=np.float32)
                vals = np.asarray(ep_val[a], dtype=np.float32)
                rews = np.asarray(ep_rew[a], dtype=np.float32)
                dones = np.asarray(ep_done[a], dtype=np.float32)

                last_gae = 0.0
                for t in reversed(range(T)):
                    next_v = 0.0 if t == T - 1 else vals[t + 1]
                    next_nonterm = 1.0 - dones[t]
                    delta = rews[t] + gamma * next_v * next_nonterm - vals[t]
                    tds[t] = delta
                    last_gae = delta + gamma * lam * next_nonterm * last_gae
                    advs[t] = last_gae

                rets = advs + vals
                per_agent_obs[a].extend(ep_obs[a])
                per_agent_act[a].extend(ep_act[a])
                per_agent_logp[a].extend(ep_logp[a])
                per_agent_val[a].extend(ep_val[a])
                per_agent_adv[a].extend(advs.tolist())
                per_agent_ret[a].extend(rets.tolist())
                per_agent_td[a].extend(tds.tolist())
                per_agent_mask[a].extend(ep_mask[a])

        batch: Dict[str, Dict[str, np.ndarray]] = {}
        for a in self.agent.agent_ids:
            batch[a] = {
                "obs": np.asarray(per_agent_obs[a], dtype=np.float32),
                "act": np.asarray(per_agent_act[a], dtype=np.int64),
                "logp": np.asarray(per_agent_logp[a], dtype=np.float32),
                "val": np.asarray(per_agent_val[a], dtype=np.float32),
                "adv": np.asarray(per_agent_adv[a], dtype=np.float32),
                "ret": np.asarray(per_agent_ret[a], dtype=np.float32),
                "td": np.asarray(per_agent_td[a], dtype=np.float32),
                "mask": np.asarray(per_agent_mask[a], dtype=np.float32),
            }
        return batch, ep_telemetries

    def _ppo_update_single_network(
        self,
        actor: DiscreteActor,
        critic: LocalCritic,
        actor_opt: torch.optim.Optimizer,
        critic_opt: torch.optim.Optimizer,
        data: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        """Run PPO epochs + real PyTorch gradient-variance & KL diagnostics on one actor-critic."""
        device = self.agent.device
        obs_t = torch.as_tensor(data["obs"], dtype=torch.float32, device=device)
        act_t = torch.as_tensor(data["act"], dtype=torch.int64, device=device)
        old_logp_t = torch.as_tensor(data["logp"], dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(data["ret"], dtype=torch.float32, device=device)
        adv_raw = torch.as_tensor(data["adv"], dtype=torch.float32, device=device)
        adv_t = (adv_raw - adv_raw.mean()) / (adv_raw.std() + 1e-8)
        mask_t = (
            torch.as_tensor(data["mask"], dtype=torch.float32, device=device)
            if self.cfg.use_action_mask
            else None
        )

        # Mechanistic diagnostic: real PyTorch policy-gradient variance before update
        def _logprob_fn(o_c: torch.Tensor, a_c: torch.Tensor) -> torch.Tensor:
            return actor.dist(o_c).log_prob(a_c)

        pg_var_stats = compute_policy_gradient_variance(
            actor_logprob_fn=_logprob_fn,
            actor_params=list(actor.parameters()),
            obs_batch=obs_t,
            act_batch=act_t,
            adv_batch=adv_t,
            num_chunks=min(8, max(2, obs_t.shape[0] // 8)),
        )

        n_samples = obs_t.shape[0]
        mb_size = max(1, n_samples // self.cfg.num_minibatches)

        kl_list: List[float] = []
        clip_list: List[float] = []
        max_ratio_list: List[float] = []
        ent_list: List[float] = []
        v_loss_list: List[float] = []
        p_loss_list: List[float] = []

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                o_mb = obs_t[idx]
                a_mb = act_t[idx]
                old_lp_mb = old_logp_t[idx]
                adv_mb = adv_t[idx]
                ret_mb = ret_t[idx]
                m_mb = mask_t[idx] if mask_t is not None else None

                dist = actor.dist(o_mb, m_mb)
                new_lp = dist.log_prob(a_mb)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - old_lp_mb)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean() - self.cfg.entropy_coef * entropy

                actor_opt.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.max_grad_norm)
                actor_opt.step()

                v_pred = critic(o_mb)
                value_loss = self.cfg.value_coef * 0.5 * ((v_pred - ret_mb) ** 2).mean()

                critic_opt.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), self.cfg.max_grad_norm)
                critic_opt.step()

                kl_diag = compute_kl_and_clip_diagnostics(old_lp_mb, new_lp.detach(), self.cfg.clip_eps)
                kl_list.append(kl_diag["approx_kl"])
                clip_list.append(kl_diag["clip_fraction"])
                max_ratio_list.append(kl_diag["max_ratio_dev"])
                ent_list.append(float(entropy.item()))
                v_loss_list.append(float(value_loss.item()))
                p_loss_list.append(float(policy_loss.item()))

        with torch.no_grad():
            v_pred_all = critic(obs_t)
        ev = compute_explained_variance(ret_t, v_pred_all)

        return {
            "approx_kl": float(np.mean(kl_list)),
            "clip_fraction": float(np.mean(clip_list)),
            "max_ratio_dev": float(np.max(max_ratio_list)),
            "entropy": float(np.mean(ent_list)),
            "policy_loss": float(np.mean(p_loss_list)),
            "value_loss": float(np.mean(v_loss_list)),
            "explained_variance": float(ev),
            "td_error_mean": float(np.mean(np.abs(data["td"]))),
            "td_error_std": float(np.std(data["td"])),
            **pg_var_stats,
        }

    def train(self, checkpoint_path: Optional[str | Path] = None) -> Tuple[pd.DataFrame, List[EpisodeTelemetry]]:
        """Run full IPPO training loop and return (diagnostics_df, rollout_telemetries)."""
        diag_rows: List[Dict[str, Any]] = []
        all_telemetries: List[EpisodeTelemetry] = []

        for upd in range(1, self.cfg.total_updates + 1):
            batch, ep_telems = self._collect_rollouts(upd)
            all_telemetries.extend(ep_telems)

            if self.agent.parameter_sharing:
                merged = {
                    k: np.concatenate([batch[a][k] for a in self.agent.agent_ids], axis=0)
                    for k in ("obs", "act", "logp", "val", "adv", "ret", "td", "mask")
                }
                stats = self._ppo_update_single_network(
                    actor=self.agent.shared_actor,
                    critic=self.agent.shared_critic,
                    actor_opt=self.agent.actor_opt,
                    critic_opt=self.agent.critic_opt,
                    data=merged,
                )
            else:
                per_agent_stats = [
                    self._ppo_update_single_network(
                        actor=self.agent.actors[a],
                        critic=self.agent.critics[a],
                        actor_opt=self.agent.actor_opts[a],
                        critic_opt=self.agent.critic_opts[a],
                        data=batch[a],
                    )
                    for a in self.agent.agent_ids
                ]
                stats = {
                    k: float(np.mean([s[k] for s in per_agent_stats]))
                    for k in per_agent_stats[0].keys()
                }

            # Non-stationarity TD-error drift across consecutive updates
            td_mean = stats["td_error_mean"]
            td_drift = (
                abs(td_mean - self._prev_td_error_mean)
                if self._prev_td_error_mean is not None
                else 0.0
            )
            self._prev_td_error_mean = td_mean

            mean_ret_disc = float(np.mean([t.episode_return_discounted for t in ep_telems]))
            mean_tt = float(np.mean([t.avg_travel_time_sec for t in ep_telems]))
            mean_q = float(np.mean([t.avg_queue_length for t in ep_telems]))

            row = {
                "update": upd,
                "seed": self.seed,
                "parameter_sharing": self.agent.parameter_sharing,
                "td_error_drift": td_drift,
                "rollout_return_disc": mean_ret_disc,
                "rollout_travel_time_sec": mean_tt,
                "rollout_queue_length": mean_q,
                **stats,
            }
            diag_rows.append(row)
            if self.logger is not None:
                self.logger.log_diagnostics(row, step=upd)

        if checkpoint_path is not None:
            self.agent.save(checkpoint_path)

        return pd.DataFrame(diag_rows), all_telemetries
