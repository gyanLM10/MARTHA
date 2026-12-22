"""CleanRL-style Centralised Training, Decentralised Execution (CTDE) MAPPO.

Explicitly supports RQ2 (Centralised Critic Bias-Variance Trade-Off):
  - `critic_input_mode="state_only"` (MAPPO-S): Centralised critic V_phi(s_t)
  - `critic_input_mode="obs_state"`  (MAPPO-OS / Agent-Specific FP): V_phi(s_t, o_t^i, e_i)

Strictly maintains CTDE: decentralised actors pi_theta(a_t^i | o_t^i) NEVER receive
the global state s_t. To measure exact gradient cosine similarity and variance ratio
against a decentralised critic on identical rollout batches and actor weights,
`MAPPOTrainer` optionally trains a shadow decentralised critic V_dec(o_t^i) strictly
for mechanistic diagnostics (never used for actor updates).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.algos.ippo import DiscreteActor, LocalCritic, _ortho_init
from src.envs.telemetry import EpisodeTelemetry
from src.utils.diagnostics import (
    compute_explained_variance,
    compute_gradient_cosine_similarity,
    compute_kl_and_clip_diagnostics,
    compute_policy_gradient_variance,
)
from src.utils.logger import ExperimentLogger
from src.utils.seeding import get_device, set_global_seed


class CentralisedCritic(nn.Module):
    """Centralised value network V_phi(c_t) where c_t is s_t (MAPPO-S) or [s_t, o_t^i, e_i] (MAPPO-OS)."""

    def __init__(self, critic_in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(critic_in_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, critic_in: torch.Tensor) -> torch.Tensor:
        return self.net(critic_in).squeeze(-1)


@dataclass
class MAPPOConfig:
    """Hyperparameters for CTDE MAPPO."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    hidden_dim: int = 128
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    num_minibatches: int = 4
    rollout_episodes_per_update: int = 2
    total_updates: int = 100
    critic_input_mode: str = "obs_state"  # "state_only" (MAPPO-S) | "obs_state" (MAPPO-OS)
    parameter_sharing: bool = True
    use_action_mask: bool = False
    track_shadow_dec_critic: bool = True
    device: str = "auto"

    @classmethod
    def from_yaml(
        cls,
        algo_cfg: Dict[str, Any],
        smoke_test: bool = False,
        critic_input_mode: Optional[str] = None,
    ) -> "MAPPOConfig":
        common = algo_cfg["common"]
        mappo = algo_cfg["mappo"]
        mode = critic_input_mode if critic_input_mode is not None else str(mappo["critic_input_mode"])
        if mode not in ("state_only", "obs_state"):
            raise ValueError(f"Unsupported critic_input_mode: {mode!r}")
        return cls(
            gamma=float(common["gamma"]),
            gae_lambda=float(common["gae_lambda"]),
            hidden_dim=int(common["hidden_dim"]),
            max_grad_norm=float(common["max_grad_norm"]),
            device=str(common.get("device", "auto")),
            lr_actor=float(mappo["lr_actor"]),
            lr_critic=float(mappo["lr_critic"]),
            clip_eps=float(mappo["clip_eps"]),
            entropy_coef=float(mappo["entropy_coef"]),
            value_coef=float(mappo["value_coef"]),
            ppo_epochs=int(mappo["ppo_epochs"]),
            num_minibatches=int(mappo["num_minibatches"]),
            rollout_episodes_per_update=int(
                mappo["smoke_rollout_episodes_per_update"]
                if smoke_test
                else mappo["rollout_episodes_per_update"]
            ),
            total_updates=int(
                mappo["smoke_total_updates"] if smoke_test else mappo["total_updates"]
            ),
            critic_input_mode=mode,
            parameter_sharing=bool(mappo.get("parameter_sharing", True)),
        )


class MAPPOAgent:
    """CTDE MAPPO agent: decentralised actor pi(a_i | o_i) + centralised critic V(c_i)."""

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        cfg: MAPPOConfig,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.num_agents = len(agent_ids)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.cfg = cfg
        self.device = get_device(cfg.device)
        self.critic_input_mode = cfg.critic_input_mode

        # Actor sees ONLY local observation o_t^i (+ agent ID one-hot for parameter sharing)
        self.actor_in_dim = obs_dim + self.num_agents if cfg.parameter_sharing else obs_dim

        # Centralised critic input dimension:
        #   - MAPPO-S  ("state_only"): s_t
        #   - MAPPO-OS ("obs_state") : [s_t, o_t^i, e_i]
        if self.critic_input_mode == "state_only":
            self.critic_in_dim = state_dim
        else:
            self.critic_in_dim = state_dim + obs_dim + self.num_agents

        self.actor = DiscreteActor(self.actor_in_dim, act_dim, cfg.hidden_dim).to(self.device)
        self.critic = CentralisedCritic(self.critic_in_dim, cfg.hidden_dim).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic, eps=1e-5)

        # Optional shadow decentralised critic purely for RQ2 bias-variance diagnostics
        self.shadow_dec_critic: Optional[LocalCritic] = None
        self.shadow_dec_opt: Optional[torch.optim.Optimizer] = None
        if cfg.track_shadow_dec_critic:
            self.shadow_dec_critic = LocalCritic(self.actor_in_dim, cfg.hidden_dim).to(self.device)
            self.shadow_dec_opt = torch.optim.Adam(
                self.shadow_dec_critic.parameters(), lr=cfg.lr_critic, eps=1e-5
            )

    def encode_actor_obs(self, obs_np: np.ndarray, agent_idx: int) -> np.ndarray:
        """Build actor input strictly from local observation o_t^i (never global state)."""
        if not self.cfg.parameter_sharing:
            return obs_np.astype(np.float32)
        oh = np.zeros(self.num_agents, dtype=np.float32)
        oh[agent_idx] = 1.0
        return np.concatenate([obs_np, oh]).astype(np.float32)

    def encode_critic_input(
        self, env: Any, agent_id: str
    ) -> np.ndarray:
        """Build centralised critic input c_t^i according to MAPPO-S or MAPPO-OS mode."""
        if self.critic_input_mode == "state_only":
            return env.get_global_state()
        return env.get_agent_specific_state(agent_id)

    @torch.no_grad()
    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        """Decentralised execution: sample or argmax actions using ONLY local observations."""
        actions: Dict[str, int] = {}
        logprobs: Dict[str, float] = {}
        for idx, a in enumerate(self.agent_ids):
            if a not in obs_dict:
                continue
            o_t = torch.as_tensor(
                self.encode_actor_obs(obs_dict[a], idx), dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            mask_t = None
            if self.cfg.use_action_mask and infos and a in infos and "action_mask" in infos[a]:
                mask_t = torch.as_tensor(
                    infos[a]["action_mask"], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
            dist = self.actor.dist(o_t, mask_t)
            act_t = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
            actions[a] = int(act_t.item())
            logprobs[a] = float(dist.log_prob(act_t).item())
        return actions, logprobs

    @torch.no_grad()
    def evaluate_critic(self, critic_in_np: np.ndarray) -> float:
        c_t = torch.as_tensor(critic_in_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.critic(c_t).item())

    @torch.no_grad()
    def evaluate_shadow_dec_critic(self, actor_obs_np: np.ndarray) -> float:
        if self.shadow_dec_critic is None:
            return 0.0
        o_t = torch.as_tensor(actor_obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.shadow_dec_critic(o_t).item())

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        """Execute the learned stochastic Dec-POMDP policy pi_theta(a_i | o_i)."""
        actions, _ = self.act(obs, infos=infos, deterministic=False)
        return actions

    def save(self, path: str | Path) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_ids": self.agent_ids,
                "obs_dim": self.obs_dim,
                "state_dim": self.state_dim,
                "act_dim": self.act_dim,
                "critic_input_mode": self.critic_input_mode,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            },
            ckpt_path,
        )
        return ckpt_path


class MAPPOTrainer:
    """CTDE MAPPO trainer logging real PyTorch gradient variance & cosine similarity (RQ2)."""

    def __init__(
        self,
        env_factory: Callable[[int], Any],
        cfg: MAPPOConfig,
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
        state_dim = int(probe_env.get_global_state().shape[0])
        act_dim = int(probe_env.action_spaces[agent_ids[0]].n)
        probe_env.close()

        self.agent = MAPPOAgent(
            agent_ids=agent_ids,
            obs_dim=obs_dim,
            state_dim=state_dim,
            act_dim=act_dim,
            cfg=cfg,
        )

    def _collect_rollouts(
        self, update_idx: int
    ) -> Tuple[Dict[str, np.ndarray], List[EpisodeTelemetry]]:
        """Collect on-policy rollouts storing both actor local obs and centralised critic inputs."""
        all_obs: List[np.ndarray] = []
        all_critic_in: List[np.ndarray] = []
        all_act: List[int] = []
        all_logp: List[float] = []
        all_adv: List[float] = []
        all_ret: List[float] = []
        all_td: List[float] = []
        all_adv_dec: List[float] = []
        all_mask: List[np.ndarray] = []
        ep_telems: List[EpisodeTelemetry] = []

        for ep_i in range(self.cfg.rollout_episodes_per_update):
            ep_seed = self.seed * 1000 + update_idx * 10 + ep_i
            env = self.env_factory(ep_seed)
            obs, infos = env.reset(seed=ep_seed)

            ep_obs: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}
            ep_cin: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}
            ep_act: Dict[str, List[int]] = {a: [] for a in self.agent.agent_ids}
            ep_logp: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_val: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_val_dec: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_rew: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_done: Dict[str, List[float]] = {a: [] for a in self.agent.agent_ids}
            ep_mask: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent.agent_ids}

            while env.agents:
                actions, logprobs = self.agent.act(obs, infos=infos, deterministic=False)
                for idx, a in enumerate(self.agent.agent_ids):
                    a_obs = self.agent.encode_actor_obs(obs[a], idx)
                    c_in = self.agent.encode_critic_input(env, a)
                    ep_obs[a].append(a_obs)
                    ep_cin[a].append(c_in)
                    ep_act[a].append(actions[a])
                    ep_logp[a].append(logprobs[a])
                    ep_val[a].append(self.agent.evaluate_critic(c_in))
                    ep_val_dec[a].append(self.agent.evaluate_shadow_dec_critic(a_obs))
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

            ep_telems.append(env.get_episode_telemetry())
            env.close()

            # Compute GAE(lambda) for centralised critic and shadow decentralised critic
            gamma = self.cfg.gamma
            lam = self.cfg.gae_lambda
            for a in self.agent.agent_ids:
                T = len(ep_rew[a])
                rews = np.asarray(ep_rew[a], dtype=np.float32)
                dones = np.asarray(ep_done[a], dtype=np.float32)
                vals = np.asarray(ep_val[a], dtype=np.float32)
                vals_dec = np.asarray(ep_val_dec[a], dtype=np.float32)

                advs = np.zeros(T, dtype=np.float32)
                tds = np.zeros(T, dtype=np.float32)
                advs_dec = np.zeros(T, dtype=np.float32)
                last_gae = 0.0
                last_gae_dec = 0.0

                for t in reversed(range(T)):
                    next_nonterm = 1.0 - dones[t]
                    next_v = 0.0 if t == T - 1 else vals[t + 1]
                    delta = rews[t] + gamma * next_v * next_nonterm - vals[t]
                    tds[t] = delta
                    last_gae = delta + gamma * lam * next_nonterm * last_gae
                    advs[t] = last_gae

                    next_vd = 0.0 if t == T - 1 else vals_dec[t + 1]
                    delta_d = rews[t] + gamma * next_vd * next_nonterm - vals_dec[t]
                    last_gae_dec = delta_d + gamma * lam * next_nonterm * last_gae_dec
                    advs_dec[t] = last_gae_dec

                rets = advs + vals
                all_obs.extend(ep_obs[a])
                all_critic_in.extend(ep_cin[a])
                all_act.extend(ep_act[a])
                all_logp.extend(ep_logp[a])
                all_adv.extend(advs.tolist())
                all_ret.extend(rets.tolist())
                all_td.extend(tds.tolist())
                all_adv_dec.extend(advs_dec.tolist())
                all_mask.extend(ep_mask[a])

        batch = {
            "obs": np.asarray(all_obs, dtype=np.float32),
            "critic_in": np.asarray(all_critic_in, dtype=np.float32),
            "act": np.asarray(all_act, dtype=np.int64),
            "logp": np.asarray(all_logp, dtype=np.float32),
            "adv": np.asarray(all_adv, dtype=np.float32),
            "ret": np.asarray(all_ret, dtype=np.float32),
            "td": np.asarray(all_td, dtype=np.float32),
            "adv_dec": np.asarray(all_adv_dec, dtype=np.float32),
            "mask": np.asarray(all_mask, dtype=np.float32),
        }
        return batch, ep_telems

    def _ppo_update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Run CTDE MAPPO update and log real PyTorch RQ2 bias-variance diagnostics."""
        device = self.agent.device
        obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
        cin_t = torch.as_tensor(batch["critic_in"], dtype=torch.float32, device=device)
        act_t = torch.as_tensor(batch["act"], dtype=torch.int64, device=device)
        old_logp_t = torch.as_tensor(batch["logp"], dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)

        adv_raw = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)
        adv_t = (adv_raw - adv_raw.mean()) / (adv_raw.std() + 1e-8)

        adv_dec_raw = torch.as_tensor(batch["adv_dec"], dtype=torch.float32, device=device)
        adv_dec_t = (adv_dec_raw - adv_dec_raw.mean()) / (adv_dec_raw.std() + 1e-8)

        mask_t = (
            torch.as_tensor(batch["mask"], dtype=torch.float32, device=device)
            if self.cfg.use_action_mask
            else None
        )

        # --- RQ2 Mechanistic Diagnostics from REAL PyTorch Gradients ---
        def _logprob_fn(o_c: torch.Tensor, a_c: torch.Tensor) -> torch.Tensor:
            return self.agent.actor.dist(o_c).log_prob(a_c)

        n_chunks = min(8, max(2, obs_t.shape[0] // 8))
        actor_params = list(self.agent.actor.parameters())

        pg_cent = compute_policy_gradient_variance(
            actor_logprob_fn=_logprob_fn,
            actor_params=actor_params,
            obs_batch=obs_t,
            act_batch=act_t,
            adv_batch=adv_t,
            num_chunks=n_chunks,
        )

        if self.agent.shadow_dec_critic is not None:
            pg_dec = compute_policy_gradient_variance(
                actor_logprob_fn=_logprob_fn,
                actor_params=actor_params,
                obs_batch=obs_t,
                act_batch=act_t,
                adv_batch=adv_dec_t,
                num_chunks=n_chunks,
            )
            cos_stats = compute_gradient_cosine_similarity(
                actor_logprob_fn=_logprob_fn,
                actor_params=actor_params,
                obs_batch=obs_t,
                act_batch=act_t,
                adv_a=adv_t,
                adv_b=adv_dec_t,
            )
            var_ratio = pg_cent["grad_var_trace"] / (pg_dec["grad_var_trace"] + 1e-12)
        else:
            pg_dec = {"grad_var_trace": float("nan"), "grad_norm_mean": float("nan"), "grad_snr": float("nan")}
            cos_stats = {"grad_cosine_sim": float("nan"), "grad_l2_diff": float("nan")}
            var_ratio = float("nan")

        # --- Standard PPO Minibatch Epochs ---
        n_samples = obs_t.shape[0]
        mb_size = max(1, n_samples // self.cfg.num_minibatches)
        kl_list, clip_list, ent_list, p_loss_list, v_loss_list = [], [], [], [], []

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                o_mb = obs_t[idx]
                c_mb = cin_t[idx]
                a_mb = act_t[idx]
                old_lp_mb = old_logp_t[idx]
                adv_mb = adv_t[idx]
                ret_mb = ret_t[idx]
                m_mb = mask_t[idx] if mask_t is not None else None

                dist = self.agent.actor.dist(o_mb, m_mb)
                new_lp = dist.log_prob(a_mb)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - old_lp_mb)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean() - self.cfg.entropy_coef * entropy

                self.agent.actor_opt.zero_grad()
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.agent.actor.parameters(), self.cfg.max_grad_norm)
                self.agent.actor_opt.step()

                v_pred = self.agent.critic(c_mb)
                value_loss = self.cfg.value_coef * 0.5 * ((v_pred - ret_mb) ** 2).mean()

                self.agent.critic_opt.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.agent.critic.parameters(), self.cfg.max_grad_norm)
                self.agent.critic_opt.step()

                # Train shadow decentralised critic on identical returns (diagnostic only)
                if self.agent.shadow_dec_critic is not None and self.agent.shadow_dec_opt is not None:
                    vd_pred = self.agent.shadow_dec_critic(o_mb)
                    vd_loss = self.cfg.value_coef * 0.5 * ((vd_pred - ret_mb) ** 2).mean()
                    self.agent.shadow_dec_opt.zero_grad()
                    vd_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.agent.shadow_dec_critic.parameters(), self.cfg.max_grad_norm
                    )
                    self.agent.shadow_dec_opt.step()

                kl_diag = compute_kl_and_clip_diagnostics(old_lp_mb, new_lp.detach(), self.cfg.clip_eps)
                kl_list.append(kl_diag["approx_kl"])
                clip_list.append(kl_diag["clip_fraction"])
                ent_list.append(float(entropy.item()))
                p_loss_list.append(float(policy_loss.item()))
                v_loss_list.append(float(value_loss.item()))

        with torch.no_grad():
            v_all = self.agent.critic(cin_t)
            critic_mse = float(((v_all - ret_t) ** 2).mean().item())
            critic_ev = compute_explained_variance(ret_t, v_all)

            if self.agent.shadow_dec_critic is not None:
                vd_all = self.agent.shadow_dec_critic(obs_t)
                dec_mse = float(((vd_all - ret_t) ** 2).mean().item())
                dec_ev = compute_explained_variance(ret_t, vd_all)
            else:
                dec_mse, dec_ev = float("nan"), float("nan")

        return {
            "approx_kl": float(np.mean(kl_list)),
            "clip_fraction": float(np.mean(clip_list)),
            "entropy": float(np.mean(ent_list)),
            "policy_loss": float(np.mean(p_loss_list)),
            "value_loss": float(np.mean(v_loss_list)),
            "critic_mse": critic_mse,
            "explained_variance": critic_ev,
            "shadow_dec_mse": dec_mse,
            "shadow_dec_ev": dec_ev,
            "td_error_mean": float(np.mean(np.abs(batch["td"]))),
            "grad_var_trace": pg_cent["grad_var_trace"],
            "grad_norm_mean": pg_cent["grad_norm_mean"],
            "grad_snr": pg_cent["grad_snr"],
            "grad_var_trace_dec_shadow": pg_dec["grad_var_trace"],
            "grad_var_ratio_cent_over_dec": float(var_ratio),
            "grad_cosine_sim_vs_dec": float(cos_stats["grad_cosine_sim"]),
            "grad_l2_diff_vs_dec": float(cos_stats["grad_l2_diff"]),
        }

    def train(self, checkpoint_path: Optional[str | Path] = None) -> Tuple[pd.DataFrame, List[EpisodeTelemetry]]:
        """Run full CTDE MAPPO training loop and return (diagnostics_df, rollout_telemetries)."""
        diag_rows: List[Dict[str, Any]] = []
        all_telems: List[EpisodeTelemetry] = []

        for upd in range(1, self.cfg.total_updates + 1):
            batch, ep_telems = self._collect_rollouts(upd)
            all_telems.extend(ep_telems)
            stats = self._ppo_update(batch)

            row = {
                "update": upd,
                "seed": self.seed,
                "critic_input_mode": self.cfg.critic_input_mode,
                "rollout_return_disc": float(np.mean([t.episode_return_discounted for t in ep_telems])),
                "rollout_travel_time_sec": float(np.mean([t.avg_travel_time_sec for t in ep_telems])),
                "rollout_queue_length": float(np.mean([t.avg_queue_length for t in ep_telems])),
                **stats,
            }
            diag_rows.append(row)
            if self.logger is not None:
                self.logger.log_diagnostics(row, step=upd)

        if checkpoint_path is not None:
            self.agent.save(checkpoint_path)

        return pd.DataFrame(diag_rows), all_telems
