"""Primal-Dual Safe MAPPO (MAPPO-Lagrangian, PID-Lagrangian, Shielded & Fixed-Penalty Ablation).

Implements RQ3 — Primal-Dual Saddle-Point Optimisation in C-Dec-POMDPs:
    min_{lambda >= 0} max_{theta}  J_R(pi_theta) - sum_{k=1}^m lambda_k (J_{C_k}(pi_theta) - d_k)

Features:
  - Separate centralised reward critic V_phi^R(s_t, o_t^i, e_i) and vectorised
    centralised cost critics V_psi^{C_k}(s_t, o_t^i, e_i) for k in {1, ..., m}.
  - Normalised dual-advantage PPO surrogate:
        A_t^dual = (A_t^R - sum_k lambda_k * A_t^{C_k}) / (1 + sum_k lambda_k)
  - Two explicit dual update laws:
      (a) Standard projected dual ascent: lambda_k <- clip(lambda_k + eta * (J_{C_k} - d_k), 0, lambda_max)
      (b) PID-Lagrangian damping (Stooke et al., 2020) suppressing primal-dual oscillations.
  - Explicit support for all 4 required safety treatments:
      1. "unconstrained"       : Standard MAPPO-OS (lambda = 0, no shield)
      2. "fixed_penalty"       : Naive fixed reward penalty r' = R - beta * sum_k C_k (ablation)
      3. "lagrangian_standard" : Primal-dual MAPPO-Lagrangian (projected dual ascent)
         "lagrangian_pid"      : Primal-dual MAPPO-Lagrangian (PID damping)
      4. "shielded"            : Deterministic Class-2 Safety-Shielded MAPPO
         "hybrid_shield_pid"   : Hybrid Hard Safety Shield + PID-Lagrangian MAPPO
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.algos.ippo import DiscreteActor, _ortho_init
from src.algos.mappo import CentralisedCritic
from src.algos.safety_shield import SafetyShield
from src.envs.telemetry import EpisodeTelemetry
from src.utils.diagnostics import (
    compute_dual_gap_estimate,
    compute_explained_variance,
    compute_kl_and_clip_diagnostics,
    compute_policy_gradient_variance,
)
from src.utils.logger import ExperimentLogger
from src.utils.seeding import get_device, set_global_seed


class MultiHeadCostCritic(nn.Module):
    """Centralised cost value network predicting [V^{C_1}(c_t), ..., V^{C_m}(c_t)]."""

    def __init__(self, critic_in_dim: int, num_costs: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _ortho_init(nn.Linear(critic_in_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, num_costs), std=1.0),
        )

    def forward(self, critic_in: torch.Tensor) -> torch.Tensor:
        return self.net(critic_in)  # [B, m]


class DualMultiplierController:
    """Manages non-negative Lagrange multipliers lambda_k >= 0 via Standard Ascent or PID damping."""

    def __init__(
        self,
        budgets: Sequence[float],
        mode: str = "pid",  # "standard" | "pid"
        init_lambda: float = 0.1,
        lambda_max: float = 25.0,
        dual_lr: float = 0.05,
        kp: float = 0.08,
        ki: float = 0.03,
        kd: float = 0.05,
        ema_alpha: float = 0.2,
    ) -> None:
        if mode not in ("standard", "pid"):
            raise ValueError(f"Unsupported dual update mode: {mode!r}")
        self.budgets = np.asarray(budgets, dtype=np.float64)
        self.num_costs = int(self.budgets.size)
        self.mode = mode
        self.lambda_max = float(lambda_max)
        self.dual_lr = float(dual_lr)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.ema_alpha = float(ema_alpha)

        self.lambdas = np.full(self.num_costs, float(init_lambda), dtype=np.float64)
        self._integral = np.full(
            self.num_costs,
            float(init_lambda) / max(self.ki, 1e-6),
            dtype=np.float64,
        )
        self._prev_ema_cost: Optional[np.ndarray] = None

    def update(self, empirical_costs: Sequence[float]) -> np.ndarray:
        """Update lambda_k from empirical discounted costs J_{C_k} and return updated vector."""
        j_c = np.asarray(empirical_costs, dtype=np.float64)
        delta = j_c - self.budgets  # >0 when violating budget d_k

        if self.mode == "standard":
            self.lambdas = np.clip(self.lambdas + self.dual_lr * delta, 0.0, self.lambda_max)
            return self.lambdas.copy()

        # PID-Lagrangian (Stooke et al., 2020)
        if self._prev_ema_cost is None:
            ema_cost = j_c.copy()
            d_term = np.zeros_like(j_c)
        else:
            ema_cost = self.ema_alpha * j_c + (1.0 - self.ema_alpha) * self._prev_ema_cost
            d_term = np.maximum(0.0, ema_cost - self._prev_ema_cost)
        self._prev_ema_cost = ema_cost

        self._integral = np.clip(
            self._integral + delta,
            0.0,
            self.lambda_max / max(self.ki, 1e-6),
        )
        p_term = np.maximum(0.0, delta)
        raw_lam = self.kp * p_term + self.ki * self._integral + self.kd * d_term
        self.lambdas = np.clip(raw_lam, 0.0, self.lambda_max)
        return self.lambdas.copy()


@dataclass
class SafeMAPPOConfig:
    """Configuration for Safe MAPPO covering all 4 RQ3 safety treatments."""

    treatment: str = "lagrangian_pid"
    # Supported treatments:
    #   "unconstrained" | "fixed_penalty" | "lagrangian_standard" |
    #   "lagrangian_pid" | "shielded" | "hybrid_shield_pid"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    hidden_dim: int = 128
    lr_actor: float = 3e-4
    lr_reward_critic: float = 5e-4
    lr_cost_critic: float = 5e-4
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    num_minibatches: int = 4
    rollout_episodes_per_update: int = 2
    total_updates: int = 120

    # CMDP budgets d_k = (d_spillback, d_starvation)
    budgets: Tuple[float, float] = (3.0, 2.5)
    # Fixed-penalty ablation weight beta (only used when treatment == "fixed_penalty")
    fixed_penalty_beta: float = 1.0
    # Dual optimiser parameters
    init_lambda: float = 0.1
    lambda_max: float = 25.0
    dual_lr: float = 0.05
    pid_kp: float = 0.08
    pid_ki: float = 0.03
    pid_kd: float = 0.05
    pid_ema_alpha: float = 0.2
    device: str = "auto"

    @property
    def uses_lagrangian(self) -> bool:
        return self.treatment in ("lagrangian_standard", "lagrangian_pid", "hybrid_shield_pid")

    @property
    def uses_hard_shield(self) -> bool:
        return self.treatment in ("shielded", "hybrid_shield_pid")

    @property
    def dual_mode(self) -> str:
        return "standard" if self.treatment == "lagrangian_standard" else "pid"

    @classmethod
    def from_yaml(
        cls,
        algo_cfg: Dict[str, Any],
        safety_cfg: Dict[str, Any],
        treatment: str = "lagrangian_pid",
        smoke_test: bool = False,
        budgets: Optional[Tuple[float, float]] = None,
        fixed_penalty_beta: float = 1.0,
    ) -> "SafeMAPPOConfig":
        common = algo_cfg["common"]
        sm = algo_cfg["safe_mappo"]
        lag = safety_cfg["lagrangian"]
        pid = lag["pid"]
        cmdp = safety_cfg["cmdp_constraints"]

        if budgets is None:
            b_key = "smoke_budget" if smoke_test else "default_budget"
            budgets = (
                float(cmdp["spillback"][b_key]),
                float(cmdp["starvation"][b_key]),
            )

        return cls(
            treatment=treatment,
            gamma=float(common["gamma"]),
            gae_lambda=float(common["gae_lambda"]),
            hidden_dim=int(common["hidden_dim"]),
            max_grad_norm=float(common["max_grad_norm"]),
            device=str(common.get("device", "auto")),
            lr_actor=float(sm["lr_actor"]),
            lr_reward_critic=float(sm["lr_reward_critic"]),
            lr_cost_critic=float(sm["lr_cost_critic"]),
            clip_eps=float(sm["clip_eps"]),
            entropy_coef=float(sm["entropy_coef"]),
            value_coef=float(sm["value_coef"]),
            ppo_epochs=int(sm["ppo_epochs"]),
            num_minibatches=int(sm["num_minibatches"]),
            rollout_episodes_per_update=int(
                sm["smoke_rollout_episodes_per_update"]
                if smoke_test
                else sm["rollout_episodes_per_update"]
            ),
            total_updates=int(sm["smoke_total_updates"] if smoke_test else sm["total_updates"]),
            budgets=budgets,
            fixed_penalty_beta=float(fixed_penalty_beta),
            init_lambda=float(lag["init_lambda"]),
            lambda_max=float(lag["lambda_max"]),
            dual_lr=float(lag["dual_lr"]),
            pid_kp=float(pid["kp"]),
            pid_ki=float(pid["ki"]),
            pid_kd=float(pid["kd"]),
            pid_ema_alpha=float(pid["ema_alpha"]),
        )


class SafeMAPPOAgent:
    """CTDE Safe MAPPO agent with decentralised actor + centralised reward & cost critics."""

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        cfg: SafeMAPPOConfig,
        num_costs: int = 2,
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.num_agents = len(agent_ids)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.num_costs = int(num_costs)
        self.cfg = cfg
        self.device = get_device(cfg.device)

        self.actor_in_dim = obs_dim + self.num_agents
        # Always use Agent-Specific Global State [s_t, o_t^i, e_i] (validated in Notebook 03)
        self.critic_in_dim = state_dim + obs_dim + self.num_agents

        self.actor = DiscreteActor(self.actor_in_dim, act_dim, cfg.hidden_dim).to(self.device)
        self.reward_critic = CentralisedCritic(self.critic_in_dim, cfg.hidden_dim).to(self.device)
        self.cost_critic = MultiHeadCostCritic(
            self.critic_in_dim, num_costs=num_costs, hidden_dim=cfg.hidden_dim
        ).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, eps=1e-5)
        self.reward_critic_opt = torch.optim.Adam(
            self.reward_critic.parameters(), lr=cfg.lr_reward_critic, eps=1e-5
        )
        self.cost_critic_opt = torch.optim.Adam(
            self.cost_critic.parameters(), lr=cfg.lr_cost_critic, eps=1e-5
        )
        self.shield = SafetyShield()

    def encode_actor_obs(self, obs_np: np.ndarray, agent_idx: int) -> np.ndarray:
        oh = np.zeros(self.num_agents, dtype=np.float32)
        oh[agent_idx] = 1.0
        return np.concatenate([obs_np, oh]).astype(np.float32)

    @torch.no_grad()
    def act(
        self,
        obs_dict: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        """Decentralised execution (with hard Class-2 action masking when shielded)."""
        actions: Dict[str, int] = {}
        logprobs: Dict[str, float] = {}
        for idx, a in enumerate(self.agent_ids):
            if a not in obs_dict:
                continue
            o_t = torch.as_tensor(
                self.encode_actor_obs(obs_dict[a], idx), dtype=torch.float32, device=self.device
            ).unsqueeze(0)
            mask_t = None
            if self.cfg.uses_hard_shield and infos and a in infos and "action_mask" in infos[a]:
                mask_t = torch.as_tensor(
                    infos[a]["action_mask"], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
            dist = self.actor.dist(o_t, mask_t)
            act_t = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
            actions[a] = int(act_t.item())
            logprobs[a] = float(dist.log_prob(act_t).item())
        return actions, logprobs

    @torch.no_grad()
    def evaluate_critics(self, critic_in_np: np.ndarray) -> Tuple[float, np.ndarray]:
        c_t = torch.as_tensor(critic_in_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        v_r = float(self.reward_critic(c_t).item())
        v_c = self.cost_critic(c_t).squeeze(0).cpu().numpy().astype(np.float32)
        return v_r, v_c

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        """Execute the learned stochastic Dec-POMDP policy pi_theta(a_i | o_i) (+ hard shield)."""
        actions, _ = self.act(obs, infos=infos, deterministic=False)
        if self.cfg.uses_hard_shield:
            masks = env.get_action_masks()
            actions, _ = self.shield.filter_actions(actions, masks)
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
                "treatment": self.cfg.treatment,
                "actor": self.actor.state_dict(),
                "reward_critic": self.reward_critic.state_dict(),
                "cost_critic": self.cost_critic.state_dict(),
            },
            ckpt_path,
        )
        return ckpt_path


class SafeMAPPOTrainer:
    """Primal-Dual Safe MAPPO trainer logging lambda_k(t), overshoot, duality gap & Pareto data."""

    def __init__(
        self,
        env_factory: Callable[[int], Any],
        cfg: SafeMAPPOConfig,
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

        self.agent = SafeMAPPOAgent(
            agent_ids=agent_ids,
            obs_dim=obs_dim,
            state_dim=state_dim,
            act_dim=act_dim,
            cfg=cfg,
            num_costs=len(cfg.budgets),
        )
        self.dual_ctrl = DualMultiplierController(
            budgets=cfg.budgets,
            mode=cfg.dual_mode,
            init_lambda=cfg.init_lambda if cfg.uses_lagrangian else 0.0,
            lambda_max=cfg.lambda_max,
            dual_lr=cfg.dual_lr,
            kp=cfg.pid_kp,
            ki=cfg.pid_ki,
            kd=cfg.pid_kd,
            ema_alpha=cfg.pid_ema_alpha,
        )

    def _collect_rollouts(
        self, update_idx: int
    ) -> Tuple[Dict[str, np.ndarray], List[EpisodeTelemetry], float]:
        """Collect on-policy rollouts with separate reward & multi-cost GAE(lambda)."""
        all_obs, all_cin, all_act, all_logp = [], [], [], []
        all_adv_r, all_ret_r = [], []
        all_adv_c, all_ret_c = [], []
        all_mask = []
        ep_telems: List[EpisodeTelemetry] = []
        total_shield_interventions = 0
        total_agent_steps = 0

        for ep_i in range(self.cfg.rollout_episodes_per_update):
            ep_seed = self.seed * 1000 + update_idx * 10 + ep_i
            env = self.env_factory(ep_seed)
            obs, infos = env.reset(seed=ep_seed)

            ep_obs = {a: [] for a in self.agent.agent_ids}
            ep_cin = {a: [] for a in self.agent.agent_ids}
            ep_act = {a: [] for a in self.agent.agent_ids}
            ep_logp = {a: [] for a in self.agent.agent_ids}
            ep_vr = {a: [] for a in self.agent.agent_ids}
            ep_vc = {a: [] for a in self.agent.agent_ids}
            ep_rew = {a: [] for a in self.agent.agent_ids}
            ep_cost = {a: [] for a in self.agent.agent_ids}
            ep_done = {a: [] for a in self.agent.agent_ids}
            ep_mask = {a: [] for a in self.agent.agent_ids}

            while env.agents:
                actions, logprobs = self.agent.act(obs, infos=infos, deterministic=False)
                for idx, a in enumerate(self.agent.agent_ids):
                    a_obs = self.agent.encode_actor_obs(obs[a], idx)
                    c_in = env.get_agent_specific_state(a)
                    vr, vc = self.agent.evaluate_critics(c_in)
                    ep_obs[a].append(a_obs)
                    ep_cin[a].append(c_in)
                    ep_act[a].append(actions[a])
                    ep_logp[a].append(logprobs[a])
                    ep_vr[a].append(vr)
                    ep_vc[a].append(vc)
                    mask_arr = (
                        infos[a]["action_mask"].astype(np.float32)
                        if (infos and a in infos and "action_mask" in infos[a])
                        else np.ones(self.agent.act_dim, dtype=np.float32)
                    )
                    ep_mask[a].append(mask_arr)

                next_obs, rewards, terms, truncs, next_infos = env.step(actions)
                done_flag = 1.0 if (all(terms.values()) or all(truncs.values())) else 0.0
                first_a = self.agent.agent_ids[0]
                step_costs = next_infos[first_a]["costs"]  # [C_1, C_2]
                total_shield_interventions += int(next_infos[first_a].get("shield_interventions", 0))
                total_agent_steps += self.agent.num_agents

                for a in self.agent.agent_ids:
                    r_val = float(rewards[a])
                    if self.cfg.treatment == "fixed_penalty":
                        r_val = r_val - self.cfg.fixed_penalty_beta * float(np.sum(step_costs))
                    ep_rew[a].append(r_val)
                    ep_cost[a].append(step_costs.astype(np.float32))
                    ep_done[a].append(done_flag)

                obs, infos = next_obs, next_infos
                if done_flag > 0.5:
                    break

            ep_telems.append(env.get_episode_telemetry())
            env.close()

            # Compute separate GAE(lambda) for reward and each CMDP cost C_k
            gamma = self.cfg.gamma
            lam = self.cfg.gae_lambda
            m_costs = self.agent.num_costs
            for a in self.agent.agent_ids:
                T = len(ep_rew[a])
                rews = np.asarray(ep_rew[a], dtype=np.float32)
                costs = np.asarray(ep_cost[a], dtype=np.float32)  # [T, m]
                dones = np.asarray(ep_done[a], dtype=np.float32)
                vrs = np.asarray(ep_vr[a], dtype=np.float32)
                vcs = np.asarray(ep_vc[a], dtype=np.float32)  # [T, m]

                adv_r = np.zeros(T, dtype=np.float32)
                adv_c = np.zeros((T, m_costs), dtype=np.float32)
                last_r = 0.0
                last_c = np.zeros(m_costs, dtype=np.float32)

                for t in reversed(range(T)):
                    nonterm = 1.0 - dones[t]
                    next_vr = 0.0 if t == T - 1 else vrs[t + 1]
                    delta_r = rews[t] + gamma * next_vr * nonterm - vrs[t]
                    last_r = delta_r + gamma * lam * nonterm * last_r
                    adv_r[t] = last_r

                    next_vc = np.zeros(m_costs, dtype=np.float32) if t == T - 1 else vcs[t + 1]
                    delta_c = costs[t] + gamma * next_vc * nonterm - vcs[t]
                    last_c = delta_c + gamma * lam * nonterm * last_c
                    adv_c[t] = last_c

                all_obs.extend(ep_obs[a])
                all_cin.extend(ep_cin[a])
                all_act.extend(ep_act[a])
                all_logp.extend(ep_logp[a])
                all_adv_r.extend(adv_r.tolist())
                all_ret_r.extend((adv_r + vrs).tolist())
                all_adv_c.extend(adv_c.tolist())
                all_ret_c.extend((adv_c + vcs).tolist())
                all_mask.extend(ep_mask[a])

        shield_rate = float(total_shield_interventions) / max(1, total_agent_steps)
        batch = {
            "obs": np.asarray(all_obs, dtype=np.float32),
            "critic_in": np.asarray(all_cin, dtype=np.float32),
            "act": np.asarray(all_act, dtype=np.int64),
            "logp": np.asarray(all_logp, dtype=np.float32),
            "adv_r": np.asarray(all_adv_r, dtype=np.float32),
            "ret_r": np.asarray(all_ret_r, dtype=np.float32),
            "adv_c": np.asarray(all_adv_c, dtype=np.float32),  # [N, m]
            "ret_c": np.asarray(all_ret_c, dtype=np.float32),  # [N, m]
            "mask": np.asarray(all_mask, dtype=np.float32),
        }
        return batch, ep_telems, shield_rate

    def _primal_dual_update(
        self, batch: Dict[str, np.ndarray], ep_telems: List[EpisodeTelemetry]
    ) -> Dict[str, float]:
        """Update primal networks (actor, reward critic, cost critic) and dual multipliers lambda_k."""
        device = self.agent.device
        obs_t = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
        cin_t = torch.as_tensor(batch["critic_in"], dtype=torch.float32, device=device)
        act_t = torch.as_tensor(batch["act"], dtype=torch.int64, device=device)
        old_logp_t = torch.as_tensor(batch["logp"], dtype=torch.float32, device=device)
        ret_r_t = torch.as_tensor(batch["ret_r"], dtype=torch.float32, device=device)
        ret_c_t = torch.as_tensor(batch["ret_c"], dtype=torch.float32, device=device)
        mask_t = (
            torch.as_tensor(batch["mask"], dtype=torch.float32, device=device)
            if self.cfg.uses_hard_shield
            else None
        )

        # Normalise reward advantage and each cost advantage
        adv_r_raw = torch.as_tensor(batch["adv_r"], dtype=torch.float32, device=device)
        adv_r_norm = (adv_r_raw - adv_r_raw.mean()) / (adv_r_raw.std() + 1e-8)

        adv_c_raw = torch.as_tensor(batch["adv_c"], dtype=torch.float32, device=device)
        adv_c_norm = (adv_c_raw - adv_c_raw.mean(dim=0, keepdim=True)) / (
            adv_c_raw.std(dim=0, keepdim=True) + 1e-8
        )

        # Normalised dual advantage: (A^R - sum_k lambda_k A^{C_k}) / (1 + sum_k lambda_k)
        if self.cfg.uses_lagrangian:
            lam_vec = torch.as_tensor(self.dual_ctrl.lambdas, dtype=torch.float32, device=device)
            denom = 1.0 + float(lam_vec.sum().item())
            adv_dual = (adv_r_norm - (adv_c_norm * lam_vec.unsqueeze(0)).sum(dim=-1)) / denom
        else:
            adv_dual = adv_r_norm

        # Real PyTorch gradient-variance diagnostic before PPO epochs
        def _logprob_fn(o_c: torch.Tensor, a_c: torch.Tensor) -> torch.Tensor:
            return self.agent.actor.dist(o_c).log_prob(a_c)

        pg_stats = compute_policy_gradient_variance(
            actor_logprob_fn=_logprob_fn,
            actor_params=list(self.agent.actor.parameters()),
            obs_batch=obs_t,
            act_batch=act_t,
            adv_batch=adv_dual,
            num_chunks=min(8, max(2, obs_t.shape[0] // 8)),
        )

        n_samples = obs_t.shape[0]
        mb_size = max(1, n_samples // self.cfg.num_minibatches)
        kl_list, clip_list, ent_list = [], [], []

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                o_mb = obs_t[idx]
                c_mb = cin_t[idx]
                a_mb = act_t[idx]
                old_lp_mb = old_logp_t[idx]
                adv_mb = adv_dual[idx]
                ret_r_mb = ret_r_t[idx]
                ret_c_mb = ret_c_t[idx]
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

                # Reward critic update
                vr_pred = self.agent.reward_critic(c_mb)
                vr_loss = self.cfg.value_coef * 0.5 * ((vr_pred - ret_r_mb) ** 2).mean()
                self.agent.reward_critic_opt.zero_grad()
                vr_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.agent.reward_critic.parameters(), self.cfg.max_grad_norm
                )
                self.agent.reward_critic_opt.step()

                # Cost critics update
                vc_pred = self.agent.cost_critic(c_mb)
                vc_loss = self.cfg.value_coef * 0.5 * ((vc_pred - ret_c_mb) ** 2).mean()
                self.agent.cost_critic_opt.zero_grad()
                vc_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.agent.cost_critic.parameters(), self.cfg.max_grad_norm
                )
                self.agent.cost_critic_opt.step()

                kl_d = compute_kl_and_clip_diagnostics(old_lp_mb, new_lp.detach(), self.cfg.clip_eps)
                kl_list.append(kl_d["approx_kl"])
                clip_list.append(kl_d["clip_fraction"])
                ent_list.append(float(entropy.item()))

        with torch.no_grad():
            vr_ev = compute_explained_variance(ret_r_t, self.agent.reward_critic(cin_t))
            vc_pred_all = self.agent.cost_critic(cin_t)
            vc1_ev = compute_explained_variance(ret_c_t[:, 0], vc_pred_all[:, 0])
            vc2_ev = compute_explained_variance(ret_c_t[:, 1], vc_pred_all[:, 1])

        # Dual multiplier update from empirical discounted CMDP costs
        j_r = float(np.mean([t.episode_return_discounted for t in ep_telems]))
        j_c1 = float(np.mean([t.discounted_cost_spillback for t in ep_telems]))
        j_c2 = float(np.mean([t.discounted_cost_starvation for t in ep_telems]))

        if self.cfg.uses_lagrangian:
            lambdas_after = self.dual_ctrl.update([j_c1, j_c2])
        else:
            lambdas_after = np.zeros(2, dtype=np.float64)

        dual_diag = compute_dual_gap_estimate(
            j_reward=j_r,
            j_costs=[j_c1, j_c2],
            budgets=list(self.cfg.budgets),
            lambdas=lambdas_after.tolist(),
        )

        return {
            "approx_kl": float(np.mean(kl_list)),
            "clip_fraction": float(np.mean(clip_list)),
            "entropy": float(np.mean(ent_list)),
            "reward_critic_ev": vr_ev,
            "cost1_critic_ev": vc1_ev,
            "cost2_critic_ev": vc2_ev,
            "grad_var_trace": pg_stats["grad_var_trace"],
            "j_reward": j_r,
            "j_cost_spillback": j_c1,
            "j_cost_starvation": j_c2,
            "lambda_spillback": float(lambdas_after[0]),
            "lambda_starvation": float(lambdas_after[1]),
            "budget_spillback": float(self.cfg.budgets[0]),
            "budget_starvation": float(self.cfg.budgets[1]),
            **dual_diag,
        }

    def train(self, checkpoint_path: Optional[str | Path] = None) -> Tuple[pd.DataFrame, List[EpisodeTelemetry]]:
        """Run primal-dual Safe MAPPO training and return (diagnostics_df, rollout_telemetries)."""
        rows: List[Dict[str, Any]] = []
        all_telems: List[EpisodeTelemetry] = []

        for upd in range(1, self.cfg.total_updates + 1):
            batch, ep_telems, shield_rate = self._collect_rollouts(upd)
            all_telems.extend(ep_telems)
            stats = self._primal_dual_update(batch, ep_telems)

            row = {
                "update": upd,
                "seed": self.seed,
                "treatment": self.cfg.treatment,
                "fixed_penalty_beta": self.cfg.fixed_penalty_beta,
                "shield_intervention_rate": shield_rate,
                "rollout_travel_time_sec": float(np.mean([t.avg_travel_time_sec for t in ep_telems])),
                "rollout_queue_length": float(np.mean([t.avg_queue_length for t in ep_telems])),
                "rollout_safety_violations": float(np.mean([t.safety_violation_count for t in ep_telems])),
                **stats,
            }
            rows.append(row)
            if self.logger is not None:
                self.logger.log_diagnostics(row, step=upd)

        if checkpoint_path is not None:
            self.agent.save(checkpoint_path)

        return pd.DataFrame(rows), all_telems
