"""Mechanistic MARL diagnostic estimators computed directly from PyTorch tensors.

Supports:
  - RQ1: Empirical KL divergence D_KL(pi_old || pi_new), clip fraction, TD-error drift.
  - RQ2: Exact policy-gradient covariance trace Tr(Cov(g_theta)) across minibatches and
         cosine similarity between decentralised vs. centralised critic gradient estimators.
  - RQ3: Primal-dual constraint overshoot, Lagrangian value, and approximate duality gap.
  - RQ4: Critic / Q-value explained variance and Bellman TD-error statistics.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def flatten_gradients(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    """Concatenate parameter `.grad` tensors into a single 1-D vector on CPU."""
    vecs: List[torch.Tensor] = []
    for p in parameters:
        if p.grad is not None:
            vecs.append(p.grad.detach().reshape(-1).cpu())
        else:
            vecs.append(torch.zeros(p.numel(), dtype=torch.float32))
    if not vecs:
        return torch.zeros(1, dtype=torch.float32)
    return torch.cat(vecs)


def compute_policy_gradient_variance(
    actor_logprob_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    actor_params: List[torch.nn.Parameter],
    obs_batch: torch.Tensor,
    act_batch: torch.Tensor,
    adv_batch: torch.Tensor,
    num_chunks: int = 8,
) -> Dict[str, float]:
    """Compute empirical policy-gradient variance Tr(Cov(g_theta)) across minibatches.

    For each chunk m in {1, ..., M}, computes the exact PyTorch REINFORCE / PG vector:
        g^(m) = grad_theta (1 / |B_m|) sum_{t in B_m} log pi_theta(a_t | o_t) * A_t
    and returns:
        - `grad_var_trace`: sum_j Var_m(g_j^(m)) = Tr(Cov(g_theta))
        - `grad_norm_mean`: mean_m ||g^(m)||_2
        - `grad_snr`: ||mean_m g^(m)||_2^2 / (Tr(Cov(g_theta)) + eps)
    """
    n_samples = obs_batch.shape[0]
    m_chunks = max(2, min(int(num_chunks), n_samples))
    obs_chunks = torch.chunk(obs_batch, m_chunks, dim=0)
    act_chunks = torch.chunk(act_batch, m_chunks, dim=0)
    adv_chunks = torch.chunk(adv_batch, m_chunks, dim=0)

    grads: List[torch.Tensor] = []
    for o_c, a_c, adv_c in zip(obs_chunks, act_chunks, adv_chunks):
        for p in actor_params:
            if p.grad is not None:
                p.grad.zero_()
        logp = actor_logprob_fn(o_c, a_c)
        pg_obj = (logp * adv_c.detach()).mean()
        pg_obj.backward()
        grads.append(flatten_gradients(actor_params))

    # Zero out grads so we never leak diagnostic gradients into optimiser steps
    for p in actor_params:
        if p.grad is not None:
            p.grad.zero_()

    g_mat = torch.stack(grads, dim=0)  # [M, D]
    g_mean = g_mat.mean(dim=0)
    g_var_trace = float(g_mat.var(dim=0, unbiased=True).sum().item())
    g_norm_mean = float(g_mat.norm(dim=1).mean().item())
    g_mean_norm_sq = float((g_mean ** 2).sum().item())
    grad_snr = g_mean_norm_sq / (g_var_trace + 1e-12)

    return {
        "grad_var_trace": g_var_trace,
        "grad_norm_mean": g_norm_mean,
        "grad_snr": grad_snr,
    }


def compute_gradient_cosine_similarity(
    actor_logprob_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    actor_params: List[torch.nn.Parameter],
    obs_batch: torch.Tensor,
    act_batch: torch.Tensor,
    adv_a: torch.Tensor,
    adv_b: torch.Tensor,
) -> Dict[str, float]:
    """Compute exact cosine similarity and L2 difference between two PG estimators.

    Used in RQ2 (Notebook 03) to compare decentralised critic gradients vs.
    state-only (MAPPO-S) and observation-state (MAPPO-OS) centralised critics.
    """
    def _single_grad(adv: torch.Tensor) -> torch.Tensor:
        for p in actor_params:
            if p.grad is not None:
                p.grad.zero_()
        logp = actor_logprob_fn(obs_batch, act_batch)
        (logp * adv.detach()).mean().backward()
        g = flatten_gradients(actor_params)
        for p in actor_params:
            if p.grad is not None:
                p.grad.zero_()
        return g

    g_a = _single_grad(adv_a)
    g_b = _single_grad(adv_b)
    norm_a = float(g_a.norm().item())
    norm_b = float(g_b.norm().item())
    cos_sim = float(torch.dot(g_a, g_b).item() / (norm_a * norm_b + 1e-12))
    l2_diff = float((g_a - g_b).norm().item())

    return {
        "grad_cosine_sim": cos_sim,
        "grad_l2_diff": l2_diff,
        "grad_norm_a": norm_a,
        "grad_norm_b": norm_b,
    }


@torch.no_grad()
def compute_kl_and_clip_diagnostics(
    old_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    clip_eps: float = 0.2,
) -> Dict[str, float]:
    """Compute Schulman-unbiased KL divergence and PPO clipping diagnostics (RQ1).

    Uses the k3 unbiased non-negative estimator:
        D_KL(pi_old || pi_new) ~= E[(r - 1) - log(r)],  r = exp(log pi_new - log pi_old)
    """
    log_ratio = new_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
    clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
    max_ratio_dev = float((ratio - 1.0).abs().max().item())

    return {
        "approx_kl": approx_kl,
        "clip_fraction": clip_frac,
        "max_ratio_dev": max_ratio_dev,
    }


def compute_explained_variance(
    y_true: np.ndarray | torch.Tensor,
    y_pred: np.ndarray | torch.Tensor,
) -> float:
    """Compute critic explained variance: 1 - Var(y_true - y_pred) / Var(y_true)."""
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    var_y = float(np.var(y_t))
    if var_y < 1e-12:
        return 0.0
    return float(1.0 - np.var(y_t - y_p) / var_y)


def compute_dual_gap_estimate(
    j_reward: float,
    j_costs: np.ndarray | List[float],
    budgets: np.ndarray | List[float],
    lambdas: np.ndarray | List[float],
) -> Dict[str, float]:
    """Compute Lagrangian value, constraint overshoot, and primal-dual complementarity (RQ3)."""
    c_arr = np.asarray(j_costs, dtype=np.float64)
    d_arr = np.asarray(budgets, dtype=np.float64)
    lam_arr = np.asarray(lambdas, dtype=np.float64)

    violations = c_arr - d_arr
    overshoot = np.maximum(0.0, violations)
    lagrangian_val = float(j_reward - np.dot(lam_arr, violations))
    # Complementary slackness residual |sum_k lambda_k * (J_{C_k} - d_k)|
    comp_slackness = float(np.abs(np.dot(lam_arr, violations)))

    return {
        "lagrangian_value": lagrangian_val,
        "total_constraint_overshoot": float(overshoot.sum()),
        "max_constraint_overshoot": float(overshoot.max()) if overshoot.size > 0 else 0.0,
        "complementary_slackness_gap": comp_slackness,
    }
