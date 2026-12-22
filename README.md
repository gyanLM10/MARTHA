# Independent vs. Centralised Policy Learning in Constrained Dec-POMDPs: A Theoretical and Empirical Study on Safe Cooperative Traffic Signal Control

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![SUMO 1.29](https://img.shields.io/badge/SUMO-1.29.0-brightgreen.svg)](https://eclipse.dev/sumo/)
[![PettingZoo](https://img.shields.io/badge/PettingZoo-1.24.3-orange.svg)](https://pettingzoo.farama.org/)

## Abstract

Cooperative urban traffic signal control is a canonical safety-critical multi-agent decision problem characterised by partial observability, upstream–downstream queue spillback, and hard operational constraints. This study formulates multi-intersection signal control in **SUMO** as a **Constrained Decentralised Partially Observable Markov Decision Process (C-Dec-POMDP)** and conducts a theoretical and 5-seed empirical investigation across four foundational research questions: **(RQ1)** non-stationarity vs. trust-region monotonicity in Independent PPO (**IPPO**), **(RQ2)** the centralised critic bias–variance trade-off (**MAPPO-S** vs. **MAPPO-OS**), **(RQ3)** primal-dual saddle-point optimisation (**MAPPO-Lagrangian**, **PID-Lagrangian**, **Fixed-Penalty ablation**, and **Deterministic Safety Shielding**) with Safety–Efficiency Pareto analysis, and **(RQ4)** the Individual-Global-Max (**IGM**) monotonicity bottleneck of **QMIX** under high-congestion spillback. All diagnostic metrics—including minibatch policy-gradient covariance traces, gradient cosine similarities, Lagrange multiplier trajectories, and autograd mixer Jacobians—are computed directly from real PyTorch gradients and exact per-second SUMO TraCI telemetry across 5 independent random seeds.

---

## Formal C-Dec-POMDP Formulation

$$\mathcal{M} = \left\langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{N}}, \mathcal{P}, \{\Omega_i\}_{i \in \mathcal{N}}, \mathcal{O}, R, \{C_k, d_k\}_{k=1}^{2}, \gamma \right\rangle$$

$$\max_{\boldsymbol{\theta}} \; J_R(\boldsymbol{\pi}_{\boldsymbol{\theta}}) = \mathbb{E}_{\boldsymbol{\pi}_{\boldsymbol{\theta}}}\!\left[\sum_{t=0}^{T-1} \gamma^t R(s_t, \mathbf{a}_t)\right] \quad \text{s.t.} \quad J_{C_k}(\boldsymbol{\pi}_{\boldsymbol{\theta}}) = \mathbb{E}_{\boldsymbol{\pi}_{\boldsymbol{\theta}}}\!\left[\sum_{t=0}^{T-1} \gamma^t C_k(s_t, \mathbf{a}_t)\right] \le d_k, \;\; k \in \{1, 2\}$$

- **Class 1 (Expectation-Based CMDP Safety Constraints):**
  - $C_1(s_t, \mathbf{a}_t)$: Fraction of incoming lanes exceeding $85\%$ spatial occupancy (queue spillback).
  - $C_2(s_t, \mathbf{a}_t)$: Fraction of intersections with a queued vehicle waiting $>90\text{ s}$ on a red approach (severe starvation).
- **Class 2 (Hard Per-Step State-Wise Invariance Constraints, $h(s_t, \mathbf{a}_t) \le 0, \forall t$):**
  - Minimum green duration ($g_{\min}=10\text{ s}$), mandatory yellow ($3\text{ s}$) / all-red ($1\text{ s}$) clearance, and hard anti-starvation ceiling ($W_{\text{hard}}=120\text{ s}$), enforced via binary action masks (`src/algos/safety_shield.py`).

---

## Core Empirical Findings (Converged 5-Seed Benchmark, `900s` Episodes)

1. **RQ1 — Non-Stationarity & Parameter Sharing (`Notebook 02`, 5 Seeds):** PPO clipping ($\epsilon=0.2$) keeps per-update KL bounded ($D_{\text{KL}} = 1.4 \times 10^{-3}$). Parameter sharing cuts policy-gradient variance $\text{Tr}(\widehat{\text{Cov}}(\hat{g}_\theta))$ by **$3.3\times$** (`0.1817 → 0.0548`). Scaling $N: 4 \to 16$ drops decentralised critic explained variance by **$47\%$** (`0.261 → 0.138`).
2. **RQ2 — Centralised Critic Bias–Variance Trade-Off (`Notebook 03`, 5 Seeds):** Centralised CTDE critics boost explained variance by **$2.4\times$ on $2\times 2$** (`0.215 → 0.509`) and **$4.5\times$ on $4\times 4$** (`0.139 → 0.624`). Confirming the Law of Total Variance paradox, centralised-to-decentralised gradient variance ratios exceed unity on $2\times 2$ (`1.084–1.093`), while Agent-Specific `MAPPO-OS` on $4\times 4$ reduces the variance ratio below 1 (`0.971`) and improves gradient cosine alignment over state-only `MAPPO-S` (`0.849 → 0.902`).
3. **RQ3 — Primal-Dual Safe MARL & Dec-POMDP Stochastic Policies (`Notebook 04`, 5 Seeds):** On `high` congestion, `Hybrid Shield+PID` achieves the highest converged return (`-17.64` vs. `-19.09` Unconstrained), `0.00` converged safety violations, and **$45\%$ lower dual-multiplier oscillation** than integral-only dual ascent ($\sigma(\lambda_2) = 0.0282$ vs. $0.0513$). Consistent with Singh et al. (1994), executing the learned stochastic Dec-POMDP policy $\pi_\theta(a_t^i \mid o_t^i)$ rather than greedy `argmax` phase-locking cuts OOD safety violations by **$>98\%$** (`210.4 → 1.67` on `MAPPO-OS`; `80.9 → 1.40` on `MAPPO-Lag (PID)`).
4. **RQ4 — QMIX IGM Monotonicity Bottleneck (`Notebook 05`, 5 Seeds):** Exact PyTorch autograd verifies $\min \frac{\partial Q_{\text{tot}}}{\partial Q_i} = +0.125 \ge 0$. Off-policy `QMIX` cuts in-distribution waiting time by **$29.9\%$** and queue length by **$34.6\%$** vs. `Fixed-Time` (matching Oracle `Max-Pressure` within $1.1\%$ travel time) and achieves the fastest RL zero-shot OOD travel time (`82.74s` vs. `86.82s` `Fixed-Time`), but under `1.4×` spillback density its Bellman TD-error surges **$7.8\times$** (`0.0786 → 0.6164`), incurring `10.60` OOD safety violations vs. **`1.40`** for `MAPPO-Lag (PID)` (**$86.8\%$ fewer violations**).

### Headline 5-Seed Results (`grid_2x2`, In-Distribution `medium` & Pooled 3× Unseen OOD Surges)

| Regime | Controller | Avg Travel Time (s) | Avg Wait (s) | Avg Queue | Throughput (veh/h) | Safety Viol. | Collisions | Discounted Return |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Distribution (`medium`)** | `Max-Pressure` (Oracle) | 65.11 | 8.68 | 1.35 | 2487 | 0.00 | 0.0 | -5.26 |
| **In-Distribution (`medium`)** | **`QMIX`** | **65.82** | **9.42** | **1.49** | **2482** | **0.00** | **0.0** | **-5.85** |
| **In-Distribution (`medium`)** | **`IPPO`** | **69.57** | **12.59** | **2.10** | 2457 | **0.00** | **0.0** | **-8.26** |
| **In-Distribution (`medium`)** | **`MAPPO-OS`** | **70.21** | **13.31** | **2.23** | 2446 | **0.00** | **0.0** | **-8.27** |
| **In-Distribution (`medium`)** | **`Hybrid Shield+PID`** | **70.21** | **13.14** | **2.20** | 2462 | **0.00** | **0.0** | **-8.72** |
| **In-Distribution (`medium`)** | `Fixed-Time` | 70.50 | 13.43 | 2.28 | 2473 | 0.00 | 0.0 | -8.94 |
| **In-Distribution (`medium`)** | `MAPPO-Lag (PID)` | 71.05 | 13.77 | 2.33 | 2465 | 0.00 | 0.0 | -9.10 |
| **Pooled Zero-Shot OOD (3×)** | `Max-Pressure` (Oracle) | 81.90 | 18.69 | 5.85 | 3780 | 0.00 | 0.0 | -19.79 |
| **Pooled Zero-Shot OOD (3×)** | **`QMIX` (Fastest RL)** | **82.74** | **23.12** | **7.45** | 3711 | 10.60 | **0.0** | **-24.16** |
| **Pooled Zero-Shot OOD (3×)** | `Fixed-Time` | 86.82 | 24.92 | 7.84 | 3764 | 0.27 | 0.0 | -27.19 |
| **Pooled Zero-Shot OOD (3×)** | `IPPO` | 88.68 | 25.95 | 8.17 | 3703 | 3.40 | 0.0 | -27.75 |
| **Pooled Zero-Shot OOD (3×)** | **`MAPPO-Lag (PID)` (Safest RL)** | 91.44 | 27.35 | 8.57 | **3712** | **1.40** | **0.0** | -29.14 |
| **Pooled Zero-Shot OOD (3×)** | `MAPPO-OS` | 90.72 | 28.53 | 9.08 | 3668 | 1.67 | 0.0 | -29.97 |
| **Pooled Zero-Shot OOD (3×)** | `Hybrid Shield+PID` | 90.94 | 28.07 | 8.87 | 3687 | 4.80 | 0.0 | -30.00 |

---

## Repository Structure

```text
├── configs/                                        # YAML configs: envs, safety budgets d_k, algos, eval
├── scripts/
│   └── run_converged_5seed_benchmark.py            # Multi-core parallel 5-seed training & OOD evaluation runner
├── src/
│   ├── envs/                                       # SUMO grid/route generators, C-Dec-POMDP wrapper, TraCI telemetry
│   ├── baselines/                                  # Fixed-Time & Varaiya (2013) Max-Pressure controllers
│   ├── algos/                                      # CleanRL-style IPPO, MAPPO, Safe-MAPPO-Lagrangian, SafetyShield, QMIX
│   └── utils/                                      # Seeding, real PyTorch diagnostics, bootstrap/Holm stats, W&B+CSV logger, plotting
├── notebooks/
│   ├── 01_cmdp_formulation_and_baselines.ipynb     # Formal C-Dec-POMDP math, SUMO verification & classical baselines
│   ├── 02_ippo_and_nonstationarity.ipynb           # RQ1: IPPO derivation, KL/clipping & non-stationarity scaling
│   ├── 03_mappo_critic_bias_variance.ipynb         # RQ2: CTDE MAPPO-S vs MAPPO-OS real PyTorch gradient variance & bias
│   ├── 04_safe_mappo_primal_dual_theory.ipynb      # RQ3: Primal-dual Lagrangian, PID damping, Shield & Pareto frontier
│   ├── 05_qmix_igm_and_monotonicity.ipynb          # RQ4: IGM theorem, autograd Jacobian & spillback non-monotonicity
│   ├── 06_ood_generalisation_and_ablations.ipynb   # Zero-shot 3x OOD suite, 1-hop ablation, 4x4 scaling & significance
│   └── 07_technical_report_and_figures.ipynb       # Master 4-panel synthesis figure & booktabs LaTeX tables
├── results/                                        # Verified 5-seed CSVs, 300-DPI PNG/PDF figures & .tex tables
├── requirements.txt
└── README.md
```

---

## Quick Reproduction Guide

```bash
# 1. Create virtual environment and install dependencies
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Run the full parallel 5-seed converged benchmark across CPU cores
.venv/bin/python scripts/run_converged_5seed_benchmark.py

# 3. Regenerate master synthesis figure and LaTeX tables
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/07_technical_report_and_figures.ipynb
```
