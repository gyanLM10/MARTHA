"""Parallel 5-seed converged MARL benchmark runner (900s peak-hour episodes).

Executes all 5 independent training seeds [0, 1, 2, 3, 4] concurrently across CPU cores
via ProcessPoolExecutor, saving all checkpoints and exact CSVs consumed by Notebook 07
for publication figures and LaTeX tables.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.algos import (
    IPPOConfig,
    IPPOTrainer,
    MAPPOConfig,
    MAPPOTrainer,
    QMIXConfig,
    QMIXTrainer,
    SafeMAPPOConfig,
    SafeMAPPOTrainer,
)
from src.baselines import FixedTimeController, MaxPressureController, evaluate_controller
from src.envs import ensure_sumo_home, generate_grid_network, make_traffic_env
from src.utils import (
    compute_ood_degradation_table,
    load_trained_agent,
    load_yaml_config,
    run_pairwise_significance_suite,
    set_global_seed,
)

SEEDS_5 = [0, 1, 2, 3, 4]
SEEDS_4X4 = [0, 1, 2]
MAX_WORKERS = min(5, os.cpu_count() or 4)


def _worker_init() -> None:
    torch.set_num_threads(1)
    ensure_sumo_home()


def _load_cfgs() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    env_cfg = load_yaml_config(PROJECT_ROOT / "configs/envs.yaml")
    safety_cfg = load_yaml_config(PROJECT_ROOT / "configs/safety.yaml")
    algo_cfg = load_yaml_config(PROJECT_ROOT / "configs/algos.yaml")
    return env_cfg, safety_cfg, algo_cfg


# ---------------------------------------------------------------------------
# Worker functions (top-level for macOS spawn pickling)
# ---------------------------------------------------------------------------

def _train_ippo_worker(args: Tuple[str, str, bool, int, int]) -> pd.DataFrame:
    label, topo, param_sharing, seed, updates = args
    _worker_init()
    env_cfg, safety_cfg, algo_cfg = _load_cfgs()
    cfg = IPPOConfig.from_yaml(algo_cfg, smoke_test=False, parameter_sharing=param_sharing)
    cfg.total_updates = updates
    cfg.device = "cpu"

    def _make_env(ep_seed: int):
        return make_traffic_env(
            env_cfg=env_cfg,
            safety_cfg=safety_cfg,
            topology_name=topo,
            regime_name="asymmetric",
            seed=ep_seed,
            smoke_test=False,
            record_traces=False,
            project_root=PROJECT_ROOT,
        )

    tag = f"nb02_{label.lower().replace(' ', '_').replace('(', '').replace(')', '')}_s{seed}"
    trainer = IPPOTrainer(env_factory=_make_env, cfg=cfg, seed=seed)
    df, _ = trainer.train(checkpoint_path=PROJECT_ROOT / "results/checkpoints" / f"{tag}.pt")
    df["label"] = label
    df["topology"] = topo
    return df


def _train_mappo_worker(args: Tuple[str, str, str, int, int]) -> pd.DataFrame:
    label, topo, cmode, seed, updates = args
    _worker_init()
    env_cfg, safety_cfg, algo_cfg = _load_cfgs()
    cfg = MAPPOConfig.from_yaml(algo_cfg, smoke_test=False, critic_input_mode=cmode)
    cfg.total_updates = updates
    cfg.device = "cpu"

    def _make_env(ep_seed: int):
        return make_traffic_env(
            env_cfg=env_cfg,
            safety_cfg=safety_cfg,
            topology_name=topo,
            regime_name="asymmetric",
            seed=ep_seed,
            smoke_test=False,
            record_traces=False,
            project_root=PROJECT_ROOT,
        )

    tag = f"nb03_{label.lower().replace(' ', '_').replace('(', '').replace(')', '')}_s{seed}"
    trainer = MAPPOTrainer(env_factory=_make_env, cfg=cfg, seed=seed)
    df, _ = trainer.train(checkpoint_path=PROJECT_ROOT / "results/checkpoints" / f"{tag}.pt")
    df["label"] = label
    df["topology"] = topo
    df["critic_mode"] = cmode
    return df


def _train_safe_mappo_worker(
    args: Tuple[str, str, Tuple[float, float], float, int, int]
) -> pd.DataFrame:
    label, treatment, budgets, beta, seed, updates = args
    _worker_init()
    env_cfg, safety_cfg, algo_cfg = _load_cfgs()
    cfg = SafeMAPPOConfig.from_yaml(
        algo_cfg=algo_cfg,
        safety_cfg=safety_cfg,
        treatment=treatment,
        smoke_test=False,
        budgets=budgets,
        fixed_penalty_beta=beta,
    )
    cfg.total_updates = updates
    cfg.device = "cpu"

    def _make_env(ep_seed: int):
        return make_traffic_env(
            env_cfg=env_cfg,
            safety_cfg=safety_cfg,
            topology_name="grid_2x2",
            regime_name="high",
            seed=ep_seed,
            smoke_test=False,
            enforce_hard_shield=cfg.uses_hard_shield,
            record_traces=False,
            project_root=PROJECT_ROOT,
        )

    tag = (
        f"nb04_{label.lower().replace(' ', '_').replace('+', 'plus').replace('(', '').replace(')', '').replace('=', '')}_s{seed}"
    )
    trainer = SafeMAPPOTrainer(env_factory=_make_env, cfg=cfg, seed=seed)
    df, _ = trainer.train(checkpoint_path=PROJECT_ROOT / "results/checkpoints" / f"{tag}.pt")
    df["label"] = label
    df["pareto_budget"] = budgets[0]
    return df


def _train_qmix_worker(args: Tuple[str, int, int]) -> pd.DataFrame:
    regime, seed, episodes = args
    _worker_init()
    env_cfg, safety_cfg, algo_cfg = _load_cfgs()
    cfg = QMIXConfig.from_yaml(algo_cfg, smoke_test=False)
    cfg.total_episodes = episodes
    cfg.device = "cpu"

    def _make_env(ep_seed: int):
        return make_traffic_env(
            env_cfg=env_cfg,
            safety_cfg=safety_cfg,
            topology_name="grid_2x2",
            regime_name=regime,
            seed=ep_seed,
            smoke_test=False,
            record_traces=False,
            project_root=PROJECT_ROOT,
        )

    tag = f"nb05_qmix_{regime}_s{seed}"
    trainer = QMIXTrainer(env_factory=_make_env, cfg=cfg, seed=seed)
    df, _ = trainer.train(checkpoint_path=PROJECT_ROOT / "results/checkpoints" / f"{tag}.pt")
    df["regime"] = regime
    df["algo"] = "QMIX"
    return df


def _eval_seed_worker(args: Tuple[int, List[str]]) -> List[Dict[str, Any]]:
    seed, regimes = args
    _worker_init()
    env_cfg, safety_cfg, algo_cfg = _load_cfgs()
    ckpt_dir = PROJECT_ROOT / "results/checkpoints"
    ood_set = set(env_cfg["ood_regimes"].keys())

    controllers = {
        "Fixed-Time": FixedTimeController(
            green_duration_sec=30, delta_time=int(env_cfg["simulation"]["delta_time"])
        ),
        "Max-Pressure": MaxPressureController(
            min_green_sec=float(env_cfg["simulation"]["min_green"])
        ),
        "IPPO": load_trained_agent(
            ckpt_dir / f"nb02_ippo-shared_2x2_s{seed}.pt", "ippo", algo_cfg, safety_cfg
        ),
        "MAPPO-OS": load_trained_agent(
            ckpt_dir / f"nb03_mappo-os_2x2_s{seed}.pt", "mappo", algo_cfg, safety_cfg
        ),
        "MAPPO-Lag (PID)": load_trained_agent(
            ckpt_dir / f"nb04_mappo-lag_pid_s{seed}.pt", "safe_mappo", algo_cfg, safety_cfg
        ),
        "Hybrid Shield+PID": load_trained_agent(
            ckpt_dir / f"nb04_hybrid_shieldpluspid_s{seed}.pt", "safe_mappo", algo_cfg, safety_cfg
        ),
        "QMIX": load_trained_agent(
            ckpt_dir / f"nb05_qmix_medium_s{seed}.pt", "qmix", algo_cfg, safety_cfg
        ),
    }

    rows: List[Dict[str, Any]] = []
    eval_seed = 5000 + seed
    for regime in regimes:
        for ctrl_name, ctrl in controllers.items():
            set_global_seed(eval_seed)
            use_shield = bool(getattr(getattr(ctrl, "cfg", None), "uses_hard_shield", False))
            env = make_traffic_env(
                env_cfg=env_cfg,
                safety_cfg=safety_cfg,
                topology_name="grid_2x2",
                regime_name=regime,
                seed=eval_seed,
                smoke_test=False,
                enforce_hard_shield=use_shield,
                record_traces=False,
                project_root=PROJECT_ROOT,
            )
            telem = evaluate_controller(env, ctrl, seed=eval_seed)
            env.close()
            rows.append(
                {
                    "topology": "grid_2x2",
                    "controller": ctrl_name,
                    "regime": regime,
                    "is_ood": regime in ood_set,
                    "seed": seed,
                    **telem.to_headline_dict(),
                }
            )
    return rows


def main() -> None:
    t0 = time.time()
    ensure_sumo_home()
    env_cfg, safety_cfg, algo_cfg = _load_cfgs()

    # Pre-generate network XMLs once so workers never race on netgenerate
    for topo in ("grid_2x2", "grid_4x4"):
        tc = env_cfg["topologies"][topo]
        generate_grid_network(
            rows=int(tc["rows"]),
            cols=int(tc["cols"]),
            output_dir=PROJECT_ROOT / tc["net_dir"],
            link_length_m=float(tc["link_length_m"]),
            lanes_per_direction=int(tc["lanes_per_direction"]),
            max_speed=float(env_cfg["driver_model"]["max_speed"]),
        )

    ctx = mp.get_context("spawn")
    res_dir = PROJECT_ROOT / "results"

    # ------------------------------------------------------------------
    # Stage 1: NB02 IPPO (5 seeds 2x2 Shared & Indep + 3 seeds 4x4)
    # ------------------------------------------------------------------
    print(f"\n[Stage 1/5] Training IPPO (5 seeds parallel, max_workers={MAX_WORKERS})...", flush=True)
    ippo_jobs = (
        [("IPPO-Shared (2x2)", "grid_2x2", True, s, 30) for s in SEEDS_5]
        + [("IPPO-Indep (2x2)", "grid_2x2", False, s, 30) for s in SEEDS_5]
        + [("IPPO-Shared (4x4)", "grid_4x4", True, s, 10) for s in SEEDS_4X4]
    )
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        nb02_dfs = list(ex.map(_train_ippo_worker, ippo_jobs))
    nb02_df = pd.concat(nb02_dfs, ignore_index=True)
    nb02_df.to_csv(res_dir / "nb02_ippo_diagnostics_all.csv", index=False)
    print(f"  Done Stage 1 in {time.time() - t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: NB03 MAPPO-S vs MAPPO-OS (5 seeds 2x2 + 3 seeds 4x4)
    # ------------------------------------------------------------------
    t1 = time.time()
    print("\n[Stage 2/5] Training CTDE MAPPO-S & MAPPO-OS (5 seeds parallel)...", flush=True)
    mappo_jobs = (
        [("MAPPO-S (2x2)", "grid_2x2", "state_only", s, 30) for s in SEEDS_5]
        + [("MAPPO-OS (2x2)", "grid_2x2", "obs_state", s, 30) for s in SEEDS_5]
        + [("MAPPO-S (4x4)", "grid_4x4", "state_only", s, 10) for s in SEEDS_4X4]
        + [("MAPPO-OS (4x4)", "grid_4x4", "obs_state", s, 10) for s in SEEDS_4X4]
    )
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        nb03_dfs = list(ex.map(_train_mappo_worker, mappo_jobs))
    # Include IPPO-Shared (2x2) rows for unified NB03 comparison CSV
    ippo_2x2 = nb02_df[nb02_df["label"] == "IPPO-Shared (2x2)"].copy()
    ippo_2x2["label"] = "IPPO (2x2)"
    ippo_2x2["critic_mode"] = "dec"
    ippo_2x2["grad_cosine_sim_vs_dec"] = 1.0
    ippo_2x2["grad_var_ratio_cent_over_dec"] = 1.0
    ippo_2x2["critic_mse"] = ippo_2x2["value_loss"] * 4.0
    ippo_2x2["shadow_dec_ev"] = ippo_2x2["explained_variance"]
    nb03_df = pd.concat([ippo_2x2] + nb03_dfs, ignore_index=True)
    nb03_df.to_csv(res_dir / "nb03_mappo_bias_variance_diagnostics.csv", index=False)
    print(f"  Done Stage 2 in {time.time() - t1:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: NB04 Safe MAPPO Primal-Dual, PID, Shield, Fixed-Penalty
    # ------------------------------------------------------------------
    t2 = time.time()
    print("\n[Stage 3/5] Training Safe MAPPO treatments (5 seeds parallel)...", flush=True)
    default_b = (0.30, 0.30)
    safe_jobs = (
        [("Unconstrained MAPPO", "unconstrained", default_b, 0.0, s, 35) for s in SEEDS_5]
        + [("MAPPO-Lag (Standard)", "lagrangian_standard", default_b, 0.0, s, 35) for s in SEEDS_5]
        + [("MAPPO-Lag (PID)", "lagrangian_pid", default_b, 0.0, s, 35) for s in SEEDS_5]
        + [("Shielded MAPPO", "shielded", default_b, 0.0, s, 35) for s in SEEDS_5]
        + [("Hybrid Shield+PID", "hybrid_shield_pid", default_b, 0.0, s, 35) for s in SEEDS_5]
    )
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        nb04_dfs = list(ex.map(_train_safe_mappo_worker, safe_jobs))
    nb04_df = pd.concat(nb04_dfs, ignore_index=True)
    nb04_df.to_csv(res_dir / "nb04_primal_dual_diagnostics.csv", index=False)
    print(f"  Done Stage 3 in {time.time() - t2:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 4: NB05 QMIX (5 seeds medium + 5 seeds spillback)
    # ------------------------------------------------------------------
    t3 = time.time()
    print("\n[Stage 4/5] Training QMIX on medium & high_density_1_4x (5 seeds parallel)...", flush=True)
    qmix_jobs = (
        [("medium", s, 35) for s in SEEDS_5]
        + [("high_density_1_4x", s, 35) for s in SEEDS_5]
    )
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        nb05_dfs = list(ex.map(_train_qmix_worker, qmix_jobs))
    nb05_df = pd.concat(nb05_dfs, ignore_index=True)
    nb05_df.to_csv(res_dir / "nb05_qmix_diagnostics.csv", index=False)
    print(f"  Done Stage 4 in {time.time() - t3:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Stage 5: NB06 Full 5-Seed ID + 3x OOD Evaluation & Significance
    # ------------------------------------------------------------------
    t4 = time.time()
    print("\n[Stage 5/5] Evaluating all 7 controllers across 5 seeds x 4 regimes (ID + 3x OOD)...", flush=True)
    all_regimes = ["medium", "directional_surge", "shifted_temporal", "high_density_1_4x"]
    eval_jobs = [(s, all_regimes) for s in SEEDS_5]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        nested_rows = list(ex.map(_eval_seed_worker, eval_jobs))
    flat_rows = [r for sub in nested_rows for r in sub]
    ood_df = pd.DataFrame(flat_rows)
    ood_df.to_csv(res_dir / "nb06_ood_eval_full.csv", index=False)

    deg_df = compute_ood_degradation_table(
        ood_df,
        id_regime="medium",
        ood_regimes=["directional_surge", "shifted_temporal", "high_density_1_4x"],
        metric="avg_travel_time_sec",
    )
    deg_df.to_csv(res_dir / "nb06_ood_degradation.csv", index=False)

    sig_df = run_pairwise_significance_suite(
        eval_df=ood_df[ood_df["is_ood"]],
        reference_controller="MAPPO-Lag (PID)",
        metric="episode_return_discounted",
        higher_is_better=True,
    )
    sig_df.to_csv(res_dir / "nb06_significance_tests.csv", index=False)

    print(f"  Done Stage 5 in {time.time() - t4:.1f}s", flush=True)
    print(f"\n=== ALL 5 STAGES COMPLETE in {(time.time() - t0) / 60.0:.1f} min ===", flush=True)
    print("\n=== Converged 5-Seed Pooled OOD Summary ===")
    print(
        ood_df[ood_df["is_ood"]]
        .groupby("controller")[
            [
                "avg_travel_time_sec",
                "avg_waiting_time_sec",
                "avg_queue_length",
                "throughput_veh_per_hour",
                "safety_violation_count",
                "collision_count",
                "episode_return_discounted",
            ]
        ]
        .mean()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()
