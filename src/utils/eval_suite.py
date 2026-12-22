"""Checkpoint loaders, zero-shot OOD evaluation suite, and statistical significance runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

from src.baselines import evaluate_controller
from src.envs import make_traffic_env
from src.utils.seeding import set_global_seed
from src.utils.stats import (
    compare_algorithms,
    format_mean_ci,
    holm_bonferroni_correction,
    summarize_metric_across_seeds,
)


def load_trained_agent(
    ckpt_path: str | Path,
    algo_type: str,
    algo_cfg: Dict[str, Any],
    safety_cfg: Dict[str, Any],
) -> Any:
    """Restore a trained IPPO, MAPPO, SafeMAPPO, or QMIX agent from a `.pt` checkpoint."""
    from src.algos import (
        IPPOAgent,
        IPPOConfig,
        MAPPOAgent,
        MAPPOConfig,
        QMIXAgent,
        QMIXConfig,
        SafeMAPPOAgent,
        SafeMAPPOConfig,
    )

    state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    agent_ids = list(state["agent_ids"])
    obs_dim = int(state["obs_dim"])
    act_dim = int(state["act_dim"])

    if algo_type == "ippo":
        cfg = IPPOConfig.from_yaml(
            algo_cfg, parameter_sharing=bool(state.get("parameter_sharing", True))
        )
        agent = IPPOAgent(agent_ids=agent_ids, obs_dim=obs_dim, act_dim=act_dim, cfg=cfg)
        if agent.parameter_sharing:
            agent.shared_actor.load_state_dict(state["shared_actor"])
            agent.shared_critic.load_state_dict(state["shared_critic"])
        else:
            agent.actors.load_state_dict(state["actors"])
            agent.critics.load_state_dict(state["critics"])
        return agent

    if algo_type == "mappo":
        cfg = MAPPOConfig.from_yaml(
            algo_cfg, critic_input_mode=str(state.get("critic_input_mode", "obs_state"))
        )
        cfg.track_shadow_dec_critic = False
        agent = MAPPOAgent(
            agent_ids=agent_ids,
            obs_dim=obs_dim,
            state_dim=int(state["state_dim"]),
            act_dim=act_dim,
            cfg=cfg,
        )
        agent.actor.load_state_dict(state["actor"])
        agent.critic.load_state_dict(state["critic"])
        return agent

    if algo_type == "safe_mappo":
        cfg = SafeMAPPOConfig.from_yaml(
            algo_cfg, safety_cfg, treatment=str(state.get("treatment", "lagrangian_pid"))
        )
        agent = SafeMAPPOAgent(
            agent_ids=agent_ids,
            obs_dim=obs_dim,
            state_dim=int(state["state_dim"]),
            act_dim=act_dim,
            cfg=cfg,
        )
        agent.actor.load_state_dict(state["actor"])
        agent.reward_critic.load_state_dict(state["reward_critic"])
        agent.cost_critic.load_state_dict(state["cost_critic"])
        return agent

    if algo_type == "qmix":
        cfg = QMIXConfig.from_yaml(algo_cfg)
        agent = QMIXAgent(
            agent_ids=agent_ids,
            obs_dim=obs_dim,
            state_dim=int(state["state_dim"]),
            act_dim=act_dim,
            cfg=cfg,
        )
        agent.q_net.load_state_dict(state["q_net"])
        agent.mixer.load_state_dict(state["mixer"])
        return agent

    raise ValueError(f"Unknown algo_type: {algo_type!r}")


def evaluate_suite_across_regimes(
    controllers: Dict[str, Any],
    regimes: Sequence[str],
    eval_seeds: Sequence[int],
    env_cfg: Dict[str, Any],
    safety_cfg: Dict[str, Any],
    topology_name: str = "grid_2x2",
    smoke_test: bool = False,
    include_neighbor_pressure: bool = False,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    """Evaluate a dictionary of controllers across multiple regimes and independent seeds."""
    ood_set = set(env_cfg.get("ood_regimes", {}).keys())
    rows: List[Dict[str, Any]] = []

    for regime in regimes:
        for seed in eval_seeds:
            for ctrl_name, ctrl in controllers.items():
                set_global_seed(seed)
                use_shield = bool(getattr(getattr(ctrl, "cfg", None), "uses_hard_shield", False))
                env = make_traffic_env(
                    env_cfg=env_cfg,
                    safety_cfg=safety_cfg,
                    topology_name=topology_name,
                    regime_name=regime,
                    seed=seed,
                    smoke_test=smoke_test,
                    include_neighbor_pressure=include_neighbor_pressure,
                    enforce_hard_shield=use_shield,
                    record_traces=False,
                    project_root=project_root,
                )
                telem = evaluate_controller(env, ctrl, seed=seed)
                env.close()
                rows.append(
                    {
                        "topology": topology_name,
                        "controller": ctrl_name,
                        "regime": regime,
                        "is_ood": regime in ood_set,
                        "seed": seed,
                        **telem.to_headline_dict(),
                    }
                )
    return pd.DataFrame(rows)


def compute_ood_degradation_table(
    eval_df: pd.DataFrame,
    id_regime: str = "medium",
    ood_regimes: Sequence[str] = ("directional_surge", "shifted_temporal", "high_density_1_4x"),
    metric: str = "avg_travel_time_sec",
) -> pd.DataFrame:
    """Compute % degradation of each controller on each OOD regime relative to `id_regime`."""
    rows: List[Dict[str, Any]] = []
    for ctrl in eval_df["controller"].unique():
        id_val = float(
            eval_df[(eval_df["controller"] == ctrl) & (eval_df["regime"] == id_regime)][metric].mean()
        )
        for ood in ood_regimes:
            sub = eval_df[(eval_df["controller"] == ctrl) & (eval_df["regime"] == ood)]
            if sub.empty:
                continue
            ood_val = float(sub[metric].mean())
            deg_pct = 100.0 * (ood_val - id_val) / max(abs(id_val), 1e-6)
            rows.append(
                {
                    "controller": ctrl,
                    "ood_regime": ood,
                    "id_mean": id_val,
                    "ood_mean": ood_val,
                    "degradation_pct": deg_pct,
                }
            )
    return pd.DataFrame(rows)


def run_pairwise_significance_suite(
    eval_df: pd.DataFrame,
    reference_controller: str,
    metric: str = "episode_return_discounted",
    higher_is_better: bool = True,
    regime: str | None = None,
) -> pd.DataFrame:
    """Run Welch's t-test, Mann-Whitney U, Cohen's d, Prob of Improvement + Holm-Bonferroni."""
    df = eval_df if regime is None else eval_df[eval_df["regime"] == regime]
    ref_vals = df[df["controller"] == reference_controller][metric].values
    others = [c for c in df["controller"].unique() if c != reference_controller]

    rows: List[Dict[str, Any]] = []
    raw_welch_p: List[float] = []
    raw_mw_p: List[float] = []

    for other in others:
        other_vals = df[df["controller"] == other][metric].values
        res = compare_algorithms(ref_vals, other_vals, higher_is_better=higher_is_better)
        raw_welch_p.append(res["welch_p"])
        raw_mw_p.append(res["mannwhitney_p"])
        rows.append(
            {
                "reference": reference_controller,
                "comparator": other,
                "metric": metric,
                "regime": regime or "all",
                "ref_mean": float(np.mean(ref_vals)),
                "comp_mean": float(np.mean(other_vals)),
                **res,
            }
        )

    adj_welch = holm_bonferroni_correction(raw_welch_p)
    adj_mw = holm_bonferroni_correction(raw_mw_p)
    for r, aw, am in zip(rows, adj_welch, adj_mw):
        r["welch_p_holm"] = aw
        r["mannwhitney_p_holm"] = am
        r["significant_0_05"] = bool(not np.isnan(aw) and aw < 0.05)

    return pd.DataFrame(rows)


def build_latex_headline_table(
    eval_df: pd.DataFrame,
    regime: str,
    caption: str,
    label: str,
    n_resamples: int = 5000,
) -> str:
    """Export a clean booktabs LaTeX table of the 8 headline metrics (Mean +/- 95% CI)."""
    sub = eval_df[eval_df["regime"] == regime]
    cols = [
        ("avg_travel_time_sec", "Travel Time (s)"),
        ("avg_waiting_time_sec", "Wait Time (s)"),
        ("avg_queue_length", "Avg Queue"),
        ("throughput_veh_per_hour", "Throughput (v/h)"),
        ("safety_violation_count", "Safety Viol."),
        ("collision_count", "Collisions"),
        ("episode_return_discounted", "Disc. Return"),
    ]
    header = "Controller & " + " & ".join(lbl for _, lbl in cols) + r" \\"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for ctrl, grp in sub.groupby("controller", sort=False):
        cells = [ctrl.replace("_", r"\_")]
        for m_key, _ in cols:
            st = summarize_metric_across_seeds(grp[m_key].values, n_resamples=n_resamples)
            dec = 0 if m_key in ("throughput_veh_per_hour", "collision_count") else 2
            cells.append(format_mean_ci(st["mean"], st["ci_low"], st["ci_high"], decimals=dec, latex=True))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines)
