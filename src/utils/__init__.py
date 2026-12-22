"""Utilities for seeding, mechanistic RL diagnostics, statistics, logging, and plotting."""

from src.utils.seeding import get_device, load_yaml_config, set_global_seed
from src.utils.diagnostics import (
    compute_dual_gap_estimate,
    compute_explained_variance,
    compute_gradient_cosine_similarity,
    compute_kl_and_clip_diagnostics,
    compute_policy_gradient_variance,
    flatten_gradients,
)
from src.utils.stats import (
    bootstrap_ci,
    compare_algorithms,
    format_mean_ci,
    holm_bonferroni_correction,
    interquartile_mean,
    summarize_metric_across_seeds,
)
from src.utils.logger import ExperimentLogger
from src.utils.plotting import (
    OKABE_ITO,
    plot_headline_comparison,
    plot_lyapunov_and_safety_traces,
    save_publication_figure,
    set_publication_style,
)
from src.utils.eval_suite import (
    build_latex_headline_table,
    compute_ood_degradation_table,
    evaluate_suite_across_regimes,
    load_trained_agent,
    run_pairwise_significance_suite,
)

__all__ = [
    "set_global_seed",
    "get_device",
    "load_yaml_config",
    "flatten_gradients",
    "compute_policy_gradient_variance",
    "compute_gradient_cosine_similarity",
    "compute_kl_and_clip_diagnostics",
    "compute_explained_variance",
    "compute_dual_gap_estimate",
    "bootstrap_ci",
    "interquartile_mean",
    "compare_algorithms",
    "holm_bonferroni_correction",
    "format_mean_ci",
    "summarize_metric_across_seeds",
    "ExperimentLogger",
    "OKABE_ITO",
    "set_publication_style",
    "save_publication_figure",
    "plot_headline_comparison",
    "plot_lyapunov_and_safety_traces",
    "load_trained_agent",
    "evaluate_suite_across_regimes",
    "compute_ood_degradation_table",
    "run_pairwise_significance_suite",
    "build_latex_headline_table",
]
