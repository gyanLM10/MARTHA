"""Publication-grade Matplotlib / Seaborn plotting utilities (300 DPI PNG + PDF)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Colourblind-safe Okabe-Ito palette
OKABE_ITO = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#F0E442",  # Yellow
    "#000000",  # Black
]


def set_publication_style() -> None:
    """Configure clean, paper-ready Matplotlib rcParams."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.3,
            "savefig.bbox": "tight",
        }
    )


def save_publication_figure(
    fig: plt.Figure,
    output_stem: str | Path,
    dpi: int = 300,
) -> Tuple[Path, Path]:
    """Export figure as both 300-DPI PNG and vector PDF."""
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def plot_headline_comparison(
    summary_df: pd.DataFrame,
    metrics_spec: Sequence[Tuple[str, str]],
    title: str = "Headline Performance Comparison (Mean ± 95% Bootstrap CI)",
    output_stem: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot a multi-panel bar chart with 95% bootstrap CI error bars for headline metrics.

    Expects `summary_df` with columns: `controller`, `regime`, `metric`, `mean`, `ci_half_width`.
    """
    set_publication_style()
    n_metrics = len(metrics_spec)
    ncols = min(3, n_metrics)
    nrows = int(np.ceil(n_metrics / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).reshape(-1)

    controllers = list(summary_df["controller"].unique())
    regimes = list(summary_df["regime"].unique())
    x = np.arange(len(regimes))
    width = 0.72 / max(1, len(controllers))

    for ax_idx, (metric_key, metric_label) in enumerate(metrics_spec):
        ax = axes_flat[ax_idx]
        sub = summary_df[summary_df["metric"] == metric_key]
        for c_idx, ctrl in enumerate(controllers):
            c_sub = sub[sub["controller"] == ctrl].set_index("regime")
            means = [float(c_sub.loc[r, "mean"]) if r in c_sub.index else 0.0 for r in regimes]
            errs = [
                float(c_sub.loc[r, "ci_half_width"]) if r in c_sub.index else 0.0
                for r in regimes
            ]
            offset = (c_idx - 0.5 * (len(controllers) - 1)) * width
            ax.bar(
                x + offset,
                means,
                width=width * 0.92,
                yerr=errs,
                capsize=3,
                label=ctrl,
                color=OKABE_ITO[c_idx % len(OKABE_ITO)],
                alpha=0.9,
            )
        ax.set_title(metric_label)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes)
        if ax_idx == 0:
            ax.legend(frameon=True)

    for j in range(n_metrics, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    if output_stem is not None:
        save_publication_figure(fig, output_stem)
    return fig


def plot_lyapunov_and_safety_traces(
    traces_by_controller: Dict[str, Dict[str, List[float]]],
    spillback_thresh: float = 0.85,
    starvation_thresh: float = 90.0,
    title: str = "Mechanistic Diagnostics: Lyapunov Queue Energy & CMDP Safety Thresholds",
    output_stem: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 3-panel mechanistic diagnostic figure for Notebook 01."""
    set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    for idx, (name, tr) in enumerate(traces_by_controller.items()):
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        t = np.asarray(tr["sim_time"], dtype=np.float64)
        axes[0].plot(t, tr["lyapunov_quad_queue"], label=name, color=color, lw=1.8)
        axes[1].plot(t, tr["max_lane_occupancy"], label=name, color=color, lw=1.8)
        axes[2].plot(t, tr["max_red_wait_sec"], label=name, color=color, lw=1.8)

    axes[0].set_title(r"Lyapunov Queue Energy $V(Q_t) = \frac{1}{2}\sum_l Q_l(t)^2$")
    axes[0].set_xlabel("Simulation Time (s)")
    axes[0].set_ylabel(r"$V(Q_t)$")
    axes[0].legend(frameon=True)

    axes[1].axhline(
        spillback_thresh, color="#D55E00", ls="--", lw=1.3, label=rf"$\tau_{{\mathrm{{spill}}}}={spillback_thresh}$"
    )
    axes[1].set_title("Peak Incoming Lane Occupancy")
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Max Lane Occupancy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(frameon=True)

    axes[2].axhline(
        starvation_thresh, color="#D55E00", ls="--", lw=1.3, label=rf"$\tau_{{\mathrm{{starve}}}}={starvation_thresh:.0f}\,$s"
    )
    axes[2].set_title("Peak Red-Approach Waiting Time")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].set_ylabel("Max Wait Time (s)")
    axes[2].legend(frameon=True)

    fig.suptitle(title, y=1.03)
    fig.tight_layout()
    if output_stem is not None:
        save_publication_figure(fig, output_stem)
    return fig
