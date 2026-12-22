"""Unified Weights & Biases + offline CSV/JSONL experiment logger.

Strictly separates:
  1. Headline evaluation metrics (the 8 prioritised metrics -> `headline_metrics.csv`)
  2. Mechanistic mathematical diagnostics (KL, gradient variance, lambda_k -> `diagnostics.csv`)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class ExperimentLogger:
    """Dual W&B + local CSV/JSONL logger with automatic offline fallback."""

    def __init__(
        self,
        experiment_name: str,
        results_dir: str | Path = "results",
        config: Optional[Dict[str, Any]] = None,
        wandb_project: Optional[str] = "safe-marl-traffic-control",
        wandb_mode: str = "offline",
    ) -> None:
        self.experiment_name = experiment_name
        self.run_dir = Path(results_dir) / experiment_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or {}

        # Save resolved config snapshot for full reproducibility
        (self.run_dir / "config_snapshot.json").write_text(
            json.dumps(self.config, indent=2, default=str), encoding="utf-8"
        )

        self._headline_rows: List[Dict[str, Any]] = []
        self._diagnostic_rows: List[Dict[str, Any]] = []
        self._wandb_run: Any = None

        if wandb_project and wandb_mode != "disabled":
            try:
                import wandb  # type: ignore

                self._wandb_run = wandb.init(
                    project=wandb_project,
                    name=experiment_name,
                    config=self.config,
                    mode=wandb_mode,
                    dir=str(self.run_dir),
                    reinit="finish_previous",
                )
            except Exception:
                self._wandb_run = None

    def log_headline(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log a row of the 8 headline evaluation metrics."""
        row = dict(metrics)
        if step is not None:
            row["step"] = step
        self._headline_rows.append(row)
        self._write_csv(self.run_dir / "headline_metrics.csv", self._headline_rows)
        if self._wandb_run is not None:
            prefixed = {
                f"headline/{k}": v
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            self._wandb_run.log(prefixed, step=step)

    def log_diagnostics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log mechanistic mathematical diagnostics (KL, grad var, lambda_k, Bellman err)."""
        row = dict(metrics)
        if step is not None:
            row["step"] = step
        self._diagnostic_rows.append(row)
        self._write_csv(self.run_dir / "diagnostics.csv", self._diagnostic_rows)
        if self._wandb_run is not None:
            prefixed = {
                f"diag/{k}": v
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            self._wandb_run.log(prefixed, step=step)

    @staticmethod
    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        fieldnames: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def finish(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
