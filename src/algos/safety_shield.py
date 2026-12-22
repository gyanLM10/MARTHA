"""Deterministic Safety Shield enforcing Class-2 per-step state-wise invariance constraints.

Enforces h(s_t, a_t) <= 0 at every control step t via exact binary action masking:
  1. Minimum green-phase duration (g_min = 10s).
  2. Mandatory yellow / all-red clearance transitions (enforced with SUMO signal logic).
  3. Hard anti-starvation ceiling (W_hard = 120s), restricting valid phases to those
     serving the maximally starved incoming approach.

Provides both:
  - Training-time logit masking (so PPO policy gradients remain strictly inside the
    feasible safe action set A_safe(s_t)).
  - Execution-time deterministic action filtering with intervention-rate telemetry.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


class SafetyShield:
    """Stateless hard action-masking shield with intervention counter."""

    def __init__(self) -> None:
        self.total_decisions: int = 0
        self.total_interventions: int = 0

    def reset_stats(self) -> None:
        self.total_decisions = 0
        self.total_interventions = 0

    @property
    def intervention_rate(self) -> float:
        if self.total_decisions == 0:
            return 0.0
        return float(self.total_interventions) / float(self.total_decisions)

    @staticmethod
    def mask_logits(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Mask infeasible action logits to -1e8 while preserving gradients on safe actions."""
        valid = action_mask > 0.5
        has_valid = valid.any(dim=-1, keepdim=True)
        safe_valid = torch.where(has_valid, valid, torch.ones_like(valid))
        return logits.masked_fill(~safe_valid, -1e8)

    def filter_actions(
        self,
        proposed_actions: Dict[str, int],
        action_masks: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, int], int]:
        """Project proposed joint action onto the hard-safe set M_t^i."""
        safe_actions: Dict[str, int] = {}
        interventions = 0
        for agent_id, act in proposed_actions.items():
            self.total_decisions += 1
            mask = action_masks.get(agent_id)
            if mask is not None and len(mask) > act and mask[act] == 0:
                valid = np.flatnonzero(mask > 0)
                if len(valid) > 0:
                    safe_actions[agent_id] = int(valid[0])
                    interventions += 1
                    self.total_interventions += 1
                    continue
            safe_actions[agent_id] = int(act)
        return safe_actions, interventions


class ShieldedControllerWrapper:
    """Wraps any policy/controller with a deterministic Class-2 SafetyShield at evaluation time."""

    def __init__(self, base_controller: Any) -> None:
        self.base_controller = base_controller
        self.shield = SafetyShield()

    def reset(self) -> None:
        self.shield.reset_stats()
        if hasattr(self.base_controller, "reset"):
            self.base_controller.reset()

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        raw_actions = self.base_controller.select_actions(env, obs, infos)
        masks = env.get_action_masks()
        safe_actions, _ = self.shield.filter_actions(raw_actions, masks)
        return safe_actions
