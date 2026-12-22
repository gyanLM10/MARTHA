"""Deterministic Fixed-Time traffic signal controller baseline."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class FixedTimeController:
    """Cyclic Fixed-Time traffic signal controller.

    Holds each green phase for `green_duration_sec` seconds before advancing to
    the next phase modulo |A_i|. Serves as the non-adaptive classical baseline.
    """

    def __init__(self, green_duration_sec: int = 30, delta_time: int = 5) -> None:
        self.green_duration_sec = int(green_duration_sec)
        self.delta_time = int(delta_time)
        self.steps_per_phase = max(1, self.green_duration_sec // self.delta_time)
        self._step_count = 0

    def reset(self) -> None:
        self._step_count = 0

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        actions: Dict[str, int] = {}
        for agent_id in env.agents:
            n_actions = int(env.action_spaces[agent_id].n)
            phase_idx = (self._step_count // self.steps_per_phase) % n_actions
            actions[agent_id] = int(phase_idx)
        self._step_count += 1
        return actions
