"""Actuated Max-Pressure traffic signal controller (Varaiya, 2013).

Computes exact phase pressure from SUMO's controlled lane movements:
    P_i(p) = sum_{(l_in, l_out) in M_i(p)} (q_t(l_in) - q_t(l_out))
and selects the phase maximising pressure subject to minimum green duration.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.envs.telemetry import EpisodeTelemetry


class MaxPressureController:
    """Throughput-optimal Max-Pressure decentralised baseline controller."""

    def __init__(self, min_green_sec: float = 10.0) -> None:
        self.min_green_sec = float(min_green_sec)
        self._phase_movements_cache: Dict[str, List[List[Tuple[str, str]]]] = {}

    def reset(self) -> None:
        self._phase_movements_cache.clear()

    def _get_phase_movements(
        self, env: Any, agent_id: str
    ) -> List[List[Tuple[str, str]]]:
        """Extract unique (in_lane, out_lane) movement pairs activated by each green phase."""
        if agent_id in self._phase_movements_cache:
            return self._phase_movements_cache[agent_id]

        ts = env.traffic_signals[agent_id]
        links = env.sumo.trafficlight.getControlledLinks(agent_id)
        phase_movements: List[List[Tuple[str, str]]] = []

        for phase in ts.green_phases:
            state_str = phase.state
            movements: set[Tuple[str, str]] = set()
            for idx, link_group in enumerate(links):
                if idx < len(state_str) and state_str[idx] in ("G", "g"):
                    for conn in link_group:
                        in_lane, out_lane = conn[0], conn[1]
                        if in_lane and out_lane:
                            movements.add((in_lane, out_lane))
            phase_movements.append(sorted(movements))

        self._phase_movements_cache[agent_id] = phase_movements
        return phase_movements

    def select_actions(
        self,
        env: Any,
        obs: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        sumo = env.sumo
        actions: Dict[str, int] = {}

        for agent_id in env.agents:
            ts = env.traffic_signals[agent_id]
            n_actions = int(env.action_spaces[agent_id].n)
            curr_phase = int(ts.green_phase) % n_actions

            # Respect minimum green phase duration
            if float(ts.time_since_last_phase_change) < self.min_green_sec:
                actions[agent_id] = curr_phase
                continue

            phase_movements = self._get_phase_movements(env, agent_id)
            pressures = np.zeros(n_actions, dtype=np.float64)

            for p_idx in range(min(n_actions, len(phase_movements))):
                p_val = 0.0
                for in_lane, out_lane in phase_movements[p_idx]:
                    q_in = float(sumo.lane.getLastStepHaltingNumber(in_lane))
                    q_out = float(sumo.lane.getLastStepHaltingNumber(out_lane))
                    p_val += q_in - q_out
                pressures[p_idx] = p_val

            # Apply action mask if provided and non-empty
            if infos and agent_id in infos and "action_mask" in infos[agent_id]:
                mask = infos[agent_id]["action_mask"]
                if mask.sum() > 0:
                    pressures = np.where(mask > 0, pressures, -1e9)

            # Tie-break in favour of keeping current phase to avoid needless yellow loss
            best_p = int(np.argmax(pressures))
            if np.isclose(pressures[best_p], pressures[curr_phase]):
                best_p = curr_phase
            actions[agent_id] = best_p

        return actions


def evaluate_controller(
    env: Any,
    controller: Any,
    seed: int = 0,
) -> EpisodeTelemetry:
    """Run one complete SUMO episode with a controller and return EpisodeTelemetry."""
    if hasattr(controller, "reset"):
        controller.reset()
    obs, infos = env.reset(seed=seed)

    while env.agents:
        actions = controller.select_actions(env, obs, infos)
        obs, _, terminations, truncations, infos = env.step(actions)
        if all(terminations.values()) or all(truncations.values()):
            break

    return env.get_episode_telemetry()
