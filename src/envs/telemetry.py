"""Exact TraCI/Libsumo telemetry collector for the 8 headline metrics and diagnostics.

Hooks into every 1-second SUMO simulation step so zero departures, arrivals,
collisions, emergency braking events, or teleports are missed between RL
control intervals (`delta_time`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np


@dataclass
class EpisodeTelemetry:
    """Structured summary of all 8 headline metrics plus safety/braking honesty counters."""

    # 8 Headline Metrics
    avg_travel_time_sec: float
    avg_waiting_time_sec: float
    avg_queue_length: float
    throughput_veh_per_episode: int
    throughput_veh_per_hour: float
    safety_violation_count: int
    safety_violation_rate: float
    collision_count: int
    episode_return_discounted: float
    episode_return_undiscounted: float

    # Detailed CMDP Cost Breakdown & Scientific Honesty Telemetry
    spillback_violation_count: int
    starvation_violation_count: int
    discounted_cost_spillback: float
    discounted_cost_starvation: float
    emergency_braking_count: int
    teleport_count: int
    departed_vehicles: int
    active_vehicles_end: int
    sim_seconds: float
    control_steps: int

    # Optional time-series traces for mechanistic diagnostics (e.g. Notebook 01 Lyapunov)
    traces: Dict[str, List[float]] = field(default_factory=dict)

    def to_headline_dict(self) -> Dict[str, Any]:
        """Return clean dictionary of the prioritised headline metrics."""
        return {
            "avg_travel_time_sec": self.avg_travel_time_sec,
            "avg_waiting_time_sec": self.avg_waiting_time_sec,
            "avg_queue_length": self.avg_queue_length,
            "throughput_veh_per_episode": self.throughput_veh_per_episode,
            "throughput_veh_per_hour": self.throughput_veh_per_hour,
            "safety_violation_count": self.safety_violation_count,
            "safety_violation_rate": self.safety_violation_rate,
            "collision_count": self.collision_count,
            "episode_return_discounted": self.episode_return_discounted,
            "episode_return_undiscounted": self.episode_return_undiscounted,
            "spillback_violation_count": self.spillback_violation_count,
            "starvation_violation_count": self.starvation_violation_count,
            "discounted_cost_spillback": self.discounted_cost_spillback,
            "discounted_cost_starvation": self.discounted_cost_starvation,
            "emergency_braking_count": self.emergency_braking_count,
            "teleport_count": self.teleport_count,
        }


class TelemetryTracker:
    """Accumulates exact per-second SUMO telemetry and per-decision-step CMDP costs."""

    def __init__(self, gamma: float = 0.99, record_traces: bool = True) -> None:
        self.gamma = float(gamma)
        self.record_traces = bool(record_traces)
        self.reset()

    def reset(self) -> None:
        self._depart_times: Dict[str, float] = {}
        self._completed_travel_times: List[float] = []
        self._veh_accum_wait: Dict[str, float] = {}
        self._collision_count: int = 0
        self._emergency_braking_count: int = 0
        self._teleport_count: int = 0
        self._sim_steps: int = 0
        self._last_sim_time: float = 0.0

        # Per-RL-step accumulators
        self._control_steps: int = 0
        self._queue_samples: List[float] = []
        self._return_undisc: float = 0.0
        self._return_disc: float = 0.0
        self._cost_c1_disc: float = 0.0
        self._cost_c2_disc: float = 0.0
        self._spillback_events: int = 0
        self._starvation_events: int = 0
        self._steps_with_any_violation: int = 0

        self._traces: Dict[str, List[float]] = {
            "sim_time": [],
            "mean_queue": [],
            "lyapunov_quad_queue": [],
            "max_lane_occupancy": [],
            "max_red_wait_sec": [],
            "cost_spillback": [],
            "cost_starvation": [],
            "team_reward": [],
        }

    def on_sim_step(self, sumo_conn: Any) -> None:
        """Invoke immediately after every 1-second `sumo.simulationStep()`."""
        sim_t = float(sumo_conn.simulation.getTime())
        self._last_sim_time = sim_t
        self._sim_steps += 1

        # Departures & arrivals for exact travel time and throughput
        for vid in sumo_conn.simulation.getDepartedIDList():
            self._depart_times[vid] = sim_t
            self._veh_accum_wait.setdefault(vid, 0.0)

        for vid in sumo_conn.simulation.getArrivedIDList():
            dep_t = self._depart_times.pop(vid, None)
            if dep_t is not None:
                self._completed_travel_times.append(max(0.0, sim_t - dep_t))

        # Per-vehicle waiting time (accumulate 1s of waiting whenever speed < 0.1 m/s)
        for vid in sumo_conn.vehicle.getIDList():
            w = float(sumo_conn.vehicle.getAccumulatedWaitingTime(vid))
            prev = self._veh_accum_wait.get(vid, 0.0)
            if w > prev:
                self._veh_accum_wait[vid] = w

        # Scientifically honest safety/collision counters
        # Note: getCollidingVehiclesNumber returns vehicles involved (2 per pairwise crash)
        colliding_vehs = int(sumo_conn.simulation.getCollidingVehiclesNumber())
        if colliding_vehs > 0:
            self._collision_count += max(1, colliding_vehs // 2)

        if hasattr(sumo_conn.simulation, "getEmergencyStoppingVehiclesNumber"):
            self._emergency_braking_count += int(
                sumo_conn.simulation.getEmergencyStoppingVehiclesNumber()
            )
        self._teleport_count += int(sumo_conn.simulation.getStartingTeleportNumber())

    def on_control_step(
        self,
        sim_time: float,
        team_reward: float,
        cost_spillback: float,
        cost_starvation: float,
        spillback_lane_count: int,
        starvation_agent_count: int,
        mean_queue_per_agent: float,
        lyapunov_quad_queue: float,
        max_lane_occupancy: float,
        max_red_wait_sec: float,
    ) -> None:
        """Record metrics at each RL control decision step t."""
        discount = self.gamma ** self._control_steps
        self._return_undisc += float(team_reward)
        self._return_disc += discount * float(team_reward)
        self._cost_c1_disc += discount * float(cost_spillback)
        self._cost_c2_disc += discount * float(cost_starvation)

        self._spillback_events += int(spillback_lane_count)
        self._starvation_events += int(starvation_agent_count)
        if spillback_lane_count > 0 or starvation_agent_count > 0:
            self._steps_with_any_violation += 1

        self._queue_samples.append(float(mean_queue_per_agent))
        self._control_steps += 1

        if self.record_traces:
            self._traces["sim_time"].append(float(sim_time))
            self._traces["mean_queue"].append(float(mean_queue_per_agent))
            self._traces["lyapunov_quad_queue"].append(float(lyapunov_quad_queue))
            self._traces["max_lane_occupancy"].append(float(max_lane_occupancy))
            self._traces["max_red_wait_sec"].append(float(max_red_wait_sec))
            self._traces["cost_spillback"].append(float(cost_spillback))
            self._traces["cost_starvation"].append(float(cost_starvation))
            self._traces["team_reward"].append(float(team_reward))

    def summarize(self) -> EpisodeTelemetry:
        """Compile final episode metrics."""
        completed = len(self._completed_travel_times)
        avg_tt = float(np.mean(self._completed_travel_times)) if completed > 0 else 0.0
        wait_vals = list(self._veh_accum_wait.values())
        avg_wait = float(np.mean(wait_vals)) if wait_vals else 0.0
        avg_q = float(np.mean(self._queue_samples)) if self._queue_samples else 0.0

        sim_hours = max(self._last_sim_time, 1.0) / 3600.0
        throughput_vph = float(completed) / sim_hours

        raw_violations = self._spillback_events + self._starvation_events
        violation_rate = (
            float(self._steps_with_any_violation) / float(self._control_steps)
            if self._control_steps > 0
            else 0.0
        )

        return EpisodeTelemetry(
            avg_travel_time_sec=avg_tt,
            avg_waiting_time_sec=avg_wait,
            avg_queue_length=avg_q,
            throughput_veh_per_episode=completed,
            throughput_veh_per_hour=throughput_vph,
            safety_violation_count=raw_violations,
            safety_violation_rate=violation_rate,
            collision_count=self._collision_count,
            episode_return_discounted=self._return_disc,
            episode_return_undiscounted=self._return_undisc,
            spillback_violation_count=self._spillback_events,
            starvation_violation_count=self._starvation_events,
            discounted_cost_spillback=self._cost_c1_disc,
            discounted_cost_starvation=self._cost_c2_disc,
            emergency_braking_count=self._emergency_braking_count,
            teleport_count=self._teleport_count,
            departed_vehicles=completed + len(self._depart_times),
            active_vehicles_end=len(self._depart_times),
            sim_seconds=self._last_sim_time,
            control_steps=self._control_steps,
            traces=self._traces if self.record_traces else {},
        )
