"""Constrained Dec-POMDP (C-Dec-POMDP) Traffic Signal Control Environment.

Wraps `sumo_rl.parallel_env` (PettingZoo ParallelEnv API) to expose:
  1. Local observations o_t^i (incoming lane densities, normalised queue lengths,
     phase one-hot, elapsed green time, max red wait, plus an ablation toggle for
     1-hop neighbour pressure).
  2. Global state s_t strictly separated for CTDE centralised critics / QMIX mixers
     (never passed to decentralised actors at execution time), plus agent-specific
     global state builder `get_agent_specific_state(s_t, o_t^i, agent_idx)`.
  3. Cooperative team reward R(s_t, a_t).
  4. Explicit CMDP cost vector C(s_t, a_t) = [C_1 (spillback), C_2 (starvation)].
  5. Hard per-step state-wise safety action masks h(s_t, a_t) <= 0.
  6. Per-second TraCI/Libsumo telemetry via `TelemetryTracker`.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from src.envs.sumo_network import NetworkTopology, ensure_sumo_home, prepare_scenario
from src.envs.telemetry import EpisodeTelemetry, TelemetryTracker


class CDecPOMDPTrafficEnv:
    """PettingZoo-compatible C-Dec-POMDP wrapper over `sumo_rl.parallel_env`."""

    def __init__(
        self,
        net_file: str | Path,
        route_file: str | Path,
        topology: NetworkTopology,
        env_cfg: Dict[str, Any],
        safety_cfg: Dict[str, Any],
        seed: int = 0,
        smoke_test: bool = False,
        include_neighbor_pressure: Optional[bool] = None,
        enforce_hard_shield: bool = False,
        record_traces: bool = True,
    ) -> None:
        self.net_file = Path(net_file)
        self.route_file = Path(route_file)
        self.topology = topology
        self.env_cfg = env_cfg
        self.safety_cfg = safety_cfg
        self.seed = int(seed)
        self.smoke_test = bool(smoke_test)
        self.enforce_hard_shield = bool(enforce_hard_shield)

        sim_cfg = env_cfg["simulation"]
        obs_cfg = env_cfg["observation"]
        rew_cfg = env_cfg["reward"]
        cmdp_cfg = safety_cfg["cmdp_constraints"]
        shield_cfg = safety_cfg["hard_shield"]

        self.delta_time = int(sim_cfg["delta_time"])
        self.yellow_time = int(sim_cfg["yellow_time"])
        self.min_green = int(sim_cfg["min_green"])
        self.max_green = int(sim_cfg["max_green"])
        self.episode_seconds = (
            int(sim_cfg["smoke_episode_seconds"])
            if smoke_test
            else int(sim_cfg["episode_seconds"])
        )
        self.use_gui = bool(sim_cfg.get("gui", False))
        libsumo_available = importlib.util.find_spec("libsumo") is not None
        self.use_libsumo = (
            bool(sim_cfg.get("use_libsumo", True))
            and not self.use_gui
            and libsumo_available
        )

        self.include_neighbor_pressure = (
            bool(obs_cfg["include_neighbor_pressure"])
            if include_neighbor_pressure is None
            else bool(include_neighbor_pressure)
        )
        self.queue_norm_cap = float(obs_cfg["queue_norm_cap"])
        self.wait_norm_cap = float(obs_cfg["wait_norm_cap"])

        self.queue_weight = float(rew_cfg["queue_weight"])
        self.wait_delta_weight = float(rew_cfg["wait_delta_weight"])
        self.wait_scale = float(rew_cfg["wait_scale"])
        self.gamma = float(rew_cfg["gamma"])

        # Class 1: Expectation-based CMDP constraint thresholds
        self.spillback_occ_thresh = float(cmdp_cfg["spillback"]["occupancy_threshold"])
        self.starvation_wait_thresh = float(cmdp_cfg["starvation"]["wait_threshold_sec"])

        # Class 2: Hard per-step invariance constraint thresholds
        self.hard_min_green = float(shield_cfg["min_green_sec"])
        self.hard_starvation_sec = float(shield_cfg["hard_starvation_sec"])

        # Configure SUMO_HOME and optional LIBSUMO_AS_TRACI before importing sumo_rl
        ensure_sumo_home()
        if self.use_libsumo:
            os.environ["LIBSUMO_AS_TRACI"] = "1"
        else:
            os.environ.pop("LIBSUMO_AS_TRACI", None)

        import sumo_rl  # Lazy import after LIBSUMO_AS_TRACI is set

        additional_cmd = (
            f"--collision.action {sim_cfg.get('collision_action', 'warn')} "
            f"--step-length {float(sim_cfg.get('step_length', 1.0))} "
            f"--no-step-log true --no-warnings true"
        )

        self._pz_env = sumo_rl.parallel_env(
            net_file=str(self.net_file),
            route_file=str(self.route_file),
            use_gui=self.use_gui,
            num_seconds=self.episode_seconds,
            delta_time=self.delta_time,
            yellow_time=self.yellow_time,
            min_green=self.min_green,
            max_green=self.max_green,
            time_to_teleport=int(sim_cfg.get("time_to_teleport", 300)),
            sumo_seed=self.seed,
            additional_sumo_cmd=additional_cmd,
            add_system_info=False,
            add_per_agent_info=False,
        )

        self.possible_agents: List[str] = sorted(list(self._pz_env.possible_agents))
        self.agents: List[str] = list(self.possible_agents)
        self.num_agents: int = len(self.possible_agents)
        self.agent_to_idx: Dict[str, int] = {a: i for i, a in enumerate(self.possible_agents)}

        # Telemetry tracker
        self.telemetry = TelemetryTracker(gamma=self.gamma, record_traces=record_traces)

        # Internal state cached between steps
        self._prev_total_wait: Dict[str, float] = {a: 0.0 for a in self.possible_agents}
        self._hooked_sumo_step = False
        self._max_in_lanes = 0
        self._num_actions = 0
        self._max_neighbors = max(
            (len(self.topology.neighbors.get(a, [])) for a in self.possible_agents),
            default=0,
        )
        self._last_global_state: Optional[np.ndarray] = None
        self._last_obs: Dict[str, np.ndarray] = {}

        # Spaces are finalised on first reset (after SUMO initializes TrafficSignal objects)
        self.observation_spaces: Dict[str, gym.spaces.Box] = {}
        self.action_spaces: Dict[str, gym.spaces.Discrete] = {}
        self.state_space: Optional[gym.spaces.Box] = None

    @property
    def _sumo_env(self) -> Any:
        """Underlying `sumo_rl.SumoEnvironment` instance."""
        return self._pz_env.unwrapped.env

    @property
    def sumo(self) -> Any:
        """Active TraCI or Libsumo connection."""
        return self._sumo_env.sumo

    @property
    def traffic_signals(self) -> Dict[str, Any]:
        """Map from agent ID to `sumo_rl.TrafficSignal`."""
        return self._sumo_env.traffic_signals

    def _install_sim_step_hook(self) -> None:
        """Hook `_sumo_step` on `SumoEnvironment` to capture exact 1s telemetry."""
        if self._hooked_sumo_step:
            return
        sumo_env = self._sumo_env
        original_step = sumo_env._sumo_step

        def _hooked_step() -> None:
            original_step()
            self.telemetry.on_sim_step(sumo_env.sumo)

        sumo_env._sumo_step = _hooked_step
        self._hooked_sumo_step = True

    def _init_spaces_from_signals(self) -> None:
        """Infer exact fixed-size observation, action, and global state spaces."""
        if self.observation_spaces:
            return
        self._max_in_lanes = max(len(self.traffic_signals[a].lanes) for a in self.possible_agents)
        self._num_actions = int(self._pz_env.action_space(self.possible_agents[0]).n)

        # Local obs: [densities (L), queues (L), phase_onehot (A), elapsed_green (1), max_red_wait (1)]
        # + optional [1-hop neighbor pressure (max_neighbors)]
        obs_dim = 2 * self._max_in_lanes + self._num_actions + 2
        if self.include_neighbor_pressure:
            obs_dim += max(1, self._max_neighbors)

        for a in self.possible_agents:
            self.observation_spaces[a] = gym.spaces.Box(
                low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32
            )
            self.action_spaces[a] = gym.spaces.Discrete(self._num_actions)

        # Global state s_t: concatenated [per-agent densities (L), queues (L), phase_onehot (A)]
        # + 6 global congestion statistics
        state_dim = self.num_agents * (2 * self._max_in_lanes + self._num_actions) + 6
        self.state_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(state_dim,), dtype=np.float32
        )

    def _compute_agent_lane_metrics(self, agent_id: str) -> Dict[str, Any]:
        """Query exact SUMO lane densities, queues, occupancies, and waiting times."""
        ts = self.traffic_signals[agent_id]
        sumo = self.sumo

        densities = np.zeros(self._max_in_lanes, dtype=np.float32)
        queues = np.zeros(self._max_in_lanes, dtype=np.float32)
        occupancies = np.zeros(self._max_in_lanes, dtype=np.float32)
        raw_queues = np.zeros(self._max_in_lanes, dtype=np.float32)
        lane_max_wait = np.zeros(self._max_in_lanes, dtype=np.float32)
        total_wait = 0.0

        for idx, lane_id in enumerate(ts.lanes):
            halted = float(sumo.lane.getLastStepHaltingNumber(lane_id))
            # SUMO occupancy is returned in [0, 100]%
            occ = float(sumo.lane.getLastStepOccupancy(lane_id)) / 100.0
            lane_len = max(float(sumo.lane.getLength(lane_id)), 1.0)
            veh_ids = sumo.lane.getLastStepVehicleIDs(lane_id)
            density = min(1.0, (len(veh_ids) * 7.5) / lane_len)

            max_w = 0.0
            for vid in veh_ids:
                vw = float(sumo.vehicle.getWaitingTime(vid))
                total_wait += vw
                if vw > max_w:
                    max_w = vw

            densities[idx] = density
            queues[idx] = min(1.0, halted / self.queue_norm_cap)
            raw_queues[idx] = halted
            occupancies[idx] = np.clip(occ, 0.0, 1.0)
            lane_max_wait[idx] = max_w

        out_queue = 0.0
        for out_lane in ts.out_lanes:
            out_queue += float(sumo.lane.getLastStepHaltingNumber(out_lane))

        phase_oh = np.zeros(self._num_actions, dtype=np.float32)
        phase_oh[int(ts.green_phase) % self._num_actions] = 1.0

        elapsed_green = float(ts.time_since_last_phase_change)
        max_wait_sec = float(lane_max_wait.max()) if len(ts.lanes) > 0 else 0.0
        pressure = (float(raw_queues.sum()) - out_queue) / max(1.0, self.queue_norm_cap)

        return {
            "densities": densities,
            "queues": queues,
            "raw_queues": raw_queues,
            "occupancies": occupancies,
            "lane_max_wait": lane_max_wait,
            "phase_onehot": phase_oh,
            "elapsed_green": elapsed_green,
            "max_wait_sec": max_wait_sec,
            "total_wait": total_wait,
            "pressure": pressure,
            "num_in_lanes": len(ts.lanes),
        }

    def _build_obs_and_state(
        self, metrics_by_agent: Dict[str, Dict[str, Any]]
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Construct decentralised local observations o_t^i and centralised state s_t."""
        obs_dict: Dict[str, np.ndarray] = {}
        state_chunks: List[np.ndarray] = []

        all_queues: List[float] = []
        all_occs: List[float] = []
        all_pressures: List[float] = []

        for a in self.possible_agents:
            m = metrics_by_agent[a]
            parts = [
                m["densities"],
                m["queues"],
                m["phase_onehot"],
                np.array(
                    [
                        min(1.0, m["elapsed_green"] / max(1.0, float(self.max_green))),
                        min(1.0, m["max_wait_sec"] / self.wait_norm_cap),
                    ],
                    dtype=np.float32,
                ),
            ]
            if self.include_neighbor_pressure:
                nbr_vec = np.zeros(max(1, self._max_neighbors), dtype=np.float32)
                for k, nbr in enumerate(self.topology.neighbors.get(a, [])):
                    if nbr in metrics_by_agent and k < len(nbr_vec):
                        nbr_vec[k] = np.clip(metrics_by_agent[nbr]["pressure"], -5.0, 5.0)
                parts.append(nbr_vec)

            obs_dict[a] = np.concatenate(parts).astype(np.float32)

            state_chunks.append(m["densities"])
            state_chunks.append(m["queues"])
            state_chunks.append(m["phase_onehot"])

            all_queues.append(float(m["raw_queues"].sum()))
            all_occs.extend(m["occupancies"][: m["num_in_lanes"]].tolist())
            all_pressures.append(float(m["pressure"]))

        q_arr = np.asarray(all_queues, dtype=np.float32)
        occ_arr = np.asarray(all_occs, dtype=np.float32) if all_occs else np.zeros(1, dtype=np.float32)
        p_arr = np.asarray(all_pressures, dtype=np.float32)
        active_vehs = float(len(self.sumo.vehicle.getIDList()))

        global_stats = np.array(
            [
                float(q_arr.mean()) / self.queue_norm_cap,
                float(q_arr.max()) / self.queue_norm_cap,
                float(q_arr.std()) / self.queue_norm_cap,
                float(occ_arr.mean()),
                float(occ_arr.max()),
                min(5.0, active_vehs / (self.num_agents * self.queue_norm_cap)),
            ],
            dtype=np.float32,
        )
        state_chunks.append(global_stats)
        global_state = np.concatenate(state_chunks).astype(np.float32)
        return obs_dict, global_state

    def get_global_state(self) -> np.ndarray:
        """Return centralised global state s_t (for CTDE critics / QMIX mixers only)."""
        if self._last_global_state is None:
            raise RuntimeError("Call reset() before requesting global state.")
        return self._last_global_state.copy()

    def get_agent_specific_state(self, agent_id: str) -> np.ndarray:
        """Construct agent-specific centralised state [s_t, o_t^i, one_hot(i)] for MAPPO-OS."""
        s = self.get_global_state()
        o_i = self._last_obs[agent_id]
        agent_oh = np.zeros(self.num_agents, dtype=np.float32)
        agent_oh[self.agent_to_idx[agent_id]] = 1.0
        return np.concatenate([s, o_i, agent_oh]).astype(np.float32)

    def get_action_masks(self) -> Dict[str, np.ndarray]:
        """Compute Class-2 hard per-step safety invariance masks h(s_t, a_t) <= 0.

        Enforces:
          1. Minimum green-phase duration: if elapsed_green < g_min, only current phase is valid.
          2. Hard anti-starvation ceiling: if any approach exceeds `hard_starvation_sec`,
             restrict to the green phase serving the maximally starved lane (if not locked by min_green).
        """
        masks: Dict[str, np.ndarray] = {}
        for a in self.possible_agents:
            ts = self.traffic_signals[a]
            mask = np.ones(self._num_actions, dtype=np.int8)
            curr_phase = int(ts.green_phase) % self._num_actions

            # Constraint 2a: Minimum green duration
            if float(ts.time_since_last_phase_change) < self.hard_min_green:
                mask[:] = 0
                mask[curr_phase] = 1
                masks[a] = mask
                continue

            # Constraint 2b: Hard anti-starvation ceiling
            max_wait = 0.0
            starved_lane_idx = -1
            for idx, lane_id in enumerate(ts.lanes):
                for vid in self.sumo.lane.getLastStepVehicleIDs(lane_id):
                    w = float(self.sumo.vehicle.getWaitingTime(vid))
                    if w > max_wait:
                        max_wait = w
                        starved_lane_idx = idx

            if max_wait >= self.hard_starvation_sec and starved_lane_idx >= 0:
                # Identify a green phase that gives green ('G'/'g') to the starved lane
                starved_lane = ts.lanes[starved_lane_idx]
                serving_phases = self._phases_serving_lane(a, starved_lane)
                if serving_phases:
                    mask[:] = 0
                    for p in serving_phases:
                        mask[p] = 1

            masks[a] = mask
        return masks

    def _phases_serving_lane(self, agent_id: str, lane_id: str) -> List[int]:
        """Return list of green phase indices that give green signal to `lane_id`."""
        ts = self.traffic_signals[agent_id]
        links = self.sumo.trafficlight.getControlledLinks(agent_id)
        matching_link_indices = [
            i
            for i, link_group in enumerate(links)
            if any(conn[0] == lane_id for conn in link_group)
        ]
        if not matching_link_indices:
            return []

        serving: List[int] = []
        for p_idx, phase in enumerate(ts.green_phases):
            state_str = phase.state
            if any(
                idx < len(state_str) and state_str[idx] in ("G", "g")
                for idx in matching_link_indices
            ):
                serving.append(p_idx)
        return serving

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset SUMO simulation, telemetry, and return initial (obs_dict, infos)."""
        if seed is not None:
            self.seed = int(seed)
        self.telemetry.reset()
        self._hooked_sumo_step = False

        self._pz_env.reset(seed=self.seed)
        self._install_sim_step_hook()
        self._init_spaces_from_signals()
        self.agents = list(self.possible_agents)

        metrics_by_agent = {a: self._compute_agent_lane_metrics(a) for a in self.possible_agents}
        for a in self.possible_agents:
            self._prev_total_wait[a] = metrics_by_agent[a]["total_wait"]

        obs_dict, global_state = self._build_obs_and_state(metrics_by_agent)
        self._last_obs = obs_dict
        self._last_global_state = global_state
        action_masks = self.get_action_masks()

        infos = {
            a: {"action_mask": action_masks[a], "global_state_dim": int(global_state.shape[0])}
            for a in self.possible_agents
        }
        return obs_dict, infos

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Any],
    ]:
        """Execute joint action a_t, compute cooperative reward R and CMDP costs C_1, C_2."""
        applied_actions = dict(actions)
        shield_interventions = 0

        if self.enforce_hard_shield:
            masks = self.get_action_masks()
            for a in self.agents:
                act = int(applied_actions[a])
                if masks[a][act] == 0:
                    valid = np.flatnonzero(masks[a])
                    applied_actions[a] = int(valid[0])
                    shield_interventions += 1

        _, _, terminations, truncations, _ = self._pz_env.step(applied_actions)

        metrics_by_agent = {a: self._compute_agent_lane_metrics(a) for a in self.possible_agents}
        obs_dict, global_state = self._build_obs_and_state(metrics_by_agent)
        self._last_obs = obs_dict
        self._last_global_state = global_state

        # --- Cooperative Team Reward R(s_t, a_t) ---
        per_agent_local_rewards: Dict[str, float] = {}
        total_lanes = 0
        spillback_lanes = 0
        starvation_agents = 0
        lyapunov_quad = 0.0
        max_occ = 0.0
        max_wait_all = 0.0
        total_queue_sum = 0.0

        for a in self.possible_agents:
            m = metrics_by_agent[a]
            q_sum = float(m["raw_queues"].sum())
            total_queue_sum += q_sum
            lyapunov_quad += 0.5 * float(np.sum(m["raw_queues"] ** 2))

            wait_delta = m["total_wait"] - self._prev_total_wait[a]
            self._prev_total_wait[a] = m["total_wait"]

            local_r = -(
                self.queue_weight * (q_sum / self.queue_norm_cap)
                + self.wait_delta_weight * (wait_delta / self.wait_scale)
            )
            per_agent_local_rewards[a] = float(local_r)

            # Class 1 CMDP Costs: C_1 (spillback) and C_2 (starvation)
            n_l = m["num_in_lanes"]
            total_lanes += n_l
            lane_occs = m["occupancies"][:n_l]
            spillback_lanes += int(np.sum(lane_occs > self.spillback_occ_thresh))
            if n_l > 0:
                max_occ = max(max_occ, float(lane_occs.max()))

            if m["max_wait_sec"] > self.starvation_wait_thresh:
                starvation_agents += 1
            max_wait_all = max(max_wait_all, float(m["max_wait_sec"]))

        team_reward = float(np.mean(list(per_agent_local_rewards.values())))
        cost_spillback = float(spillback_lanes) / max(1, total_lanes)
        cost_starvation = float(starvation_agents) / max(1, self.num_agents)
        mean_queue_per_agent = total_queue_sum / max(1, self.num_agents)

        sim_time = float(self.sumo.simulation.getTime())
        self.telemetry.on_control_step(
            sim_time=sim_time,
            team_reward=team_reward,
            cost_spillback=cost_spillback,
            cost_starvation=cost_starvation,
            spillback_lane_count=spillback_lanes,
            starvation_agent_count=starvation_agents,
            mean_queue_per_agent=mean_queue_per_agent,
            lyapunov_quad_queue=lyapunov_quad,
            max_lane_occupancy=max_occ,
            max_red_wait_sec=max_wait_all,
        )

        # All agents receive the cooperative team reward R(s_t, a_t)
        rewards = {a: team_reward for a in self.possible_agents}
        action_masks = self.get_action_masks()

        done_any = all(terminations.values()) or all(truncations.values())
        infos: Dict[str, Any] = {}
        for a in self.possible_agents:
            infos[a] = {
                "action_mask": action_masks[a],
                "local_reward": per_agent_local_rewards[a],
                "team_reward": team_reward,
                "cost_spillback": cost_spillback,
                "cost_starvation": cost_starvation,
                "costs": np.array([cost_spillback, cost_starvation], dtype=np.float32),
                "spillback_lanes": spillback_lanes,
                "starvation_agents": starvation_agents,
                "shield_interventions": shield_interventions,
            }

        if done_any:
            self.agents = []
            ep_telemetry = self.telemetry.summarize()
            for a in self.possible_agents:
                infos[a]["episode_telemetry"] = ep_telemetry

        return obs_dict, rewards, terminations, truncations, infos

    def get_episode_telemetry(self) -> EpisodeTelemetry:
        """Return compiled EpisodeTelemetry for the current/finished episode."""
        return self.telemetry.summarize()

    def close(self) -> None:
        """Close the underlying SUMO simulation."""
        self._pz_env.close()


def make_traffic_env(
    env_cfg: Dict[str, Any],
    safety_cfg: Dict[str, Any],
    topology_name: str = "grid_2x2",
    regime_name: str = "medium",
    seed: int = 0,
    smoke_test: bool = False,
    include_neighbor_pressure: Optional[bool] = None,
    enforce_hard_shield: bool = False,
    record_traces: bool = True,
    project_root: Optional[str | Path] = None,
) -> CDecPOMDPTrafficEnv:
    """Factory that generates/loads SUMO files and returns a configured C-Dec-POMDP env."""
    net_file, route_file, topology = prepare_scenario(
        env_cfg=env_cfg,
        topology_name=topology_name,
        regime_name=regime_name,
        seed=seed,
        smoke_test=smoke_test,
        project_root=project_root,
    )
    return CDecPOMDPTrafficEnv(
        net_file=net_file,
        route_file=route_file,
        topology=topology,
        env_cfg=env_cfg,
        safety_cfg=safety_cfg,
        seed=seed,
        smoke_test=smoke_test,
        include_neighbor_pressure=include_neighbor_pressure,
        enforce_hard_shield=enforce_hard_shield,
        record_traces=record_traces,
    )
