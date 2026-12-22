"""Procedural SUMO grid network and seeded traffic demand generator.

Generates deterministic 2x2 (N=4) and 4x4 (N=16) signalised road networks via
SUMO's `netgenerate` and constructs physically valid, seeded `.rou.xml` demand
files for both in-distribution (low, medium, high, asymmetric) and unseen
out-of-distribution (directional_surge, shifted_temporal, high_density_1_4x)
traffic regimes.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class NetworkTopology:
    """Parsed structural topology of a SUMO grid road network."""

    net_file: Path
    tls_ids: List[str]
    node_coords: Dict[str, Tuple[float, float]]
    neighbors: Dict[str, List[str]]
    entry_edges_ew: List[str]
    entry_edges_ns: List[str]
    exit_edges: List[str]
    valid_routes_ew: List[List[str]]
    valid_routes_ns: List[List[str]]


def _register_sumo_home(sumo_home: str | Path) -> str:
    """Set SUMO_HOME and prepend SUMO bin/ to PATH so TraCI and netgenerate resolve."""
    home_str = str(Path(sumo_home).resolve())
    os.environ["SUMO_HOME"] = home_str
    bin_dir = str(Path(home_str) / "bin")
    if Path(bin_dir).exists():
        curr_path = os.environ.get("PATH", "")
        if bin_dir not in curr_path.split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{curr_path}"
    return home_str


def ensure_sumo_home() -> str:
    """Ensure `SUMO_HOME` is configured, auto-detecting local venv framework or system SUMO.

    Returns:
        Path to `SUMO_HOME`.

    Raises:
        RuntimeError: If neither `SUMO_HOME` nor `eclipse-sumo` / `sumo` binary is found.
    """
    if "SUMO_HOME" in os.environ and Path(os.environ["SUMO_HOME"]).exists():
        return _register_sumo_home(os.environ["SUMO_HOME"])

    try:
        import sumo  # type: ignore

        sumo_home = getattr(sumo, "SUMO_HOME", None)
        if sumo_home and Path(sumo_home).exists():
            return _register_sumo_home(sumo_home)
    except ImportError:
        pass

    # Check venv-local and system EclipseSUMO.framework + Homebrew / Linux paths
    venv_fw = Path(sys.prefix) / "EclipseSUMO.framework" / "Versions" / "Current" / "EclipseSUMO"
    for candidate in (
        venv_fw,
        Path("/Library/Frameworks/EclipseSUMO.framework/Versions/Current/EclipseSUMO"),
        Path("/Applications/SUMO.app/Contents/Resources/sumo"),
        Path("/opt/homebrew/share/sumo"),
        Path("/usr/local/share/sumo"),
        Path("/usr/share/sumo"),
    ):
        if candidate.exists():
            return _register_sumo_home(candidate)

    sumo_bin = shutil.which("sumo")
    if sumo_bin:
        share_dir = Path(sumo_bin).resolve().parent.parent / "share" / "sumo"
        if share_dir.exists():
            return _register_sumo_home(share_dir)

    raise RuntimeError(
        "SUMO installation not found. Install via official macOS .pkg, "
        "`pip install eclipse-sumo`, or `brew tap dlr-ts/sumo && brew install sumo`, "
        "and set SUMO_HOME."
    )


def _find_netgenerate() -> str:
    """Locate the SUMO `netgenerate` executable."""
    exe = shutil.which("netgenerate")
    if exe:
        return exe
    sumo_home = ensure_sumo_home()
    candidate = Path(sumo_home) / "bin" / "netgenerate"
    if candidate.exists():
        return str(candidate)
    # eclipse-sumo pip package puts binaries in sumo.SUMO_HOME/bin or sys.prefix/bin
    raise FileNotFoundError(
        f"Could not find `netgenerate` on PATH or in {sumo_home}/bin."
    )


def generate_grid_network(
    rows: int,
    cols: int,
    output_dir: str | Path,
    link_length_m: float = 200.0,
    lanes_per_direction: int = 2,
    max_speed: float = 13.89,
    overwrite: bool = False,
) -> Path:
    """Generate a deterministic SUMO signalised grid network (.net.xml).

    Args:
        rows: Number of intersection rows (e.g., 2 or 4).
        cols: Number of intersection columns (e.g., 2 or 4).
        output_dir: Directory where `<rows>x<cols>.net.xml` is written.
        link_length_m: Length of each road segment in metres.
        lanes_per_direction: Number of lanes per directional edge.
        max_speed: Speed limit in m/s (default 13.89 m/s = 50 km/h).
        overwrite: Regenerate network even if it already exists.

    Returns:
        Path to the generated `.net.xml` file.
    """
    ensure_sumo_home()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_file = out_dir / f"grid_{rows}x{cols}.net.xml"

    if net_file.exists() and not overwrite:
        return net_file

    netgenerate = _find_netgenerate()
    cmd = [
        netgenerate,
        "--grid",
        f"--grid.x-number={cols}",
        f"--grid.y-number={rows}",
        f"--grid.x-length={link_length_m}",
        f"--grid.y-length={link_length_m}",
        f"--grid.attach-length={link_length_m}",
        f"--default.lanenumber={lanes_per_direction}",
        f"--default.speed={max_speed}",
        "--tls.guess=true",
        "--tls.default-type=static",
        "--no-turnarounds=true",
        "--junctions.corner-detail=5",
        f"--output-file={net_file}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"netgenerate failed (code {result.returncode}):\n{result.stderr}"
        )
    return net_file


def parse_network_topology(net_file: str | Path) -> NetworkTopology:
    """Parse a SUMO `.net.xml` to extract TLS nodes, 1-hop neighbours, and valid routes."""
    net_path = Path(net_file)
    tree = ET.parse(net_path)
    root = tree.getroot()

    tls_ids: List[str] = []
    node_coords: Dict[str, Tuple[float, float]] = {}
    for junc in root.findall("junction"):
        jid = junc.attrib["id"]
        jtype = junc.attrib.get("type", "")
        if jtype == "internal":
            continue
        node_coords[jid] = (float(junc.attrib["x"]), float(junc.attrib["y"]))
        if jtype == "traffic_light":
            tls_ids.append(jid)
    tls_ids.sort()
    tls_set = set(tls_ids)

    # Parse non-internal edges and adjacency
    edge_endpoints: Dict[str, Tuple[str, str]] = {}
    neighbors_sets: Dict[str, set[str]] = {tid: set() for tid in tls_ids}
    entry_edges_ew: List[str] = []
    entry_edges_ns: List[str] = []
    exit_edges: List[str] = []

    for edge in root.findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        eid = edge.attrib["id"]
        u = edge.attrib["from"]
        v = edge.attrib["to"]
        edge_endpoints[eid] = (u, v)

        if u in tls_set and v in tls_set:
            neighbors_sets[u].add(v)
            neighbors_sets[v].add(u)
        elif u not in tls_set and v in tls_set:
            # Boundary entry edge: classify orientation via geometry
            ux, uy = node_coords[u]
            vx, vy = node_coords[v]
            if abs(vx - ux) >= abs(vy - uy):
                entry_edges_ew.append(eid)
            else:
                entry_edges_ns.append(eid)
        elif u in tls_set and v not in tls_set:
            exit_edges.append(eid)

    entry_edges_ew.sort()
    entry_edges_ns.sort()
    exit_edges.sort()
    exit_set = set(exit_edges)

    # Parse edge-to-edge legal turning connections
    edge_adj: Dict[str, List[str]] = {eid: [] for eid in edge_endpoints}
    for conn in root.findall("connection"):
        from_e = conn.attrib.get("from", "")
        to_e = conn.attrib.get("to", "")
        if from_e in edge_adj and to_e in edge_endpoints and to_e not in edge_adj[from_e]:
            edge_adj[from_e].append(to_e)

    def _find_routes_from_entries(entries: List[str]) -> List[List[str]]:
        routes: List[List[str]] = []
        for start in entries:
            # BFS up to shortest path to each reachable exit edge (avoiding cycles)
            queue: deque[List[str]] = deque([[start]])
            visited_exits: set[str] = set()
            while queue:
                path = queue.popleft()
                curr = path[-1]
                if curr in exit_set:
                    if curr not in visited_exits:
                        visited_exits.add(curr)
                        routes.append(path)
                    continue
                # Limit route length to prevent meandering loops
                if len(path) > len(tls_ids) + 4:
                    continue
                for nxt in edge_adj.get(curr, []):
                    if nxt not in path:
                        queue.append(path + [nxt])
        return routes

    valid_routes_ew = _find_routes_from_entries(entry_edges_ew)
    valid_routes_ns = _find_routes_from_entries(entry_edges_ns)
    neighbors = {tid: sorted(neighbors_sets[tid]) for tid in tls_ids}

    return NetworkTopology(
        net_file=net_path,
        tls_ids=tls_ids,
        node_coords=node_coords,
        neighbors=neighbors,
        entry_edges_ew=entry_edges_ew,
        entry_edges_ns=entry_edges_ns,
        exit_edges=exit_edges,
        valid_routes_ew=valid_routes_ew,
        valid_routes_ns=valid_routes_ns,
    )


def _arrival_rate_multiplier(
    t_frac: float,
    direction: str,
    regime_cfg: Dict[str, Any],
) -> float:
    """Compute time-varying arrival rate multiplier at normalised time t_frac in [0, 1]."""
    profile = regime_cfg.get("profile", "uniform")
    base_dir_mult = (
        float(regime_cfg.get("ew_multiplier", 1.0))
        if direction == "EW"
        else float(regime_cfg.get("ns_multiplier", 1.0))
    )

    if profile == "uniform":
        return base_dir_mult
    if profile == "peak_wave":
        # Smooth unimodal rush-hour bell centred at t_frac = 0.5
        wave = 0.65 + 0.70 * math.sin(math.pi * t_frac) ** 2
        return base_dir_mult * wave
    if profile == "directional_surge":
        w_start, w_end = regime_cfg.get("surge_window", [0.30, 0.70])
        surge_dir = regime_cfg.get("surge_direction", "EW")
        surge_mult = float(regime_cfg.get("surge_multiplier", 2.2))
        if direction == surge_dir and w_start <= t_frac <= w_end:
            return base_dir_mult * surge_mult
        return base_dir_mult
    if profile == "shifted_bimodal":
        # Phase-inverted bimodal peaks for EW vs NS
        phase = 0.0 if direction == "EW" else 0.5 * math.pi
        wave = 0.55 + 0.90 * (math.sin(2.0 * math.pi * t_frac + phase) ** 2)
        return base_dir_mult * wave
    return base_dir_mult


def generate_demand_routes(
    topology: NetworkTopology,
    regime_name: str,
    regime_cfg: Dict[str, Any],
    driver_cfg: Dict[str, Any],
    episode_seconds: int,
    seed: int,
    output_dir: str | Path,
    overwrite: bool = False,
) -> Path:
    """Generate a deterministic seeded `.rou.xml` file for a traffic demand regime.

    Uses a discrete-time inhomogeneous Poisson arrival process per boundary entry
    edge, sampling straight/turning routes biased toward arterial through-traffic
    (70% straightest routes, 30% turning routes).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    route_file = out_dir / f"routes_{regime_name}_{episode_seconds}s_seed{seed}.rou.xml"

    if route_file.exists() and not overwrite:
        return route_file

    rng = np.random.default_rng(seed)
    base_vph = float(regime_cfg["base_vph_per_entry"])

    # Group valid routes by their starting entry edge
    ew_by_entry: Dict[str, List[List[str]]] = {}
    for r in topology.valid_routes_ew:
        ew_by_entry.setdefault(r[0], []).append(r)
    ns_by_entry: Dict[str, List[List[str]]] = {}
    for r in topology.valid_routes_ns:
        ns_by_entry.setdefault(r[0], []).append(r)

    def _route_probs(routes: List[List[str]]) -> np.ndarray:
        # Prefer shorter (through-arterial) routes slightly over long multi-turn routes
        lengths = np.array([len(r) for r in routes], dtype=np.float64)
        weights = np.exp(-0.5 * (lengths - lengths.min()))
        return weights / weights.sum()

    ew_probs = {e: _route_probs(rs) for e, rs in ew_by_entry.items()}
    ns_probs = {e: _route_probs(rs) for e, rs in ns_by_entry.items()}

    # Collect vehicle departures: (depart_time, veh_id, route_edges)
    vehicles: List[Tuple[float, str, List[str]]] = []
    veh_counter = 0

    for t in range(episode_seconds):
        t_frac = t / max(1, episode_seconds - 1)
        for direction, entry_map, prob_map in (
            ("EW", ew_by_entry, ew_probs),
            ("NS", ns_by_entry, ns_probs),
        ):
            mult = _arrival_rate_multiplier(t_frac, direction, regime_cfg)
            lam_per_sec = (base_vph * mult) / 3600.0
            for entry_edge, routes in entry_map.items():
                n_arrivals = int(rng.poisson(lam_per_sec))
                for _ in range(n_arrivals):
                    route_idx = int(rng.choice(len(routes), p=prob_map[entry_edge]))
                    depart_t = float(t) + float(rng.uniform(0.0, 0.99))
                    vehicles.append((depart_t, f"veh_{veh_counter}", routes[route_idx]))
                    veh_counter += 1

    vehicles.sort(key=lambda item: item[0])

    # Write SUMO XML
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">',
        (
            f'    <vType id="car" carFollowModel="{driver_cfg.get("car_follow_model", "Krauss")}" '
            f'accel="{driver_cfg.get("accel", 2.6)}" '
            f'decel="{driver_cfg.get("decel", 4.5)}" '
            f'emergencyDecel="{driver_cfg.get("emergency_decel", 9.0)}" '
            f'sigma="{driver_cfg.get("sigma", 0.5)}" '
            f'tau="{driver_cfg.get("tau", 1.0)}" '
            f'length="{driver_cfg.get("length", 5.0)}" '
            f'minGap="{driver_cfg.get("min_gap", 2.5)}" '
            f'maxSpeed="{driver_cfg.get("max_speed", 13.89)}"/>'
        ),
    ]
    for depart_t, vid, route_edges in vehicles:
        edge_str = " ".join(route_edges)
        lines.append(
            f'    <vehicle id="{vid}" type="car" depart="{depart_t:.2f}" '
            f'departLane="best" departSpeed="max">'
        )
        lines.append(f'        <route edges="{edge_str}"/>')
        lines.append("    </vehicle>")
    lines.append("</routes>\n")

    route_file.write_text("\n".join(lines), encoding="utf-8")
    return route_file


def prepare_scenario(
    env_cfg: Dict[str, Any],
    topology_name: str = "grid_2x2",
    regime_name: str = "medium",
    seed: int = 0,
    smoke_test: bool = False,
    project_root: Optional[str | Path] = None,
    overwrite: bool = False,
) -> Tuple[Path, Path, NetworkTopology]:
    """Generate (or reuse cached) SUMO `.net.xml` and `.rou.xml` for a scenario."""
    root = Path(project_root) if project_root else Path.cwd()
    topo_cfg = env_cfg["topologies"][topology_name]
    net_dir = root / topo_cfg["net_dir"]

    net_file = generate_grid_network(
        rows=int(topo_cfg["rows"]),
        cols=int(topo_cfg["cols"]),
        output_dir=net_dir,
        link_length_m=float(topo_cfg["link_length_m"]),
        lanes_per_direction=int(topo_cfg["lanes_per_direction"]),
        max_speed=float(env_cfg["driver_model"]["max_speed"]),
        overwrite=overwrite,
    )
    topology = parse_network_topology(net_file)

    # Look up regime in either in-distribution or OOD sections
    if regime_name in env_cfg["demand_regimes"]:
        regime_cfg = env_cfg["demand_regimes"][regime_name]
    elif regime_name in env_cfg["ood_regimes"]:
        regime_cfg = env_cfg["ood_regimes"][regime_name]
    else:
        raise KeyError(f"Unknown traffic regime: '{regime_name}'")

    sim_cfg = env_cfg["simulation"]
    episode_seconds = (
        int(sim_cfg["smoke_episode_seconds"])
        if smoke_test
        else int(sim_cfg["episode_seconds"])
    )
    route_file = generate_demand_routes(
        topology=topology,
        regime_name=regime_name,
        regime_cfg=regime_cfg,
        driver_cfg=env_cfg["driver_model"],
        episode_seconds=episode_seconds,
        seed=seed,
        output_dir=net_dir / "routes",
        overwrite=overwrite,
    )
    return net_file, route_file, topology
