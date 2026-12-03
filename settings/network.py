"""
Simulated network: node positions (km), distances and link latencies.

Positions
---------
* node_positions_km in config.yaml ({N1: [x, y], ...}) gives them explicitly;
* every node not listed there gets a generated position that follows the
  cluster structure, so that nodes of the same cluster are close and
  distant nodes are far from everyone:
    - the members of a level-1 cluster lie within intra_cluster_spread km
      of each other,
    - the child clusters of a cluster are placed around it; the radius grows
      geometrically with the level, from 2 * intra_cluster_spread (level 2) up
      to cluster_spread / 2 (top cluster),
    - a distant node is placed distant_node_km away from the centre of the
      cluster it is attached to.
  The generation is deterministic (run seed), so every node computes the
  same positions.

Positions always follow the multi-cluster structure (cluster_tree or
branching_factors), also when single_cluster is true, so that both
topologies are compared over the same physical network.

Latency
-------
One-way latency of a message from a to b (simulate_network_latency: true):

    base_latency_ms + latency_per_unit * distance_km(a, b)    [ms]
    + 8 * size_bytes / bandwidth_bps                           [s, if bandwidth_bps is set]

The fault-tolerance timers add the round-trip latency of the link they
wait on (fault_tolerance/node_mixin.py), so that a distant node is never
suspected only because it is far away.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _euclid(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def generate_positions(structure, seed: int = 42, cluster_spread: float = 100.0,
                       intra_cluster_spread: float = 5.0, distant_node_km: float | None = None,
                       explicit: dict | None = None) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(int(seed))
    depth = structure.depth
    intra = max(float(intra_cluster_spread), 1e-6)
    top_r = max(float(cluster_spread) / 2.0, intra)
    far = float(distant_node_km) if distant_node_km is not None else 0.4 * float(cluster_spread)

    def radius(level: int) -> float:
        # radius at which the child clusters of a level-`level` cluster are placed
        if depth <= 2:
            return top_r
        t = (level - 2) / (depth - 2)
        lo = min(2.0 * intra, top_r)
        return lo * (top_r / lo) ** t

    pos: dict[str, tuple[float, float]] = {}

    def place(cid: str, cx: float, cy: float) -> None:
        c = structure.cluster(cid)
        if c.level == 1:
            for n in c.items:
                r = intra / 2.0 * math.sqrt(rng.uniform(0, 1))
                a = rng.uniform(0, 2 * math.pi)
                pos[n] = (cx + r * math.cos(a), cy + r * math.sin(a))
            return
        k = len(c.items)
        rot = rng.uniform(0, 2 * math.pi)
        r = radius(c.level) if k > 1 else 0.0
        for i, child in enumerate(c.items):
            a = rot + 2 * math.pi * i / k
            place(child, cx + r * math.cos(a), cy + r * math.sin(a))
        # distant nodes: far from the cluster and spread in angle, so also far from each other
        rot_d = rng.uniform(0, 2 * math.pi)
        for i, n in enumerate(c.contributors):
            a = rot_d + 2 * math.pi * i / max(1, len(c.contributors))
            pos[n] = (cx + far * math.cos(a), cy + far * math.sin(a))

    place(structure.top, 0.0, 0.0)
    for n, p in (explicit or {}).items():
        n = str(n).upper()
        if n in pos:
            pos[n] = (float(p[0]), float(p[1]))
    return {n: (round(x, 4), round(y, 4)) for n, (x, y) in pos.items()}


def positions_from_cfg(cfg: dict, n_nodes: int, seed: int) -> dict[str, tuple[float, float]]:
    """
    Positions of a run: always laid out on the multi-cluster structure.
    """
    from leader_election.cluster_structure import structure_from_cfg
    layout = structure_from_cfg(cfg, n_nodes, single_cluster=False)
    return generate_positions(layout, seed=seed,
                              cluster_spread=cfg.get("cluster_spread", 100.0),
                              intra_cluster_spread=cfg.get("intra_cluster_spread", 5.0),
                              distant_node_km=cfg.get("distant_node_km"),
                              explicit=cfg.get("node_positions_km"))


def distance_km(positions: dict, a: str, b: str) -> float:
    if a == b or a not in positions or b not in positions:
        return 0.0
    return _euclid(positions[a], positions[b])


def distance_matrix(positions: dict):
    import pandas as pd
    names = sorted(positions, key=lambda n: int(n[1:]))
    return pd.DataFrame([[distance_km(positions, a, b) for b in names] for a in names],
                        index=names, columns=names)


def one_way_latency_s(distance: float, base_latency_ms: float, latency_per_unit: float) -> float:
    return (float(base_latency_ms) + float(distance) * float(latency_per_unit)) / 1000.0


def save_positions(positions: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({n: list(p) for n, p in positions.items()}, indent=1))
    tmp.replace(path)
