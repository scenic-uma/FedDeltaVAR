"""
Static cluster structure shared by every node.

The clusters never change during a run: they describe which nodes are close
to each other in the network (sites of the continuum). What changes is WHO
leads each cluster, which is decided by the gossip election of
leader_election/cluster_election.py.

Two ways to define the clusters (config.yaml):

1. cluster_tree (general tree), nested lists of node names, e.g.

       cluster_tree: [[[N1, N2, N3], [N4, N5, N6]], [[N7, N8, N9], [N12], N10, N11]]

   gives C1(N1, N2, N3) C2(N4, N5, N6) C3(N7, N8, N9) C4(N12) at level 1,
   C5(C1, C2) C6(C3, C4; distant N10, N11) at level 2 and C7(C5, C6), the root
   cluster, at level 3. Clusters are numbered level by level, left to right.

   * a list that contains only node names is a level-1 cluster: its nodes
     are close to each other and elect their leader among themselves;
   * a list that contains other lists is a cluster of clusters: the leaders
     of its sub-lists elect its leader. A sub-list may hold a single node
     ([N12]): a one-node cluster, that node is its leader without messages;
   * a bare node name inside a cluster of clusters (N10, N11 above) is a
     DISTANT node: it is far from every other node, forms no cluster and
     never runs for leader; it only sends its contribution to the leader of
     the cluster it is attached to (the nearest one).

2. branching_factors (balanced tree): at each level the clusters of the level
   below are grouped in consecutive blocks of at most branching_factors[l]
   members; no distant nodes.

Levels are numbered from 1: a level-1 cluster holds physical nodes, and a
cluster of clusters is one level above its highest child cluster. The top
cluster's leader is the root of the round.

A single cluster (single_cluster: true) is the tree of depth 1: one level-1
cluster that contains every node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Cluster:
    level: int                       # 1, 2, ...
    index: int                       # 0-based position within its level
    items: list                      # node names (level 1) or child cluster ids (level > 1)
    contributors: list = field(default_factory=list)   # distant nodes attached to this cluster
    nodes: list = field(default_factory=list)          # every physical node below this cluster
    parent: str | None = None        # id of the parent cluster (None for the top cluster)
    id: str = ""                     # C1, C2, ... numbered level by level, left to right


def cluster_id(number: int) -> str:
    return f"C{number}"


def _idx(name: str) -> int:
    return int(str(name)[1:])


class ClusterStructure:
    def __init__(self, n_nodes: int, branching_factors: list | None, single_cluster: bool,
                 cluster_tree: list | None = None):
        self.n_nodes = int(n_nodes)
        self.single_cluster = bool(single_cluster)
        self.branching_factors = list(branching_factors or [])
        self.cluster_tree = cluster_tree
        self.nodes = [f"N{i}" for i in range(1, self.n_nodes + 1)]
        self.clusters: dict[str, Cluster] = {}
        self.levels: list[list[str]] = []          # levels[l-1] = cluster ids at level l
        if self.single_cluster:
            self.top = self._build_tree(list(self.nodes))
        elif cluster_tree:
            self._check_tree(cluster_tree)
            self.top = self._build_tree(cluster_tree)
        elif self.branching_factors:
            self.top = self._build_tree(self._tree_from_branching())
        else:
            self.top = self._build_tree(list(self.nodes))
        self.depth = len(self.levels)
        # chain[node] = [first cluster of the node, its parent, ..., top cluster]
        #   candidate nodes: their level-1 cluster first
        #   distant nodes:   the cluster they are attached to first
        self.chain: dict[str, list[str]] = {n: [] for n in self.nodes}
        self.distant: set[str] = set()
        for cid, c in self.clusters.items():
            for n in (c.items if c.level == 1 else []) + c.contributors:
                if c.contributors and n in c.contributors:
                    self.distant.add(n)
                p = cid
                while p is not None:
                    self.chain[n].append(p)
                    p = self.clusters[p].parent

    # ------------------------------------------------------------- building
    def _check_tree(self, tree) -> None:
        seen: list[str] = []

        def walk(t):
            if isinstance(t, (list, tuple)):
                if not t:
                    raise ValueError("cluster_tree: empty cluster")
                for x in t:
                    walk(x)
            else:
                seen.append(str(t).upper())

        if not isinstance(tree, (list, tuple)):
            raise ValueError("cluster_tree must be a list")
        walk(tree)
        dup = sorted({n for n in seen if seen.count(n) > 1}, key=_idx)
        missing = sorted(set(self.nodes) - set(seen), key=_idx)
        extra = sorted(set(seen) - set(self.nodes), key=lambda n: (len(n), n))
        if dup or missing or extra:
            raise ValueError(f"cluster_tree must contain each of N1..N{self.n_nodes} exactly once "
                             f"(repeated: {dup}, missing: {missing}, unknown: {extra})")

    def _tree_from_branching(self) -> list:
        """
        Builds the balanced tree given by branching_factors, as nested lists.
        """
        current: list = list(self.nodes)
        for branch in self.branching_factors:
            if len(current) <= 1:
                break
            n_clusters = max(1, math.ceil(len(current) / branch))
            size = math.ceil(len(current) / n_clusters)
            current = [current[c:c + size] for c in range(0, len(current), size)]
        if len(current) != 1:
            raise ValueError(
                f"branching_factors={self.branching_factors} does not converge to a single top "
                f"cluster for n_nodes={self.n_nodes}: the last level still has {len(current)} "
                f"clusters. Add another entry to branching_factors.")
        return current[0] if isinstance(current[0], list) else current

    def _build_tree(self, tree) -> str:
        """Creates the clusters of `tree` (nested lists) bottom-up; returns the id of the top one."""
        pending: list[Cluster] = []

        def build(t) -> Cluster:
            subs = [x for x in t if isinstance(x, (list, tuple))]
            names = [str(x).upper() for x in t if not isinstance(x, (list, tuple))]
            if not subs:
                c = Cluster(level=1, index=-1, items=sorted(names, key=_idx), nodes=sorted(names, key=_idx))
            else:
                kids = [build(s) for s in subs]
                c = Cluster(level=1 + max(k.level for k in kids), index=-1, items=kids,
                            contributors=sorted(names, key=_idx))
                c.nodes = sorted([n for k in kids for n in k.nodes] + c.contributors, key=_idx)
            pending.append(c)
            return c

        top = build(tree)
        # number the clusters level by level, in order of appearance (left to right)
        depth = max(c.level for c in pending)
        self.levels = [[] for _ in range(depth)]
        number = 0
        for lvl in range(1, depth + 1):
            for c in pending:
                if c.level == lvl:
                    number += 1
                    c.index = len(self.levels[lvl - 1])
                    c.id = cluster_id(number)
                    self.levels[lvl - 1].append(c.id)
        for c in pending:
            if c.level > 1:
                for k in c.items:
                    k.parent = c.id
                c.items = [k.id for k in c.items]
            self.clusters[c.id] = c
        return top.id

    # --------------------------------------------------------------- lookup
    def cluster(self, cid: str) -> Cluster:
        return self.clusters[cid]

    def first_cluster(self, node: str) -> str:
        """Level-1 cluster of a candidate node; cluster a distant node is attached to."""
        return self.chain[node][0]

    def is_distant(self, node: str) -> bool:
        return node in self.distant

    def candidates_of(self, cid: str) -> list[str]:
        """Physical nodes that can run for leader of `cid` (distant nodes never do)."""
        return [n for n in self.clusters[cid].nodes if n not in self.distant]

    def siblings(self, cid: str) -> list[str]:
        """The other child clusters of this cluster's parent."""
        p = self.clusters[cid].parent
        if p is None:
            return []
        return [c for c in self.clusters[p].items if c != cid]

    def lowest_common(self, a: str, b: str) -> str | None:
        """Lowest cluster that contains both physical nodes."""
        cb = set(self.chain[b])
        for cid in self.chain[a]:
            if cid in cb:
                return cid
        return None

    def label(self, cid: str) -> str:
        """Human-readable description used in the logs: C1(N1, N2, N3), C5(C1, C2; distant N10)."""
        c = self.clusters[cid]
        extra = f"; distant {', '.join(c.contributors)}" if c.contributors else ""
        return f"{cid}({', '.join(c.items)}{extra})"

    def describe(self) -> str:
        """The whole structure, level by level (logged by every node at start-up)."""
        parts = []
        for i, ids in enumerate(self.levels, start=1):
            tag = f"level {i}" + (" (root)" if i == self.depth else "")
            parts.append(f"{tag}: " + " ".join(self.label(c) for c in ids))
        return " | ".join(parts)

    def as_nested(self, cid: str | None = None) -> list:
        """The structure back in cluster_tree form (saved with every run)."""
        c = self.clusters[cid or self.top]
        if c.level == 1:
            return list(c.items)
        return [self.as_nested(k) for k in c.items] + list(c.contributors)


def structure_from_cfg(cfg: dict, n_nodes: int, single_cluster: bool | None = None) -> ClusterStructure:
    """The structure of a run, from config.yaml (cluster_tree, else branching_factors)."""
    from settings.config import is_single_cluster
    sc = is_single_cluster(cfg) if single_cluster is None else bool(single_cluster)
    return ClusterStructure(n_nodes, cfg.get("branching_factors", []), sc, cfg.get("cluster_tree"))
