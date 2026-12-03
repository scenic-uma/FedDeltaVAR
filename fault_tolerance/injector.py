"""
Deterministic fault injection driven by a scenario YAML file
(FEDDELTA_FAULT_SCENARIO=path/to/scenario.yaml).

Supported fault types
---------------------
crash          the node calls os._exit(137) when it reaches a hook point.
               Optional `restart_after: <seconds>` asks the orchestrator to
               relaunch it (crash-recovery); otherwise it is crash-stop.
freeze         the node blocks its whole event loop for `duration` seconds
               (like SIGSTOP/SIGCONT): it is alive but silent, which is what
               produces false-positive failure suspicions.
isolate        the node cannot send or receive anything during `rounds: [a, b]`
               (transient disconnection, the process keeps running).
partition      the nodes are split into `groups`; messages between different
               groups are dropped during `rounds: [a, b]` or, with `duration`,
               for `duration` seconds from the moment the node reaches round `a`.
random_crash   every round from `from_round` on, each node of the selected
               population crashes at `point` with probability `rate`
               (deterministic in the run seed). Supports `restart_after`.
random_isolate same, but the node is isolated for `duration` seconds (or, without
               `duration`, for `duration_rounds` rounds of its own round counter).
message_loss   each message (optionally only of some `types`) is silently
               dropped with probability `prob`.

Target selectors (crash / freeze)
---------------------------------
node: N4             a specific node
role: root           root of the tree of the round
role: leader         any node with children (the root included)
role: intermediate   node with children that is not the root
role: leaf           node without children
level: 1             with role intermediate: only leaders whose top level is 1

Hook points
-----------
round_start, after_local_train, after_aggregation (leader/aggregator waited
for contributions), after_commit (global state updated, nothing broadcast
yet), after_partial_broadcast (new state sent to the first child only),
during_election (after the first gossip round of a cluster; with role root, when
the winner of the top cluster has decided it won but has not announced itself yet).

`round` selects the federated round, `alg` the algorithm (default: the first
enabled one, so the fault fires once per round). A role-based fault fires on
a single node (a lock file decides which), once, unless `repeat: true`.
`after: <index>` makes a fault wait until fault number <index> (0-based, in
the order of the list) has fired: used for cascading failures.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import yaml


def load_scenario(path: str | None) -> dict:
    if not path:
        return {"name": "no_faults", "faults": []}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fault scenario not found: {p}")
    with open(p) as f:
        sc = yaml.safe_load(f) or {}
    sc.setdefault("name", p.stem)
    sc.setdefault("faults", [])
    return sc


def _u01(*parts) -> float:
    """
    Deterministic uniform number in [0, 1) from arbitrary parts.
    """
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)

class FaultInjector:
    def __init__(self, node, scenario: dict, ft_dir: Path, run_seed: int, n_nodes: int):
        self.node = node
        self.scenario = scenario
        self.faults = scenario.get("faults", [])
        self.ft_dir = ft_dir
        self.run_seed = run_seed
        self.n_nodes = n_nodes
        self.fired_dir = ft_dir / "faults_fired"
        self.crash_dir = ft_dir / "crash_markers"
        if self.faults:
            self.fired_dir.mkdir(parents=True, exist_ok=True)
            self.crash_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(f"{run_seed}-{node.name}-msgloss")
        self.restarted = os.environ.get("FEDDELTA_RESTART") == "1"
        self.restart_count = int(os.environ.get("FEDDELTA_RESTART_COUNT", "0"))

    @property
    def enabled(self) -> bool:
        return bool(self.faults)

    # ----------------------------------------------------------- target match
    def _role_matches(self, fault: dict) -> bool:
        n = self.node
        if "node" in fault:
            return n.name == fault["node"]
        role = fault.get("role")
        if role is None:
            return False
        has_children = bool(n.children)
        if role == "root":
            # during an election nobody is root yet: the target is the node that has just
            # won the top cluster and is about to announce itself
            return bool(n.is_root) or bool(getattr(n, "ce_about_to_be_root", False))
        if role == "leader":
            return has_children
        if role == "intermediate":
            ok = has_children and not n.is_root
            if ok and "level" in fault:
                ok = int(n.leader_level) == int(fault["level"])
            return ok
        if role == "leaf":
            return not has_children
        
        return False

    def _claim(self, idx: int, fault: dict) -> bool:
        """Role-based faults fire on one node only, once (atomic lock file)."""
        if fault.get("repeat"):
            return True
        lock = self.fired_dir / f"fault_{idx}"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, self.node.name.encode())
            os.close(fd)
            return True
        except FileExistsError:
            return False

    def _alg_matches(self, fault: dict, alg_name: str | None) -> bool:
        want = fault.get("alg")
        if want in (None, "first"):
            first = next(iter(self.node.algs)) if self.node.algs else None
            return alg_name is None or alg_name == first
        if want == "any":
            return True
        return alg_name == want

    # ------------------------------------------------------------------- hooks
    def hook(self, point: str, round_id: int | None, alg_name: str | None = None) -> None:
        """
        Called by the protocol at well-defined points. May crash or freeze.
        """
        if not self.faults or round_id is None:
            return
        for idx, f in enumerate(self.faults):
            ftype = f.get("type")
            if ftype in ("crash", "freeze"):
                if f.get("point", "round_start") != point:
                    continue
                if int(f.get("round", -1)) != int(round_id):
                    continue
                if not self._alg_matches(f, alg_name) or not self._role_matches(f):
                    continue
                if self.restarted and not f.get("repeat"):
                    # a relaunched node must not crash again on the same scheduled fault
                    continue
                if f.get("after") is not None and not (self.fired_dir / f"fault_{int(f['after'])}").exists():
                    # cascading faults: only after another fault has already fired
                    continue
                if not self._claim(idx, f):
                    continue
                if ftype == "crash":
                    self._crash(f, point, round_id, alg_name, idx)
                else:
                    self._freeze(f, point, round_id, alg_name, idx)
            elif ftype == "random_crash" and point == f.get("point", "round_start"):
                if self._random_hit(f, round_id, alg_name, "crash"):
                    self._crash(f, point, round_id, alg_name, idx)

    def _population(self, f: dict) -> bool:
        pop = f.get("nodes", "leaves")
        n = self.node
        if isinstance(pop, list):
            return n.name in pop
        if pop == "all":
            return True
        if pop == "non_root":
            return not n.is_root
        if pop == "leaves":
            return not n.children
        return False

    def _random_hit(self, f: dict, round_id: int, alg_name: str | None, kind: str) -> bool:
        if not self._alg_matches(f, alg_name) or not self._population(f):
            return False
        if round_id < int(f.get("from_round", 1)):
            return False
        if f.get("to_round") is not None and round_id > int(f["to_round"]):
            return False
        u = _u01(self.run_seed, self.node.name, round_id, kind, self.restart_count)
        return u < float(f.get("rate", 0.0))

    def _crash(self, f, point, round_id, alg_name, idx) -> None:
        restart_after = f.get("restart_after")
        self.node.ft_log("crash", round_id=round_id, alg=alg_name, point=point,
                         fault=idx, restart_after=restart_after,
                         role="Root" if getattr(self.node, "ce_about_to_be_root", False) else self.node.current_role())
        self.node.ft_persist()
        marker = {"node": self.node.name, "t": time.time(), "restart_after": restart_after,
                  "restart_count": self.restart_count}
        with open(self.crash_dir / f"{self.node.name}_{self.restart_count}.json", "w") as fh:
            json.dump(marker, fh)
        os._exit(137)

    def _freeze(self, f, point, round_id, alg_name, idx) -> None:
        duration = float(f.get("duration", 10.0))
        self.node.ft_log("freeze_start", round_id=round_id, alg=alg_name, point=point,
                         fault=idx, duration=duration)
        time.sleep(duration)  # blocks the event loop on purpose: alive but silent
        self.node.ft_log("freeze_end", round_id=round_id, alg=alg_name, fault=idx)

    # ---------------------------------------------------------------- network
    def _in_rounds(self, f: dict, round_id: int) -> bool:
        a, b = f.get("rounds", [0, -1])
        return int(a) <= round_id <= int(b)

    def _partition_active(self, idx: int, f: dict, round_id: int) -> bool:
        """
        Without `duration`: active while this process works on a round in `rounds: [a, b]`.
        With `duration` (seconds): one partition window shared by all the processes of the run.
        The first process that reaches round `a` writes the start time to a file in the shared
        crash directory; every process then drops the messages between groups for `duration`
        seconds from that instant. A per-process window would be asymmetric (the minority side
        may never reach round `a`) and would never close for a side that cannot commit.
        """
        if f.get("duration") is None:
            return self._in_rounds(f, round_id)
        if not hasattr(self, "_partition_start"):
            self._partition_start = {}
        t0 = self._partition_start.get(idx)
        if t0 is None:
            marker = self.crash_dir / f"partition_{idx}.start"
            a = int(f.get("rounds", [0, -1])[0])
            if not marker.exists() and round_id >= a:
                try:
                    with open(marker, "x") as fh:      # exclusive: only the first process writes
                        fh.write(repr(time.time()))
                except FileExistsError:
                    pass
            if not marker.exists():
                return False
            try:
                t0 = float(marker.read_text().strip())
            except (OSError, ValueError):
                return False                           # being written right now
            self._partition_start[idx] = t0
            self.node.ft_log("partition_start", round_id=round_id, fault=idx,
                             duration=float(f["duration"]), started_at=t0)
        active = time.time() - t0 < float(f["duration"])
        ended = getattr(self, "_partition_end_logged", set())
        if not active and idx not in ended:
            ended.add(idx)
            self._partition_end_logged = ended
            self.node.ft_log("partition_end", round_id=round_id, fault=idx)
        return active

    def link_blocked(self, src: str, dst: str, round_id: int) -> bool:
        for idx, f in enumerate(self.faults):
            t = f.get("type")
            if t == "isolate" and self._in_rounds(f, round_id):
                if f.get("node") in (src, dst):
                    return True
            elif t == "partition" and self._partition_active(idx, f, round_id):
                groups = f.get("groups", [])
                gs = next((i for i, g in enumerate(groups) if src in g), None)
                gd = next((i for i, g in enumerate(groups) if dst in g), None)
                if gs is not None and gd is not None and gs != gd:
                    return True
            elif t == "random_isolate":
                for victim in (src, dst):
                    if self._isolated_random(f, victim, round_id):
                        return True
        return False

    def _isolated_random(self, f: dict, victim: str, round_id: int) -> bool:
        if round_id < int(f.get("from_round", 1)):
            return False
        pop = f.get("nodes", "all")
        if isinstance(pop, list) and victim not in pop:
            return False
        if pop == "non_root" and victim == "N1":
            return False
        if f.get("duration") is not None:
            # Episode drawn in the round this process is working on; it lasts `duration`
            # seconds of wall-clock time from the moment this process first applies it. Without
            # this bound, an isolation "of one round" never ends if that round cannot be
            # committed (the victim keeps the same round while it cannot communicate).
            if not hasattr(self, "_isolation_start"):
                self._isolation_start = {}
            if _u01(self.run_seed, victim, round_id, "isolate") < float(f.get("rate", 0.0)):
                self._isolation_start.setdefault((victim, round_id), time.time())
            starts = self._isolation_start
            now = time.time()
            return any(v == victim and now - t0 < float(f["duration"]) for (v, _), t0 in starts.items())
        dur = int(f.get("duration_rounds", 1))
        # isolated in round r if an isolation episode started in (r-dur, r]
        for start in range(max(1, round_id - dur + 1), round_id + 1):
            if start >= int(f.get("from_round", 1)) and \
               _u01(self.run_seed, victim, start, "isolate") < float(f.get("rate", 0.0)):
                return True
        return False

    def drop_message(self, msg_type: str) -> bool:
        for f in self.faults:
            if f.get("type") != "message_loss":
                continue
            types = f.get("types")
            if types and msg_type not in types:
                continue
            if self.rng.random() < float(f.get("prob", 0.0)):
                return True
        return False
