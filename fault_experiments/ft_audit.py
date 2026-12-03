"""
Offline audit of one run: data accounting (created / incorporated / lost /
duplicated observations) and exactness of the federated model against the
centralized ridge solution on exactly the data it contains.

Used by analyze_faults.py; can also be run on a single run folder:

    python fault_experiments/ft_audit.py <run_dir>
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


CLOCK_STEP_MIN = 0.05   # s: a backward jump larger than this in one node's log is a clock step


def correct_clock_steps(frames: list[pd.DataFrame]) -> tuple[list[pd.DataFrame], list[float]]:
    """
    Every node writes its events in order, stamped with the wall clock (time.time()). If the
    host's clock is stepped back during a run (e.g. by NTP), the events written after the step
    get earlier timestamps than events written before it, and sorting by time puts them out
    of order. All nodes share the host clock, so the step happens at the same instant for all
    of them: it is detected as a backward jump in the per-node logs, its size is the largest
    jump seen around that instant (the node that logged closest to it), and every event
    written after the step is moved forward by that amount, restoring the real order.
    """
    jumps = []   # (t_before, t_after, drop) per node and step
    for f in frames:
        t = f["t"].to_numpy()
        for k in range(1, len(t)):
            if t[k] < t[k - 1] - CLOCK_STEP_MIN:
                jumps.append((t[k - 1], t[k], t[k - 1] - t[k]))
    if not jumps:
        return frames, []
    # group the jumps of the different nodes into steps (same instant, within 1 s)
    jumps.sort(key=lambda j: j[1])
    steps = []
    for tb, ta, d in jumps:
        if steps and ta - steps[-1]["t_after"] < 1.0:
            st = steps[-1]
            st["drop"] = max(st["drop"], d)
            st["t_before"] = max(st["t_before"], tb)
        else:
            steps.append({"t_after": ta, "t_before": tb, "drop": d})
    out = []
    for f in frames:
        f = f.copy()
        t = f["t"].to_numpy(dtype=float).copy()
        shift = np.zeros(len(t))
        for st in steps:
            # first event of this node written after the step: a visible backward jump at
            # that instant or, if none, the first event stamped after the last pre-step time
            k0 = None
            for k in range(1, len(t)):
                if t[k] < t[k - 1] - CLOCK_STEP_MIN and abs(t[k] - st["t_after"]) < 1.0:
                    k0 = k
                    break
            if k0 is None:
                later = np.nonzero(t > st["t_before"])[0]
                k0 = int(later[0]) if len(later) else None
            if k0 is not None:
                shift[k0:] += st["drop"]
        f["t"] = t + shift
        out.append(f)
    return out, [st["drop"] for st in steps]


def load_events(run_dir: Path) -> pd.DataFrame:
    files = sorted((run_dir / "ft" / "events").glob("N*.csv"))
    if not files:
        return pd.DataFrame(columns=["t", "node", "event", "round", "epoch", "alg", "detail"])
    frames, steps = correct_clock_steps([pd.read_csv(f, dtype={"alg": str}) for f in files])
    df = pd.concat(frames, ignore_index=True)
    df["detail"] = df["detail"].fillna("").map(lambda s: json.loads(s) if s else {})
    df["alg"] = df["alg"].fillna("")
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    df.attrs["clock_steps"] = steps
    return df


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def load_batches(run_dir: Path, alg: str) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    d = run_dir / "ft" / "batches" / _slug(alg)
    out = {}
    if d.exists():
        for f in d.glob("*.npz"):
            node, seq = f.stem.rsplit("_", 1)
            z = np.load(f)
            out[(node, int(seq))] = (z["X"], z["y"])
    return out


def load_commits(run_dir: Path, alg: str) -> list[dict]:
    d = run_dir / "ft" / "commits" / _slug(alg)
    out = []
    if d.exists():
        for f in d.glob("*.npz"):
            z = np.load(f, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            meta["W"] = z["W"].reshape(-1)
            out.append(meta)
    return sorted(out, key=lambda m: (m["version"], m["t"]))


def ridge_reference(batches: dict, multiset: Counter, lam: float) -> np.ndarray | None:
    """
    W = (sum A + lam I)^-1 sum B over the given (node, seq) multiset, with intercept,
    exactly as FedDeltaVAR accumulates it (lambda added once).
    """
    A = B = None
    for key, count in multiset.items():
        if key not in batches or count <= 0:
            continue
        X, y = batches[key]
        Xi = np.hstack([np.ones((X.shape[0], 1)), X])
        a = Xi.T @ Xi
        b = Xi.T @ y.reshape(-1, 1)
        A = a * count if A is None else A + a * count
        B = b * count if B is None else B + b * count
    if A is None:
        return None
    return np.linalg.solve(A + lam * np.eye(A.shape[0]), B).reshape(-1)


def rel_err(w: np.ndarray, ref: np.ndarray | None) -> float:
    if ref is None:
        return float("nan")
    return float(np.linalg.norm(w - ref) / max(np.linalg.norm(ref), 1e-300))


def audit_run(run_dir: Path, lam: float = 0.01) -> dict:
    """Returns a dict of per-algorithm accounting and exactness metrics."""
    run_dir = Path(run_dir)
    ev = load_events(run_dir)
    crashes = ev[ev.event == "crash"]
    restarted_nodes = set(ev[(ev.event == "node_start") &
                             ev.detail.map(lambda d: bool(d.get("restarted")))].node)
    crash_stop_nodes = set(crashes.node) - restarted_nodes

    held = {}
    for f in (run_dir / "ft" / "held").glob("N*.json") if (run_dir / "ft" / "held").exists() else []:
        held[f.stem] = json.loads(f.read_text())["held"]

    algs = sorted(a for a in ev[ev.event == "batch_created"].alg.unique() if a)
    results = {}
    for alg in algs:
        created_ev = ev[(ev.event == "batch_created") & (ev.alg == alg)]
        created = {(r.node, int(r.detail["seq"])): int(r.detail["n_rows"]) for r in created_ev.itertuples()}
        commits = load_commits(run_dir, alg)
        batches = load_batches(run_dir, alg)

        final = commits[-1] if commits else None
        incorporated = Counter()
        if final is not None:
            for node, seqs in final["incorporated"].items():
                for s in seqs:
                    incorporated[(node, int(s))] += 1

        # still held by a live node (pending own batches = will be re-sent: in flight)
        in_flight = set()
        orphaned = set()
        for node, h in held.items():
            hh = h.get(alg, {})
            alive = node not in crash_stop_nodes
            for s in hh.get("pending", []):
                (in_flight if alive else orphaned).add((node, int(s)))
            for owner, seqs in hh.get("accumulated", {}).items():
                for s in seqs:
                    orphaned.add((owner, int(s)))  # sitting in an accumulator at the end: never committed

        dup_rows = sum(created.get(k, 0) * (c - 1) for k, c in incorporated.items() if c > 1)
        never = [k for k in created if k not in incorporated]
        lost_crash = sum(created[k] for k in never if k[0] in crash_stop_nodes)
        lost_inflight = sum(created[k] for k in never if k[0] not in crash_stop_nodes and k in in_flight)
        lost_protocol = sum(created[k] for k in never if k[0] not in crash_stop_nodes and k not in in_flight)

        # exactness: federated model vs centralized ridge on (a) exactly what it contains,
        # (b) the ideal data set = every observation delivered by a non-crashed node, counted once
        err_exact = err_ideal = float("nan")
        if final is not None:
            err_exact = rel_err(final["W"], ridge_reference(batches, incorporated, lam))
            # delivered = everything a correct protocol must contain once: data of live nodes
            # (except what is legitimately still in flight) + whatever a crashed node
            # managed to get incorporated before dying
            ideal = Counter({k: 1 for k in created
                             if k in incorporated or (k[0] not in crash_stop_nodes and k not in in_flight)})
            err_ideal = rel_err(final["W"], ridge_reference(batches, ideal, lam))

        # incorporation lag (in rounds) of every incorporated batch
        created_round = {(r.node, int(r.detail["seq"])): int(r.round) for r in created_ev.itertuples()
                         if pd.notna(r.round)}
        first_commit_round = {}
        commit_ev = ev[(ev.event == "commit") & (ev.alg == alg)].sort_values("t")
        for r in commit_ev.itertuples():
            for node, seqs in (r.detail.get("batches") or {}).items():
                for s in seqs:
                    first_commit_round.setdefault((node, int(s)), int(r.round))
        lags = [first_commit_round[k] - created_round[k] for k in first_commit_round if k in created_round]

        # live nodes cut off from the federation: none of their data reached the model in the last rounds
        final_round = int(final["round"]) if final else 0
        last_inc = {}
        for (node, seq) in incorporated:
            r_c = created_round.get((node, seq))
            if r_c is not None:
                last_inc[node] = max(last_inc.get(node, 0), r_c)
        all_nodes = set(ev[ev.event == "node_start"].node)
        cut_off = sorted(n for n in all_nodes - crash_stop_nodes
                         if final_round >= 3 and last_inc.get(n, 0) < final_round - 1)

        results[alg] = {
            "nodes_cut_off": len(cut_off),
            "nodes_cut_off_list": cut_off,
            "batches_created": len(created),
            "obs_created": int(sum(created.values())),
            "obs_incorporated_unique": int(sum(created.get(k, 0) for k in incorporated)),
            "obs_duplicated": int(dup_rows),
            "obs_lost_protocol": int(lost_protocol),
            "obs_lost_crash_stop": int(lost_crash),
            "obs_in_flight": int(lost_inflight),
            "obs_orphaned_in_accumulators": int(sum(created.get(k, 0) for k in orphaned if k not in incorporated)),
            "final_version": int(final["version"]) if final else 0,
            "final_round": int(final["round"]) if final else 0,
            "rel_err_vs_contained": err_exact,
            "rel_err_vs_ideal": err_ideal,
            "lag_mean": float(np.mean(lags)) if lags else float("nan"),
            "lag_max": int(max(lags)) if lags else 0,
            "commits": len(commits),
        }
    return {"algs": results, "crash_stop_nodes": sorted(crash_stop_nodes),
            "restarted_nodes": sorted(restarted_nodes)}


if __name__ == "__main__":
    print(json.dumps(audit_run(Path(sys.argv[1])), indent=2))
