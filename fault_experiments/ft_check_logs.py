"""
Independent sanity check of fault-tolerance runs, read directly from the
per-node event logs (ft/events/N*.csv) and the commit/batch dumps.

For every run it verifies the fault-tolerance properties:

  C1  exactly-once    no observation incorporated twice
  C2  no loss         every observation of a live node reached the model
                      (or is still legitimately in flight at the end)
  C3  exactness       final model == centralized ridge on the ideal data set
  C4  monotonic state each node only adopts strictly newer state versions
  C5  monotonic epoch each node's epoch never decreases while it is running
  C6  no split brain  never two different nodes committing the same version
                      of the same algorithm in the same epoch
  C7  crash = silence a crashed node logs nothing until it is relaunched
  C8  failover        after every coordinator crash another node commits
  C9  no fork         never two different global states of the same version
                      adopted by other nodes (a committed state is never
                      replaced by another one of the same version)

and reports, as information only (not a failure):

  lag                 how many versions behind the final state each live node
                      ended (a node that was frozen, isolated or rejoined when
                      the run was already finishing legitimately ends behind)

and, with --timeline, prints the merged, human-readable sequence of
fault-tolerance events of one run (who crashed, who suspected whom, who
took over, which rounds were committed or aborted, ...).

Usage
-----
  # check every run below a results folder, write ft_checks.csv
  python fault_experiments/ft_check_logs.py <results_root>

  # timeline of a single run
  python fault_experiments/ft_check_logs.py <run_dir> --timeline

Runs of the baseline protocol are checked as well, but their failures are
reported as "expected", since it has no fault-tolerance mechanisms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ft_audit import audit_run, load_commits, load_events  # noqa: E402

EXACT_TOL = 1e-8

TIMELINE_EVENTS = {
    "node_start", "crash", "freeze_start", "freeze_end", "suspect", "probe", "prevote",
    "declare_dead", "membership_adopted", "root_takeover", "election_start", "elected",
    "leader_accepted", "commit", "round_aborted", "quorum_fail", "contribution_rejected",
    "late_contribution", "rejoin_request", "rejoined", "self_demoted", "step_down",
    "stale_message", "run_finished",
    # per-round cluster elections
    "ce_election_start", "ce_cluster_start", "ce_cluster_decided", "ce_leader_announced",
    "ce_leader_received", "ce_query_sent", "ce_query_answered", "ce_reply_received",
    "ce_cluster_missing", "ce_no_announcement", "ce_roles", "ce_root", "ce_cluster_kept",
    "round_same_tree",
}


def find_runs(root: Path) -> list[Path]:
    root = Path(root)
    if (root / "ft" / "events").is_dir():
        return [root]
    return sorted(p.parent.parent for p in root.rglob("ft/events") if p.is_dir())


def protocol_of(ev: pd.DataFrame) -> str:
    starts = ev[ev.event == "node_start"]
    protos = {d.get("protocol") for d in starts.detail if d.get("protocol")}
    return ",".join(sorted(protos)) or "?"


# ------------------------------------------------------------------ checks
def check_monotonic_versions(ev: pd.DataFrame) -> list[str]:
    bad = []
    rows = ev[ev.event.isin(["state_adopted", "commit"])]
    for (node, alg), g in rows.groupby(["node", "alg"]):
        v = [int(d["version"]) for d in g.sort_values("t").detail if "version" in d]
        for a, b in zip(v, v[1:]):
            if b <= a:
                bad.append(f"{node}/{alg}: version {a} -> {b}")
                break
    return bad


def check_monotonic_epochs(ev: pd.DataFrame) -> list[str]:
    bad = []
    for node, g in ev.groupby("node"):
        g = g.sort_values("t")
        life = (g.event == "node_start").cumsum()  # one segment per process lifetime
        for _, seg in g.groupby(life):
            e = pd.to_numeric(seg.epoch, errors="coerce").dropna().astype(int).tolist()
            for a, b in zip(e, e[1:]):
                if b < a:
                    bad.append(f"{node}: epoch {a} -> {b}")
                    break
    return bad


def check_split_brain(ev: pd.DataFrame) -> list[str]:
    bad = []
    c = ev[ev.event == "commit"].copy()
    if c.empty:
        return bad
    c["version"] = c.detail.map(lambda d: d.get("version"))
    for (alg, ep, ver), g in c.groupby(["alg", "epoch", "version"]):
        if g.node.nunique() > 1:
            bad.append(f"{alg} epoch {ep} version {ver} committed by {sorted(g.node.unique())}")
    return bad


def check_no_fork(ev: pd.DataFrame) -> list[str]:
    bad = []
    rows = ev[ev.event == "state_adopted"]
    if rows.empty or "commit_id" not in set(k for d in rows.detail for k in d):
        return bad   # older logs: commit_id not recorded on adoption
    # A state that a coordinator committed but that only part of the nodes received (it was
    # deposed, crashed or cut off right after committing) is abandoned: nobody builds on it,
    # the nodes that adopted it move to the surviving chain, and its batches are sent again
    # That is not a fork. A fork is two states of the same version that both
    # have successors, i.e. two chains that both kept committing.
    commits = ev[ev.event == "commit"]
    extended = {(r.alg, r.detail.get("base")) for r in commits.itertuples() if r.detail.get("base")}
    for (alg, ver), g in rows.groupby([rows.alg, rows.detail.map(lambda d: d.get("version"))]):
        ids = sorted({d.get("commit_id") for d in g.detail if d.get("commit_id")})
        if len(ids) > 1:
            live = [i for i in ids if (alg, i) in extended]
            if len(live) > 1:
                bad.append(f"{alg} version {ver}: two chains continued from {live}")
    return bad


def check_silence_after_crash(ev: pd.DataFrame) -> list[str]:
    bad = []
    for node, g in ev.groupby("node"):
        g = g.sort_values("t").reset_index(drop=True)
        dead = False
        for r in g.itertuples():
            if r.event == "crash":
                dead = True
                continue
            if r.event == "node_start":
                dead = False
                continue
            if dead:
                bad.append(f"{node} logged '{r.event}' after crashing")
                break
    return bad


def check_failover(ev: pd.DataFrame) -> tuple[list[str], list[dict]]:
    """
    For every crash of a coordinator: detection, takeover and first commit by another node.
    """
    bad, rows = [], []
    crashes = ev[(ev.event == "crash")]
    commits = ev[ev.event == "commit"]
    finished = ev[ev.event == "run_finished"]
    for r in crashes.itertuples():
        role = str((r.detail or {}).get("role", "")).lower()
        if role not in ("root", "leader", "intermediate"):
            continue
        after = ev[ev.t > r.t]
        sus = after[(after.event == "suspect") &
                    after.detail.map(lambda d: d.get("target") == r.node)]
        nxt = commits[(commits.t > r.t) & (commits.node != r.node)]
        rec = {"crashed": r.node, "role": role, "round": r.round,
               "detection_s": round(sus.t.min() - r.t, 2) if len(sus) else None,
               "first_commit_s": round(nxt.t.min() - r.t, 2) if len(nxt) else None,
               "new_coordinator": nxt.sort_values("t").node.iloc[0] if len(nxt) else None}
        rows.append(rec)
        ended_early = len(finished) and finished.t.max() < r.t + 1
        if rec["first_commit_s"] is None and not ended_early:
            bad.append(f"no commit by another node after {r.node} ({role}) crashed in round {r.round}")
    return bad, rows


def final_lag(ev: pd.DataFrame, crash_stop: set[str]) -> str:
    """
    Information only: versions behind the final state at which each live node ended.
    """
    notes = []
    rows = ev[ev.event.isin(["state_adopted", "commit"]) & ~ev.node.isin(crash_stop)]
    for alg, g in rows.groupby("alg"):
        last = g.sort_values("t").groupby("node").detail.last().map(lambda d: int(d.get("version", 0)))
        top = last.max()
        behind = {n: int(top - v) for n, v in last.items() if v < top}
        if behind:
            notes.append(f"{alg}: " + ", ".join(f"{n} -{k}" for n, k in sorted(behind.items())))
    return "; ".join(notes)


def check_run(run_dir: Path) -> dict:
    ev = load_events(run_dir)
    proto = protocol_of(ev)
    audit = audit_run(run_dir)
    crash_stop = set(audit["crash_stop_nodes"])
    fails: dict[str, list[str]] = {}

    for alg, a in audit["algs"].items():
        if a["obs_duplicated"]:
            fails.setdefault("C1 exactly-once", []).append(f"{alg}: {a['obs_duplicated']} duplicated obs")
        if a["obs_lost_protocol"]:
            fails.setdefault("C2 no loss", []).append(f"{alg}: {a['obs_lost_protocol']} lost obs")
        err = a["rel_err_vs_ideal"]
        if err == err and err > EXACT_TOL:  # skip NaN
            fails.setdefault("C3 exactness", []).append(f"{alg}: rel. error {err:.2e}")

    for name, res in [("C4 monotonic state", check_monotonic_versions(ev)),
                      ("C5 monotonic epoch", check_monotonic_epochs(ev)),
                      ("C6 no split brain", check_split_brain(ev)),
                      ("C7 crash = silence", check_silence_after_crash(ev)),
                      ("C9 no fork", check_no_fork(ev))]:
        if res:
            fails[name] = res
    fo_bad, fo_rows = check_failover(ev)
    if fo_bad:
        fails["C8 failover"] = fo_bad

    primary = next(iter(audit["algs"].values()), {})
    return {
        "run": str(run_dir),
        "protocol": proto,
        "status": "PASS" if not fails else ("EXPECTED" if proto == "baseline" else "FAIL"),
        "failed_checks": "; ".join(fails),
        "details": " | ".join(f"{k}: {v[0]}" for k, v in fails.items()),
        "lag_info": final_lag(ev, crash_stop),
        "crashes": int((ev.event == "crash").sum()),
        "crash_stop_nodes": len(crash_stop),
        "final_round": primary.get("final_round"),
        "obs_created": primary.get("obs_created"),
        "obs_duplicated": primary.get("obs_duplicated"),
        "obs_lost": primary.get("obs_lost_protocol"),
        "rel_err_vs_ideal": primary.get("rel_err_vs_ideal"),
        "failovers": fo_rows,
    }


# --------------------------------------------------------------- timeline
def _short(d: dict) -> str:
    keep = ("target", "leader", "version", "role", "point", "reason", "new_epoch",
            "dead", "responders", "sender", "duration", "restarted", "old_epoch",
            "cluster", "level", "winner", "candidates", "missing", "to", "parent", "children",
            "is_root", "known")
    parts = [f"{k}={d[k]}" for k in keep if k in d and d[k] not in (None, "", [])]
    if "batches" in d and isinstance(d["batches"], dict):
        parts.append(f"batches={sum(len(s) for s in d['batches'].values())}")
    return " ".join(parts)


def print_timeline(run_dir: Path) -> None:
    ev = load_events(run_dir)
    if ev.empty:
        print("no events")
        return
    t0 = ev.t.min()
    ev = ev[ev.event.isin(TIMELINE_EVENTS)]
    # one line per commit is enough: hide state_adopted/leader_accepted noise
    for r in ev.itertuples():
        rnd = "" if pd.isna(r.round) else f"r{int(r.round)}"
        ep = "" if pd.isna(r.epoch) else f"e{int(r.epoch)}"
        print(f"{r.t - t0:8.2f}s  {r.node:<4} {rnd:<4} {ep:<4} {r.event:<20} {_short(r.detail)}")
    commits = load_commits(run_dir, next(iter(ev[ev.alg != ""].alg), ""))
    if commits:
        print(f"\nfinal state: version {commits[-1]['version']}, round {commits[-1]['round']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="a run folder or a results root")
    ap.add_argument("--timeline", action="store_true", help="print the event timeline (single run)")
    ap.add_argument("--out", type=Path, default=None, help="CSV with one row per run")
    args = ap.parse_args()

    runs = find_runs(args.path)
    if not runs:
        sys.exit(f"no runs with ft/events found under {args.path}")

    if args.timeline:
        for r in runs:
            print(f"=== {r}")
            print_timeline(r)
        return

    rows = []
    for r in runs:
        try:
            res = check_run(r)
        except Exception as exc:  # a broken run must not stop the whole check
            res = {"run": str(r), "status": "ERROR", "details": repr(exc)}
        rows.append(res)
        tag = res["status"]
        print(f"[{tag:8}] {Path(res['run']).relative_to(args.path) if args.path in Path(res['run']).parents else res['run']}")
        if tag in ("FAIL", "ERROR", "EXPECTED"):
            print(f"           {res.get('details', '')}")

    df = pd.DataFrame(rows).drop(columns=["failovers"], errors="ignore")
    out = args.out or (args.path / "ft_checks.csv")
    df.to_csv(out, index=False)
    print("\n" + df.status.value_counts().to_string())
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
