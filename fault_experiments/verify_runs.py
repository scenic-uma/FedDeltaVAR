#!/usr/bin/env python3
"""
Checks, run by run, that every fault-tolerance experiment did what it was meant to do.

    python fault_experiments/verify_runs.py resources/regression/fault_tolerance --only E1_
    python fault_experiments/verify_runs.py <one experiment folder>

For every run it prints one line and, if something is wrong, the reasons:

  injected   every crash/freeze of the scenario fired, at the scenario's round,
             point and role (random faults: how many fired)
  failover   after each coordinator crash (fault-tolerant protocol): it was detected
             (suspect or ce_no_announcement), the node was declared dead, another
             node became root and committed a round
  restart    with restart_after: the crashed node was relaunched and rejoined
  completed  the run reached all its rounds (run_summary.json)
  C1-C9      the log checks of ft_check_logs.py (PASS / EXPECTED / FAIL)

Times are measured from the first fault of the run.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))

from fault_experiments.ft_audit import load_events  # noqa: E402
from fault_experiments.ft_check_logs import check_run, find_runs  # noqa: E402

ROLE_LOG = {"root": {"Root", "Leader"}, "leader": {"Root", "Leader"}, "intermediate": {"Leader"},
            "leaf": {"Node"}}
COORD = {"Root", "Leader"}


def seed_dir_of(run_dir: Path) -> Path:
    # <experiment>/seed_<k>/<dataset>/<mode>/run_<k>
    return run_dir.parents[2]


def scenario_faults(seed_dir: Path) -> list[dict]:
    p = seed_dir / "scenario.yaml"
    if not p.exists():
        return []
    return (yaml.safe_load(p.read_text()) or {}).get("faults", []) or []


def verify(run_dir: Path) -> tuple[str, list[str], str]:
    seed_dir = seed_dir_of(run_dir)
    summary = {}
    if (seed_dir / "run_summary.json").exists():
        summary = json.loads((seed_dir / "run_summary.json").read_text())
    status = summary.get("status", "?")
    ev = load_events(run_dir)
    protocol = ",".join(sorted({d.get("protocol") for d in ev[ev.event == "node_start"].detail
                                if d.get("protocol")})) or "?"
    problems, info = [], []

    faults = scenario_faults(seed_dir)
    crashes = ev[ev.event == "crash"]
    freezes = ev[ev.event == "freeze_start"]
    fired = pd.concat([crashes, freezes]).sort_values("t")

    # ---------------------------------------------------------------- injected
    for i, f in enumerate(faults):
        ftype = f.get("type")
        if ftype in ("crash", "freeze"):
            pool = crashes if ftype == "crash" else freezes
            m = pool[pool["round"] == f.get("round")]
            if f.get("point"):
                m = m[m.detail.map(lambda d: d.get("point") == f.get("point"))]
            if f.get("role") in ROLE_LOG:
                # freezes do not log the role: only crashes are checked against it
                m = m[m.detail.map(lambda d: "role" not in d or d.get("role") in ROLE_LOG[f["role"]])]
            if f.get("node"):
                m = m[m.node == f["node"]]
            if m.empty:
                problems.append(f"fault {i} ({ftype} {f.get('role') or f.get('node')} {f.get('point')} "
                                f"r{f.get('round')}) did not fire")
            else:
                r = m.iloc[0]
                role = f"({r.detail['role']})" if "role" in r.detail else ""
                info.append(f"{ftype} {r.node}{role} {r.detail.get('point')} r{int(r['round'])}")
        elif ftype in ("random_crash", "random_isolate", "message_loss", "partition"):
            n = int((ev.event == "crash").sum()) if ftype == "random_crash" else None
            info.append(f"{ftype}" + (f" x{n}" if n is not None else ""))

    # ---------------------------------------------------------------- failover
    t0 = float(fired.t.min()) if not fired.empty else None
    if protocol == "fault_tolerant":
        for r in crashes.itertuples():
            if r.detail.get("role") not in COORD:
                continue
            after = ev[ev.t > r.t]
            det = after[(after.event == "suspect") & after.detail.map(lambda d: d.get("target") == r.node)]
            det = pd.concat([det, after[after.event == "ce_no_announcement"]]).sort_values("t")
            dead = after[(after.event == "declare_dead")
                         & after.detail.map(lambda d: r.node in (d.get("target") or []))]
            root = after[(after.event == "ce_root") & (after.node != r.node)]
            com = after[(after.event == "commit") & (after.node != r.node)]
            miss = [name for name, df in (("detection", det), ("declared dead", dead),
                                          ("new root", root), ("commit", com)) if df.empty]
            # crash-recovery: a coordinator relaunched before the detector fired needs no
            # failover; it is enough that the run committed again after it came back
            back = after[(after.event == "node_start") & (after.node == r.node)
                         & after.detail.map(lambda d: bool(d.get("restarted")))]
            if (det.empty and not back.empty
                    and not after[(after.event == "commit") & (after.t > back.t.min())].empty):
                info.append(f"{r.node} back +{back.t.min() - r.t:.1f}s before detection")
                continue
            if miss:
                problems.append(f"crash of {r.node}: no {', no '.join(miss)} after it")
            else:
                info.append(f"detect +{det.t.min() - r.t:.1f}s, dead +{dead.t.min() - r.t:.1f}s, "
                            f"root {root.iloc[0].node} +{root.t.min() - r.t:.1f}s, "
                            f"commit r{int(com.iloc[0]['round'])} +{com.t.min() - r.t:.1f}s")

    # ---------------------------------------------------------------- freeze
    for r in freezes.itertuples():
        fp = ev[(ev.t > r.t) & (ev.event == "declare_dead")
                & ev.detail.map(lambda d: r.node in (d.get("target") or []))]
        info.append(f"frozen {r.node} declared dead (false positive)" if not fp.empty
                    else f"frozen {r.node} not declared dead")

    # ---------------------------------------------------------------- restart
    for f in faults:
        if f.get("type") == "crash" and f.get("restart_after") not in (None, "null"):
            for r in crashes.itertuples():
                back = ev[(ev.t > r.t) & (ev.node == r.node) & (ev.event == "node_start")
                          & ev.detail.map(lambda d: bool(d.get("restarted")))]
                if back.empty:
                    problems.append(f"{r.node} was not relaunched")
                else:
                    joined = ev[(ev.t > back.t.min()) & (ev.event == "rejoined")
                                & ev.detail.map(lambda d: d.get("target") == r.node)]
                    info.append(f"{r.node} back +{back.t.min() - r.t:.1f}s"
                                + (", readmitted" if not joined.empty else ", not readmitted"))

    # ---------------------------------------------------------------- outcome
    checks = check_run(run_dir)
    verdict = checks.get("status", "?")
    if verdict == "FAIL":
        problems.append("log checks: " + checks.get("details", ""))
    if status != "completed" and protocol == "fault_tolerant" and verdict != "EXPECTED":
        info.append(f"run {status}")
        # Without a strict majority of the configured nodes alive the fault-tolerant protocol must
        # stop (safety before liveness); with a majority alive a stall is a liveness problem.
        n_total = int(ev[ev.event == "node_start"].node.nunique())
        restarted = set(ev[(ev.event == "node_start")
                           & ev.detail.map(lambda d: bool(d.get("restarted")))].node)
        alive = n_total - len(set(crashes.node) - restarted)
        quorum = n_total // 2 + 1
        if status == "stalled" and alive >= quorum:
            problems.append(f"stalled with {alive}/{n_total} nodes alive (quorum {quorum})")
        else:
            info.append(f"{alive}/{n_total} alive, quorum {quorum}")
    info.append(f"final round {checks.get('final_round')}")
    if t0 is None and any(f.get("type") in ("crash", "freeze") for f in faults):
        problems.append("no fault fired in this run")
    head = f"{status:<10} {verdict:<8} {protocol:<9}"
    return head, problems, " | ".join(info)


def main():
    ap = argparse.ArgumentParser(description="Checks that every fault-tolerance run did what it was meant to do.")
    ap.add_argument("path", type=Path, help="results root, experiment folder or run folder")
    ap.add_argument("--only", nargs="*", help="only experiments whose name starts with one of these")
    args = ap.parse_args()

    runs = find_runs(args.path)
    if args.only:
        runs = [r for r in runs if any(seed_dir_of(r).parent.name.startswith(p) for p in args.only)]
    if not runs:
        sys.exit(f"no runs under {args.path}")

    n_bad = 0
    for run_dir in runs:
        name = f"{seed_dir_of(run_dir).parent.name}/{seed_dir_of(run_dir).name}"
        try:
            head, problems, info = verify(run_dir)
        except Exception as exc:  # a broken run must not stop the others
            head, problems, info = "?", [f"could not be checked: {exc}"], ""
        mark = "OK " if not problems else "BAD"
        n_bad += bool(problems)
        print(f"[{mark}] {name:<70} {head} {info}")
        for p in problems:
            print(f"        - {p}")
    print(f"\n{len(runs) - n_bad}/{len(runs)} run(s) OK")


if __name__ == "__main__":
    main()
