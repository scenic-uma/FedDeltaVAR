#!/usr/bin/env python3
"""
Builds the fault-tolerance tables and figures from a results folder written
by run_fault_experiments.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fault_experiments.ft_audit import audit_run, load_events  # noqa: E402
from leader_election.cluster_structure import ClusterStructure  # noqa: E402
from settings.config import topology_mode  # noqa: E402

# Reference categorical palette (fixed order) + text/grid tokens, light mode (print)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
C5, C6 = "#d6a21b", "#8a8a8a"
GRAY, GRID, TXT2 = "#9a9893", "#e6e4df", "#52514e"
DOWN = "#dcdad4"
PROTO_COLOR = {"fault_tolerant": C1, "baseline": C2}

CONTROL_TYPES = {"ping", "pong", "prevote", "prevote_ack", "membership_update",
                 "membership_request", "rejoin_request", "epoch_notice"}
ELECTION_TYPES = {"bid_gossip", "leader_notify", "ce_start", "ce_bid", "ce_leader", "ce_query", "ce_reply", "ce_join"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": GRAY, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ============================================================ per-run metrics
def scenario_kind(summary: dict) -> str:
    sc = summary.get("scenario") or ""
    return Path(sc).stem if sc else "no_faults"


def primary_alg(algs: list[str]) -> str | None:
    for a in algs:
        if a == "FedDeltaVAR" or a == "FedDeltaVAR":
            return a
    return algs[0] if algs else None


def failover_metrics(ev: pd.DataFrame, hierarchical: bool) -> dict:
    """
    Timing of the first coordinator failure (crash or freeze) in the run.
    """
    out = {}
    faults = ev[ev.event.isin(["crash", "freeze_start"])]
    coord = faults[faults.detail.map(lambda d: str(d.get("role", "")).lower() in ("root", "leader"))]
    if ev[ev.event == "freeze_start"].shape[0]:
        fr = ev[ev.event == "freeze_start"]
        coord = pd.concat([coord, fr[~fr.index.isin(coord.index)]])
    if coord.empty:
        return out
    f = coord.sort_values("t").iloc[0]
    t0 = float(f.t)
    out["fault_event"] = f.event
    out["fault_node"] = f.node
    out["fault_point"] = f.detail.get("point")
    out["fault_round"] = int(f["round"]) if pd.notna(f["round"]) else None
    after = ev[ev.t > t0]
    # detection: the first suspicion of the coordinator or, for a winner that crashes during
    # the election, the first node that notices it did not announce itself
    sus = after[after.event.isin(["suspect", "ce_no_announcement"])]
    if not sus.empty:
        out["t_detect"] = float(sus.t.min()) - t0
    # takeover: the root of the new tree, elected after the failed node was declared dead
    dd = after[after.event == "declare_dead"]
    roots = after[(after.event == "ce_root") & (after.node != f.node)]
    if not dd.empty:
        roots = roots[roots.t > float(dd.t.min())]
    elif not sus.empty:
        roots = roots[roots.t > float(sus.t.min())]
    com = after[after.event == "commit"]
    if not roots.empty:
        out["t_takeover"] = float(roots.t.min()) - t0
        # the failover ends with the first commit of the new tree: an earlier commit can only
        # come from the old coordinator (e.g. a frozen root that woke up before being replaced)
        com = com[com.t >= float(roots.t.min())]
    if not com.empty:
        out["t_first_commit"] = float(com.t.min()) - t0
    out["aborted_rounds_after_fault"] = int(after[after.event.isin(["round_aborted", "quorum_fail"])].shape[0])
    # false positives: node declared dead / replaced while it was only frozen
    frozen = set(ev[ev.event == "freeze_start"].node)
    out["false_positives"] = int(sum(1 for d in dd.detail if set(d.get("target", [])) & frozen))
    return out


def message_counts(run_dir: Path) -> dict:
    files = list((run_dir / "nodes").glob("N*/results/network_latency.csv"))
    if not files:
        return {}
    df = pd.concat([pd.read_csv(f, usecols=["round", "alg", "type", "size_bytes"]) for f in files])
    # one physical message is logged once per algorithm when alg == unknown: de-duplicate
    df = df.drop_duplicates() if "unknown" in set(df.alg) else df
    by = df.groupby("type").agg(n=("size_bytes", "size"), bytes=("size_bytes", "sum"))
    get = lambda t, c: int(by.loc[t, c]) if t in by.index else 0  # noqa: E731
    out = {
        "msgs_total": int(by.n.sum()),
        "bytes_total": int(by.bytes.sum()),
        "msgs_heartbeat": get("heartbeat", "n"),
        "bytes_heartbeat": get("heartbeat", "bytes"),
        "msgs_control": int(sum(get(t, "n") for t in CONTROL_TYPES)),
        "msgs_election": int(sum(get(t, "n") for t in ELECTION_TYPES)),
    }
    el = df[df.type.isin(ELECTION_TYPES)].groupby("round").size()
    if len(el) > 2:
        out["msgs_election_extra"] = int(max(0, el.sum() - len(el) * el.median()))
    return out


def final_accuracy(run_dir: Path) -> dict:
    p = run_dir / "global_results" / "global_metrics.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    if df.empty or "r2" not in df:
        return {}
    idx = df.groupby(["round", "alg"])["n_test"].idxmax()
    df = df.loc[idx]
    out = {}
    for alg, g in df.groupby("alg"):
        last = g.sort_values("round").iloc[-1]
        out[f"r2::{alg}"] = float(last["r2"])
        out[f"rmse::{alg}"] = float(last["rmse"])
        out[f"rounds::{alg}"] = int(last["round"])
    return out


def _col(df: pd.DataFrame, name: str, fill=0) -> pd.Series:
    """
    A column of df with NaN replaced by fill; all fill if the column does not exist.
    """
    if name in df:
        return df[name].fillna(fill)
    return pd.Series(fill, index=df.index)


def resolve_run_dir(stored: str, seed_dir: Path) -> Path:
    """
    run_summary.json stores the absolute run folder at run time. If the results were moved
    or copied, look for the run inside this seed folder: <seed>/<dataset>/<mode>/run_<k>.
    """
    p = Path(stored)
    if p.exists():
        return p
    found = sorted(e.parent.parent for e in seed_dir.glob("*/*/run_*/ft/events"))
    same = [f for f in found if f.name == p.name]
    return (same or found or [p])[0]


def startup_end(ev: pd.DataFrame) -> float:
    """
    End of the start-up phase: the first commit of the run, or, if a fault fired before it,
    the moment the last of the initially launched nodes started.
    """
    starts = ev[(ev.event == "node_start") & ~ev.detail.map(lambda d: bool(d.get("restarted")))]
    t_started = float(starts.t.max()) if not starts.empty else float(ev.t.min())
    commits = ev[ev.event == "commit"]
    if commits.empty:
        return t_started
    t_commit = float(commits.t.min())
    faults = ev[ev.event.isin(["crash", "freeze_start", "isolate_start", "partition_start"])]
    if not faults.empty and float(faults.t.min()) < t_commit:
        return t_started
    return t_commit


def collect(results: Path) -> pd.DataFrame:
    rows = []
    for sp in sorted(results.glob("*/seed_*/run_summary.json")):
        s = json.loads(sp.read_text())
        run_dir = resolve_run_dir(s["run_dir"], sp.parent)
        ov = s.get("overrides", {})
        hier = topology_mode(ov) == "hierarchical"
        row = {
            "experiment": s["experiment"], "base": s["base_experiment"], "seed": s["seed"],
            "status": s["status"], "wall_time_s": s["wall_time_s"],
            "scenario": scenario_kind(s),
            "topology": "hierarchical" if hier else "flat",
            "protocol": ov.get("fault_tolerance", {}).get("protocol", "baseline"),
            "n_nodes": s.get("n_nodes", ov.get("n_nodes")),
            "leader_timeout": ov.get("fault_tolerance", {}).get("leader_timeout", 6.0),
            "fl_rounds": ov.get("fl_rounds"),
            "run_dir": str(run_dir), "summary_dir": str(sp.parent),
            "restarts": len(s.get("restarts", [])),
        }
        for k, v in (s.get("scenario_params") or {}).items():
            row[f"sp_{k}"] = v
        for k, v in (s.get("factors") or {}).items():
            row[f"f_{k}"] = v
        if not run_dir.exists():
            row["audit_error"] = f"run folder not found: {run_dir}"
            rows.append(row)
            continue
        try:
            a = audit_run(run_dir)
            pa = primary_alg(list(a["algs"]))
            if pa:
                for k, v in a["algs"][pa].items():
                    row[k] = ",".join(v) if isinstance(v, list) else v
                row["alg_audited"] = pa
            row["crash_stop_nodes"] = len(a["crash_stop_nodes"])
        except Exception as e:  # keep going: one broken run must not kill the analysis
            row["audit_error"] = repr(e)
        ev = load_events(run_dir)
        row.update(failover_metrics(ev, hier))
        row["n_crash"] = int((ev.event == "crash").sum())
        row["n_freeze"] = int((ev.event == "freeze_start").sum())
        # failed rounds are counted once the federation is up: while the processes are still
        # being launched (tens of seconds with 70 nodes on one machine) the first nodes retry
        # round 1 without a quorum, which says nothing about the faults of the scenario
        t_ready = startup_end(ev)
        late = ev[ev.t >= t_ready]
        row["n_round_aborted"] = int((late.event == "round_aborted").sum())
        row["n_quorum_fail"] = int((late.event == "quorum_fail").sum())
        row["n_startup_quorum_fail"] = int((ev[ev.t < t_ready].event == "quorum_fail").sum())
        row["n_contribution_rejected"] = int((ev.event == "contribution_rejected").sum())
        row["n_declare_dead"] = int((ev.event == "declare_dead").sum())
        row["n_failover_elections"] = int(((ev.event == "election_start") &
                                           ev.detail.map(lambda d: d.get("reason") == "failover")).sum())
        row.update(message_counts(run_dir))
        row.update(final_accuracy(run_dir))
        rows.append(row)
    return pd.DataFrame(rows)

# ================================================================== tables
def _mean_std(x: pd.Series, fmt="{:.1f}") -> str:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return "--"
    if len(x) == 1 or x.std() == 0:
        return fmt.format(x.mean())
    return (fmt + " ± " + fmt).format(x.mean(), x.std())


def _sci_max(x: pd.Series) -> str:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return "--" if x.empty else f"{x.max():.1e}"


def scenario_label(r) -> str:
    sc = r["scenario"]
    bits = []
    for k in ("sp_role", "sp_point", "sp_rate", "sp_prob", "sp_duration"):
        if k in r and pd.notna(r.get(k)) and r.get(k) not in (None, "None"):
            bits.append(str(r[k]))
    if "sp_restart_after" in r and pd.notna(r.get("sp_restart_after")) and r.get("sp_restart_after") not in (None, "None"):
        bits.append("recovery")
    return sc + (" (" + ", ".join(bits) + ")" if bits else "")


def table_correctness(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    df = df.copy()
    df["Scenario"] = df.apply(scenario_label, axis=1)
    rows = []
    for (sc, topo, proto), g in df.groupby(["Scenario", "topology", "protocol"], sort=True):
        completed = (g.status == "completed")
        success = completed & (_col(g, "obs_lost_protocol") == 0) & \
            (_col(g, "obs_duplicated") == 0)
        rows.append({
            "Scenario": sc, "Topology": topo, "Protocol": proto, "Runs": len(g),
            "Completed (%)": f"{100 * completed.mean():.0f}",
            "Recovery success (%)": f"{100 * success.mean():.0f}",
            "Failed rounds": _mean_std(g["n_round_aborted"] + g["n_quorum_fail"]),
            "Lost obs. (protocol)": _mean_std(g.get("obs_lost_protocol", pd.Series(dtype=float)), "{:.0f}"),
            "Lost obs. (crash-stop)": _mean_std(g.get("obs_lost_crash_stop", pd.Series(dtype=float)), "{:.0f}"),
            "Live nodes cut off": _mean_std(g.get("nodes_cut_off", pd.Series(dtype=float)), "{:.1f}"),
            "Duplicated obs.": _mean_std(g.get("obs_duplicated", pd.Series(dtype=float)), "{:.0f}"),
            "Incorporation lag (rounds)": _mean_std(g.get("lag_mean", pd.Series(dtype=float)), "{:.2f}"),
            "Max rel. error vs Cent": _sci_max(g.get("rel_err_vs_ideal", pd.Series(dtype=float))),
        })
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_correctness.csv", index=False)
    return t


def table_failover(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    d = df[df.get("t_detect").notna()] if "t_detect" in df else df.iloc[0:0]
    rows = []
    for (sc, topo, proto, point), g in d.groupby(["scenario", "topology", "protocol",
                                                   d.get("fault_point", pd.Series(index=d.index, dtype=str)).fillna("-")]):
        takeover = g["t_takeover"] - g["t_detect"] if "t_takeover" in g else pd.Series(dtype=float)
        resync = g["t_first_commit"] - g.get("t_takeover", g["t_detect"]) if "t_first_commit" in g else pd.Series(dtype=float)
        rows.append({
            "Scenario": sc, "Failure point": point, "Topology": topo, "Protocol": proto, "Runs": len(g),
            "Detection (s)": _mean_std(g["t_detect"], "{:.2f}"),
            "Takeover (s)": _mean_std(takeover, "{:.2f}"),
            "Resync (s)": _mean_std(resync, "{:.2f}"),
            "Failover total (s)": _mean_std(g.get("t_first_commit", pd.Series(dtype=float)), "{:.2f}"),
            "Aborted rounds": _mean_std(g["aborted_rounds_after_fault"], "{:.1f}"),
            "False positives": _mean_std(g.get("false_positives", pd.Series(dtype=float)), "{:.1f}"),
            "Recovered (%)": f"{100 * (g.status == 'completed').mean():.0f}",
        })
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_failover.csv", index=False)
    
    return t

# ================================================================= figures
def _save(fig, path: Path):
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def fig_timeline(row: pd.Series, out: Path) -> Path | None:
    """
    Who coordinates what over time, with crashes, suspicions and commits.
    """
    run_dir = Path(row["run_dir"])
    ev = load_events(run_dir)
    if ev.empty:
        return None
    t0 = ev[ev.event == "node_start"].t.max()
    t_end = ev.t.max()
    ts = lambda t: t - t0  # noqa: E731
    hier = row["topology"] == "hierarchical"
    segs = {}   # row label -> list of (start, end, node, epoch)
    # who leads what comes from the elections (ce_root / ce_leader_announced events)
    def _segments(rows, label_of):
        pts = sorted(rows, key=lambda r: r.t)
        by_label = {}
        for r in pts:
            by_label.setdefault(label_of(r), []).append(r)
        for lab, lst in by_label.items():
            for i, r in enumerate(lst):
                end = lst[i + 1].t if i + 1 < len(lst) else t_end
                segs.setdefault(lab, []).append((ts(r.t), ts(end), r.node, int(r.epoch or 0)))
    _segments(list(ev[ev.event == "ce_root"].itertuples()), lambda r: "Root")
    if hier:
        ann = ev[(ev.event == "ce_leader_announced") & ev.detail.map(lambda d: d.get("level") == 1)]
        _segments(list(ann.itertuples()), lambda r: f"Cluster {str(r.detail.get('cluster', '?'))[3:]}")
    down_times = {}
    for r in ev[ev.event.isin(["crash", "freeze_start"])].itertuples():
        down_times.setdefault(r.node, []).append(r.t)
    labels = list(segs)
    fig_h = 0.42 * (len(labels) + 2) + 1.0
    fig, ax = plt.subplots(figsize=(7.2, fig_h))
    for yi, lab in enumerate(labels):
        y = len(labels) - yi
        for seg in segs[lab]:
            a, b, node = seg[:3]
            if node is None or b <= a:
                continue
            color = GRAY if seg[3] == 0 else C1   # leaders are elected every round; colour = epoch
            # split the segment where its holder crashed: still the official coordinator, but down
            dead_at = [ts(t) for t in down_times.get(node, []) if a < ts(t) < b]
            cut = min(dead_at) if dead_at else b
            pieces = [(a, cut, color, "white", node)]
            if cut < b:
                pieces.append((cut, b, DOWN, TXT2, f"{node} down"))
            for pa, pb, pc, tc, txt in pieces:
                ax.barh(y, pb - pa, left=pa, height=0.62, color=pc, edgecolor="white", linewidth=1.5, zorder=3)
                if pb - pa > 0.06 * (ts(t_end)):
                    ax.text(pa + (pb - pa) / 2, y, txt, ha="center", va="center", fontsize=7.5, color=tc, zorder=4)
    # commits
    com = ev[ev.event == "commit"]
    ax.scatter(ts(com.t), np.zeros(len(com)), marker="|", s=80, color=TXT2, linewidths=1.2)
    # crashes / freezes / suspicion
    # periods without an accepted coordinator (between a failure and the next commit)
    for r in ev[ev.event.isin(["crash", "freeze_start"])].itertuples():
        nxt = com[com.t > r.t]
        if not nxt.empty:
            ax.axvspan(ts(r.t), ts(nxt.t.min()), color=C2, alpha=0.10, linewidth=0, zorder=0)
    for r in ev[ev.event.isin(["crash", "freeze_start"])].itertuples():
        ax.axvline(ts(r.t), color=C2, linewidth=1.2, linestyle="-", zorder=5)
        ax.text(ts(r.t), len(labels) + 0.75, f"{'crash' if r.event == 'crash' else 'freeze'} {r.node}",
                color=C2, fontsize=7.5, ha="center")
    sus = ev[ev.event == "suspect"]
    if not sus.empty:
        ax.axvline(ts(sus.t.min()), color=TXT2, linewidth=1, linestyle=":")
        ax.text(ts(sus.t.min()), -0.85, "first suspicion", color=TXT2, fontsize=7, ha="left")
    ax.set_yticks([0] + [len(labels) - i for i in range(len(labels))])
    ax.set_yticklabels(["Commits"] + labels)
    ax.set_ylim(-1.2, len(labels) + 1.2)
    ax.set_xlabel("Time since all nodes started (s)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Coordination timeline — {row['topology']}, {row['protocol']} protocol, {scenario_label(row)}",
                 loc="left")
    from matplotlib.patches import Patch
    names = ("elected, epoch 0", "elected after a membership change")
    ax.legend(handles=[Patch(color=GRAY, label=names[0]), Patch(color=C1, label=names[1]),
                       Patch(color=DOWN, label="holder down, not yet replaced"),
                       Patch(color=C2, alpha=0.15, label="no committed progress")],
              loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=7.5)
    p = out / f"fig_timeline_{row['experiment']}_seed{row['seed']}.png"
    _save(fig, p)
    return p


def _incorporation_curve(run_dir: Path, alg: str):
    ev = load_events(run_dir)
    t0 = ev[ev.event == "node_start"].t.max()
    created = ev[(ev.event == "batch_created") & (ev.alg == alg)].sort_values("t")
    rows = {(r.node, int(r.detail["seq"])): int(r.detail["n_rows"]) for r in created.itertuples()}
    tc = created.t.values - t0
    yc = np.cumsum([int(d["n_rows"]) for d in created.detail])
    commits = ev[(ev.event == "commit") & (ev.alg == alg)].sort_values("t")
    seen, ti, yi, total = set(), [], [], 0
    for r in commits.itertuples():
        for node, seqs in (r.detail.get("batches") or {}).items():
            for s in seqs:
                total += rows.get((node, int(s)), 0)  # duplicates are counted again (they ARE in the model)
                seen.add((node, int(s)))
        ti.append(r.t - t0)
        yi.append(total)
    crashes = ev[ev.event == "crash"].t.values - t0
    return tc, yc, np.array(ti), np.array(yi), crashes


def fig_incorporation(df: pd.DataFrame, out: Path) -> Path | None:
    """
    Baseline vs fault-tolerant on the same scenario: the gap is data lost (or double counted).
    """
    if "obs_lost_protocol" not in df:
        return None
    cand = df[df.status.isin(["completed", "stalled", "timeout"])].copy()
    cand["bad"] = _col(cand, "obs_lost_protocol") + _col(cand, "obs_duplicated")
    pairs = []
    for _, g in cand.groupby(["Scenario" if "Scenario" in cand else "scenario", "topology"]):
        o = g[g.protocol == "baseline"].sort_values("bad", ascending=False)
        c = g[g.protocol == "fault_tolerant"]
        if not o.empty and not c.empty and o.iloc[0]["bad"] > 0:
            pairs.append((o.iloc[0]["bad"], o.iloc[0], c.iloc[0]))
    if not pairs:
        return None
    pairs = sorted(pairs, key=lambda x: -x[0])[:2]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(7.2, 2.4 * len(pairs)), squeeze=False, sharey="row")
    for i, (_, o, c) in enumerate(pairs):
        for j, r in enumerate([o, c]):
            ax = axes[i][j]
            alg = r.get("alg_audited")
            tc, yc, ti, yi, crashes = _incorporation_curve(Path(r["run_dir"]), alg)
            ax.step(tc, yc, where="post", color=GRAY, linewidth=1.5, label="delivered by nodes")
            ax.step(ti, yi, where="post", color=PROTO_COLOR[r["protocol"]], label="in the global model")
            for t in crashes:
                ax.axvline(t, color=C2, linewidth=1, linestyle=":")
            ax.set_title(f"{r['protocol']} — {r['topology']}, {scenario_label(r)}", loc="left", fontsize=8.5)
            ax.set_xlabel("Time (s)")
            if j == 0:
                ax.set_ylabel("Observations (cumulative)")
            ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    p = out / "fig_incorporation.png"
    _save(fig, p)
    return p


def fig_failover_breakdown(df: pd.DataFrame, out: Path) -> Path | None:
    if "t_detect" not in df:
        return None
    d = df[(df.protocol == "fault_tolerant") & df.t_detect.notna() & df.get("t_first_commit").notna()].copy()
    if d.empty:
        return None
    d["takeover_s"] = (d["t_takeover"] - d["t_detect"]).clip(lower=0)
    d["resync_s"] = (d["t_first_commit"] - d["t_takeover"].fillna(d["t_detect"])).clip(lower=0)
    d["label"] = d.apply(lambda r: f"{r['topology']} · {r['fault_event']} {r.get('fault_point') or ''}", axis=1)
    g = d.groupby("label")[["t_detect", "takeover_s", "resync_s"]].mean().sort_index()
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(g) + 1.2))
    left = np.zeros(len(g))
    for col, color, name in [("t_detect", C1, "detection"), ("takeover_s", C2, "takeover"),
                             ("resync_s", C3, "first commit")]:
        ax.barh(range(len(g)), g[col].values, left=left, color=color, height=0.6,
                edgecolor="white", linewidth=2, label=name)
        left += g[col].values
    for i, v in enumerate(left):
        ax.text(v + 0.1, i, f"{v:.1f} s", va="center", fontsize=7.5, color=TXT2)
    ax.set_yticks(range(len(g)))
    ax.set_yticklabels(g.index)
    ax.set_xlabel("Seconds from failure (mean over seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=7.5)
    ax.set_title("Where failover time goes", loc="left")
    p = out / "fig_failover_breakdown.png"
    _save(fig, p)
    return p


def fig_blast_radius(df: pd.DataFrame, out: Path) -> Path | None:
    """
    Share of nodes whose contribution is held back when one coordinator fails, by level.
    """
    h = df[df.topology == "hierarchical"]
    if h.empty:
        return None
    r = h.iloc[0]
    ov = json.loads((Path(r["summary_dir"]) / "run_summary.json").read_text())["overrides"]
    n = int(r["n_nodes"])
    # the subtree a leader coordinates is its cluster, whoever is elected to lead it
    st = ClusterStructure(n, ov.get("branching_factors", [3, 3, 3, 3, 3, 4]), False, ov.get("cluster_tree"))
    by_level = {0: [1 / n] * n}
    for lvl_ids in st.levels:
        for cid in lvl_ids:
            c = st.cluster(cid)
            by_level.setdefault(c.level, []).append(len(c.nodes) / n)
    levels = sorted(by_level)
    names = ["leaf /\nfollower" if l == 0 else ("root /\nflat leader" if l == max(levels) else f"level-{l}\nleader")
             for l in levels]
    hier_vals = [100 * np.mean(by_level[l]) for l in levels]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    x = np.arange(len(levels))
    ax.bar(x - 0.2, hier_vals, width=0.38, color=C1, label="hierarchical (failed node's subtree)")
    for xi, l in zip(x, levels):
        if l == 0 or l == max(levels):
            v = 100 / n if l == 0 else 100
            ax.bar(xi + 0.2, v, width=0.38, color=C2, label="flat" if l == 0 else None)
            ax.text(xi + 0.2, v + 2, f"{v:.0f}%", ha="center", fontsize=7.5, color=TXT2)
        else:
            ax.text(xi + 0.2, 3, "n/a", ha="center", fontsize=7.5, color=TXT2)
    for xi, v in zip(x, hier_vals):
        ax.text(xi - 0.2, v + 2, f"{v:.0f}%", ha="center", fontsize=7.5, color=TXT2)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Nodes affected (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title(f"Nodes whose round stalls when one node fails (N = {n})", loc="left")
    p = out / "fig_blast_radius.png"
    _save(fig, p)
    return p


def fig_error(df: pd.DataFrame, out: Path) -> Path | None:
    if "rel_err_vs_ideal" not in df:
        return None
    d = df[df.rel_err_vs_ideal.notna()].copy()
    if d.empty:
        return None
    d["Scenario"] = d.apply(scenario_label, axis=1)
    d["key"] = d["Scenario"] + " · " + d["topology"]
    keys = sorted(d.key.unique())
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(keys) + 1.3))
    labelled = set()
    for k_i, k in enumerate(keys):
        for proto, off in (("fault_tolerant", -0.15), ("baseline", 0.15)):
            v = d[(d.key == k) & (d.protocol == proto)].rel_err_vs_ideal.clip(lower=1e-16)
            if len(v):
                ax.scatter(v, np.full(len(v), k_i + off), s=36, color=PROTO_COLOR[proto],
                           edgecolor="white", linewidth=1, zorder=3,
                           label=None if proto in labelled else f"{proto} protocol")
                labelled.add(proto)
    ax.set_xscale("log")
    ax.axvline(1e-10, color=GRAY, linestyle=":", linewidth=1)
    ax.text(1e-10, -0.9, " floating-point level", fontsize=7, color=TXT2)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys, fontsize=7.5)
    ax.set_ylim(-1.2, len(keys) - 0.4)
    ax.set_xlabel("Relative error vs centralized ridge on the delivered data (log)")
    h, l = ax.get_legend_handles_labels()
    by = dict(zip(l, h))
    ax.legend(by.values(), by.keys(), loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, fontsize=7.5)
    ax.set_title("Exactness of the global model after failures", loc="left")
    p = out / "fig_error_vs_cent.png"
    _save(fig, p)
    return p


def fig_timeout(df: pd.DataFrame, out: Path) -> Path | None:
    if "f_leader_timeout" not in df or "t_detect" not in df:
        return None
    d = df[df.f_leader_timeout.notna()].copy()
    if d.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for topo, color in (("hierarchical", C1), ("flat", C2)):
        g = d[d.topology == topo]
        if g.empty:
            continue
        crash = g[g.scenario != "freeze_leader"].groupby("f_leader_timeout").t_detect.agg(["mean", "std"])
        if len(crash):
            axes[0].errorbar(crash.index, crash["mean"], yerr=crash["std"].fillna(0), color=color,
                             marker="o", markersize=5, capsize=3, label=topo)
        fz = g[g.scenario == "freeze_leader"]
        if len(fz):
            fp = fz.groupby("f_leader_timeout").apply(
                lambda x: (x.n_declare_dead + x.n_failover_elections).gt(0).mean() * 100)
            axes[1].plot(fp.index, fp.values, color=color, marker="o", markersize=5, label=topo)
    axes[0].set_xlabel("leader_timeout (s)")
    axes[0].set_ylabel("Detection time (s)")
    axes[0].set_title("Crash: time to suspect", loc="left")
    axes[1].set_xlabel("leader_timeout (s)")
    axes[1].set_ylabel("Runs with a needless\nfailover (%)")
    axes[1].set_title("Slow coordinator: false positives", loc="left")
    axes[1].set_ylim(-5, 105)
    for ax in axes:
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    p = out / "fig_timeout_tradeoff.png"
    _save(fig, p)
    return p


def fig_accuracy(df: pd.DataFrame, out: Path) -> Path | None:
    if "f_rate" not in df:
        return None
    d = df[df.f_rate.notna()].copy()
    r2cols = [c for c in d.columns if c.startswith("r2::")]
    # show the personalized FedDeltaVAR only when the global one is not in the runs
    if any(c == "r2::FedDeltaVAR" for c in r2cols):
        r2cols = [c for c in r2cols if "Personalization" not in c]
    if d.empty or not r2cols:
        return None
    if "f_population" not in d:
        d["f_population"] = "all"
    d["f_population"] = d["f_population"].map(lambda p: "random nodes" if p in ("leaves", "all", "non_root", "random")
                                              else "same nodes always (biased)")
    panels = sorted(d.groupby(["topology", "f_population"]).groups)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 2.8), squeeze=False, sharey=True)
    colors = [C1, C2, C3, C4, C5, C6]
    for ax, (topo, pop) in zip(axes[0], panels):
        g = d[(d.topology == topo) & (d.f_population == pop) & (d.protocol == "fault_tolerant")]
        if g.empty:
            g = d[(d.topology == topo) & (d.f_population == pop)]
        for i, c in enumerate(sorted(r2cols, key=lambda c: (not c.startswith("r2::FedDeltaVAR"), c))[:len(colors)]):
            s = g.groupby("f_rate")[c].agg(["mean", "std"]).dropna(subset=["mean"])
            if s.empty:
                continue
            ax.errorbar(s.index * 100, s["mean"], yerr=s["std"].fillna(0), color=colors[i], marker="o",
                        markersize=5, capsize=3, label=c.split("::", 1)[1])
        ax.set_title(f"{topo} — {pop}", loc="left", fontsize=8.5)
        ax.set_xlabel("Crash probability per node and round (%)")
    axes[0][0].set_ylabel("Final global R²")
    axes[0][-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    p = out / "fig_accuracy_vs_rate.png"
    _save(fig, p)
    return p


def fig_control_messages(df: pd.DataFrame, out: Path) -> Path | None:
    if "f_n_nodes" not in df:
        return None
    d = df[df.f_n_nodes.notna() & (df.protocol == "fault_tolerant")].copy()
    if d.empty:
        return None
    d["failover_msgs"] = _col(d, "msgs_control") + _col(d, "msgs_election_extra")
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for topo, color in (("hierarchical", C1), ("flat", C2)):
        g = d[d.topology == topo].groupby("f_n_nodes").failover_msgs.agg(["mean", "std"])
        if len(g):
            ax.errorbar(g.index, g["mean"], yerr=g["std"].fillna(0), color=color, marker="o",
                        markersize=5, capsize=3, label=topo)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Federation size N")
    ax.set_ylabel("Control messages per failover")
    ax.legend(fontsize=7.5)
    ax.set_title("Cost of one coordinator failover", loc="left")
    p = out / "fig_control_messages.png"
    _save(fig, p)
    return p


# ==================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--timelines", type=int, default=6, help="max number of timeline figures")
    args = ap.parse_args()
    results = Path(args.results)
    out = results / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    df = collect(results)
    if df.empty:
        print("No runs found.")
        return
    df.to_csv(out / "runs.csv", index=False)
    print(f"[analysis] {len(df)} run(s); statuses: {df.status.value_counts().to_dict()}")
    n_audited = int(_col(df, "alg_audited", "").astype(bool).sum())
    print(f"[analysis] data audit available for {n_audited}/{len(df)} run(s)")
    if "audit_error" in df and df.audit_error.notna().any():
        errs = df[df.audit_error.notna()]
        print(f"[analysis] audit failed in {len(errs)} run(s); first ones:")
        for _, r in errs.head(3).iterrows():
            print(f"    {r['experiment']} seed {r['seed']}: {r['audit_error']}")

    t1 = table_correctness(df, out)
    t2 = table_failover(df, out)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print("\n=== Correctness ===\n", t1.to_string(index=False))
        if not t2.empty:
            print("\n=== Failover ===\n", t2.to_string(index=False))

    made = []
    # timelines: one per (experiment) with a coordinator failure, first seed
    tl = df[(df.get("n_crash", 0) + df.get("n_freeze", 0) > 0) & df.get("fault_node").notna()] \
        if "fault_node" in df else df.iloc[0:0]
    for _, r in tl.sort_values(["protocol", "experiment", "seed"]).drop_duplicates("experiment").head(args.timelines).iterrows():
        try:
            made.append(fig_timeline(r, out))
        except Exception as e:
            print(f"[analysis] timeline failed for {r['experiment']}: {e!r}")
    for fn in (fig_incorporation, fig_failover_breakdown, fig_blast_radius, fig_error,
               fig_timeout, fig_accuracy, fig_control_messages):
        try:
            made.append(fn(df, out))
        except Exception as e:
            print(f"[analysis] {fn.__name__} failed: {e!r}")
    made = [m for m in made if m]
    print(f"\n[analysis] {len(made)} figure(s) written to {out}")
    for m in made:
        print("  -", m.name)


if __name__ == "__main__":
    main()
