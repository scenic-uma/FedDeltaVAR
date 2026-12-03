#!/usr/bin/env python3
"""
Summarises the solver diagnostics recorded by FedDeltaVAR during federated runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE = {
    "cholesky":         ("#1baf7a", "s", "Cholesky"),
    "cholesky_refined": ("#eb6834", "D", "Cholesky + refinement"),
    "smw_fixed":        ("#6250d6", "v", "SMW fixed"),
    "smw_legacy":       ("#2a78d6", "o", "SMW"),
    "inverse":          ("#9a9893", "x", "explicit inverse"),
    "pinvh":            ("#e87ba4", "+", "pseudo-inverse"),
}
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e6e4df", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


def collect(root: Path) -> pd.DataFrame:
    frames = []
    for f in root.rglob("global_results/solver_diagnostics.csv"):
        d = pd.read_csv(f)
        d["run"] = str(f.parent.parent.relative_to(root))
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def root_from_config(all_modes: bool) -> Path:
    """resources/<task_type>/<dataset>[/<mode>] of the dataset active in config.yaml."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode
    cfg = load_yaml_config(CONFIG_PATH)
    active = list(cfg["dataset"].keys())
    if len(active) != 1:
        sys.exit(f"Expected exactly 1 active dataset in config.yaml, found {len(active)}: {active}. Use --root.")
    name = active[0]
    d = cfg["dataset"][name]
    root = dataset_results_dir(d["task_type"], name)
    if not all_modes:
        root = root / topology_mode(cfg)
    print(f"[solvers] config.yaml -> dataset={name}, folder={root}")
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="folder to search for global_results/solver_diagnostics.csv "
                         "(default: the active dataset and topology of config.yaml)")
    ap.add_argument("--all-modes", action="store_true",
                    help="without --root: include both hierarchical and flat runs of the active dataset")
    ap.add_argument("--out", default=None, help="output folder (default: <root>/solver_analysis)")
    ap.add_argument("--alg", default=None,
                    help="algorithm to summarise (default: the one that recorded the solver comparison)")
    args = ap.parse_args()
    root = Path(args.root) if args.root else root_from_config(args.all_modes)
    out = Path(args.out) if args.out else root / "solver_analysis"
    out.mkdir(parents=True, exist_ok=True)

    df = collect(root)
    if df.empty:
        print(f"No solver_diagnostics.csv found under {root}. "
              f"(Is solver_diagnostics enabled for FedDeltaVAR in config.yaml?)")
        return
    print(f"[solvers] {df.run.nunique()} run(s), {len(df)} rows, algorithms: {sorted(df.alg.unique())}")
    if "alg" in df:
        alg = args.alg
        if alg is None:
            compared = sorted(df[df.get("err_ref", pd.Series(index=df.index, dtype=float)).notna()].alg.unique())
            if not compared:
                sys.exit("No algorithm recorded errors against the reference (err_ref). Use --alg.")
            alg = "FedDeltaVAR" if "FedDeltaVAR" in compared else compared[0]
            if len(compared) > 1:
                print(f"[solvers] several algorithms recorded the comparison {compared}; using {alg!r}")
        df = df[df.alg == alg]
        if df.empty:
            sys.exit(f"No rows for algorithm {alg!r}.")
        print(f"[solvers] summarising {alg}: {len(df)} rows, "
              f"rounds per run: {df.groupby('run')['round'].nunique().to_dict()}")

    for col in ("inv_drift", "rebuilds_total", "err_ref", "residual_rel"):
        if col not in df:
            df[col] = np.nan
    summ = df.groupby("method").agg(
        updates=("time_ms", "size"),
        err_max=("err_ref", "max"), err_median=("err_ref", "median"),
        residual_max=("residual_rel", "max"),
        inv_drift_max=("inv_drift", "max"),
        rebuilds=("rebuilds_total", "max"),
        failures=("failed", "sum"),
        ms_median=("time_ms", "median"),
        cond_max=("cond_P", "max"),
    ).reindex([m for m in STYLE if m in set(df.method)])
    summ.insert(0, "solver", [STYLE[m][2] for m in summ.index])
    summ.to_csv(out / "solver_summary.csv")
    fmt = {c: (lambda v: "--" if pd.isna(v) else f"{v:.1e}")
           for c in ["err_max", "err_median", "residual_max", "inv_drift_max", "cond_max"]}
    fmt["ms_median"] = lambda v: f"{v:.3f}"
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(summ.to_string())

    # error round after round (median and max over runs)
    g = df.groupby(["method", "round"]).err_ref.agg(["median", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for m, (color, marker, name) in STYLE.items():
        s = g[g.method == m].sort_values("round")
        if s.empty:
            continue
        ax.plot(s["round"], s["median"].clip(lower=1e-18), color=color, marker=marker, markersize=3.5,
                linewidth=1.8, label=name)
        ax.fill_between(s["round"], s["median"].clip(lower=1e-18), s["max"].clip(lower=1e-18),
                        color=color, alpha=0.12, linewidth=0)
    if (g["max"] > 0).any():
        ax.set_yscale("log")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Relative error of W\n(median, band: max over runs)")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(out / "fig_solver_error_by_round.png")
    fig.savefig(out / "fig_solver_error_by_round.pdf")
    plt.close(fig)

    t = df.groupby("method").time_ms.median().reindex([m for m in STYLE if m in set(df.method)])
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.barh([STYLE[m][2] for m in t.index], t.values, color=[STYLE[m][0] for m in t.index])
    for i, v in enumerate(t.values):
        ax.text(v, i, f" {v:.2f} ms", va="center", fontsize=7.5)
    ax.set_xlabel("Median time per global update (ms)")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig_solver_time.png")
    fig.savefig(out / "fig_solver_time.pdf")
    plt.close(fig)
    print(f"\n[solvers] results in {out}")


if __name__ == "__main__":
    main()
