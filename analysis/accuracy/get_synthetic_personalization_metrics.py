#!/usr/bin/env python3
"""
Personalization vs. node heterogeneity (suite fault_experiments/suites/heterogeneity.yaml).

    python analysis/accuracy/get_synthetic_personalization_metrics.py    # last 5 windows
    python analysis/accuracy/get_synthetic_personalization_metrics.py --last-k 1

For every heterogeneity level (experiments H0, H0.05, ...), compares the personalized
FedDeltaVAR with the global one node by node, as get_personalization_metrics.py does
(same last-K windows, same R² exclusions, Wilcoxon signed-rank on the paired per-node
values), pooling the nodes of all seeds. Results go to resources/<task_type>/heterogeneity/analysis/.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, OUTPUT_BASE
from analysis.accuracy.get_personalization_metrics import (
    load_all_metrics, select_last_k_windows, find_invalid_r2_cases, paired_comparison, summarize,
)

PERS = "FedDeltaVAR (Personalization)"
GLOBAL = "FedDeltaVAR"


def load_level(exp_dir: Path) -> pd.DataFrame:
    """Metrics of every seed of one experiment; each seed's run is labelled seed<k>."""
    frames = []
    for seed_dir in sorted(exp_dir.glob("seed_*")):
        for mode_dir in sorted(p for p in seed_dir.glob("*/*") if p.is_dir() and any(p.glob("run_*"))):
            df = load_all_metrics(mode_dir, [PERS, GLOBAL])
            if df.empty:
                continue
            df["run"] = seed_dir.name
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def level_of(name: str) -> float | None:
    m = re.fullmatch(r"H([0-9.]+)", name)
    return float(m.group(1)) if m else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--last-k", type=int, default=5)
    ap.add_argument("--results", type=Path, default=None,
                    help="suite folder (default: resources/<task_type>/heterogeneity)")
    args = ap.parse_args()
    K = max(1, args.last_k)

    if args.results is None:
        cfg = load_yaml_config(CONFIG_PATH)
        ds = cfg["dataset"][next(iter(cfg["dataset"]))]
        args.results = OUTPUT_BASE / ds["task_type"] / "heterogeneity"
    root = args.results
    levels = sorted(((level_of(p.name), p) for p in root.iterdir() if p.is_dir() and level_of(p.name) is not None),
                    key=lambda t: t[0]) if root.exists() else []
    if not levels:
        sys.exit(f"[heterogeneity] no H<value> experiment folders under {root}")

    rows = []
    for h, exp_dir in levels:
        metrics = load_level(exp_dir)
        if metrics.empty or not {PERS, GLOBAL} <= set(metrics["alg"]):
            print(f"[heterogeneity] {exp_dir.name}: no runs with both {GLOBAL!r} and {PERS!r}, skipped")
            continue
        windows = select_last_k_windows(metrics, [PERS, GLOBAL], K)
        invalid = find_invalid_r2_cases(windows)
        paired, _ = paired_comparison(windows, invalid, PERS, GLOBAL)
        s_glob = summarize(windows[windows["alg"] == GLOBAL], invalid)
        s_pers = summarize(windows[windows["alg"] == PERS], invalid)
        paired.insert(0, "heterogeneity", h)
        paired.insert(1, "seeds", metrics["run"].nunique())
        # median [IQR] over node-run observations of each version, per metric (get_personalization_metrics.py)
        for key, name in (("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R²")):
            m = paired["metric"] == name
            for tag, s in (("global", s_glob), ("personalized", s_pers)):
                paired.loc[m, f"{tag}_median"] = s[f"{key}_median"]
                paired.loc[m, f"{tag}_q1"] = s[f"{key}_q1"]
                paired.loc[m, f"{tag}_q3"] = s[f"{key}_q3"]
        rows.append(paired)

    out = pd.concat(rows, ignore_index=True)
    out.insert(2, "last_k", K)
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / f"heterogeneity_personalization_last{K}.csv"
    out.to_csv(csv, index=False)
    pd.set_option("display.width", 250)
    print(f"\n[heterogeneity] {PERS} vs. {GLOBAL}, node by node, last {K} window(s)\n")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\n[heterogeneity] Saved to {csv}")

    # figure: median relative change of RMSE and share of improved nodes vs. heterogeneity
    r = out[out["metric"] == "RMSE"].sort_values("heterogeneity")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(r["heterogeneity"], r["median_rel_change_pct"], marker="o", color="#2a6f97")
    axes[0].axhline(0, color="#888888", lw=0.8)
    axes[0].set_xlabel("Node heterogeneity")
    axes[0].set_ylabel("Median RMSE change (%)\npersonalized vs. global")
    share = 100.0 * r["improved"] / r["nodes"]
    axes[1].plot(r["heterogeneity"], share, marker="o", color="#2a6f97")
    axes[1].axhline(50, color="#888888", lw=0.8, ls="--")
    axes[1].set_xlabel("Node heterogeneity")
    axes[1].set_ylabel("Nodes with lower RMSE (%)")
    axes[1].set_ylim(0, 100)
    for x, y, p in zip(r["heterogeneity"], share, r["wilcoxon_p"]):
        if np.isfinite(p) and p < 0.05:
            axes[1].annotate("*", (x, y), textcoords="offset points", xytext=(0, 6), ha="center")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_heterogeneity_personalization_last{K}.{ext}", dpi=200, bbox_inches="tight")
    print(f"[heterogeneity] Figure saved to {out_dir / f'fig_heterogeneity_personalization_last{K}.png'}")
