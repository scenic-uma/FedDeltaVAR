#!/usr/bin/env python3
"""
Compares communication overhead (bytes sent and network latency) between
the flat and hierarchical topologies, for the same dataset — aggregating
across all N runs (run_1..run_{n_runs}) of each topology into mean ± std,
so the comparison reflects the typical case, not one noisy sample.
"""

import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, dataset_results_dir

# ─────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────

def load_node_latency_data(mode_dir: Path, mode: str, n_runs: int) -> pd.DataFrame:
    """
    Walks every run_1..run_{n_runs} under mode_dir, and every node under
    each run's nodes/ folder, concatenating their network_latency.csv
    into a single DataFrame tagged with mode/run/node — the shared raw
    data every summary view below is built from.
    """
    latency_rows = []

    for run_idx in range(1, n_runs + 1):
        nodes_root = mode_dir / f"run_{run_idx}" / "nodes"
        if not nodes_root.exists():
            print(f"[compare_communication] '{mode}' run_{run_idx}: {nodes_root} not found, skipping")
            continue

        for node_dir in sorted(nodes_root.iterdir()):
            latency_path = node_dir / "results" / "network_latency.csv"
            if latency_path.exists():
                df = pd.read_csv(latency_path)
                df["node"] = node_dir.name
                df["run"] = run_idx
                latency_rows.append(df)
            else:
                print(f"[compare_communication] '{mode}' run_{run_idx}/{node_dir.name}: missing network_latency.csv")

    if not latency_rows:
        print(f"[compare_communication] No data found for mode '{mode}'")
        return pd.DataFrame()

    latency_df = pd.concat(latency_rows, ignore_index=True)
    latency_df["mode"] = mode
    return latency_df


# ─────────────────────────────────────────────────────────────────────────
# View 1 — per-round, per-algorithm total latency, mean ± std across runs
# ─────────────────────────────────────────────────────────────────────────

def summarize_by_alg(latency_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    Per-run system-wide total latency for each (round, alg), then mean ±
    std of that total across runs — the single pair of numbers to
    compare directly between flat and hierarchical.
    """
    if latency_df.empty:
        return pd.DataFrame()

    per_run_totals = (
        latency_df.groupby(["run", "round", "alg"])["latency_ms"]
        .sum()
        .reset_index()
    )

    summary = (
        per_run_totals.groupby(["round", "alg"])["latency_ms"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "total_latency_ms_mean", "std": "total_latency_ms_std"})
    )
    summary["round"] = summary["round"].astype(int)   # keep round as an integer, not a float
    summary["mode"] = mode
    return summary


def plot_by_alg(df_all: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))

    mode_labels = {"flat": "Flat/gossip", "hierarchical": "Hierarchical"}

    for (mode, alg), group in df_all.groupby(["mode", "alg"]):
        group = group.sort_values("round")
        label = f"{alg} ({mode_labels.get(mode, mode)})"
        mean = group["total_latency_ms_mean"]
        std = group["total_latency_ms_std"].fillna(0)
        ax.plot(group["round"], mean, marker="o", label=label)
        ax.fill_between(group["round"], mean - std, mean + std, alpha=0.15)

    ax.set_xlabel("Round")
    ax.set_ylabel("Total latency (ms), system-wide\n(mean ± std across runs)")
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    handles, labels = ax.get_legend_handles_labels()
    ncol = min(2, len(labels))

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=ncol, fontsize=9)

    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"[compare_communication] By-algorithm totals plot saved to {out_path}")


# ─────────────────────────────────────────────────────────────────────────
# View 2 — fine-grained (bytes / total latency), mean ± std, per algorithm
# ─────────────────────────────────────────────────────────────────────────

def summarize_fine_grained_by_alg(latency_df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    Per-run totals (bytes, latency) for each (round, alg), then mean ±
    std across runs — needed to produce one comparison figure per
    algorithm, so a hierarchical advantage that holds for one algorithm
    but not another isn't averaged away in a combined view.
    """
    if latency_df.empty:
        return pd.DataFrame()

    per_run_totals = (
        latency_df.groupby(["run", "round", "alg"])
        .agg(total_bytes=("size_bytes", "sum"), total_latency_ms=("latency_ms", "sum"))
        .reset_index()
    )

    summary = (
        per_run_totals.groupby(["round", "alg"])
        .agg(
            total_bytes_mean=("total_bytes", "mean"),
            total_bytes_std=("total_bytes", "std"),
            total_latency_ms_mean=("total_latency_ms", "mean"),
            total_latency_ms_std=("total_latency_ms", "std"),
        )
        .reset_index()
    )
    summary["round"] = summary["round"].astype(int)   # keep round as an integer, not a float
    summary["mode"] = mode
    return summary


def plot_comparison_per_algorithm(df_all: pd.DataFrame, out_dir: Path) -> list[Path]:
    """
    Produces one figure per algorithm (bytes / total latency, mean ±
    std band), each comparing flat vs hierarchical directly. Saved
    under out_dir/algs/, one file per algorithm.
    """
    algs_dir = out_dir / "algs"
    algs_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for alg_name, alg_group in df_all.groupby("alg"):
        fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

        for mode, group in alg_group.groupby("mode"):
            group = group.sort_values("round")

            bytes_mean = group["total_bytes_mean"]
            bytes_std = group["total_bytes_std"].fillna(0)
            axes[0].plot(group["round"], bytes_mean, marker="o", label=mode)
            axes[0].fill_between(group["round"], bytes_mean - bytes_std, bytes_mean + bytes_std, alpha=0.15)

            lat_mean = group["total_latency_ms_mean"]
            lat_std = group["total_latency_ms_std"].fillna(0)
            axes[1].plot(group["round"], lat_mean, marker="o", label=mode)
            axes[1].fill_between(group["round"], lat_mean - lat_std, lat_mean + lat_std, alpha=0.15)

        axes[0].set_ylabel("Total bytes sent\n(system-wide, mean ± std)")
        axes[1].set_ylabel("Total latency (ms)\n(system-wide, mean ± std)")
        axes[1].set_xlabel("Round")

        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        handles, labels = axes[0].get_legend_handles_labels()
        ncol = min(4, len(labels))
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=ncol, fontsize=9)
        fig.tight_layout(rect=[0, 0, 1, 0.92])

        safe_name = alg_name.replace(" ", "_").replace("(", "").replace(")", "")
        out_path = algs_dir / f"{safe_name}.png"
        fig.savefig(out_path, dpi=100)
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"[compare_communication] Per-algorithm plot saved to {out_path}")

    return saved_paths


# ─────────────────────────────────────────────────────────────────────────
# View 3 — within one topology, compare all algorithms against each other
# ─────────────────────────────────────────────────────────────────────────

def plot_algorithms_within_mode(df_all: pd.DataFrame, out_dir: Path) -> list[Path]:
    """
    For each mode (flat, hierarchical) separately, plots every algorithm
    active in that mode on the same figure (bytes / total latency, mean
    ± std band) — answers "within this topology, which algorithm
    communicates the most?", as opposed to the flat-vs-hierarchical
    comparisons above.
    """
    within_dir = out_dir / "within_topology"
    within_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = []

    for mode, mode_group in df_all.groupby("mode"):
        fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

        for alg_name, group in mode_group.groupby("alg"):
            group = group.sort_values("round")

            bytes_mean = group["total_bytes_mean"]
            bytes_std = group["total_bytes_std"].fillna(0)
            axes[0].plot(group["round"], bytes_mean, marker="o", label=alg_name)
            axes[0].fill_between(group["round"], bytes_mean - bytes_std, bytes_mean + bytes_std, alpha=0.15)

            lat_mean = group["total_latency_ms_mean"]
            lat_std = group["total_latency_ms_std"].fillna(0)
            axes[1].plot(group["round"], lat_mean, marker="o", label=alg_name)
            axes[1].fill_between(group["round"], lat_mean - lat_std, lat_mean + lat_std, alpha=0.15)

        axes[0].set_ylabel("Total bytes sent\n(system-wide, mean ± std)")
        axes[1].set_ylabel("Total latency (ms)\n(system-wide, mean ± std)")
        axes[1].set_xlabel("Round")

        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        handles, labels = axes[0].get_legend_handles_labels()
        ncol = min(4, len(labels))
        n_legend_rows = -(-len(labels) // ncol)  # ceil division, for spacing when wrapping
        fig.suptitle(f"Communication overhead per round — algorithm comparison ({mode})")
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=ncol, fontsize=9)
        top_margin = 0.92 - 0.03 * (n_legend_rows - 1)
        fig.tight_layout(rect=[0, 0, 1, top_margin])

        out_path = within_dir / f"{mode}.png"
        fig.savefig(out_path, dpi=100)
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"[compare_communication] Within-mode algorithm comparison saved to {out_path}")

    return saved_paths


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_yaml_config(ROOT_PATH / "config.yaml")
    dataset = cfg.get("dataset")
    n_runs = cfg.get("n_runs", 1)
    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]

    base_dir = dataset_results_dir(task_type, dataset_name)
    out_dir = base_dir / "communication_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_by_mode = {}
    for mode in ("flat", "hierarchical"):
        mode_dir = base_dir / mode
        if not mode_dir.exists():
            print(f"[compare_communication] '{mode}' folder not found at {mode_dir}, skipping")
            continue
        latency_df = load_node_latency_data(mode_dir, mode, n_runs)
        if not latency_df.empty:
            raw_by_mode[mode] = latency_df

    if len(raw_by_mode) < 2:
        print(f"[compare_communication] Need both 'flat' and 'hierarchical' data to compare. Found: {list(raw_by_mode) or 'none'}")
        sys.exit(0)

    # --- View 1: per-round, per-algorithm totals, mean ± std across runs ---
    by_alg_totals = pd.concat(
        [summarize_by_alg(df, mode) for mode, df in raw_by_mode.items()],
        ignore_index=True,
    )
    by_alg_totals.to_csv(out_dir / "by_alg_totals.csv", index=False)
    print(f"[compare_communication] By-algorithm totals CSV saved to {out_dir / 'by_alg_totals.csv'}")
    print("\n" + by_alg_totals.to_string(index=False))
    plot_by_alg(by_alg_totals, out_dir / "by_alg_totals.png")

    # --- View 2: fine-grained, one figure per algorithm, mean ± std ---
    fine_grained_by_alg = pd.concat(
        [summarize_fine_grained_by_alg(df, mode) for mode, df in raw_by_mode.items()],
        ignore_index=True,
    )
    fine_grained_by_alg.to_csv(out_dir / "fine_grained_by_alg.csv", index=False)
    print(f"[compare_communication] Fine-grained per-alg CSV saved to {out_dir / 'fine_grained_by_alg.csv'}")
    plot_comparison_per_algorithm(fine_grained_by_alg, out_dir)

    # --- View 3: within each topology, compare algorithms against each other ---
    plot_algorithms_within_mode(fine_grained_by_alg, out_dir)

    print(f"\n[compare_communication] All outputs saved under {out_dir}")