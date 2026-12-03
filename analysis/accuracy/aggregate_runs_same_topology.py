#!/usr/bin/env python3
"""
Aggregates the N independent runs (run_1..run_{n_runs}) of a single
topology (flat or hierarchical) into mean ± std per round, per algorithm.
"""

import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

# Project root is one level up from this file's directory
ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode

# ---------------------------------------------------------------------------
# Plot appearance
# ---------------------------------------------------------------------------

# Name used in the plots for the (personalized) proposed method
FEDDELTAVAR_LABEL = "FedDeltaVAR"

# Draw the legend inside the metrics figure as well (False: only the separate legend file)
SHOW_LEGEND_IN_PLOT = False

FEDDELTAVAR_VERSION = "global"   # "global", "personalized" or "both"

# Fixed style per algorithm, so every dataset/figure uses the same colours,
# markers and line styles, and the standalone legend matches the curves.
# Order of this dict = order in the legend.
ALG_STYLES = {
    "Cent":        dict(color="#1f9bff", linestyle="-",  marker="o", linewidth=1.8, markersize=6),
    "CentLSTM":    dict(color="#2e8b3c", linestyle="-",  marker="s", linewidth=3.0, markersize=6),
    FEDDELTAVAR_LABEL: dict(color="#22ee22", linestyle="--", marker="^", linewidth=1.8, markersize=6),
    "FedAvgGRU":   dict(color="#000000", linestyle=":",  marker="D", linewidth=2.5, markersize=5),
    "FedProxGRU":  dict(color="#e020e0", linestyle="-",  marker="d", linewidth=0.9, markersize=4),
    "FedAvgLSTM":  dict(color="#ffd700", linestyle="--", marker="v", linewidth=1.8, markersize=6),
    "FedProxLSTM": dict(color="#8b1a1a", linestyle="-",  marker="x", linewidth=1.8, markersize=7),
    "FedAvgLinear": dict(color="#ff7f0e", linestyle="-.", marker="P", linewidth=1.8, markersize=6)
}

# Accepted spellings of each algorithm in the CSVs -> canonical plot name
_ALIASES = {
    "cent": "Cent",
    "centlstm": "CentLSTM",
    "fedavggru": "FedAvgGRU",
    "fedgru (fedavg)": "FedAvgGRU",
    "fedproxgru": "FedProxGRU",
    "fedgru (fedprox)": "FedProxGRU",
    "fedavglstm": "FedAvgLSTM",
    "fedlstm (fedavg)": "FedAvgLSTM",
    "fedproxlstm": "FedProxLSTM",
    "fedlstm (fedprox)": "FedProxLSTM",
    "fedavglinear": "FedAvgLinear",
    "fedlinear (fedavg)": "FedAvgLinear",
}


def prepare_algs_for_plot(df_agg: pd.DataFrame) -> pd.DataFrame:
    """
    Plot-only relabelling of the algorithms:
      - the global (non-personalized) FedDeltaVAR is dropped, since it
        coincides with Cent;
      - the personalized variant is renamed to plain FEDDELTAVAR_LABEL;
      - baseline names are mapped to their canonical form (FedAvgGRU, ...).
    Matching is case-insensitive. If no personalized FedDeltaVAR exists, the
    global one is kept and renamed instead.
    """
    if df_agg.empty or "alg" not in df_agg.columns:
        return df_agg

    names = df_agg["alg"].astype(str)
    norm = names.str.strip().str.lower()

    is_fdv = norm.str.startswith("feddeltavar")
    is_pers = is_fdv & norm.str.contains("pers")
    is_global = is_fdv & ~is_pers

    df_out = df_agg.copy()
    if is_pers.any():
        df_out = df_out.loc[~is_global].copy()
        df_out.loc[is_pers[~is_global], "alg"] = FEDDELTAVAR_LABEL
    else:
        df_out.loc[is_global, "alg"] = FEDDELTAVAR_LABEL

    df_out["alg"] = df_out["alg"].astype(str).map(
        lambda a: _ALIASES.get(a.strip().lower(), a)
    )
    return df_out

def select_feddeltavar(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """
    Keeps the global FedDeltaVAR, the personalized one, or both.
    """
    if version == "both":
        return df
    norm = df["alg"].astype(str).str.strip().str.lower()
    is_fdv = norm.str.startswith("feddeltavar")
    is_pers = is_fdv & norm.str.contains("pers")
    if version == "personalized":
        if not is_pers.any():
            return df
        return df.loc[~(is_fdv & ~is_pers)].reset_index(drop=True)
    return df.loc[~is_pers].reset_index(drop=True)   # "global"


def _alg_order(alg_names) -> list[str]:
    """
    Known algorithms in ALG_STYLES order, unknown ones appended.
    """
    known = [a for a in ALG_STYLES if a in alg_names]
    unknown = sorted(a for a in alg_names if a not in ALG_STYLES)
    return known + unknown


def _legend_handles(alg_names: list[str]) -> list[Line2D]:
    handles = []
    for alg in alg_names:
        style = ALG_STYLES.get(alg, {})
        handles.append(Line2D([0], [0], label=alg, **style))
    return handles


def save_legend(alg_names: list[str], out_base: Path) -> None:
    """
    Standalone one-row legend, to place above a figure with several panels.
    """
    handles = _legend_handles(alg_names)
    fig = plt.figure(figsize=(1.9 * len(handles), 0.6))
    fig.legend(
        handles=handles,
        loc="center",
        ncol=len(handles),
        frameon=True,
        fontsize=11,
        handlelength=2.8,
        columnspacing=2.0,
    )
    for ext in ("pdf", "png"):
        path = out_base.with_suffix(f".{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=200)
        print(f"[aggregate_runs] Legend saved to {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Data loading and aggregation
# ---------------------------------------------------------------------------

def load_all_runs(mode_dir: Path, n_runs: int, filename: str, mode: str, extra_filename: str = None) -> pd.DataFrame:
    """
    Reads global_results/<filename> from every run_1..run_{n_runs} under
    mode_dir, tagging each row with its run index. If extra_filename is
    given (e.g. centralized_per_round_metrics.csv), its rows are
    concatenated in too — same schema (round, alg, metrics), so
    centralized baselines get aggregated across runs exactly like the
    federated algorithms.
    """
    rows = []
    for run_idx in range(1, n_runs + 1):
        run_dir = mode_dir / f"run_{run_idx}" / "global_results"

        csv_path = run_dir / filename
        if not csv_path.exists():
            print(f"[aggregate_runs] run_{run_idx}: missing {filename}, skipping")
        else:
            df = pd.read_csv(csv_path)
            if "n_test" in df.columns:
                idx = df.groupby(["round", "alg"])["n_test"].idxmax()
                df = df.loc[idx].reset_index(drop=True)
            df["run"] = run_idx
            rows.append(df)

        if extra_filename is not None:
            extra_path = run_dir / extra_filename
            if extra_path.exists():
                df_extra = pd.read_csv(extra_path)
                if not df_extra.empty:
                    df_extra["run"] = run_idx
                    rows.append(df_extra)

    if not rows:
        return pd.DataFrame()

    all_df = pd.concat(rows, ignore_index=True)
    all_df["mode"] = mode
    return all_df

def aggregate_mean_std(df: pd.DataFrame, metric_names: list[str]) -> pd.DataFrame:
    """
    Computes mean and std across runs, for each (round, alg) pair.
    """
    if df.empty:
        return pd.DataFrame()

    agg_funcs = {m: ["mean", "std"] for m in metric_names}
    grouped = df.groupby(["round", "alg"]).agg(agg_funcs)
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()
    grouped["round"] = grouped["round"].astype(int)
    return grouped


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_mean_std(df_agg: pd.DataFrame, metric_names: list[str], metric_titles: list[str], out_path: Path) -> list[str]:
    """
    One subplot per metric, one line (+ shaded std band) per algorithm.
    Saves PNG and PDF (same base name as out_path). Returns the plotted
    algorithm names in legend order.
    """
    df_agg = prepare_algs_for_plot(df_agg)
    algs = _alg_order(df_agg["alg"].unique())

    # Rounds are shown 1-indexed: if the CSVs store them from 0, shift by one
    df_agg = df_agg.copy()
    if df_agg["round"].min() == 0:
        df_agg["round"] = df_agg["round"] + 1
    max_round = int(df_agg["round"].max())
    x_ticks = [1] + [r for r in range(5, max_round + 1, 5)]

    n_rows = len(metric_names)
    fig, axes = plt.subplots(n_rows, 1, figsize=(5, 5 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    for ax in axes:
        ax.set_box_aspect(1)

    # Metrics with a natural [0,1] range get a fixed y-axis
    FIXED_RANGE_METRICS = {"r2"}

    for ax, metric, metric_title in zip(axes, metric_names, metric_titles):
        for alg_name in algs:
            group = df_agg[df_agg["alg"] == alg_name].sort_values("round")
            mean = group[f"{metric}_mean"]
            std = group[f"{metric}_std"].fillna(0)
            style = ALG_STYLES.get(alg_name, {})
            line, = ax.plot(group["round"], mean, label=alg_name,
                            **(style or {"marker": "o"}))
            ax.fill_between(group["round"], mean - std, mean + std,
                            alpha=0.2, color=line.get_color())

        ax.set_ylabel(metric_title)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(x_ticks)
        ax.set_xlim(0.5, max_round + 0.5)

        if metric in FIXED_RANGE_METRICS:
            ax.set_ylim(0, 1)

    axes[-1].set_xlabel("Round")

    if SHOW_LEGEND_IN_PLOT:
        handles, labels = axes[0].get_legend_handles_labels()
        ncol = 2 if len(labels) >= 3 else len(labels)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=ncol, fontsize=9)
    else:
        fig.tight_layout()

    for ext in ("png", "pdf"):
        path = out_path.with_suffix(f".{ext}")
        fig.savefig(path, dpi=100, bbox_inches="tight")
        print(f"[aggregate_runs] Plot saved to {path}")
    plt.close(fig)

    return algs

if __name__ == "__main__":
    cfg = load_yaml_config(CONFIG_PATH)
    dataset = cfg.get("dataset")
    hierarchical = topology_mode(cfg) == "hierarchical"
    n_runs = cfg.get("n_runs", 1)
    mode = "hierarchical" if hierarchical else "flat"

    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]

    mode_dir = dataset_results_dir(task_type, dataset_name) / mode
    out_dir = mode_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix = "hierarchical" if hierarchical else "flat"

    filename = f"global_metrics.csv"
    metric_names = ["rmse", "mae", "r2"]
    metric_titles = ["RMSE", "MAE", "R2"]
    label = "regression"

    raw = load_all_runs(mode_dir, n_runs, filename, mode, extra_filename="centralized_per_round_metrics.csv")
    if raw.empty:
        print(f"[aggregate_runs] No data found across {n_runs} run(s) for mode='{mode}'")
        sys.exit(0)

    raw = select_feddeltavar(raw, FEDDELTAVAR_VERSION)

    n_runs_found = raw["run"].nunique()
    print(f"[aggregate_runs] Aggregating {n_runs_found}/{n_runs} run(s) for dataset={dataset_name} ({mode})")

    agg = aggregate_mean_std(raw, metric_names)

    # The global FedDeltaVAR is kept in the CSV only if KEEP_GLOBAL_FEDDELTAVAR is True.
    out_csv = out_dir / f"aggregated_metrics.csv"
    agg.to_csv(out_csv, index=False)
    print(f"[aggregate_runs] Mean/std CSV saved to {out_csv}")
    print("\n" + agg.to_string(index=False))

    plotted_algs = plot_mean_std(
        agg, metric_names, metric_titles, out_dir / "aggregated_metrics.png"
    )
    save_legend(plotted_algs, out_dir / "legend")
