#!/usr/bin/env python3
"""
Communication tables of the dataset active in config.yaml: data volume and message
latency per round for every algorithm, and their ratios to FedDeltaVAR.
Run communication_analysis.py first: it gathers the per-round values used here.
"""

import sys
import pandas as pd
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir

METHODS_MODE = "hierarchical"  # change to "flat" if that's the one to report

# The reference method is the personalized FedDeltaVAR, detected by name
# (case-insensitive: starts with "feddeltavar" and contains "pers"). It is the
# reference for the ratios and reductions; the global variant is left out of
# the comparison of all algorithms. It is labelled REF_LABEL in the outputs.
REF_LABEL = "FedDeltaVAR"

# Units and rounding
BYTES_PER_MB = 1_000_000   # decimal MB; use 1024 ** 2 for MiB
MB_DECIMALS = 2
MS_PER_S = 1000
S_DECIMALS = 1

# column in the CSV -> (short name used in the output tables, converter)
METRICS = {
    "total_bytes_mean":      ("MB",        lambda v: round(v / BYTES_PER_MB, MB_DECIMALS)),
    "total_latency_ms_mean": ("latency_s", lambda v: round(v / MS_PER_S, S_DECIMALS)),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_read_csv(path: Path) -> pd.DataFrame | None:
    """
    pd.read_csv raises EmptyDataError (not FileNotFoundError) when a
    file EXISTS but has 0 bytes — e.g. left behind by an earlier
    interrupted run. Caught here and reported clearly, with the exact
    path named, instead of a raw pandas traceback.
    """
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(f"[topology_comm_table] {path} exists but is EMPTY (0 bytes) — delete it and re-run")
        return None


def _is_feddeltavar(alg: str) -> bool:
    return str(alg).strip().lower().startswith("feddeltavar")


def _is_personalized(alg: str) -> bool:
    return _is_feddeltavar(alg) and "pers" in str(alg).lower()


def find_reference_alg(df: pd.DataFrame) -> str | None:
    """
    Exact name of the FedDeltaVAR row to use as reference.
    Prefers the personalized variant; if the CSV only has a single
    FedDeltaVAR row (e.g. datasets run only for the communication study),
    that row is used instead.
    """
    algs = df["alg"].unique()
    candidates = sorted({a for a in algs if _is_personalized(a)})
    if not candidates:
        candidates = sorted({a for a in algs if _is_feddeltavar(a)})
        if not candidates:
            print("[topology_comm_table] no FedDeltaVAR rows found in the CSV")
            return None
        print(f"[topology_comm_table] no personalized variant in the CSV; using {candidates[0]!r}")
    if len(candidates) > 1:
        print(f"[topology_comm_table] several candidates found {candidates}; using {candidates[0]!r}")
    return candidates[0]


def _convert(value, metric_col):
    if value is None or pd.isna(value):
        return None
    return METRICS[metric_col][1](value)


def _reduction_pct(new, old):
    """Saving of `new` with respect to `old`, in %."""
    if new is None or old is None or pd.isna(new) or pd.isna(old) or old == 0:
        return None
    return round(100 * (1 - new / old), 1)


def _ratio(value, ref):
    if value is None or ref is None or pd.isna(value) or pd.isna(ref) or ref == 0:
        return None
    return round(value / ref, 1)


def totals(df: pd.DataFrame) -> pd.DataFrame:
    """Sum of every metric over all rounds, per (mode, alg). Raw units."""
    present = [c for c in METRICS if c in df.columns]
    missing = [c for c in METRICS if c not in df.columns]
    if missing:
        print(f"[topology_comm_table] columns not found in CSV, skipped: {missing}")
    return df.groupby(["mode", "alg"])[present].sum()


def keep_algs(alg_names, ref_alg):
    """All algorithms except the non-personalized FedDeltaVAR variant(s)."""
    return [a for a in alg_names if not (_is_feddeltavar(a) and a != ref_alg)]


def label(alg, ref_alg):
    return REF_LABEL if alg == ref_alg else alg

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = load_yaml_config(CONFIG_PATH)
    dataset = cfg.get("dataset")
    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]

    # Saved into the SAME communication_comparison/ folder that this dataset's own
    # fine_grained_by_alg.csv already lives in (an existing folder on disk)
    out_dir = dataset_results_dir(task_type, dataset_name) / "communication_comparison"
    csv_path = out_dir / "fine_grained_by_alg.csv"
    TOPOLOGY_PATH = out_dir / "comm_feddeltavar_flat_vs_hier.csv"
    METHODS_PATH  = out_dir / "comm_all_algs.csv"
    REDUCTION_PATH = out_dir / "comm_all_algs_flat_vs_hier.csv"

    print(f"[topology_comm_table] active dataset: {dataset_name} ({task_type})")
    print(f"[topology_comm_table] reading {csv_path}")

    if not csv_path.exists():
        print(f"[topology_comm_table] not found — run communication_analysis.py for this dataset first")
        sys.exit(0)

    df = safe_read_csv(csv_path)
    if df is None or df.empty:
        sys.exit(0)

    ref_alg = find_reference_alg(df)
    if ref_alg is None:
        sys.exit(0)
    print(f"[topology_comm_table] reference method: {ref_alg!r} (reported as {REF_LABEL!r})")

    tot = totals(df)
    metric_cols = list(tot.columns)
    modes = set(tot.index.get_level_values("mode"))

    def get(mode, alg, col):
        try:
            return tot.loc[(mode, alg), col]
        except KeyError:
            return None

    # ---------- Table A: FedDeltaVAR (personalized), flat vs hierarchical ----------
    row_a = {"dataset": dataset_name}
    for col in metric_cols:
        short = METRICS[col][0]
        flat_v, hier_v = get("flat", ref_alg, col), get("hierarchical", ref_alg, col)
        row_a[f"flat_{short}"] = _convert(flat_v, col)
        row_a[f"hierarchical_{short}"] = _convert(hier_v, col)
        row_a[f"{short}_reduction_flat_to_hier_pct"] = _reduction_pct(hier_v, flat_v)
    table_a = pd.DataFrame([row_a])
    table_a.to_csv(TOPOLOGY_PATH, index=False)

    print(f"\n=== Table A: FedDeltaVAR, flat vs hierarchical ({dataset_name}) ===")
    print(table_a.to_string(index=False))

    # ---------- Table B: every algorithm, within MODE_FOR_TABLE_B ----------
    if METHODS_MODE not in modes:
        print(f"[topology_comm_table] no rows for mode={METHODS_MODE!r}; Table B skipped")
        table_b = pd.DataFrame()
    else:
        algs_b = keep_algs(tot.loc[METHODS_MODE].index, ref_alg)
        rows_b = []
        for alg in algs_b:
            row = {"dataset": dataset_name, "alg": label(alg, ref_alg)}
            for col in metric_cols:
                short = METRICS[col][0]
                v, ref_v = get(METHODS_MODE, alg, col), get(METHODS_MODE, ref_alg, col)
                row[short] = _convert(v, col)
                # Ratio: how many times FedDeltaVAR's value this method needs.
                # Reduction: saving achieved by FedDeltaVAR with respect to this method.
                row[f"{short}_ratio_vs_feddeltavar"] = _ratio(v, ref_v)
                row[f"{short}_reduction_by_feddeltavar_pct"] = (
                    None if alg == ref_alg else _reduction_pct(ref_v, v))
            rows_b.append(row)
        table_b = pd.DataFrame(rows_b).sort_values(METRICS[metric_cols[0]][0]).reset_index(drop=True)
        table_b.to_csv(METHODS_PATH, index=False)

        print(f"\n=== Table B: all algorithms, mode={METHODS_MODE} ({dataset_name}) ===")
        print(table_b.to_string(index=False))

    # ---------- Table C: every algorithm, flat vs hierarchical ----------
    if {"flat", "hierarchical"} <= modes:
        algs_c = keep_algs(sorted(set(tot.index.get_level_values("alg"))), ref_alg)
        rows_c = []
        for alg in algs_c:
            row = {"dataset": dataset_name, "alg": label(alg, ref_alg)}
            for col in metric_cols:
                short = METRICS[col][0]
                flat_v, hier_v = get("flat", alg, col), get("hierarchical", alg, col)
                row[f"flat_{short}"] = _convert(flat_v, col)
                row[f"hierarchical_{short}"] = _convert(hier_v, col)
                row[f"{short}_reduction_flat_to_hier_pct"] = _reduction_pct(hier_v, flat_v)
            rows_c.append(row)
        table_c = pd.DataFrame(rows_c)
        # FedDeltaVAR first, then the rest by data volume
        first_short = METRICS[metric_cols[0]][0]
        table_c["_is_ref"] = table_c["alg"] != REF_LABEL
        table_c = (table_c.sort_values(["_is_ref", f"hierarchical_{first_short}"])
                          .drop(columns="_is_ref").reset_index(drop=True))
        table_c.to_csv(REDUCTION_PATH, index=False)

        print(f"\n=== Table C: all algorithms, flat vs hierarchical ({dataset_name}) ===")
        print(table_c.to_string(index=False))
    else:
        print("[topology_comm_table] flat and hierarchical not both present; Table C skipped")

    print(f"\n[topology_comm_table] Saved to:\n  {TOPOLOGY_PATH}\n  {METHODS_PATH}\n  {REDUCTION_PATH}")
