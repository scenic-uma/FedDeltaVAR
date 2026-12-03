#!/usr/bin/env python3
"""
Numerical accuracy and stability of the incremental SMW update used by FedDeltaVAR.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.linalg import cho_factor, cho_solve, LinAlgError
from algorithms.federated.models.FedDeltaVAR import FedDeltaVAR
from settings.config import OUTPUT_BASE

# Reference categorical palette (fixed order) and text tokens, light mode
METHOD_STYLE = {
    "smw_legacy":       ("#2a78d6", "o", "SMW"),
    "smw_fixed":        ("#6250d6", "v", "SMW fixed"),
    "cholesky":         ("#1baf7a", "s", "Cholesky"),
    "cholesky_refined": ("#eb6834", "D", "Cholesky + refinement"),
    "inverse":          ("#9a9893", "x", "explicit inverse"),
}
TXT2, GRID = "#52514e", "#e6e4df"
plt.rcParams.update({
    "font.size": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": TXT2,
    "xtick.color": TXT2, "ytick.color": TXT2, "legend.frameon": False,
    "lines.linewidth": 1.8, "savefig.dpi": 200, "savefig.bbox": "tight",
})

# =============================================================== data streams
def synthetic_stream(n_clients=12, rounds=150, q=56, batch=(200, 300), collinearity=None, seed=0):
    """
    Yields, for every round, the list of per-client (X, y) batches (X without intercept).
    collinearity=delta makes half of the columns copies of the other half plus
    noise of scale delta: the smaller delta, the worse conditioned X^T X.
    """
    rng = np.random.default_rng(seed)
    d = q - 1
    w_true = rng.normal(size=d)
    mix = rng.normal(size=(d, d)) * 0.3 + np.eye(d)
    for _ in range(rounds):
        out = []
        for c in range(n_clients):
            n = int(rng.integers(batch[0], batch[1] + 1))
            Z = rng.normal(size=(n, d)) @ mix + 0.5 * c / n_clients   # heterogeneous clients
            if collinearity is not None:
                h = d // 2
                Z[:, h:2 * h] = Z[:, :h] + collinearity * rng.normal(size=(n, h))
            y = Z @ w_true + 0.3 * rng.normal(size=n)
            out.append((Z, y))
        yield out

KNOWN_TARGETS = {
    "PRSA": "PM2.5", 
    "SDWPF": "Patv", 
    "STOCK-MARKET": "open",
    "WIND_FARM": "Prod_LatestAvg_TotActPwr",
}

def real_stream(dataset: str, lookback=5, batch=(200, 300), seed=0, max_rounds=None,
                target: str | None = None, n_nodes: int | None = None):
    """
    Same stream the federation sees: every client reads its training series
    sequentially in batches of 200-300 rows and turns them into lag windows
    (multivariable mode: the target's own lags are not features, like the nodes do).
    The cleaned dataset is taken from .partition_cache/ when available.
    """
    from settings.config import load_yaml_config, CONFIG_PATH
    from settings import partition_cache
    from settings.data import get_specific_time_series_dataset

    cfg = load_yaml_config(CONFIG_PATH)
    dcfg = (cfg.get("dataset") or {}).get(dataset) or {}
    target = target or dcfg.get("variable_target") or KNOWN_TARGETS.get(dataset)
    if target is None:
        raise SystemExit(f"Unknown target for {dataset}: pass --target")
    # same n_nodes as the federated runs, so the cleaned dataset comes from .partition_cache/
    n_nodes = n_nodes or cfg.get("n_nodes")
    print(f"[data] {dataset}: target={target}, clients={n_nodes} (loading; first time can take minutes)",
          flush=True)
    params = {"dataset_name": dataset, "task_type": "regression",
              "target": target, "n_nodes": n_nodes, "test_horizon": cfg.get("test_horizon")}
    data, _ = partition_cache.cached(params, lambda: get_specific_time_series_dataset(
        dataset_name=dataset, task_type="regression", n_nodes=n_nodes, variable_target=target,
        test_horizon=cfg.get("test_horizon"), verbose=False))

    rng = np.random.default_rng(seed)
    series = []
    for _, split in data.items():
        df = split["train"]
        feats = [c for c in df.columns if c != target]
        series.append((df[feats].to_numpy(float), df[target].to_numpy(float)))
    cursors = [0] * len(series)
    r = 0
    while True:
        out = []
        for i, (F, y) in enumerate(series):
            start = cursors[i]
            if start >= len(y):
                continue
            n = int(rng.integers(batch[0], batch[1] + 1))
            end = min(start + n, len(y))
            lo = max(0, start - lookback)
            Fi, yi = F[lo:end], y[lo:end]
            m = len(yi) - lookback
            if m > 0:
                X = np.stack([Fi[k:k + lookback].reshape(-1) for k in range(m)])
                out.append((X, yi[lookback:]))
            cursors[i] = end
        if not out:
            return
        yield out
        r += 1
        if max_rounds and r >= max_rounds:
            return

# =========================================================== high precision
def hp_solve(P: np.ndarray, B: np.ndarray, dps: int = 50) -> np.ndarray:
    """Solution of P w = B in mpmath with `dps` digits (P, B taken as exact)."""
    import mpmath
    mpmath.mp.dps = dps
    w = mpmath.lu_solve(mpmath.matrix(P.tolist()), mpmath.matrix(B.reshape(-1).tolist()))
    return np.array([float(v) for v in w])


# ================================================================== solvers
class Methods:
    """
    Keeps the state of every method across rounds. The SMW variants are the REAL
    FedDeltaVAR class (production code path) configured with each inverse_update mode.
    """

    def __init__(self, q: int, lam: float, ff: float):
        self.q = q
        mk = lambda mode: FedDeltaVAR(n_features=q - 1, lambda_reg=lam, forgetting_factor=ff,  # noqa: E731
                                   compress_symmetric=True, erank_diagnostics=False,
                                   numeric_checks=False, inverse_update=mode, solver_diagnostics=False)
        self.fd = {"smw_legacy": mk("smw_legacy"), "smw_fixed": mk("smw_fixed")}
        self.P = None
        self.B = None

    def update(self, A_round: np.ndarray, B_round: np.ndarray) -> dict:
        res = {}
        # ---------------------------------------------- FedDeltaVAR (legacy and fixed SMW)
        for name, fd in self.fd.items():
            fd.round_terms["A"] += A_round
            fd.round_terms["B"] += B_round.reshape(-1, 1)
            before = fd.inverse_recomputations
            calls = {"n": 0}
            orig_pinv = np.linalg.pinv

            def counting_pinv(M, *a, **k):
                calls["n"] += 1
                return orig_pinv(M, *a, **k)

            np.linalg.pinv = counting_pinv
            t = time.perf_counter()
            try:
                fd.complete_aggregation_round()
            finally:
                np.linalg.pinv = orig_pinv
            fallback = (calls["n"] >= 2) if name == "smw_legacy" else (fd.inverse_recomputations > before)
            res[name] = {"time_ms": 1e3 * (time.perf_counter() - t),
                         "W": np.asarray(fd.global_model).reshape(-1),
                         "Pinv": fd.global_terms["P_inv"], "fallback": fallback}

        # exact P and B as accumulated by the federation (same float64 operations)
        P = self.fd["smw_fixed"].global_terms["P"]
        B = self.fd["smw_fixed"].global_terms["B"].reshape(-1)
        self.P, self.B = P, B

        # ---------------------------------------------- Cholesky solve (+ refinement)
        t = time.perf_counter()
        try:
            c = cho_factor(P, lower=True, check_finite=False)
            W = cho_solve(c, B, check_finite=False)
            ok = True
        except LinAlgError:
            W, ok = np.full(self.q, np.nan), False
        res["cholesky"] = {"time_ms": 1e3 * (time.perf_counter() - t), "W": W, "failed": not ok}
        t = time.perf_counter()
        if ok:
            r = (B.astype(np.longdouble) - P.astype(np.longdouble) @ W.astype(np.longdouble)).astype(float)
            W2 = W + cho_solve(c, r, check_finite=False)
        else:
            W2 = W
        res["cholesky_refined"] = {"time_ms": res["cholesky"]["time_ms"] + 1e3 * (time.perf_counter() - t),
                                   "W": W2, "failed": not ok}

        # ---------------------------------------------- explicit inverse
        t = time.perf_counter()
        try:
            Pinv = np.linalg.inv(P)
        except np.linalg.LinAlgError:
            Pinv = np.full_like(P, np.nan)
        res["inverse"] = {"time_ms": 1e3 * (time.perf_counter() - t), "W": Pinv @ B, "Pinv": Pinv}
        return res


def round_stats(batches) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Sum over clients of A_i = X^T X and B_i = X^T y, X with the intercept column.
    """
    A = B = None
    n = 0
    for X, y in batches:
        Xi = np.hstack([np.ones((X.shape[0], 1)), X])
        a, b = Xi.T @ Xi, Xi.T @ y
        A = a if A is None else A + a
        B = b if B is None else B + b
        n += len(y)
    return A, B, n


def run_stream(stream, lam, ff, label, checkpoints, granularity="round", central_every=None) -> pd.DataFrame:
    """
    Replays a stream and records every metric at the checkpoints.
    """
    rows = []
    methods = None
    all_X, all_y = [], []
    k = 0
    for r, batches in enumerate(stream, start=1):
        units = [[b] for b in batches] if granularity == "node" else [batches]
        for unit in units:
            A, B, n = round_stats(unit)
            if methods is None:
                methods = Methods(A.shape[0], lam, ff)
            res = methods.update(A, B)
            k += 1
            if ff == 1.0:
                all_X.extend(x for x, _ in unit)
                all_y.extend(y for _, y in unit)
            if k not in checkpoints and not (central_every and k % central_every == 0):
                for m, v in res.items():   # timings are always recorded
                    rows.append({"label": label, "lambda": lam, "ff": ff, "update": k, "round": r,
                                 "method": m, "time_ms": v["time_ms"], "fallback": v.get("fallback", False)})
                continue
            P, Bv = methods.P, methods.B
            ref = hp_solve(P, Bv)
            cond = float(np.linalg.cond(P))
            nB = np.linalg.norm(Bv)
            # end-to-end: centralized ridge on all the data at once (lambda added once)
            central = None
            if ff == 1.0:
                Xc = np.hstack([np.ones((sum(len(y) for y in all_y), 1)), np.vstack(all_X)])
                yc = np.concatenate(all_y)
                Pc = Xc.T @ Xc + lam * np.eye(Xc.shape[1])
                central = hp_solve(Pc, Xc.T @ yc)
            for m, v in res.items():
                W = np.asarray(v["W"], float).reshape(-1)
                row = {"label": label, "lambda": lam, "ff": ff, "update": k, "round": r, "method": m,
                       "time_ms": v["time_ms"], "fallback": v.get("fallback", False),
                       "failed": bool(v.get("failed", False)) or not np.isfinite(W).all(),
                       "cond": cond,
                       "err_W": float(np.linalg.norm(W - ref) / max(np.linalg.norm(ref), 1e-300)),
                       "res_rel": float(np.linalg.norm(P @ W - Bv) / max(nB, 1e-300)),
                       "err_central": (float(np.linalg.norm(W - central) / max(np.linalg.norm(central), 1e-300))
                                       if central is not None else np.nan)}
                if "Pinv" in v and v["Pinv"] is not None and np.isfinite(v["Pinv"]).all():
                    Pi = v["Pinv"]
                    row["inv_drift"] = float(np.linalg.norm(P @ Pi - np.eye(P.shape[0])))
                    row["sym_loss"] = float(np.linalg.norm(Pi - Pi.T) / max(np.linalg.norm(Pi), 1e-300))
                rows.append(row)
    return pd.DataFrame(rows)


# ============================================================== experiments
def exp_stream(args, out: Path) -> pd.DataFrame:
    frames = []
    for lam in args.lambdas:
        for ff in args.ffs:
            label = f"{args.dataset or 'synthetic'}"
            if args.dataset:
                stream = real_stream(args.dataset, lookback=args.lookback, max_rounds=args.rounds,
                                     target=args.target, n_nodes=args.n_nodes)
            else:
                stream = synthetic_stream(rounds=args.rounds, q=args.q)
            # dense checkpoints at the start, then log-spaced, then the end
            n_upd = args.rounds * (12 if args.granularity == "node" else 1)
            cps = set(range(1, 6)) | set(np.unique(np.geomspace(1, n_upd, 25).astype(int)).tolist())
            t = time.time()
            df = run_stream(stream, lam, ff, label, cps, granularity=args.granularity)
            # make sure the last update is a checkpoint
            print(f"[stream] {label} lambda={lam:g} ff={ff:g}: {df["update"].max()} updates in {time.time() - t:.0f}s",
                  flush=True)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "stream.csv", index=False)
    return df


def rankdef_stream(rounds=60, q=56, every=10, seed=2):
    """
    Synthetic stream where every `every`-th round only one client contributes,
    with fewer rows than q: the round matrix U is rank deficient. This happens in
    practice at the end of the series, with few active clients, or after failures.
    """
    base = synthetic_stream(rounds=rounds, q=q, seed=seed)
    rng = np.random.default_rng(seed + 1)
    for r, batches in enumerate(base, start=1):
        if r > 1 and r % every == 0:
            X, y = batches[0]
            k = int(rng.integers(q // 4, q // 2))
            yield [(X[:k], y[:k])]
        else:
            yield batches


def exp_rankdef(args, out: Path) -> pd.DataFrame:
    frames = []
    for lam in args.lambdas:
        cps = set(range(1, args.rankdef_rounds + 1))
        df = run_stream(rankdef_stream(rounds=args.rankdef_rounds, q=args.q, every=args.rankdef_every),
                        lam, 1.0, "rank-deficient rounds", cps)
        frames.append(df)
        last = df[(df["update"] == df["update"].max())].set_index("method").err_W
        print(f"[rankdef] lambda={lam:g}: final err_W " +
              ", ".join(f"{k}={v:.1e}" for k, v in last.items()), flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "rank_deficient.csv", index=False)
    return df


def exp_cond(args, out: Path) -> pd.DataFrame:
    frames = []
    for delta in args.collinearity:
        for lam in args.lambdas:
            stream = synthetic_stream(rounds=args.cond_rounds, q=args.q, collinearity=delta, seed=1)
            cps = {args.cond_rounds}
            df = run_stream(stream, lam, 1.0, f"delta={delta:g}", cps)
            df["collinearity"] = delta
            frames.append(df[df["update"] == args.cond_rounds])
            c = df[df["update"] == args.cond_rounds].cond.iloc[0]
            print(f"[cond] collinearity={delta:g} lambda={lam:g}: cond(P)={c:.2e}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "conditioning.csv", index=False)
    return df


def exp_timing(args, out: Path) -> pd.DataFrame:
    rows = []
    for q in args.qs:
        stream = synthetic_stream(n_clients=4, rounds=args.timing_rounds + 1, q=q, batch=(q + 50, q + 100))
        m = None
        for r, batches in enumerate(stream, start=1):
            A, B, _ = round_stats(batches)
            if m is None:
                m = Methods(q, 0.01, 1.0)
            res = m.update(A, B)
            if r == 1:
                continue   # the first round builds the inverse from scratch for every method
            for meth, v in res.items():
                rows.append({"q": q, "method": meth, "time_ms": v["time_ms"]})
        print(f"[timing] q={q} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "timing.csv", index=False)
    return df


def exp_comm(q_values: list[int], out: Path) -> pd.DataFrame:
    rows = []
    for q in q_values:
        full, upper = q * q, q * (q + 1) // 2
        rows.append({"q": q,
                     "contribution_full (A_i, B_i)": full + q,
                     "contribution_upper": upper + q,
                     "saving_contribution_%": 100 * (1 - (upper + q) / (full + q)),
                     "broadcast_P_and_Pinv_upper": 2 * upper + q,
                     "broadcast_P_only_upper": upper + q,
                     "broadcast_W_only": q})
    df = pd.DataFrame(rows)
    df.to_csv(out / "communication.csv", index=False)
    return df

# =================================================================== output
def summarise(stream_df: pd.DataFrame, cond_df: pd.DataFrame | None, timing_df: pd.DataFrame | None,
              out: Path) -> pd.DataFrame:
    acc = stream_df.dropna(subset=["err_W"]) if "err_W" in stream_df else stream_df.iloc[0:0]
    rows = []
    for (label, lam, ff, m), g in acc.groupby(["label", "lambda", "ff", "method"]):
        last = g.sort_values("update").iloc[-1]
        allt = stream_df[(stream_df.label == label) & (stream_df["lambda"] == lam) &
                         (stream_df.ff == ff) & (stream_df.method == m)]
        rows.append({
            "data": label, "lambda": lam, "forgetting": ff, "method": METHOD_STYLE[m][2],
            "updates": int(last["update"]),
            "max err_W": g.err_W.max(), "final err_W": last.err_W,
            "max residual": g.res_rel.max(),
            "final err vs central": last.get("err_central", np.nan),
            "final ||P P^-1 - I||": last.get("inv_drift", np.nan),
            "inverse rebuilds": int(allt.fallback.sum()) if m.startswith("smw") else np.nan,
            "ms / update": allt.time_ms.median(),
            "final cond(P)": last.cond,
        })
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_numerics.csv", index=False)
    return t


def plots(stream_df, cond_df, timing_df, comm_df, out: Path) -> list[Path]:
    made = []
    if stream_df is not None and "err_W" in stream_df:
        acc = stream_df.dropna(subset=["err_W"])
        combos = sorted(acc.groupby(["lambda", "ff"]).groups)
        fig, axes = plt.subplots(2, len(combos), figsize=(3.3 * len(combos), 5.2), squeeze=False, sharex=True)
        for j, (lam, ff) in enumerate(combos):
            g = acc[(acc["lambda"] == lam) & (acc.ff == ff)]
            for m, (color, marker, name) in METHOD_STYLE.items():
                s = g[g.method == m].sort_values("update")
                if s.empty:
                    continue
                axes[0][j].plot(s["update"], s.err_W.clip(lower=1e-17), color=color, marker=marker,
                                markersize=3.5, label=name)
                if "inv_drift" in s and s.inv_drift.notna().any():
                    axes[1][j].plot(s["update"], s.inv_drift.clip(lower=1e-17), color=color, marker=marker,
                                    markersize=3.5, label=name)
            axes[0][j].set_title(f"λ = {lam:g}" + ("" if ff == 1 else f", forgetting {ff:g}"), loc="left")
            for ax in axes[:, j]:
                ax.set_yscale("log")
                ax.set_xscale("log")
            axes[1][j].set_xlabel("Global model updates")
        axes[0][0].set_ylabel("Relative error of W\nvs high-precision solve")
        axes[1][0].set_ylabel("‖P·P⁻¹ − I‖  (methods\nthat keep an inverse)")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        p = out / "fig_numerics_error_vs_updates.png"
        fig.savefig(p)
        fig.savefig(p.with_suffix(".pdf"))
        plt.close(fig)
        made.append(p)

    if cond_df is not None and not cond_df.empty:
        lams = sorted(cond_df["lambda"].unique())
        fig, axes = plt.subplots(1, len(lams), figsize=(3.3 * len(lams), 2.9), squeeze=False, sharey=True)
        for j, lam in enumerate(lams):
            g = cond_df[cond_df["lambda"] == lam]
            for m, (color, marker, name) in METHOD_STYLE.items():
                s = g[g.method == m].sort_values("cond")
                if s.empty:
                    continue
                axes[0][j].plot(s.cond, s.err_W.clip(lower=1e-17), color=color, marker=marker,
                                markersize=4, label=name)
            # backward-stable solvers should follow eps * cond(P)
            cc = np.geomspace(g.cond.min(), g.cond.max(), 20)
            axes[0][j].plot(cc, 1.1e-16 * cc, color=TXT2, linestyle=":", linewidth=1)
            axes[0][j].text(cc[-1], 1.1e-16 * cc[-1], " ε·κ(P)", fontsize=7, color=TXT2, va="center")
            axes[0][j].set_xscale("log")
            axes[0][j].set_yscale("log")
            axes[0][j].set_title(f"λ = {lam:g}", loc="left")
            axes[0][j].set_xlabel("Condition number κ(P)")
        axes[0][0].set_ylabel("Relative error of W")
        axes[0][-1].legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        p = out / "fig_numerics_error_vs_condition.png"
        fig.savefig(p)
        fig.savefig(p.with_suffix(".pdf"))
        plt.close(fig)
        made.append(p)

    if timing_df is not None and not timing_df.empty:
        g = timing_df.groupby(["q", "method"]).time_ms.median().unstack()
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        for m, (color, marker, name) in METHOD_STYLE.items():
            if m in g:
                ax.plot(g.index, g[m], color=color, marker=marker, markersize=4, label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Model size q (lags × features + 1)")
        ax.set_ylabel("Time per global update (ms)")
        ax.legend(fontsize=7)
        p = out / "fig_numerics_time_vs_q.png"
        fig.savefig(p)
        fig.savefig(p.with_suffix(".pdf"))
        plt.close(fig)
        made.append(p)
    return made


def plot_rankdef(df: pd.DataFrame, out: Path, every: int) -> Path:
    lams = sorted(df["lambda"].unique())
    fig, axes = plt.subplots(1, len(lams), figsize=(3.6 * len(lams), 2.9), squeeze=False, sharey=True)
    for j, lam in enumerate(lams):
        g = df[df["lambda"] == lam]
        for m, (color, marker, name) in METHOD_STYLE.items():
            s = g[g.method == m].sort_values("update")
            if not s.empty:
                axes[0][j].plot(s["update"], s.err_W.clip(lower=1e-17), color=color, marker=marker,
                                markersize=3, label=name)
        for x in range(every, int(g["update"].max()) + 1, every):
            axes[0][j].axvline(x, color="#eb6834", alpha=0.15, linewidth=4)
        axes[0][j].set_yscale("log")
        axes[0][j].set_title(f"λ = {lam:g}", loc="left")
        axes[0][j].set_xlabel("Global model updates (shaded: rank-deficient round)")
    axes[0][0].set_ylabel("Relative error of W")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    p = out / "fig_numerics_rank_deficient.png"
    fig.savefig(p)
    fig.savefig(p.with_suffix(".pdf"))
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="*", default=["stream", "rankdef", "cond", "timing", "comm"])
    ap.add_argument("--rankdef-rounds", type=int, default=40)
    ap.add_argument("--rankdef-every", type=int, default=10)
    ap.add_argument("--dataset", default=None, help="real dataset for 'stream' (e.g. PRSA, SDWPF); default synthetic")
    ap.add_argument("--target", default=None, help="target column of the real dataset (default: known/config)")
    ap.add_argument("--n-nodes", type=int, default=None,
                    help="clients of the real dataset; use the same as your runs (PRSA: 12) to reuse the cache")
    ap.add_argument("--lookback", type=int, default=5)
    ap.add_argument("--q", type=int, default=56, help="synthetic model size (PRSA with lookback 5 gives q=51)")
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--granularity", choices=["round", "node"], default="round",
                    help="'node' applies one SMW update per client batch (12x more updates: stress test)")
    ap.add_argument("--lambdas", type=float, nargs="*", default=[1e-6, 1e-2, 1.0])
    ap.add_argument("--ffs", type=float, nargs="*", default=[1.0, 0.99])
    ap.add_argument("--collinearity", type=float, nargs="*", default=[1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    ap.add_argument("--cond-rounds", type=int, default=30)
    ap.add_argument("--qs", type=int, nargs="*", default=[11, 26, 51, 101, 201, 401])
    ap.add_argument("--timing-rounds", type=int, default=30)
    ap.add_argument("--out", default=str(OUTPUT_BASE / "numerics"))
    args = ap.parse_args()

    out = Path(args.out) / (args.dataset or "synthetic")
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    stream_df = cond_df = timing_df = comm_df = None
    if "stream" in args.exp:
        stream_df = exp_stream(args, out)
    rank_df = None
    if "rankdef" in args.exp:
        # every-th round with a rank-deficient update
        globals()["_RANKDEF_EVERY"] = args.rankdef_every
        rank_df = exp_rankdef(args, out)
    if "cond" in args.exp:
        cond_df = exp_cond(args, out)
    if "timing" in args.exp:
        timing_df = exp_timing(args, out)
    if "comm" in args.exp:
        comm_df = exp_comm(sorted(set(args.qs) | {51}), out)

    if stream_df is not None:
        t = summarise(stream_df, cond_df, timing_df, out)
        with pd.option_context("display.width", 250, "display.max_columns", None):
            print("\n=== Stream summary ===\n", t.to_string(index=False))
    if cond_df is not None:
        piv = cond_df.pivot_table(index=["lambda", "collinearity"], columns="method", values="err_W")
        piv.insert(0, "cond(P)", cond_df.groupby(["lambda", "collinearity"]).cond.first())
        piv.to_csv(out / "table_conditioning.csv")
        with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.1e}".format):
            print("\n=== Error vs conditioning ===\n", piv)
    if timing_df is not None:
        with pd.option_context("display.width", 250):
            print("\n=== Median ms per update ===\n",
                  timing_df.groupby(["q", "method"]).time_ms.median().unstack().round(3))
    if comm_df is not None:
        with pd.option_context("display.width", 250):
            print("\n=== Floats sent per message ===\n", comm_df.round(1).to_string(index=False))
    made = plots(stream_df, cond_df, timing_df, comm_df, out)
    if rank_df is not None:
        made.append(plot_rankdef(rank_df, out, args.rankdef_every))
    print(f"\nResults in {out}")
    for p in made:
        print("  -", p.name)


if __name__ == "__main__":
    main()
