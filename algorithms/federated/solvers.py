"""
Linear solvers for the global FedDeltaVAR system  P W = B.

P = sum of the clients' Gram matrices + lambda I (symmetric positive definite
for lambda > 0) is accumulated round after round; every round the global model
W must be recomputed. Several ways of doing it are available:

    smw_legacy        incremental inverse with Sherman-Morrison-Woodbury
                      (eigh of the round update + Woodbury + pinv;
                      rebuilt only if ||P P^-1 - I||_F > 10). Near-null eigenvalues of
                      the round update get 1/s = 0, i.e. they are treated as INFINITE,
                      which corrupts P^-1 permanently after a rank-deficient round.
    smw_fixed         incremental SMW restricted to the non-null eigen-directions of the
                      round update, with a strict accuracy check
                      (||P P^-1 - I||_F / sqrt(q) <= inverse_check_tol) and a Cholesky
                      rebuild otherwise.
    cholesky          P = L L^T factorised every round, W by two triangular solves.
                      Backward stable, no inverse kept, ~q^3/3 flops.
    cholesky_refined  cholesky + one step of iterative refinement with the residual
                      computed in extended precision (np.longdouble).
    inverse           explicit inverse, W = inv(P) B (naive baseline).
    pinvh             symmetric pseudo-inverse, W = pinvh(P) B (robust baseline).

SolverBank keeps the state of every method (the incremental inverses of the SMW
variants), returns the ACTIVE method's solution as the model, and optionally
evaluates every other method on the same system, measuring each one against a
high-precision reference (mpmath, 50 digits) to monitor numerical stability.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, pinvh, LinAlgError

SOLVERS = ("smw_legacy", "smw_fixed", "cholesky", "cholesky_refined", "inverse", "pinvh")
INCREMENTAL = ("smw_legacy", "smw_fixed")


def _sym(M: np.ndarray) -> np.ndarray:
    return (M + M.T) / 2.0


def _cholesky_inverse(P: np.ndarray) -> np.ndarray:
    try:
        c = cho_factor(_sym(P), lower=True, check_finite=False)
        return _sym(cho_solve(c, np.eye(P.shape[0]), check_finite=False))
    except LinAlgError:
        return pinvh(P)


def high_precision_solve(P: np.ndarray, B: np.ndarray, dps: int = 50) -> np.ndarray | None:
    """Solution of P w = B in mpmath (P and B taken as exact). None if mpmath is missing."""
    try:
        import mpmath
    except ImportError:
        return None
    mpmath.mp.dps = dps
    try:
        w = mpmath.lu_solve(mpmath.matrix(P.tolist()), mpmath.matrix(np.asarray(B).reshape(-1).tolist()))
    except ZeroDivisionError:
        return None
    return np.array([float(v) for v in w])


def refined_solve(P: np.ndarray, B: np.ndarray, steps: int = 2) -> np.ndarray | None:
    """Cholesky + refinement in extended precision: cheap reference for large q."""
    try:
        c = cho_factor(P, lower=True, check_finite=False)
    except LinAlgError:
        return None
    b = np.asarray(B, float).reshape(-1)
    w = cho_solve(c, b, check_finite=False)
    for _ in range(steps):
        r = (b.astype(np.longdouble) - P.astype(np.longdouble) @ w.astype(np.longdouble)).astype(float)
        w = w + cho_solve(c, r, check_finite=False)
    return w


class SolverBank:
    def __init__(self, active: str = "smw_fixed", diagnostics: bool = True,
                 reference: str = "auto", reference_max_q: int = 120,
                 inverse_check_tol: float = 1e-8, verbose: bool = False, logger=None):
        if active not in SOLVERS:
            raise ValueError(f"inverse_update must be one of {SOLVERS}, got {active!r}")
        self.active = active
        self.diagnostics = bool(diagnostics)
        self.reference = reference
        self.reference_max_q = int(reference_max_q)
        self.tol = float(inverse_check_tol)
        self.verbose = verbose
        self.logger = logger
        self.inv: dict[str, np.ndarray | None] = {m: None for m in INCREMENTAL}
        self.rebuilds: dict[str, int] = {m: 0 for m in INCREMENTAL}
        self.updates = 0
        self.last_rows: list[dict] = []

    # ------------------------------------------------------------ which methods
    def methods_to_run(self) -> list[str]:
        if not self.diagnostics:
            return [self.active]
        # the active method first, then the others
        return [self.active] + [m for m in SOLVERS if m != self.active]

    # ------------------------------------------------------------- incremental
    def _smw_legacy(self, P_inv, P, Q, S, ff, eps=1e-12):
        if P_inv is None:
            try:
                return pinvh(P), False
            except Exception:
                return np.linalg.pinv(P + 1e-6 * np.eye(P.shape[0])), False
        P_inv = P_inv / ff
        if np.all(np.abs(S) <= eps):
            return P_inv, False
        with np.errstate(divide="ignore"):
            sigma_inv_vals = np.where(np.abs(S) > eps, 1.0 / S, 0.0)
        M = np.diag(sigma_inv_vals) + Q.T @ P_inv @ Q
        updated = P_inv - P_inv @ Q @ np.linalg.pinv(M) @ Q.T @ P_inv
        error = np.linalg.norm(P @ updated - np.eye(P.shape[0]))
        if error > 1e1:
            return np.linalg.pinv(P), True
        return updated, False

    def _smw_fixed(self, P_inv, P, Q, S, ff, eps=1e-12):
        """SMW restricted to the non-null directions of the round update + strict check."""
        if P_inv is None:
            return _cholesky_inverse(P), False
        P_inv = P_inv / ff
        if S.size == 0 or np.max(np.abs(S)) == 0:
            return P_inv, False
        keep = np.abs(S) > max(eps, np.finfo(float).eps * S.size * np.max(np.abs(S)))
        if not keep.any():
            return P_inv, False
        Qk, Sk = Q[:, keep], S[keep]
        M = _sym(np.diag(1.0 / Sk) + Qk.T @ P_inv @ Qk)
        try:
            cM = cho_factor(M, lower=True, check_finite=False)
            updated = P_inv - P_inv @ Qk @ cho_solve(cM, Qk.T @ P_inv, check_finite=False)
        except LinAlgError:
            updated = P_inv - P_inv @ Qk @ np.linalg.pinv(M) @ Qk.T @ P_inv
        updated = _sym(updated)
        error = np.linalg.norm(P @ updated - np.eye(P.shape[0])) / np.sqrt(P.shape[0])
        if not np.isfinite(error) or error > self.tol:
            return _cholesky_inverse(P), True
        return updated, False

    # ------------------------------------------------------------------- solve
    def _direct(self, method: str, P: np.ndarray, B: np.ndarray):
        """Non-incremental methods: returns (W, inverse or None, failed)."""
        b = B.reshape(-1)
        if method in ("cholesky", "cholesky_refined"):
            try:
                c = cho_factor(P, lower=True, check_finite=False)
            except LinAlgError:
                return np.full(b.size, np.nan), None, True
            w = cho_solve(c, b, check_finite=False)
            if method == "cholesky_refined":
                r = (b.astype(np.longdouble) - P.astype(np.longdouble) @ w.astype(np.longdouble)).astype(float)
                w = w + cho_solve(c, r, check_finite=False)
            return w, None, False
        if method == "inverse":
            try:
                Pi = np.linalg.inv(P)
            except np.linalg.LinAlgError:
                return np.full(b.size, np.nan), None, True
            return Pi @ b, Pi, False
        if method == "pinvh":
            Pi = pinvh(P)
            return Pi @ b, Pi, False
        raise ValueError(method)

    def step(self, P: np.ndarray, U: np.ndarray, B: np.ndarray, ff: float) -> np.ndarray:
        """
        One global update. P already includes this round's U. Returns the ACTIVE
        method's W; with diagnostics on, every method is also evaluated and its
        metrics are left in self.last_rows.
        """
        self.updates += 1
        b = np.asarray(B, float).reshape(-1)
        run = self.methods_to_run()
        results = {}
        # one eigendecomposition of the round update, shared by the SMW variants that
        # already hold an inverse (its cost is charged to each of them)
        need_eig = any(m in INCREMENTAL and self.inv[m] is not None for m in run)
        S, Q, eig_time = np.zeros(0), np.zeros((U.shape[0], 0)), 0.0
        if need_eig:
            t_e = time.perf_counter()
            S, Q = eigh(U, check_finite=False)
            eig_time = time.perf_counter() - t_e
        for m in run:
            t = time.perf_counter()
            failed = rebuilt = False
            if m in INCREMENTAL:
                had_inverse = self.inv[m] is not None
                fn = self._smw_legacy if m == "smw_legacy" else self._smw_fixed
                Pi, rebuilt = fn(self.inv[m], P, Q, S, ff)
                self.inv[m] = Pi
                self.rebuilds[m] += int(rebuilt)
                W, inv = Pi @ b, Pi
                elapsed = time.perf_counter() - t + (eig_time if had_inverse else 0.0)
            else:
                W, inv, failed = self._direct(m, P, b)
                elapsed = time.perf_counter() - t
            results[m] = {"W": W, "inv": inv, "time_ms": 1e3 * elapsed, "failed": failed, "rebuilt": rebuilt}

        W_active = results[self.active]["W"]
        if results[self.active]["failed"] or not np.all(np.isfinite(W_active)):
            # keep the federation running: fall back to the pseudo-inverse solution
            W_active = pinvh(P) @ b
            if self.logger is not None:
                self.logger.warning(f"[solver] {self.active} failed (P not positive definite?); "
                                    f"using the pseudo-inverse solution this round")

        self.last_rows = self._metrics(P, b, results) if self.diagnostics else [
            {"update": self.updates, "method": self.active, "active": True,
             "time_ms": results[self.active]["time_ms"], "failed": results[self.active]["failed"],
             "rebuilt": results[self.active]["rebuilt"]}]
        return W_active.reshape(-1, 1)

    def solve_from_state(self, P: np.ndarray, B: np.ndarray) -> np.ndarray:
        """W from an adopted state (receivers of a broadcast): no metrics, no state change."""
        b = np.asarray(B, float).reshape(-1)
        if self.active in INCREMENTAL and self.inv[self.active] is not None:
            return (self.inv[self.active] @ b).reshape(-1, 1)
        if self.active in INCREMENTAL:
            return (pinvh(P) @ b).reshape(-1, 1)
        W, _, failed = self._direct(self.active, P, b)
        if failed or not np.all(np.isfinite(W)):
            W = pinvh(P) @ b
        return W.reshape(-1, 1)

    # ----------------------------------------------------------------- metrics
    def _reference(self, P, b):
        use_mp = self.reference == "mpmath" or (self.reference == "auto" and P.shape[0] <= self.reference_max_q)
        ref = high_precision_solve(P, b) if use_mp else None
        kind = "mpmath50"
        if ref is None:
            ref = refined_solve(P, b)
            kind = "refined_longdouble"
        return ref, kind

    def _metrics(self, P, b, results) -> list[dict]:
        ref, kind = self._reference(P, b)
        try:
            cond = float(np.linalg.cond(P))
        except Exception:
            cond = float("nan")
        nb = float(np.linalg.norm(b)) or 1e-300
        Wa = results[self.active]["W"]
        I = np.eye(P.shape[0])
        rows = []
        for m, r in results.items():
            W = np.asarray(r["W"], float).reshape(-1)
            finite = np.all(np.isfinite(W))
            row = {
                "update": self.updates, "method": m, "active": m == self.active,
                "time_ms": r["time_ms"], "failed": bool(r["failed"]) or not finite,
                "rebuilt": r["rebuilt"],
                "rebuilds_total": self.rebuilds.get(m, np.nan),
                "q": P.shape[0], "cond_P": cond, "reference": kind,
                "err_ref": (float(np.linalg.norm(W - ref) / max(np.linalg.norm(ref), 1e-300))
                            if (ref is not None and finite) else np.nan),
                "residual_rel": float(np.linalg.norm(P @ W - b) / nb) if finite else np.nan,
                "diff_vs_active": (float(np.linalg.norm(W - Wa) / max(np.linalg.norm(Wa), 1e-300))
                                   if finite and np.all(np.isfinite(Wa)) else np.nan),
            }
            inv = r.get("inv")
            if inv is not None and np.all(np.isfinite(inv)):
                row["inv_drift"] = float(np.linalg.norm(P @ inv - I))
                row["inv_sym_loss"] = float(np.linalg.norm(inv - inv.T) / max(np.linalg.norm(inv), 1e-300))
            rows.append(row)
        return rows

    # ------------------------------------------------------------ persistence
    def export_states(self) -> dict:
        return {m: self.inv[m] for m in INCREMENTAL}

    def import_states(self, states: dict) -> None:
        for m, v in (states or {}).items():
            if m in self.inv:
                self.inv[m] = None if v is None else np.asarray(v, float)
