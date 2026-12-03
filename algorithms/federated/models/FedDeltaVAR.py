from collections import deque
from typing import Dict, List, Optional

from scipy.linalg import eigh, pinvh
from scipy.linalg.blas import dsyrk 
from ..diagnostics_collector import DiagnosticsCollector
from ..solvers import SolverBank, SOLVERS, INCREMENTAL
from ..base import FederatedAlgorithm

import numpy as np
import time
import pandas as pd
from pathlib import Path

class FedDeltaVAR(FederatedAlgorithm):
    """
    Federated VAR model fitted in closed form.
    """

    def __init__(
        self,
        n_features: int,
        lookback: int = None,
        lambda_reg: float = 0.0,
        forgetting_factor: float = 1.0, 
        penalty: str = None,
        numeric_checks: bool = False,
        erank_diagnostics: bool = False, 
        erank_diagnostics_max_history: Optional[int] = None,
        task_type: str = "regression",   
        compress_symmetric: bool = False,   
        personalization: bool = False,
        personalization_mu: float | str = 1.0,          # fixed mu, or "auto" (chosen on local validation)
        personalization_mu_grid: Optional[List[float]] = None,
        personalization_val_rounds: int = 5,            # how many recent rounds of validation windows to keep
        personalization_val_min: int = 10,              # fewer validation windows than this -> stay with W
        personalization_margin: float = 0.0,            # required relative improvement over W to personalize
        inverse_update: str = "cholesky",               # solver used for the model: see algorithms/federated/solvers.py
        inverse_check_tol: float = 1e-8,                # smw_fixed: max ||P P^-1 - I||_F / sqrt(q) before rebuilding
        solver_diagnostics: bool = True,                # also run every other solver and record its accuracy
        solver_diagnostics_reference: str = "auto",     # auto | mpmath | refined (reference solution)
        verbose: bool = False
    ):

        self.lookback = lookback

        # Effective feature dimension after optional lookback expansion
        if lookback: 
            self.n_features = n_features * lookback
        else: 
            self.n_features = n_features

        initial_weights = np.zeros(self.n_features + 1)  # +1 for bias term
        
        super().__init__(
            initial_weights = initial_weights,
            lambda_reg      = lambda_reg,
            penalty         = penalty,
            task_type       = task_type,
            verbose         = verbose
        )

        self.personalization = personalization
        # mu is a fixed number, or "auto": each node picks it on its own recent validation windows
        # (rows already set aside by the node, never used for A_i/B_i, never leaving the node).
        self.mu_auto = isinstance(personalization_mu, str) and personalization_mu.strip().lower() == "auto"
        if personalization and not self.mu_auto:
            assert float(personalization_mu) > 0.0, "personalization_mu must be > 0 (or 'auto')"
        self.personalization_mu = None if self.mu_auto else float(personalization_mu)
        self.mu_grid = sorted(float(m) for m in (personalization_mu_grid or [0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]))
        self.val_buffer = deque(maxlen=max(1, int(personalization_val_rounds)))
        self.val_min = int(personalization_val_min)
        self.margin = float(personalization_margin)
        self.last_local_round = None

        assert inverse_update in SOLVERS, f"inverse_update must be one of {SOLVERS}"
        self.inverse_update = inverse_update
        # every solver of the global system; only inverse_update drives the model
        self.solvers = SolverBank(active=inverse_update, diagnostics=solver_diagnostics,
                                  reference=solver_diagnostics_reference,
                                  inverse_check_tol=inverse_check_tol, verbose=verbose)

        # Whether to perform numerical checks on matrices
        self.numeric_checks = numeric_checks 
        # Previous regularization parameter lambda
        self.prev_lambda_reg = 0.0  

        assert 0.0 < forgetting_factor <= 1.0, "forgetting_factor must be in (0, 1]"
        self.forgetting_factor = forgetting_factor

        self.compress_symmetric = compress_symmetric  

        self.identity = np.eye(self.n_features + 1)

        self.local_terms = {
            'A': np.zeros((self.n_features + 1, self.n_features + 1)),
            'B': np.zeros((self.n_features + 1, 1)),
        }

        # Accumulates global statistics
        self.global_terms = {
            'A': np.zeros((self.n_features + 1, self.n_features + 1)),  # Sum of local XᵀX matrices
            'B': np.zeros((self.n_features + 1, 1)),         # Sum of local Xᵀy vectors
            'P': None,
            'P_inv': None,
        }

        # These matrices temporarily accumulate local contributions from all nodes in a single round
        self.round_terms = {
            'A': np.zeros((self.n_features + 1, self.n_features + 1)),  # Sum of local XᵀX matrices
            'B': np.zeros((self.n_features + 1, 1)),             # Sum of local Xᵀy vectors
        }

        self.personalized_model = None

        # Diagnostics collector — None when diagnostics are disabled
        self.diagnostics: Optional[DiagnosticsCollector] = (
            DiagnosticsCollector(max_history = erank_diagnostics_max_history)
            if erank_diagnostics
            else None
        )

        self.round_n_total = 0

        self.round_n_total = 0
        self.round_S_total = 0.0

    def _symmetrize(self, M: np.ndarray) -> np.ndarray:
        """Forces exact symmetry, averaging out floating-point asymmetry noise."""
        return (M + M.T) / 2.0

    def _extract_upper_triangle(self, M: np.ndarray) -> np.ndarray:
        idx = np.triu_indices_from(M)
        return M[idx]

    def _reconstruct_from_upper_triangle(self, values: np.ndarray, p: int) -> np.ndarray:
        M = np.zeros((p, p))
        idx = np.triu_indices(p)
        M[idx] = values
        return M + M.T - np.diag(np.diag(M))

    def _compute_gram(self, X: np.ndarray) -> np.ndarray:
        """
        Computes X^T X. When compress_symmetric is enabled, uses BLAS SYRK,
        which only performs the arithmetic for the upper triangle.
        """
        if self.compress_symmetric:
            upper = dsyrk(alpha=1.0, a=X, trans=1)
            return upper + upper.T - np.diag(np.diag(upper))
        return X.T.dot(X)
    
    def save_diagnostics(self, output_dir: Path, alg_name: str, round_id: Optional[int] = None) -> None:
        """
        Saves this round's diagnostics: the accuracy of every solver (also kept at
        run level, since the coordinator can change between rounds) and, when
        enabled, the rank diagnostics of the aggregated matrices.
        """
        self._save_solver_diagnostics(Path(output_dir), alg_name, round_id)
        if self.diagnostics is None:
            return

        drift_records = self.diagnostics.analyze_node_drift()
        if drift_records:
            drift_path = output_dir / f"erank_node_drift_{alg_name}.csv"
            pd.DataFrame(drift_records).to_csv(drift_path, index=False)

        alignment_records = self.diagnostics.analyze_subspace_alignment()
        if alignment_records:
            alignment_path = output_dir / f"erank_subspace_alignment_{alg_name}.csv"
            pd.DataFrame(alignment_records).to_csv(alignment_path, index=False)

        rank_records = self.diagnostics.analyze_rank()
        if rank_records:
            pd.DataFrame(rank_records).to_csv(output_dir / f"rank_{alg_name}.csv", index=False)
            
    def _save_solver_diagnostics(self, output_dir: Path, alg_name: str, round_id: Optional[int]) -> None:
        rows = self.solvers.last_rows
        if not rows:
            return
        node = output_dir.parent.name
        df = pd.DataFrame(rows)
        df.insert(0, "round", round_id)
        df.insert(1, "alg", alg_name)
        df.insert(2, "coordinator", node)
        df.insert(3, "active_solver", self.inverse_update)
        targets = [output_dir / "solver_diagnostics.csv"]
        try:
            run_dir = output_dir.parents[2]          # <run>/nodes/<node>/results
            gdir = run_dir / "global_results"
            gdir.mkdir(parents=True, exist_ok=True)
            targets.append(gdir / "solver_diagnostics.csv")
        except IndexError:
            pass
        for path in targets:
            # columns can differ between rows (inverse metrics only for some solvers)
            if path.exists():
                old = pd.read_csv(path)
                pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
            else:
                df.to_csv(path, index=False)
        self.solvers.last_rows = []

    def analyze_node_drift(self) -> List[Dict]:
        """
        Delegates to DiagnosticsCollector. Returns [] if diagnostics are off.
        """
        if self.diagnostics is None:
            return []
        return self.diagnostics.analyze_node_drift()
    
    def analyze_subspace_alignment(
        self, 
        energy: float = 0.9, 
        eps: float = 1e-12
    ) -> List[Dict]:
        """
        Delegates to DiagnosticsCollector. Returns [] if diagnostics are off.
        """
        if self.diagnostics is None:
            return []
        return self.diagnostics.analyze_subspace_alignment(energy=energy, eps=eps)
    
    def is_positive_semidefinite(
        self, 
        matrix: np.ndarray, 
        tol: float = 1e-12
    )-> bool:
        """
        Check if a matrix is positive semidefinite (PSD) within a numerical tolerance.
        """
        # Compute eigenvalues (for symmetric matrix use eigh)
        eigvals = np.linalg.eigh(matrix)[0]
        # Check if all eigenvalues are >= -tol (allowing small negatives due to floating point errors)
        return np.all(eigvals >= -tol)

    def select_personalized_model(self, W, A_i, B_i):
        """
        Picks mu on this node's recent validation windows. Candidates: the grid plus mu = inf
        (which IS the global model W). With too little validation data, or without a real
        improvement over W, it stays with W: no evidence, no personalization.
        """
        if not self.val_buffer:
            return W, float("inf")
        Xv = np.vstack([x for x, _ in self.val_buffer])
        yv = np.vstack([y for _, y in self.val_buffer])
        if len(yv) < self.val_min:
            return W, float("inf")

        lam, U = eigh(A_i)                      # one eigendecomposition serves every mu
        lam = np.maximum(lam, 0.0)

        def mse(w):
            return float(np.mean((yv - Xv @ w) ** 2))

        global_err = mse(W)
        best_w, best_mu, best_err = W, float("inf"), global_err
        for mu in sorted(self.mu_grid, reverse=True):    # large mu first: ties resolve toward W
            w = U @ ((U.T @ (B_i + mu * W)) / (lam + mu)[:, None])
            err = mse(w)
            if err < best_err:
                best_w, best_mu, best_err = w, mu, err

        if best_mu != float("inf") and best_err > global_err * (1.0 - self.margin):
            return W, float("inf")
        return best_w, best_mu

    def compute_personalized_model(self, global_model=None):
        """
        Computes this node's personalized model from the global model W.
        """
        if global_model is None:
            global_model = self.global_model
        
        W = np.asarray(global_model, dtype=float).reshape(-1, 1)
        A_i, B_i = self.local_terms['A'], self.local_terms['B']

        if self.mu_auto:
            W_i, _ = self.select_personalized_model(W, A_i, B_i)
        else:
            M = A_i + self.personalization_mu * self.identity
            rhs = B_i - A_i @ W
            try:
                delta_W_i = np.linalg.solve(M, rhs)
            except np.linalg.LinAlgError:
                delta_W_i = pinvh(M) @ rhs
            W_i = W + delta_W_i

        self.personalized_model = W_i
        return self.personalized_model
    
    def _run_numeric_checks(
        self, 
        U: np.ndarray, 
        S: np.ndarray, 
        Q: np.ndarray
    ) -> None:
        """Runs optional numeric sanity checks on U and its eigendecomposition."""
        if not np.allclose(U, U.T, atol=1e-10):
            self.logger.warning(f"- Alg. {self.__class__.__name__}] delta_A + mu*I is not symmetric. Decomposition may be unreliable.")
 
        if not self.is_positive_semidefinite(U):
            if self.verbose:
                self.logger.warning(f" - Alg. {self.__class__.__name__}] delta_A is not positive semidefinite. Results may be unstable.")
        elif self.verbose:
            self.logger.info(f" - Alg. {self.__class__.__name__}] delta_A is positive semidefinite, proceeding with update.")
 
        recon_error = np.linalg.norm(U - Q @ np.diag(S) @ Q.T)
        if self.verbose:
            self.logger.info(f" - Alg. {self.__class__.__name__}] Eigendecomposition reconstruction error: {recon_error:.2e}")
    
    # ------------------------------------------------------------------
    # Core algorithm
    # ------------------------------------------------------------------
    def fit(
        self, X_i: np.ndarray, 
        y_i: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        round_id: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Computes this node's local statistics, with an intercept column added to X:
        A_i = Xᵀ X, B_i = Xᵀ y and S_i = yᵀ y.
        Returns (A_i, B_i, S_i, n_i, elapsed), or None if they are not finite.
        """

        # Detect whether X_i has 3 dimensions (time-series data)
        if X_i.ndim == 3:
            # Reshape to 2D: (n_samples, lookback * n_features)
            X_i = X_i.reshape(X_i.shape[0], -1)

        # Add intercept term (bias)
        X_i = self.add_intercept(X_i)

        start = time.perf_counter()
            
        A_i = self._compute_gram(X_i) # Compute local Gram matrix A_i
        B_i = X_i.T.dot(y_i) # Compute local cross-product B_i
        S_i = float(np.sum(y_i ** 2))  # yᵀ y (sum of squared targets)

        elapsed = time.perf_counter() - start

        # Guard: reject a contribution that would corrupt the accumulated global state
        if not (np.isfinite(A_i).all() and np.isfinite(B_i).all()):
            self.logger.warning(
                f" - Alg. {self.__class__.__name__}] Non-finite values in local A_i/B_i — "
                f"rejecting this contribution to avoid corrupting the global state"
            )
            return None

        if self.personalization and (round_id is None or round_id != self.last_local_round):
            ff = self.forgetting_factor
            self.local_terms['A'] = ff * self.local_terms['A'] + A_i
            self.local_terms['B'] = ff * self.local_terms['B'] + B_i.reshape(-1, 1)
            # Keep this round's validation windows (auto mode only). Same once-per-round guard as the
            # statistics above, so a retried request cannot duplicate them.
            if self.mu_auto and X_val is not None and y_val is not None and len(y_val) > 0:
                Xv = np.asarray(X_val, dtype=float)
                if Xv.ndim == 3:
                    Xv = Xv.reshape(Xv.shape[0], -1)
                Xv = self.add_intercept(Xv)
                yv = np.asarray(y_val, dtype=float).reshape(-1, 1)
                if np.isfinite(Xv).all() and np.isfinite(yv).all():
                    self.val_buffer.append((Xv, yv))
            self.last_local_round = round_id
        
        return (A_i, B_i, S_i, X_i.shape[0], elapsed)

    async def aggregate_update(
        self, 
        update: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """
        Adds one node's statistics to this round's accumulators (A = Σ A_i, B = Σ B_i).
        """

        async with self.lock:
            A_i, B_i, S_i, n_i, elapsed = update

            # Track each node's fit duration for round time calculation
            self.round_fit_times.append(elapsed)
    

            # Accumulate local A_i and B_i into global matrices
            self.round_terms['A'] += A_i
            self.round_terms['B'] += B_i.reshape(-1, 1)
            self.round_n_total    += n_i
            self.round_S_total    += S_i

            if self.diagnostics is not None:
                self.diagnostics.record_node_update(A_i)

    def extract_round_aggregate(self) -> tuple:
        """
        Returns this round's accumulated statistics (A, B, S, n, elapsed) in the
        format of a node's update, so that an intermediate coordinator can forward
        its subtree's aggregate without updating the global model.
        """
        elapsed = max(self.round_fit_times) if self.round_fit_times else 0.0
        return (
            self.round_terms['A'].copy(),
            self.round_terms['B'].copy(),
            self.round_S_total,
            self.round_n_total,
            elapsed,
        )
    
    def reset_round_accumulators(self) -> None:
        """
        Clears this round's accumulators without adding them to the global state.
        Used by intermediate coordinators after forwarding their aggregate.
        """
        self.round_terms['A'].fill(0)
        self.round_terms['B'].fill(0)
        self.round_n_total = 0
        self.round_S_total = 0.0
        self.round_fit_times = []

    def serialize_update(self, update) -> dict:
        A_i, B_i, S_i, n_i, elapsed = update
        p = A_i.shape[0]

        if self.compress_symmetric:
            A_payload = self._extract_upper_triangle(self._symmetrize(A_i)).tolist()
        else:
            A_payload = A_i.tolist()


        return {
            "A": A_payload,
            "compressed": self.compress_symmetric,
            "p": p,
            "B": B_i.tolist(),
            "S": S_i,
            "n_rows": int(n_i),
            "elapsed": elapsed,
        }

    def deserialize_update(self, stats: dict):
        if stats.get("compressed", False):
            A_i = self._reconstruct_from_upper_triangle(np.array(stats["A"]), stats["p"])
        else:
            A_i = np.array(stats["A"])
        return (A_i, np.array(stats["B"]), stats["S"], stats["n_rows"], stats["elapsed"])


    def update_global_matrices(self):
        """
        Adds this round's statistics to the global ones (discounted by the
        forgetting factor) and clears the round accumulators.
        """

        if self.forgetting_factor < 1.0:
            self.global_terms['A'] = self.forgetting_factor * self.global_terms['A'] + self.round_terms['A']
            self.global_terms['B'] = self.forgetting_factor * self.global_terms['B'] + self.round_terms['B']
        else:
            self.global_terms['A'] += self.round_terms['A']
            self.global_terms['B'] += self.round_terms['B']

        self.prev_lambda_reg    = self.lambda_reg

        # Reset round accumulators after integration
        self.round_terms['A'].fill(0)
        self.round_terms['B'].fill(0)
        self.round_n_total = 0
        self.round_S_total = 0.0

    def complete_aggregation_round(self) -> Dict[str, np.ndarray]:
        """
        Perform the global update of the model on the coordinating node:
        P <- ff * P + U (U = this round's sum of A_i + regularisation), B <- ff * B + b,
        and W solved from P W = B with the configured solver (inverse_update).
        With solver_diagnostics on, every other solver is evaluated on the same system
        and its accuracy is recorded (see save_diagnostics).
        """

        if self.forgetting_factor < 1.0:
            # With forgetting, the regularisation is re-injected every round so that it
            # converges to lambda_reg * I under the geometric discount instead of fading.
            reg_term = self.lambda_reg * (1.0 - self.forgetting_factor)
        else:
            # Without forgetting, lambda_reg * I is added once; later rounds only add changes of lambda_reg.
            reg_term = self.lambda_reg - self.prev_lambda_reg

        # U: accumulated local updates from current round
        U = self.round_terms['A'] + reg_term * self.identity
        # Snapshot of the previous global matrix
        P_prev = self.global_terms["P"]

        if self.diagnostics is not None:
            self.diagnostics.record_round_update(U = U, P_prev = P_prev)

        # Initialize or accumulate P (geometric discount when forgetting is active)
        self.global_terms["P"] = U if P_prev is None else self.forgetting_factor * P_prev + U

        if self.numeric_checks:
            S, Q = eigh(U, check_finite = False)
            self._run_numeric_checks(U, S, Q)

        # Aggregate the round contributions into the global A and B matrices
        # and reset temporary round accumulators
        self.update_global_matrices()

        # Solve P W = B with the configured solver (and, optionally, all the others)
        W = self.solvers.step(self.global_terms["P"], U, self.global_terms["B"], self.forgetting_factor)
        self._sync_inverse_view()
        self.global_model = W
        self.update_personalized_model()

        if self.diagnostics is not None:
            self.diagnostics.finalize_round()
        
        return (self.global_terms['P_inv'], self.global_terms['B'])

    def _sync_inverse_view(self) -> None:
        """global_terms['P_inv'] mirrors the active solver's inverse (None for direct solvers)."""
        self.global_terms['P_inv'] = self.solvers.inv.get(self.inverse_update)

    @property
    def inverse_recomputations(self) -> int:
        """How many times the active incremental inverse had to be rebuilt from scratch."""
        return int(self.solvers.rebuilds.get(self.inverse_update, 0))

    def update_personalized_model(self):
        if self.personalization and self.global_model is not None:
            self.compute_personalized_model(self.global_model)

    def _pack(self, M):
        if M is None:
            return None
        return self._extract_upper_triangle(self._symmetrize(M)).tolist() if self.compress_symmetric else M.tolist()

    def _unpack(self, values, p: int, compressed: bool):
        if values is None:
            return None
        return self._reconstruct_from_upper_triangle(np.array(values), p) if compressed else np.array(values)

    def serialize_global_model(self, global_model) -> dict:
        """
        Serializes the cumulative sufficient-statistics state.

        P and B are always sent. P_inv is only sent when the ACTIVE solver is an
        incremental SMW variant (the next coordinator needs it to continue the
        recursion); with a direct solver (cholesky, ...) receivers solve P W = B
        themselves. The inverses kept only for the solver diagnostics travel in
        "_diag", which is excluded from the communication-cost accounting.
        """
        p = self.n_features + 1
        state = {
            "P": self._pack(self.global_terms["P"]),
            "P_inv": self._pack(self.solvers.inv.get(self.inverse_update)) if self.inverse_update in INCREMENTAL else None,
            "compressed": self.compress_symmetric,
            "p": p,
            "B": self.global_terms["B"].tolist(),
            "prev_lambda_reg": self.prev_lambda_reg,
            "solver": self.inverse_update,
        }
        if self.solvers.diagnostics:
            state["_diag"] = {m: self._pack(v) for m, v in self.solvers.export_states().items()
                              if m != self.inverse_update and v is not None}
        return state

    def deserialize_global_model(self, state: dict):
        """
        Adopts an incoming (P, B, [P_inv], prev_lambda_reg) state
        """
        p = state["p"]
        compressed = state.get("compressed", False)

        self.global_terms["P"] = self._unpack(state.get("P"), p, compressed)
        self.global_terms["B"] = np.array(state["B"])
        self.prev_lambda_reg = state["prev_lambda_reg"]

        # incremental inverses (active one + diagnostic shadows), so that whichever node
        # coordinates next continues exactly the same recursion
        states = {m: self._unpack(v, p, compressed) for m, v in (state.get("_diag") or {}).items()}
        if state.get("P_inv") is not None and self.inverse_update in INCREMENTAL:
            states[self.inverse_update] = self._unpack(state["P_inv"], p, compressed)
        self.solvers.import_states(states)
        self._sync_inverse_view()

        if self.global_terms["P"] is not None:
            self.global_model = self.solvers.solve_from_state(self.global_terms["P"], self.global_terms["B"])
        else:
            self.global_model = None

        # Compute personalized model after receiving global model
        self.update_personalized_model()

        return self.global_model
