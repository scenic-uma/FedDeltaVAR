from abc import ABC, abstractmethod
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import entropy
from statsmodels.tsa.stattools import bds
from statsmodels.tsa.ar_model import AutoReg
from typing import Any

import logging
import numpy as np
import math
import asyncio

class BaseAlgorithm(ABC):
    """
    Base class of every model: prediction, evaluation and residual diagnostics.
    """

    def __init__(
            self, 
            initial_weights = None, 
            penalty: str = None, 
            lambda_reg: float = 0.0,
            task_type: str = "regression",
            verbose = False
    ):
        """
        Initializes with a predefined global model (coefficient vector, sklearn model, etc.).
        """
        self.global_model = initial_weights
        self.lock = asyncio.Lock() 
        self.penalty = penalty
        self.lambda_reg = lambda_reg
        self.task_type = task_type
        self.verbose = verbose
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Any:
        """Train the model (local or global)."""
        pass

    def add_intercept(self,X: np.ndarray) -> np.ndarray:
        """
        Adds an intercept (bias) column to 2D or 3D feature matrices.
        - If X is 3D (n_samples, lookback, n_features), it is flattened first.
        """

        # 3D data (LSTM/time-series), flatten before adding intercept
        X_flat = X.reshape(X.shape[0], -1)  # Flatten sequences
        return np.hstack([np.ones((X_flat.shape[0], 1)), X_flat])
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Predicts with the personalized model when it exists, otherwise with the global model.
        """

        if X_test.ndim == 3:
            X_test = X_test.reshape(X_test.shape[0], -1)

        X_int = self.add_intercept(X_test)

        # Use personalized model only when the algorithm supports it
        # and personalization is enabled.
        if (
            getattr(self, "personalization", False)
            and getattr(self, "personalized_model", None) is not None
        ):
            model = self.personalized_model
        else:
            model = self.global_model


        preds = (X_int @ model.reshape(-1, 1)).ravel()

        return preds

    def evaluate(self, X_test, y_test) -> dict:
        """
        Evaluates the model on the given data (MSE and R2).
        """
        
        y_pred = self.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        return {
            "mse": mse,
            "r2": r2,
            "y_pred": y_pred,
            "y_true": y_test
        }

    def safe_batch_size(self, n_samples: int, target_batch_size: int) -> int:
        """
        Choose a batch size close to target batch size but which evenly divides
        n_samples into balanced batches, avoiding a tiny leftover batch.
        """
        if n_samples <= target_batch_size:
            return n_samples

        n_batches = max(round(n_samples / target_batch_size), 1)
        return math.ceil(n_samples / n_batches)
    
    def compute_residual_diagnostics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        lags: int = 10,
        n_bins: int = 50,
        bds_dim: int = 3,
        pe_dim: int = 3,
        pe_tau: int = 1,
        alpha: float = 0.05
    ) -> dict:
        """
        Computes white-noise diagnostics of a node's residual series.
        """
        resid = y_true - y_pred
        resid = np.asarray(resid).flatten()

        # ---------- Ljung–Box (linear autocorrelation) ----------
        lb = acorr_ljungbox(resid, lags=[lags], return_df=True)
        lb_stat = float(lb["lb_stat"].iloc[0])
        lb_reject = float(lb["lb_pvalue"].iloc[0] < alpha)

        # ---------- Ljung–Box on squared residuals ----------
        lb_sq = acorr_ljungbox(resid**2, lags=[lags], return_df=True)
        lb_sq_reject = float(lb_sq["lb_pvalue"].iloc[0] < alpha)

        # ---------- ARCH (conditional heteroscedasticity) ----------
        arch_stat, arch_pvalue, _, _ = het_arch(resid, nlags=lags)
        arch_reject = float(arch_pvalue < alpha)

        # ---------- BDS (nonlinearity, raw residuals) ----------
        bds_stat, bds_pvalue = bds(resid, max_dim=bds_dim)
        bds_stat = float(bds_stat[-1])
        bds_reject = float(bds_pvalue[-1] < alpha)

        # ---------- BDS after linear prewhitening ----------
        try:
            ar = AutoReg(resid, lags=lags, old_names=False).fit()
            resid_pw = ar.resid
        except Exception:
            resid_pw = resid

        bds_pw_stat, bds_pw_pvalue = bds(resid_pw, max_dim=bds_dim)
        bds_pw_stat = float(bds_pw_stat[-1])
        bds_pw_reject = float(bds_pw_pvalue[-1] < alpha)

        # ---------- Permutation Entropy ----------
        import antropy as ant  # lazy: importing antropy JIT-compiles numba code (~10 s per process)
        perm_entropy = ant.perm_entropy(
            resid, order=pe_dim, delay=pe_tau, normalize=True
        )

        # ---------- Shannon Entropy ----------
        hist, _ = np.histogram(resid, bins=n_bins, density=True)
        shannon_entropy = entropy(hist + 1e-12)

        return {
            # Ljung–Box
            "lb_stat": lb_stat,
            "lb_reject": lb_reject,
            "lb_sq_reject": lb_sq_reject,

            # ARCH
            "arch_stat": float(arch_stat),
            "arch_reject": arch_reject,

            # BDS
            "bds_stat": bds_stat,
            "bds_reject": bds_reject,

            # BDS after prewhitening
            "bds_pw_stat": bds_pw_stat,
            "bds_pw_reject": bds_pw_reject,

            # Entropies
            "perm_entropy": perm_entropy,
            "shannon_entropy": float(shannon_entropy),
        }
