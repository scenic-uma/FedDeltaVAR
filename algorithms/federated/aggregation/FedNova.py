import numpy as np
import logging

from .base import BaseAggregation

logger = logging.getLogger(__name__)

class FedNova(BaseAggregation):
    """
    Federated Normalized Averaging (FedNova) strategy.
    """
    def accumulate(
        self, 
        update: tuple[np.ndarray, int, float],
        total_samples: int,
        weighted_sum: np.ndarray | None,
        tau_weighted_sum: float | None
    ) -> None:
        """
        Aggregates weighted local updates from nodes.
        """
        # --------------------------
        # 1. Unpack update
        # --------------------------
        w_i, w_global, n_i, tau_i, _ = update

        if tau_i <= 0:
            raise ValueError(f"Invalid tau_i={tau_i} in FedNova")

        # --------------------------
        # 2. Normalize to list
        # --------------------------
        if not isinstance(w_i, list):
            w_i = [np.asarray(w_i, dtype=np.float64)]
        else:
            w_i = [np.asarray(w, dtype=np.float64) for w in w_i]

        if w_global is not None:
            if not isinstance(w_global, list):
                w_global = [np.asarray(w_global, dtype=np.float64)]
            else:
                w_global = [np.asarray(w, dtype=np.float64) for w in w_global]
        
        # --------------------------
        # 3. Init accumulator
        # --------------------------
        if weighted_sum is None:
            weighted_sum = [np.zeros_like(w, dtype=np.float64) for w in w_i]
            tau_weighted_sum = 0.0
        elif tau_weighted_sum is None:
            tau_weighted_sum = 0.0

        if len(weighted_sum) != len(w_i):
            raise ValueError(
                f"[{self.__class__.__name__}.accumulate] mismatch layers: "
                f"{len(weighted_sum)} vs {len(w_i)}"
            )
        
        # --------------------------
        # 4. FedNova logic per layer
        # --------------------------
        for i in range(len(w_i)):
            if w_global is None:
                delta = w_i[i] / tau_i
            else:
                gi = w_global[i]
                # Guard against shape mismatches like (n,) vs (n,1): numpy would
                # otherwise broadcast the subtraction into an (n,n) matrix instead
                # of raising, and the later += then fails with
                # "non-broadcastable output operand ... doesn't match ...".
                if gi.shape != w_i[i].shape:
                    if gi.size != w_i[i].size:
                        raise ValueError(
                            f"[{self.__class__.__name__}.accumulate] size mismatch at layer {i}: "
                            f"local update has shape {w_i[i].shape} but global model has "
                            f"shape {gi.shape}. Check that weights are serialized/stored "
                            f"consistently (flat vs column vector) across nodes."
                        )
                    gi = gi.reshape(w_i[i].shape)
                delta = (w_i[i] - gi) / tau_i
            weighted_sum[i] += delta * n_i
        
        total_samples += n_i
        tau_weighted_sum += n_i * tau_i
        
        return total_samples, weighted_sum, tau_weighted_sum
    
    def process_global_update(
        self, 
        global_model, 
        total_samples: int, 
        weighted_sum: list,
        tau_weighted_sum: float,
        alg=None,
    ) -> np.ndarray:
        """
        Applies the aggregated weighted update to the global model.
        """

        if total_samples == 0 or weighted_sum is None:
            logger.warning(f"[{self.__class__.__name__}.process_global_update] Nothing to aggregate.")
            return global_model

        tau_eff = tau_weighted_sum / total_samples if total_samples > 0 else 1.0
        
        no_prior_model = global_model is None or not getattr(alg, "_fednova_initialized", False)

        global_weights = global_model.get_weights()

        if len(global_weights) != len(weighted_sum):
            raise ValueError(
                f"[{self.__class__.__name__}.process_global_update] layer mismatch: "
                f"model has {len(global_weights)}, accumulator has {len(weighted_sum)}"
            )

        new_weights = []
        for g, acc in zip(global_weights, weighted_sum):
            normalized_delta = acc / total_samples
            update = tau_eff * normalized_delta
            if no_prior_model:
                new_weights.append(update)
            else:
                new_weights.append(g + update)

        global_model.set_weights(new_weights)
        if alg is not None:
            alg._fednova_initialized = True

        return global_model
    

