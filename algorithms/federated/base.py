from ..base import BaseAlgorithm
from abc import abstractmethod
from typing import Tuple, Any
import numpy as np
import asyncio

class FederatedAlgorithm(BaseAlgorithm):
    """
    Base class for all federated algorithms.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.lock = asyncio.Lock()
        self.round_total_samples    = 0
        self.weighted_sum           = None
        self.round_fit_times        = []

    async def aggregate_update(self, update: Tuple[Any, int]):
        """
        Adds one node's update (w_i, w_global, n_i, tau_i, elapsed) to this
        round's accumulators, using the configured aggregation method.
        """
                
        async with self.lock:
            w_i, _received_w_global, n_i, tau_i, elapsed = update

            # Peers do not send the global model: all of them trained from the
            # model this coordinator already holds, so its local copy is used
            # (FedNova needs it to compute the per-layer update).

            w_global = self.global_model.get_weights() if self.global_model is not None else None

            update = (w_i, w_global, n_i, tau_i, elapsed)

            self.round_fit_times.append(elapsed)

            self.round_total_samples, self.weighted_sum, self.tau_weighted_sum = self.aggregation_method.accumulate(
                update, 
                total_samples = self.round_total_samples, 
                weighted_sum = self.weighted_sum,
                tau_weighted_sum = self.tau_weighted_sum
            )

    @abstractmethod
    def complete_aggregation_round(self) -> np.ndarray:
        """
        Finalize the global model after all client updates have been aggregated.
        """
        pass
    
    def extract_round_aggregate(self):
        """
        Returns the current round's accumulated contribution as a single
        (w_i, w_global, n_i, tau_i, elapsed) tuple — as if it were one
        node's update.
        """

        if self.round_total_samples == 0 or self.weighted_sum is None:
            return None

        # Compute this round's weighted average per layer: w_i = weighted_sum / total_samples
        w_i = [w_sum / float(self.round_total_samples) for w_sum in self.weighted_sum]

        w_global = self.global_model if not hasattr(self.global_model, "get_weights") else self.global_model.get_weights()

        # Weighted average of gradient steps taken this round
        tau_i = int(self.tau_weighted_sum / self.round_total_samples) if self.tau_weighted_sum else 1
        elapsed = max(self.round_fit_times) if self.round_fit_times else 0.0

        return (w_i, w_global, self.round_total_samples, tau_i, elapsed)
    

    def reset_round_accumulators(self) -> None:
        """
        Clears round-level accumulators after they've been forwarded.
        """
        self.weighted_sum = None
        self.tau_weighted_sum = None
        self.round_total_samples = 0
        self.round_fit_times = []