from abc import ABC, abstractmethod
import numpy as np

class BaseAggregation(ABC):
    """
    Interface of the aggregation methods. accumulate() adds one node's update
    to the running sums of the round; process_global_update() turns those sums
    into the new global model.
    """

    @abstractmethod
    def accumulate(
        self,
        update: tuple,
        total_samples: int,
        weighted_sum: list[np.ndarray] | None,
        tau_weighted_sum: float | None,
    ) -> tuple:
        """
        Returns the updated (total_samples, weighted_sum, tau_weighted_sum).
        """

    @abstractmethod
    def process_global_update(
        self,
        global_model,
        total_samples: int,
        weighted_sum: list[np.ndarray] | None,
        tau_weighted_sum: float | None = None,
        alg=None,
    ):
        """
        Returns the global model updated with this round's aggregate.
        """