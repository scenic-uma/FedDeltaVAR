from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Input

from .FedRNN import FedRNN
from algorithms.federated.aggregation.base import BaseAggregation


class FedLinear(FedRNN):
    """
    Linear VAR on the same inputs as FedDeltaVAR (flattened lookback window):
    y_hat = w^T x + b, with q = lookback * n_features + 1 parameters. It is
    trained by local gradient descent and aggregated like FedGRU and FedLSTM.
    """

    def __init__(
        self,
        lookback: int,
        n_features: int,
        aggregation_method: BaseAggregation,
        mu: float = 0.0,
        use_early_stopping: bool = False,
        task_type: str = "regression",
        verbose: bool = False
    ):
        super().__init__(
            lookback=lookback,
            n_features=n_features,
            aggregation_method=aggregation_method,
            units=[],
            dropout_rate=0.0,
            mu=mu,
            use_early_stopping=use_early_stopping,
            task_type=task_type,
            verbose=verbose
        )

    def build_architecture(self) -> Sequential:
        return Sequential([
            Input(shape=(self.lookback, self.n_features)),
            Flatten(),
            self.output_layer(),
        ])