
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Input
 
from .FedRNN import FedRNN
from algorithms.federated.aggregation.base import BaseAggregation
 
class FedLSTM(FedRNN):
    """
    Federated LSTM model.
    """
    def __init__(
        self,
        lookback: int,
        n_features: int,
        aggregation_method: BaseAggregation,
        lstm_units: tuple[int, ...] = (64, 32),
        dropout_rate: float = 0.2,
        mu: float = 0.0,
        use_early_stopping: bool = False,
        task_type: str = "regression",
        verbose: bool = False
    ):
        super().__init__(
            lookback=lookback,
            n_features=n_features,
            aggregation_method=aggregation_method,
            units=lstm_units,
            dropout_rate=dropout_rate,
            task_type = task_type,
            mu=mu,
            use_early_stopping=use_early_stopping,
            verbose=verbose
        )
 
    def build_architecture(self) -> Sequential:
        """
        Build a stacked LSTM architecture.
 
        Layout:
          Input(lookback, n_features)
          → [LSTM(units) → Dropout] × n_layers   (all but the last return sequences)
          → Dense(1)                               (scalar regression output)
        """
        layers = [Input(shape=(self.lookback, self.n_features))]
 
        for i, units in enumerate(self.units):
            # All LSTM layers except the last must return the full sequence
            # so the next LSTM layer receives a 3-D input (batch, timesteps, units)
            return_sequences = (i < len(self.units) - 1)
            layers.append(LSTM(units, return_sequences=return_sequences))
 
            # Dropout after each LSTM layer to reduce overfitting
            layers.append(Dropout(self.dropout_rate))
 
        layers.append(self.output_layer())
 
        return Sequential(layers)
 
