from abc import abstractmethod
from sklearn.metrics import r2_score, mean_squared_error
from algorithms.utils import cast_data
from ..base import FederatedAlgorithm
from algorithms.federated.aggregation.base import BaseAggregation
from typing import Any, Tuple

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"Could not set memory growth: {e}")
 
import gc
import numpy as np
import time
 
class FedRNN(FederatedAlgorithm):
    """
    Base class of the Keras models trained locally by gradient descent
    (FedGRU, FedLSTM and FedLinear) and combined with an aggregation
    method (FedAvg, FedProx or FedNova).
    """
    def __init__(
        self,
        lookback: int,
        n_features: int,
        aggregation_method: BaseAggregation,
        units: list[int],
        dropout_rate: float = 0.2,
        mu: float = 0.0,
        use_early_stopping: bool = False,
        task_type: str = "regression",
        verbose: bool = False
    ):
        super().__init__(verbose=verbose)
 
        # Number of past timesteps fed as input to the recurrent layers
        self.lookback = lookback
 
        # Dimensionality of each input timestep
        self.n_features = n_features
 
        # List of hidden units per recurrent layer (e.g. [64, 32])
        self.units = units
 
        # Dropout probability applied after each recurrent layer
        self.dropout_rate = dropout_rate
 
        # Weighted sum accumulator for FedAvg/FedProx aggregation
        self.weighted_sum = None

        self.use_early_stopping = use_early_stopping
 
        # Sum of local steps weighted by samples (used by FedNova)
        self.tau_weighted_sum = None
 
        # FedProx proximal term coefficient; 0.0 disables the proximal penalty
        self.mu = mu
 
        # Aggregation strategy injected at construction time (e.g. FedAvg, FedProx)
        self.aggregation_method = aggregation_method

        self.task_type = task_type
 
    # ── Abstract interface ────────────────────────────────────────────────────
    @abstractmethod
    def build_architecture(self):
        """
        Build and return the Keras Sequential model for this RNN variant.
        """

    def output_layer(self) -> tf.keras.layers.Layer:
        """
        Linear output layer shared by every subclass.
        """
        return tf.keras.layers.Dense(1, activation="linear")

    @staticmethod
    def serialize_update(update) -> dict:
        """
        Serializes this node's local update into a JSON-safe dict for transmission
        to the leader.
        """
        w_i, w_global, n_i, tau_i, elapsed = update

        return {
            "w": [layer.tolist() for layer in w_i],
            "n_rows": int(n_i),
            "tau": int(tau_i),
            "elapsed": elapsed,
        }

    @staticmethod
    def deserialize_update(stats: dict):
        """
        Reconstructs a local update tuple from its serialized form, ready to
        be folded into the leader's aggregation.
        """
        w_i = [np.array(layer) for layer in stats["w"]]
        # w_global is reconstructed by the aggregator from its own state
        return (w_i, None, stats["n_rows"], stats["tau"], stats["elapsed"])
        
    @staticmethod
    def serialize_global_model(global_model) -> list:
        """
        Returns just the weights for broadcasting over the network.
        """
        return [w.tolist() for w in global_model.get_weights()]

    def deserialize_global_model(self, weights_list: list):
        """
        Rebuilds/updates the local Keras model with weights received
        from the leader.
        """
        weights = [np.array(w) for w in weights_list]

        if self.global_model is None:
            self.global_model = self.build_architecture()

        self.global_model.set_weights(weights)
        return self.global_model
 
    # ── Callbacks ────────────────────────────────────────────────────────────
 
    def create_early_stopping_callback(self):
        """
        Return an EarlyStopping callback that monitors validation loss.
        """
        return tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            min_delta=1e-5
        )
 
    # ── Local training ───────────────────────────────────────────────────────
 
    def fit(self, X_i, y_i, X_val, y_val, nn_epochs: int, batch_size: int, node_seed: int = None) -> Tuple:
        """
        Trains a local copy of the global model on this node's data for one round.
        """
        try:
            # Ensure data is in the expected numpy/float32 format
            X_i, y_i = cast_data(X_i, y_i)
 
            if X_i is None or y_i is None:
                raise ValueError(f" - Alg. {self.__class__.__name__}] Received X_i or y_i = None")

            X_val, y_val = cast_data(X_val, y_val)
 
            start = time.perf_counter()
 
            # ── Model initialisation ──────────────────────────────────────
            if self.global_model is None:
                # First round: no global model exists yet, so build the initial architecture
                if self.verbose:
                    self.logger.info(f" - Alg. {self.__class__.__name__}.fit] Building new model")
                tf.random.set_seed(node_seed)
                local_model = self.build_architecture()
                w_global = None
            else:
                # Subsequent rounds: clone the global model to get an independent local copy.
                if self.verbose:
                    self.logger.info(f" - Alg. {self.__class__.__name__}.fit] Cloning existing global_model")
                w_global = self.global_model.get_weights()
                local_model = tf.keras.models.clone_model(self.global_model)
                local_model.set_weights(w_global)
 
            # ── FedProx proximal term ─────────────────────────────────────
            if w_global is not None and self.mu > 0.0:
                # Freeze a snapshot of the global weights as constants.
                # These will not change during local training.
                w_global_tensors = [tf.constant(w, dtype=tf.float32) for w in w_global]

                # Compute ||w_local - w_global||² summed across all layers.
                proximal_penalty =  tf.add_n([
                        tf.reduce_sum(tf.square(w_loc - w_glob))
                        for w_loc, w_glob in zip(local_model.trainable_weights, w_global_tensors)
                    ])
                
                # total_loss = MSE(y_true, y_pred) + (mu / 2) * ||w_local - w_global||²
                local_model.add_loss((self.mu / 2.0) * proximal_penalty)

            # MSE loss; the proximal term (add_loss), if any, is added automatically
            local_model.compile(
                optimizer=tf.keras.optimizers.Adam(1e-3),
                loss="mse",
                jit_compile=False
            )

            # Build the list of callbacks: early stopping (if enabled) monitors
            # val_loss and restores the best-performing weights instead of the last epoch's weights.
            callbacks = []
            if self.use_early_stopping:
                callbacks.append(self.create_early_stopping_callback())

            effective_batch_size = self.safe_batch_size(X_i.shape[0], batch_size)
 
            # ── Training loop ─────────────────────────────────────────────
            history = local_model.fit(
                X_i, y_i,
                validation_data=(X_val, y_val),
                epochs=nn_epochs,
                batch_size=effective_batch_size,
                verbose=1 if self.verbose else 0,
                callbacks=callbacks,
                shuffle=False  # preserve temporal ordering within each epoch
            )
 
            elapsed = time.perf_counter() - start
 
            # Extract the trained weights to send to the aggregator
            w_i = local_model.get_weights()
 
            # Number of training samples (used for weighted aggregation)
            n_i = len(X_i)
 
            # Total gradient steps performed (used by step-aware aggregation methods)
            actual_epochs = len(history.history["loss"])
            steps_per_epoch = max(n_i // batch_size, 1)
            tau_i = actual_epochs * steps_per_epoch
 
            # Free the local model from memory before returning
            del local_model
 
            return (w_i, w_global, n_i, tau_i, elapsed)
 
        except Exception as e:
            self.logger.error(f" - Alg. {self.__class__.__name__}.fit] Exception: {e}")
            return None, None, 0, 1, 0.0
 
    # ── Global aggregation ───────────────────────────────────────────────────
 
    def complete_aggregation_round(self) -> Any:
        """
        Aggregate all local updates collected during this round into the global model.
        """
 
        # Build the global model on the very first aggregation call
        if self.global_model is None:
            self.global_model = self.build_architecture()
 
        # Delegate to the injected aggregation strategy (FedAvg, FedProx, …)
        self.global_model    = self.aggregation_method.process_global_update(
            global_model     = self.global_model,
            total_samples    = self.round_total_samples,
            weighted_sum     = self.weighted_sum,
            tau_weighted_sum = self.tau_weighted_sum,
            alg              = self
        )
 
        # Reset accumulators so they are clean for the next round
        self.weighted_sum = None
        self.tau_weighted_sum = None
        self.round_total_samples = 0
 
        # Release Keras session state and trigger Python GC to free GPU/CPU memory
        tf.keras.backend.clear_session()
        gc.collect()
 
        return self.global_model
 
    # ── Inference & evaluation ───────────────────────────────────────────────
 
    def predict(self, X) -> np.ndarray:
        """
        Run inference with the current global model and return a flat array.
        """
        if self.global_model is None:
            raise ValueError(f" - Alg. {self.__class__.__name__}.predict] Global model is None")

        preds = self.global_model.predict(X, verbose=0).flatten()

        return preds
 
    def evaluate(self, X_test, y_test) -> dict:
        """
        Evaluate the global model on a held-out test set.
        """
        if self.global_model is None:
            raise ValueError(f" - Alg. {self.__class__.__name__}.evaluate] Global model is None")

        y_pred = self.predict(X_test)
 
        return {
            "mse": mean_squared_error(y_test.flatten(), y_pred),
            "r2": r2_score(y_test.flatten(), y_pred),
            "y_pred": y_pred,
            "y_true": y_test
        }
