from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from keras_tuner import Hyperband
from ..base import BaseAlgorithm
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from algorithms.utils import cast_data
from typing import Dict
from settings.config import ROOT_PATH

ARTIFACTS_DIR = ROOT_PATH / "resources" / "artifacts"

import logging
import numpy as np
import tensorflow as tf
import json

# This patch makes the JSON encoder accept NumPy types
def default_np(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError

# Apply the patch to the json module
json.JSONEncoder.default = lambda self, obj: default_np(obj)

logger = logging.getLogger(__name__)

class CentLSTM(BaseAlgorithm):

    def __init__(
        self,
        lookback: int,
        n_features: int,
        epochs: int,
        tuning_epochs: int = 10,
        batch_size: int = 128,
        use_early_stopping: bool = True,
        verbose = False
    ):
        super().__init__(verbose = verbose)

        # Lookback window for time-series input (number of past timesteps)
        self.lookback = lookback
        # Number of features in the input data
        self.n_features = n_features
        # Number of epochs to use during hyperparameter tuning
        self.tuning_epochs = tuning_epochs
        # Placeholder to store the best hyperparameters found during tuning
        self.hyperparameters = None
        self.batch_size = batch_size
        self.epochs = epochs
        self.use_early_stopping = use_early_stopping

    def create_early_stopping_callback(self):
        """Create EarlyStopping callback to prevent overfitting."""
        return tf.keras.callbacks.EarlyStopping(
            monitor = "val_loss",
            patience = 10,
            restore_best_weights = True,
            min_delta = 1e-5
        )

    def build_lstm_architecture(self, hp):
        """Build an LSTM architecture for hyperparameter tuning."""

        # Define hyperparameters to be searched
        units_1 = hp.Int("units_1", 50, 200, step=50)         # Number of units in the first LSTM layer
        units_2 = hp.Int("units_2", 50, 200, step=50)         # Number of units in the second LSTM layer
        dropout_1 = hp.Float("dropout_1", 0.1, 0.5, step=0.1) # Dropout after first LSTM layer
        dropout_2 = hp.Float("dropout_2", 0.1, 0.5, step=0.1) # Dropout after second LSTM layer
        dense_units = hp.Int("dense_units", 32, 128, step=32) # Units in the fully connected layer
        lr = hp.Float("lr", 1e-4, 5e-3, sampling="log")       # Learning rate for the optimizer

        # Build the LSTM model using the sampled hyperparameters
        model = Sequential([
            Input(shape=(self.lookback, self.n_features)),              # Time-series input shape
            LSTM(units_1, return_sequences=True),             # First LSTM layer (outputs sequence)
            Dropout(dropout_1),                               # Dropout for regularization
            LSTM(units_2),                                    # Second LSTM layer (outputs vector)
            Dropout(dropout_2),                               # Dropout for regularization
            Dense(dense_units, activation="relu"),            # Fully connected layer
            Dense(1)                                          # Final regression output
        ])

        # Compile the model using the tuned learning rate
        model.compile(
            optimizer = tf.optimizers.Adam(learning_rate=lr),
            loss="mse"
        )

        return model
    
    def build_lstm_from_hp(self, hp) -> Sequential:
        """Wrapper to build model from existing hyperparameters."""
        return self.build_lstm_architecture(hp)

    def tune_lstm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> None:
        """
        Perform hyperparameter optimization using Hyperband.
        """

        """Create required directories if they do not exist. Call explicitly at startup."""
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        
        tuner = Hyperband(
            hypermodel = lambda hp: self.build_lstm_architecture(hp),
            objective = "val_loss",          # Optimizing for lowest validation loss
            max_epochs = self.tuning_epochs,                 # Max training epochs per trial
            factor = 3,                      # Downsampling factor for Hyperband rounds
            directory = str(ARTIFACTS_DIR),
            project_name = "tuning_CentLSTM",
            overwrite = True
        )

        # Cast to correct dtype
        X_train, y_train = cast_data(X_train, y_train)
        X_val, y_val = cast_data(X_val, y_val)

        # Launch the hyperparameter search
        tuner.search(
            X_train, y_train,
            validation_data = (X_val, y_val),
            epochs = self.tuning_epochs,
            batch_size = self.batch_size,
            verbose = 1 if self.verbose else 0
        )

        # Retrieve the best hyperparameters found during the search
        self.hyperparameters = tuner.get_best_hyperparameters(1)[0]

        if self.verbose:
            logger.info(f"[CentLSTM] Best hyperparameters: {self.hyperparameters.values.items()}")

        # Build a final LSTM model using the best hyperparameters
        self.global_model = tuner.hypermodel.build(self.hyperparameters)

    def fit(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ):
        """
        Continual LSTM training function.
        """
        # Insufficient data → skip round
        if X_train.shape[0] == 0:
            if self.verbose:
                logger.warning("[CentLSTM] Empty training set. Skipping round.")
            return None

        # Cast to correct dtype
        X_train, y_train = cast_data(X_train, y_train)
        X_val,   y_val   = cast_data(X_val,   y_val)

        # First round: model doesn't exist → perform tuning and initial training
        if self.global_model is None:
            if self.verbose:
                logger.info("[CentLSTM] First round: performing hyperparameter tuning.")
                
            if self.hyperparameters is None:
                self.tune_lstm(X_train, y_train, X_val, y_val)
            else:
                self.global_model = self.build_lstm_from_hp(self.hyperparameters)

            # Initial full training
            self.global_model.fit(
                X_train, y_train,
                validation_data = (X_val, y_val),
                epochs = self.epochs,
                batch_size = self.batch_size,
                verbose = 1 if self.verbose else 0,
                callbacks=[self.create_early_stopping_callback()] if self.use_early_stopping else [],
                shuffle = False
            )
        
        else:
            # Subsequent rounds: continue training from existing weights
            if self.verbose:
                logger.info("[CentLSTM] Continual round: resuming training from previous weights.")

            self.global_model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=1 if self.verbose else 0,
                callbacks=[self.create_early_stopping_callback()],
                shuffle=False
            )

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluates the model on the given data (MSE, MAE and R²).
        """

        # Predictions
        y_pred = self.global_model.predict(X_test, verbose=0).flatten()

        return {
            "mse": mean_squared_error(y_test.flatten(), y_pred),
            "mae": mean_absolute_error(y_test.flatten(), y_pred),
            "r2": r2_score(y_test.flatten(), y_pred)
        }
