import json
import pandas as pd
import numpy as np

from pathlib import Path

class TimeSeriesSampler:
    """
    Consumes a time series strictly sequentially simulating real-time arrival of data.
    """

    def __init__(
        self,
        node_dir: Path,
        train_df: pd.DataFrame,
        logger,
        overlap: int = 0,
        min_batch_size: int = 5,
        max_batch_size: int = 40,
        seed: int | None = None,
    ):
        data_dir = node_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        self.node_dir = node_dir
        self.cursor_path = data_dir / "ts_cursor.json"
        self.consumed_path = data_dir / "consumed.csv"

        self.train_df = train_df.sort_index()
        self.overlap = overlap
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.logger = logger
        
        self.rng = np.random.default_rng(seed)

        if self.cursor_path.exists():
            with open(self.cursor_path) as f:
                self.current_index = json.load(f)["current_index"]
        else:
            self.current_index = 0
            self.save_cursor()

        if not self.consumed_path.exists():
            self.train_df.iloc[0:0].to_csv(self.consumed_path, index=False)

    def save_cursor(self) -> None:
        """
        Persists the current read position to disk, so progress through
        the series survives a node restart.
        """
        with open(self.cursor_path, "w") as f:
            json.dump({"current_index": self.current_index}, f)

    def next_batch(self, verbose: bool = False) -> pd.DataFrame | None:
        """
        Draws the next chunk of the time series, with a random batch size
        between min_batch_size and max_batch_size.
        If the series is exhausted, returns None.
        """
        n = len(self.train_df)
        if self.current_index >= n:
            if verbose:
                self.logger.info(f"- Node {self.node_dir.name}] Time series exhausted. Node is now inactive.")
            return None

        # Randomly sized batch of new rows for this call
        batch_size = int(self.rng.integers(self.min_batch_size, self.max_batch_size + 1))
        end = min(self.current_index + batch_size, n)
        overlap_start = max(0, self.current_index - self.overlap)

        chunk = self.train_df.iloc[overlap_start:end]

        new_rows = self.train_df.iloc[self.current_index:end]
        new_rows.to_csv(self.consumed_path, mode="a", header=False, index=False)

        self.current_index = end
        self.save_cursor()
        
        return chunk

    def peek_next(self, horizon: int) -> pd.DataFrame | None:
        """
        Returns up to `horizon` rows that come right after the current position,
        without consuming them (used to build the walk-forward test windows).
        """
        n = len(self.train_df)
        if self.current_index >= n:
            return None

        end = min(self.current_index + horizon, n)
        return self.train_df.iloc[self.current_index:end]
    
    