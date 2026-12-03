"""
Disk cache for the cleaned, split datasets produced by the dataset loaders.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

from settings.config import ROOT_PATH, DATASET_PATH

CACHE_DIR = Path(os.environ.get("FEDDELTA_PARTITION_CACHE_DIR", ROOT_PATH / ".partition_cache"))

# loader sources whose changes must invalidate the cache
_SOURCES = [
    ROOT_PATH / "settings" / "data.py",
    ROOT_PATH / "settings" / "outlier_clean.py",
    ROOT_PATH / "settings" / "data_type" / "loaders" / "datasets.py",
    ROOT_PATH / "settings" / "data_type" / "loaders" / "synthetic.py",
]


def enabled() -> bool:
    return os.environ.get("FEDDELTA_PARTITION_CACHE", "1") != "0"


def _fingerprint(params: dict) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    for src in _SOURCES:
        if src.exists():
            h.update(src.read_bytes())
    # data files: size + mtime is enough to notice a re-download or a conversion
    data_root = DATASET_PATH / params.get("data_type", "")
    if data_root.exists():
        for f in sorted(data_root.rglob("*")):
            if f.is_file():
                st = f.stat()
                h.update(f"{f.relative_to(data_root)}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()[:24]


def cached(params: dict, compute):
    """
    Returns compute() for these params, from disk when possible. A file lock
    makes parallel partitions of the same dataset wait for the first one
    instead of all computing it at the same time.
    """
    if not enabled():
        return compute()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _fingerprint(params)
    path = CACHE_DIR / f"{params.get('dataset_name', 'dataset')}_{key}.pkl"
    lock_path = CACHE_DIR / f".{path.name}.lock"
    with open(lock_path, "w") as lock:
        t_wait = time.time()
        fcntl.flock(lock, fcntl.LOCK_EX)   # released when the file is closed
        waited = time.time() - t_wait
        if waited > 1:
            print(f"[SYSTEM] Waited {waited:.0f}s for another process preparing the same dataset", flush=True)
        if path.exists():
            try:
                with open(path, "rb") as f:
                    result = pickle.load(f)
                print(f"[SYSTEM] Cleaned dataset loaded from cache ({path.name}): "
                      f"skipping outlier repair and stationarity tests", flush=True)
                return result
            except Exception as e:
                print(f"[SYSTEM] Cache file unreadable ({e!r}); recomputing", flush=True)
        t0 = time.time()
        result = compute()
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        print(f"[SYSTEM] Cleaned dataset computed in {time.time() - t0:.0f}s and cached as {path.name} "
              f"(later runs will reuse it)", flush=True)
        return result
