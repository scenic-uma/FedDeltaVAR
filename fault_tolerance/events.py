"""
Append-only event log of each node. Every event is written to disk at once,
so a node that crashes (os._exit) keeps the events that led to the crash.
The fault-tolerance analysis is computed afterwards from these logs.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

FIELDS = ["t", "node", "event", "round", "epoch", "alg", "detail"]

class EventLog:
    def __init__(self, path: Path, node: str):
        self.node = node
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        self._f = open(path, "a", newline="", buffering=1)
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        if new:
            self._w.writeheader()

    def log(self, event: str, round_id=None, epoch=None, alg=None, **detail) -> None:
        self._w.writerow({
            "t": f"{time.time():.6f}",
            "node": self.node,
            "event": event,
            "round": "" if round_id is None else round_id,
            "epoch": "" if epoch is None else epoch,
            "alg": alg or "",
            "detail": json.dumps(detail, default=_json_default) if detail else "",
        })
        self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "item"):
        return o.item()
    return str(o)
