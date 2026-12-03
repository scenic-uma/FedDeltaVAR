"""
Exactly-once bookkeeping for closed-form (sufficient-statistics) algorithms.

Every time a node turns a freshly drawn batch into local statistics
(A_i, B_i, S_i, n_i) the batch gets a per-(node, algorithm) sequence number.

* Fault-tolerant protocol: the node keeps the statistics of its batches. A
  contribution is the sum of the kept batches NOT covered by the requester's
  high-water mark (HWM[node] >= seq), so a contribution lost together with a
  crashed leader is simply re-sent to the next one, and a batch already
  incorporated is never counted twice. Batches are only garbage-collected once
  the state that contains them has two successors on the chain of states this
  node adopted (they can no longer be on an orphaned branch).
* Baseline protocol: the same numbering is used only for auditing (nothing is
  retained), so lost and duplicated observations can be counted.
"""

from __future__ import annotations

import numpy as np


class PendingStore:
    def __init__(self):
        self.next_seq = 1
        self.entries: dict[int, dict] = {}      # seq -> {fetch_id, round, n_rows, update}
        self.fetch_to_seq: dict[int, int] = {}  # one seq per drawn batch, even if retrained

    # ---------------------------------------------------------------- creation
    def add(self, fetch_id: int, round_id: int, update: tuple) -> tuple[int, bool]:
        """
        Registers the statistics of a batch. Returns (seq, is_new).
        """
        if fetch_id in self.fetch_to_seq:
            return self.fetch_to_seq[fetch_id], False
        seq = self.next_seq
        self.next_seq += 1
        self.fetch_to_seq[fetch_id] = seq
        self.entries[seq] = {"fetch_id": fetch_id, "round": round_id,
                             "n_rows": int(update[3]), "update": update}
        return seq, True

    # ---------------------------------------------------------------- pruning
    def drop_upto(self, hwm_self: int) -> list[int]:
        dropped = [s for s in self.entries if s <= hwm_self]
        for s in dropped:
            del self.entries[s]
        return sorted(dropped)

    def drop(self, seqs) -> None:
        for s in seqs:
            self.entries.pop(s, None)

    # -------------------------------------------------------------- aggregation
    def seqs(self) -> list[int]:
        return sorted(self.entries)

    def aggregate(self, min_seq: int = 1) -> tuple[tuple | None, list[int]]:
        """
        Sum of the pending statistics with seq >= min_seq as one update (A, B, S, n, elapsed).
        """
        seqs = [s for s in self.seqs() if s >= min_seq]
        if not seqs:
            return None, []
        A = B = None
        S = 0.0
        n = 0
        elapsed = 0.0
        for s in seqs:
            A_i, B_i, S_i, n_i, el = self.entries[s]["update"]
            A = np.array(A_i, dtype=float) if A is None else A + A_i
            Bi = np.asarray(B_i, dtype=float).reshape(-1, 1)
            B = Bi.copy() if B is None else B + Bi
            S += float(S_i)
            n += int(n_i)
            elapsed = max(elapsed, float(el))
        return (A, B, S, n, elapsed), seqs

    # ------------------------------------------------------------- persistence
    def to_state(self) -> dict:
        return {"next_seq": self.next_seq, "entries": self.entries, "fetch_to_seq": self.fetch_to_seq}

    @classmethod
    def from_state(cls, state: dict) -> "PendingStore":
        p = cls()
        p.next_seq = state["next_seq"]
        p.entries = state["entries"]
        p.fetch_to_seq = state["fetch_to_seq"]
        return p


def merge_batches(into: dict, extra: dict | None) -> dict:
    """
    Merges {node: [seqs]} maps (multiset semantics: duplicates are kept).
    """
    if not extra:
        return into
    for node, seqs in extra.items():
        into.setdefault(node, []).extend(int(s) for s in seqs)
    return into


def overlaps_hwm(batches: dict | None, hwm: dict) -> list[tuple[str, int]]:
    """
    (node, seq) pairs in `batches` that are already covered by `hwm`.
    """
    out = []
    for node, seqs in (batches or {}).items():
        h = int(hwm.get(node, 0))
        out.extend((node, int(s)) for s in seqs if int(s) <= h)
    return out

def gaps_hwm(batches: dict | None, hwm: dict) -> list[tuple[str, int, int]]:
    """
    (node, first_seq, expected_seq) for every node whose batches in `batches` do not
    continue `hwm` exactly (h+1, h+2, ... without holes). Accepting such a contribution
    would move the node's high-water mark past batches that never entered the state,
    and those batches could then be garbage-collected and lost (e.g. when an intermediate
    leader forwards statistics it collected against the state of another branch).
    """
    out = []
    for node, seqs in (batches or {}).items():
        s = sorted(int(x) for x in seqs)
        if not s:
            continue
        h = int(hwm.get(node, 0))
        if s[0] != h + 1 or s != list(range(s[0], s[0] + len(s))):
            out.append((node, s[0], h + 1))
    return out
