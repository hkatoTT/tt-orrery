"""The kernel config ring's defaults for a step run (orrery.ring): the ring's size when a capture records none, and the
gap model (orrery.dispatch_ring.GapModel) calibrated from two device profiles of a GLM-5.3-Flash decode step whose
trace allocator choices were logged (engine/data/bh/ring_gaps/profile_*.json.gz: per program the allocator's
choice, its kernel time and the gap before it).
"""

from __future__ import annotations

import os
from functools import lru_cache

from .dispatch_ring import GapModel, load_traces

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "data", "bh", "ring_gaps")
RING_BASE = 112000 - 41344  # tt-metal's kernel config ring on a Blackhole worker core (bytes, worker_l1_size 1,460,864)
RING = RING_BASE + 24 * 1024  # the ring of the calibration runs: opened 24 KB wider
CALIBRATION = ("profile_0", "profile_1")


@lru_cache(maxsize=None)
def gap_model() -> GapModel:
    """W per kernel set (its gap when it waited for the previous program) and kernel times, from the two profiles with
    their allocator logs."""
    pairs = []
    for name in CALIBRATION:
        t = load_traces(os.path.join(DATA, f"{name}.json.gz"))[0]
        pairs.append((t["nodes"], [tuple(p) for p in t["profile"]]))
    return GapModel.calibrate(pairs)
