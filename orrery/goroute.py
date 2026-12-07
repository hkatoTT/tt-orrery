"""The go signal's arrival on each worker core, computed from its route.

The device's dispatcher (tt-metal cq_dispatch_subordinate.cpp, process_go_signal_mcast_cmd) starts a program's
kernels with ONE 4-byte NoC multicast of the go word to the worker grid. On a Blackhole Galaxy every worker core's
kernel entry, put on the chip's common clock with the clock skew bench's table (calib/data/bh-galaxy-clock.json), is
that multicast's route: from the dispatcher's tile (the chip's 13th unharvested Tensix column, row 3)
on NoC 1 (west and north, the torus wrapping), 8.7 cycles a column hop and 9.1 a row hop (3,840 cores of 32
chips: rms 7.9 cycles, max 33; orrery's noc_hop is 9). The raw per-core entries (each core's own wall
clock) spread 0..690 cycles by column: that is mostly the clocks (up to 555 cycles), which go_offsets_wallclock.json
(dispatch_go_spread 1) takes for the go's spread.

dispatch_go_spread 3 (Timing): each core's go lands noc_hop x (its hops on that route) cycles after the first core's,
on every chip with its own harvesting (go_offsets.json, form 2, is chip 0's table of the same thing).
"""
from __future__ import annotations

GRID = (17, 12)            # BH NoC tiles (x, y): the torus each NoC wraps around
SRC_VIRTUAL = (15, 3)      # the dispatcher's tile, virtual coordinates (the first Tensix column after the workers)
NOC = 1                    # the go's NoC (dispatch_s): west (-x) and north (-y)


def hops(src: tuple[int, int], dst: tuple[int, int], noc: int = NOC, grid: tuple[int, int] = GRID) -> int:
    """Router hops from src to dst (physical) on the NoC's torus: NoC 0 goes east and south, NoC 1 west and north."""
    (sx, sy), (dx, dy) = src, dst
    if noc == 1:
        return (sx - dx) % grid[0] + (sy - dy) % grid[1]
    return (dx - sx) % grid[0] + (dy - sy) % grid[1]


def offsets(phys: dict, src: tuple[int, int], hop: int, noc: int = NOC, grid: tuple[int, int] = GRID) -> dict:
    """{key: physical (x, y)} -> {key: cycles after the first core's go}: hop cycles a router hop on the go's route."""
    h = {k: hop * hops(src, p, noc, grid) for k, p in phys.items()}
    m = min(h.values(), default=0)
    return {k: v - m for k, v in h.items()}


def chip_offsets(virtual_to_physical, phys: dict, timing: dict) -> dict:
    """A chip's per-core go offsets: phys {key: physical (x, y)}; the dispatcher's tile from SRC_VIRTUAL through the
    chip's own virtual_to_physical (its harvesting); timing's noc_hop."""
    return offsets(phys, virtual_to_physical(*SRC_VIRTUAL), int(timing.get("noc_hop", 9)))
