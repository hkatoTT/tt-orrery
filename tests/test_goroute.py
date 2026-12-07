"""The go's arrival from its route (orrery.goroute, dispatch_go_spread 3)."""
import json
import math
from pathlib import Path

from orrery import goroute

ROOT = Path(__file__).resolve().parents[1]


def test_hops_torus():
    # NoC 1 goes west and north, wrapping around the 17 x 12 torus
    assert goroute.hops((16, 3), (15, 3), noc=1) == 1
    assert goroute.hops((16, 3), (16, 2), noc=1) == 1
    assert goroute.hops((16, 3), (16, 4), noc=1) == 11
    assert goroute.hops((16, 3), (16, 4), noc=0) == 1
    assert goroute.hops((1, 2), (16, 11), noc=0) == 15 + 9


def test_chip0_matches_v2_table():
    # the measured Galaxy's chip 0 (harvested column 13, the dispatcher on column 16): the computed arrival is
    # go_offsets.json (chip 0's per-core kernel entries less the clock offsets, measured on the device) within a
    # few hops' worth
    cols = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 14, 15]
    phys = {(x, y): (cols[x], y + 2) for x in range(12) for y in range(10)}
    v2p = {(15, 3): (16, 3)}
    got = goroute.chip_offsets(lambda vx, vy: v2p[(vx, vy)], phys, {"noc_hop": 9})
    meas = {(x, y): o for x, y, o in json.loads((ROOT / "engine/data/bh/go_offsets.json").read_text())["offsets"]}
    d = [got[c] - meas[c] for c in phys]
    mean = sum(d) / len(d)
    rms = math.sqrt(sum((v - mean) ** 2 for v in d) / len(d))
    assert min(got.values()) == 0 and max(got.values()) == 9 * 25
    assert rms < 15, rms
