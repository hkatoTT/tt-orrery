"""orrery_dramwall.py's device clock correction (--clock): each core's records on its chip's common clock. No orrery run."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import orrery_dramwall as W  # noqa: E402


def test_on_one_clock_wraps_and_keeps_the_rest():
    w = [0xD3A10000, 1, 100, 0xFFFFFFF0, 128, 0, 0, 0, 50] + [0] * 7
    got = W.on_one_clock(w, -550.0)  # (a column whose clock is 550 behind: its times move later)
    assert got[2] == 650 and got[3] == (0xFFFFFFF0 + 550) & 0xFFFFFFFF and got[8] == 600
    assert got[:2] == w[:2] and got[4:8] == w[4:8] and w[2] == 100  # (the record itself unchanged)


def test_clock_offsets_by_device_and_logical_core(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"devices": {"0": {"0,0": 0.0, "1,0": -149.5}, "3": {"0,0": 2.0}}}))
    c = W.clock_offsets(str(p))
    assert c == {0: {(0, 0): 0.0, (1, 0): -149.5}, 3: {(0, 0): 2.0}}
    assert W.clock_offsets("") is None


def test_the_machines_clock_table_covers_every_worker():
    d = json.loads((Path(__file__).resolve().parents[1] / "calib" / "data" / "bh-galaxy-clock.json").read_text())
    gx, gy = d["grid"]
    assert len(d["devices"]) == 32 and all(len(m) == gx * gy for m in d["devices"].values())
