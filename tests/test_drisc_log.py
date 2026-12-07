"""The DRISC log's reader (tools/orrery_drisc_windows.py): windows by pauses, the bytes
during an enqueue by label, the step's and the rounds' rows."""
import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[1] / "tools" / "orrery_drisc_windows.py"
_s = importlib.util.spec_from_file_location("drisc_windows", _p)
dw = importlib.util.module_from_spec(_s)
_s.loader.exec_module(dw)

LABELS = [("w1", 0x1000, 0x2000), ("x", 0x8000, 0x9000)]


def _rec(rows):
    """rows: (t0, t1, addr, len, kind, noc_kind) -> LOG_COLS rows (far 0, posted 1, noc 0)."""
    return np.array([[t0, t1, a, ln, 0, k, nk, 1, 0] for t0, t1, a, ln, k, nk in rows], dtype=np.uint64)


def test_windows_split_at_pauses_and_label():
    r = _rec([(100, 0, 0x10, 4096, 0, 0), (200, 0, 0x10, 4096, 1, 0), (210, 260, 0x1100, 2048, 2, 1),
              (5000, 0, 0x20, 4096, 1, 0), (5010, 5100, 0x8040, 1024, 2, 1), (5020, 5030, 0x40, 4, 2, 0),
              (5040, 5050, 0x3000, 64, 2, 4)])  # (a read and an atomic: left out)
    st, en, by = dw.windows(dw.ev_arrays(r, LABELS), 1000, len(LABELS) + 3)
    assert list(st) == [100, 5000] and list(en) == [260, 5100]
    names = dw.cat_names(LABELS)
    assert by[0, names.index("w1")] == 2048 and by[0, names.index("dma")] == 4096
    assert by[1, names.index("x")] == 1024 and by[1, names.index("dma")] == 4096 and by[1, names.index("other")] == 0


def test_chip_during_counts_bytes_in_the_interval():
    a = dw.ev_arrays(_rec([(100, 0, 0, 4096, 1, 0), (300, 400, 0x1004, 512, 2, 1), (900, 950, 0x9100, 64, 2, 1)]),
                     LABELS)
    ch = dw.Chip([a], len(LABELS) + 3)
    names = dw.cat_names(LABELS)
    b = ch.during(50, 350)
    assert b[names.index("dma")] == 4096 and b[names.index("w1")] == 512 and b[names.index("other")] == 0
    b = ch.during(500, 1000)
    assert b.sum() == 64 and b[names.index("other")] == 64


def test_step_and_round_rows():
    rec = {(0, 7): _rec([(150, 0, 0, 1000, 1, 0), (260, 300, 0x8000, 256, 2, 1)])}
    order = [10, 11, 12]
    meta_s = {"chips": [5], "progs": {"5": [[10, 100, 200], [11, 250, 320], [12, 330, 400]]}}
    rows = dw.step_rows(meta_s, rec, LABELS, [10], order)
    r = rows[(10, 0)]
    assert r["dur"] == 100 and r["dma"] == 1000 and r["wr"] == {} and r["next"] == 11 and r["wr2"] == {"x": 256}
    meta_r = {"chips": [5], "rounds": [{"kind": "k", "ri": 0, "rnd": {"0": 10},
                                        "progs": {"5": [[10, 100, 200], [11, 250, 320]]}}]}
    meta_r["rounds"].append(dict(meta_r["rounds"][0]))  # (a later call's round from the runs cache: counted once)
    rr = dw.round_rows(meta_r, rec, LABELS, [10], order)
    assert len(rr[(10, 0)]) == 1
    assert rr[(10, 0)][0]["dma"] == 1000 and rr[(10, 0)][0]["wr2"] == {"x": 256} and rr[(10, 0)][0]["ri"] == 0


def test_by_kind_sums_over_the_kind():
    rec = {(0, 7): _rec([(150, 0, 0, 1000, 1, 0), (260, 300, 0x8000, 256, 2, 1), (340, 350, 0x1000, 64, 2, 1)])}
    meta = {"chips": [5], "progs": {"5": [[10, 100, 200], [11, 250, 320], [12, 330, 400]]}}
    res = dw.by_kind(meta, rec, LABELS, {10: "op", 11: "ar", 12: "ar"})
    names = dw.cat_names(LABELS)
    assert res["op"][0] == 100 and res["op"][1][names.index("dma")] == 1000
    assert res["ar"][0] == 140 and res["ar"][1][names.index("x")] == 256 and res["ar"][1][names.index("w1")] == 64
