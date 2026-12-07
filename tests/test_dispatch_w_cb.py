"""dispatch_w_cb: a program with circular buffers takes the dispatcher dispatch_w_cb_base + col x columns + row x rows
more cycles (its CB config's multicast, the farthest CB core range's extent), whatever its CB count
(orrery.ring.cb_rects / cb_write_cycles / write_cycles)."""

from orrery import ring

CB = [{"index": 0, "address": 1024, "size": 2048}]
CB2 = [{"index": 0, "address": 4096, "size": 2048}, {"index": 1, "address": 8192, "size": 64}]


class _Prog:
    def __init__(self, cbs: dict, cores=None):
        self.d = {"kernels": [{"runtime_args": {}}], "program_config": {}, "circular_buffers": cbs}
        self._cores = cores or list(cbs)

    def groups(self):
        return [{"core_list": list(self._cores)}]


def _rect(x0, y0, cols, rows, cbs):
    return {f"{x},{y}": cbs for y in range(y0, y0 + rows) for x in range(x0, x0 + cols)}


T = {"dispatch_w_base": 1190, "dispatch_w_core": 45, "dispatch_w_group": 1350, "dispatch_w_rta": 1}
ON = dict(T, dispatch_w_cb=1, dispatch_w_cb_base=351, dispatch_w_cb_col=36, dispatch_w_cb_row=18)


def test_cb_rects():
    assert ring.cb_rects(_Prog({})) == []
    assert ring.cb_rects(_Prog({"0,0": []})) == []  # (an empty list: no CBs there)
    assert ring.cb_rects(_Prog(_rect(0, 0, 12, 10, CB))) == [(12, 10)]
    assert ring.cb_rects(_Prog(_rect(2, 3, 8, 2, CB))) == [(8, 2)]
    # (two CB configs: one range each)
    assert ring.cb_rects(_Prog({**_rect(0, 0, 4, 2, CB), **_rect(0, 5, 8, 1, CB2)})) == [(4, 2), (8, 1)]


def test_cb_write_cycles_off_and_on():
    p = _Prog(_rect(0, 0, 12, 10, CB))
    assert ring.cb_write_cycles(p, T) == 0
    assert ring.cb_write_cycles(_Prog({}), ON) == 0
    assert ring.cb_write_cycles(_Prog(_rect(0, 0, 1, 1, CB)), ON) == 351 + 36 + 18  # (device bench point E1rwc8: +405)
    assert ring.cb_write_cycles(_Prog(_rect(0, 0, 8, 2, CB)), ON) == 351 + 36 * 8 + 18 * 2  # (E16rwc32: +675)
    assert ring.cb_write_cycles(_Prog(_rect(0, 0, 8, 8, CB)), ON) == 351 + 36 * 8 + 18 * 8  # (E64rwc32: +780)
    assert ring.cb_write_cycles(p, ON) == 351 + 36 * 12 + 18 * 10  # (EGrwc8..32: +945)
    # (several ranges: the farthest one's extent, the base once)
    two = _Prog({**_rect(0, 0, 4, 2, CB), **_rect(0, 5, 8, 1, CB2)})
    assert ring.cb_write_cycles(two, ON) == 351 + max(36 * 4 + 18 * 2, 36 * 8 + 18)


def test_write_cycles_adds_cb():
    p = _Prog(_rect(0, 0, 12, 10, CB))
    off = ring.write_cycles(p, T)[0]
    assert off == 1190  # (no runtime args with dispatch_w_rta)
    assert ring.write_cycles(p, ON)[0] == off + 351 + 36 * 12 + 18 * 10


# dispatch_w_cb 2: one multicast a tt-metal CB core range
ON2 = dict(ON, dispatch_w_cb=2, dispatch_w_cb_rect=515, dispatch_w_cb_rect_col=12, dispatch_w_cb_rect_row=0)
CB26 = [{"index": i, "address": 1024 + 64 * i, "size": 64} for i in range(26)]


def test_cb_ranges_gf7103_shapes():
    grid = _rect(0, 0, 12, 10, CB)
    assert ring.cb_ranges(_Prog(grid)) == [(0, 0, 11, 9)]
    chk = {f"{x},{y}": CB26 for y in range(10) for x in range(12) if (x + y) % 2 == 0}  # (ECK: 60 one-core ranges)
    assert len(ring.cb_ranges(_Prog(chk))) == 60
    rows = {k: v for y in range(0, 10, 2) for k, v in _rect(0, y, 12, 1, CB26).items()}  # (ERW: 5 of 12 x 1)
    assert sorted(ring.cb_ranges(_Prog(rows))) == [(0, y, 11, y) for y in range(0, 10, 2)]
    bands = {}  # (EBD: 5 bands of 12 x 2, each its own CB size: 5 configs)
    for b in range(5):
        bands.update(_rect(0, 2 * b, 12, 2, [{"index": 0, "address": 1024, "size": 2048 * (b + 1)}]))
    assert len(ring.cb_ranges(_Prog(bands))) == 5


def test_cb_write_cycles_form2():
    one = 351 + 36 * 12 + 18 * 10
    assert ring.cb_write_cycles(_Prog(_rect(0, 0, 12, 10, CB)), ON2) == one  # (the same as form 1 for one range)
    chk = {f"{x},{y}": CB for y in range(10) for x in range(12) if (x + y) % 2 == 0}
    assert ring.cb_write_cycles(_Prog(chk), ON2) == 351 + 36 + 18 + 59 * (515 + 12)  # (31,498: +23.3 us, device 23.4)
    assert ring.cb_write_cycles(_Prog(chk), ON) == one  # (form 1: one config, its bounding box the whole grid: 1.6 us)
    rows = {k: v for y in range(0, 10, 2) for k, v in _rect(0, y, 12, 1, CB).items()}
    assert ring.cb_write_cycles(_Prog(rows), ON2) == 351 + 36 * 12 + 18 + 4 * (515 + 12 * 12)
    assert ring.cb_write_cycles(_Prog(rows), dict(ON2, dispatch_w_cb_rect_row=7)) == (
        351 + 36 * 12 + 18 + 4 * (515 + 12 * 12 + 7))


def test_cb_ranges_split_like_tt_metal():
    # (a CB on the whole 4 x 2 grid made before a CB on core (1, 0) alone: tt-metal splits the grid around the core)
    cbs = {}
    for y in range(2):
        for x in range(4):
            cbs[f"{x},{y}"] = [{"index": 16, "address": 1024, "size": 64}]
    cbs["1,0"] = cbs["1,0"] + [{"index": 0, "address": 2048, "size": 64}]
    rs = ring.cb_ranges(_Prog(cbs))
    assert sorted(rs) == sorted([(0, 0, 0, 1), (2, 0, 3, 1), (1, 1, 1, 1), (1, 0, 1, 0)])
    assert ring.unique_cb_ranges([[(0, 0, 3, 1)], [(1, 0, 1, 0)], [(0, 0, 3, 1)]]) == rs


def test_cb_ranges_from_the_dump():
    p = _Prog(_rect(0, 0, 12, 10, CB))
    p.d["cb_config_ranges"] = ["0,0,11,4", "0,5,5,9", "6,5,11,9"]  # (tt-metal's own list wins over the inference)
    assert ring.cb_ranges(p) == [(0, 0, 11, 4), (0, 5, 5, 9), (6, 5, 11, 9)]
    assert ring.cb_write_cycles(p, ON2) == 351 + 36 * 12 + 18 * 5 + 2 * (515 + 12 * 6)
