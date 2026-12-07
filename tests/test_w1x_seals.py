"""W1X's x region seals for the approximate mode's local runs (orrery.drisc.w1x_region, fill.x_seal_records)."""
import struct

from orrery import drisc, fill


def _table(layers=2, c=12, x=None):
    s = 3 + max(c, 8)
    t = [layers, c, 34880, 2176, 0] + [7] * (layers * s)
    return t + (x if x is not None else [])


def test_w1x_region_none_without_x_table():
    assert drisc.w1x_region(_table()) is None
    assert drisc.w1x_region(_table(x=[0, 8704, 0x166340])) is None  # (x_on 0)


def test_w1x_region_reads_words_0_and_2():
    t = _table(x=[1, 8704, 0x166340, 5, 6, 7, 10, 11, 12, 13, 14, 0, 45570, 1892986496])
    reg, words = drisc.w1x_region(t)
    assert reg == 0x166340 and 45570 in words and 1 in words


def test_x_seal_records_match_reader_args():
    rta = {"0,0": [3, 9, 0x166340, 0, 45570, 7, 0, 11], "1,0": [3, 9, 0x166340, 0, 45570, 0, 0],  # (a = 0: none)
           "2,0": [3, 9, 0x166340, 0, 999, 7, 0], "3,1": [0x166340, 0, 45571, 5, 0], "4,0": []}
    recs = fill.x_seal_records(rta, 0x166340, {45570, 45571})
    assert [(r[1], r[2]) for r in recs] == [(0, 0), (3, 1)]
    k, x, y, addr, data = recs[0]
    assert k == "L" and addr == 0x166340 and len(data) == 64
    assert struct.unpack("<I", data[:4])[0] == (45570 << 16) | 7 and data[4:] == bytes(60)
    seen = {"0,0"}
    assert [(r[1], r[2]) for r in fill.x_seal_records(rta, 0x166340, {45570, 45571}, seen)] == [(3, 1)]


def _x_table(layers=4, c=12, d=11):
    """A W1 table with an X table of the old layout (d = 11: before the pacing words) or the new (d = 13)."""
    t = _table(layers, c)
    x = [1, 8704, 0x166340] + ([0, 0] if d == 13 else []) + [5, 6, 7, 10, 11, 12, 13, 14]
    wins = []
    for j in range(layers):
        wins += [0 if j == 0 else 100 + j - 1, 100 + j, 0x70000000 + j] if j != 2 else [0, 0, 0]
    lists = []
    for b in range(8):
        lists += [1, 3 + b, 2, 7, b]  # (one core a bank: NoC x, y, a, k)
    offs0 = d + 3 * layers + 8
    offs = [offs0 + 5 * b for b in range(8)]
    return t + x + wins + offs + lists


def test_w1x_windows_finds_either_layout():
    for d in (11, 13):
        t = _x_table(d=d)
        x0 = 5 + 4 * 15
        assert drisc.w1x_windows(t) == (x0, x0 + d)
        assert drisc.w1x_layout(t)["banks"] == [5, 6, 7, 10, 11, 12, 13, 14]  # (after the pacing words, or not)
    assert drisc.w1x_windows(_table()) is None


def test_w1x_table_one_window_sets_every_window():
    t = _x_table()
    x0, xw = drisc.w1x_windows(t)
    t2 = drisc.w1x_table_one_window(t, 3)
    assert len(t2) == len(t) and t2[:xw] == t[:xw] and t2[xw + 12:] == t[xw + 12:]
    assert all(t2[xw + 3 * j:xw + 3 * j + 3] == [102, 103, 0x70000003] for j in range(4))
    assert drisc.w1x_table_one_window(_table(), 1) == _table()


def _xo_table(layers=4, c=12, flags=1, o=True):
    """A W1 table with the X table of the O-table layout (d = 14: word 13 the O table's offset from the X table's start,
    GLM53_W1X_O) and, with `o`, an O table after the X lists (the GLM-5.3-Flash W1 DRISC kernel, drisc_w1.cpp)."""
    t = _table(layers, c)
    head = [flags, 8704, 0x10F100, 0, 0, 5, 6, 7, 10, 11, 12, 13, 14]
    xwins, owins = [], []
    for j in range(layers):
        xwins += [0 if j == 0 else 100 + j - 1, 100 + j, 0x70000000 + j] if j != 2 else [0, 0, 0]
        owins += [0 if j == 0 else 200 + j - 1, 200 + j, 0x71000000 + j] if j != 2 else [0, 0, 0]
    xlists, olists = [], []
    for b in range(8):
        xlists += [1, 3 + b, 2, 7, b]
        olists += [2, 3 + b, 3, 16, 0, 4 + b, 3, 16, 16]
    d = 14
    xoffs = [d + 3 * layers + 8 + 5 * b for b in range(8)]
    o_off = d + 3 * layers + 8 + 5 * 8
    ooffs = [o_off + 2 + 3 * layers + 8 + 9 * b for b in range(8)]
    x = head + [o_off if o else 0] + xwins + xoffs + xlists
    if o:
        x += [8704, 0x153140] + owins + ooffs + olists
    return t + x


def test_w1x_layout_o_table_and_flags():
    t = _xo_table()
    lay = drisc.w1x_layout(t)
    x0 = 5 + 4 * 15
    assert lay["x0"] == x0 and lay["xor"] == 0 and lay["banks"] == [5, 6, 7, 10, 11, 12, 13, 14]
    assert [(r["name"], r["addr"], r["rw"] - x0) for r in lay["regions"]] == [("x", 0x10F100, 14), ("o", 0x153140, 14 + 12 + 8 + 40 + 2)]
    assert drisc.w1x_windows(t) == (x0, x0 + 14)
    assert drisc.w1x_bank_list(t, lay, lay["regions"][1], 3) == [(6, 3, 16, 0), (7, 3, 16, 16)]
    t2 = drisc.w1x_table_one_window(t, 3)
    xw, ow = lay["regions"][0]["rw"], lay["regions"][1]["rw"]
    assert all(t2[xw + 3 * j:xw + 3 * j + 3] == [102, 103, 0x70000003] for j in range(4))
    assert all(t2[ow + 3 * j:ow + 3 * j + 3] == [202, 203, 0x71000003] for j in range(4))
    assert len(t2) == len(t)
    # (no O table: word 13 0, the X lists to the table's end)
    lay = drisc.w1x_layout(_xo_table(o=False))
    assert [r["name"] for r in lay["regions"]] == ["x"]
    # (the tests' switches GLM53_W1X_TEST in the head word: x_on still, the stride kept, the seals' xor 0x8000)
    for flags in (0x11, 0x31, 0x51, 0x81, 0x1001, 0x1000001, 0x1001001):  # (bit 24: GLM53_W1X_DMA=2)
        t = _xo_table(flags=flags)
        assert drisc.w1_table_stride(t) == 15
        lay = drisc.w1x_layout(t)
        assert lay["flags"] == flags and lay["xor"] == (0x8000 if flags & 0x70 else 0)
        assert drisc.w1x_region(t)[0] == 0x10F100
    assert drisc.w1x_layout(_xo_table(flags=0x10)) is None  # (x_on 0)
    assert drisc.w1x_layout(_xo_table(flags=0x2000001)) is None  # (a head word past bit 24: not a known X table)


def test_x_seal_records_xor():
    rta = {"0,0": [3, 9, 0x166340, 0, 45570, 7, 0, 11]}
    recs = fill.x_seal_records(rta, 0x166340, {45570}, xor=0x8000)
    assert struct.unpack("<I", recs[0][4][:4])[0] == ((45570 << 16) | 7) ^ 0x8000


def test_waits_any():
    # (a region's windows at rw: per window j the wait word, the fill tag, the copy's address; table[0] the windows)
    def table(waits, fills):
        t = [len(waits)] + [0] * 9
        for w, f in zip(waits, fills):
            t += [w, f, 0x1000 if f else 0]
        return t
    reg = {"rw": 10}
    # (an older kernel: each window waits for the window before's fill tag)
    assert not drisc.w1x_waits_any(table([0, 39362, 39363, 0, 39364], [39362, 39363, 39364, 0, 39365]), reg)
    # (from it: a flag, the region's seal 0)
    assert drisc.w1x_waits_any(table([1, 1, 1, 0, 1], [41026, 41027, 41028, 0, 41029]), reg)
    assert not drisc.w1x_waits_any(table([0, 0, 0], [5, 6, 7]), reg)  # (the tests' GLM53_W1X_READ=0: no waits)


def test_w1_layers_by_tag():
    # (the arming's tags in the entries; MTP's experts op, the 43rd, holds none: not armed, left out)
    t = _table(layers=42)
    s = drisc.w1_table_stride(t)
    for j in range(42):
        t[5 + s * j] = (712 << 6) | (j + 1)
    ops = list(range(100, 143))
    ints = {100 + j: {7, 9, (712 << 6) | (j + 1)} for j in range(42)}
    ints[142] = {7, 9}
    got = drisc.w1_layers(ops, [t, t], ints)
    assert got[100] == 0 and got[141] == 41 and 142 not in got and len(got) == 42
    # (no op with a tag: by order, the ops past the table's layers left out)
    assert drisc.w1_layers(ops, [t], {n: {1} for n in ops}) == {100 + j: j for j in range(42)}
    assert drisc.w1_layers([5, 9, 11], [_table(layers=2)]) == {5: 0, 9: 1}
