"""drisc.w1_table_stride / w1_table_one_layer: a W1 DRISC table with and without the W1X X table after the layers'
entries (the approximate mode's sample rounds take the stride from the layers' entries, not from the whole
length)."""
from orrery import drisc


def _table(layers, c, x_words=0):
    s = 3 + max(c, 8)
    t = [layers, c, 34880, 34816, 2541568]
    for L in range(layers):
        t += [1000 + L, 2000 + L, 3000 + L] + [10 * L + k for k in range(s - 3)]
    if x_words:
        t += [1] + [7000 + k for k in range(x_words - 1)]
    return t, s


def test_stride_without_x_table():
    for c in (5, 9, 12, 22):
        t, s = _table(42, c)
        assert drisc.w1_table_stride(t) == s


def test_stride_with_x_table():
    # (device tables: C 12 1,208 words, C 9 1,082: 573 X words; (len - 5) // 42 would give 28 / 25)
    for c, n in ((12, 1208), (9, 1082)):
        t, s = _table(42, c, 573)
        assert len(t) == n
        assert (len(t) - 5) // 42 != s
        assert drisc.w1_table_stride(t) == s


def test_one_layer_keeps_header_and_x_table():
    t, s = _table(42, 12, 573)
    w = drisc.w1_table_one_layer(t, 7)
    assert len(w) == len(t)
    assert w[:5] == t[:5]
    assert w[5 + 42 * s:] == t[5 + 42 * s:]
    for L in range(42):
        assert w[5 + s * L:5 + s * (L + 1)] == t[5 + s * 7:5 + s * 8]


def test_older_kernel_layout_falls_back():
    # (a table whose entries are not 3 + max(C, 8) words: the length's own stride, as before)
    t = [42, 5, 1, 1, 0] + list(range(42 * 8))
    assert drisc.w1_table_stride(t) == 8
