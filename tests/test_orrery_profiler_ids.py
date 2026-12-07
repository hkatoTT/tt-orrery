"""The boot's per-core device profiler ids (orrery.launch: profiler_flat_ids, profiler_control,
find_profiler_control, patch_profiler_ids; the timing's boot_profiler_ids). No orrery run."""

import struct

from orrery import launch as L


def _control(n_risc: int, per_bank: int, flat: int, dram: int = 64) -> bytes:
    """A control vector of a firmware build with PROFILER_MAX_RISC_COUNT n_risc (64 words)."""
    w = [0] * 64
    fw = 2 * n_risc
    w[fw + 2], w[fw + 3], w[fw + 4], w[fw + 5], w[fw + 6], w[fw + 7] = dram, 2, 1, 2, flat, per_bank
    for k in range(fw + 12, min(fw + 17, 64)):
        w[k] = dram
    return struct.pack("<64I", *w)


def test_flat_ids_follow_the_hosts_numbering():
    # every Tensix column and the live Ethernet channels, in (x, y) order: (1, 1) is an Ethernet core, (1, 2) the
    # first Tensix core (a capture's probe core at logical (0, 0) holds FLAT_ID 1)
    ids, per_bank = L.profiler_flat_ids(0)
    assert ids[(1, 1)] == 0 and ids[(1, 2)] == 1 and ids[(1, 11)] == 10 and ids[(2, 1)] == 11
    assert sorted(ids.values()) == list(range(len(ids)))
    assert per_bank == -(-len(ids) // 8)
    # a harvested column has no Tensix cores; its Ethernet core stays (Blackhole Galaxy: 130 + 12 -> 18 a bank, as
    # the captures' CORE_COUNT_PER_DRAM)
    ids13, per13 = L.profiler_flat_ids(1 << 10)  # tensix_columns[10] = 13
    assert (13, 5) not in ids13 and (13, 1) in ids13 and len(ids13) == len(ids) - 10 and per13 == 18
    assert ids13[(14, 2)] == ids13[(13, 1)] + 2  # (13, 1), (14, 1), then (14, 2)


def test_control_layout_and_patch():
    for n in L.PROFILER_RISC_COUNTS:
        img = bytearray(1024) + bytearray(_control(n, 18, 1)) + bytearray(256)
        fw = L.profiler_control(bytes(img), 1024, 18)
        assert fw == 2 * n
        L.patch_profiler_ids(img, 1024, fw, 77, (5, 9))
        w = struct.unpack_from("<64I", img, 1024)
        assert (w[fw + 4], w[fw + 5], w[fw + 6], w[fw + 7]) == (5, 9, 77, 18)
    assert L.profiler_control(bytes(2048), 1024, 18) is None  # the profiler off: no layout, the image stays


def test_find_control_in_another_mailbox():
    like = _control(24, 18, 1)
    img = bytearray(4096)
    img[2576:2576 + 256] = _control(24, 18, 98)  # an Ethernet core's own FLAT_ID, the host settings the same
    assert L.find_profiler_control(bytes(img), 2312, 2312 + 1024, like, 48) == 2576
    img[3000:3000 + 256] = _control(24, 18, 3)  # two candidates: none is taken
    assert L.find_profiler_control(bytes(img), 2312, 2312 + 1024, like, 48) is None
