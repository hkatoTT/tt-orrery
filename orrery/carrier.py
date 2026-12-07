"""ctypes binding of orrery's C interface (engine/src/capi.cpp).

The library is built by `make -C engine` (repo root); `ORRERY_LIB` overrides where it is loaded from. Loading it checks
that the tree runs the code it was made of (treestamp.check: this tree's library built from this tree's C++, and an
exported tree whole; ORRERY_TREE_CHECK=0 skips).
Each `Run` owns one chip; runs are independent, so separate runs may go on separate threads
(the library keeps no global state; ctypes releases the GIL during calls).
"""

from __future__ import annotations

import ctypes as C
import os
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_ENGINE = _REPO / "engine"
_lib = None
TREE_CHECK: list[str] = []  # (what treestamp.check found when the library was loaded)


class OrreryError(RuntimeError):
    pass


class _Stats(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("events", "hart_runs", "yields", "parks", "wakes", "tt_insts", "noc_txns")] + [
        ("instret", C.c_uint64 * 5), ("by_kind", C.c_uint64 * 4)
    ]


class _Hart(C.Structure):
    _fields_ = [("pc", C.c_uint32), ("state", C.c_uint32), ("t", C.c_uint64), ("instret", C.c_uint64),
                ("parked_cycles", C.c_uint64)]


class _Noc(C.Structure):
    _fields_ = [("t_issue", C.c_uint64), ("t_done", C.c_uint64), ("tile", C.c_uint32), ("kind", C.c_uint32),
                ("noc", C.c_uint32), ("posted", C.c_uint32), ("far_coord", C.c_uint32), ("len", C.c_uint32),
                ("local_addr", C.c_uint64), ("far_addr", C.c_uint64)]


class _TtView(C.Structure):
    _fields_ = [("fifo", C.c_uint32 * 3), ("front", C.c_uint32 * 3), ("blocked", C.c_uint32 * 3),
                ("thread_t", C.c_uint64 * 3), ("unit_free", C.c_uint64 * 9), ("src_valid", C.c_uint32 * 2),
                ("pending_valid", C.c_uint32 * 2), ("unpack_bank", C.c_uint32 * 2), ("matrix_bank", C.c_uint32 * 2),
                ("sem", C.c_uint8 * 8), ("sem_max", C.c_uint8 * 8)]


NOC_KINDS = ("read", "write", "multicast", "inline_write", "atomic")
HART_STATES = ("off", "ready", "parked", "stalled")


def lib():
    global _lib
    if _lib is not None:
        return _lib
    path = os.environ.get("ORRERY_LIB")
    if not path:
        name = "liborrery.dylib" if os.uname().sysname == "Darwin" else "liborrery.so"
        # (ORRERY_TILE_GROUPS > 1: the build with tile groups, make -C engine par; the same values)
        par = int(os.environ.get("ORRERY_TILE_GROUPS", "1") or 1) > 1
        path = str(_ENGINE / ("build-par" if par else "build") / name)
        if not Path(path).exists():
            subprocess.run(["make", "-C", str(_ENGINE), "-j8", path.split("/")[-2] + "/" + name], check=True,
                           capture_output=True)
    L = C.CDLL(path)
    from . import treestamp  # noqa: PLC0415

    TREE_CHECK[:] = treestamp.check(L, path, explicit=bool(os.environ.get("ORRERY_LIB")))
    vp, u32, u64, i32 = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int
    sigs = {
        "orrery_last_error": (C.c_char_p, []),
        "orrery_new": (i32, [u32, C.POINTER(vp)]),
        "orrery_free": (None, [vp]),
        "orrery_clone": (i32, [vp, C.POINTER(vp)]),
        "orrery_set_timing": (i32, [vp, C.c_char_p, u32]),
        "orrery_keep_payload": (i32, [vp, i32]),
        "orrery_split_run": (i32, [vp, u64, C.POINTER(u64)]),
        "orrery_diag": (i32, [vp, i32, C.POINTER(u32)]),
        "orrery_diag_kinds": (i32, []),
        "orrery_diag_id": (i32, [vp]),
        "orrery_tile_at": (i32, [vp, u32]),
        "orrery_virtual_to_physical": (i32, [vp, u32, C.POINTER(u32)]),
        "orrery_l1_write": (i32, [vp, u32, u32, C.c_char_p, u32]),
        "orrery_l1_read": (i32, [vp, u32, u32, C.c_char_p, u32]),
        "orrery_l1_write_many": (i32, [vp, u32, C.c_char_p, C.c_char_p, C.c_char_p, C.c_char_p]),
        "orrery_add_payload_many": (i32, [vp, u32, C.c_char_p, C.c_char_p, C.c_char_p]),
        "orrery_harts": (i32, [vp, u32, C.c_char_p, C.c_char_p, C.POINTER(_Hart)]),
        "orrery_mailboxes": (i32, [vp, u32, C.c_char_p]),
        "orrery_track": (i32, [vp]),
        "orrery_track_dump": (i32, [vp, vp, u32, C.POINTER(u32)]),
        "orrery_run_events": (i32, [vp, u64, u64, C.POINTER(u64)]),
        "orrery_host_patch": (i32, [vp, u32, u64, C.c_char_p, u32, C.POINTER(u32)]),
        "orrery_dram_write": (i32, [vp, u32, u64, C.c_char_p, u32]),
        "orrery_dram_read": (i32, [vp, u32, u64, C.c_void_p, u32]),
        "orrery_l1_bytes_held": (u64, [vp]),
        "orrery_start": (i32, [vp]),
        "orrery_add_payload": (i32, [vp, u32, u32, u32]),
        "orrery_add_readonly": (i32, [vp, u32, u32]),
        "orrery_log_noc": (i32, [vp, i32]),
        "orrery_soft_reset": (i32, [vp, u32, u32]),
        "orrery_set_done": (i32, [vp, C.POINTER(u32), u32, u32, u32, u32]),
        "orrery_run": (i32, [vp, u64, C.POINTER(u64), C.POINTER(i32)]),
        "orrery_done_times": (i32, [vp, C.POINTER(u64), u32]),
        "orrery_stats": (i32, [vp, C.POINTER(_Stats)]),
        "orrery_hart": (i32, [vp, u32, u32, C.POINTER(_Hart)]),
        "orrery_count_pcs": (i32, [vp, i32]),
        "orrery_pc_counts": (i32, [vp, u32, u32, C.POINTER(u32), C.POINTER(u64), u32, C.POINTER(u32)]),
        "orrery_pc_cycles": (i32, [vp, u32, u32, C.POINTER(u32), C.POINTER(u64), u32, C.POINTER(u32)]),
        "orrery_wait_loops": (i32, [vp, u32, u32, C.POINTER(u32), u32, C.POINTER(u32)]),
        "orrery_clock_pcs": (i32, [vp, u32, u32, C.POINTER(u32), u32, C.POINTER(u32)]),
        "orrery_wait_pcs": (i32, [vp, u32, u32, C.POINTER(u32), u32, C.POINTER(u32)]),
        "orrery_wait_cycles": (i32, [vp, u32, u32, C.POINTER(u32), C.POINTER(C.c_uint64), u32, C.POINTER(u32)]),
        "orrery_hart_regs": (i32, [vp, u32, u32, C.POINTER(u32), C.POINTER(u32), C.POINTER(u32)]),
        "orrery_tensix_view": (i32, [vp, u32, C.POINTER(_TtView)]),
        "orrery_tt_disasm": (i32, [u32, C.c_char_p, u32]),
        "orrery_noc_count": (u64, [vp]),
        "orrery_trace": (None, [vp, C.c_int]),
        "orrery_trace_count": (u64, [vp]),
        "orrery_trace_get": (i32, [vp, u64, u64, C.POINTER(u32)]),
        "orrery_read_resp_count": (u64, [vp]),
        "orrery_read_resp_get": (i32, [vp, u64, u64, C.POINTER(u32)]),
        "orrery_noc_counters": (i32, [vp, u32, C.POINTER(u32)]),
        "orrery_chan_stats_on": (i32, [vp, u32]),
        "orrery_chan_stats": (i32, [vp, u32, C.POINTER(C.c_uint64), u32, C.POINTER(u32), C.POINTER(u32)]),
        "orrery_noc_get": (i32, [vp, u64, C.POINTER(_Noc)]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(L, name)
        f.restype = res
        f.argtypes = args
    optional = {  # (a library built before them works without them)
        "orrery_trace_tx": (None, [vp, C.c_int]),
        "orrery_wake_tx_count": (u64, [vp]),
        "orrery_wake_tx_get": (i32, [vp, u64, u64, C.POINTER(u32)]),
        "orrery_wake_word_count": (u64, [vp]),
        "orrery_wake_word_get": (i32, [vp, u64, u64, C.POINTER(u32)]),
        "orrery_tx_cause_count": (u64, [vp]),
        "orrery_tx_cause_get": (i32, [vp, u64, u64, C.POINTER(u32)]),
        "orrery_hart_watched": (i32, [vp, u32, u32, C.POINTER(u32), u32]),
    }
    for name, (res, args) in optional.items():
        if hasattr(L, name):
            f = getattr(L, name)
            f.restype = res
            f.argtypes = args
    _lib = L
    return L


def _ok(rc: int) -> None:
    if rc != 0:
        raise OrreryError(lib().orrery_last_error().decode())


@dataclass
class HartState:
    pc: int
    state: str
    t: int
    instret: int
    parked_cycles: int


class Run:
    """One chip under orrery."""

    def __init__(self, harvest_mask: int, timing: dict[str, int] | None = None, keep_payload: bool = False,
                 track: bool = False):
        L = lib()
        h = C.c_void_p()
        _ok(L.orrery_new(harvest_mask, C.byref(h)))
        self.h = h
        if track:  # read tracking (before anything is written): see track_reads()
            _ok(L.orrery_track(self.h))
        for k, v in (timing or {}).items():
            _ok(L.orrery_set_timing(self.h, k.encode(), int(v)))
        self.keep_payload(keep_payload)
        self.started = False

    def clone(self) -> "Run":
        """An independent run from this one's current state (e.g. after the firmware booted)."""
        h = C.c_void_p()
        _ok(lib().orrery_clone(self.h, C.byref(h)))
        r = Run.__new__(Run)
        r.h = h
        r.started = self.started
        return r

    def __del__(self):
        if getattr(self, "h", None):
            lib().orrery_free(self.h)
            self.h = None

    def keep_payload(self, keep: bool) -> None:
        _ok(lib().orrery_keep_payload(self.h, int(keep)))

    def split_run(self, n: int) -> int:
        """ORRERY_SPLIT_RUN's pieces (cycles) for this engine's later runs, 0 none (a check, not a setting; after start);
        returns the value before."""
        prev = C.c_uint64()
        _ok(lib().orrery_split_run(self.h, int(n), C.byref(prev)))
        return prev.value

    def diag(self, which: int) -> dict:
        """Diagnostics of the run so far (nothing in the timing reads them): which 0 = the cores' loads of payload this
        run dropped (keep_payload off: L1 a NoC transfer or a DMA landed in without its data, read by a core's load;
        the kernel then steers by what was there before), 1 = DRAM accesses past the allocatable bank size
        (ChipSpec::dram_bank_bytes), 2 = NoC transfers of 0 bytes, 3 = NoC responses (non-posted atomics; reads and
        non-posted writes) still on their way at a core's DONE, 4 = the same at its next go, 5 = a running program's
        L1 write inside its static CB region but in no CB or past a CB's end (Chip::note_diag, Sim::diag_cb_write),
        6 = two senders' linked multicast chains on one NoC in flight together whose routers meet (Sim::diag_mc: chan
        the other tile | NoC << 16, addr the routers shared | the chain's first rectangle << 32), 7 = a Tensix
        multicast beside many Tensix DRAM reads on one NoC, 8 = a persistent semaphore growing at its core's DONEs over
        three programs (never set back so far, or past the largest value it was set back from), 9 = such a growth
        within that value (the next call's increments in early: not an alarm), 10 = a NoC read landing in the issuing
        Tensix core's L1 or a write into a Tensix core's L1 below ChipSpec l1_read_only_end (the watcher's 'Local L1
        overwrites mailboxes'; chan 1 read / 2 write | NoC << 8 | bytes << 12, addr the L1 address | the other end << 32).
        {count, and the first one's tile, hart, pc, chan (1: DRAM channel; 2: kind | NoC << 8 | far coord << 16;
        3 / 4: NoC mask | reads and writes << 8 | atomics << 20; 5: 1 in no CB / 2 past a CB end | bytes << 8),
        addr, t}. A library without a kind gives count 0."""
        if not hasattr(lib(), "orrery_diag"):
            return {"count": 0}
        kinds = lib().orrery_diag_kinds() if hasattr(lib(), "orrery_diag_kinds") else 2
        if which >= kinds:
            return {"count": 0}  # (a library without that diagnostic)
        v = (C.c_uint32 * 10)()
        _ok(lib().orrery_diag(self.h, int(which), v))
        return {"count": v[0] | v[1] << 32, "tile": v[2], "hart": v[3], "pc": v[4], "chan": v[5],
                "addr": v[6] | v[7] << 32, "t": v[8] | v[9] << 32}

    def hart_watched(self, tile: int, rv: int, n: int = 4) -> list[tuple[int, int]]:
        """The words a parked core waits on: [(address, the value it saw)], address 0 an MMIO register's; [] when the
        core is not parked (or the library predates it)."""
        if not hasattr(lib(), "orrery_hart_watched"):
            return []
        v = (C.c_uint32 * (2 * n))()
        k = lib().orrery_hart_watched(self.h, tile, rv, v, n)
        return [(v[2 * i], v[2 * i + 1]) for i in range(min(k, n))]

    def diag_id(self) -> int:
        """This run's chip number in the ORRERY_DIAG_LOG lines (the order the process made chips)."""
        return lib().orrery_diag_id(self.h)

    # -- memory
    def tile_at(self, phys_coord: int) -> int:
        return lib().orrery_tile_at(self.h, phys_coord)

    def virtual_to_physical(self, vx: int, vy: int) -> tuple[int, int]:
        out = C.c_uint32()
        _ok(lib().orrery_virtual_to_physical(self.h, vx | (vy << 6), C.byref(out)))
        return out.value & 63, out.value >> 6

    def dram_write(self, channel: int, addr: int, data: bytes) -> None:
        _ok(lib().orrery_dram_write(self.h, channel, addr, bytes(data), len(data)))

    def dram_read(self, channel: int, addr: int, n: int) -> bytes:
        """A DRAM channel's n bytes at addr as they are now (a diagnostic; values unchanged)."""
        buf = C.create_string_buffer(n)
        _ok(lib().orrery_dram_read(self.h, channel, addr, buf, n))
        return buf.raw

    def l1_write(self, tile: int, addr: int, data: bytes) -> None:
        _ok(lib().orrery_l1_write(self.h, tile, addr, bytes(data), len(data)))

    def l1_write_many(self, pieces) -> None:
        """Host writes [(tile, address, bytes)] in one call, in order (each as l1_write)."""
        if not pieces:
            return
        n = len(pieces)
        tiles = struct.pack(f"<{n}I", *(p[0] for p in pieces))
        addrs = struct.pack(f"<{n}I", *(p[1] for p in pieces))
        lens = struct.pack(f"<{n}I", *(len(p[2]) for p in pieces))
        _ok(lib().orrery_l1_write_many(self.h, n, tiles, addrs, lens, b"".join(p[2] for p in pieces)))

    def l1_read(self, tile: int, addr: int, n: int) -> bytes:
        buf = C.create_string_buffer(n)
        _ok(lib().orrery_l1_read(self.h, tile, addr, buf, n))
        return buf.raw

    def l1_word(self, tile: int, addr: int) -> int:
        return int.from_bytes(self.l1_read(tile, addr, 4), "little")

    def l1_bytes_held(self) -> int:
        return lib().orrery_l1_bytes_held(self.h)

    def dram_bytes_held(self) -> int:
        f = lib().orrery_dram_bytes_held
        f.restype = C.c_uint64
        f.argtypes = [C.c_void_p]
        return f(self.h)

    # -- the engine
    def start(self) -> None:
        _ok(lib().orrery_start(self.h))
        self.started = True

    def add_payload(self, tile: int, lo: int, hi: int) -> None:
        _ok(lib().orrery_add_payload(self.h, tile, lo, hi))

    def add_payload_many(self, ranges) -> None:
        """Payload ranges [(tile, lo, hi)] in one call, in order."""
        if not ranges:
            return
        n = len(ranges)
        cols = [struct.pack(f"<{n}I", *(r[i] for r in ranges)) for i in range(3)]
        _ok(lib().orrery_add_payload_many(self.h, n, *cols))

    def add_readonly(self, lo: int, hi: int) -> None:
        _ok(lib().orrery_add_readonly(self.h, lo, hi))

    def log_noc(self, on: bool = True) -> None:
        _ok(lib().orrery_log_noc(self.h, int(on)))

    def soft_reset(self, tile: int, value: int) -> None:
        _ok(lib().orrery_soft_reset(self.h, tile, value))

    def set_done(self, tiles: list[int], addr: int, mask: int, value: int) -> None:
        arr = (C.c_uint32 * len(tiles))(*tiles)
        _ok(lib().orrery_set_done(self.h, arr, len(tiles), addr, mask, value))

    def done_times(self, n: int) -> list[int]:
        arr = (C.c_uint64 * n)()
        _ok(lib().orrery_done_times(self.h, arr, n))
        return list(arr)

    def run(self, until: int) -> tuple[int, bool]:
        t, done = C.c_uint64(), C.c_int()
        _ok(lib().orrery_run(self.h, until, C.byref(t), C.byref(done)))
        return t.value, bool(done.value)

    def run_events(self, events: int, until: int = 1 << 62) -> int:
        """Runs until the engine has taken `events` events in all (stats()['events']) or `until`; stops between
        events (a clone made then continues as this run would). Returns the time reached."""
        t = C.c_uint64()
        _ok(lib().orrery_run_events(self.h, events, until, C.byref(t)))
        return t.value

    def host_patch(self, space: int, addr: int, data: bytes) -> int:
        """Writes the bytes that still hold the host's content (tracking on) as if the host had written `data`; returns
        how many. space: a tile, or 0x10000 + a DRAM channel."""
        n = C.c_uint32()
        _ok(lib().orrery_host_patch(self.h, space, addr, bytes(data), len(data), C.byref(n)))
        return n.value

    def track_reads(self):
        """The tracked reads (Run(track=True)): a numpy record array, one record per (memory, host epoch, 4 KiB page)
        with reads: space (the tile, or 0x10000 + a DRAM channel), epoch, page, bits (64 x u64: the page's bytes first
        read in that epoch while they held the host's content), first (64 x u32: per 64-byte line, the event of the
        first such read)."""
        import numpy as np  # noqa: PLC0415

        dt = np.dtype([("space", "<u4"), ("epoch", "<u4"), ("page", "<u8"), ("bits", "<u8", 64), ("first", "<u4", 64)])
        n = C.c_uint32()
        _ok(lib().orrery_track_dump(self.h, None, 0, C.byref(n)))
        out = np.zeros(n.value, dtype=dt)
        if n.value:
            _ok(lib().orrery_track_dump(self.h, out.ctypes.data, n.value, C.byref(n)))
        return out

    def stats(self) -> dict:
        s = _Stats()
        _ok(lib().orrery_stats(self.h, C.byref(s)))
        d = {f: getattr(s, f) for f, _ in _Stats._fields_ if f not in ("instret", "by_kind")}
        d["instret"] = list(s.instret)
        d["events_hart_thread_effect_tile"] = list(s.by_kind)
        return d

    def hart(self, tile: int, rv: int) -> HartState:
        s = _Hart()
        _ok(lib().orrery_hart(self.h, tile, rv, C.byref(s)))
        return HartState(s.pc, HART_STATES[s.state], s.t, s.instret, s.parked_cycles)

    def harts(self, pairs) -> list:
        """hart() for [(tile, rv)] in one call."""
        n = len(pairs)
        out = (_Hart * n)()
        _ok(lib().orrery_harts(self.h, n, struct.pack(f"<{n}I", *(p[0] for p in pairs)),
                             struct.pack(f"<{n}I", *(p[1] for p in pairs)), out))
        return [HartState(s.pc, HART_STATES[s.state], s.t, s.instret, s.parked_cycles) for s in out]

    def mailboxes(self, tile: int) -> tuple[list[list[int]], list[int]]:
        """(words held [writer][reader], per writer the reader it is held on writing to (its FIFO full) or -1); the
        RISCs 0 BRISC, 1..3 TRISC 0..2."""
        buf = C.create_string_buffer(20)
        _ok(lib().orrery_mailboxes(self.h, tile, buf))
        b = buf.raw
        return [list(b[4 * w:4 * w + 4]) for w in range(4)], [v - 1 for v in b[16:20]]

    def hart_regs(self, tile: int, rv: int) -> tuple[list[int], list[tuple[int, int]]]:
        """(x0..x31, the (address, value) loads of its parked loop)."""
        x, w, n = (C.c_uint32 * 32)(), (C.c_uint32 * 32)(), C.c_uint32()
        _ok(lib().orrery_hart_regs(self.h, tile, rv, x, w, C.byref(n)))
        return list(x), [(w[2 * i], w[2 * i + 1]) for i in range(n.value)]

    def tensix(self, tile: int) -> dict:
        v = _TtView()
        _ok(lib().orrery_tensix_view(self.h, tile, C.byref(v)))
        d = {f: (list(getattr(v, f)) if hasattr(getattr(v, f), "__len__") else getattr(v, f)) for f, _ in _TtView._fields_}
        buf = C.create_string_buffer(256)
        d["front_asm"] = []
        for w in d["front"]:
            lib().orrery_tt_disasm(w, buf, 256)
            d["front_asm"].append(buf.value.decode() if w else "")
        return d

    def count_pcs(self, on: bool = True) -> None:
        _ok(lib().orrery_count_pcs(self.h, int(on)))

    def pc_counts(self, tile: int, rv: int) -> dict[int, int]:
        n = C.c_uint32()
        _ok(lib().orrery_pc_counts(self.h, tile, rv, None, None, 0, C.byref(n)))
        pcs, cnt = (C.c_uint32 * n.value)(), (C.c_uint64 * n.value)()
        _ok(lib().orrery_pc_counts(self.h, tile, rv, pcs, cnt, n.value, C.byref(n)))
        return dict(zip(pcs, cnt))

    def pc_cycles(self, tile: int, rv: int) -> dict[int, int]:
        """With count_pcs: the cycles each pc's steps took on the core (a parked core's waits not included)."""
        n = C.c_uint32()
        _ok(lib().orrery_pc_cycles(self.h, tile, rv, None, None, 0, C.byref(n)))
        pcs, cyc = (C.c_uint32 * n.value)(), (C.c_uint64 * n.value)()
        _ok(lib().orrery_pc_cycles(self.h, tile, rv, pcs, cyc, n.value, C.byref(n)))
        return dict(zip(pcs, cyc))

    def wait_loops(self, tile: int, rv: int) -> list[tuple[int, int]]:
        n = C.c_uint32()
        _ok(lib().orrery_wait_loops(self.h, tile, rv, None, 0, C.byref(n)))
        arr = (C.c_uint32 * (2 * n.value))()
        _ok(lib().orrery_wait_loops(self.h, tile, rv, arr, n.value, C.byref(n)))
        return [(arr[2 * i], arr[2 * i + 1]) for i in range(n.value)]

    def trace(self, on: bool = True) -> None:
        """Record structured events (waits with their wakers, Tensix unit busy intervals, NoC transactions)."""
        lib().orrery_trace(self.h, int(on))

    def trace_tx(self, on: bool = True) -> None:
        """With trace: also record, per traced wait, the NoC transaction whose effect woke it (wake_tx). Off by
        default; changes nothing else (Sim::trace_tx)."""
        if not hasattr(lib(), "orrery_trace_tx"):
            raise RuntimeError("this orrery library has no trace_tx (rebuild: make -C engine)")
        lib().orrery_trace_tx(self.h, int(on))

    def tx_cause(self):
        """With trace_tx: per traced NoC event (in trace order), what issued it, in the waker word's encoding (1 << 28 |
        hart: a core's command). numpy uint32; empty without trace_tx."""
        import numpy as np  # noqa: PLC0415

        L = lib()
        if not hasattr(L, "orrery_tx_cause_count"):
            return np.zeros(0, np.uint32)
        n = int(L.orrery_tx_cause_count(self.h))
        out = np.empty(n, np.uint32)
        if n:
            _ok(L.orrery_tx_cause_get(self.h, 0, n, out.ctypes.data_as(C.POINTER(C.c_uint32))))
        return out

    def wake_tx(self):
        """Per traced wait (in trace order), the index among the trace's NoC events (kind 3) of the transaction that
        woke it, 0xFFFFFFFF if none (numpy uint32 array). Empty without trace_tx."""
        import numpy as np  # noqa: PLC0415

        L = lib()
        if not hasattr(L, "orrery_wake_tx_count"):
            return np.zeros(0, np.uint32)
        n = int(L.orrery_wake_tx_count(self.h))
        out = np.empty(n, np.uint32)
        step = 1 << 20
        for i in range(0, n, step):
            m = min(step, n - i)
            _ok(L.orrery_wake_tx_get(self.h, i, m, out[i:i + m].ctypes.data_as(C.POINTER(C.c_uint32))))
        return out

    def wake_word(self):
        """With trace_tx: per traced wait (in trace order), the L1 word the core was parked on (Sim::wake_word): a numpy
        uint64 array [n, 4] of (addr, value when parked, value when woken, the core's side-effecting instructions so
        far); addr 0xFFFFFFFF when it watched no L1 word. Empty without trace_tx or with an older library."""
        import numpy as np  # noqa: PLC0415

        L = lib()
        if not hasattr(L, "orrery_wake_word_count"):
            return np.zeros((0, 4), np.uint64)
        n = int(L.orrery_wake_word_count(self.h))
        raw = np.empty(5 * n, np.uint32)
        step = 1 << 18
        for i in range(0, n, step):
            m = min(step, n - i)
            _ok(L.orrery_wake_word_get(self.h, i, m, raw[5 * i:5 * (i + m)].ctypes.data_as(C.POINTER(C.c_uint32))))
        r = raw.reshape(n, 5).astype(np.uint64)
        return np.stack([r[:, 0], r[:, 1], r[:, 2], r[:, 3] | (r[:, 4] << np.uint64(32))], axis=1)

    def read_responses(self) -> list[tuple]:
        """With trace (or log_noc) on: each read's data on its way back, (t_ready, t_done, tile, noc, txn id, far
        coordinate, length): the far end has it at t_ready, its last byte is at the reader at t_done (Sim::ReadResp;
        under the request network, noc_req_net, a read's trace event and NoC log entry end at the request's issue)."""
        L = lib()
        n = L.orrery_read_resp_count(self.h)
        out = []
        step = 1 << 16
        for i in range(0, n, step):
            m = min(step, n - i)
            arr = (C.c_uint32 * (8 * m))()
            _ok(L.orrery_read_resp_get(self.h, i, m, arr))
            for k in range(m):
                o = arr[8 * k:8 * k + 8]
                out.append((o[0] | o[1] << 32, o[2] | o[3] << 32, o[4], o[5] & 0xFF, o[5] >> 8, o[6], o[7]))
        return out

    def trace_events(self) -> list[tuple]:
        """(t0, t1, tile, kind, track, n, a, b) for each recorded event (Sim::TraceEv)."""
        L = lib()
        n = L.orrery_trace_count(self.h)
        out = []
        step = 1 << 16
        for i in range(0, n, step):
            m = min(step, n - i)
            arr = (C.c_uint32 * (8 * m))()
            _ok(L.orrery_trace_get(self.h, i, m, arr))
            for k in range(m):
                o = arr[8 * k:8 * k + 8]
                out.append((o[0] | o[1] << 32, o[2] | o[3] << 32, o[4] & 0xFFFF, (o[4] >> 16) & 0xFF, o[4] >> 24, o[5],
                            o[6], o[7]))
        return out

    def noc_counters(self, tile: int) -> list[int]:
        """2 NoCs x [atomic_resp, wr_ack, rd_resp, posted_atomic, nonposted_wr, posted_wr] (ttsim's order)."""
        out = (C.c_uint32 * 12)()
        _ok(lib().orrery_noc_counters(self.h, tile, out))
        return list(out)

    def chan_stats_on(self, bin_cycles: int) -> None:
        """DRAM channel usage counts from now, in bins of `bin_cycles` (0: off). A study: values unchanged."""
        _ok(lib().orrery_chan_stats_on(self.h, bin_cycles))

    def chan_stats(self) -> list[list[list[tuple[int, int, int]]]]:
        """Per DRAM channel, per bin (from time 0), per kind (0 NoC read, 1 NoC write, 2 DRISC DMA): (busy cycles,
        cycles waited for the channel, serves)."""
        n, chans = C.c_uint32(), C.c_uint32()
        _ok(lib().orrery_chan_stats(self.h, 0, None, 0, C.byref(n), C.byref(chans)))
        out = []
        for ch in range(chans.value):
            _ok(lib().orrery_chan_stats(self.h, ch, None, 0, C.byref(n), C.byref(chans)))
            arr = (C.c_uint64 * max(1, n.value))()
            _ok(lib().orrery_chan_stats(self.h, ch, arr, n.value, C.byref(n), C.byref(chans)))
            v = list(arr)[: n.value]
            out.append([[tuple(v[b * 9 + k * 3: b * 9 + k * 3 + 3]) for k in range(3)] for b in range(n.value // 9)])
        return out

    def chan_stats_flat(self) -> list:
        """chan_stats' counts in flat form: per DRAM channel an array('Q') of 9 values a bin (kind k's busy cycles,
        cycles waited, serves at 9 b + 3 k + 0 / 1 / 2). About 8 B a value where chan_stats' tuples take about 60, so a
        whole step at fine bins fits (a 128-user step at bin 500: about 76 MB a chip, against 0.6 GB)."""
        from array import array  # noqa: PLC0415

        n, chans = C.c_uint32(), C.c_uint32()
        _ok(lib().orrery_chan_stats(self.h, 0, None, 0, C.byref(n), C.byref(chans)))
        out = []
        for ch in range(chans.value):
            _ok(lib().orrery_chan_stats(self.h, ch, None, 0, C.byref(n), C.byref(chans)))
            arr = (C.c_uint64 * max(1, n.value))()
            _ok(lib().orrery_chan_stats(self.h, ch, arr, n.value, C.byref(n), C.byref(chans)))
            flat = array("Q")
            flat.frombytes(C.string_at(arr, 8 * n.value))
            out.append(flat)
        return out

    def wait_cycles(self, tile: int, rv: int) -> dict[int, int]:
        """Cycles a core waited, by where: a parked loop's branch pc or a stalled instruction's pc (count_pcs on)."""
        n = C.c_uint32()
        _ok(lib().orrery_wait_cycles(self.h, tile, rv, None, None, 0, C.byref(n)))
        pcs, cyc = (C.c_uint32 * n.value)(), (C.c_uint64 * n.value)()
        _ok(lib().orrery_wait_cycles(self.h, tile, rv, pcs, cyc, n.value, C.byref(n)))
        return dict(zip(pcs, cyc))

    def wait_pcs(self, tile: int, rv: int) -> list[int]:
        """Every pc of the loops a core was parked in (their last iteration), with count_pcs on."""
        n = C.c_uint32()
        _ok(lib().orrery_wait_pcs(self.h, tile, rv, None, 0, C.byref(n)))
        arr = (C.c_uint32 * n.value)()
        _ok(lib().orrery_wait_pcs(self.h, tile, rv, arr, n.value, C.byref(n)))
        return list(arr)

    def clock_pcs(self, tile: int, rv: int) -> list[int]:
        """The pcs at which a core read the wall clock (with count_pcs on)."""
        n = C.c_uint32()
        _ok(lib().orrery_clock_pcs(self.h, tile, rv, None, 0, C.byref(n)))
        arr = (C.c_uint32 * n.value)()
        _ok(lib().orrery_clock_pcs(self.h, tile, rv, arr, n.value, C.byref(n)))
        return list(arr)

    def noc_log(self) -> list[dict]:
        L = lib()
        out = []
        e = _Noc()
        for i in range(L.orrery_noc_count(self.h)):
            _ok(L.orrery_noc_get(self.h, i, C.byref(e)))
            out.append({"t_issue": e.t_issue, "t_done": e.t_done, "tile": e.tile, "kind": NOC_KINDS[e.kind],
                        "noc": e.noc, "posted": bool(e.posted), "far_coord": e.far_coord, "len": e.len,
                        "local_addr": e.local_addr, "far_addr": e.far_addr})
        return out
