"""Several chips under orrery, joined by Ethernet links (engine/src/system.h).

The system's hardware is data: a system file (engine/data/systems/<name>.json) or a capture's dump/system.json gives
the chips (mesh coordinate, harvesting), and the links (chip, channel) <-> (chip, channel); the link's timing is in the
timing table (eth_*). Nothing here knows a mesh's shape: a single chip is a system with no links.

    from orrery.system import System, SystemSpec
    spec = SystemSpec.from_capture("examples/captures/fab_ar/dump/system.json")
    runs = [Run(c.harvest, timing) for c in spec.chips]; [r.start() for r in runs]
    sysm = System(runs, spec)
    sysm.run(until)
"""

from __future__ import annotations

import ctypes as C
import json
from dataclasses import dataclass, field
from pathlib import Path

from .carrier import Run, _ok, lib

_SIGS_DONE = False


def _sigs():
    global _SIGS_DONE
    if _SIGS_DONE:
        return lib()
    L = lib()
    vp, u32, u64, i32 = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int
    sigs = {
        "orrery_mmio_write": (i32, [vp, u32, u32, u32]),
        "orrery_mmio_read": (i32, [vp, u32, u32, C.POINTER(u32)]),
        "orrery_tile_info": (i32, [vp, u32, C.POINTER(u32), C.c_char_p, C.POINTER(u32)]),
        "orrery_hart_set_reg": (i32, [vp, u32, u32, u32, u32]),
        "orrery_lmem_write": (i32, [vp, u32, u32, u32, C.c_char_p, u32]),
        "orrery_system_new": (i32, [C.POINTER(vp), u32, C.POINTER(C.c_int32), u32, u64, u32, C.POINTER(vp)]),
        "orrery_system_free": (None, [vp]),
        "orrery_system_run": (i32, [vp, u64, C.POINTER(u64), C.POINTER(i32)]),
        "orrery_system_wait": (i32, [vp, u32, u32, u32, u32, u32, u64, C.POINTER(u64), C.POINTER(i32)]),
        "orrery_system_stats": (i32, [vp, C.POINTER(u64)]),
        "orrery_system_prof": (i32, [vp, C.POINTER(u64), C.POINTER(u64), C.POINTER(u64), C.POINTER(u64), u32,
                                   C.POINTER(u32)]),
        "orrery_system_set_now": (i32, [vp, u64]),
        "orrery_dispatch_add": (i32, [vp, C.c_char_p, u32, C.POINTER(u32), u32, u32, u64, C.c_int64]),
        "orrery_dispatch_wait": (i32, [vp, u32, u64]),
        "orrery_dispatch_pre_extra": (i32, [vp, u64]),
        "orrery_dispatch_host_gap": (i32, [vp, u64]),
        "orrery_dispatch_pre_rta": (i32, [vp, u32]),
        "orrery_dispatch_go_offsets": (i32, [vp, C.POINTER(u32), C.POINTER(u32), u32]),
        "orrery_dispatch_pre": (i32, [vp, C.c_char_p, u32, u32, u32]),
        "orrery_dispatch_kspan": (i32, [vp, u32, u32, u32, C.POINTER(C.c_uint16), u32]),
        "orrery_dispatch_kspans": (i32, [vp, C.POINTER(u64), C.POINTER(u64), u32]),
        "orrery_dispatch_kspan_detail": (i32, [vp, i32]),
        "orrery_dispatch_kdetails": (i32, [vp, C.POINTER(u64), u32]),
        "orrery_dispatch_kcores": (i32, [vp, i32]),
        "orrery_dispatch_kcore_count": (u32, [vp]),
        "orrery_dispatch_kcore_rows": (i32, [vp, C.POINTER(u32), u32]),
        "orrery_dispatch_done_count": (u32, [vp]),
        "orrery_dispatch_done": (i32, [vp, C.POINTER(C.c_int64), C.POINTER(u64), C.POINTER(u64), u32]),
        "orrery_system_dispatch": (i32, [vp, u64, C.POINTER(u64), C.POINTER(i32)]),
        "orrery_system_dispatch_low": (i32, [vp, u64, u32, C.POINTER(u64), C.POINTER(i32)]),
        "orrery_dispatch_queued": (u32, [vp]),
        "orrery_image_add": (u32, [C.c_char_p, u32]),
        "orrery_system_drop_unlinked": (i32, [vp, i32]),
        "orrery_images_clear": (None, []),
        "orrery_dispatch_more": (None, [vp, i32]),
        "orrery_dispatch_starved": (u32, [vp]),
        "orrery_dedup": (i32, [C.POINTER(vp), u32, C.POINTER(u64)]),
        "orrery_dedup_fresh": (i32, [C.POINTER(vp), u32, C.POINTER(u64)]),
        "orrery_system_msglog": (i32, [vp, i32, u64, C.POINTER(u64), u32, C.POINTER(u32), C.POINTER(u64)]),
        "orrery_system_stalled": (i32, [vp]),
    }
    for name, (res, args) in sigs.items():
        f = getattr(L, name)
        f.restype = res
        f.argtypes = args
    _SIGS_DONE = True
    return L


def mmio_write(run: Run, tile: int, addr: int, value: int) -> None:
    _ok(_sigs().orrery_mmio_write(run.h, tile, addr, value & 0xFFFFFFFF))


def hart_set_reg(run: Run, tile: int, rv: int, reg: int, value: int) -> None:
    _ok(_sigs().orrery_hart_set_reg(run.h, tile, rv, reg, value & 0xFFFFFFFF))


def lmem_write(run: Run, tile: int, rv: int, off: int, data: bytes) -> None:
    _ok(_sigs().orrery_lmem_write(run.h, tile, rv, off, bytes(data), len(data)))


def mmio_read(run: Run, tile: int, addr: int) -> int:
    v = C.c_uint32()
    _ok(_sigs().orrery_mmio_read(run.h, tile, addr, C.byref(v)))
    return v.value


def tile_info(run: Run, tile: int) -> tuple[tuple[int, int], str, int]:
    """((x, y) physical, 'T' or 'E', the channel of an Ethernet tile)."""
    coord, kind, chan = C.c_uint32(), C.create_string_buffer(1), C.c_uint32()
    _ok(_sigs().orrery_tile_info(run.h, tile, C.byref(coord), kind, C.byref(chan)))
    return (coord.value & 63, coord.value >> 6), kind.raw.decode(), chan.value


@dataclass
class ChipSpec:
    id: int                         # the chip's id (the device id of a capture)
    coord: tuple[int, ...] = ()     # its mesh coordinate
    harvest: int = 0                # Tensix harvesting mask (bit i: tensix_columns[i] fused off)
    extra: dict = field(default_factory=dict)  # the capture's other facts (worker grid, eth channels, ...)


@dataclass
class SystemSpec:
    """The system as data: the chips, the links between their Ethernet channels, and its name."""
    name: str
    chips: list[ChipSpec]
    links: list[tuple[int, int, int, int]]  # (chip index a, channel a, chip index b, channel b), each way listed
    mesh: tuple[int, ...] = ()
    n_chan: int = 0  # Ethernet channels a chip has (0: the chip data's, engine/data/<chip>/chip.json)

    def __post_init__(self):
        if not self.n_chan:
            from .launch import _chip_json  # noqa: PLC0415
            self.n_chan = len(_chip_json()["eth"]["channels_x"])

    def link_table(self) -> list[list[tuple[int, int]]]:
        t = [[(-1, -1)] * self.n_chan for _ in self.chips]
        for a, ca, b, cb in self.links:
            t[a][ca] = (b, cb)
        return t

    def index_of(self, chip_id: int) -> int:
        for i, c in enumerate(self.chips):
            if c.id == chip_id:
                return i
        raise KeyError(chip_id)

    @classmethod
    def from_capture(cls, path: str | Path, name: str | None = None) -> "SystemSpec":
        """From a capture's dump/system.json: every chip of the mesh and every connected channel."""
        d = json.loads(Path(path).read_text())
        devs = sorted(d["devices"], key=lambda v: tuple(v["coord"]))
        chips = [ChipSpec(v["id"], tuple(v["coord"]), v["harvesting_mask"], v) for v in devs]
        idx = {c.id: i for i, c in enumerate(chips)}
        links = []
        for v in devs:
            for e in v["eth"]:
                pc, pch = e["peer"]
                if pc in idx:
                    links.append((idx[v["id"]], e["chan"], idx[pc], pch))
        return cls(name or Path(path).parent.parent.name, chips, links, tuple(d.get("mesh_shape", ())))

    @classmethod
    def load(cls, path: str | Path) -> "SystemSpec":
        """A system file (engine/data/systems/<name>.json)."""
        d = json.loads(Path(path).read_text())
        chips = [ChipSpec(c["id"], tuple(c.get("coord", ())), c.get("harvest", 0)) for c in d["chips"]]
        links = [tuple(x) for x in d["links"]]
        return cls(d["name"], chips, links, tuple(d.get("mesh", ())), d.get("n_chan", 0))

    def to_json(self) -> dict:
        return {"name": self.name, "mesh": list(self.mesh), "n_chan": self.n_chan,
                "chips": [{"id": c.id, "coord": list(c.coord), "harvest": c.harvest} for c in self.chips],
                "links": [list(x) for x in self.links]}


class System:
    """The chips' runs (each started) joined by the spec's links; runs in windows of `window` cycles (at most the
    links' latency), the chips of a window on `threads` threads. The result does not depend on the threads."""

    def __init__(self, runs: list[Run], spec: SystemSpec, window: int, threads: int = 1):
        L = _sigs()
        self.runs = runs
        self.spec = spec
        arr = (C.c_void_p * len(runs))(*[r.h for r in runs])
        tab = spec.link_table()
        flat = [x for row in tab for pair in row for x in pair]
        links = (C.c_int32 * len(flat))(*flat)
        h = C.c_void_p()
        _ok(L.orrery_system_new(arr, len(runs), links, spec.n_chan, window, threads, C.byref(h)))
        self.h = h

    def __del__(self):
        if getattr(self, "h", None):
            _sigs().orrery_system_free(self.h)
            self.h = None

    def run(self, until: int) -> tuple[int, bool]:
        """To `until`, or until every run with a done list (Run.set_done) is done."""
        t, done = C.c_uint64(), C.c_int()
        _ok(_sigs().orrery_system_run(self.h, until, C.byref(t), C.byref(done)))
        return t.value, bool(done.value)

    def wait(self, chip: int, tile: int, addr: int, value: int, mask: int = 0xFFFFFFFF, until: int = 0) -> tuple[int, bool]:
        """Run until chip `chip`'s tile's L1 word holds `value` under `mask` (as the host polls it), or `until`."""
        t, ok = C.c_uint64(), C.c_int()
        _ok(_sigs().orrery_system_wait(self.h, chip, tile, addr, mask & 0xFFFFFFFF, value & 0xFFFFFFFF, until,
                                     C.byref(t), C.byref(ok)))
        return t.value, bool(ok.value)

    def drop_unlinked(self, on: bool = True) -> None:
        """A part of a system: what a chip sends on a channel whose other end is not simulated is dropped."""
        _ok(_sigs().orrery_system_drop_unlinked(self.h, int(on)))

    def msg_log(self, on: bool, gap: int = 0) -> None:
        """The message log on / off (System::msg_log: who sent to whom when, one entry a chip pair per `gap` cycles)."""
        n, lost = C.c_uint32(), C.c_uint64()
        _ok(_sigs().orrery_system_msglog(self.h, int(on), gap, None, 0, C.byref(n), C.byref(lost)))

    def take_msgs(self) -> tuple[list[tuple[int, int, int]], int]:
        """The logged messages (landing time, sending chip, receiving chip), taken out of the log; and the entries
        not kept for the log's cap."""
        got, lost = [], 0
        while True:
            buf = (C.c_uint64 * (2 * 65536))()
            n, lo = C.c_uint32(), C.c_uint64()
            _ok(_sigs().orrery_system_msglog(self.h, -1, 0, buf, 65536, C.byref(n), C.byref(lo)))
            lost = lo.value
            got += [(buf[2 * i], buf[2 * i + 1] >> 32, buf[2 * i + 1] & 0xFFFFFFFF) for i in range(n.value)]
            if n.value < 65536:
                return got, lost

    def stats(self) -> dict:
        a = (C.c_uint64 * 4)()
        _ok(_sigs().orrery_system_stats(self.h, a))
        return {"windows": a[0], "skips": a[1], "messages": a[2], "now": a[3]}

    def prof(self) -> dict:
        """Where the wall time went (System::Prof, seconds): window (windows' start to their last chip's end; with
        per-chip horizons, System::run_async, the runs' wall time), chips (the chips' runs summed), chip_max (each
        window's slowest chip, summed; with per-chip horizons the longest chain of runs that waited on one another:
        the wall time with a thread for every chip), handover, scan, stop; per chip its runs; per (chip, launch tag)
        its runs (tag -1: no program)."""
        n_chips = len(self.runs)
        out6, chips, cnt = (C.c_uint64 * 6)(), (C.c_uint64 * max(1, n_chips))(), C.c_uint32()
        _ok(_sigs().orrery_system_prof(self.h, out6, chips, None, None, 0, C.byref(cnt)))
        tags, ns = (C.c_uint64 * cnt.value)(), (C.c_uint64 * cnt.value)()
        _ok(_sigs().orrery_system_prof(self.h, out6, chips, tags, ns, cnt.value, C.byref(cnt)))
        keys = ("window", "chips", "chip_max", "handover", "scan", "stop")
        d = {k: out6[i] / 1e9 for i, k in enumerate(keys)}
        per_tag = {}
        for k in range(cnt.value):
            c, tag = tags[k] >> 48, int(tags[k] & 0xFFFFFFFFFFFF) - 1
            per_tag[(c, tag)] = per_tag.get((c, tag), 0.0) + ns[k] / 1e9
        d["per_chip"] = [chips[i] / 1e9 for i in range(n_chips)]
        d["per_tag"] = per_tag
        return d

    @property
    def now(self) -> int:
        return self.stats()["now"]
