"""Exact reuse of a program's result: give a program the result of one already simulated when it is certain the
simulation would come out the same, bit for bit.

What a run depends on: orrery is deterministic and keeps no global state, so a run's outcome
is a function of the host's calls on the chip: their sequence and arguments (harvest, timing, the payload / read-only
ranges, the done condition, the soft resets, the run limits: the *structure*) and the bytes the host wrote (the boot
images, the kernel config pieces, launch and go messages, the DRAM tensors: the *contents*), and of the orrery build.

Two runs with the same structure whose contents differ only in bytes the simulation never read while they still held
the host's content come out the same (by induction over the engine's steps: every value the simulation reads is the
same in both, so every step is). orrery records those reads (carrier.Run(track=True): per byte, by host epoch), so a
program B gets program A's result when B's structure is A's and none of the bytes where B's contents differ from A's
was read by A. With the same contents (the usual case) no byte differs and nothing is compared.

    cache = ReuseCache()
    s, how = cache.run(bundle, prog)   # how: "same" (identical inputs), "reads" (differ only where unread), "sim"

The result kept (summary()) is what the engine and the simulated cores produced (cycles, each core's DONE, the stats,
every RISC's state, the NoC counters, the profiler markers); not the final memory (B's unread bytes are B's own).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import launch, zones
from .bundle import Bundle, Program
from .cache import default_timing
from .carrier import Run

FORMAT = 1  # the summary's form


def _h(*parts) -> bytes:
    return hashlib.blake2b(repr(parts).encode(), digest_size=16).digest()


_LIB_ID = None


def lib_id() -> str:
    """The orrery build in use (its library's bytes) and the host side that makes the host's calls (launch.py, this
    file): a result is reused only under the code that made it."""
    global _LIB_ID
    if _LIB_ID is None:
        from . import carrier  # noqa: PLC0415

        carrier.lib()
        path = os.environ.get("ORRERY_LIB") or str(carrier._ENGINE / "build" / (
            "liborrery.dylib" if os.uname().sysname == "Darwin" else "liborrery.so"))
        h = hashlib.blake2b(Path(path).read_bytes(), digest_size=16)
        for f in (launch.__file__, __file__):
            h.update(Path(f).read_bytes())
        _LIB_ID = h.hexdigest()
    return _LIB_ID


def program_digest(prog: Program) -> bytes:
    """The program as captured (its json and kernel binaries)."""
    d = getattr(prog, "_digest", None)
    if d is None:
        h = hashlib.blake2b(digest_size=16)
        h.update(json.dumps(prog.d, sort_keys=True).encode())
        for k in sorted(prog.bins):
            h.update(repr(k).encode())
            h.update(prog.bins[k])
        d = prog._digest = h.digest()
    return d


def _dram_digest(bundle: Bundle) -> bytes:
    hit = getattr(bundle, "_dram_digest", None)
    if hit is None or hit[0] is not bundle.dram:
        h = hashlib.blake2b(digest_size=16)
        for buf in bundle.dram:
            h.update(json.dumps(buf["meta"], sort_keys=True).encode())
            h.update(buf["rows"])
        hit = (bundle.dram, h.digest())
        bundle._dram_digest = hit
    return hit[1]


@dataclass
class Write:
    epoch: int
    space: int  # the tile (its L1), or 0x10000 + a DRAM channel (as the read records)
    addr: int
    data: object  # bytes, or launch.Lazy
    cid: tuple  # an id of the contents, cheap to make: equal ids -> equal bytes (unequal ids: compare the bytes)

    @property
    def blob(self) -> bytes:
        return self.data() if callable(self.data) else self.data


class Script:
    """One program's run as the host's calls (the boot's and the program's).

    full: every input (the code, the options, the program, the boot image, the DRAM tensors): made without the plan;
    structure: the calls with where each write goes but not what it writes; writes: Write by Write. The last two are
    made when first asked for."""

    def __init__(self, full: bytes, make):
        self.full = full
        self._make = make
        self._sw = None

    @property
    def structure(self) -> bytes:
        if self._sw is None:
            self._sw = self._make()
        return self._sw[0]

    @property
    def writes(self) -> list:
        if self._sw is None:
            self._sw = self._make()
        return self._sw[1]


def script(bundle: Bundle, prog: Program, timing: dict | None = None, *, harvest: int | None = None,
           keep_payload: bool | None = None, boot_limit: int = 5_000_000, run_limit: int = 50_000_000,
           settle: int = 20_000) -> Script:
    """What launch.run_program(..., track=True) does for this program, as a Script."""
    if timing is None:
        timing = default_timing()
    hv = prog.harvest_mask() if harvest is None else harvest
    img, probe, _ = launch.boot_image(bundle, prog)
    img_id = launch._digest(img)
    pd = program_digest(prog)
    opts = (FORMAT, lib_id(), hv, tuple(sorted(timing.items())), keep_payload, boot_limit, run_limit, settle,
            os.environ.get("ORRERY_TT_AHEAD", ""))
    # the plan (every write) is a function of these: the program, the boot image it is laid over, the DRAM tensors
    full = _h(opts, pd, img_id, probe, _dram_digest(bundle))

    def make():
        mapper = launch._MAPPERS.get(hv)
        if mapper is None:
            mapper = launch._MAPPERS[hv] = Run(hv)
        pl = launch.plan(bundle, prog, mapper.virtual_to_physical, mapper.tile_at,
                         hv if int(timing.get("boot_profiler_ids", 0)) else None)
        kp = bool(pl.dram) if keep_payload is None else keep_payload
        _, _, core_info, prof = pl.boot_src
        writes, layout, calls = [], [], []
        epoch, ran = 0, False
        core_of = {cr.tile: cr.logical for cr in pl.cores}

        def put(space, addr, data, cid):
            nonlocal epoch, ran
            if ran:
                epoch, ran = epoch + 1, False
            writes.append(Write(epoch, space, addr, data, cid))
            layout.extend((epoch, space, addr, len(data)))

        # the boot: one static image a core (the boot image, core_info patched per core, the profiler cleared)
        for st in launch.boot_steps(pl, boot_limit, lazy=True):
            if st[0] == "l1":
                for tile, addr, data in st[1]:
                    put(tile, addr, data, ("static", img_id, probe, core_info, prof, core_of[tile],
                                           pl.static_id(core_of[tile])))
            else:
                calls.append((len(writes), st))
                ran = ran or st[0] == "run"
        # the program, on a clone of the booted chip: its kernel config pieces and launch messages are the program's
        piece_ids = {}
        for cr in pl.cores:
            for k, (addr, _blob) in enumerate(pl.pieces[cr.logical]):
                piece_ids[(cr.tile, addr)] = ("piece", pd, pl.base, cr.logical, k)
            piece_ids[(cr.tile, pl.launch_addr)] = ("launch", pd, pl.base, cr.logical)
        for st in launch.program_steps(prog, pl, kp):
            if st[0] == "l1":
                for tile, addr, blob in st[1]:
                    cid = piece_ids.get((tile, addr)) if addr != pl.go_addr else None
                    put(tile, addr, blob, cid if cid is not None else ("bytes", blob))
            elif st[0] == "dram":
                put(0x10000 + st[1], st[2], st[3], ("dram", hashlib.blake2b(st[3], digest_size=16).digest()))
            else:
                calls.append((len(writes), st))
        calls.append((len(writes), ("run", "go + run_limit", run_limit, "settle", settle)))
        lay = np.array(layout, dtype=np.uint64).tobytes()
        structure = _h(opts, tuple(cr.logical for cr in pl.cores), hashlib.blake2b(lay, digest_size=16).digest(),
                       tuple(calls))
        return structure, writes

    return Script(full, make)


def summary(res, prog: Program) -> dict:
    """What a run produced that is the engine's and the simulated cores' own (the same for every run it is reused for)."""
    run = res.run
    prof = prog.hal("PROFILER")[0]
    out = {
        "cycles": res.cycles, "t_go": res.t_go, "t_end": res.t_end, "boot_cycles": res.boot_cycles,
        "done": [c.done_t for c in res.cores],
        "stats": res.stats,
        "harts": {f"{k[0][0]},{k[0][1]},{k[1]}": [h.pc, h.state, h.t, h.instret, h.parked_cycles]
                  for k, h in res.harts.items()},
        "noc": {f"{c.logical[0]},{c.logical[1]}": run.noc_counters(c.tile) for c in res.cores},
        "markers": {},
    }
    for c in res.cores:
        for rv in range(5):
            addr = prof + 4 * zones.CONTROL_WORDS + rv * 4 * zones.VECTOR_WORDS
            out["markers"][f"{c.logical[0]},{c.logical[1]},{rv}"] = zones.sim_markers(
                run.l1_read(c.tile, addr, 4 * zones.VECTOR_WORDS))
    return json.loads(json.dumps(out))


@dataclass
class Entry:
    script: Script
    summary: dict
    reads: dict = field(default_factory=dict)  # space -> {page: (epochs [n], bits [n, 64] u64, first [n, 64] u32)}


def _reads_index(R) -> dict:
    idx: dict = {}
    for space in np.unique(R["space"]):
        sel = R[R["space"] == space]
        pages: dict = {}
        for page in np.unique(sel["page"]):
            s2 = sel[sel["page"] == page]
            pages[int(page)] = (s2["epoch"].copy(), s2["bits"].copy(), s2["first"].copy())
        idx[int(space)] = pages
    return idx


def first_conflict(a: Entry, b: Script):
    """None if b's run comes out as a's; else (space, address, epoch, event): a byte b's contents differ in that a's
    run read (the earliest such read: until that event, b's run is a's)."""
    if a.script.structure != b.structure:
        return ("structure", None, None, None)
    best = None
    for wa, wb in zip(a.script.writes, b.writes):
        if wa.cid == wb.cid:
            continue
        ba, bb_ = wa.blob, wb.blob
        if ba is bb_ or ba == bb_:
            continue
        x, y = np.frombuffer(ba, np.uint8), np.frombuffer(bb_, np.uint8)
        diff = np.nonzero(x != y)[0].astype(np.int64) + wa.addr
        pages = a.reads.get(wa.space)
        if not pages or not len(diff):
            continue
        for page in np.unique(diff // 4096):
            rec = pages.get(int(page))
            if rec is None:
                continue
            epochs, bits, first = rec
            off = diff[(diff // 4096) == page] % 4096
            w, bit = off // 64, off % 64
            for e, bb, ff in zip(epochs, bits, first):
                if e < wa.epoch:  # (a read before this write saw an earlier content)
                    continue
                hit = (bb[w] >> bit.astype(np.uint64)) & np.uint64(1)
                if hit.any():
                    k = int(np.nonzero(hit)[0][0])
                    cand = (wa.space, int(page) * 4096 + int(off[k]), int(e), int(ff[w[k]]))
                    if best is None or cand[3] < best[3]:
                        best = cand
    return best


class ReuseCache:
    """Results by Script: the same contents (Script.full) or contents that differ only in bytes the run did not read."""

    def __init__(self):
        self.by_full: dict[bytes, Entry] = {}
        self.by_structure: dict[bytes, list[Entry]] = {}
        self.stats = {"same": 0, "reads": 0, "sim": 0}

    def lookup(self, sc: Script):
        e = self.by_full.get(sc.full)
        if e is not None:
            return e, "same", None
        last = None
        for e in self.by_structure.get(sc.structure, []):
            c = first_conflict(e, sc)
            if c is None:
                return e, "reads", None
            last = c
        return None, "sim", last

    def put(self, sc: Script, summ: dict, R) -> Entry:
        e = Entry(sc, summ, _reads_index(R))
        self.by_full[sc.full] = e
        self.by_structure.setdefault(sc.structure, []).append(e)
        return e

    def run(self, bundle: Bundle, prog: Program, timing: dict | None = None, *, harvest: int | None = None,
            keep_payload: bool | None = None, verify: bool = False):
        """(summary, how, conflict): from the cache when exact, else simulated (with read tracking) and kept.
        verify: simulate anyway and fail if a reused result differs (for tests)."""
        sc = script(bundle, prog, timing, harvest=harvest, keep_payload=keep_payload)
        e, how, conflict = self.lookup(sc)
        self.stats[how] += 1
        if e is not None and not verify:
            return e.summary, how, None
        res = launch.run_program(bundle, prog, timing, harvest=harvest, keep_payload=keep_payload, track=True)
        summ = summary(res, prog)
        if e is not None:
            if summ != e.summary:
                raise AssertionError(f"reuse ({how}) gave a different result: {_first_diff(e.summary, summ)}")
            return summ, how, None
        self.put(sc, summ, res.run.track_reads())
        return summ, "sim", conflict


def _first_diff(a: dict, b: dict) -> str:
    for k in a:
        if a[k] != b.get(k):
            return k
    return "?"
