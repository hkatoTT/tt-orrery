"""The same captured program on unmodified ttsim (compute on), and the comparison with orrery.

ttsim steps every core one instruction a clock and computes the tile data; orrery parks wait loops and computes no
data. What must agree is the control: every core executes the same code, the same number of times outside its
wait loops; the NoC counters (how many reads, writes, atomics each tile issued and got answered); the control state
left in L1 and local memory. Build the library with `make -C engine oracle TTSIM=<ttsim src>`.
"""

from __future__ import annotations

import ctypes as C
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .bundle import RUN_MSG_GO, Bundle, Program
from .carrier import Run
from .launch import BRISC_RESET_BIT, SOFT_RESET_ALL, plan

_ENGINE = Path(__file__).resolve().parents[1] / "engine"
TTSIM_HARVEST = 0xC0  # the one-chip ttsim build's logical harvest (P150: tensix columns 6 and 7)
_lib = None


def lib():
    global _lib
    if _lib is None:
        name = "libttsim_oracle.dylib" if os.uname().sysname == "Darwin" else "libttsim_oracle.so"
        L = C.CDLL(os.environ.get("TTSIM_ORACLE_LIB", str(_ENGINE / "build" / name)))
        u32, u64 = C.c_uint32, C.c_uint64
        L.to_init.argtypes = []
        L.to_wr.argtypes = [u32, u64, C.c_char_p, u32]
        L.to_rd.argtypes = [u32, u64, C.c_char_p, u32]
        L.to_clock.argtypes = [u32]
        L.to_harvested_columns.restype = u32
        L.to_watch.argtypes = [C.POINTER(u32), u32]
        L.to_run_counted.restype = u64
        L.to_run_counted.argtypes = [u64, u32, u32, u32]
        L.to_pc_counts.restype = u32
        L.to_pc_counts.argtypes = [u32, u32, C.POINTER(u32), C.POINTER(u64), u32]
        L.to_noc_counters.argtypes = [u32, C.POINTER(u32)]
        L.to_tt_op_counts.argtypes = [C.POINTER(u64)]
        L.to_local_mem.argtypes = [u32, u32, C.c_char_p, u32]
        L.to_init()
        _lib = L
    return _lib


@dataclass
class OracleRun:
    coords: list[int]
    clocks: int
    wall_s: float
    pc_counts: dict = field(default_factory=dict)  # (logical core, rv) -> {pc: count}
    noc: dict = field(default_factory=dict)  # logical core -> 12 counters
    l1: dict = field(default_factory=dict)  # logical core -> bytes of [0, unreserved)
    lmem: dict = field(default_factory=dict)  # (logical core, rv) -> bytes


def dram_coord(ch: int) -> int:
    """A physical NoC coordinate of DRAM channel ch (the chip data's columns and row groups, as orrery numbers them)."""
    from .launch import _chip_json  # noqa: PLC0415

    spec = _chip_json()
    cols, groups = spec["dram_columns"], spec["dram_channel_rows"]
    return cols[ch // len(groups)] | (groups[ch % len(groups)][0] << 6)


def tt_op_counts() -> dict[int, int]:
    """ttsim's Tensix instructions executed so far, by opcode."""
    arr = (C.c_uint64 * 256)()
    lib().to_tt_op_counts(arr)
    return {op: n for op, n in enumerate(arr) if n}


def run_ttsim(bundle: Bundle, prog: Program, *, boot_clocks: int = 300_000, max_clocks: int = 200_000_000,
              boot_only: bool = False, n_cores: int | None = None, settle_clocks: int = 20_000) -> OracleRun:
    """One process can hold one ttsim; call once per process. With boot_only, the firmware boot alone is counted
    (on the first n_cores cores of the program, or all)."""
    L = lib()
    t0 = time.perf_counter()
    mapper = Run(TTSIM_HARVEST)  # orrery's copy of ttsim's translation tables, for the virtual -> physical map
    pl = plan(bundle, prog, mapper.virtual_to_physical, mapper.tile_at)
    cores = pl.cores[:n_cores] if n_cores else pl.cores
    coords = [cr.physical[0] | (cr.physical[1] << 6) for cr in cores]
    for cr, c in zip(cores, coords):
        img = pl.static[cr.logical]
        L.to_wr(c, 0, img, len(img))
    for ch, addr, blob in pl.dram:
        L.to_wr(dram_coord(ch), addr, blob, len(blob))
    arr = (C.c_uint32 * len(coords))(*coords)
    L.to_watch(arr, len(coords))
    for c in coords:
        v = (SOFT_RESET_ALL & ~BRISC_RESET_BIT).to_bytes(4, "little")
        L.to_wr(c, 0xFFB121B0, v, 4)
    clocks = L.to_run_counted(boot_clocks, 0, 0, 0)
    if not boot_only:
        L.to_watch(arr, len(coords))  # count the program alone
        for cr, c in zip(cores, coords):
            for addr, blob in pl.pieces[cr.logical]:
                L.to_wr(c, addr, blob, len(blob))
            L.to_wr(c, pl.launch_addr, pl.launch[cr.logical], len(pl.launch[cr.logical]))
        for c in coords:
            L.to_wr(c, pl.go_addr, bytes([0, 0, 0, RUN_MSG_GO]), 4)
        clocks = L.to_run_counted(max_clocks, pl.go_addr, 0xFF000000, 0)
        # as orrery's run_program: a little longer, for the firmware's work after DONE (its zones, its profiler)
        L.to_run_counted(settle_clocks, 0, 0, 0)
    out = OracleRun(coords, clocks, 0.0)
    for w, cr in enumerate(cores):
        for rv in range(5):
            n = L.to_pc_counts(w, rv, None, None, 0)
            pcs, cnt = (C.c_uint32 * n)(), (C.c_uint64 * n)()
            L.to_pc_counts(w, rv, pcs, cnt, n)
            out.pc_counts[(cr.logical, rv)] = dict(zip(pcs, cnt))
            buf = C.create_string_buffer(4096)
            L.to_local_mem(coords[w], rv, buf, 4096)
            out.lmem[(cr.logical, rv)] = buf.raw
        nc = (C.c_uint32 * 12)()
        L.to_noc_counters(coords[w], nc)
        out.noc[cr.logical] = list(nc)
        buf = C.create_string_buffer(pl.unreserved)
        L.to_rd(coords[w], 0, buf, pl.unreserved)
        out.l1[cr.logical] = buf.raw
    out.wall_s = time.perf_counter() - t0
    return out


def orrery_boot_counted(bundle: Bundle, prog: Program, timing: dict | None = None, *, n_cores: int | None = None,
                      limit: int = 5_000_000) -> tuple[Run, list]:
    """The firmware boot on orrery with the pcs counted (as run_ttsim(boot_only=True)), on ttsim's harvest."""
    run = Run(TTSIM_HARVEST, timing)
    pl = plan(bundle, prog, run.virtual_to_physical, run.tile_at)
    cores = pl.cores[:n_cores] if n_cores else pl.cores
    for cr in cores:
        run.l1_write(cr.tile, 0, pl.static[cr.logical])
    run.start()
    run.count_pcs(True)
    for cr in cores:
        run.soft_reset(cr.tile, SOFT_RESET_ALL & ~BRISC_RESET_BIT)
    run.run(limit)
    return run, cores


def poll_loops(read32, pcs, max_body: int = 64) -> list[tuple[int, int]]:
    """The polling loops among the executed pcs, from the code itself: a backward branch over a short body that
    stores nothing (no store, AMO or Tensix push), so it can only spin until what it reads changes. How often one
    runs is timing (ttsim's NoC is instant, its Tensix runs ahead; orrery parks the loops it sees spin), so the
    comparison leaves their pcs out. read32(addr) reads a code word."""
    out = []
    for pc in pcs:
        w = read32(pc)
        op = w & 0x7F
        if op == 0x63:  # B-type
            imm = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
        elif op == 0x6F:  # JAL
            imm = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
            imm -= (1 << 21) if imm & (1 << 20) else 0
            imm = imm if imm < 0 else 1  # forward jumps are not loops
        else:
            continue
        if op == 0x63 and imm & (1 << 12):
            imm -= 1 << 13
        if imm >= 0 or -imm > max_body:
            continue
        lo = pc + imm
        quiet = True
        for a in range(lo, pc, 4):
            i = read32(a)
            if (i & 3) != 3 or (i & 0x7F) in (0x23, 0x27, 0x2F):  # Tensix push, store, FP store, AMO
                quiet = False
                break
        if quiet:
            out.append((lo, pc))
    return out


def compare_pcs(orrery_counts: dict[int, int], orrery_loops: list[tuple[int, int]], ttsim_counts: dict[int, int],
                clock_pcs: list[int] = ()) -> dict:
    """Executed pcs and counts outside orrery's wait loops: equal sets, and per-pc count differences.

    A loop that polls the wall clock (a delay) runs as often as its time allows, so its count is timing, not control:
    differing pcs that form a run with the same pair of counts around a pc that read the wall clock are reported
    apart, as timed."""
    def in_loop(pc):
        return any(lo <= pc <= hi for lo, hi in orrery_loops)

    ks = {p: c for p, c in orrery_counts.items() if not in_loop(p)}
    ts = {p: c for p, c in ttsim_counts.items() if not in_loop(p)}
    only_k, only_t = set(ks) - set(ts), set(ts) - set(ks)
    diff = {p: (ks[p], ts[p]) for p in set(ks) & set(ts) if ks[p] != ts[p]}
    timed = set()
    runs, run = [], []
    for p in sorted(diff):  # runs of adjacent pcs with the same pair of counts
        if run and (p - run[-1] > 8 or diff[p] != diff[run[-1]]):
            runs.append(run)
            run = []
        run.append(p)
    if run:
        runs.append(run)
    for r in runs:
        if any(r[0] <= c <= r[-1] for c in clock_pcs):
            timed.update(r)
    diff_c = {p: v for p, v in diff.items() if p not in timed}
    return {"pcs_orrery": len(ks), "pcs_ttsim": len(ts), "only_orrery": sorted(only_k)[:20], "only_ttsim": sorted(only_t)[:20],
            "count_diffs": dict(sorted(diff_c.items())[:20]), "n_count_diffs": len(diff_c),
            "timed": dict(sorted((p, diff[p]) for p in timed)[:20]), "n_timed": len(timed),
            "instr_orrery": sum(ks.values()), "instr_ttsim": sum(ts.values())}
