"""The dispatcher's writes of a program, by the program's shape, on our own device (orrery's dispatcher).
A trace of N programs through ttnn.generic_op on a one-chip mesh; each program's BRISC
kernel (tests/kernels/dispatch_bench_dm.cpp) spins a set number of cycles and stamps its start and end on the chip's
wall clock into its core's record (an L1 shard: no NoC), so every gap between programs (the first core's start less the
previous program's last end) is read back after each replay. The trace allocator's choices for each program (stall,
which program it waits for, binary sent) are read from TT_METAL_TRACE_ALLOC_LOG when it is set.

Added here (beyond test_dispatch_bench2.py): A cases with circular buffers and
semaphores in each kernel group (_cb<N>: N CBs of 2 x 2 KB on every group's cores; _sem<N>: N semaphores), as real ops
carry, whose config the dispatcher writes too (a small dense model's 1D matmul: ~11 us of writes on the device, the bench's same shape
without CBs 7.3 us), and B cases of the multi-rectangle shapes c60 / r5 / lfm17 with pad 0 / 8 KB (each program's
binaries sent: is a binary written once a rectangle?). From test_dispatch_bench2.py: the A cases of kernel groups over
several core rectangles (the dispatcher multicasts a group's binaries, launch message and config a rectangle): r3 = one
group over 3 rectangles (48 + 4 + 11 = 63 cores: a small dense model's 1D matmul's receivers), c60 = one 12 x 5 rectangle, r5 = one group
over 5 one-row rectangles of 12 cores (rows 0, 2, 4, 6, 8: 60 cores), lfm17 = a small dense model's 1D matmul's 3 groups (its sender
(0, 0), the 3-rectangle receivers, (4, 5) .. (11, 5)); _k5 with an NCRISC and a compute kernel in each group.

Cases (the grid's cores in rectangles; rta = runtime-arg words a core; pad = nops in the binary):
  A  one program enqueued N times (its binary kept on the ring), spin 0, so the dispatcher's writes pace the programs:
     cores 1 / 8 / 32 / 64 / all; rta 4 / 64 / 256 on all cores; kernel groups 2 / 4 / 9 (the experts op's shape:
     64, 32, 8, 8 and five single cores, "g9e"; with its runtime-arg words a core, "g9x"); BRISC + NCRISC + 3 TRISCs
  B  6 programs in turn (each a binary of its own, sent each time once the ring cannot keep them): 1 core / all cores
     x pad 0 / 8 KB / 24 KB; g9x with 4 programs
  C  (a 30 us program on one core, then the shape) x N/2: the shape's writes hidden behind the long program
  D  8 one-core programs in turn (6 KB binaries, sent), spin 0 / 2 / 10 us, and on two cores in turn: the head's chain
     of one-core ops (1.42 - 1.48 us before each on the device, whatever came before)
  E  (a one-core stamp program, ttnn.typecast of one tile) x N/2: a metal2 op between stamps (its slot: the gap before
     it, its kernel and the gap after it)
  F  (the dispatcher's continuation after a long program) (a 30 us program on
     `prev`'s cores, then `next` with spin 0) x N/2: F_<prev>_<next> for prev 1 / 8 / 32 / 64 / all cores, next all
     or one core: does the next program's setup wait behind the long one by the previous program's core count (its
     DONE messages, the go's); F_allk<us>_all: the long program's cores end `us` apart (spin 30 us + us x rank /
     (cores - 1)): what the next program waits for, its first or its last core
Prints "DSB <case>" lines and writes $ORRERY_CALIB_OUT/dispatch-<time>.json (per case and replay every program's
start / end in us from the first start, and the allocator's lines).

    ORRERY_CALIB_DSB_N (32 programs a trace), ORRERY_CALIB_DSB_REPLAYS (3), ORRERY_CALIB_DSB_CASES (comma separated names, default all),
    ORRERY_CALIB_DSB_PERCORE=1 (each core's start / end of a case's last 4 programs, in the JSON's replays)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dispatch_bench3.py -s
"""

from __future__ import annotations

import json
import os
import re
import statistics
import time
import traceback
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib._trace import is_device_timeout, traced  # noqa: E402
from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE  # noqa: E402

PARAMS = {k: v for k, v in DEVICE_PARAMS_TRACE.items() if not k.startswith("fabric")}  # (one chip: no fabric)

DM = "tests/orrery_calib/kernels/dispatch_bench_dm.cpp"
CMP = "tests/orrery_calib/kernels/dispatch_bench_cmp.cpp"
N = int(os.environ.get("ORRERY_CALIB_DSB_N", "32"))
REPLAYS = int(os.environ.get("ORRERY_CALIB_DSB_REPLAYS", "3"))
ONLY = [c for c in os.environ.get("ORRERY_CALIB_DSB_CASES", "").split(",") if c]
ALLOC_LOG = os.environ.get("TT_METAL_TRACE_ALLOC_LOG")
PERCORE = os.environ.get("ORRERY_CALIB_DSB_PERCORE") == "1"  # (each core's start / end of the last 4 programs)
NREC = 64  # records a core (programs a trace at most)
CLK_MHZ = 1350.0
M32 = 0xFFFFFFFF
MAGIC = 0xD15B
US = int(CLK_MHZ)  # cycles a us


def rect(x0, y0, x1, y1):
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)], ttnn.CoreRange(
        ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)
    )


def shapes(grid) -> dict:
    """name -> [(cores, CoreRangeSet, rta words)] (one entry a kernel group)."""
    gx, gy = grid.x, grid.y
    out = {}

    def one(name, x0, y0, x1, y1, rta=4):
        cs, r = rect(x0, y0, x1, y1)
        out[name] = [(cs, ttnn.CoreRangeSet([r]), rta)]

    one("c1", 0, 0, 0, 0)
    one("c1b", 1, 0, 1, 0)
    one("c8", 0, 0, 7, 0)
    one("c32", 0, 0, 7, 3)
    one("c64", 0, 0, 7, 7)
    one("all", 0, 0, gx - 1, gy - 1)
    one("all_rta64", 0, 0, gx - 1, gy - 1, 64)
    one("all_rta256", 0, 0, gx - 1, gy - 1, 256)
    for g in (2, 4):
        bands = []
        for i in range(g):
            y0, y1 = i * gy // g, (i + 1) * gy // g - 1
            cs, r = rect(0, y0, gx - 1, y1)
            bands.append((cs, ttnn.CoreRangeSet([r]), 4))
        out[f"g{g}"] = bands
    if gx >= 12 and gy >= 10:  # groups over several rectangles
        def multi(rects, rta=4):
            cs, rr = [], []
            for x0, y0, x1, y1 in rects:
                c, r = rect(x0, y0, x1, y1)
                cs += c
                rr.append(r)
            return (cs, ttnn.CoreRangeSet(rr), rta)
        out["r3"] = [multi([(0, 1, 11, 4), (0, 5, 3, 5), (1, 0, 11, 0)])]
        one("c60", 0, 0, 11, 4)
        out["r5"] = [multi([(0, y, 11, y) for y in (0, 2, 4, 6, 8)])]
        out["lfm17"] = [multi([(0, 0, 0, 0)]), multi([(0, 1, 11, 4), (0, 5, 3, 5), (1, 0, 11, 0)]), multi([(4, 5, 11, 5)])]
    if gx >= 12 and gy >= 10:  # the experts op's groups: 64, 32, 8, 8 cores and five single cores
        rs = [rect(0, 0, 7, 7), rect(8, 0, 11, 7), rect(0, 8, 7, 8), rect(0, 9, 7, 9)]
        rs += [rect(x, 8, x, 8) for x in (8, 9, 10, 11)] + [rect(8, 9, 8, 9)]
        out["g9e"] = [(cs, ttnn.CoreRangeSet([r]), 4) for cs, r in rs]
        words = [98, 47, 239, 43, 162, 32, 32, 32, 32]  # (its runtime-arg bytes a core / 4)
        out["g9x"] = [(cs, ttnn.CoreRangeSet([r]), w) for (cs, r), w in zip(rs, words)]
    return out


class Bench:
    def __init__(self, mesh):
        self.mesh = mesh
        self.grid = mesh.compute_with_storage_grid_size()
        gx, gy = self.grid.x, self.grid.y
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        spec = ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        self.res = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mc
        )
        self.addr = self.res.buffer_address()
        self.shapes = shapes(self.grid)
        self.tile = ttnn.from_torch(
            torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )  # fmt: skip
        self.dummy = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def program(self, shape: str, key: int, idx: int, spin: int, tag: int, pad: int = 0, k5: bool = False,
                skew: int = 0, ncb: int = 0, nsem: int = 0):
        """A ProgramDescriptor: per kernel group a BRISC stamp kernel (key + group), with k5 an NCRISC kernel and a
        compute kernel too; this enqueue's idx / spin / tag in every core's runtime args."""
        kernels = []
        for gi, (cores, crs, rta) in enumerate(self.shapes[shape]):
            rt = ttnn.RuntimeArgs()
            for i, (x, y) in enumerate(cores):  # (skew: the cores' spins spread over `skew` cycles by their rank)
                rt[x][y] = [idx, spin + (skew * i // max(len(cores) - 1, 1) if skew else 0), tag] + [0] * (rta - 3)
            kk = key * 16 + gi
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=DM, core_ranges=crs, compile_time_args=[0, pad, kk, rta], runtime_args=rt,
                    common_runtime_args=[self.addr],
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                )  # fmt: skip
            )
            if k5:
                rn = ttnn.RuntimeArgs()
                rc = ttnn.RuntimeArgs()
                for x, y in cores:
                    rn[x][y] = [idx, spin, tag]
                    rc[x][y] = [spin]
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=DM, core_ranges=crs, compile_time_args=[1, pad, kk, 3], runtime_args=rn,
                        config=ttnn.DataMovementConfigDescriptor(
                            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                        ),
                    )  # fmt: skip
                )
                kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=CMP, core_ranges=crs, compile_time_args=[kk, pad], runtime_args=rc,
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, dst_full_sync_en=True
                        ),
                    )  # fmt: skip
                )
        cbs, sems = [], []
        if ncb or nsem:  # (CBs / semaphores on every group's cores; the kernels never touch them)
            allc = ttnn.CoreRangeSet([r for _, crs, _ in self.shapes[shape] for r in crs.ranges()])
            for i in range(ncb):
                cbs.append(ttnn.CBDescriptor(
                    total_size=4096, core_ranges=allc,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)],
                ))  # fmt: skip
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allc, initial_value=0) for i in range(nsem)]
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)

    def seq(self, case: str, tag: int) -> list:
        """The case's N enqueues: ("prog", shape, ProgramDescriptor) or ("typecast", None, None); the stamped ones are
        idx 0 .. in order."""
        out = []
        idx = 0

        def p(shape, key, spin=0, pad=0, k5=False, skew=0, ncb=0, nsem=0):
            nonlocal idx
            out.append(("prog", shape, self.program(shape, key, idx, spin, tag, pad, k5, skew, ncb, nsem)))
            idx += 1

        kind, _, rest = case.partition("_")
        if kind == "A":
            ncb = nsem = 0
            parts = rest.split("_")
            while parts and (parts[-1].startswith("cb") or parts[-1].startswith("sem")) and parts[-1][-1].isdigit():
                t = parts.pop()
                if t.startswith("cb"):
                    ncb = int(t[2:])
                else:
                    nsem = int(t[3:])
            rest = "_".join(parts)
            k5 = rest.endswith("_k5")
            shape = rest[: -len("_k5")] if k5 else rest
            for _ in range(N):
                p(shape, 1, k5=k5, ncb=ncb, nsem=nsem)
        elif kind == "B":  # B_<shape>_p<KB>: programs in turn, each its own binary
            shape, pkb = rest.rsplit("_p", 1)
            m = 4 if shape.startswith("g9") else 6
            for i in range(N):
                p(shape, 100 + i % m, pad=int(pkb) * 256)
        elif kind == "C":  # (30 us on one core, the shape) x N/2
            for _ in range(N // 2):
                p("c1", 200, spin=30 * US)
                p(rest, 1)
        elif kind == "D":  # D_s<us>: 8 one-core programs in turn, 6 KB each; D_alt: on two cores in turn
            for i in range(N):
                if rest == "alt":
                    p("c1" if i % 2 == 0 else "c1b", 300 + i % 8, pad=1500)
                else:
                    p("c1", 300 + i % 8, spin=int(rest[1:]) * US, pad=1500)
        elif kind == "F":  # F_<prev>_<next>: (30 us on prev's cores, next) x N/2; prev allk<us>: its ends us apart
            prev, nxt = rest.rsplit("_", 1)
            skew = 0
            if prev.startswith("allk"):
                skew, prev = int(prev[4:]) * US, "all"
            for _ in range(N // 2):
                p(prev, 210, spin=30 * US, skew=skew)
                p(nxt, 1)
        elif kind == "E":  # (stamp, typecast of one tile) x N/2
            for _ in range(N // 2):
                p("c1", 1)
                out.append(("typecast", None, None))
        return out

    def run(self, items, keep: list):
        for what, _, prog in items:
            if what == "prog":
                ttnn.generic_op([self.dummy, self.res], prog)
            else:
                keep.append(ttnn.typecast(self.tile, ttnn.float32))

    def percore(self, n_stamped: int, tag: int, idxs) -> dict:
        """Per stamped program in idxs: each core's (x, y, start, end) in cycles from the program's first start."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.res)[0]).to(torch.int64) & M32
        gx, gy = self.grid.x, self.grid.y
        t = t.reshape(gx * gy, NREC, 16)
        out = {}
        for i in idxs:
            if i >= n_stamped:
                continue
            sel = (t[:, i, 5] == MAGIC) & (t[:, i, 3] == tag)
            cores = [c for c in range(gx * gy) if bool(sel[c])]
            if not cores:
                continue
            s0 = min(int(t[c, i, 0]) for c in cores)
            out[i] = [[c % gx, c // gx, (int(t[c, i, 0]) - s0) & M32, (int(t[c, i, 1]) - s0) & M32] for c in cores]
        return out

    def records(self, n_stamped: int, tag: int) -> tuple:
        """Per stamped program (start, end) in cycles (start: the first core's, end: the last core's), the cores that
        stamped each, and bad records (magic / tag / idx wrong)."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.res)[0]).to(torch.int64) & M32
        gx, gy = self.grid.x, self.grid.y
        t = t.reshape(gx * gy, NREC, 16)
        live = (t[:, :n_stamped, 5] == MAGIC) & (t[:, :n_stamped, 3] == tag)
        bad = int(((t[:, :n_stamped, 5] == MAGIC) & (t[:, :n_stamped, 3] == tag) & (
            t[:, :n_stamped, 2] != torch.arange(n_stamped))).sum())  # fmt: skip
        out, cores = [], []
        ref = None
        for i in range(n_stamped):
            sel = live[:, i]
            if not bool(sel.any()):
                out.append(None)
                cores.append(0)
                continue
            s = t[sel, i, 0].tolist()
            e = t[sel, i, 1].tolist()
            if ref is None:
                ref = min(s)
            rel = lambda v: (v - ref) & M32  # noqa: E731  (the wall clock's low word; a replay is far under 3 s)
            rs, re_ = sorted(rel(v) for v in s), sorted(rel(v) for v in e)
            out.append((rs[0], re_[-1], rs[len(rs) // 2], rs[-1], re_[0]))
            cores.append(int(sel.sum()))
        return out, cores, bad


def alloc_lines(offset: int) -> tuple:
    if not ALLOC_LOG or not os.path.exists(ALLOC_LOG):
        return [], offset
    with open(ALLOC_LOG) as f:
        f.seek(offset)
        text = f.read()
        new = f.tell()
    rows = []
    for line in text.splitlines():
        m = re.match(r"(\d+) (.*) kernels (.*)$", line)
        if not m:
            continue
        kv = m.group(2).split()
        d = {kv[j]: int(kv[j + 1]) for j in range(0, len(kv) - 1, 2) if re.fullmatch(r"-?\d+", kv[j + 1])}
        d["i"] = int(m.group(1))
        d["kernels"] = m.group(3)
        rows.append(d)
    return rows, new


def cases() -> list:
    out = [f"A_{s}" for s in ("c1", "c8", "c32", "c64", "all", "all_rta64", "all_rta256", "g2", "g4", "g9e", "g9x")]
    out += [f"A_{s}" for s in ("r3", "c60", "r5", "lfm17")] + ["A_lfm17_k5", "A_c60_k5", "A_r3_k5"]
    out += ["A_c1_cb8", "A_all_cb8", "A_all_sem8", "A_all_cb8_sem8", "A_lfm17_k5_cb8", "A_lfm17_k5_cb8_sem4", "A_c60_k5_cb8"]
    out += ["A_all_k5", "A_g9x_k5"]
    out += [f"B_{s}_p{k}" for s in ("c1", "all") for k in (0, 8, 24)] + ["B_g9x_p8"]
    out += [f"B_{s}_p{k}" for s in ("c60", "r5", "lfm17") for k in (0, 8)]  # (binaries sent to several rectangles)
    out += ["B_c60_p24", "B_r5_p24", "B_lfm17_p12"]  # (binaries too big for the ring: sent every program)
    out += ["C_c1", "C_all", "C_g9x", "C_all_rta256"]
    out += ["D_s0", "D_s2", "D_s10", "D_alt"]
    out += ["E_typecast"]
    out += [f"F_{p}_all" for p in ("c1", "c8", "c32", "c64", "all")] + ["F_all_c1", "F_c64_c1", "F_allk1_all", "F_allk5_all"]
    return [c for c in out if not ONLY or c in ONLY]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_dispatch_bench(mesh_device):
    mesh = mesh_device
    b = Bench(mesh)
    off = os.path.getsize(ALLOC_LOG) if ALLOC_LOG and os.path.exists(ALLOC_LOG) else 0
    print(f"DSB grid {b.grid.x}x{b.grid.y}, {N} programs a trace, {REPLAYS} replays, allocator log {ALLOC_LOG}; "
          f"shapes {sorted(b.shapes)}", flush=True)  # fmt: skip
    rows = []
    for ci, case in enumerate(cases(), 1):
        tag = ci
        keep = []
        try:
            if ("g9" in case) and "g9e" not in b.shapes:
                print(f"DSB {case}: did not run (the grid {b.grid.x}x{b.grid.y} is under 12x10)", flush=True)
                continue
            items = b.seq(case, tag)
            n_st = sum(1 for w, _, _ in items if w == "prog")
            b.run(items, keep)  # (compiled, and every program's state before the capture)
            ttnn.synchronize_device(mesh)
            _, off = alloc_lines(off)
            with traced(mesh) as trace:
                b.run(items, keep)
            reps = []
            try:
                alloc, off = alloc_lines(off)
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)  # (warm)
                more, off = alloc_lines(off)
                alloc += more
                for _ in range(REPLAYS):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    host = time.perf_counter() - t0
                    recs, cores, bad = b.records(n_st, tag)
                    pc = b.percore(n_st, tag, (n_st - 4, n_st - 3, n_st - 2, n_st - 1)) if PERCORE else {}
                    reps.append({"host_s": host, "recs": recs, "cores": cores, "bad": bad, "percore": pc})
            finally:
                ttnn.release_trace(mesh, trace)
            gaps, periods, durs = [], [], []
            par = {0: [], 1: []}  # (C: the gaps before the long program / before the shape)
            for r in reps:
                rr = r["recs"]
                for i in range(2, len(rr)):
                    if rr[i] is None or rr[i - 1] is None:
                        continue
                    gaps.append((rr[i][0] - rr[i - 1][1]) / CLK_MHZ)
                    par[i % 2].append(gaps[-1])
                    periods.append((rr[i][0] - rr[i - 1][0]) / CLK_MHZ)
                for x in rr:
                    if x is not None:
                        durs.append((x[1] - x[0]) / CLK_MHZ)
            spread, first_end = [], []  # (F: the short program's start spread; its first start - the long one's first end)
            for r in reps:
                rr = r["recs"]
                for i in range(3, len(rr), 2):
                    if rr[i] is not None and rr[i - 1] is not None:
                        spread.append((rr[i][3] - rr[i][0]) / CLK_MHZ)
                        first_end.append((rr[i][0] - rr[i - 1][4]) / CLK_MHZ)
            missing = sum(1 for r in reps for x in r["recs"] if x is None)
            stalls = [a for a in alloc if a.get("stall_first") or a.get("stall_before")]
            agos = {}
            for a in stalls:
                agos[a.get("sync_ago")] = agos.get(a.get("sync_ago"), 0) + 1
            sent = sum(1 for a in alloc if a.get("send_binary"))
            q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")  # noqa: E731
            med = lambda v: statistics.median(v) if v else float("nan")  # noqa: E731
            print(f"DSB {case}: {len(items)} enqueues ({n_st} stamped); gap med {med(gaps):.3f} us (p10 {q(gaps, .1):.3f}, "
                  f"p90 {q(gaps, .9):.3f}); period med {med(periods):.3f}; kernel med {med(durs):.3f}; host a replay "
                  f"{med([r['host_s'] for r in reps]) * 1e6:.1f} us; allocator: {len(alloc)} nodes, stalls "
                  f"{len(stalls)} (ago {dict(sorted(agos.items()))}), binaries sent {sent}; records missing {missing}, "
                  f"bad {sum(r['bad'] for r in reps)}" + (f"; gaps before the shape {med(par[1]):.3f}, before the "
                  f"30 us program {med(par[0]):.3f}" if case.startswith(("C_", "F_")) else "")
                  + (f"; the next's start spread {med(spread):.3f} us, gap from the long one's first end "
                     f"{med(first_end):.3f}" if case.startswith("F_") else ""), flush=True)  # fmt: skip
            rows.append({
                "case": case, "enqueues": len(items), "stamped": n_st,
                "kinds": [w if w != "prog" else s for w, s, _ in items],
                "replays": [{"host_s": r["host_s"], "cores": r["cores"], "bad": r["bad"],
                             "us": [None if x is None else [x[0] / CLK_MHZ, x[1] / CLK_MHZ] for x in r["recs"]],
                             # (start min, median, max, end min, max)
                             "us5": [None if x is None else [x[0] / CLK_MHZ, x[2] / CLK_MHZ, x[3] / CLK_MHZ,
                                                             x[4] / CLK_MHZ, x[1] / CLK_MHZ] for x in r["recs"]],
                             "percore": r["percore"]}
                            for r in reps],
                "alloc": alloc, "gap_med_us": med(gaps), "period_med_us": med(periods), "kernel_med_us": med(durs),
            })  # fmt: skip
        except Exception as e:
            traceback.print_exc()
            print(f"DSB {case}: did not run (printed, not raised)", flush=True)
            if is_device_timeout(e):
                raise
        finally:
            for t in keep:
                ttnn.deallocate(t)
    out_dir = Path("/tmp/orrery_calib")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"dispatch-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"n": N, "replays": REPLAYS, "grid": [b.grid.x, b.grid.y], "clk_mhz": CLK_MHZ,
                                "rows": rows}, indent=1) + "\n")  # fmt: skip
    print(f"RESULT dispatch: {len(rows)} cases measured; wrote {path}", flush=True)
    for t in (b.tile, b.res, b.dummy):
        ttnn.deallocate(t)
