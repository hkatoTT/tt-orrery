"""icl1: does an instruction cache miss cost more when the core's L1 is busy (a fused KDA op
at 128 users ran ~10 us slower on the device than in orrery, whose icache miss is a fixed 2 cycles fitted on an idle
L1). One chip. The timed core T = logical (3, 4): its math TRISC runs
`passes` passes over N x 4 bytes of straight-line code (kernels/icache_code.hpp: N 512 = 2 KB fits, N 2048 = 8 KB
refetches each 32-byte line every pass) and records the cycles on the wall clock (kernels/icl1_cmp.cpp). Arms by what
else touches T's L1 meanwhile: i nothing; l TRISC0 loads and TRISC2 stores L1 words in loops; r T's NCRISC reads 2 KB
DRAM pages into T's L1 (NoC 0, batches of 8); w T's BRISC writes 2 KB from T's L1 to DRAM (NoC 1); n four neighbour
cores' BRISCs write 8 KB packets into T's L1 (NoC 0); a all of them. The busy work outlasts the timed passes (sized
2x on orrery). Each arm at N 512 (passes x 4) and N 2048, ORRERY_CALIB_ICL1_RUNS (3) launches each, interleaved.
    ORRERY_CALIB_ICL1_RUNS (3), ORRERY_CALIB_ICL1_ARMS (i,l,r,w,n,a), ORRERY_CALIB_ICL1_JSON (the rows)
Prints "ICL1 <arm> N <n>: cycles a pass ..." and "RESULT icl1".
Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_icl1_bench.py -s
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE  # noqa: E402

HERE = Path(__file__).resolve().parent / "kernels"
CMP, DM = str(HERE / "icl1_cmp.cpp"), str(HERE / "icl1_dm.cpp")
PARAMS = {k: v for k, v in DEVICE_PARAMS_TRACE.items() if not k.startswith("fabric")}
ARMS = [a for a in os.environ.get("ORRERY_CALIB_ICL1_ARMS", "i,l,r,w,n,a").split(",") if a]
RUNS = int(os.environ.get("ORRERY_CALIB_ICL1_RUNS", "3"))
NS = (512, 2048)
PASSES = {512: 400, 2048: 100}  # (~2 x 10^5 cycles each)
SPIN = 120000  # the TRISC loaders' loads / stores
COUNT = {"r": 5000, "w": 5000, "n": 1600}  # the NoC traffic's transactions (outlasting the passes)
T = (3, 4)
WRITERS = [(2, 4), (4, 4), (3, 3), (3, 5)]
BUF = 96 * 1024  # per core: 0 .. 32K the NoC slots, 32K .. 96K the TRISC loaders' words; T: 64K .. 96K also the sink


def program(mesh, arm: str, n: int, slot: int, rec: int, buf: int, dram):
    one = lambda c: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))])  # noqa: E731
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4)
    lmode = 3 if arm in ("l", "a") else 0
    crt = ttnn.RuntimeArgs()
    crt[T[0]][T[1]] = [rec, slot]
    kernels = [ttnn.KernelDescriptor(kernel_source=CMP, core_ranges=one(T),
                                     compile_time_args=[n, PASSES[n], lmode, SPIN, buf + 32768],
                                     runtime_args=crt, config=cfg)]  # fmt: skip
    dacc = ttnn.TensorAccessorArgs(dram).get_compile_time_args()
    da = dram.buffer_address()
    tv = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*T))
    txy = tv.x | (tv.y << 8)
    rd = arm in ("r", "a")
    wr = arm in ("w", "a")
    if rd or wr:
        for proc, noc, on, mode in ((ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0, rd, 1),
                                    (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1, wr, 2)):  # fmt: skip
            if not on:
                continue
            rt = ttnn.RuntimeArgs()
            rt[T[0]][T[1]] = [mode, COUNT["r" if mode == 1 else "w"], da, buf + (0 if mode == 1 else 16384), 0, 0, 2048]
            kernels.append(ttnn.KernelDescriptor(kernel_source=DM, core_ranges=one(T), compile_time_args=dacc,
                                                 runtime_args=rt,
                                                 config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)))  # fmt: skip
    if arm in ("n", "a"):
        rt = ttnn.RuntimeArgs()
        for k, (x, y) in enumerate(WRITERS):
            rt[x][y] = [3, COUNT["n"], da, buf, txy, buf + 65536 + 0 * k, 8192]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in WRITERS])
        kernels.append(ttnn.KernelDescriptor(kernel_source=DM, core_ranges=crs, compile_time_args=dacc, runtime_args=rt,
                                             config=ttnn.DataMovementConfigDescriptor(
                                                 processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_icl1_bench(mesh_device):
    mesh = mesh_device
    cores = [T] + WRITERS
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
    bspec = ttnn.ShardSpec(crs, [BUF // 128, 32], ttnn.ShardOrientation.ROW_MAJOR)
    bmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, bspec)
    buf_t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, len(cores) * BUF // 128, 32]), ttnn.uint32,
                                           ttnn.ROW_MAJOR_LAYOUT, mesh, bmc)  # fmt: skip
    nslot = len(ARMS) * len(NS) * RUNS
    one = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*T), ttnn.CoreCoord(*T))])
    rspec = ttnn.ShardSpec(one, [nslot, 16], ttnn.ShardOrientation.ROW_MAJOR)
    rmc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, rspec)
    rec_t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nslot, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, rmc)
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 128, 512]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                          ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    rec, buf = rec_t.buffer_address(), buf_t.buffer_address()
    print(f"ICL1 arms {ARMS} N {NS} runs {RUNS}; T {T} writers {WRITERS}; records L1 {rec:#x}, buffers {buf:#x}, "
          f"DRAM {dram.buffer_address():#x}", flush=True)  # fmt: skip
    order = []
    for r in range(RUNS):
        for arm in ARMS:
            for n in NS:
                slot = len(order)
                order.append((arm, n, r, slot))
                ttnn.generic_op([dram, rec_t, buf_t], program(mesh, arm, n, slot, rec, buf, dram))
                ttnn.synchronize_device(mesh)
    w = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(rec_t).flatten().tolist()]
    rows, got = [], {}
    for arm, n, r, slot in order:
        x = w[16 * slot: 16 * slot + 16]
        ok = x[0] == (0x1C100000 | slot) and x[2] == PASSES[n] and x[3] == n
        per = x[1] / PASSES[n] if ok else float("nan")
        rows.append({"arm": arm, "n": n, "run": r, "slot": slot, "ok": ok, "cycles": x[1], "per_pass": per})
        got.setdefault((arm, n), []).append(per)
    for (arm, n), v in got.items():
        ok = [y for y in v if y == y]
        med = statistics.median(ok) if ok else float("nan")
        print(f"ICL1 {arm} N {n}: cycles a pass median {med:.1f} (min {min(ok) if ok else 0:.1f}, max "
              f"{max(ok) if ok else 0:.1f}; {med / n:.3f} a instruction)", flush=True)  # fmt: skip
    path = os.environ.get("ORRERY_CALIB_ICL1_JSON")
    if path:
        Path(path).write_text(json.dumps({"arms": ARMS, "ns": list(NS), "runs": RUNS, "passes": PASSES, "rec": rec,
                                          "rows": rows}))  # fmt: skip
    print(f"RESULT icl1: {len(rows)} launches, missing {sum(1 for r in rows if not r['ok'])}", flush=True)
    for t in (rec_t, buf_t, dram):
        ttnn.deallocate(t)
