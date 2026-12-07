"""L1 loads and the routing's top-k loop on each Blackhole RISC (orrery): with
orrery's routing inputs filled (--fill-l1) the routing stages still run 0.92-0.93 of the device's (T-TOPK on the unpack
TRISC 3.23 against 3.52 us), and orrery's L1 load costs were measured on BRISC / NCRISC only. The cases in
tests/kernels/lsu_cases.h: a dependent chain of loads, four independent loads at a time, the routing's top_k<8, 288>
(rt_common.hpp without its zones) over 288 LCG keys and over zeros, each on BRISC, NCRISC and TRISC 0 / 1 / 2 of one
core (logical (0, 0)), timed on the wall clock (cold, warm). Records and data in an L1 shard on the core.
Prints "LSU" lines and a "RESULT" line.

    LSU_RISCS   "brisc,ncrisc,trisc0,trisc1,trisc2" (default)
    LSU_JSON    a path for every chip's records (JSON)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_lsu_bench.py -s
"""

from __future__ import annotations

import json
import os
import statistics
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

KDIR = "tests/orrery_calib/kernels"
DM = f"{KDIR}/lsu_bench_dm.cpp"
CMP = f"{KDIR}/lsu_bench_cmp.cpp"
RISCS = ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
SLOTS = 16  # record slots a RISC
AREA = 8192  # data bytes a RISC (after the records)
M32 = 0xFFFFFFFF
MAGIC = 0xC5A0
# (name, op, n)
CASES = (("lw chain", 0, 256), ("lw x4", 1, 256), ("top_k 288 keys", 2, 8), ("top_k zeros", 3, 8),
         ("local lw chain", 4, 256), ("local shift 7", 5, 64))  # (4 / 5: the RISC's local RAM)


def program(rec_addr: int, core, risc: str, key: int):
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    r = RISCS.index(risc)
    args = [rec_addr, rec_addr + 64 * SLOTS * len(RISCS) + AREA * r, SLOTS * r, r, len(CASES)]
    for _, op, n in CASES:
        args += [op, n]
    rt = ttnn.RuntimeArgs()
    rt[core.x][core.y] = args
    if risc in ("brisc", "ncrisc"):
        config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0 if risc == "brisc" else ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0 if risc == "brisc" else ttnn.NOC.NOC_1,
        )
        kernel = ttnn.KernelDescriptor(kernel_source=DM, core_ranges=cr, compile_time_args=[key], runtime_args=rt,
                                       config=config)  # fmt: skip
    else:
        kernel = ttnn.KernelDescriptor(
            kernel_source=CMP, core_ranges=cr, compile_time_args=[int(risc[-1]), key], runtime_args=rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
        )  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_lsu_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


def bench(mesh):
    riscs = os.environ.get("LSU_RISCS", ",".join(RISCS)).split(",")
    assert all(r in RISCS for r in riscs), riscs
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    nrow = SLOTS * len(RISCS) + AREA * len(RISCS) // 64
    spec = ttnn.ShardSpec(crs, [nrow, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nrow, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    dummy = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    addr = res.buffer_address()
    print(f"LSU {len(CASES)} cases, RISCs {riscs}, {mesh.get_num_devices()} chips; records at L1 {addr:#x}", flush=True)
    out = {"cases": [list(c) for c in CASES], "riscs": {}}
    bad = 0
    for risc in riscs:
        r = RISCS.index(risc)
        ttnn.generic_op([dummy, res], program(addr, core, risc, 1 + r))
        ttnn.synchronize_device(mesh)
        chips = [(ttnn.to_torch(c).to(torch.int64)[0, 0] & M32).reshape(-1).tolist() for c in ttnn.get_device_tensors(res)]
        rows = []
        for c, (name, op, n) in enumerate(CASES):
            recs = [ch[16 * (SLOTS * r + c):16 * (SLOTS * r + c) + 16] for ch in chips]
            ok = all(x[0] == ((MAGIC << 16) | c) and x[6] == r for x in recs) and len({x[5] for x in recs}) == 1
            bad += 0 if ok else 1
            warm = [x[4] for x in recs]
            rows.append({"name": name, "op": op, "n": n, "warm": warm, "cold": [x[3] for x in recs],
                         "result": recs[0][5], "ok": ok})  # fmt: skip
            unit = n * 288 if op in (2, 3) else n * 7 if op == 5 else n
            print(f"LSU {risc:6s} {name:16s}: {statistics.median(warm):9.0f} cycles ({statistics.median(warm) / unit:.3f} a "
                  f"{'load' if op <= 1 else 'key'}), result {recs[0][5]}{'' if ok else '  BAD'}", flush=True)  # fmt: skip
        out["riscs"][risc] = rows
    path = os.environ.get("LSU_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT lsu: {len(riscs)} RISCs x {len(CASES)} cases on {mesh.get_num_devices()} chips; bad {bad}", flush=True)
    for t in (res, dummy):
        ttnn.deallocate(t)
