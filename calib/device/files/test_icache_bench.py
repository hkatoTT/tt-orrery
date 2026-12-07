"""The baby RISC-V cores' instruction cache on our own device, for orrery's instruction fetch:
tests/kernels/icache_bench_dm.cpp (BRISC / NCRISC) and icache_bench_cmp.cpp (one
TRISC), one core of a one-chip mesh, `passes` passes over N x 4 bytes of straight-line code (icache_code.hpp: each
`addi` on the one before, one a cycle when it hits); host-timed trace replays at two pass counts (as test_llk_cost.py):
the difference over the passes is a warm pass's cycles, N while the code fits that core's cache. The firmware
invalidates every core's instruction cache before each program, and the Blackhole documentation gives no size (the
Wormhole one: BRISC, TRISC0, TRISC2 2 KiB, TRISC1, NCRISC 512 bytes), so the sizes sweep 256 bytes .. 8 KiB.
Prints "ICB <risc> <bytes>: ..." lines and writes $ORRERY_CALIB_OUT/icache-<time>.json.

    ORRERY_CALIB_ICB_P (16,272 passes), ORRERY_CALIB_ICB_SIZES (bytes, comma separated), ORRERY_CALIB_ICB_RISCS (brisc,ncrisc,trisc0,trisc1,
    trisc2), ORRERY_CALIB_LLK_R (20 programs a trace), ORRERY_CALIB_LLK_REPLAYS (5)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_icache_bench.py -s
"""

from __future__ import annotations

import json
import os
import time
import traceback

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib import test_llk_cost as L  # noqa: E402

DM = "tests/orrery_calib/kernels/icache_bench_dm.cpp"
CMP = "tests/orrery_calib/kernels/icache_bench_cmp.cpp"
PS = tuple(int(v) for v in os.environ.get("ORRERY_CALIB_ICB_P", "16,272").split(","))
SIZES = [int(v) for v in os.environ.get("ORRERY_CALIB_ICB_SIZES", "256,512,768,1024,1536,2048,3072,4096,8192").split(",")]
RISCS = os.environ.get("ORRERY_CALIB_ICB_RISCS", "brisc,ncrisc,trisc0,trisc1,trisc2").split(",")


def program(risc: str, n: int, passes: int):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    if risc in ("brisc", "ncrisc"):
        config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0 if risc == "brisc" else ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0 if risc == "brisc" else ttnn.NOC.NOC_1,
        )
        k = ttnn.KernelDescriptor(kernel_source=DM, core_ranges=core, compile_time_args=[n, passes], runtime_args=[],
                                  config=config)  # fmt: skip
    else:
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                           dst_full_sync_en=True)  # fmt: skip
        k = ttnn.KernelDescriptor(kernel_source=CMP, core_ranges=core, compile_time_args=[n, passes, int(risc[-1])],
                                  runtime_args=[], config=cfg)  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_icache_bench(mesh_device):
    mesh = mesh_device
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"ICB passes {PS}, sizes {SIZES}, RISCs {RISCS}, {L.R} programs a trace, {L.REPLAYS} replays", flush=True)
    for risc in RISCS:
        for size in SIZES:
            n = size // 4
            try:
                t = [L.replay_s(mesh, io, program(risc, n, p)) for p in PS]
                cyc = (t[1] - t[0]) / (L.R * (PS[1] - PS[0])) * L.CLOCK
                rows.append({"risc": risc, "bytes": size, "instructions": n, "cycles_a_pass": round(cyc, 1),
                             "cycles_an_instruction": round(cyc / n, 3), "replay_s": [round(x, 6) for x in t]})  # fmt: skip
                print(f"ICB {risc} {size}: {cyc:.0f} cycles a pass, {cyc / n:.3f} an instruction at 1.35 GHz; replays "
                      f"{t[0] * 1e3:.3f} / {t[1] * 1e3:.3f} ms", flush=True)  # fmt: skip
            except Exception:
                traceback.print_exc()
                print(f"ICB {risc} {size}: did not run (printed, not raised)", flush=True)
    L.OUT.mkdir(parents=True, exist_ok=True)
    path = L.OUT / f"icache-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"passes": PS, "programs": L.R, "replays": L.REPLAYS, "rows": rows}, indent=1) + "\n")
    print(f"RESULT icache: {len(rows)} cases measured; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
