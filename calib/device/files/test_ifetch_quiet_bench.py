"""What shifts a loop's turn from program to program (orrery's instruction fetch): on the device, one binary
at one L1 address took a 42-instruction ring in 42.8 + 4 k cycles, k (0, 1, 2, 4) fixed for a program and drawn anew
at each, even for RISC-V addi only. Is it the other RISCs' L1 reads (their firmware's wait loops) against the timed
RISC's instruction fetch? kernels/ifq_cmp.cpp:
the math TRISC times `turns` turns of a ring (0: 40 dependent addi + addi + bnez, 168 bytes; 1: 14 + 2, 64 bytes) on
the wall clock; modes n (the other RISCs idle in their firmware), q (BRISC, NCRISC, TRISC0 and TRISC2 spin a
register-only loop the while: no L1 access but the timed one's), d (only the data movement RISCs spin), t (only TRISC0 /
TRISC2 spin). Each launch a plain generic_op (no trace), the record read back from the core's L1; launches interleaved
by mode and ring, ORRERY_CALIB_IFQ_P (32) of each.

    ORRERY_CALIB_IFQ_MODES (n,q,d,t), ORRERY_CALIB_IFQ_RINGS (0,1), ORRERY_CALIB_IFQ_P (32), ORRERY_CALIB_IFQ_TURNS (2000), ORRERY_CALIB_IFQ_JSON
Prints "IFQ <mode> ring <r>: cycles a turn ..." (the distribution) and "RESULT ifq".
Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_ifetch_quiet_bench.py -s
"""

from __future__ import annotations

import collections
import json
import os
import statistics
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_llk_cost as L  # noqa: E402

HERE = Path(__file__).resolve().parent / "kernels"
CMP, DM = str(HERE / "ifq_cmp.cpp"), str(HERE / "ifq_dm.cpp")
MODES = [v for v in os.environ.get("ORRERY_CALIB_IFQ_MODES", "n,q,d,t").split(",") if v]
RINGS = [int(v) for v in os.environ.get("ORRERY_CALIB_IFQ_RINGS", "0,1").split(",") if v]
P = int(os.environ.get("ORRERY_CALIB_IFQ_P", "32"))
TURNS = int(os.environ.get("ORRERY_CALIB_IFQ_TURNS", "2000"))
SPIN = 4 * TURNS * 45  # (a spin turn is >= 2 cycles: the spinners outlast the rings, ~2x)
LEN = {0: 42, 1: 16}


def program(mode: str, ring: int, rec: int, slot: int):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    quiet_t = mode in ("q", "t")
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4)
    kernels = [ttnn.KernelDescriptor(kernel_source=CMP, core_ranges=core, compile_time_args=[TURNS, SPIN, rec, slot],
                                     defines=[("RING", str(ring)), ("QUIET", "1" if quiet_t else "0")],
                                     runtime_args=[], config=cfg)]  # fmt: skip
    if mode in ("q", "d"):
        for c in (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()):
            kernels.append(ttnn.KernelDescriptor(kernel_source=DM, core_ranges=core, compile_time_args=[SPIN],
                                                 runtime_args=[], config=c))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_ifetch_quiet_bench(mesh_device):
    mesh = mesh_device
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    spec = ttnn.ShardSpec(crs, [1, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    rec_t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    io = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                        ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    rec = rec_t.buffer_address()
    print(f"IFQ modes {MODES} rings {RINGS}, {P} launches each, {TURNS} turns, spin {SPIN}; record at L1 {rec:#x}",
          flush=True)  # fmt: skip
    got = collections.defaultdict(list)
    rows = []
    for i in range(P):
        for ring in RINGS:
            for mode in MODES:
                slot = 0  # (the same binaries every launch: only the launch's own phase differs)
                ttnn.generic_op([io, rec_t], program(mode, ring, rec, slot))
                ttnn.synchronize_device(mesh)
                w = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(rec_t).flatten().tolist()[:16]]
                ok = w[0] == (0xD1F00000 | ring) and w[2] == TURNS
                per = w[1] / TURNS if ok else float("nan")
                got[(mode, ring)].append(per)
                rows.append({"i": i, "mode": mode, "ring": ring, "ok": ok, "cycles": w[1], "a_turn": per,
                             "pc": w[4]})
    for (mode, ring), v in sorted(got.items()):
        ok = [x for x in v if x == x]
        base = min(ok) if ok else float("nan")
        steps = collections.Counter(round(x - base) for x in ok)
        print(f"IFQ {mode} ring {ring}: cycles a turn min {base:.2f} median {statistics.median(ok):.2f} max "
              f"{max(ok):.2f} over {len(ok)} launches; above the min by (cycles: launches) "
              + ", ".join(f"{k}: {n}" for k, n in sorted(steps.items())), flush=True)  # fmt: skip
    path = os.environ.get("ORRERY_CALIB_IFQ_JSON")
    if path:
        Path(path).write_text(json.dumps({"modes": MODES, "rings": RINGS, "turns": TURNS, "spin": SPIN, "rows": rows}))
    print(f"RESULT ifq: {len(rows)} launches, missing {sum(1 for r in rows if not r['ok'])}", flush=True)
    ttnn.deallocate(rec_t)
    ttnn.deallocate(io)
