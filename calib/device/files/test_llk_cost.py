"""orrery's Tensix table: what one LLK operation costs a tile on one core, measured with a
compute kernel alone (tests/kernels/llk_cost.cpp through ttnn.generic_op, one core of a one-chip mesh): a trace of R
programs of B Dest batches of n tiles, at two B; the replays' difference over R (B2 - B1) n is the time a tile (the
programs' own constants drop out).  Forms (VARIANTS): unpack + datacopy by format, the pack alone by format, matmul by
fidelity and weight format, FPU mul / add, SFPU mul / exp / recip / sigmoid / typecast, an op switch (`*_init`) a tile,
transpose, reduce, a Dest batch of one tile, a spill and reload through a CB.  Prints "LLK <form>: <us> us a tile
(<cycles> cycles at 1.35 GHz)" and writes $ORRERY_CALIB_OUT/llkcost-<time>.json.  An exception in a form is
printed and the next form runs; the test ends normally.

    ORRERY_CALIB_LLK_B (8,40), ORRERY_CALIB_LLK_R (20), ORRERY_CALIB_LLK_REPLAYS (5), ORRERY_CALIB_LLK_ONLY (comma-separated form names)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_llk_cost.py -s
"""

from __future__ import annotations

import json
import os
import statistics
import time
import traceback
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE  # noqa: E402

KERNEL = "tests/orrery_calib/kernels/llk_cost.cpp"
BS = tuple(int(v) for v in os.environ.get("ORRERY_CALIB_LLK_B", "8,40").split(","))
R = int(os.environ.get("ORRERY_CALIB_LLK_R", "20"))
REPLAYS = int(os.environ.get("ORRERY_CALIB_LLK_REPLAYS", "5"))
OUT = Path("/tmp/orrery_calib")
PARAMS = {k: v for k, v in DEVICE_PARAMS_TRACE.items() if not k.startswith("fabric")}  # (one chip: no fabric)
CLOCK = 1.35e9

FMT = {"bf16": ("bfloat16", 2048), "fp32": ("float32", 4096), "bfp8": ("bfloat8_b", 1088), "bfp4": ("bfloat4_b", 576)}
FID = {"lofi": "LoFi", "hifi2": "HiFi2", "hifi3": "HiFi3", "hifi4": "HiFi4"}

# name: (op, tiles a batch, tiles packed a batch, CB 0 format, CB 1 format, CB 16 format, fp32 Dest, fidelity)
VARIANTS = {
    "copy_bf16": (1, 8, 0, "bf16", "bf16", "bf16", False, "lofi"),
    "copy_bfp8": (1, 8, 0, "bfp8", "bf16", "bf16", False, "lofi"),
    "copy_fp32": (1, 4, 0, "fp32", "fp32", "fp32", True, "lofi"),
    "pack_bf16": (10, 8, 8, "bf16", "bf16", "bf16", False, "lofi"),
    "pack_bfp8": (10, 8, 8, "bf16", "bf16", "bfp8", False, "lofi"),
    "pack_fp32": (10, 4, 4, "fp32", "fp32", "fp32", True, "lofi"),
    "copy_pack_bf16": (1, 8, 8, "bf16", "bf16", "bf16", False, "lofi"),
    "copy_pack_bf16_n1": (1, 1, 1, "bf16", "bf16", "bf16", False, "lofi"),
    "matmul_bfp8_lofi": (2, 8, 0, "bf16", "bfp8", "bf16", False, "lofi"),
    "matmul_bfp8_hifi2": (2, 8, 0, "bf16", "bfp8", "bf16", False, "hifi2"),
    "matmul_bfp8_hifi4": (2, 8, 0, "bf16", "bfp8", "bf16", False, "hifi4"),
    "matmul_bfp4_lofi": (2, 8, 0, "bf16", "bfp4", "bf16", False, "lofi"),
    "matmul_fp32_hifi4": (2, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "fpu_mul_hifi4": (3, 8, 0, "bf16", "bf16", "bf16", False, "hifi4"),
    "fpu_add": (4, 8, 0, "bf16", "bf16", "bf16", False, "lofi"),
    "sfpu_mul": (5, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "sfpu_exp": (6, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "sfpu_recip": (7, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "sfpu_sigmoid": (8, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "sfpu_typecast": (9, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "sfpu_mul_add_switch": (11, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "sfpu_mul_add": (12, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "transpose_bf16": (13, 8, 0, "bf16", "bf16", "bf16", False, "lofi"),
    "reduce_row_bf16": (14, 8, 0, "bf16", "bf16", "bf16", False, "hifi4"),
    "spill_reload_bf16": (16, 8, 8, "bf16", "bf16", "bf16", False, "lofi"),
}


def program(v, batches: int):
    op, tiles, npack, fa, fb, fo, fp32, fid = v
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(index, fmt, n):
        dtype, page = FMT[fmt]
        return ttnn.CBDescriptor(total_size=n * page, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page)])

    n = max(tiles, 1)
    cbs = [cb(0, fa, n), cb(1, fb, n), cb(16, fo, n)]
    if op == 16:
        cbs.append(cb(24, fo, n))
    k = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=core, compile_time_args=[tiles, batches, npack],
        defines=[("LLK_OP", str(op))], runtime_args=[],
        config=ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, FID[fid]),
                                            fp32_dest_acc_en=fp32, dst_full_sync_en=True),
    )  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)


def replay_s(mesh, io, prog) -> float:
    ttnn.generic_op(io, prog)  # (compiled)
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(R):
            ttnn.generic_op(io, prog)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(REPLAYS):
        t0 = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times.append(time.perf_counter() - t0)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS], indirect=True)
def test_llk_cost(mesh_device):
    mesh = mesh_device
    only = [v for v in os.environ.get("ORRERY_CALIB_LLK_ONLY", "").split(",") if v]
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"LLK batches {BS}, {R} programs a trace, {REPLAYS} replays", flush=True)
    for name, v in VARIANTS.items():
        if only and name not in only:
            continue
        try:
            t = [replay_s(mesh, io, program(v, b)) for b in BS]
            tiles = max(v[1], 1)
            us = (t[1] - t[0]) / (R * (BS[1] - BS[0]) * tiles) * 1e6
            rows.append({"form": name, "us_a_tile": round(us, 4), "cycles_a_tile": round(us * CLOCK / 1e6, 1),
                         "tiles": tiles, "replay_s": [round(x, 6) for x in t]})
            print(f"LLK {name}: {us:.4f} us a tile ({us * CLOCK / 1e6:.0f} cycles at 1.35 GHz; replays "
                  f"{t[0] * 1e3:.3f} / {t[1] * 1e3:.3f} ms)", flush=True)  # fmt: skip
        except Exception:
            traceback.print_exc()
            print(f"LLK {name}: FAILED (printed, not raised)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"llkcost-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": BS, "programs": R, "replays": REPLAYS, "rows": rows}, indent=1) + "\n")
    print(f"wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
