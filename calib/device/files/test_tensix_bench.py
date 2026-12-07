"""The Tensix side's costs a tile on our own device, for orrery's Tensix model:
tests/test_llk_cost.py's forms (unpack + datacopy and the pack alone by format, matmul by fidelity and weight format,
FPU and SFPU ops, transpose, reduce, a spill and reload; tests/kernels/llk_cost.cpp, one core of a one-chip mesh,
host-timed trace replays at two batch counts) plus the forms orrery's fitted values need measured:
  copy_fp32_u2d   fp32 tiles unpacked straight into a fp32 Dest (unpack-to-dest, UnpackToDestFp32 on CB 0): orrery's
                  tt_unpack_dest_bytes_per_cycle 12 is fitted, its mechanism not confirmed
  copy_bfp4       bfp4 tiles unpacked to SrcA, datacopy
  pack_bfp4       the pack alone into bfp4
  copy_pack_fp32  fp32 unpack + datacopy + pack, fp32 Dest (no unpack-to-dest), for comparison with the first
Prints "LLK <form>: ..." lines (as test_llk_cost) and writes $ORRERY_CALIB_OUT/tensix-<time>.json.

    ORRERY_CALIB_LLK_B (8,40), ORRERY_CALIB_LLK_R (20), ORRERY_CALIB_LLK_REPLAYS (5), ORRERY_CALIB_LLK_ONLY (comma-separated form names)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_tensix_bench.py -s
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

# name: (op, tiles a batch, tiles packed a batch, CB 0 format, CB 1 format, CB 16 format, fp32 Dest, fidelity,
# unpack-to-dest on CB 0)
EXTRA = {
    "copy_fp32_u2d": (1, 4, 0, "fp32", "fp32", "fp32", True, "lofi", True),
    "copy_bfp4": (1, 8, 0, "bfp4", "bf16", "bf16", False, "lofi", False),
    "pack_bfp4": (10, 8, 8, "bf16", "bf16", "bfp4", False, "lofi", False),
    "copy_pack_fp32": (1, 4, 4, "fp32", "fp32", "fp32", True, "lofi", False),
}
FORMS = {**{k: (*v, False) for k, v in L.VARIANTS.items()}, **EXTRA}


def program(v, batches: int):
    """test_llk_cost.program's program, with CB 0 unpacked straight into a fp32 Dest when the form asks."""
    op, tiles, npack, fa, fb, fo, fp32, fid, u2d = v
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(index, fmt, n):
        dtype, page = L.FMT[fmt]
        return ttnn.CBDescriptor(total_size=n * page, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page)])  # fmt: skip

    n = max(tiles, 1)
    cbs = [cb(0, fa, n), cb(1, fb, n), cb(16, fo, n)]
    if op == 16:
        cbs.append(cb(24, fo, n))
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, L.FID[fid]), fp32_dest_acc_en=fp32,
                                       dst_full_sync_en=True)  # fmt: skip
    if u2d:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    k = ttnn.KernelDescriptor(kernel_source=L.KERNEL, core_ranges=core, compile_time_args=[tiles, batches, npack],
                              defines=[("LLK_OP", str(op))], runtime_args=[], config=cfg)  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_tensix_bench(mesh_device):
    mesh = mesh_device
    only = [v for v in os.environ.get("ORRERY_CALIB_LLK_ONLY", "").split(",") if v]
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"LLK batches {L.BS}, {L.R} programs a trace, {L.REPLAYS} replays, {len(FORMS)} forms", flush=True)
    for name, v in FORMS.items():
        if only and name not in only:
            continue
        try:
            t = [L.replay_s(mesh, io, program(v, b)) for b in L.BS]
            tiles = max(v[1], 1)
            us = (t[1] - t[0]) / (L.R * (L.BS[1] - L.BS[0]) * tiles) * 1e6
            rows.append({"form": name, "us_a_tile": round(us, 4), "cycles_a_tile": round(us * L.CLOCK / 1e6, 1),
                         "tiles": tiles, "replay_s": [round(x, 6) for x in t], "variant": list(v)})
            print(f"LLK {name}: {us:.4f} us a tile ({us * L.CLOCK / 1e6:.0f} cycles at 1.35 GHz; replays "
                  f"{t[0] * 1e3:.3f} / {t[1] * 1e3:.3f} ms)", flush=True)  # fmt: skip
        except Exception:
            traceback.print_exc()
            print(f"LLK {name}: did not run (printed, not raised)", flush=True)
    L.OUT.mkdir(parents=True, exist_ok=True)
    path = L.OUT / f"tensix-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": L.BS, "programs": L.R, "replays": L.REPLAYS, "rows": rows}, indent=1) + "\n")
    print(f"RESULT tensix: {len(rows)} forms measured; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
