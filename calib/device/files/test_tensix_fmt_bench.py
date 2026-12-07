"""The unpacker's and the packer's cost a tile by data format on our own device, for orrery's Tensix model
(and whether orrery handles the low-precision forms):
tests/test_llk_cost.py's harness (tests/kernels/llk_cost.cpp, one core of a one-chip mesh, host-timed trace replays at
two batch counts, the difference a tile) with the formats bf16, BFP8, BFP4, FP8 e4m3 and fp32:
  copy_<f>          <f> tiles unpacked to SrcA + datacopy into a 16-bit Dest (8 a batch)
  copy_<f>_d32      the same into a fp32 Dest (4 a batch; FP8 e4m3 only here: tt-metal asks a fp32 Dest for it)
  pack_<f>          a 16-bit Dest packed into <f> (8 a batch), nothing else
  pack_d32_<f>      a fp32 Dest packed into <f> (4 a batch)
  matmul_<f>_<fid>[_d32]  bf16 SrcA x <f> SrcB tiles (the weights' format), 16-bit (8) or fp32 Dest (4); no FP8
  copy_pack_<f>[_d32]     <f> in and out: unpack + datacopy + pack together
  tdest32 / tdest16f / tdest32f  transpose_dest of each Dest tile (32-bit within the faces / 16-bit and 32-bit with
                    the faces too), nothing unpacked or packed
Prints "LLK <form>: ..." lines and writes $ORRERY_CALIB_OUT/tensixfmt-<time>.json.
    ORRERY_CALIB_LLK_B (8,40), ORRERY_CALIB_LLK_R (20), ORRERY_CALIB_LLK_REPLAYS (5), ORRERY_CALIB_LLK_ONLY (comma-separated names or patterns)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_tensix_fmt_bench.py -s (from its own directory)
"""

from __future__ import annotations

import fnmatch
import json
import os
import sys
import time
import traceback
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_llk_cost as L  # noqa: E402

KERNEL = str(Path(__file__).resolve().parent / "kernels" / "llk_cost.cpp")
FMT = {**L.FMT, "fp8": ("fp8_e4m3", 1024)}
LOW = ("bf16", "bfp8", "bfp4")  # (a 16-bit Dest; FP8 e4m3 needs a fp32 Dest in tt-metal)
ALL = LOW + ("fp8",)
# name: (op, tiles a batch, tiles packed a batch, CB 0 format, CB 1 format, CB 16 format, fp32 Dest, fidelity)
FORMS = {}
for f in LOW:
    FORMS[f"copy_{f}"] = (1, 8, 0, f, "bf16", "bf16", False, "lofi")
for f in ALL + ("fp32",):
    FORMS[f"copy_{f}_d32"] = (1, 4, 0, f, "bf16", "fp32", True, "lofi")
for f in LOW:
    FORMS[f"pack_{f}"] = (10, 8, 8, "bf16", "bf16", f, False, "lofi")
for f in ALL + ("fp32",):
    FORMS[f"pack_d32_{f}"] = (10, 4, 4, "fp32", "fp32", f, True, "lofi")
for f in LOW:
    FORMS[f"matmul_{f}_lofi"] = (2, 8, 0, "bf16", f, "bf16", False, "lofi")
for f in LOW:  # (no FP8 SrcB with a bf16 SrcA: ttsim refuses it, so it is not checked before the device)
    FORMS[f"matmul_{f}_lofi_d32"] = (2, 4, 0, "bf16", f, "fp32", True, "lofi")
FORMS["matmul_bfp4_hifi2_d32"] = (2, 4, 0, "bf16", "bfp4", "fp32", True, "hifi2")
for f in LOW:
    FORMS[f"copy_pack_{f}"] = (1, 8, 8, f, "bf16", f, False, "lofi")
# (is HiFi4's matmul short in orrery?) K tiles accumulated into
# one Dest tile (op 17: matmul_tiles(.., dst 0) over the batch's tiles), BFP8 weights
for fid in ("hifi4", "lofi"):
    for k in (1, 2, 4, 8):
        FORMS[f"mmk_{fid}_k{k}"] = (17, k, 0, "bf16", "bfp8", "bf16", False, fid)
FORMS["mmk_hifi4_k4_d32"] = (17, 4, 0, "bf16", "bfp8", "fp32", True, "hifi4")
FORMS["mmk_hifi2_k4"] = (17, 4, 0, "bf16", "bfp8", "bf16", False, "hifi2")
# (the Dest transposes of the 1M top-512, Dest values unset)
FORMS["tdest32"] = (18, 4, 0, "fp32", "fp32", "fp32", True, "hifi4")  # transpose_dest<true, false>
FORMS["tdest16f"] = (19, 8, 0, "bf16", "bf16", "bf16", False, "lofi")  # transpose_dest<false, true>
FORMS["tdest32f"] = (20, 4, 0, "fp32", "fp32", "fp32", True, "hifi4")  # transpose_dest<true, true>
for f in ("bfp8", "fp8"):
    FORMS[f"copy_pack_{f}_d32"] = (1, 4, 4, f, "bf16", f, True, "lofi")

def program(v, batches: int):
    op, tiles, npack, fa, fb, fo, fp32, fid = v
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(index, fmt, n):
        dtype, page = FMT[fmt]
        return ttnn.CBDescriptor(total_size=n * page, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page)])  # fmt: skip

    n = max(tiles, 1)
    cbs = [cb(0, fa, n), cb(1, fb, n), cb(16, fo, n)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=getattr(ttnn.MathFidelity, L.FID[fid]), fp32_dest_acc_en=fp32,
                                       dst_full_sync_en=True)  # fmt: skip
    k = ttnn.KernelDescriptor(kernel_source=KERNEL, core_ranges=core, compile_time_args=[tiles, batches, npack],
                              defines=[("LLK_OP", str(op))], runtime_args=[], config=cfg)  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_tensix_fmt_bench(mesh_device):
    mesh = mesh_device
    only = [v for v in os.environ.get("ORRERY_CALIB_LLK_ONLY", "").split(",") if v]
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"LLK batches {L.BS}, {L.R} programs a trace, {L.REPLAYS} replays, {len(FORMS)} forms", flush=True)
    # (ORRERY_CALIB_LLK_REPEAT n: the forms' list n times in one process: the same binaries on other kernel config ring slots)
    for name, v in list(FORMS.items()) * int(os.environ.get("ORRERY_CALIB_LLK_REPEAT", "1")):
        if only and not any(fnmatch.fnmatchcase(name, p) for p in only):
            continue
        try:
            t = [L.replay_s(mesh, io, program(v, b)) for b in L.BS]
            tiles = max(v[1], 1)
            us = (t[1] - t[0]) / (L.R * (L.BS[1] - L.BS[0]) * tiles) * 1e6
            rows.append({"form": name, "us_a_tile": round(us, 4), "cycles_a_tile": round(us * L.CLOCK / 1e6, 1),
                         "tiles": tiles, "replay_s": [round(x, 6) for x in t]})  # fmt: skip
            print(f"LLK {name}: {us:.4f} us a tile ({us * L.CLOCK / 1e6:.0f} cycles at 1.35 GHz; replays "
                  f"{t[0] * 1e3:.3f} / {t[1] * 1e3:.3f} ms)", flush=True)  # fmt: skip
        except Exception:
            traceback.print_exc()
            print(f"LLK {name}: did not run (printed, not raised)", flush=True)
    L.OUT.mkdir(parents=True, exist_ok=True)
    path = L.OUT / f"tensixfmt-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": L.BS, "programs": L.R, "replays": L.REPLAYS, "rows": rows}, indent=1) + "\n")
    print(f"RESULT tensixfmt: {len(rows)} forms; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
