"""The FPU's Dest accumulation on our own device (orrery's tt_dest_raw):
test_llk_cost.py's FPU forms by fidelity, so that the time a tile splits into the instructions' own rate
and the wait of an instruction on the Dest rows the one or few before it wrote.

test_llk_cost.py measured an elementwise product at HiFi4 (32 ELWMULs a tile, each 8 Dest rows accumulated 4 times two
instructions apart: 83.6 cycles a tile) and a row reduce at HiFi4 (32 MVMULs a tile, each block every 4: 50.7 cycles),
both slower than their instructions' rate (68 / 37 cycles in orrery), while a matmul (each block every 8 or more) runs at
the rate. orrery's tt_dest_raw (an FPU instruction on a Dest block starts no sooner than L cycles after the one that
wrote the block before; ELW* tt_dest_raw_elw) with 6 / 5 fits both. These forms check it at the other fidelities:
LoFi / HiFi2 / HiFi3 products (8 / 16 / 24 ELWMULs a tile), LoFi / HiFi2 reduces (8 / 16 MVMULs), an fp32 product,
a HiFi4 sum (ELWADD has no phases) and a bf16 HiFi4 matmul; the two test_llk_cost.py forms again as the references.

tests/kernels/llk_cost.cpp (unchanged) on one core of a one-chip mesh, as test_tensix_bench.py: host-timed trace
replays at two batch counts, a form's cost a tile the difference. Prints "LLK <form>: ..." lines and writes
$ORRERY_CALIB_OUT/tensixdest-<time>.json (orrery's tools/orrery_llkcost.py <capture> --forms dest --device ..).

    ORRERY_CALIB_LLK_B (8,40), ORRERY_CALIB_LLK_R (20), ORRERY_CALIB_LLK_REPLAYS (5), ORRERY_CALIB_LLK_ONLY (comma-separated form names)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_tensix_dest_bench.py -s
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

# name: (op, tiles a batch, tiles packed a batch, CB 0 format, CB 1 format, CB 16 format, fp32 Dest, fidelity)
# (orrery's tools/orrery_llkcost.py DEST_FORMS: the same names in the same order)
FORMS = {
    "fpu_mul_lofi": (3, 8, 0, "bf16", "bf16", "bf16", False, "lofi"),
    "fpu_mul_hifi2": (3, 8, 0, "bf16", "bf16", "bf16", False, "hifi2"),
    "fpu_mul_hifi3": (3, 8, 0, "bf16", "bf16", "bf16", False, "hifi3"),
    "fpu_mul_hifi4": (3, 8, 0, "bf16", "bf16", "bf16", False, "hifi4"),
    "fpu_mul_hifi4_fp32": (3, 4, 0, "fp32", "fp32", "fp32", True, "hifi4"),
    "fpu_add_hifi4": (4, 8, 0, "bf16", "bf16", "bf16", False, "hifi4"),
    "reduce_row_lofi": (14, 8, 0, "bf16", "bf16", "bf16", False, "lofi"),
    "reduce_row_hifi2": (14, 8, 0, "bf16", "bf16", "bf16", False, "hifi2"),
    "reduce_row_hifi4": (14, 8, 0, "bf16", "bf16", "bf16", False, "hifi4"),
    "matmul_bf16_hifi4": (2, 8, 0, "bf16", "bf16", "bf16", False, "hifi4"),
}


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_tensix_dest_bench(mesh_device):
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
            t = [L.replay_s(mesh, io, L.program(v, b)) for b in L.BS]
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
    path = L.OUT / f"tensixdest-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": L.BS, "programs": L.R, "replays": L.REPLAYS, "rows": rows}, indent=1) + "\n")
    print(f"RESULT tensixdest: {len(rows)} forms measured; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
