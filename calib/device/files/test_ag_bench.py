"""The all-gather alone on the 8 x 4 mesh: ttnn's all_gather with the two program forms of a GLM-5.3-Flash decode step
and their neighbours, so that orrery's fabric (eth_latency and the rest) can be checked on the ops it covers in the
step: the multicast form (multicast_reader + multicast_writer: the step's 7 a step, 16.4 us on the device) and the
unicast form through the fabric mux (tt_fabric_mux + unicast_reader + unicast_writer: 2 a step, 42 us).
    ORRERY_CALIB_AG_CASES  comma list of names (below); ORRERY_CALIB_AG_REPS (traced calls a case, 8)
Cases (bf16 TILE, DRAM interleaved, a chip's input [1, 1, H, W]; ttnn picks the factory by its per-link bytes):
    mc4    [32, 1024] dim 3 over the row's 4 chips (TP)      the step's multicast form (head / MTP quarter gathers)
    mc4s   [32, 256]  dim 3 over 4                           a small multicast (8 tiles)
    mc8    [32, 1024] dim 2 over the column's 8 chips        a multicast over the 8-chip ring
    uc8    [32, 4096] dim 2 over 8                           the step's unicast + mux form (128 tiles a chip)
    uc8b   [64, 4096] dim 2 over 8                           twice the bytes
    uc4    [64, 4096] dim 3 over 4                           unicast over the row (1 MB a link)
    ORRERY_CALIB_AG_MEM    comma list of memory arms: two letters, the input's and the output's buffer: d = DRAM
                    interleaved, l = L1 interleaved (dd = the cases' form above; default "dd")
                    a case runs as NAME.MEM (e.g. uc8.dl)
Prints the host's time a call; the device profile (kernel spans) and orrery's capture of the same run are the
measurement. Run (a device test): ORRERY_DEVICE_TEST=1 pytest ... -s
"""

from __future__ import annotations

import os
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import (  # noqa: E402
    COLS,
    DEVICE_PARAMS_TRACE,
    MESH_SHAPE,
    ROW_AXIS,
    ROWS,
    TP_AXIS,
    put,
)

CASES = {
    "mc4": (32, 1024, 3, TP_AXIS),
    "mc4s": (32, 256, 3, TP_AXIS),
    "mc8": (32, 1024, 2, ROW_AXIS),
    "uc8": (32, 4096, 2, ROW_AXIS),
    "uc8b": (64, 4096, 2, ROW_AXIS),
    "uc4": (64, 4096, 3, TP_AXIS),
}
NAMES = [v for v in os.environ.get("ORRERY_CALIB_AG_CASES", ",".join(CASES)).split(",") if v]
MEMS = [v for v in os.environ.get("ORRERY_CALIB_AG_MEM", "dd").split(",") if v]
REPS = int(os.environ.get("ORRERY_CALIB_AG_REPS", "8"))


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_ag_bench(mesh_device):
    mesh = mesh_device
    print(f"\nag bench: {REPS} traced calls a case, cases {NAMES}, memory arms {MEMS}", flush=True)
    for name in NAMES:
        for mem in MEMS:
            h, w, dim, axis = CASES[name]
            mc_in = ttnn.L1_MEMORY_CONFIG if mem[0] == "l" else ttnn.DRAM_MEMORY_CONFIG
            mc_out = ttnn.L1_MEMORY_CONFIG if mem[1] == "l" else ttnn.DRAM_MEMORY_CONFIG
            x = put(mesh, torch.zeros(ROWS, COLS, h, w), dims=(0, 1))
            if mem[0] == "l":
                x2 = ttnn.to_memory_config(x, mc_in)
                ttnn.deallocate(x)
                x = x2
            y = ttnn.all_gather(x, dim=dim, cluster_axis=axis, memory_config=mc_out)  # (compiled, the output allocated)
            ttnn.synchronize_device(mesh)
            ttnn.deallocate(y)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                outs = [ttnn.all_gather(x, dim=dim, cluster_axis=axis, memory_config=mc_out) for _ in range(REPS)]
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            dt = time.perf_counter() - t0
            print(f"AG {name}.{mem}: [{h}, {w}] dim {dim} axis {axis}, out {list(outs[0].shape)} "
                  f"{outs[0].memory_config().buffer_type}: "
                  f"{dt / REPS * 1e6:.1f} us a call (host, {REPS} a trace)", flush=True)  # fmt: skip
            ttnn.release_trace(mesh, trace)
            for o in outs:
                ttnn.deallocate(o)
            ttnn.deallocate(x)
            if hasattr(ttnn, "ReadDeviceProfiler"):
                ttnn.ReadDeviceProfiler(mesh)
    print("AG done", flush=True)
