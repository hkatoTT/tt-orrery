"""The Tensix instructions' own costs on our own device, for orrery's Tensix back end:
tests/kernels/tensix_seq.cpp, a compute kernel alone on one core of a one-chip mesh whose math thread issues one
fixed sequence (a form, TSQ_OP) `units` times a Dest batch; host-timed trace replays at two batch counts (as
test_llk_cost.py: the difference over the batches is the units' time, the programs' constants drop out).  A form's
cost a unit is that, less form 0's (a batch with no instructions) over the units.  Forms (the kernel's list): SFPU
NOP / MAD chains at distance 1, 2 and 4 / loads / stores / load then use / store then load of the same and of another
Dest row, ZEROACC, ZEROACC + STALLWAIT + SFPLOAD, SETRWC (the kernel's form 12, SETDVALID ..., is not run).
Prints "TSQ <form>: ..." lines and writes $ORRERY_CALIB_OUT/tensixseq-<time>.json.

    ORRERY_CALIB_TSQ_B (8,40), ORRERY_CALIB_TSQ_U (128 units a batch), ORRERY_CALIB_LLK_R (20 programs a trace), ORRERY_CALIB_LLK_REPLAYS (5),
    ORRERY_CALIB_TSQ_ONLY (comma-separated form names)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_tensix_seq.py -s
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

KERNEL = "tests/orrery_calib/kernels/tensix_seq.cpp"
BS = tuple(int(v) for v in os.environ.get("ORRERY_CALIB_TSQ_B", "8,40").split(","))
U = int(os.environ.get("ORRERY_CALIB_TSQ_U", "128"))
# name: (TSQ_OP, instructions a unit)
FORMS = {
    "empty": (0, 0),
    "sfpnop": (1, 8),
    "sfpmad_dep1": (2, 8),
    "sfpmad_ind4": (3, 8),
    "sfpmad_dep2": (4, 8),
    "sfpload": (5, 8),
    "sfpstore": (6, 8),
    "sfpload_use": (7, 8),
    "sfpstore_load_same": (8, 8),
    "sfpstore_load_other": (9, 8),
    "zeroacc": (10, 8),
    "zeroacc_stall_sfpload": (11, 12),
    # (form 12, SETDVALID + MOVD2B + MOVB2D + CLEARDVALID, is left out: tt-llk's own audit calls a raw SETDVALID on
    # Blackhole ISA-unsupported, so MOVB2D might wait for a SrcB that never turns valid)
    "setrwc": (13, 8),
}


def program(op: int, batches: int):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(index):
        dtype, page = L.FMT["bf16"]
        return ttnn.CBDescriptor(total_size=2 * page, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page)])  # fmt: skip

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                       dst_full_sync_en=True)  # fmt: skip
    k = ttnn.KernelDescriptor(kernel_source=KERNEL, core_ranges=core, compile_time_args=[U, batches],
                              defines=[("TSQ_OP", str(op))], runtime_args=[], config=cfg)  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb(0), cb(16)])


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_tensix_seq(mesh_device):
    mesh = mesh_device
    only = [v for v in os.environ.get("ORRERY_CALIB_TSQ_ONLY", "").split(",") if v]
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"TSQ batches {BS}, {U} units a batch, {L.R} programs a trace, {L.REPLAYS} replays, {len(FORMS)} forms",
          flush=True)  # fmt: skip
    for name, (op, ninst) in FORMS.items():
        if only and name not in only and name != "empty":
            continue
        try:
            t = [L.replay_s(mesh, io, program(op, b)) for b in BS]
            per_batch = (t[1] - t[0]) / (L.R * (BS[1] - BS[0])) * L.CLOCK
            rows.append({"form": name, "op": op, "instructions": ninst, "units": U,
                         "cycles_a_batch": round(per_batch, 1), "replay_s": [round(x, 6) for x in t]})  # fmt: skip
        except Exception:
            traceback.print_exc()
            print(f"TSQ {name}: did not run (printed, not raised)", flush=True)
    base = next((r["cycles_a_batch"] for r in rows if r["form"] == "empty"), 0.0)
    for r in rows:
        unit = (r["cycles_a_batch"] - base) / U
        r["cycles_a_unit"] = round(unit, 2)
        r["cycles_an_instruction"] = round(unit / r["instructions"], 3) if r["instructions"] else None
        print(f"TSQ {r['form']}: {r['cycles_a_batch']:.0f} cycles a batch, {unit:.2f} a unit (less the empty batch "
              f"{base:.0f}), {r['cycles_an_instruction']} an instruction at 1.35 GHz; replays "
              f"{r['replay_s'][0] * 1e3:.3f} / {r['replay_s'][1] * 1e3:.3f} ms", flush=True)  # fmt: skip
    L.OUT.mkdir(parents=True, exist_ok=True)
    path = L.OUT / f"tensixseq-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": BS, "units": U, "programs": L.R, "replays": L.REPLAYS, "rows": rows},
                               indent=1) + "\n")  # fmt: skip
    print(f"RESULT tensixseq: {len(rows)} forms measured; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
