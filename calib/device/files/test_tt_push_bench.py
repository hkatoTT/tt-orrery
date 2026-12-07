"""A TRISC's pushes of Tensix instructions and the SFPU's result latencies on our own device, for orrery's Tensix
front end: tests/kernels/tt_push_bench.cpp, a compute kernel alone on one core of a one-chip mesh whose math thread
issues one fixed sequence (a form, TPB_OP) `units` times a Dest batch; host-timed trace replays at two batch counts (as
test_tensix_seq.py: the difference over the batches is the units' time, the programs' constants drop out). A form's
cost a unit is that, less form 0's (a batch with no instructions) over the units.
Forms (the kernel's list): SFPNOP runs of 8 / 16 / 32 / 40 / 64 pushed words (the push rate), 48 / 64 after 40
RISC-V nops (a burst allowance), 40 SFPLOADI / SETRWC pushed (by kind), test_llk_cost.py's exp element row pushed and
with its first 32 words from the replay buffer, and ten 32-instruction replays of SFPU chains (SFPMAD, SFPIADD, SFPMOV,
SFPEXEXP -> SFPIADD, SFP_STOCH_RND -> SFPCAST, SFPLOADI halves, SFPABS, SFPSETEXP) with their controls;
test_llk_cost.py's exp_tile as tt-llk emits it (a tile: STALLWAIT, 4 faces of 8 rows + 2 SETRWC, a reset SETRWC) with
and without its STALLWAIT and face SETRWCs, the tile's start as tt-llk has it (the SETC16 of the Dest offset), 4 tiles
t = 0 .. 3 and the tile index on its own.
Prints "TPB <form>: ..." lines and writes $ORRERY_CALIB_OUT/ttpush-<time>.json.

    ORRERY_CALIB_TPB_B (8,40), ORRERY_CALIB_TPB_U (128 units a batch), ORRERY_CALIB_LLK_R (20 programs a trace), ORRERY_CALIB_LLK_REPLAYS (5),
    ORRERY_CALIB_TPB_ONLY (comma-separated form names)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_tt_push_bench.py -s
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

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_llk_cost as L  # noqa: E402

# the kernel next to this file (run from a directory of its own, the tree untouched)
KERNEL = str(Path(__file__).resolve().parent / "kernels" / "tt_push_bench.cpp")
BS = tuple(int(v) for v in os.environ.get("ORRERY_CALIB_TPB_B", "8,40").split(","))
U = int(os.environ.get("ORRERY_CALIB_TPB_U", "128"))
# name: (TPB_OP, Tensix instructions a unit (the replayed ones included), RISC-V words pushed a unit)
FORMS = {
    "empty": (0, 0, 0),
    "nop8": (1, 8, 8),
    "nop16": (2, 16, 16),
    "nop32": (3, 32, 32),
    "nop40": (4, 40, 40),
    "nop64": (5, 64, 64),
    "nop48_idle40": (6, 48, 48),
    "nop64_idle40": (7, 64, 64),
    "loadi40": (8, 40, 40),
    "setrwc40": (9, 40, 40),
    "exp_push": (10, 40, 40),
    "exp_replay32": (11, 40, 9),
    "mad_chain": (12, 32, 1),
    "iadd_chain": (13, 32, 1),
    "iadd_ind4": (14, 32, 1),
    "mov_chain": (15, 32, 1),
    "exexp_iadd": (16, 32, 1),
    "stoch_cast": (17, 32, 1),
    "loadi_same": (18, 32, 1),
    "loadi_two": (19, 32, 1),
    "abs_chain": (20, 32, 1),
    "setexp_chain": (21, 32, 1),
    "exp_incr": (22, 40, 40),
    "exp_replay32_incr": (23, 40, 9),
    "store_incr": (24, 40, 40),
    "store_nop": (25, 40, 40),
    "nop39_incr": (26, 40, 40),
    "incr40": (27, 40, 40),
    # (with an fp32 Dest, as test_llk_cost.py's SFPU forms)
    "exp_push_f32": (10, 40, 40, True),
    "exp_incr_f32": (22, 40, 40, True),
    "exp_replay32_incr_f32": (23, 40, 9, True),
    "store_incr_f32": (24, 40, 40, True),
    "store_nop_f32": (25, 40, 40, True),
    # (test_llk_cost.py's exp_tile as tt-llk emits it, a unit one tile of 32 element rows, fp32 Dest)
    "tile_exp_f32": (28, 1291, 1291, True),
    "tile_exp_nostall_f32": (29, 1290, 1290, True),
    "tile_exp_nosetrwc_f32": (30, 1291, 1291, True),
    "tile_exp_bare_f32": (31, 1290, 1290, True),
    "stall_busy_f32": (32, 40, 40, True),
    "setrwc_busy_f32": (33, 40, 40, True),
    # (tt-llk's exp_tile start: the SETC16 of the Dest target offset before the STALLWAIT)
    "tile4_llk_f32": (34, 5164, 5164, True),
    "tile_setc16_f32": (35, 1292, 1292, True),
    "setc16_busy_f32": (36, 41, 41, True),
    # (where tile4_llk's extra cycles go: the tile index, the switch between tiles)
    "tile4_t0_f32": (37, 5164, 5164, True),
    "tile_llk1_f32": (38, 1291, 1291, True),
    "tile_llk2_f32": (39, 1291, 1291, True),
    "tile_llk3_f32": (40, 1291, 1291, True),
    "tile2_llk01_f32": (41, 2582, 2582, True),
}
# (a ring's placement against the instruction fetch's lines) ring_<r>_t<T>: 32 turns a unit of ring r (exp40:
# test_llk_cost.py's exp element row with its INCRWC; nop40 / add40: 40 SFPNOP / 40 dependent addi; nop14 / add14: 14
# of them) whose first instruction sits T bytes past a 64-byte line in L1; TPB_OP 100 + 16 r + T / 4
RINGS = (("exp40", 40, 40), ("nop40", 40, 40), ("add40", 0, 0), ("nop14", 14, 14), ("add14", 0, 0))
for _r, (_n, _ti, _pu) in enumerate(RINGS):
    for _t in range(0, 64, 4):
        FORMS[f"ring_{_n}_t{_t:02d}"] = (100 + 16 * _r + _t // 4, 32 * _ti + 1, 32 * _pu + 1, True)


REC_KERNEL = str(Path(__file__).resolve().parent / "kernels" / "tpb_rec.cpp")
REC = os.environ.get("ORRERY_CALIB_TPB_REC") == "1"  # (each program's kernel config base, kernels/tpb_rec.cpp)
REPEAT = int(os.environ.get("ORRERY_CALIB_TPB_REPEAT", "1"))  # (the forms' list this many times: other ring slots)


def program(op: int, batches: int, fp32: bool = False, rec=None):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

    def cb(index):
        dtype, page = L.FMT["bf16"]
        return ttnn.CBDescriptor(total_size=2 * page, core_ranges=core, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page)])  # fmt: skip

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32,
                                       dst_full_sync_en=True)  # fmt: skip
    k = ttnn.KernelDescriptor(kernel_source=KERNEL, core_ranges=core, compile_time_args=[U, batches],
                              defines=[("TPB_OP", str(op))], runtime_args=[], config=cfg)  # fmt: skip
    kernels = [k]
    if rec is not None:  # (rec: (the record's DRAM address, the slot))
        rts = ttnn.RuntimeArgs()
        rts[0][0] = list(rec)
        kernels.append(ttnn.KernelDescriptor(kernel_source=REC_KERNEL, core_ranges=core, compile_time_args=[],
                                             runtime_args=rts, config=ttnn.WriterConfigDescriptor()))  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb(0), cb(16)])


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_tt_push_bench(mesh_device):
    mesh = mesh_device
    only = [v for v in os.environ.get("ORRERY_CALIB_TPB_ONLY", "").split(",") if v]
    # ORRERY_CALIB_TPB_ONLY takes shell patterns too (ring_exp40_*); ORRERY_CALIB_TPB_REVERSE=1 runs the forms in the
    # reverse order (the same binaries on other ring slots: the dispatcher's kernel config ring moves with the forms
    # before)
    import fnmatch  # noqa: PLC0415

    def wanted(name):
        return not only or name == "empty" or any(fnmatch.fnmatchcase(name, v) for v in only)

    order = list(FORMS.items())
    if os.environ.get("ORRERY_CALIB_TPB_REVERSE") == "1":
        order = [order[0]] + order[1:][::-1]
    order = [order[0]] + order[1:] * REPEAT
    rec_t = None
    if REC:
        rec_t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 64]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                               ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        rec_addr = rec_t.buffer_address()
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"TPB batches {BS}, {U} units a batch, {L.R} programs a trace, {L.REPLAYS} replays, {len(FORMS)} forms",
          flush=True)  # fmt: skip
    for name, form in order:
        op, ninst, npush = form[:3]
        fp32 = len(form) > 3 and form[3]
        if not wanted(name):
            continue
        try:
            t = [L.replay_s(mesh, io, program(op, b, fp32, (rec_addr, i) if REC else None)) for i, b in enumerate(BS)]
            per_batch = (t[1] - t[0]) / (L.R * (BS[1] - BS[0])) * L.CLOCK
            row = {"form": name, "op": op, "instructions": ninst, "pushes": npush, "units": U,
                   "cycles_a_batch": round(per_batch, 1), "replay_s": [round(x, 6) for x in t]}  # fmt: skip
            if REC:
                words = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(rec_t).flatten().tolist()[:16]]
                row["rec"] = words
                print(f"TPB REC {name}: base {words[0]:#x} / {words[8]:#x}, text offsets {words[1:6]} / {words[9:14]},"
                      f" brisc pc {words[6]:#x} / {words[14]:#x}, tags {words[7]:#x} {words[15]:#x}", flush=True)  # fmt: skip
            rows.append(row)
        except Exception:
            traceback.print_exc()
            print(f"TPB {name}: did not run (printed, not raised)", flush=True)
    base = next((r["cycles_a_batch"] for r in rows if r["form"] == "empty"), 0.0)
    for r in rows:
        unit = (r["cycles_a_batch"] - base) / U
        r["cycles_a_unit"] = round(unit, 2)
        print(f"TPB {r['form']}: {r['cycles_a_batch']:.0f} cycles a batch, {unit:.2f} a unit (less the empty batch "
              f"{base:.0f}; {r['instructions']} Tensix instructions, {r['pushes']} pushed); replays "
              f"{r['replay_s'][0] * 1e3:.3f} / {r['replay_s'][1] * 1e3:.3f} ms", flush=True)  # fmt: skip
    L.OUT.mkdir(parents=True, exist_ok=True)
    path = L.OUT / f"ttpush-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": BS, "units": U, "programs": L.R, "replays": L.REPLAYS, "rows": rows},
                               indent=1) + "\n")  # fmt: skip
    print(f"RESULT ttpush: {len(rows)} forms measured; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
