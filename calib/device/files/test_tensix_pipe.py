"""The Tensix threads working together on our own device, for orrery's Tensix model: with each
instruction's cost set from test_tensix_bench.py / test_tensix_seq.py (one operation at a time), orrery makes the experts
op's Tensix stages 6-14 % too fast, so what is missing shows only when the unpack, math and pack threads hand Dest over to
each other, or when the packer shares L1 with NoC traffic. Forms (tests/kernels/tensix_pipe.cpp, one core of a
one-chip mesh, host-timed trace replays at two batch counts, as tests/test_llk_cost.py):
  cp_half_n{1,2,4,8}   copy bf16 tiles to Dest and pack them, n tiles a Dest hand-over, Dest in halves (the ops' usual
                       sync: the packer drains one half while the math fills the other)
  cp_full_n{1,2,4,8}   the same with the full Dest a batch (test_llk_cost.py's copy_pack_bf16 and _n1 are n 8 and 1)
  u2d_pack_p2          2 pairs of fp32 tiles unpacked straight into a fp32 Dest (UnpackToDestFp32), the first of each
                       pair packed: the experts op's h stage without its SFPU
  u2d_add_pack_p2      the same with the SFPU's add of each pair before the pack (GU-H in small)
  src_add_pack_p2      the add with the tiles through SrcA (no unpack-to-dest), for comparison
  pack_alone           the pack alone, 8 bf16 tiles a batch, the writer core idle (its kernel writes nothing)
  pack_w{8,16}k_{self,other}   the same with a writer core (tests/kernels/tensix_pipe_writer.cpp, logical (1, 0),
                       NoC 0) putting 8 / 16 KB a batch (2 KB writes) into this core's L1 (self) or into logical
                       (2, 0)'s (other): the packer's L1 writes against the NoC's
  guh_t{4,8}, guh_t8_sum   the experts op's h stage as it is (gu_compute.cpp's sum_h): T pairs of fp32 partials
                       unpacked straight into Dest and added in fp32 by the SFPU, then (not in _sum) the SwiGLU with the
                       limit, the routing column broadcast and the bf16 rounding, one bf16 tile packed; an item a Dest
                       hand-over, 2 items a batch (whole Dest, HiFi4, as the op's packed units); the cycles a tile are
                       an item's
Prints "PIPE <form>: ..." lines and writes $ORRERY_CALIB_OUT/tensixpipe-<time>.json (the cycles a tile: the two
batch counts' difference over the tiles, as test_llk_cost).

    ORRERY_CALIB_LLK_B (8,40), ORRERY_CALIB_LLK_R (20), ORRERY_CALIB_LLK_REPLAYS (5), ORRERY_CALIB_PIPE_ONLY (comma-separated form names)
Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_tensix_pipe.py -s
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

KERNEL = "tests/orrery_calib/kernels/tensix_pipe.cpp"
WRITER = "tests/orrery_calib/kernels/tensix_pipe_writer.cpp"
WRITE_BYTES = 2048

# name: (op, tiles a batch (pairs for op 2), format, fp32 Dest, full Dest sync, unpack-to-dest, SFPU add,
#        writer KB a batch (0: no writer kernel; -1: the writer's kernel writing nothing), writer target ("self"/"other"))
FORMS = {
    **{f"cp_half_n{n}": (1, n, "bf16", False, False, False, False, 0, "") for n in (1, 2, 4, 8)},
    **{f"cp_full_n{n}": (1, n, "bf16", False, True, False, False, 0, "") for n in (1, 2, 4, 8)},
    "u2d_pack_p2": (2, 2, "fp32", True, True, True, False, 0, ""),
    "u2d_add_pack_p2": (2, 2, "fp32", True, True, True, True, 0, ""),
    "src_add_pack_p2": (2, 2, "fp32", True, True, False, True, 0, ""),
    "pack_alone": (3, 8, "bf16", False, True, False, False, -1, "other"),
    "pack_w8k_self": (3, 8, "bf16", False, True, False, False, 8, "self"),
    "pack_w8k_other": (3, 8, "bf16", False, True, False, False, 8, "other"),
    "pack_w16k_self": (3, 8, "bf16", False, True, False, False, 16, "self"),
    "pack_w16k_other": (3, 8, "bf16", False, True, False, False, 16, "other"),
    "guh_t4": (4, 2, "fp32", True, True, True, False, 0, ""),
    "guh_t8": (4, 2, "fp32", True, True, True, False, 0, ""),
    "guh_t8_sum": (4, 2, "fp32", True, True, True, False, 0, ""),
}
GUH = {"guh_t4": (4, 1), "guh_t8": (8, 1), "guh_t8_sum": (8, 0)}  # name: (T, the SwiGLU tail)


def program(mesh, name, v, batches: int):
    op, tiles, fmt, fp32, full, u2d, sfpu, wkb, target = v
    c0 = ttnn.CoreCoord(0, 0)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
    row = ttnn.CoreRangeSet([ttnn.CoreRange(c0, ttnn.CoreCoord(2, 0))])
    dtype, page = L.FMT[fmt]
    n_in = 2 * tiles if op == 2 else tiles

    def cb(index, n, where=core, size=None):
        return ttnn.CBDescriptor(total_size=size or n * page, core_ranges=where, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=getattr(ttnn, dtype), page_size=page)])  # fmt: skip

    defines = [("PIPE_OP", str(op)), ("PIPE_SFPU", "1" if sfpu else "0")]
    fid = ttnn.MathFidelity.LoFi
    if op == 4:  # (CB 0 the fp32 pairs, CB 1 the bf16 routing column, CB 16 the bf16 h)
        T, tail = GUH[name]
        n_in = 2 * T
        bf = L.FMT["bf16"]

        def cb16(index, n):
            return ttnn.CBDescriptor(total_size=n * bf[1], core_ranges=core, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=bf[1])])  # fmt: skip

        cbs = [cb(0, n_in), cb16(1, 1), cb16(16, tiles)]
        defines += [("PIPE_T", str(T)), ("PIPE_TAIL", str(tail))]
        fid = ttnn.MathFidelity.HiFi4
    else:
        cbs = [cb(0, n_in), cb(16, tiles)]
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=fp32,
                                       dst_full_sync_en=full)  # fmt: skip
    if u2d:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    kernels = [ttnn.KernelDescriptor(kernel_source=KERNEL, core_ranges=core, compile_time_args=[tiles, batches],
                                     defines=defines, runtime_args=[], config=cfg)]  # fmt: skip
    if wkb:
        writes = max(wkb, 0) * 1024 // WRITE_BYTES
        tgt = mesh.worker_core_from_logical_core(c0 if target == "self" else ttnn.CoreCoord(2, 0))
        w = ttnn.CoreCoord(1, 0)
        rt = ttnn.RuntimeArgs()
        rt[w.x][w.y] = [tgt.x, tgt.y]
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=WRITER, core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(w, w)]),
            # (the key: a program per form and batch count; generic_op's cache does not see the runtime args)
            compile_time_args=[batches, writes, WRITE_BYTES, 1 if target == "self" else 2],
            runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        ))  # fmt: skip
        cbs.append(cb(25, 0, row, size=16 * 1024))  # (the writer's landing area: the same address on all three cores)
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [L.PARAMS], indirect=True)
def test_tensix_pipe(mesh_device):
    mesh = mesh_device
    only = [v for v in os.environ.get("ORRERY_CALIB_PIPE_ONLY", "").split(",") if v]
    io = [ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG) for _ in range(2)]  # fmt: skip
    rows = []
    print(f"PIPE batches {L.BS}, {L.R} programs a trace, {L.REPLAYS} replays, {len(FORMS)} forms", flush=True)
    for name, v in FORMS.items():
        if only and name not in only:
            continue
        try:
            t = [L.replay_s(mesh, io, program(mesh, name, v, b)) for b in L.BS]
            tiles = v[1]
            us = (t[1] - t[0]) / (L.R * (L.BS[1] - L.BS[0]) * tiles) * 1e6
            rows.append({"form": name, "us_a_tile": round(us, 4), "cycles_a_tile": round(us * L.CLOCK / 1e6, 1),
                         "tiles": tiles, "replay_s": [round(x, 6) for x in t], "variant": list(v)})
            print(f"PIPE {name}: {us:.4f} us a tile ({us * L.CLOCK / 1e6:.0f} cycles at 1.35 GHz; replays "
                  f"{t[0] * 1e3:.3f} / {t[1] * 1e3:.3f} ms)", flush=True)  # fmt: skip
        except Exception:
            traceback.print_exc()
            print(f"PIPE {name}: did not run (printed, not raised)", flush=True)
    L.OUT.mkdir(parents=True, exist_ok=True)
    path = L.OUT / f"tensixpipe-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    path.write_text(json.dumps({"batches": L.BS, "programs": L.R, "replays": L.REPLAYS, "rows": rows}, indent=1) + "\n")
    print(f"RESULT tensixpipe: {len(rows)} forms measured; wrote {path}", flush=True)
    for t in io:
        ttnn.deallocate(t)
