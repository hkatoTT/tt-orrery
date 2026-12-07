"""The decode matmul's weight stream alone (orrery's DRAM model).
On the device one DRAM bank's 8 readers of the KDA o_proj (decode_matmul, 20 us) split into
the 4 whose NoC 0 requests enter the DRAM column close to the bank's endpoint (they end 4-5 us first) and the far 4,
and a bank's whole read takes ~6 % longer than orrery's (the channel used 86 % against 91 %). Here the stream alone
(kernels/dm_form_reader.cpp: decode_matmul_weights.cpp's loop without its compute; kernels/dm_form_ctrl.cpp: the
control kernel's NoC 1 hand-over), on the o_proj's very cores and pages, by arm:

  f_*   the whole op's 64 readers (8 banks), b3_* / b7_* one bank's 8 readers (bank 3: NoC 0 endpoint in the west
        column; bank 7: the east column), b3far / b3near: the bank's far / near 4 alone
  real  rows alternate between the NoCs from the hand-over at 8.6 us (decode matmul: x landed), 1 chunk in flight
        until then, 2 after (core (0, 0), x's sender, NoC 0 only); both: the hand-over at once; n0: NoC 0 only (2
        chunks in flight); n1: NoC 1 only
  hot   every core of a bank reads the same run of the bank's pages (its streams never far apart in the bank), own:
        each core its own run (139 KB apart: always other GDDR rows); default: the op's pages (core m of bank b at
        tile column b + 16 m, its rows 17 KB apart: the 8 cores together read a K row's 17 KB of the bank, so their
        streams drift apart in the bank as their pace differs)
  x1 / x3  1 / 3 chunks in flight (the op: 2)
  the op's x itself instead of a fixed hand-over (kernels/dm_form_ctrl.cpp xmc):
  xmc   core (0, 0) reads x (bf16, one tile row of 64 tiles, from DRAM) on NoC 1, 8 tiles a chunk, up to 4 chunks
        ahead, and multicasts each chunk (16 KB, linked) and then its 4-byte semaphore to the whole grid, as
        decode_matmul_ctrl.cpp's x sender; each reader's control kernel hands NoC 1 over once all of x has landed
  xmcl  the same multicasts with x already in the sender's L1 (no reads of x)
  xmcn0 the multicasts with the readers on NoC 0 only (no hand-over: f_n0's stream under x's multicasts)
  real71  the fixed hand-over at 7.1 us (9,570 cycles: the X zone of the o_proj alone on the device)
  cb    xmc with the op's weight CB and its consumer (kernels/dm_form_cons.cpp = decode_matmul_compute.cpp's
        loop): the CB holds ahead + 1 chunk slots, the reader reserves room before each chunk and pushes it once
        landed, the compute waits for x's chunks and each weight chunk; cbd2 without the matmuls (the op's d2), cbmm
        with them (HiFi4, fp32 Dest): the op alone but for its output writes

The weights: a bfp8 tile tensor [64 x 32, 128 x 32 .. ] interleaved in DRAM (tile (k, n) at page k 128 + n, as the
op's DRAM-aligned weights), a row = 2 adjacent pages of a bank (2,176 B), a chunk 4 rows, 64 rows a core (139 KB).
Each arm runs REPS times (its own record slots). Records (32 words, kernels/dm_form_reader.cpp) in an L1 tensor's shard
of every core; every chip's records to DM_FORM_JSON (gzip).

    DM_FORM_JSON   the records (gzip JSON: orrery's tools/orrery_dmform.py --device)
    DM_FORM_ARMS   the arms (default all)
    DM_FORM_REPS   runs of each arm (default 3)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest test_dm_form_bench.py -s
"""

from __future__ import annotations

import gzip
import json
import os
import statistics
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
READER = os.path.join(HERE, "kernels", "dm_form_reader.cpp")
CTRL = os.path.join(HERE, "kernels", "dm_form_ctrl.cpp")
CONS = os.path.join(HERE, "kernels", "dm_form_cons.cpp")  # (the cb arms' consumer)
KT, NT = 128, 128  # (the weights' tiles: [KT, NT]; the op's K is 64 tiles, the rest room for the "own" runs)
TILE = 1088  # (bfp8)
ROWS, CR, SBW = 64, 4, 2  # (a core's rows, a chunk's rows, a row's tiles)
WORDS, MAGIC, M32, CLK_MHZ = 32, 0xD6F0, 0xFFFFFFFF, 1350.0
NEVER = 0xFFFFFFFF
HAND = 11610  # (8.6 us at 1.35 GHz: the o_proj's x landed, its X zone's end in a decode step on the device)
HAND71 = 9570  # (7.1 us, the X zone of the o_proj alone on the device, the cores' median)
XT, XCH, XCHUNKS = 2048, 8, 8  # (x's bf16 tiles, a multicast's tiles, the chunks: the o_proj's kc 64 / x_chunk 8)
# the KDA o_proj's readers (decode_matmul, as in a captured 32-chip decode step): bank b's 8 cores, m = 0 .. 7 (tile
# column b + 16 m), logical (x, y); bank 0's m = 0 is x's sender (NoC 0 only)
CORES = {
    0: [(0, 0), (3, 1), (6, 2), (9, 3), (0, 5), (3, 6), (6, 7), (9, 8)],
    1: [(1, 0), (4, 1), (7, 2), (10, 3), (1, 5), (4, 6), (7, 7), (10, 8)],
    2: [(3, 0), (6, 1), (9, 2), (0, 4), (3, 5), (6, 6), (9, 7), (0, 9)],
    3: [(5, 0), (8, 1), (11, 2), (2, 4), (5, 5), (8, 6), (11, 7), (2, 9)],
    4: [(7, 0), (10, 1), (1, 3), (4, 4), (7, 5), (10, 6), (1, 8), (4, 9)],
    5: [(9, 0), (0, 2), (3, 3), (6, 4), (9, 5), (0, 7), (3, 8), (6, 9)],
    6: [(11, 0), (2, 2), (5, 3), (8, 4), (11, 5), (2, 7), (5, 8), (8, 9)],
    7: [(1, 1), (4, 2), (7, 3), (10, 4), (1, 6), (4, 7), (7, 8), (10, 9)],
}
# bank 3's near / far halves on the device (NoC 0 hops down the west DRAM column to the endpoint: rows 2, 3, 4, 11 /
# rows 6 .. 9), as m indices
NEAR3, FAR3 = (0, 1, 2, 7), (3, 4, 5, 6)


def _arms() -> dict:
    """arm -> (banks, m subset or None, addresses, reader mode, ahead, ahead0, ctrl delay[, gate[, xmc[, cb]]])"""
    a = {}
    allb = tuple(range(8))
    a["f_real"] = (allb, None, "op", 2, 2, 1, HAND)
    a["f_both"] = (allb, None, "op", 2, 2, 0, 0)
    a["f_n0"] = (allb, None, "op", 1, 2, 0, NEVER)
    a["f_hot"] = (allb, None, "hot", 2, 2, 0, 0)
    a["f_own"] = (allb, None, "own", 2, 2, 0, 0)
    a["b3_real"] = ((3,), None, "op", 2, 2, 1, HAND)
    a["b3_both"] = ((3,), None, "op", 2, 2, 0, 0)
    a["b3_n0"] = ((3,), None, "op", 1, 2, 0, NEVER)
    a["b3_n1"] = ((3,), None, "op", 3, 2, 0, 0)
    a["b3_hot"] = ((3,), None, "hot", 2, 2, 0, 0)
    a["b3_own"] = ((3,), None, "own", 2, 2, 0, 0)
    a["b3_n0hot"] = ((3,), None, "hot", 1, 2, 0, NEVER)
    a["b3_n0own"] = ((3,), None, "own", 1, 2, 0, NEVER)
    a["b3far"] = ((3,), FAR3, "op", 2, 2, 0, 0)
    a["b3near"] = ((3,), NEAR3, "op", 2, 2, 0, 0)
    a["b3far_n0"] = ((3,), FAR3, "op", 1, 2, 0, NEVER)
    a["b3_x1"] = ((3,), None, "op", 2, 1, 0, 0)
    a["b3_x3"] = ((3,), None, "op", 2, 3, 0, 0)
    a["b7_both"] = ((7,), None, "op", 2, 2, 0, 0)
    a["b7_n0"] = ((7,), None, "op", 1, 2, 0, NEVER)
    # the op's weight CB (3 chunk slots) gates the stream until x has landed (8.6 us): at most 3 chunks issued
    # before the hand-over, then the cores restart together (the real op's start; f_real / b3_real read on meanwhile)
    a["f_gate"] = (allb, None, "op", 2, 2, 1, HAND, 3)
    a["b3_gate"] = ((3,), None, "op", 2, 2, 1, HAND, 3)
    a["f_gate0"] = (allb, None, "op", 2, 2, 0, HAND, 3)
    a["f_gateh"] = (allb, None, "op", 2, 2, 1, 2 * HAND, 3)
    # the hand-over from x's own multicast (xmc 1: x from DRAM, 2: from the sender's L1) and its controls
    a["f_real71"] = (allb, None, "op", 2, 2, 1, HAND71, 0, 0)
    a["f_xmc"] = (allb, None, "op", 2, 2, 1, 0, 0, 1)
    a["f_xmcl"] = (allb, None, "op", 2, 2, 1, 0, 0, 2)
    a["f_xmcn0"] = (allb, None, "op", 1, 2, 0, NEVER, 0, 1)
    a["b3_real71"] = ((3,), None, "op", 2, 2, 1, HAND71, 0, 0)
    a["b3_xmc"] = ((3,), None, "op", 2, 2, 1, 0, 0, 1)
    # + the weight CB's flow control and its consumer (1: no matmuls, 2: the matmuls)
    a["f_cbd2"] = (allb, None, "op", 2, 2, 1, 0, 0, 1, 1)
    a["f_cbmm"] = (allb, None, "op", 2, 2, 1, 0, 0, 1, 2)
    a["b3_cbmm"] = ((3,), None, "op", 2, 2, 1, 0, 0, 1, 2)
    a["f_cbmmn0"] = (allb, None, "op", 1, 2, 0, NEVER, 0, 1, 2)
    return a


ARMS = _arms()


def pages(addr: str, b: int, m: int) -> tuple[int, int]:
    """(page0, rstride) of bank b's reader m: "op" the o_proj's (tile column b + 16 m, K row k at page k NT + n); "hot"
    every reader the bank's run from its first page (rows 2 pages on: adjacent in the bank); "own" reader m its own run
    of 64 rows (1,024 pages on)"""
    if addr == "op":
        return b + 16 * m, NT
    if addr == "hot":
        return b, 8 * SBW
    assert addr == "own"
    return b + m * ROWS * 8 * SBW, 8 * SBW


def program(w, rec: int, arm: str, slot: int, grid, xt=None, mc=None):
    banks, sub, addr, mode, ahead, ahead0, delay = ARMS[arm][:7]
    gate = ARMS[arm][7] if len(ARMS[arm]) > 7 else 0
    xmc = ARMS[arm][8] if len(ARMS[arm]) > 8 else 0
    cbm = ARMS[arm][9] if len(ARMS[arm]) > 9 else 0
    cs = ttnn.RuntimeArgs()  # (the consumer's args)
    gx, gy = grid
    acc = ttnn.TensorAccessorArgs(w).get_compile_time_args()
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rd, ct = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ctl = {}  # (the control kernel's args: delay, xmc; the x part added below)
    on = {}
    for b in banks:
        for m, xy in enumerate(CORES[b]):
            if sub is None or m in sub:
                on[xy] = (b, m)
    for y in range(gy):
        for x in range(gx):
            if (x, y) not in on:
                rd[x][y] = [w.buffer_address(), 0, 0, 0, CR, SBW, 1, 0, 0, rec, slot, x, y, 0, 0]
                cs[x][y] = [0, 0, 0, 0]
                ctl[(x, y)] = [NEVER, xmc if xmc and (x, y) == (0, 0) else (4 if xmc else 0)]
                continue
            b, m = on[(x, y)]
            p0, rs = pages(addr, b, m)
            last = p0 + (ROWS - 1) * rs + 8 * (SBW - 1)
            assert last < KT * NT, (arm, x, y, last)
            md, dl = mode, delay
            if (x, y) == (0, 0) and (arm.endswith("_real") or "gate" in arm or "real71" in arm or xmc):  # (x's sender)
                md, dl = 1, NEVER
            rd[x][y] = [w.buffer_address(), p0, rs, ROWS, CR, SBW, ahead, ahead0, md, rec, slot, x, y,
                        gate if md == 2 else 0, 1 if cbm else 0]
            cs[x][y] = [SBW, ROWS, CR, SBW]
            # (sender / reader / idle receiver; with the consumer every reader takes x in: its CB)
            role = xmc if (x, y) == (0, 0) else (3 if md == 2 or cbm else 4)
            ctl[(x, y)] = [NEVER if md == 1 else dl, role if xmc else 0]
    xpart = [xt.buffer_address(), XCHUNKS, XCH] + list(mc) + [rec, slot, 1 if cbm else 0] if xmc else [0] * 11
    for (x, y), v in ctl.items():
        ct[x][y] = v + xpart
    # (the CB arms: exactly the op's ahead + 1 chunk slots, the reader's flow control depends on it)
    ring = ((ahead if cbm else max(a[4] for a in ARMS.values())) + 1) * CR * SBW * TILE
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (0, 1, 2)]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=READER, core_ranges=crs, compile_time_args=[0, 1, 0, slot] + acc, runtime_args=rd,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=CTRL, core_ranges=crs, compile_time_args=[0, 1, 2, 1, 2], runtime_args=ct,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        ),
    ]  # fmt: skip
    if cbm:  # the op's compute: HiFi4, fp32 Dest, full sync (decode_matmul_program_factory.cpp)
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=CONS, core_ranges=crs, compile_time_args=[1 if cbm == 1 else 0, 1, 0, 3], runtime_args=cs,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                                                dst_full_sync_en=True),
        ))  # fmt: skip
    cbs = [ttnn.CBDescriptor(
        total_size=ring, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat8_b, page_size=TILE)],
    ), ttnn.CBDescriptor(  # (x's area, the same address on every core)
        total_size=XCHUNKS * XCH * XT, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=XT)],
    ), ttnn.CBDescriptor(  # (the sender's semaphore words, 64 B a chunk)
        total_size=64 * XCHUNKS, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.float32, page_size=64 * XCHUNKS)],
    ), ttnn.CBDescriptor(  # (the consumer's output, 2 tiles of room)
        total_size=SBW * XT, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=3, data_format=ttnn.bfloat16, page_size=XT)],
    )]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dm_form_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    assert gx >= 12 and gy >= 10, (gx, gy)
    assert mesh.dram_grid_size().x == 8
    arms = os.environ.get("DM_FORM_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    reps = int(os.environ.get("DM_FORM_REPS", "3"))
    nrec = len(ARMS) * reps
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    spec = ttnn.ShardSpec(crs, [nrec, WORDS], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * nrec, WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, KT * 32, NT * 32]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    # x: bf16, one tile row of 64 tiles in DRAM (pages over the 8 banks); the multicast rectangle in NoC 1's
    # corner order (the whole grid, the sender (0, 0) in it, not counted)
    xt = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, XCHUNKS * XCH * 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                        mesh, ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    v = lambda x, y: mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
    mc = (v(gx - 1, gy - 1).x, v(gx - 1, gy - 1).y, v(0, 0).x, v(0, 0).y, gx * gy - 1)
    print(f"DM_FORM order {','.join(arms)} x {reps}; grid {gx}x{gy}, {mesh.get_num_devices()} chips; records at L1 "
          f"{rec:#x}, weights at {w.buffer_address():#x}", flush=True)  # fmt: skip
    for arm in arms:
        for r in range(reps):
            slot = list(ARMS).index(arm) * reps + r
            ttnn.generic_op([w, res, xt], program(w, rec, arm, slot, (gx, gy), xt, mc))
            ttnn.synchronize_device(mesh)
    chips = [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, nrec, WORDS) for c in ttnn.get_device_tensors(res)]
    try:
        ids = [int(i) for i in mesh.get_device_ids()]
    except Exception:  # noqa: BLE001
        ids = []
    path = os.environ.get("DM_FORM_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump({"arms": arms, "all_arms": list(ARMS), "reps": reps, "grid": [gx, gy], "clk_mhz": CLK_MHZ,
                       "spec": {a: [list(ARMS[a][0]), ARMS[a][1]] + list(ARMS[a][2:]) for a in ARMS},
                       "weights_addr": w.buffer_address(), "device_ids": ids, "recs": torch.stack(chips).tolist()}, f)  # fmt: skip
    bad = 0
    for arm in arms:
        spans = []
        for recs in chips:
            for r in range(reps):
                slot = list(ARMS).index(arm) * reps + r
                rs = [recs[i][slot].tolist() for i in range(gx * gy)]
                rs = [v for v in rs if v[0] == ((MAGIC << 16) | slot)]
                if not rs:
                    bad += 1
                    continue
                t0 = min(v[4] for v in rs)
                spans.append(max((v[5] - t0) & M32 for v in rs) / CLK_MHZ)
        med = statistics.median(spans) if spans else float("nan")
        print(f"DM_FORM {arm:9s}: span {med:8.2f} us (median over chips and runs)", flush=True)
    print(f"RESULT dm_form: {len(arms)} arms x {reps} on {len(chips)} chips; record sets missing {bad}", flush=True)
    ttnn.deallocate(w)
    ttnn.deallocate(xt)
    ttnn.deallocate(res)
