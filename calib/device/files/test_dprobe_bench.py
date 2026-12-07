"""One core's lone DRAM reads under a flood of other cores' DRAM reads: how long a request waits at a DRAM bank's
endpoint behind the requests already queued there. mHC's decode write-read op has one mix core read 2 x 4 KB of comb /
post at 0.6 us while 32 slice cores flood every bank with their fn reads: on the device that read lands at 1.7 us; a
model where the request waits behind every flood request that reached the bank first puts it at 3.6 - 4.1 us. The two
service orders this tells apart: first come first served at the endpoint (the probe's wait grows with the flood's
requests in flight, F x D) or the sources' turns (it grows with the number of flooding cores F, not with each one's
depth D); and where the probe sits on the flood's way (upstream of the flood in its grid row, downstream, or in a row
without flood).

Probe: one core, NCRISC NoC 0, kernels/dram_probe_bench.cpp's reader (dram_wq_bench.cpp + a start delay): reads of
2 pages of a DRAM tensor (2,176 B), one at a time, the next 9 pages on (every bank in turn).
Steady arms `F<n>D<d>:P`: F cores flood with D requests of 2 pages in flight each (D transaction ids), the next 9
pages on, FLOOD_COUNT requests (outlasting the probe's PROBE_COUNT reads); the probe's mean read.
Burst arms `F<n>B<b>:P@<t>` (mHC's start: every slice core issues its 16 fn reads at once): each flood core issues b
reads of 2 pages at once (min(b, 8) transaction ids, b / 8 requests each), then waits for them; the probe issues ONE read t cycles after its start;
the probe's read time and each flood core's burst time. REPS_B runs each (one sample a chip a run).
Places (logical): flood F32 = x 1-8, rows 0-3 (mHC's 32 slice cores); F8 = x 1-8, row 0; F64 = x 1-8, rows 0-7;
W80 = mHC's 80 write cores (rows 4-9 and x 10-11 of rows 0-3); M = F32 bursting b + W80 4 reads each (mHC's start).
Probe Pm = (0, 0) (mHC's mix core: west of the flood in its row), Pe = (9, 0) (east of it), Pw = (0, 6) (a row with no
flood), Pr = (0, 4) (just below the flood rows).

Each arm is one program run REPS times; every core times itself on the wall clock and writes a 16-word record into an
L1 shard (no profiler, no NoC): the probe's (t1 - t0) / count = its mean read, a flood core's bytes / (t1 - t0) its
rate and its t1 (the flood must outlast the probe: the count of flood cores done before the probe is printed).

    DP_ARMS "-:Pm,F32D1:Pm,F32D2:Pm,F32D4:Pm,F32D8:Pm,F8D4:Pm,F64D4:Pm,F32D4:Pe,F32D4:Pw,F32D4:Pr"   DP_REPS 2

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dprobe_bench.py -s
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

K, N = 16384, 7168  # the DRAM source (bfloat8_b tiles, 1,088-B pages; as test_intake_bench.py)
PAGE = 1088
SPAN = 896  # pages between two flood cores' first requests
NREC = 48
M32 = 0xFFFFFFFF
MAGIC = 0xD3A1
CLK_MHZ = 1350.0
CB = 0
RING = 32 * PAGE  # the CB: 16 requests of 2 pages in flight
PROBE_COUNT = 120
REPS_B = 4
KERNEL = "tests/orrery_calib/kernels/dram_probe_bench.cpp"
FLOOD_COUNT = 2400
PROBE_FIRST = 70000
FLOODS = {"-": [], "W80": [(x, y) for y in range(4, 10) for x in range(12)] + [(x, y) for y in range(4) for x in (10, 11)],
          "F8": [(x, 0) for x in range(1, 9)], "F32": [(x, y) for y in range(4) for x in range(1, 9)],
          "F64": [(x, y) for y in range(8) for x in range(1, 9)]}  # fmt: skip
# M: mHC's start: the 32 slice places burst b each, the 80 write-core places 4 reads each
FLOODS["M"] = FLOODS["F32"] + FLOODS["W80"]
PROBES = {"Pm": (0, 0), "Pe": (9, 0), "Pw": (0, 6), "Pr": (0, 4)}
DEFAULT_ARMS = ("-:Pm,F32D1:Pm,F32D4:Pm,F32D8:Pm,F64D4:Pm,F8D4:Pm,F32D4:Pe,F32D4:Pw,"
                "-:Pm@400,F32B16:Pm@0,F32B16:Pm@400,F32B16:Pm@1200,F32B4:Pm@400,F32B16:Pe@400,F32B16:Pw@400,F64B16:Pm@400")


def parse_arm(s: str):
    """-> (flood place, kind "D" steady / "B" burst / "" none, depth or burst, probe place, probe delay or None)"""
    f, p = s.split(":")
    delay = None
    if "@" in p:
        p, d = p.split("@")
        delay = int(d)
    assert p in PROBES, s
    if f == "-":
        return "-", "", 0, p, delay
    kind = "B" if "B" in f else "D"
    n, v = f.split(kind)
    assert n in FLOODS and 1 <= int(v) <= 16 and (kind == "D") == (delay is None), s
    return n, kind, int(v), p, delay


def arm_name(arm) -> str:
    fl, kind, v, p, delay = arm
    return ("-" if fl == "-" else f"{fl}{kind}{v}") + ":" + p + ("" if delay is None else f"@{delay}")


def shard_of(x: int, y: int) -> int:
    return 12 * y + x


def program(arm, slot: int, rec: int, src):
    fl, kind, v, pr, delay = arm
    probe = PROBES[pr]
    floods = FLOODS[fl]
    rt = ttnn.RuntimeArgs()
    px, py = probe
    pcount = PROBE_COUNT if delay is None else 1
    rt[px][py] = [src.buffer_address(), PROBE_FIRST + 9 * slot, pcount, 2, 9, 1, 1, rec, slot, delay or 0]
    for i, (x, y) in enumerate(floods):
        bv = 4 if fl == "M" and (x, y) not in FLOODS["F32"] else v  # (M: the write-core places 4 reads)
        cnt = FLOOD_COUNT if kind == "D" else bv
        dep, grp = (bv, 1) if kind == "D" else (min(bv, 8), (bv + 7) // 8)  # (transaction ids 1 .. 8 at most)
        rt[x][y] = [src.buffer_address(), i * SPAN + 16 * 9 * slot, cnt, 2, 9, dep, grp, rec, slot, 0]
    one = lambda x, y: ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y))  # noqa: E731
    cores = ttnn.CoreRangeSet([one(x, y) for x, y in [probe] + floods])
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=KERNEL, core_ranges=cores,
            compile_time_args=[CB, 0] + ttnn.TensorAccessorArgs(src).get_compile_time_args(), runtime_args=rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)),
    ]  # fmt: skip
    cbs = [ttnn.CBDescriptor(total_size=RING, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)])]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dprobe_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


def bench(mesh):
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= 12 and grid.y >= 10, (grid.x, grid.y)
    arms = [parse_arm(s) for s in os.environ.get("DP_ARMS", DEFAULT_ARMS).split(",")]
    reps = int(os.environ.get("DP_REPS", "2"))
    reps_b = int(os.environ.get("DP_REPS_B", str(REPS_B)))
    nreps = [reps if a[4] is None else reps_b for a in arms]
    assert 1 <= reps <= 4 and sum(nreps) <= NREC, (len(arms), reps, reps_b)
    gx, gy = grid.x, grid.y
    chips = mesh.get_num_devices()
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(crs, [NREC, 16], ttnn.ShardOrientation.ROW_MAJOR))  # fmt: skip
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, gx * gy * NREC, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                         mesh, mc)  # fmt: skip
    rec = res.buffer_address()
    src = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, K, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    print(f"DP order {len(arms)} arms ({sum(nreps)} runs); grid {gx}x{gy}, {chips} chips; records at L1 {rec:#x}; DRAM source "
          f"{src.buffer_address():#x}; probes {PROBES} (NoC "
          f"{ {k: (c.x, c.y) for k, c in ((k, mesh.worker_core_from_logical_core(ttnn.CoreCoord(*v))) for k, v in PROBES.items())} })",
          flush=True)  # fmt: skip
    store = {"grid": [gx, gy], "clk_mhz": CLK_MHZ, "rec": rec, "probes": PROBES, "arms": []}

    def records():
        return [(ttnn.to_torch(c).to(torch.int64) & M32).reshape(gx * gy, NREC, 16) for c in ttnn.get_device_tensors(res)]

    bad = 0
    slot = -1
    for ai, arm in enumerate(arms):
        name = arm_name(arm)
        for rep in range(nreps[ai]):
            slot += 1
            ttnn.generic_op([src, res], program(arm, slot, rec, src))
            ttnn.synchronize_device(mesh)
            recs = records()
            pr, fl, late = [], [], 0
            for ci, t in enumerate(recs):
                p_t1 = None
                for role, cores in ((0, [PROBES[arm[3]]]), (1, FLOODS[arm[0]])):
                    for x, y in cores:
                        v = t[shard_of(x, y), slot].tolist()
                        if v[0] != ((MAGIC << 16) | slot) or v[1] != 0:
                            bad += 1
                            continue
                        dt, cnt = (v[3] - v[2]) & M32, v[4]
                        if not cnt:
                            continue
                        if role == 0:
                            pr.append(dt / cnt)
                            p_t1 = v[3]
                        else:
                            fl.append(2 * PAGE * cnt / dt if arm[1] == "D" else dt)
                            if p_t1 is not None and ((v[3] - p_t1) & M32) > (1 << 31):
                                late += 1  # (a flood core done before the probe)
                        store["arms"].append({"arm": name, "rep": rep, "chip": ci, "role": role, "x": x, "y": y,
                                              "t0": v[2], "t1": v[3], "count": cnt, "t_last": v[8], "noc": v[9], "nx": v[10], "ny": v[11]})  # fmt: skip
            line = f"DP {name:12s} rep {rep}:"
            if pr:
                line += (f" probe read {statistics.median(pr):.0f} cycles (p10 {sorted(pr)[len(pr) // 10]:.0f}, p90 "
                         f"{sorted(pr)[9 * len(pr) // 10]:.0f})")
            if fl:
                if arm[1] == "D":
                    line += f" | a flood core {statistics.median(fl):.2f} B/c; flood cores done before the probe {late}"
                else:
                    line += f" | a flood core's burst {statistics.median(fl):.0f} cycles (p90 {sorted(fl)[9 * len(fl) // 10]:.0f})"
            print(line, flush=True)
    path = os.environ.get("DP_JSON")
    if path:
        with gzip.open(path, "wt") as f:
            json.dump(store, f)
    print(f"RESULT dp: {len(arms)} arms ({sum(nreps)} runs) on {chips} chips; records missing {bad}", flush=True)
    for x in (res, src):
        ttnn.deallocate(x)
