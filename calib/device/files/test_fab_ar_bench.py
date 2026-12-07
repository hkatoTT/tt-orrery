"""The fabric pass-through bench: the row
all-reduce's fabric traffic (ttnn all_reduce_async's writer) taken apart one piece at a time, on every row ring of the
8 x 4 mesh (TorusXY, 8 KB packets), so that orrery's fabric (eth links, the routers' binaries) can be checked hop by hop.

Each case: on every chip, one link core (0, 9) (two links: also (11, 9)), its BRISC sending `packets` packets a round
to the row neighbours, each packet a fused write + increment of the destination core's counter for this source column
(kernels/fab_ar_bench.cpp), `rounds` rounds, each round waiting for all of that round's packets from every source
column. The chips run in lock step after the first round, so a round is one exchange started together on every chip.

    ORRERY_CALIB_FAB_CASES  comma list of NAME[@packets[:bytes]] (bytes a packet's payload, default the fabric's 8 KB); NAME is
        f1    forward only, 1 hop            (one stream on each forward link)
        f2    forward only, 2-hop multicast  (each link: own packets + the upstream chip's, passed through)
        fm    forward only, mixed 2 / 1 hops (each link: own P + the upstream's P / 2 passed through)
        bm    both ways, mixed (the all-reduce's per-link traffic: one RISC sends each packet both ways)
        bm2   bm on 2 links (two link cores: the all-reduce's whole traffic)
        bml2  bm2 with the all-reduce's local copy of each packet (an 8 KB write to the core's own L1)
        b1    both ways, 1 hop
        f1n / f2n  f1 / f2 with only a round's last packet an increment (the others plain writes: an increment's cost)
    ORRERY_CALIB_FAB_PACKETS (default 16), ORRERY_CALIB_FAB_ROUNDS (8), ORRERY_CALIB_FAB_REPS (traced calls, 3)
Prints the host's time a call; the device profile's zones (FA-OPEN, FA-SEND, FA-WAIT) are the measurement.
Run (a device test): ORRERY_DEVICE_TEST=1 pytest ... -s
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import (  # noqa: E402
    COLS,
    DEVICE_PARAMS_TRACE,
    FABRIC_PAYLOAD,
    MESH_SHAPE,
    ROWS,
    put,
)

KERNEL = str(Path(__file__).resolve().parent / "kernels" / "fab_ar_bench.cpp")
CASES = os.environ.get("ORRERY_CALIB_FAB_CASES", "f1@1,f2@1,f1,f2,fm,bm,bm2,bml2,f1n,f2n,f1@64,f1@1:64,f2@1:64").split(",")
PACKETS = int(os.environ.get("ORRERY_CALIB_FAB_PACKETS", "16"))
ROUNDS = int(os.environ.get("ORRERY_CALIB_FAB_ROUNDS", "8"))
REPS = int(os.environ.get("ORRERY_CALIB_FAB_REPS", "3"))
# the link cores far from the Ethernet row's NoC traffic (as the fabric bandwidth bench's "far" variant: the streams'
# cores in grid row 9, two NoC hops below the Ethernet row on NoC 1, where that bench matched orrery within 1-4 %;
# grid row 0 next to each other ("near") ran 12 % slower on the device, a NoC effect apart from the fabric's)
LINK_CORES = [(0, 9), (11, 9)]
# name -> (fwd_on, bwd_on, mix, forward hops, backward hops, links, local, last_inc)
FORMS = {
    "f1": (1, 0, 0, 1, 0, 1, 0, 0),
    "f2": (1, 0, 0, 2, 0, 1, 0, 0),
    "fm": (1, 0, 1, 0, 0, 1, 0, 0),
    "b1": (1, 1, 0, 1, 1, 1, 0, 0),
    "bm": (1, 1, 1, 0, 0, 1, 0, 0),
    "bm2": (1, 1, 1, 0, 0, 2, 0, 0),
    "bml2": (1, 1, 1, 0, 0, 2, 1, 0),
    "f1n": (1, 0, 0, 1, 0, 1, 0, 1),
    "f2n": (1, 0, 0, 2, 0, 1, 0, 1),
}


def parse(case):
    name, _, p = case.partition("@")
    p, _, b = p.partition(":")
    return name, FORMS[name], int(p) if p else PACKETS, int(b) if b else 0


def hops_of(form, i):
    """(forward hops, backward hops) of packet i (0: that way off)"""
    fwd_on, bwd_on, mix, hf, hb = form[:5]
    if mix:
        return (2 if i % 2 == 0 else 1) * fwd_on, (1 if i % 2 == 0 else 2) * bwd_on
    return hf * fwd_on, hb * bwd_on


def expected(form, packets, col):
    """Per source column: the packets of one round landing on `col` (a ring of COLS chips)"""
    exp = [0] * 4
    last_inc = form[7]
    for s in range(COLS):
        if s == col:
            continue
        for i in range(packets):
            if last_inc and i + 1 != packets:
                continue
            f, b = hops_of(form, i)
            if 1 <= (col - s) % COLS <= f:
                exp[s] += 1
            if 1 <= (s - col) % COLS <= b:
                exp[s] += 1
    return exp


def program(mesh, nodes, r, c, form, packets, payload, sems):
    fwd_on, bwd_on, mix, hf, hb, links, local, last_inc = form
    cores = LINK_CORES[:links]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*xy), ttnn.CoreCoord(*xy)) for xy in cores])
    node = nodes[(r, c)]
    fwd = nodes[(r, (c + 1) % COLS)]
    bwd = nodes[(r, (c - 1) % COLS)]
    exp = expected(form, packets, c)
    rts = ttnn.RuntimeArgs()
    for xy in cores:
        noc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*xy))
        rts[xy[0]][xy[1]] = [
            packets,
            payload,
            int(node.mesh_id),
            int(fwd.chip_id),
            int(bwd.chip_id),
            noc.x,
            noc.y,
            c,
            *[ttnn.get_global_semaphore_address(s) for s in sems],
            *exp,
        ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=crs,
        compile_time_args=[fwd_on, bwd_on, mix, hf, hb, local, ROUNDS, last_inc],
        runtime_args=rts,
        config=ttnn.WriterConfigDescriptor(),
    )

    def cb(index):
        return ttnn.CBDescriptor(
            total_size=payload,
            core_ranges=crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=payload)
            ],
        )

    prog = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb(0), cb(1)])
    for link, xy in enumerate(cores):
        if fwd_on:
            prog.kernels[0].runtime_args[xy[0]][xy[1]].extend(
                ttnn.setup_fabric_connection(node, fwd, link, prog, ttnn.CoreCoord(*xy))
            )
        if bwd_on:
            prog.kernels[0].runtime_args[xy[0]][xy[1]].extend(
                ttnn.setup_fabric_connection(node, bwd, link, prog, ttnn.CoreCoord(*xy))
            )
    return prog


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_fab_ar_bench(mesh_device):
    mesh = mesh_device
    nodes = {(r, c): mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for r in range(ROWS) for c in range(COLS)}
    payload = min(int(ttnn.get_tt_fabric_max_payload_size_bytes()), FABRIC_PAYLOAD)
    full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*xy), ttnn.CoreCoord(*xy)) for xy in LINK_CORES])
    sems = [ttnn.create_global_semaphore(mesh, full, 0) for _ in range(4)]
    io = put(mesh, torch.zeros(ROWS, COLS, 32, 32), dims=(0, 1))
    print(f"\nfab ar: {payload} B packets, {ROUNDS} rounds a call, {REPS} traced calls, cases {CASES}", flush=True)
    for case in CASES:
        name, form, packets, nbytes = parse(case)
        mp = ttnn.MeshProgramDescriptor()
        for r in range(ROWS):
            for c in range(COLS):
                coord = ttnn.MeshCoordinate(r, c)
                mp[ttnn.MeshCoordinateRange(coord, coord)] = program(mesh, nodes, r, c, form, packets, nbytes or payload, sems)
        try:
            ttnn.generic_op([io, io], mp)  # (compiled, eager, before the capture)
            ttnn.synchronize_device(mesh)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                for _ in range(REPS):
                    ttnn.generic_op([io, io], mp)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            s = (time.perf_counter() - t0) / REPS
            ttnn.release_trace(mesh, trace)
            print(
                f"FAB {case}: {s * 1e6:.1f} us a call (host), {s * 1e6 / ROUNDS:.2f} us a round, "
                f"expected a round on col 0 {expected(form, packets, 0)}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"FAB {case}: failed: {str(e).splitlines()[0][:300]}", flush=True)
        if os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
            ttnn.ReadDeviceProfiler(mesh)
