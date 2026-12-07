"""The 2D fabric's bandwidth with the mesh column's links, the row's, or both at once: on
every chip, a sender RISC per link (2) and way (2) of each axis taken, each sending ORRERY_CALIB_FBW_MB MB
(default 7: the prefill chunk of 512's x all-gather or return puts 28 MB into a chip, 7 MB a link and way) to the
same core of its ring neighbour, 1 hop, in packets of the fabric's largest payload (tests/kernels/fab_bw_send.cpp:
the last packet with an increment of the receiving core's semaphore, which its BRISC waits for, so the op ends once
every byte has landed).  Traced, ORRERY_CALIB_FBW_REPS calls back to back, ORRERY_CALIB_FBW_ROUNDS rounds of the cases in turn.
The cores: the column's forward (r + 1) stream on (0, 0), backward on (1, 0), the row's on (2, 0) and (3, 0); BRISC
link 0, NCRISC link 1.  Prints only.

    ORRERY_CALIB_FBW_CASES  comma list of col, row, both (default col,row,both), also col1 / row1 / both1 (link 0 only);
                     each may take +posted (posted NoC writes into the router) and +h2 (a 2-hop multicast the
                     neighbour's way: the next chip lands it and its router forwards it, a router with two exits;
                     a link then carries two streams)
    ORRERY_CALIB_FBW_FABRIC torus (default, the model's FABRIC_2D_TORUS_XY) or 2d (FABRIC_2D: no torus, so no bubble flow
                     control or first-level ack; the streams that would cross the mesh's edge do not run)
    ORRERY_CALIB_FBW_PAYLOAD the fabric's packet payload in bytes to open the mesh with (default the model's 8,192): 6,144 /
                     7,168 give the routers 16 receive slots in place of 8
Run (a device test): ORRERY_DEVICE_TEST=1 pytest ... -s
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
    FABRIC_PAYLOAD,
    MESH_SHAPE,
    ROWS,
    put,
)

KERNEL = "tests/orrery_calib/kernels/fab_bw_send.cpp"
CASES = os.environ.get("ORRERY_CALIB_FBW_CASES", "col,row,both").split(",")
MB = float(os.environ.get("ORRERY_CALIB_FBW_MB", "7"))
REPS = int(os.environ.get("ORRERY_CALIB_FBW_REPS", "5"))
ROUNDS = int(os.environ.get("ORRERY_CALIB_FBW_ROUNDS", "3"))
# (core, axis, step): the stream this core sends.  ORRERY_CALIB_FBW_PLACE: "near" the 4 cores side by side in grid row 0, "far"
# in the grid's corners (the NoC paths from the ethernet cores apart), "spread" 4 cores each (a stream's packets
# round-robin over its 4 landing cores)
PLACE = os.environ.get("ORRERY_CALIB_FBW_PLACE", "near")
STREAMS = {
    "near": [((0, 0), "col", 1), ((1, 0), "col", -1), ((2, 0), "row", 1), ((3, 0), "row", -1)],
    "far": [((0, 0), "col", 1), ((11, 9), "col", -1), ((11, 0), "row", 1), ((0, 9), "row", -1)],
}
STREAMS["dram"] = STREAMS["far"]  # ("dram": the far cores, landing in the neighbour's DRAM, interleaved over the banks)
DRAM_PAGES = 64
FABRIC = os.environ.get("ORRERY_CALIB_FBW_FABRIC", "torus")
PAYLOAD = int(os.environ.get("ORRERY_CALIB_FBW_PAYLOAD", "0") or 0)
assert FABRIC in ("torus", "2d"), FABRIC


def device_params():
    """The model's mesh (TorusXY, 8,192 B packets), or FABRIC_2D / another payload for the study's forms."""
    params = dict(DEVICE_PARAMS_TRACE)
    if FABRIC == "2d":
        params["fabric_config"] = ttnn.FabricConfig.FABRIC_2D
    if PAYLOAD:
        router = ttnn.FabricRouterConfig()
        router.max_packet_payload_size_bytes = PAYLOAD
        params["fabric_router_config"] = router
    return params


def parse(case):
    """'col+posted+h2' -> (axes, links, posted, hops)"""
    base, *flags = case.split("+")
    assert set(flags) <= {"posted", "h2"}, case
    axes = {"col": ("col",), "row": ("row",), "both": ("col", "row")}[base.rstrip("1")]
    return axes, 1 if base.endswith("1") else 2, "posted" in flags, 2 if "h2" in flags else 1


def neighbour(r, c, axis, step):
    """The chip `step` hops along `axis` (wrapping on the torus; None past the mesh's edge on FABRIC_2D)"""
    rr, cc = (r + step, c) if axis == "col" else (r, c + step)
    if FABRIC == "2d" and not (0 <= rr < ROWS and 0 <= cc < COLS):
        return None
    return rr % ROWS, cc % COLS


def program(mesh, nodes, r, c, axes, links, packets, payload, place, dram_base, posted=False, hops=1):
    cores = [(xy, axis, step) for xy, axis, step in STREAMS[place] if axis in axes]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*xy), ttnn.CoreCoord(*xy)) for xy, _, _ in cores])
    rts = [ttnn.RuntimeArgs() for _ in range(2)]
    peers = {}
    node = nodes[(r, c)]
    assert hops == 1 or FABRIC == "torus", "fbw: multicast streams on the torus only"
    for xy, axis, step in cores:
        to = neighbour(r, c, axis, step)
        # (past the edge on FABRIC_2D: no stream, the connection's args built toward the other neighbour)
        peers[xy] = nodes[to if to is not None else neighbour(r, c, axis, -step)]
        # the streams landing on this core: from 1 .. hops chips back along the axis (those that exist)
        sources = sum(1 for k in range(1, hops + 1) if neighbour(r, c, axis, -k * step) is not None)
        noc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*xy))
        for link in range(2):
            active = 1 if link < links and to is not None else 0
            rts[link][xy[0]][xy[1]] = [
                packets,
                payload,
                int(node.mesh_id),
                int(peers[xy].chip_id),
                noc.x,
                noc.y,
                links * sources,
                active,
                dram_base if place == "dram" else 0,
                DRAM_PAGES,
                (STREAMS[place].index((xy, axis, step)) * 2 + link) * 8,
            ]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=crs,
            # (links, the placement, posted, hops: the waiter / the RISC, then in the program's cache key)
            compile_time_args=[1, links, len(place), int(posted), hops],
            runtime_args=rts[0],
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=crs,
            compile_time_args=[0, links, len(place), int(posted), hops],
            runtime_args=rts[1],
            config=ttnn.ReaderConfigDescriptor(),
        ),
    ]

    def cb(index):
        return ttnn.CBDescriptor(
            total_size=payload,
            core_ranges=crs,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=payload)
            ],
        )

    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0)]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=[cb(0), cb(1)])
    for xy, _, _ in cores:
        for link in range(2):
            prog.kernels[link].runtime_args[xy[0]][xy[1]].extend(
                ttnn.setup_fabric_connection(node, peers[xy], link, prog, ttnn.CoreCoord(*xy))
            )
    return prog


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [device_params()], indirect=True)
def test_fabric_bw(mesh_device):
    mesh = mesh_device
    nodes = {(r, c): mesh.get_fabric_node_id(ttnn.MeshCoordinate(r, c)) for r in range(ROWS) for c in range(COLS)}
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    payload = min(payload, PAYLOAD or FABRIC_PAYLOAD)
    packets = max(1, int(MB * 2**20 / payload))
    io = put(mesh, torch.zeros(ROWS, COLS, 32, 32), dims=(0, 1))
    io2 = put(mesh, torch.zeros(ROWS, COLS, 32, 32), dims=(0, 1))
    land = ttnn.from_torch(  # the DRAM landing: DRAM_PAGES row-major pages of `payload` bytes, interleaved
        torch.zeros(ROWS, COLS, DRAM_PAGES, payload // 2),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, dims=(0, 1), mesh_shape=MESH_SHAPE),
    )
    print(
        f"\nfabric bw: {FABRIC}, {packets} packets of {payload} B a stream ({packets * payload / 2**20:.2f} MB), "
        f"places {PLACE}",
        flush=True,
    )
    progs = {}
    places = PLACE.split(",")
    cases = [(case, place) for place in places for case in CASES]
    for case, place in cases:
        axes, links, posted, hops = parse(case)
        mp = ttnn.MeshProgramDescriptor()
        for r in range(ROWS):
            for c in range(COLS):
                coord = ttnn.MeshCoordinate(r, c)
                mp[ttnn.MeshCoordinateRange(coord, coord)] = program(
                    mesh, nodes, r, c, axes, links, packets, payload, place, land.buffer_address(), posted, hops
                )
        # (streams into a chip; a link carries `hops` streams)
        progs[(case, place)] = (mp, len(axes) * 2 * links * hops, hops)

    times = {k: [] for k in cases}
    for rnd in range(ROUNDS):
        for key in cases:
            case = f"{key[0]}@{key[1]}"
            mp, streams, hops = progs[key]
            try:
                ttnn.generic_op([land, io2], mp)  # (compiled, eager, before the capture)
                ttnn.synchronize_device(mesh)
                trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                try:
                    for _ in range(REPS):
                        ttnn.generic_op([land, io2], mp)
                finally:
                    ttnn.end_trace_capture(mesh, trace, cq_id=0)
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                t0 = time.perf_counter()
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                s = (time.perf_counter() - t0) / REPS
                ttnn.release_trace(mesh, trace)
                times[key].append(s)
                inbound = streams * packets * payload  # into each chip (as out of it)
                print(
                    f"FBW round {rnd} {case}: {s * 1e6:.1f} us, {streams} streams into a chip, "
                    f"{inbound / s / 1e9:.1f} GB/s a chip, {packets * payload / s / 1e9:.1f} GB/s a stream, "
                    f"{hops * packets * payload / s / 1e9:.1f} GB/s a link",
                    flush=True,
                )
            except Exception as e:
                print(f"FBW {case}: failed: {str(e).splitlines()[0][:300]}", flush=True)
    for key in cases:
        v = sorted(times[key])
        if v:
            s = v[len(v) // 2]
            streams, hops = progs[key][1], progs[key][2]
            print(
                f"FBW summary {FABRIC} {payload} B {key[0]}@{key[1]}: median {s * 1e6:.1f} us "
                f"({[round(x * 1e6, 1) for x in times[key]]}), {packets * payload / s / 1e9:.1f} GB/s a stream, "
                f"{hops * packets * payload / s / 1e9:.1f} GB/s a link, {streams * packets * payload / s / 1e9:.1f} "
                f"GB/s a chip",
                flush=True,
            )
