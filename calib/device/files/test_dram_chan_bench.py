"""DRAM reads that fill a channel through both of its NoC endpoints (orrery's DRAM model): the
weights-read experts op's 64 gate | up cores read W1 on NoC 0 from the 8 channels' NoC 0 endpoints, while its 32 down
cores read W2 from their own channel through both endpoints; the channel (not one endpoint) is then what is full. On
the device the gate | up cores' read rate then depends on the grid row (the bottom rows ~2x the top three);
orrery, whose endpoints pass requests on to a full channel at their own rate, reads every row at the same rate, unless
its switch dram_chan_queue holds an endpoint while the channel's backlog is long (the requests back up in the routers,
which share them out by round robin where they join). This measures that alone, with the read-only kernel
tests/kernels/dram_read_bench.cpp (the data dropped), through ttnn.generic_op on every chip; one program an arm.
dram_read_bench.cpp is a DRAM read bench kernel with the NoC 1 transaction-id fix (without it the kernel sets its
transaction ids and waits its barriers on NOC 0 by number, so BRISC reading on NOC 1 alone waits for ever: the arm gd1
hangs so):

  G  the 64 gate | up cores (logical x 4-11, y 0-7), NCRISC on NoC 0: 8-page requests (8 x 1,088 B, contiguous in one
     bank, as the op's W1 runs), each request the next bank (page step 9), 2 x 4 in flight (the op's 2 blocks ahead of
     4 requests); `r`: 1-page requests round robin over the banks, 8 x 4 in flight (the request size: does the
     channel's room count requests or bytes?)
  D  the 32 down cores (logical x 0-3, y 0-7): each one bank, x + 4 (y mod 2) (the op's: even grid rows the channels
     of DRAM column 0), 8-page requests contiguous in the bank, 2 x 4 in flight, on NCRISC alternating NoC 0 / NoC 1
     (as the op's W2), on NCRISC NoC 0 only, or on BRISC NoC 1 only

  arms (DRAM_CHAN_ARMS, default all): g (G alone), gd (G + D both NoCs), gd1 (G + D NoC 1), gd0 (G + D NoC 0), d (D
  alone, both NoCs), gr (G 1-page alone), grd (G 1-page + D both NoCs).

G and D read disjoint parts of one 112 MB BFP8 tensor [16384, 7168] (G pages below 57,344, D's above); each G core
90 requests of 8 pages (or 720 of 1), each D core 180 (D reads about as many bytes as G, at about half G's cores: it
reads on through G's whole span). Each core's time is its *-KERNEL zone of the device profiler (this test prints
none): per grid row the median, G and D apart (orrery tools/orrery_chan.py). Each arm's program runs DRAM_CHAN_RUNS (3)
times eagerly, the profiler read after each arm; the arms run in the order printed ("DRAM_CHAN order").

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_dram_chan_bench.py -s
"""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE, mapper  # noqa: E402

KERNEL = "tests/orrery_calib/kernels/dram_read_bench.cpp"
K, N = 16384, 7168  # 512 x 224 = 114,688 pages of 1,088 B
PAGE = 1088
BANKS = 8
CB = 0
G_X0, G_X, G_Y = 4, 8, 8  # the gate | up cores
D_X, D_Y = 4, 8  # the down cores
G_SPAN = 896  # pages a G core's part (8-page runs, step 9: 9 x 89 + 57 = 858 <= 896)
G_COUNT = 90
D_BASE = 64 * G_SPAN // BANKS  # D's part from bank-local page 7,168 on
D_SPAN = 1792  # bank-local pages a D core's part (its bank's 4 D cores one after another)
D_COUNT = 180  # 8 x 180 = 1,440 <= 1,792
if os.environ.get("DRAM_CHAN_SMALL") == "1":  # (ttsim: the same layout, 1/11 of the reads, a 17 MB tensor)
    K, N = 2048, 7680  # 64 x 240 = 15,360 pages
    G_SPAN, G_COUNT = 128, 8  # 9 x 7 + 57 = 120 <= 128
    D_BASE, D_SPAN, D_COUNT = 64 * 128 // BANKS, 256, 16
ARMS = {  # name: (G: None / "w" / "r", D: None / "both" / "noc0" / "noc1")
    "g": ("w", None),
    "gd": ("w", "both"),
    "gd1": ("w", "noc1"),
    "gd0": ("w", "noc0"),
    "d": (None, "both"),
    "gr": ("r", None),
    "grd": ("r", "both"),
}


def g_args(addr: int, kind: str, c: int) -> list[int]:
    first = c * G_SPAN
    if kind == "w":  # request i: pages p, p + 8, .., p + 56 at p = first + 9 i (bank (first + i) mod 8)
        return [addr, first, G_COUNT, 8, 9, 2, 4, 0]
    return [addr, first, 8 * G_COUNT, 1, 1, 8, 4, 0]  # one page a request, every request the next bank


def d_args(addr: int, x: int, y: int, both: bool) -> list[int]:
    b = x + 4 * (y % 2)
    k = y // 2  # this core's place among its bank's 4 D cores
    first = b + BANKS * (D_BASE + k * D_SPAN)
    return [addr, first, D_COUNT, 8, 8 * BANKS, 2, 4, int(both)]


def arm_program(w, arm: str):
    g, d = ARMS[arm]
    addr = w.buffer_address()
    kernels, all_cores = [], []
    ct = [CB] + ttnn.TensorAccessorArgs(w).get_compile_time_args()
    ring = 0
    if g is not None:
        cores = [ttnn.CoreCoord(G_X0 + x, y) for y in range(G_Y) for x in range(G_X)]
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rt[c.x][c.y] = g_args(addr, g, i)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                ),
            )
        )
        all_cores += cores
        ring = max(ring, (2 * 4 * 8 if g == "w" else 8 * 4) * PAGE)
    if d is not None:
        cores = [ttnn.CoreCoord(x, y) for y in range(D_Y) for x in range(D_X)]
        rt = ttnn.RuntimeArgs()
        for c in cores:
            rt[c.x][c.y] = d_args(addr, c.x, c.y, d == "both")
        noc1 = d == "noc1"  # BRISC on NoC 1, else NCRISC on NoC 0 (alternating with NoC 1 when both)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])]),
                compile_time_args=ct,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0 if noc1 else ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_1 if noc1 else ttnn.NOC.NOC_0,
                ),
            )
        )
        all_cores += cores
        ring = max(ring, 2 * 4 * 8 * PAGE)
    cbs = [
        ttnn.CBDescriptor(
            total_size=ring,
            core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores]),
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB, data_format=ttnn.bfloat8_b, page_size=PAGE)],
        )
    ]
    total = (64 * G_COUNT * 8 * PAGE if g else 0) + (32 * D_COUNT * 8 * PAGE if d else 0)
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), total


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_dram_chan_bench(mesh_device):
    mesh = mesh_device
    # the kernel with the NoC 1 transaction-id fix (its ids and barriers on its own NOC): without it the BRISC / NoC 1
    # arm hangs
    with open(os.path.join(os.environ.get("TT_METAL_HOME", "."), KERNEL)) as f:
        assert "own = noc_index" in f.read(), f"{KERNEL} lacks the NoC 1 transaction-id fix"
    grid = mesh.compute_with_storage_grid_size()
    assert grid.x >= G_X0 + G_X and grid.y >= G_Y, (grid.x, grid.y)
    assert mesh.dram_grid_size().x == BANKS, mesh.dram_grid_size()
    # (the parts in bounds: G's last page, D's last page)
    assert 63 * G_SPAN + 9 * (G_COUNT - 1) + 57 <= 64 * G_SPAN and 8 * G_COUNT <= G_SPAN
    assert (BANKS - 1) + BANKS * (D_BASE + 3 * D_SPAN + BANKS * (D_COUNT - 1) + 7) < (K // 32) * (N // 32)
    runs = int(os.environ.get("DRAM_CHAN_RUNS", "3"))
    arms = os.environ.get("DRAM_CHAN_ARMS", ",".join(ARMS)).split(",")
    assert all(a in ARMS for a in arms), arms
    print(f"DRAM_CHAN order {','.join(arms)} runs {runs}", flush=True)
    w = ttnn.from_torch(
        torch.zeros(1, 1, K, N, dtype=torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
        mesh_mapper=mapper(mesh, (None, None)),
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    for arm in arms:
        program, total = arm_program(w, arm)
        for _ in range(runs):
            ttnn.generic_op([w, out], program)
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
        print(f"DRAM_CHAN arm {arm} (G {ARMS[arm][0]}, D {ARMS[arm][1]}): {total / 1e6:.1f} MB, {runs} runs done",
              flush=True)
