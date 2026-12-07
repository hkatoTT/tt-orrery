"""The Tensix mailbox FIFO's depth on Blackhole (orrery's mailbox_depth): how many
words a TRISC can write to another TRISC's mailbox before the write waits for a read. A writer whose mailbox nobody
reads stops there for good (seen with get_tile_address called on the unpack thread alone), so the depth sets
the call at which such a kernel hangs; orrery's default (ttsim's) is a single word.

tests/kernels/mbox_bench_cmp.cpp through ttnn.generic_op on one core (logical (0, 0)) of every chip, a program a case:
the unpack TRISC writes `words` words to the math TRISC's mailbox, stamping each write; the math TRISC waits `delay`
cycles, reads the count register, then all the words (so the mailbox is left empty: no case can hang). Records: an
L1 shard on the core. Prints "MBOX" lines and a "RESULT" line.

    MBOX_JSON   a path for every chip's records (JSON)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_mbox_bench.py -s
"""

from __future__ import annotations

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

KERNEL = "tests/orrery_calib/kernels/mbox_bench_cmp.cpp"
M32 = 0xFFFFFFFF
MAGIC = 0xB0B0
# (name, words, delay cycles)
CASES = (("8 words, reader after 20,000 cycles", 8, 20000), ("8 words, reader at once", 8, 0),
         ("3 words, reader after 20,000 cycles", 3, 20000))  # fmt: skip
REC = 64  # words a case


def program(rec_addr: int, core, words: int, delay: int, key: int):
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    rt = ttnn.RuntimeArgs()
    rt[core.x][core.y] = [rec_addr, words, delay]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL, core_ranges=cr, compile_time_args=[key], runtime_args=rt,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
    )  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_mbox_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


def bench(mesh):
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    nrow = REC // 16 * len(CASES)
    spec = ttnn.ShardSpec(crs, [nrow, 16], ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, nrow, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    dummy = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, 16]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    addr = res.buffer_address()
    print(f"MBOX {len(CASES)} cases, {mesh.get_num_devices()} chips, one core (logical 0, 0) each; records at L1 "
          f"{addr:#x}", flush=True)  # fmt: skip
    out = {"cases": [list(c) for c in CASES], "rows": []}
    bad = 0
    for c, (name, words, delay) in enumerate(CASES):
        ttnn.generic_op([dummy, res], program(addr + 4 * REC * c, core, words, delay, 1 + c))
        ttnn.synchronize_device(mesh)
        recs = []
        for chip in ttnn.get_device_tensors(res):
            t = (ttnn.to_torch(chip).to(torch.int64)[0, 0] & M32).reshape(-1).tolist()
            recs.append(t[REC * c : REC * (c + 1)])
        ok = [r[0] == (MAGIC << 16) | 1 and r[16] == (MAGIC << 16) | 2 and r[19 : 19 + words] == [0x100 + i for i in range(words)]
              for r in recs]  # fmt: skip
        bad += ok.count(False)
        # writes on the reader's clock: the writer's stamps shifted by (writer start - reader start)
        writes = [[(r[1] - r[17] + r[2 + i]) & M32 for i in range(words)] for r in recs]
        reads = [r[27 : 27 + words] for r in recs]
        med_w = [statistics.median(w[i] for w in writes) for i in range(words)]
        med_r = [statistics.median(x[i] for x in reads) for i in range(words)]
        counts = sorted({r[18] for r in recs}), sorted({r[35] for r in recs})
        out["rows"].append({"name": name, "words": words, "delay": delay, "writes": writes, "reads": reads,
                            "count_before": [r[18] for r in recs], "count_after": [r[35] for r in recs], "ok": ok})  # fmt: skip
        print(f"MBOX {name}: writes done at {[int(v) for v in med_w]}; reads at {[int(v) for v in med_r]} (reader's "
              f"clock, median over chips); count register before / after the reads {counts[0]} / {counts[1]}; "
              f"records {'ok' if all(ok) else f'BAD {ok.count(False)}'}", flush=True)  # fmt: skip
    path = os.environ.get("MBOX_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT mbox: {len(CASES)} cases on {mesh.get_num_devices()} chips; bad records {bad}", flush=True)
    for t in (res, dummy):
        ttnn.deallocate(t)
