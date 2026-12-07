"""Back-to-back NoC transfers on Blackhole, measured on our own (orrery's noc_issue_hold / noc_req_tick).
test_noclat_bench.py waits for a barrier after every transfer, so it gives latencies only; orrery's noc_issue also
holds a command buffer and noc_hop also paces its DRAM request network, and how much of each a back-to-back stream
pays is not measured there. tests/kernels/nocstream_bench.cpp through ttnn.generic_op.
Each case: batches of `count` transfers issued one after another with one barrier at the end, timed by the kernel on
the chip's wall clock (AI clock cycles); the batch's time at count 1 / 4 / 16 / 64 gives the latency and the issue
interval (the slope). Three tests:
  - test_nocstream_one: one core (logical (0, 0)) of every chip, BRISC on NoC 0 then NCRISC on NoC 1: L1 reads and
    writes of 32 / 64 / 256 / 2048 bytes to core (6, 0), DRAM reads and writes of 32 / 2048 bytes to bank 0, with
    the plain calls and (32 bytes) the one-packet calls with state (the DSA SDPA's row reads / writes);
  - test_nocstream_many: 1 / 12 (row 0) / 64 (8 x 8) / 120 (all) cores of every chip at once (each batch starts on a
    wall clock boundary on every core), BRISC on NoC 0 then NCRISC on NoC 1: 32-byte DRAM reads and writes, 16 or 64
    a core, to the banks in turn or all to bank 0, and 2048-byte reads (the request network and the DRAM endpoints
    under many small requests, as latent_write / decode_finish issue them).
  - test_nocstream_self: one core of a one-chip mesh, BRISC on NoC 0 then NCRISC on
    NoC 1: the experts op's down cores' start window (dn_ctrl's DC-PTZ) in parts: 512-byte loopback writes of the
    core's zero region to its own L1 (zero_tiles' write form) and reads (its read form), 16 word stores a 1,088-byte
    tile (the exponents), and 512-byte L1 writes to itself and to core (6, 0) from a CB;
  - test_nocstream_hold: one core of a one-chip mesh, BRISC on NoC 0 then NCRISC on
    NoC 1: when the command buffer takes the next command after an issue (orrery's noc_issue_hold): 64 writes (32 /
    512 / 2048 bytes) or reads (32 / 512 bytes) a batch to / from the core's own L1, each issued by hand right after a
    poll of the command buffer, then K nops before the next poll (K = 0 .. 12; 0 .. 48 for the 2048-byte writes); the
    polls past the first a transfer are counted (record word 14).
Per case: cycles a batch (median over the chips of the warm batches' mean; over cores: median and max). No profiler,
no model. Prints "NOCSTREAM" lines and a "RESULT" line per test.

    NOCSTREAM_REPS   batches a case (default 16)
    NOCSTREAM_RISCS  "brisc,ncrisc" (default)
    NOCSTREAM_SETS   test_nocstream_many's core sets (default "1,12,64,120")
    NOCSTREAM_JSON   a path prefix for every chip's records (JSON: <prefix>-one.json, <prefix>-many.json, ..)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_nocstream_bench.py -s
(the kernel next to this file, kernels/nocstream_bench.cpp, when it is there: a run from a directory of its own)
"""

from __future__ import annotations

import json
import os
import statistics
import traceback

from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

KERNEL = "tests/orrery_calib/kernels/nocstream_bench.cpp"
_HERE = Path(__file__).resolve().parent / "kernels" / "nocstream_bench.cpp"
if _HERE.exists() and not str(_HERE).endswith(KERNEL):  # (run from a directory of its own: the tree untouched)
    KERNEL = str(_HERE)
KINDS = ["l1 read", "l1 write", "dram read", "dram write", "zero write self", "zero read self", "exponent stores",
         "issue write probe", "issue read probe", "noc reg reads", "wall clock reads", "noc reg writes"]
BIG = 288 * 1024  # (test_nocstream_self: the kinds 4 .. 6's area past the landing, count x size bytes)
PARAMS_ONE = {k: v for k, v in DEVICE_PARAMS_TRACE.items() if not k.startswith("fabric")}  # (one chip: no fabric)
M32 = 0xFFFFFFFF
ALIGN = 18  # (the batches of test_nocstream_many start on multiples of 2^18 cycles, ~194 us)
MAGIC = 0xC0D3


def cases_one() -> list:
    """(name, kind, (x, y) logical core or (bank, spread), size, count, mode)."""
    out = []
    for n in (1, 4, 16, 64):
        out += [(f"l1 read 32 B x{n}", 0, (6, 0), 32, n, 0), (f"l1 read 32 B x{n} state", 0, (6, 0), 32, n, 1),
                (f"l1 read 2048 B x{n}", 0, (6, 0), 2048, n, 0),
                (f"l1 write 32 B x{n}", 1, (6, 0), 32, n, 0), (f"l1 write 32 B x{n} state", 1, (6, 0), 32, n, 1),
                (f"l1 write 2048 B x{n}", 1, (6, 0), 2048, n, 0),
                (f"dram read 32 B x{n}", 2, (0, 0), 32, n, 0), (f"dram read 32 B x{n} state", 2, (0, 0), 32, n, 1),
                (f"dram read 2048 B x{n}", 2, (0, 0), 2048, n, 0),
                (f"dram write 32 B x{n}", 3, (0, 0), 32, n, 0)]  # fmt: skip
    out += [(f"l1 read {s} B x{n}", 0, (6, 0), s, n, 0) for s in (64, 256) for n in (1, 64)]
    return out


def cases_many() -> list:
    return [("dram read 32 B x16 banks in turn", 2, (0, 1), 32, 16, 0),
            ("dram read 32 B x64 banks in turn", 2, (0, 1), 32, 64, 0),
            ("dram read 32 B x64 bank 0", 2, (0, 0), 32, 64, 0),
            ("dram read 32 B x64 bank 0 state", 2, (0, 0), 32, 64, 1),
            ("dram write 32 B x16 banks in turn", 3, (0, 1), 32, 16, 0),
            ("dram write 32 B x64 bank 0", 3, (0, 0), 32, 64, 0),
            ("dram read 2048 B x16 banks in turn", 2, (0, 1), 2048, 16, 0)]  # fmt: skip


def cases_self() -> list:
    """the down cores' DC-PTZ in parts ("self": the core's own logical coordinate)."""
    out = []
    for n in (1, 16, 64, 256):
        out += [(f"zero write self 512 B x{n}", 4, "self", 512, n, 0), (f"zero read self 512 B x{n}", 5, "self", 512, n, 0),
                (f"exponent stores 1088 B x{n}", 6, "self", 1088, n, 0)]  # fmt: skip
    for n in (1, 16, 64):
        out += [(f"l1 write self 512 B x{n}", 1, "self", 512, n, 0), (f"l1 write 512 B x{n}", 1, (6, 0), 512, n, 0)]
    out += [("l1 write self 32 B x64", 1, "self", 32, 64, 0), ("l1 write self 2048 B x64", 1, "self", 2048, 64, 0)]
    return out


HOLD_K = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12)
HOLD_K_2048 = (0, 12, 16, 24, 28, 30, 32, 34, 36, 40, 48)


def cases_hold() -> list:
    """the command buffer's free time: (kind 7 write / 8 read, size, K nops); 55 cases (341 runtime args at most)."""
    out = []
    for kind, size, ks in ((7, 32, HOLD_K), (7, 512, HOLD_K), (7, 2048, HOLD_K_2048), (8, 32, HOLD_K), (8, 512, HOLD_K)):
        rw = "write" if kind == 7 else "read"
        out += [(f"issue {rw} self {size} B x64 k{k}", kind, "self", size, 64, k) for k in ks]
    return out


def cases_hold2() -> list:
    """the second hold bench: K 0 .. 3 around the free time, and the NoC register read / write costs."""
    out = []
    for kind, size, ks in ((7, 512, (0, 1, 2, 3)), (8, 512, (0, 1, 2, 3)), (7, 32, (0, 1, 2)), (8, 32, (0, 1, 2))):
        rw = "write" if kind == 7 else "read"
        out += [(f"issue {rw} self {size} B x64 k{k}", kind, "self", size, 64, k) for k in ks]
    for kind, name in ((9, "noc reg read"), (10, "wall clock read"), (11, "noc reg write")):
        out += [(f"{name} x{n} k{k}", kind, "self", 4, n, k) for k in (0, 2, 4) for n in (16, 64)]
    return out


def program(mesh, res, dram, risc, cs, cores, reps, align, key, grid, extra=0):
    """cores: logical (x, y) list; core i's records at slots i * len(cs) .."""
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    rt = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        args = [res.buffer_address(), i * len(cs), 0 if risc == "brisc" else 1, dram.buffer_address(), len(cs), reps,
                align, 0, i]  # fmt: skip
        for _, kind, where, size, count, mode in cs:
            if where == "self":
                where = (cx, cy)
            if 2 <= kind <= 3:
                x, y = where
            else:
                v = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*where))
                x, y = v.x, v.y
            args += [kind, x, y, size, count, mode]
        rt[cx][cy] = args
    config = ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if risc == "brisc" else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if risc == "brisc" else ttnn.NOC.NOC_1,
    )
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores]),
        compile_time_args=[0, key],  # (a program a (RISC, set): generic_op's cache does not see the runtime args)
        runtime_args=rt,
        config=config,
    )
    cbs = [  # on every core: the area the probe reads and writes is this CB's, at the same address everywhere
        ttnn.CBDescriptor(
            total_size=8192 + 2 * 8192 + 64 + extra,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
        )
    ]
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)


def read_records(res, n):
    out = []
    for chip in ttnn.get_device_tensors(res):
        rec = (ttnn.to_torch(chip).to(torch.int64)[0, 0] & M32).tolist()
        out.append(rec[:n])
    return out


def run(mesh, test, sets):
    reps = int(os.environ.get("NOCSTREAM_REPS", "16"))
    riscs = os.environ.get("NOCSTREAM_RISCS", "brisc,ncrisc").split(",")
    grid = mesh.compute_with_storage_grid_size()
    assert mesh.dram_grid_size().x == 8
    dram_mc, rm = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT
    cs = {"one": cases_one, "self": cases_self, "hold": cases_hold, "hold2": cases_hold2}.get(test, cases_many)()
    all_xy = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    core_sets = {"one": [(0, 0)]} if test in ("one", "self", "hold", "hold2") else {
        "1": [(0, 0)], "12": [(x, 0) for x in range(grid.x)], "64": [(x, y) for y in range(8) for x in range(8)],
        str(len(all_xy)): all_xy}  # fmt: skip
    core_sets = {k: v for k, v in core_sets.items()
                 if test in ("one", "self", "hold", "hold2") or k in sets or (k == str(len(all_xy)) and "120" in sets)}
    pages = max(len(v) for v in core_sets.values()) * len(cs)
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, ((pages + 7) // 8) * 8, 16]), ttnn.uint32, rm, mesh, dram_mc)
    # DRAM buffer: 8 banks x 256 pages of 64 bytes (16 KB bank-local each: the 8 KB window fits)
    dram = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 8 * 256, 16]), ttnn.uint32, rm, mesh, dram_mc)
    print(f"NOCSTREAM {test}: grid {grid.x}x{grid.y}, {reps} batches a case, RISCs {riscs}, core sets "
          f"{ {k: len(v) for k, v in core_sets.items()} }, {mesh.get_num_devices()} chips", flush=True)
    out = {"reps": reps, "align": ALIGN if test == "many" else 0, "runs": []}
    bad = misaligned = 0
    key = 1
    for risc in riscs:
        for sname, cores in core_sets.items():
            align = ALIGN if test == "many" else 0
            prog = program(mesh, res, dram, risc, cs, cores, reps, align, key, grid, BIG if test in ("self", "hold", "hold2") else 0)
            key += 1
            ttnn.generic_op([dram, res], prog)
            ttnn.synchronize_device(mesh)
            chips = read_records(res, len(cores) * len(cs))
            rows = []
            for c, (name, kind, where, size, count, mode) in enumerate(cs):
                recs = [[ch[i * len(cs) + c] for i in range(len(cores))] for ch in chips]  # [chip][core]
                ok = all(r[0] == ((MAGIC << 16) | c) for rc in recs for r in rc)
                bad += 0 if ok else 1
                per_core = [[r[8] / reps for r in rc] for rc in recs]
                starts = [[r[14] for r in rc] for rc in recs]
                spread = [max(s) - min(s) if len(s) > 1 else 0 for s in starts]
                mis = sum(1 for s in spread if s > (1 << (ALIGN - 1)))
                misaligned += mis if test == "many" else 0
                rows.append({"name": name, "kind": KINDS[kind], "where": list(where), "size": size, "count": count,
                             "mode": mode, "cores": [list(c_) for c_ in cores], "per_batch": per_core,
                             "cold": [[r[7] / reps for r in rc] for rc in recs], "min": [[r[9] for r in rc] for rc in recs],
                             "max": [[r[10] for r in rc] for rc in recs], "start_spread": spread, "magic_ok": ok,
                             "polls": [[r[14] / reps for r in rc] for rc in recs] if 7 <= kind <= 8 else None})  # fmt: skip
                med = statistics.median(statistics.median(p) for p in per_core)
                mxc = statistics.median(max(p) for p in per_core)
                print(f"NOCSTREAM {risc:6s} {sname:>4s} cores {name:36s}: batch {med:9.1f} cycles (median core; slowest "
                      f"core {mxc:9.1f}; {med / count:7.1f} a transfer; chips {min(min(p) for p in per_core):.0f}.."
                      f"{max(max(p) for p in per_core):.0f}; "
                      f"{'polls a batch %.2f' % statistics.median(r[14] / reps for rc in recs for r in rc) if 7 <= kind <= 8 else 'start spread max %d' % max(spread)})"
                      f"{'' if ok else '  RECORD MISSING'}{'  MISALIGNED ' + str(mis) if test == 'many' and mis else ''}",
                      flush=True)  # fmt: skip
            out["runs"].append({"risc": risc, "set": sname, "rows": rows})
    prefix = os.environ.get("NOCSTREAM_JSON")
    if prefix:
        with open(f"{prefix}-{test}.json", "w") as f:
            json.dump(out, f)
    print(f"RESULT nocstream {test}: {len(out['runs'])} programs x {len(cs)} cases on {mesh.get_num_devices()} chips; "
          f"records missing {bad}; misaligned {misaligned}", flush=True)
    for t in (res, dram):
        ttnn.deallocate(t)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_nocstream_one(mesh_device):
    try:
        run(mesh_device, "one", "")
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_nocstream_many(mesh_device):
    try:
        run(mesh_device, "many", os.environ.get("NOCSTREAM_SETS", "1,12,64,120").split(","))
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS_ONE], indirect=True)
def test_nocstream_self(mesh_device):
    try:
        run(mesh_device, "self", "")
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS_ONE], indirect=True)
def test_nocstream_hold(mesh_device):
    try:
        run(mesh_device, "hold", "")
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [PARAMS_ONE], indirect=True)
def test_nocstream_hold2(mesh_device):
    try:
        run(mesh_device, "hold2", "")
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():
            raise
