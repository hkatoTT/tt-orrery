"""A core's NoC intake shared by its own reads' responses and other cores' writes into it
(calib/device/files/test_intake_bench.py) on orrery: the captured programs
(kernels/dram_wq_bench.cpp as readers on 4 targets of grid row 1 and as writers into the targets' L1, one program per
reader source / writer NoC / writer place, in the order the test's arms first use them), each arm's runtime arguments
written as the test writes them, each arm run from a booted chip; per arm a reader's mean read (cycles, median over the
4 targets) and a writer's rate (B/c, median over the 4 writers), read back from the cores' L1 records, next to the
device's (the test's IB_JSON: the median over the chips, the reps and the 4 cores).

    PYTHONPATH=. python tools/orrery_intake.py <case dir with dump/> [--device ib.json.gz] [--arms A,B,..] [--set k=v ..]

The last line: the mean |log(orrery / device)| over the rows (a reader row per arm with readers, a writer row per arm
with writers).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle, Program  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

MAGIC = 0xD3A1
M32 = 0xFFFFFFFF
# (as the test: calib/device/files/test_intake_bench.py)
SPAN = 896
TARGETS = [(8, 1), (9, 1), (10, 1), (11, 1)]
WRITERS = {"row": [(4, 1), (5, 1), (6, 1), (7, 1)], "col": [(8, 5), (9, 5), (10, 5), (11, 5)]}
L1_SRC = (0, 1)
READ = {"d1": ("dram", 2, 9, 1, 1, 360), "d8": ("dram", 8, 9, 2, 4, 90), "l1": ("l1", 1, 0, 1, 1, 360),
        "-": (None, 1, 0, 1, 1, 0), "r8": ("land:row", 1, 0, 2, 4, 180), "c8": ("land:col", 1, 0, 2, 4, 180)}
WRITE = {"w8": (8192, 1000), "w2": (2048, 4000), "-": (8192, 0)}
DEFAULT_ARMS = ("d1:-,-:w8:n0:row,d1:w8:n0:row,d1:w8:n1:row,-:w2:n0:row,d1:w2:n0:row,d8:-,d8:w8:n0:row,"
                "l1:-,l1:w8:n0:row,-:w8:n0:col,d1:w8:n0:col,d8:w8:n0:col,l1:w8:n0:col")


def parse_arm(s: str):
    p = s.split(":")
    return p[0], p[1], p[2] if len(p) > 2 else "n0", p[3] if len(p) > 3 else "row"


def shard_of(x: int, y: int) -> int:
    return 12 * y + x


def arm_program(prog: Program, arm) -> Program:
    r, w, _noc, place = arm
    source, rp, step, depth, group, cnt = READ[r]
    wbytes, wcnt = WRITE[w]
    d = copy.deepcopy(prog.d)
    for k in d["kernels"]:
        if k["name"] != "dram_wq_bench":
            continue
        role = k["compile_time_args"][1]
        any_args = next(iter(k["runtime_args"].values()))
        ra = {}
        for key in k["runtime_args"]:
            x, y = (int(v) for v in key.split(","))
            if role == 0:
                i = TARGETS.index((x, y))
                if source and source.startswith("land"):  # (the "land" arms: core i of a writer place's landing page)
                    first = shard_of(*WRITERS[source.split(":")[1]][i]) * 2
                else:
                    first = shard_of(*L1_SRC) * 2 if source == "l1" else i * SPAN
                ra[key] = [any_args[0], first, cnt, rp, step, depth, group, any_args[7], 0]
            else:
                i = WRITERS[place].index((x, y))
                ra[key] = [any_args[0], shard_of(*TARGETS[i]) * 2, wcnt, wbytes, 0, 0, 0, any_args[7], 0, 0]
        k["runtime_args"] = ra
    return Program(prog.path, d, prog.bins)


def src_key(r: str) -> str:
    """the reader's source tensor (one program per tensor: the landing's two places differ only in a runtime arg)"""
    s = READ[r][0] or "dram"
    return "land" if s.startswith("land") else s


def programs_by_key(b: Bundle, arms) -> dict:
    """(reader source, writer NoC, writer place) -> the captured program, in the order the arms first use them"""
    progs = [p for p in b.programs if any(k["name"] == "dram_wq_bench" for k in p.d["kernels"])]
    dev0 = min(p.d.get("device_id", 0) for p in progs)  # (a device run's capture: every chip's; one chip's is enough)
    progs = sorted((p for p in progs if p.d.get("device_id", 0) == dev0), key=lambda p: p.d["program_id"])
    keys = []
    for r, _w, noc, place in arms:
        key = (src_key(r), noc, place)
        if key not in keys:
            keys.append(key)
    assert len(keys) == len(progs), (keys, [p.d["program_id"] for p in progs])
    out = dict(zip(keys, progs))
    for (src, _noc, place), p in out.items():  # (the reader's source and the writers' cores, as the key says)
        ks = {k["compile_time_args"][1]: k for k in p.d["kernels"] if k["name"] == "dram_wq_bench"}
        assert sorted(tuple(int(v) for v in c.split(",")) for c in ks[1]["runtime_args"]) == sorted(WRITERS[place])
        assert (ks[0]["compile_time_args"][2] == 2) == (src == "dram"), (src, ks[0]["compile_time_args"][:4])
    return out


def run_arm(b: Bundle, prog: Program, arm, timing) -> tuple[list, list]:
    p = arm_program(prog, arm)
    res = launch.run_program(b, p, timing, keep_payload=True)
    rec = next(k for k in p.d["kernels"] if k["name"] == "dram_wq_bench")
    rec_addr = next(iter(rec["runtime_args"].values()))[7]
    rd, wr = [], []
    for role, cores in ((0, TARGETS), (1, WRITERS[arm[3]])):
        for c in cores:
            cr = next(x for x in res.cores if x.logical == c)
            v = struct.unpack("<16I", res.run.l1_read(cr.tile, rec_addr, 64))
            if v[0] != (MAGIC << 16) or v[1] != role or not v[4]:
                continue
            dt = (v[3] - v[2]) & M32
            (rd if role == 0 else wr).append(dt / v[4] if role == 0 else WRITE[arm[1]][0] * v[4] / dt)
    return rd, wr


def device_rows(dev: dict) -> dict:
    out = {}
    for e in dev["arms"]:
        dt = (e["t1"] - e["t0"]) & M32
        v = dt / e["count"] if e["role"] == 0 else WRITE[parse_arm(e["arm"])[1]][0] * e["count"] / dt
        out.setdefault((e["arm"], e["role"]), []).append(v)
    return {k: statistics.median(v) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, help="the test's IB_JSON (ib.json.gz)")
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    arms = [parse_arm(s) for s in args.arms.split(",")]
    b = Bundle.load(args.case)
    progs = programs_by_key(b, arms)
    dev = None
    if args.device:
        op = gzip.open if str(args.device).endswith(".gz") else open
        with op(args.device, "rt") as f:
            dev = device_rows(json.load(f))
    logs = []
    print("intake: per arm a reader's mean read (cycles) / a writer's rate (B/c): orrery  device  orrery / device")
    for arm in arms:
        name = ":".join(arm)
        rd, wr = run_arm(b, progs[(src_key(arm[0]), arm[2], arm[3])], arm, timing)
        for role, vals, what, fmt in ((0, rd, "read", "{:.1f}"), (1, wr, "writer", "{:.3f}")):
            if not vals:
                continue
            k = statistics.median(vals)
            cells = [f"{name} {what}", fmt.format(k)]
            if dev and (name, role) in dev:
                d = dev[(name, role)]
                logs.append(abs(math.log(k / d)))
                cells += [fmt.format(d), f"{k / d:.3f}"]
            print("  " + "  ".join(cells), flush=True)
    if logs:
        print(f"mean |log(orrery / device)| {sum(logs) / len(logs):.4f} over {len(logs)} rows")


if __name__ == "__main__":
    main()
