"""One core's lone DRAM reads beside flood cores reading every bank (calib/device/files/test_dprobe_bench.py) on
orrery: the captured programs (kernels/dram_probe_bench.cpp readers: one probe core + F flood cores, one program per
core set), each arm's runtime arguments written as the test writes them (the flood depth / burst, the probe's delay and
every run's pages: run i reads pages shifted by its slot i, as on the device), each run from a booted chip. Rows: a
steady arm's probe mean read (cycles) and a flood core's rate (B/c), median over its runs; a burst arm's probe read and
a flood core's burst (cycles) for each run apart (the run's bank decides whether the probe meets the flood's queue),
next to the device's (the test's DP_JSON: median over the chips).

    PYTHONPATH=. python tools/orrery_dprobe.py <case dir with dump/> [--device dp.json.gz] [--arms A,..] [--set k=v ..]
        [--reps N] [--reps-b N]   the runs of a steady arm / a burst arm where --device does not give them (2 / 4)

(The flood place M = mHC's start: the 32 slice places' bursts + the 80 write-core places' 4 reads each.)

The last line: the mean |log(orrery / device)| over the rows.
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
PAGE = 1088
SPAN = 896
PROBE_COUNT, FLOOD_COUNT, PROBE_FIRST = 120, 2400, 70000
FLOODS = {"-": [], "W80": [(x, y) for y in range(4, 10) for x in range(12)] + [(x, y) for y in range(4) for x in (10, 11)],
          "F8": [(x, 0) for x in range(1, 9)], "F32": [(x, y) for y in range(4) for x in range(1, 9)],
          "F64": [(x, y) for y in range(8) for x in range(1, 9)]}
# M: mHC's start: the 32 slice places burst b each, the 80 write-core places 4 reads each
FLOODS["M"] = FLOODS["F32"] + FLOODS["W80"]
PROBES = {"Pm": (0, 0), "Pe": (9, 0), "Pw": (0, 6), "Pr": (0, 4)}
DEFAULT_ARMS = ("-:Pm,F32D1:Pm,F32D4:Pm,F32D8:Pm,F64D4:Pm,F8D4:Pm,F32D4:Pe,F32D4:Pw,"
                "-:Pm@400,F32B16:Pm@0,F32B16:Pm@400,F32B16:Pm@1200,F32B4:Pm@400,F32B16:Pe@400,F32B16:Pw@400,F64B16:Pm@400")


def parse_arm(s: str):
    f, p = s.split(":")
    delay = None
    if "@" in p:
        p, d = p.split("@")
        delay = int(d)
    if f == "-":
        return "-", "", 0, p, delay
    kind = "B" if "B" in f else "D"
    n, v = f.split(kind)
    return n, kind, int(v), p, delay


def arm_name(arm) -> str:
    fl, kind, v, p, delay = arm
    return ("-" if fl == "-" else f"{fl}{kind}{v}") + ":" + p + ("" if delay is None else f"@{delay}")


def cores_of(arm):
    return [PROBES[arm[3]]] + FLOODS[arm[0]]


def arm_program(prog: Program, arm, slot: int = 0) -> Program:
    d = copy.deepcopy(prog.d)
    for k in d["kernels"]:
        if k["name"] != "dram_probe_bench":
            continue
        any_args = next(iter(k["runtime_args"].values()))
        ra = {}
        floods = FLOODS[arm[0]]
        for key in k["runtime_args"]:
            x, y = (int(v) for v in key.split(","))
            if (x, y) == PROBES[arm[3]]:
                ra[key] = [any_args[0], PROBE_FIRST + 9 * slot, PROBE_COUNT if arm[4] is None else 1, 2, 9, 1, 1,
                           any_args[7], 0, arm[4] or 0]
            else:
                i = floods.index((x, y))
                bv = 4 if arm[0] == "M" and (x, y) not in FLOODS["F32"] else arm[2]  # (M: the write-core places 4)
                dep, grp = (bv, 1) if arm[1] == "D" else (min(bv, 8), (bv + 7) // 8)
                ra[key] = [any_args[0], i * SPAN + 16 * 9 * slot, FLOOD_COUNT if arm[1] == "D" else bv, 2, 9, dep,
                           grp, any_args[7], 0, 0]
        k["runtime_args"] = ra
    return Program(prog.path, d, prog.bins)


def programs_by_cores(b: Bundle) -> dict:
    progs = [p for p in b.programs if any(k["name"] == "dram_probe_bench" for k in p.d["kernels"])]
    dev0 = min(p.d.get("device_id", 0) for p in progs)
    out = {}
    for p in progs:
        if p.d.get("device_id", 0) != dev0:
            continue
        k = next(k for k in p.d["kernels"] if k["name"] == "dram_probe_bench")
        key = tuple(sorted(tuple(int(v) for v in c.split(",")) for c in k["runtime_args"]))
        out.setdefault(key, p)
    return out


def run_arm(b: Bundle, prog: Program, arm, timing, slot: int = 0):
    p = arm_program(prog, arm, slot)
    res = launch.run_program(b, p, timing, keep_payload=True)
    k = next(k for k in p.d["kernels"] if k["name"] == "dram_probe_bench")
    rec_addr = next(iter(k["runtime_args"].values()))[7]
    probe, fl = [], []
    for c in cores_of(arm):
        cr = next(x for x in res.cores if x.logical == c)
        v = struct.unpack("<16I", res.run.l1_read(cr.tile, rec_addr, 64))
        if v[0] != (MAGIC << 16) or v[1] != 0 or not v[4]:
            continue
        dt = (v[3] - v[2]) & M32
        if c == PROBES[arm[3]]:
            probe.append(dt / v[4])
        else:
            fl.append(2 * PAGE * v[4] / dt if arm[1] == "D" else dt)
    return probe, fl



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--arms", default=None, help="default: the device run's arms (--device), else DEFAULT_ARMS")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--reps-b", type=int, default=4)
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev_raw = None
    if args.device:
        op = gzip.open if str(args.device).endswith(".gz") else open
        with op(args.device, "rt") as f:
            dev_raw = json.load(f)["arms"]
    names = args.arms.split(",") if args.arms else None
    nreps = {}
    if names is None and dev_raw is not None:  # (the device run's arms and runs, in its order: its slots)
        names = []
        for e in dev_raw:
            if e["arm"] not in names:
                names.append(e["arm"])
            nreps.setdefault(e["arm"], set()).add(e["rep"])
    if names is None:
        names = DEFAULT_ARMS.split(",")
    arms = [parse_arm(s) for s in names]
    b = Bundle.load(args.case)
    progs = programs_by_cores(b)
    logs = []
    print("dprobe: steady arms (median over runs) and burst arms run by run: orrery  device  orrery / device")
    slot = -1
    for arm in arms:
        name = arm_name(arm)
        prog = progs[tuple(sorted(cores_of(arm)))]
        pr, fl, runs = [], [], []
        n_runs = len(nreps[name]) if name in nreps else (args.reps if arm[4] is None else args.reps_b)
        for _ in range(n_runs):  # (the device's slots: their pages)
            slot += 1
            a, b_ = run_arm(b, prog, arm, timing, slot)
            pr += a
            fl += b_
            runs.append((slot, a, b_))
        rows = []
        if arm[4] is None:
            rows.append((f"{name}_probe", pr, 0, None, "{:.0f}"))
            if fl:
                rows.append((f"{name}_flood", fl, 1, None, "{:.2f}"))
        else:
            for i, (s, a, b_) in enumerate(runs):
                rows.append((f"{name}#{s}_probe", a, 0, i, "{:.0f}"))
                if b_:
                    rows.append((f"{name}#{s}_burst", b_, 1, i, "{:.0f}"))
        for label, vals, role, run_i, fmt in rows:
            if not vals:
                continue
            k = statistics.median(vals)
            cells = [label, fmt.format(k)]
            d = None
            if dev_raw is not None:
                dv = [e for e in dev_raw if e["arm"] == name and e["role"] == role]
                if run_i is not None:
                    reps = sorted({e["rep"] for e in dv})
                    dv = [e for e in dv if run_i < len(reps) and e["rep"] == reps[run_i]]
                vs = [(((e["t1"] - e["t0"]) & M32) / e["count"] if role == 0 else
                       (2 * PAGE * e["count"] / ((e["t1"] - e["t0"]) & M32) if arm[1] == "D" else (e["t1"] - e["t0"]) & M32))
                      for e in dv]
                d = statistics.median(vs) if vs else None
            if d:
                logs.append(abs(math.log(k / d)))
                cells += [fmt.format(d), f"{k / d:.3f}"]
            print("  " + "  ".join(cells), flush=True)
    if logs:
        print(f"mean |log(orrery / device)| {sum(logs) / len(logs):.4f} over {len(logs)} rows")

if __name__ == "__main__":
    main()
