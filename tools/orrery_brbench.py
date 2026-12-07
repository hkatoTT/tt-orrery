"""The RISC-V branch bench on orrery (the calibration target of rv_bp): the programs of
calib/device/files/test_brbench.py (BRISC, NCRISC, TRISC 0 / 1 / 2; kernels/brbench_{dm,cmp}.cpp, cases in
kernels/brbench_cases.h) as captured without the device (the same binaries as the device run), each run from a booted
chip; each case's cycles a unit read back from the core's L1 records (the kernel times itself on the wall clock, which
orrery gives as its cycle count), next to the device's (the test's BRB_JSON output, brbench.json: the median over the
chips).

    PYTHONPATH=. python tools/orrery_brbench.py <case dir with dump/> [--device brbench.json] [--set k=v ..]
        [--riscs brisc,ncrisc,trisc0,trisc1,trisc2]   the RISCs to run (default all five)
        [--fit]   a grid over rv_bp (0 / 1 / 2), rv_bp_miss, rv_bp_entries and cpi.branch_taken: the error of each
                  (the mean |log(orrery / device)| over every RISC's cases), the best few printed

A unit is one block of 8 (sites: one site); the result (the branches not taken) is printed beside, to check against
the device's.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

RISCS = ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]
MAGIC = 0xB4B4


def records(bundle: Bundle, prog, timing: dict) -> tuple[str, list[dict]]:
    """-> (the RISC, one record a case: op, mode, arg, units, cold / warm cycles, value)."""
    k = next(k for k in prog.d["kernels"] if k["name"].startswith("brbench"))
    core_key, args = next(iter(k["runtime_args"].items()))
    core = tuple(int(v) for v in core_key.split(","))
    rec, base, risc, iters, n = args[:5]
    cases = [tuple(args[5 + 3 * c : 8 + 3 * c]) for c in range(n)]
    res = launch.run_program(bundle, prog, timing, keep_payload=True)
    cr = next(c for c in res.cores if c.logical == core)
    raw = res.run.l1_read(cr.tile, rec + 64 * base, 64 * n)
    out = []
    for c in range(n):
        w = struct.unpack_from("<16I", raw, 64 * c)
        assert w[0] == (MAGIC << 16) | c, f"{RISCS[risc]} case {c}: no record ({w[0]:#x})"
        op, mode, arg = cases[c]
        units = iters * (mode if op in (3, 6) else 8)
        out.append({"op": op, "mode": mode, "arg": arg, "units": units, "cold": w[6] / units, "warm": w[7] / units,
                    "value": w[8]})
    return RISCS[risc], out


def run_all(bundle, progs, timing) -> dict:
    return dict(records(bundle, p, timing) for p in progs)


def error(ks: dict, dev: dict) -> tuple[float, int]:
    s, n = 0.0, 0
    for risc, rows in ks.items():
        if risc not in dev["riscs"]:
            continue
        for r, d in zip(rows, dev["riscs"][risc]["rows"]):
            s += abs(math.log(r["warm"] / statistics.median(d["unit_warm"])))
            n += 1
    return s / max(n, 1), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--riscs", default=",".join(RISCS))
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    want = args.riscs.split(",")
    progs = []
    for p in b.programs:
        k = [k for k in p.d["kernels"] if k["name"].startswith("brbench")]
        if not k:
            continue
        risc = RISCS[next(iter(k[0]["runtime_args"].values()))[2]]
        if risc in want:
            progs.append(p)
    if args.fit:
        assert dev, "--fit needs --device"
        rows = []
        for mode, miss, ent, taken in itertools.product((0, 1, 2), range(0, 9), (16, 64, 256), (1, 2, 3)):
            if mode == 0 and (miss or ent != 64):
                continue
            if mode == 1 and ent != 64:
                continue
            t = dict(timing, **{"rv_bp": mode, "rv_bp_miss": miss, "rv_bp_entries": ent, "cpi.branch_taken": taken})
            e, n = error(run_all(b, progs, t), dev)
            rows.append((e, mode, miss, ent, taken))
            print(f"  fit rv_bp {mode} miss {miss} entries {ent} branch_taken {taken}: mean |log| {e:.4f} ({n} cases)",
                  flush=True)
        rows.sort()
        print("best:", rows[:8])
        return
    ks = run_all(b, progs, timing)
    print(f"timing: rv_bp {timing.get('rv_bp')} miss {timing.get('rv_bp_miss')} entries {timing.get('rv_bp_entries')} "
          f"cpi.branch {timing.get('cpi.branch')} branch_taken {timing.get('cpi.branch_taken')} jump {timing.get('cpi.jump')}")
    for risc, rows in ks.items():
        drows = dev["riscs"][risc]["rows"] if dev and risc in dev["riscs"] else None
        print(f"{risc}:  {'case':20s} {'orrery':>8s} {'device':>8s} {'k/d':>6s} {'value':>6s}")
        for c, r in enumerate(rows):
            name = drows[c]["name"] if drows else f"op {r['op']} mode {r['mode']} arg {r['arg']:#x}"
            line = f"  {name:24s} {r['warm']:8.3f}"
            if drows:
                du = statistics.median(drows[c]["unit_warm"])
                line += f" {du:8.3f} {r['warm'] / du:6.2f}"
            print(line + f" {r['value']:6d}")
    if dev:
        print("mean |log(orrery / device)| %.4f over %d cases" % error(ks, dev))


if __name__ == "__main__":
    main()
