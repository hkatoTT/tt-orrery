"""DRAM reads first, then small reads from other cores' L1, on orrery (a KDA reader's pattern: its issue stalls against
its barrier): the programs of calib/device/files/test_l1_dram_first_bench.py (kernels/l1_dram_first_bench.cpp) as
captured without the device (a program an arm: its CT args' 5th is the arm's number, its runtime args are the first
run's), each run from a booted chip; every reader's record read back, next to the device's (the test's L1DF_JSON
output). As tools/orrery_l1sr.py.

    PYTHONPATH=. python tools/orrery_l1df.py <case dir with dump/> [--device l1df.json.gz] [--set k=v ..]
        [--arms a,b] [--cells] [--json out.json] [--rows]

Per arm: a reader's us (t0 before its first read -> t1 after the last barrier): the median over readers and the
slowest reader (the device's: median over chips and runs of each run's median / slowest), the DRAM reads' issue (t0
-> the last DRAM read issued) and the L1 reads' issue (from the DRAM issue's end, or the DRAM barrier's end in mode 2,
to the last L1 read issued). --rows: the L1 issue and the whole per logical row (y) of the readers (logical y 0
= NoC 0's row 2).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

MAGIC, MHZ = 0xD3A2, 1350.0
KNAME = "l1_dram_first_bench"
LABELS = ["tm4", "tm4_d", "tm4_db", "pm4", "pm4_d", "d18", "tm4_d6", "tm4_d36", "tm4_h", "tm4_hd"]  # the test's ARMS in
# order (the CT arg is the index)


def med(v):
    return statistics.median(v) if v else float("nan")


def programs(b):
    """arm label -> captured program (the kernel's last CT arg is the arm's index)"""
    out = {}
    for p in sorted(b.programs, key=lambda p: int(p.d["program_id"])):
        k = next((k for k in p.d["kernels"] if k["name"] == KNAME), None)
        if k is None:
            continue
        a = int(k["compile_time_args"][4])
        if a < len(LABELS) and LABELS[a] not in out:
            out[LABELS[a]] = p
    return out


def run_arm(b, prog, timing) -> dict:
    res = launch.run_program(b, prog, timing, keep_payload=True)
    ra = {}
    for k in prog.d["kernels"]:
        if k["name"] == KNAME:
            ra.update(k["runtime_args"])
    rows = []
    for cr in res.cores:
        args = ra.get(f"{cr.logical[0]},{cr.logical[1]}")
        if not args:
            continue
        rec, slot = int(args[0]), int(args[1])
        w = struct.unpack_from("<16I", res.run.l1_read(cr.tile, rec + 64 * slot, 64))
        if w[0] != (MAGIC << 16) | slot:
            continue
        dd = (w[7] - w[2]) & 0xFFFFFFFF
        start = ((w[8] - w[2]) & 0xFFFFFFFF) if w[8] else dd
        rows.append(((w[3] - w[2]) & 0xFFFFFFFF, ((w[4] - w[2]) & 0xFFFFFFFF) - start, dd, cr.logical[1]))
    t = [r[0] / MHZ for r in rows]
    by_y = {}
    for r in rows:
        by_y.setdefault(r[3], []).append(r)
    return {"n": len(rows), "diag": len(getattr(res, "diag", {}) or {}), "med": med(t), "slow": max(t) if t else float("nan"),
            "issue": med([r[1] / MHZ for r in rows]), "dram": med([r[2] / MHZ for r in rows]),
            "rows": {y: (med([r[1] / MHZ for r in v]), med([r[0] / MHZ for r in v])) for y, v in sorted(by_y.items())}}


def device_arm(dev, arm) -> dict | None:
    row = next((r for r in dev["rows"] if r["arm"] == arm), None)
    if row is None:
        return None
    meds, slows, issues, drams, by_y = [], [], [], [], {}
    for recs in row["chips"]:
        for r in range(dev["runs"]):
            v = [x for x in recs if x[0] == r]
            if v:
                meds.append(med([x[3] / MHZ for x in v]))
                slows.append(max(x[3] / MHZ for x in v))
                issues.append(med([(x[4] - (x[7] if x[7] >= 0 else x[6])) / MHZ for x in v]))
                drams.append(med([x[6] / MHZ for x in v]))
                for x in v:
                    by_y.setdefault(x[2], []).append(x)
    rows = {y: (med([(x[4] - (x[7] if x[7] >= 0 else x[6])) / MHZ for x in v]), med([x[3] / MHZ for x in v]))
            for y, v in sorted(by_y.items())}
    return {"n": len(meds), "med": med(meds), "slow": med(slows), "issue": med(issues), "dram": med(drams), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--arms", default=",".join(LABELS))
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--rows", action="store_true")
    a = ap.parse_args()
    timing = default_timing()
    for kv in a.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(a.device, "rt")) if a.device else None
    b = Bundle.load(a.case)
    progs = programs(b)
    out = {}
    print("l1df (us a reader; orrery, device)" if a.cells else
          f"arm        median   slowest   L1 issue   DRAM issue   {'(orrery / device)' if dev else '(orrery)'}")
    for arm in a.arms.split(","):
        if arm not in progs:
            print(f"  {arm:9s} no captured program")
            continue
        k = run_arm(b, progs[arm], timing)
        out[arm] = k
        d = device_arm(dev, arm) if dev else None
        if a.cells:
            if d:
                for what in ("med", "slow"):
                    print(f"  {arm} {what}  {k[what]:.3f}  {d[what]:.3f}")
            continue
        two = lambda f: f"{k[f]:7.3f}" + (f"/{d[f]:7.3f} ({k[f] / d[f]:.2f})" if d else "")  # noqa: E731
        print(f"  {arm:9s} {two('med')}  {two('slow')}  {two('issue')}  {two('dram')}   readers {k['n']}, diagnostics "
              f"{k['diag']}", flush=True)  # fmt: skip
        if a.rows:
            for y, (ki, kt) in k["rows"].items():
                dv = d["rows"].get(y) if d else None
                print(f"      y{y:<3d} L1 issue {ki:7.3f}" + (f"/{dv[0]:7.3f}" if dv else "") + f"  whole {kt:7.3f}"
                      + (f"/{dv[1]:7.3f}" if dv else ""))  # fmt: skip
    if a.json:
        a.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
