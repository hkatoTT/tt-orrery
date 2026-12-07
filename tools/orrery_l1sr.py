"""Small reads from other cores' L1 by the tile layout of their source, on orrery (a source hot spot; a KDA reader's
small reads): the programs of calib/device/files/test_l1_small_read_bench.py (kernels/l1_small_read_bench.cpp) as
captured without the device (a program an arm: its CT args end with the arm's number, its runtime args are the first
run's), each run from a booted chip; every reader's record read back, next to the device's (the test's L1SR_JSON
output, l1sr.json.gz).

    PYTHONPATH=. python tools/orrery_l1sr.py <case dir with dump/> [--device l1sr.json.gz] [--set k=v ..]
        [--arms a,b] [--cells] [--json out.json]

Per arm: a reader's us (t0 before its first read -> t1 after the barrier): the median over readers and the slowest
reader (the device's: median over chips and runs of each run's median / slowest), and the issue's us (t0 -> the last
read issued). --cells: rows for the calibration suite (a section line, then "  <arm> <what>  <orrery>  <device>").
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
KNAME = "l1_small_read_bench"
LABELS = ["pm2", "pm2s", "tm2", "pm2_t8", "pm2s_t8", "tm2_t8", "pm2_dis", "tm2_dis", "pm4", "tm4", "pm1", "tm1",
          "pm2_pt", "tm2_pt", "pm2_n1", "tm2_n1",
          "pm2_t4", "tm2_t4", "pm2_t16", "tm2_t16", "pm2m_t8", "pm4m_t8", "pm2_t8_mix", "tm2_t8_mix", "tm2_t8_r24",
          "tm2_t8_n1"]  # the test's ARMS in order (the CT arg is the index); set b from pm2_t4 on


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
        rows.append(((w[3] - w[2]) & 0xFFFFFFFF, (w[4] - w[2]) & 0xFFFFFFFF))
    t = [r[0] / MHZ for r in rows]
    return {"n": len(rows), "diag": len(getattr(res, "diag", {}) or {}), "med": med(t), "slow": max(t) if t else float("nan"),
            "issue": med([r[1] / MHZ for r in rows])}


def device_arm(dev, arm) -> dict | None:
    row = next((r for r in dev["rows"] if r["arm"] == arm), None)
    if row is None:
        return None
    meds, slows, issues = [], [], []
    for recs in row["chips"]:
        for r in range(dev["runs"]):
            v = [x for x in recs if x[0] == r]
            if v:
                meds.append(med([x[3] / MHZ for x in v]))
                slows.append(max(x[3] / MHZ for x in v))
                issues.append(med([x[4] / MHZ for x in v]))
    return {"n": len(meds), "med": med(meds), "slow": med(slows), "issue": med(issues)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--arms", default=",".join(LABELS))
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    timing = default_timing()
    for kv in a.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(a.device, "rt")) if a.device else None
    b = Bundle.load(a.case)
    progs = programs(b)
    out = {}
    print("l1sr (us a reader; orrery, device)" if a.cells else
          f"arm        median   slowest   issue   {'(orrery / device)' if dev else '(orrery)'}")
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
        print(f"  {arm:9s} {two('med')}  {two('slow')}  {two('issue')}   readers {k['n']}, diagnostics {k['diag']}",
              flush=True)
    if a.json:
        a.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
