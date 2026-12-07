"""The NoC request path's bench matrix, the write side, on orrery, as tools/orrery_nreq.py for the read side: the
programs of calib/device/files/test_noc_req_matrix2_bench.py (kernels/noc_req_matrix2_bench.cpp; the same record form
from noc_req_matrix3_bench.cpp, rwov_bench.cpp, rawr_bench.cpp, mwr_bench.cpp) as captured without the device (a
program an arm: its kernels' 5th CT arg is the arm's number, their runtime args the first run's), each run from a
booted chip; every kernel's record read back, next to the device's (the test's NREQ_JSON output).

    PYTHONPATH=. python tools/orrery_nreq2.py <case dir with dump/> [--device nreq2.json.gz] [--set k=v ..]
        [--test <bench file>] [--arms a,b] [--json out.json] [--fit] [--cells] [--floor 0.3]

Per arm and kernel: us a kernel (t0 before its first transaction -> t1 after the final barriers), median over cores
(the device's: median over chips, runs and cores), and per phase its issue (from the end of the previous phase) and
its barrier. --fit: one line, the mean |log(orrery / device)| over every cell >= 0.3 us (the whole and every phase's
issue and barrier) and per group (the label's prefix). --cells: the calibration suite's form (a section line, then
one indented row a cell >= --floor us: case, orrery, device).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

MAGIC, MHZ = 0xD3A4, 1350.0
KNAMES = ("noc_req_matrix2_bench", "noc_req_matrix3_bench", "rwov_bench", "rawr_bench", "mwr_bench")  # rwov: matrix3 + a flush / gap  # matrix3 (test_noc_load_bench.py): matrix2 + a bank set
# (--test PATH or NREQ_TEST: another bench file with the same kernel and record, e.g.
# calib/device/files/test_noc_vc_bench.py: the static VC map; a relative path from the repo's root)
_ROOT = Path(__file__).resolve().parents[1]
_T = sys.argv[sys.argv.index("--test") + 1] if "--test" in sys.argv[:-1] else os.environ.get("NREQ_TEST")
TEST = (_ROOT / _T if not Path(_T).is_absolute() else Path(_T)) if _T else _ROOT / "calib/device/files/test_noc_req_matrix2_bench.py"


def arms_of_test() -> list:
    """the test's ARMS (label, [(risc, noc, cores, [phases])]), read from its source"""
    src = TEST.read_text()
    a = src.index("\nARMS = [")
    b = src.index("\n]\n", a)
    env = {"DR": 0, "LR": 1, "DW": 2, "LW": 3, "AT": 4, "RW": 5, "RB": 1, "WB": 2, "AB": 4, "PB": 8,
           "P": lambda k, c, n, bar=0, vc=None, stride=1, shared=False, posted=False, corebank=False, **kw: (k, c, n, bar),
           "K": lambda risc, noc, cores, phases, to=None: (risc, noc, phases)}
    exec(src[a:b + 3], env)  # noqa: S102 (our own test file)
    return env["ARMS"]


ARMS = arms_of_test()
LABELS = [a[0] for a in ARMS]


def med(v):
    return statistics.median(v) if v else float("nan")


def programs(b):
    out = {}
    for p in sorted(b.programs, key=lambda p: int(p.d["program_id"])):
        k = next((k for k in p.d["kernels"] if k["name"] in KNAMES), None)
        if k is None:
            continue
        a = int(k["compile_time_args"][4])
        if a < len(LABELS) and LABELS[a] not in out:
            out[LABELS[a]] = p
    return out


def cells_of(recs_by_k, kerns) -> dict:
    """recs_by_k[k] = [(whole, [(t_issue, t_bar or -1)] per phase)] in cycles -> {k: {"whole": us, "ph": [(issue,
    bar)]}} medians (the issue from the end of the previous phase)"""
    out = {}
    for k, (_risc, _noc, phases) in enumerate(kerns):
        rs = recs_by_k.get(k, [])
        whole = [r[0] / MHZ for r in rs]
        ph = []
        for i in range(len(phases)):
            iss, bar = [], []
            for _w, pp in rs:
                prev = 0 if i == 0 else (pp[i - 1][1] if pp[i - 1][1] >= 0 else pp[i - 1][0])
                iss.append((pp[i][0] - prev) / MHZ)
                if pp[i][1] >= 0:
                    bar.append((pp[i][1] - pp[i][0]) / MHZ)
            ph.append((med(iss), med(bar) if bar else None))
        out[k] = {"whole": med(whole), "max": max(whole) if whole else float("nan"), "ph": ph, "n": len(rs)}
    return out


def run_arm(b, prog, timing, kerns) -> dict:
    res = launch.run_program(b, prog, timing, keep_payload=True)
    ra = {}  # (risc, "x,y") -> runtime args
    for k in prog.d["kernels"]:
        if k["name"] in KNAMES:
            risc = int(k["compile_time_args"][5])
            for c, v in k["runtime_args"].items():
                ra[(risc, c)] = v
    by_k = {}
    for cr in res.cores:
        for risc in (0, 1):
            args = ra.get((risc, f"{cr.logical[0]},{cr.logical[1]}"))
            if not args:
                continue
            rec, slot = int(args[0]), int(args[1])
            w = struct.unpack_from("<16I", res.run.l1_read(cr.tile, rec + 128 * slot + 64 * risc, 64))
            if w[0] != (MAGIC << 16) | slot or not 0 <= w[14] < len(kerns):
                continue
            rel = lambda v: ((v - w[2]) & 0xFFFFFFFF) if v else -1  # noqa: E731
            pp = [(rel(w[4 + 2 * i]), rel(w[5 + 2 * i])) for i in range(w[1])]
            by_k.setdefault(w[14], []).append(((w[3] - w[2]) & 0xFFFFFFFF, pp))
    out = cells_of(by_k, kerns)
    out["diag"] = len(getattr(res, "diag", {}) or {})
    return out


def device_arm(dev, arm, kerns) -> dict | None:
    row = next((r for r in dev["rows"] if r["arm"] == arm), None)
    if row is None:
        return None
    by_k = {}
    for recs in row["chips"]:
        for r in recs:
            by_k.setdefault(r[1], []).append((r[4], r[5]))
    return cells_of(by_k, kerns)


def pairs(k, d):
    """(label suffix, orrery, device) for every cell"""
    out = [("whole", k["whole"], d["whole"])]
    for i, ((ki, kb), (di, db)) in enumerate(zip(k["ph"], d["ph"])):
        out.append((f"p{i}.issue", ki, di))
        if kb is not None and db is not None:
            out.append((f"p{i}.bar", kb, db))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--test", help="the bench file whose ARMS to read (read at import; default test_noc_req_matrix2_bench.py)")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--arms", default=",".join(LABELS))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--floor", type=float, default=0.3)
    ap.add_argument("--cells", action="store_true")
    a = ap.parse_args()
    timing = default_timing()
    for kv in a.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(a.device, "rt")) if a.device else None
    b = Bundle.load(a.case)
    progs = programs(b)
    out, logs, groups = {}, [], {}
    if a.cells:
        print("nreq2 (us a kernel; orrery, device)")
    for arm in a.arms.split(","):
        kerns = ARMS[LABELS.index(arm)][1]
        if arm not in progs:
            print(f"  {arm:16s} no captured program")
            continue
        k = run_arm(b, progs[arm], timing, kerns)
        out[arm] = k
        d = device_arm(dev, arm, kerns) if dev else None
        for kk, (risc, noc, phases) in enumerate(kerns):
            kc = k.get(kk)
            if kc is None:
                print(f"  {arm:16s} k{kk} r{risc}n{noc}: no records")
                continue
            dc = d.get(kk) if d else None
            cells = [("whole", kc["whole"], dc["whole"] if dc else None)]
            for i, (ki, kb) in enumerate(kc["ph"]):
                cells.append((f"i{i}", ki, dc["ph"][i][0] if dc else None))
                if kb is not None:
                    cells.append((f"b{i}", kb, dc["ph"][i][1] if dc else None))
            txt = "  ".join(f"{n} {kv:7.3f}" + (f"/{dv:7.3f}" if dv is not None else "") for n, kv, dv in cells)
            if a.cells:
                for n, kv, dv in cells:
                    if dv is not None and dv >= a.floor:
                        print(f"  {arm} k{kk}r{risc}n{noc} {n}  {kv:.3f}  {dv:.3f}")
            elif not a.fit:
                print(f"  {arm:16s} k{kk} r{risc}n{noc} {txt}   (n {kc['n']}, diag {k['diag']})", flush=True)
            for n, kv, dv in cells:
                if dv is not None and kv > 0 and dv >= a.floor:
                    lg = abs(math.log(kv / dv))
                    logs.append(lg)
                    groups.setdefault(arm.split("_")[0], []).append(lg)
    if logs:
        print(f"FIT mean |log| {statistics.mean(logs):.4f} over {len(logs)} cells; " +
              ", ".join(f"{g} {statistics.mean(v):.4f} ({len(v)})" for g, v in sorted(groups.items())))  # fmt: skip
    if a.json:
        a.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
