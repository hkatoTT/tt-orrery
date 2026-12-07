"""A chain of dependent DRAM reads under a read load of a given depth, on orrery: the programs of
calib/device/files/test_dram_chain_bench.py as captured without the device (one program a kernel shape; the arms that
differ only in runtime args share it, matched here by their cores and the chain readers' RISC), each arm's runtime
args made here as the test makes them, each run from a booted chip; every core's record read back, next to the
device's (the test's DRAM_CHAIN_JSON output).

    PYTHONPATH=. python tools/orrery_dramchain.py <case dir with dump/> [--device dramchain.json.gz]
        [--set k=v ..] [--arms a,b] [--json out.json] [--set-name c|w] [--cells]

--set-name picks the test's arm set (c: chain readers, the default; w: chain writers, DRAM_CHAIN_SET=w on the device).

Per arm: the chain readers' ns a read (median over cores, orrery / device) with the top-row and bottom-row cores apart,
and the load readers' us by grid row (first / middle / last row).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle, Program  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

BANKS, G_X0, G_X, G_SPAN, MAGIC, MHZ = 8, 4, 8, 896, 0xD3A1, 1350.0
C_CORES = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 9), (1, 9), (2, 9), (3, 9)]
C_COUNT, C_FIRST = 96, 96000
ARMS = {  # (the test's) name: (G: None or (rows, pages, depth, group, count), C: None or noc)
    "c": (None, 0),
    "g1c": ((8, 1, 1, 1, 600), 0),
    "g2c": ((8, 1, 2, 1, 1200), 0),
    "g4c": ((8, 1, 4, 1, 2400), 0),
    "g16c": ((8, 1, 4, 4, 2400), 0),
    "h16c": ((4, 1, 4, 4, 2400), 0),
    "q16c": ((2, 1, 4, 4, 2400), 0),
    "g16cn1": ((8, 1, 4, 4, 2400), 1),
    "g8pc": ((8, 8, 2, 4, 180), 0),
    "g16": ((8, 1, 4, 4, 2400), None),
    "g1": ((8, 1, 1, 1, 600), None),
}
# set w (DRAM_CHAIN_SET=w): chain writers on the C cores (BRISC, NoC 0 or 1), 64 acked 1-page writes into
# their own bank; name: (G, W noc)
W_COUNT, PAGE = 64, 1088
ARMS_W = {
    "w": (None, 0),
    "g1w": ((8, 1, 1, 1, 600), 0),
    "g2w": ((8, 1, 2, 1, 1200), 0),
    "g4w": ((8, 1, 4, 1, 2400), 0),
    "g16w": ((8, 1, 4, 4, 2400), 0),
    "h16w": ((4, 1, 4, 4, 2400), 0),
    "g16wn1": ((8, 1, 4, 4, 2400), 1),
    "g8pw": ((8, 8, 2, 4, 180), 0),
}
ARMS_C = ARMS
WSET = "--set-name" not in sys.argv and os.environ.get("DRAM_CHAIN_SET", "c") == "w"
if "--set-name" in sys.argv:  # (the suite: the set from the data file, not the environment)
    WSET = sys.argv[sys.argv.index("--set-name") + 1] == "w"
if WSET:
    ARMS = ARMS_W


def cores_of(arm):
    g, cn = ARMS[arm]
    gs = frozenset((G_X0 + x, y) for y in range(g[0]) for x in range(G_X)) if g else frozenset()
    cs = frozenset(C_CORES) if cn is not None else frozenset()
    return gs, cs, (cn if cn is not None else -1)


def _risc(k) -> int:
    return int(k["binaries"][0]["processor_index"]) if k.get("binaries") else -1


def prog_cores(prog):
    """(load cores, chain cores): the chain RISC is not in the key (set w's NoC 0 / NoC 1 writers share it; assign()
    takes the captured programs in the test's order)"""
    gs, cs = frozenset(), frozenset()
    for k in prog.d["kernels"]:
        if k["name"] != "dram_wq_bench":
            continue
        s = frozenset(tuple(int(v) for v in c.split(",")) for c in k["runtime_args"])
        if s & frozenset(C_CORES):
            cs = s
        else:
            gs = s
    return gs, cs


def assign(progs):
    """arm -> captured program: the arms in the test's order, a new (cores, chain noc) the next unused captured program
    (in program id order) with those cores"""
    progs = sorted(progs, key=lambda p: int(p.d["program_id"]))
    used, by_key, out = set(), {}, {}
    for arm in ARMS:
        gs, cs, cn = cores_of(arm)
        if (gs, cs, cn) not in by_key:
            i = next((i for i, p in enumerate(progs) if i not in used and prog_cores(p) == (gs, cs)), None)
            if i is None:
                continue
            used.add(i)
            by_key[(gs, cs, cn)] = progs[i]
        out[arm] = by_key[(gs, cs, cn)]
    return out


def arm_program(prog, arm: str, slot: int) -> Program:
    g, _ = ARMS[arm]
    d = copy.deepcopy(prog.d)
    for k in d["kernels"]:
        if k["name"] != "dram_wq_bench":
            continue
        any_args = next(iter(k["runtime_args"].values()))
        addr, rec = any_args[0], any_args[7]
        ra = {}
        for key in k["runtime_args"]:
            x, y = (int(v) for v in key.split(","))
            if (x, y) in C_CORES and k["compile_time_args"][1] == 1:
                ra[key] = [addr, C_FIRST + C_CORES.index((x, y)), W_COUNT, PAGE, BANKS, 0, 1, rec, slot, 0]
            elif (x, y) in C_CORES:
                ra[key] = [addr, C_FIRST + C_CORES.index((x, y)), C_COUNT, 1, BANKS, 1, 1, rec, slot]
            else:
                i = y * G_X + (x - G_X0)
                ra[key] = [addr, i * G_SPAN, g[4], g[1], 9, g[2], g[3], rec, slot]
        k["runtime_args"] = ra
    return Program(prog.path, d, prog.bins)


def summarize(rows) -> dict:
    """rows: (x, y, kind, cycles, count, latency sum, bursts) -> {'c': {(x,y): [ns a read / write]}, 'g': {y: [us]}}"""
    out = {"c": {}, "g": {}}
    for x, y, kind, dt, cnt, lat, nb in rows:
        if kind == 2:
            out["c"].setdefault((x, y), []).append(lat / max(1, nb) / MHZ * 1000.0)
        elif kind:
            out["c"].setdefault((x, y), []).append(dt / max(1, cnt) / MHZ * 1000.0)
        else:
            out["g"].setdefault(y, []).append(dt / MHZ)
    return out


def run_arm(b, prog, arm, timing) -> dict:
    slot = 3 * list(ARMS).index(arm)
    p2 = arm_program(prog, arm, slot)
    res = launch.run_program(b, p2, timing, keep_payload=True)
    rec = next(iter(next(k for k in p2.d["kernels"] if k["name"] == "dram_wq_bench")["runtime_args"].values()))[7]
    rows = []
    for cr in res.cores:
        w = struct.unpack_from("<16I", res.run.l1_read(cr.tile, rec + 64 * slot, 64))
        if w[0] != (MAGIC << 16) | slot:
            continue
        x, y = cr.logical[0], cr.logical[1]
        kind = (2 if w[1] == 1 else 1) if (x, y) in C_CORES else 0
        rows.append((x, y, kind, (w[3] - w[2]) & 0xFFFFFFFF, w[4], w[5], w[12]))
    return summarize(rows)


def device_arm(dev, arm) -> dict | None:
    row = next((r for r in dev["rows"] if r["arm"] == arm), None)
    if row is None:
        return None
    return summarize([(r[1], r[2], r[3], r[4], r[5], r[6] if len(r) > 6 else 0, r[8] if len(r) > 8 else 0)
                      for recs in row["chips"] for r in recs])


def med(v):
    return statistics.median(v) if v else float("nan")


def cmed(o, ys=None):
    return med([u for (x, y), v in o["c"].items() if ys is None or y in ys for u in v])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--json", type=Path, help="write orrery's per-arm results here")
    ap.add_argument("--set-name", choices=("c", "w"), help="the test's arm set (default: DRAM_CHAIN_SET or c)")
    ap.add_argument("--cells", action="store_true", help="with --device: rows for the calibration suite (a section "
                    "line, then '  <arm> <what>  <orrery>  <device>' a row: the chain's all / top / bottom medians, G's "
                    "first / middle / last row)")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(args.device, "rt")) if args.device else None
    b = Bundle.load(args.case)
    progs = assign([p for p in b.programs if any(k["name"] == "dram_wq_bench" for k in p.d["kernels"])])
    allk = {}
    if args.cells:
        print(f"dramchain{'-w' if WSET else ''} (orrery, device)")
    else:
        print(f"arm      {'W ns a write' if WSET else 'C ns a read'}: all / top row / bottom row   G us by row (first / mid / last)   "
          + ("(orrery/device)" if dev else "(orrery)"))
    for arm in args.arms.split(","):
        if arm not in progs:
            print(f"{arm:8s} no captured program")
            continue
        k = run_arm(b, progs[arm], arm, timing)
        allk[arm] = {"c": {f"{x},{y}": v for (x, y), v in k["c"].items()}, "g": k["g"]}
        d = device_arm(dev, arm) if dev else None

        def two(f, kk=k, dd=d):
            return f"{f(kk):.0f}" + (f"/{f(dd):.0f}" if dd else "")

        if args.cells and d:
            for nm, f in (("all", cmed), ("top", lambda o: cmed(o, (0,))), ("bottom", lambda o: cmed(o, (9,)))):
                if k["c"]:
                    print(f"  {arm} {'W' if WSET else 'C'}-{nm}  {f(k):.1f}  {f(d):.1f}")
            rows = sorted(k["g"])
            for y in sorted({rows[0], rows[len(rows) // 2], rows[-1]}) if rows else ():
                print(f"  {arm} G-row{y}  {med(k['g'][y]):.2f}  {med(d['g'].get(y, [])):.2f}")
            continue

        line = f"{arm:8s} C {two(cmed)} {two(lambda o: cmed(o, (0,)))} {two(lambda o: cmed(o, (9,)))}"
        rows = sorted(k["g"])
        if rows:
            line += "   G " + " ".join(
                f"{y}:{med(k['g'][y]):.1f}" + (f"/{med(d['g'].get(y, [])):.1f}" if d else "")
                for y in (rows[0], rows[len(rows) // 2], rows[-1]))
        print(line, flush=True)
    if args.json:
        args.json.write_text(json.dumps(allk))


if __name__ == "__main__":
    main()
