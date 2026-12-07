"""Does a machine's clock table still put a device run's cores on one clock?

Each worker core's kernel entry in a device log is on that core's own wall clock (on a Blackhole Galaxy the columns'
clocks differ by up to 555 cycles: calib/data/bh-galaxy-clock-phys.json, from the clock skew bench). Less the core's
offset, a program's entries must be the go's multicast route (orrery/goroute.py: from the dispatcher's tile, physical
row 3, on NoC 1 west and north; 8.7 cycles a column hop and 9.1 a row hop as fitted on the mread bench):

    entry - offset(core) = base(program) + HX x (columns west of the dispatcher) + HY x ((3 - y) mod 12)

The dispatcher sits east of every worker, so its column only shifts base. Per program base is the median of the
left-hand side less the route; per core the median residual over the run's programs is the table's error on that core
in that run (a reset that moved a core's clock shows up there; across 12 device resets every run gave 0.6-3.8 cycles
rms, max 2-14).

Inputs (physical cores unless said):
  zlog  a profiler log (profile_log_device.csv[.gz]): each program's earliest *-KERNEL zone start per core;
        --role-cancel: programs whose cores do different work (setup costs differ by role, the same on every chip)
        less the same program's same logical core's median over the chips (what is left is chip-specific)
  kr    the compact zone csv (chip,x,y,risc,t,rid,trace,counter,zone,se) of a profiled device run
  bench a calibration bench's JSON (arms: arm, rep, chip, x, y logical, and --entry: the core's start on its own clock;
        "chip" is the mesh index, row major) with --system (a capture's dump/system.json: harvesting by mesh coordinate);
        --by-role: one base per (program, role)

    python tools/orrery_clock_check.py zlog LOG.csv.gz [--role-cancel]
    python tools/orrery_clock_check.py bench RUN.json.gz --system dump/system.json [--entry t0] [--by-role]
"""

from __future__ import annotations

import argparse
import array
import collections
import gzip
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16]  # BH's Tensix columns: harvesting mask bit i = COLS[i]


def route(x: int, y: int, hx: float, hy: float) -> float:
    """The go's arrival on physical core (x, y) less the chip's constant: NoC 1 from row 3, west and north."""
    return -hx * x + hy * ((3 - y) % 12)


def programs_zones(path: str, kind: str, gap: float):
    """(chip, {(x, y): entry}) per program instance: a core's kernel zones merged (any RISC inside), the chip's
    intervals cut where the next one starts after all so far have ended (the dispatcher's order) or after a gap."""
    ts: dict = collections.defaultdict(lambda: array.array("q"))
    se: dict = collections.defaultdict(lambda: array.array("b"))
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        f.readline()
        if kind == "zlog":
            f.readline()
        for line in f:
            r = line.split(",", 12)
            if kind == "zlog":
                if len(r) < 12 or not r[10].endswith("-KERNEL"):
                    continue
                key, t, s = (int(r[0]), int(r[1]), int(r[2])), int(r[5]), r[11] == "ZONE_START"
            else:
                if r[3].startswith("ERISC"):
                    continue
                key, t, s = (int(r[0]), int(r[1]), int(r[2])), int(r[4]), r[9][0] == "S"
            ts[key].append(t)
            se[key].append(1 if s else 0)
    per_chip = collections.defaultdict(list)
    for key, t in ts.items():
        s_ = se[key]
        depth, t0 = 0, 0
        for i in sorted(range(len(t)), key=t.__getitem__):
            if s_[i]:
                if depth == 0:
                    t0 = t[i]
                depth += 1
            elif depth:
                depth -= 1
                if depth == 0:
                    per_chip[key[0]].append((t0, t[i], key[1], key[2]))
    for chip in sorted(per_chip):
        cur, last = None, None
        for s, e, x, y in sorted(per_chip[chip]):
            if cur is not None and (s > cur[1] or s - last > gap):
                yield chip, cur[2]
                cur = None
            if cur is None:
                cur = [s, e, {}]
            cur[1] = max(cur[1], e)
            cur[2].setdefault((x, y), s)
            last = cur[1] if last is None else max(last, e)
        if cur:
            yield chip, cur[2]


def programs_bench(path: str, system: str, entry: str, by_role: bool):
    d = json.loads(Path(system).read_text())
    ncol = d.get("mesh_shape", [8, 4])[1]
    phys = {}
    for dv in d["devices"]:
        m = dv["harvesting_mask"]
        un = [c for i, c in enumerate(COLS) if not (m >> i) & 1]
        r, c = dv["coord"]
        phys[r * ncol + c] = lambda x, y, un=un: (un[x], y + 2)
    with gzip.open(path, "rt") if path.endswith(".gz") else open(path) as f:
        dj = json.load(f)
    runs = collections.defaultdict(dict)
    for e in dj["arms"]:
        runs[(e["arm"], e["rep"], e["chip"], e.get("role") if by_role else 0)][phys[e["chip"]](e["x"], e["y"])] = e[entry]
    for (_a, _r, chip, _role), c in runs.items():
        yield chip, c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=["zlog", "kr", "bench"])
    ap.add_argument("src")
    ap.add_argument("--clock", default=str(ROOT / "calib/data/bh-galaxy-clock-phys.json"))
    ap.add_argument("--system", default="")
    ap.add_argument("--entry", default="entry")
    ap.add_argument("--by-role", action="store_true")
    ap.add_argument("--role-cancel", action="store_true")
    ap.add_argument("--hx", type=float, default=8.7)
    ap.add_argument("--hy", type=float, default=9.1)
    ap.add_argument("--min-cores", type=int, default=20)
    ap.add_argument("--max-span", type=float, default=600.0, help="cycles: a wider spread is not one go (dropped)")
    ap.add_argument("--gap-us", type=float, default=200.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    off = {tuple(map(int, k.split(","))): v for k, v in json.loads(Path(a.clock).read_text())["offsets"].items()}
    gen = (programs_bench(a.src, a.system, a.entry, a.by_role) if a.kind == "bench"
           else programs_zones(a.src, a.kind, a.gap_us * 1350.0))
    res, k_of, cols, n_prog, n_skip = {}, collections.Counter(), collections.defaultdict(set), 0, 0
    for chip, c in gen:
        pts = [(x, y, v - off[(x, y)]) for (x, y), v in c.items() if (x, y) in off]
        if len(pts) < a.min_cores:
            continue
        if max(v for *_, v in pts) - min(v for *_, v in pts) > a.max_span:
            n_skip += 1
            continue
        d = {(x, y): v - route(x, y, a.hx, a.hy) for x, y, v in pts}
        b = st.median(d.values())
        k = k_of[chip]
        k_of[chip] += 1
        n_prog += 1
        for (x, y), v in d.items():
            res[(chip, k, x, y)] = v - b
            cols[chip].add(x)
    if a.role_cancel:  # (the same program, the same logical core: its median over the chips)
        lx = {chip: {x: i for i, x in enumerate(sorted(xs))} for chip, xs in cols.items()}
        grp = collections.defaultdict(list)
        for (chip, k, x, y), r in res.items():
            grp[(k, lx[chip][x], y)].append(r)
        med = {g: st.median(v) for g, v in grp.items()}
        res = {key: r - med[(key[1], lx[key[0]][key[2]], key[3])] for key, r in res.items()}
    core = collections.defaultdict(list)
    for (chip, _k, x, y), r in res.items():
        core[(chip, x, y)].append(r)
    cm = [st.median(v) for v in core.values() if len(v) >= 3]
    allr = list(res.values())
    out = {"programs": n_prog, "skipped": n_skip, "samples": len(allr),
           "rms": math.sqrt(sum(r * r for r in allr) / max(1, len(allr))),
           "core_median_rms": math.sqrt(sum(r * r for r in cm) / max(1, len(cm))),
           "core_median_max": max((abs(r) for r in cm), default=0.0), "cores": len(cm)}
    print(f"{Path(a.src).name}: {n_prog} programs ({n_skip} dropped), {len(allr)} core entries: residual rms "
          f"{out['rms']:.1f} cycles; per core (median over programs, {len(cm)} cores) rms {out['core_median_rms']:.2f} "
          f"max {out['core_median_max']:.1f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
