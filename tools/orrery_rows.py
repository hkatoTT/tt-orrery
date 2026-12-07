"""Per-core kernel times by physical grid row, on orrery and on the device, for a capture of read benches whose cores each
move a known number of bytes (a row bench of the DRAM read kernel dram_read_bench, as kernels/dram_read_bench.cpp;
runtime args [addr, first, count, req pages, page step, depth, group, both]).

    PYTHONPATH=. python tools/orrery_rows.py predict <bundle arm dir> [timing k=v ..]      # orrery (refuses a profile)
    PYTHONPATH=. python tools/orrery_rows.py answer <bundle arm dir> <profile arm dir> [runs a case]

The cases are the test's default order (rr / bank x NoC 0 / NoC 1 / both). A program serves several cases: the
dump hook writes a program once, and the both-NoC form is NCRISC's program with runtime arg 7 set, so each case is its
layout's program for its RISC with that arg as the case has it. A core's time is its *-KERNEL zone (the device
profiler's, or orrery's markers written the same way); per row the median over the row's cores (and runs), with the read
rate (the core's bytes / its time) and the slowest core. orrery's times are cycles at the chip's clock (1,350 MHz).
"""

import copy

import collections
import gzip
import os
import statistics
import sys
import tempfile

from orrery import cache, launch, zones
from orrery.bundle import Bundle

MHZ = 1350.0
PAGE = 1088  # a BFP8 tile


def label(prog) -> tuple[str, dict]:
    """The case's name and each core's bytes, from its kernel's runtime args."""
    k = prog.d["kernels"][0]
    rta = {tuple(int(v) for v in c.split(",")): a for c, a in k["runtime_args"].items()}
    proc = k["binaries"][0]["processor_index"] if k.get("binaries") else None
    a = next(iter(rta.values()))
    req, step, depth, group, both = a[3], a[4], a[5], a[6], a[7]
    noc = "b" if both else ("1" if proc == 0 else "0")
    layout = "rr" if step == 1 else "bank"
    name = f"{layout} req {req} depth {depth}x{group} NoC {noc}"
    return name, {c: v[2] * v[3] * PAGE for c, v in rta.items()}


def spans(rows, header_lines=2):
    """{(run, x, y): kernel cycles} from profiler CSV lines (the *-KERNEL zones)."""
    open_, out = {}, {}
    for ln in rows[header_lines:]:
        c = [v.strip() for v in ln.split(",")]
        if len(c) < 12 or not c[10].endswith("-KERNEL"):
            continue
        k = (c[7], int(c[1]), int(c[2]), c[3])
        if c[11] == "ZONE_START":
            open_[k] = int(c[5])
        elif k in open_:
            out[(c[7], int(c[1]), int(c[2]))] = max(out.get((c[7], int(c[1]), int(c[2])), 0), int(c[5]) - open_.pop(k))
    return out


def table(name, per_core, bytes_of_phys):
    """per_core {(run, x, y): cycles}; bytes_of_phys {(x, y): bytes}."""
    rows = collections.defaultdict(list)
    for (run, x, y), cyc in per_core.items():
        if (x, y) in bytes_of_phys:
            rows[y].append((cyc / MHZ, bytes_of_phys[(x, y)]))
    print(f"  {name}")
    for y in sorted(rows):
        us = [t for t, _ in rows[y]]
        rate = [b / (t * 1e3) for t, b in rows[y]]  # GB/s
        print(f"    y{y:2d}: {statistics.median(us):6.1f} us (slowest {max(us):6.1f}), {statistics.median(rate):5.2f} GB/s a core")
    allus = [cyc / MHZ for (run, x, y), cyc in per_core.items() if (x, y) in bytes_of_phys]
    print(f"    all: median {statistics.median(allus):6.1f} us, slowest {max(allus):6.1f} us")


CASES = [("rr", "0"), ("rr", "1"), ("rr", "b"), ("bank", "0"), ("bank", "1"), ("bank", "b")]  # the test's order


def case_programs(b):
    """[(case name, program with the case's runtime args)] in the test's order, from the bundle's programs."""
    by = {}
    for prog in b.programs:
        k = prog.d["kernels"][0]
        a = next(iter(k["runtime_args"].values()))
        layout = "rr" if a[4] == 1 else "bank"
        by[(layout, k["binaries"][0]["processor_index"])] = prog
    out = []
    for layout, noc in CASES:
        prog = by.get((layout, 0 if noc == "1" else 1))
        if prog is None:
            continue
        p = copy.copy(prog)
        p.d = copy.deepcopy(prog.d)
        for a in p.d["kernels"][0]["runtime_args"].values():
            a[7] = int(noc == "b")
        out.append((label(p)[0], p))
    return out


def phys_map(b, prog):
    """logical (x, y) -> physical (x, y) of the program's cores (orrery's placement)."""
    res = launch.run_program(b, prog)
    return {cr.logical: cr.physical for cr in res.cores}, res


def predict(arm, extra):
    b = Bundle.load(arm)
    if list((b.root / "prof").glob("*.csv*")):
        sys.exit("a profile in the dump side: not blind")
    timing = cache.default_timing()
    for kv in extra:
        k, v = kv.split("=")
        timing[k] = int(v)
    names = zones.elf_zone_ids(b.root)
    for _, prog in case_programs(b):
        name, by_logical = label(prog)
        res = launch.run_program(b, prog, timing)
        phys = {cr.logical: cr.physical for cr in res.cores}
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            path = f.name
        zones.sim_csv(path, res.run.l1_read, [(cr.physical[0], cr.physical[1], cr.tile) for cr in res.cores],
                      prog.hal("PROFILER")[0], names)
        per = spans(open(path).read().splitlines())
        os.unlink(path)
        table(f"{name}  (orrery {res.cycles} cycles, {res.wall_s:.2f} s)", per,
              {phys[c]: v for c, v in by_logical.items() if c in phys})


def answer(arm, prof, runs_a_case=2):
    b = Bundle.load(arm)
    path = sorted((p for p in os.listdir(f"{prof}/prof") if p.startswith("profile_log_device")))[0]
    lines = gzip.open(f"{prof}/prof/{path}", "rt").read().splitlines()
    per = spans(lines)
    start = {}
    for ln in lines[2:]:
        c = [v.strip() for v in ln.split(",")]
        if len(c) > 7 and c[5].isdigit():
            start[c[7]] = min(start.get(c[7], int(c[5])), int(c[5]))
    runs = sorted({r for r, _, _ in per}, key=lambda r: start[r])
    for i, (_, prog) in enumerate(case_programs(b)):
        name, by_logical = label(prog)
        sel = set(runs[i * runs_a_case:(i + 1) * runs_a_case])
        # the device CSV's cores are physical; the program's are logical: orrery's placement maps them
        pm, _ = phys_map(b, prog)
        table(f"{name}  (device runs {sorted(sel)})", {k: v for k, v in per.items() if k[0] in sel},
              {pm[c]: v for c, v in by_logical.items() if c in pm})


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3:])
    else:
        answer(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
