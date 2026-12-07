"""The DRAM channel bench (calib/device/files/test_dram_chan_bench.py, kernels/dram_read_bench.cpp) on orrery and on
the device: per arm, each core's kernel time (the *-KERNEL zone: the device profiler's, or orrery's markers written the
same way) by physical grid row, the gate | up cores (G, logical x 4-11) and the down cores (D, x 0-3) apart, with G's
read rate, and the arm's op (its slowest core).

    PYTHONPATH=. python tools/orrery_chan.py predict <bundle> [timing k=v ..]
    PYTHONPATH=. python tools/orrery_chan.py answer <bundle> <profile_log_device.csv[.gz]> [runs an arm, default 3]
        (the device profile: profile_log_device.csv, or the bench's kernel-all.csv.gz with its *-KERNEL rows)
    PYTHONPATH=. python tools/orrery_chan.py both <bundle> <profile> [runs] [timing k=v ..]   (side by side, errors)

An arm is recognized from its program's kernels (G: the cores x >= 4, 8-page requests "w" or 1-page "r"; D: the cores
x <= 3, on NCRISC both NoCs / NoC 0 or on BRISC NoC 1). The device's runs are taken in time order, `runs` an arm, in the
bundle's program order (the test's order). Times in us at 1,350 MHz.
"""

import collections
import gzip
import os
import statistics
import sys
import tempfile

from orrery import cache, launch, zones
from orrery.bundle import Bundle

MHZ = 1350.0
PAGE = 1088


def arm_of(prog) -> tuple[str, dict]:
    """(arm name, {logical core: (role 'G' | 'D', bytes)})"""
    g = d = None
    cores = {}
    for k in prog.d["kernels"]:
        proc = k["binaries"][0]["processor_index"] if k.get("binaries") else 1
        for c, a in k["runtime_args"].items():
            x, y = (int(v) for v in c.split(","))
            role = "G" if x >= 4 else "D"
            cores[(x, y)] = (role, a[2] * a[3] * PAGE)
            if role == "G":
                g = "w" if a[3] == 8 else "r"
            else:
                d = "noc1" if proc == 0 else ("both" if a[7] else "noc0")
    name = {("w", None): "g", ("w", "both"): "gd", ("w", "noc1"): "gd1", ("w", "noc0"): "gd0", (None, "both"): "d",
            ("r", None): "gr", ("r", "both"): "grd"}.get((g, d), f"G{g}+D{d}")
    return name, cores


def spans(lines):
    """{(chip, run, x, y): kernel cycles} from profiler CSV lines (the *-KERNEL zones; a core's longest RISC)"""
    open_, out, start = {}, {}, {}
    hdr = None
    for ln in lines:
        c = [v.strip() for v in ln.split(",")]
        if hdr is None:
            if "PCIe slot" in c:
                hdr = {h: i for i, h in enumerate(c)}
            continue
        if len(c) < len(hdr) or not c[hdr["zone name"]].endswith("-KERNEL"):
            continue
        chip, run = c[hdr["PCIe slot"]], c[hdr["run host ID"]]
        x, y, t = int(c[hdr["core_x"]]), int(c[hdr["core_y"]]), int(c[hdr["time[cycles since reset]"]])
        k = (chip, run, x, y, c[hdr["RISC processor type"]])
        if c[hdr["type"]] == "ZONE_START":
            open_[k] = t
            start[(chip, run)] = min(start.get((chip, run), t), t)
        elif k in open_:
            kk = k[:4]
            out[kk] = max(out.get(kk, 0), t - open_.pop(k))
    return out, start


def rows_table(per, cores, phys):
    """per {(chip, run, phys x, phys y): cycles}; cores {logical: (role, bytes)}; phys {logical: physical}"""
    inv = {phys[c]: c for c in cores if c in phys}
    acc = collections.defaultdict(lambda: collections.defaultdict(list))  # role -> y -> [(us, bytes)]
    slow = 0.0
    for (chip, run, x, y), cyc in per.items():
        c = inv.get((x, y))
        if c is None:
            continue
        role, nb = cores[c]
        acc[role][y].append((cyc / MHZ, nb))
        slow = max(slow, cyc / MHZ)
    out = {}
    for role, by in acc.items():
        out[role] = {y: (statistics.median(t for t, _ in v), max(t for t, _ in v),
                         statistics.median(b / (t * MHZ) for t, b in v)) for y, v in by.items()}
    return out, slow


def orrery_side(b, timing):
    names = zones.elf_zone_ids(b.root)
    res_all = []
    for prog in b.programs:
        arm, cores = arm_of(prog)
        res = launch.run_program(b, prog, timing)
        phys = {cr.logical: cr.physical for cr in res.cores}
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            path = f.name
        zones.sim_csv(path, res.run.l1_read, [(cr.physical[0], cr.physical[1], cr.tile) for cr in res.cores],
                      prog.hal("PROFILER")[0], names)
        per, _ = spans(open(path).read().splitlines())
        os.unlink(path)
        if not per:  # (a capture without the profiler's markers: each core's done time from the go)
            per = {("0", "1", cr.physical[0], cr.physical[1]): cr.done_t - res.t_go for cr in res.cores}
        tab, slow = rows_table(per, cores, phys)
        res_all.append((arm, tab, slow, res.cycles))
    return res_all


def device_side(b, prof, runs_an_arm):
    op = gzip.open if prof.endswith(".gz") else open
    with op(prof, "rt", errors="replace") as f:
        per, start = spans(f.read().splitlines())
    chips = sorted({k[0] for k in per})
    out = []
    for i, prog in enumerate(b.programs):
        arm, cores = arm_of(prog)
        # (the device CSV's core_x / core_y: physical NoC 0 coordinates on BH, as orrery's placement: orrery_rows.py)
        phys = {cr.logical: cr.physical for cr in launch.run_program(b, prog).cores}
        sel = {}
        for chip in chips:
            rl = sorted({k[1] for k in per if k[0] == chip}, key=lambda r: start[(chip, r)])
            for r in rl[i * runs_an_arm:(i + 1) * runs_an_arm]:
                sel[(chip, r)] = 1
        tab, slow = rows_table({k: v for k, v in per.items() if (k[0], k[1]) in sel}, cores, phys)
        out.append((arm, tab, slow, len(sel)))
    return out


def show(label, side):
    print(f"== {label}")
    for arm, tab, slow, extra in side:
        print(f"  arm {arm:4s} op (slowest core) {slow:7.1f} us  ({extra})")
        for role in ("G", "D"):
            if role not in tab:
                continue
            t = tab[role]
            print(f"    {role} rows  " + " ".join(f"y{y}:{t[y][0]:6.1f}" for y in sorted(t)) + "  us (median)")
            print(f"    {role} B/c   " + " ".join(f"y{y}:{t[y][2]:6.2f}" for y in sorted(t)))


def compare(ks, dv):
    errs = collections.defaultdict(list)
    print("== orrery / device (rows: G then D, % error of the row median; op: the slowest core)")
    for (arm, kt, kslow, _), (arm2, dt, dslow, n) in zip(ks, dv):
        assert arm == arm2, (arm, arm2)
        line = []
        for role in ("G", "D"):
            if role in kt and role in dt:
                e = [100 * (kt[role][y][0] / dt[role][y][0] - 1) for y in sorted(dt[role]) if y in kt[role]]
                errs[role] += e
                line.append(f"{role} " + " ".join(f"{v:+4.0f}" for v in e))
        oe = 100 * (kslow / dslow - 1)
        errs["op"].append(oe)
        print(f"  {arm:4s} " + " | ".join(line) + f" | op {kslow:6.1f} / {dslow:6.1f} us ({oe:+.1f} %)  [{n} device runs]")
    for k, v in errs.items():
        print(f"  mean |error| {k}: {statistics.mean(abs(e) for e in v):.1f} % (max {max(abs(e) for e in v):.0f})")


def main():
    mode, root = sys.argv[1], sys.argv[2]
    b = Bundle.load(root)
    rest = sys.argv[3:]
    prof, runs = None, 3
    if mode in ("answer", "both"):
        prof = rest.pop(0)
        if rest and "=" not in rest[0]:
            runs = int(rest.pop(0))
    timing = cache.default_timing()
    for kv in rest:
        k, v = kv.split("=")
        timing[k] = int(v)
    if mode in ("predict", "both"):
        ks = orrery_side(b, timing)
        show(f"orrery {root} {rest or ''}", [(a, t, s, f"{c} cycles") for a, t, s, c in ks])
    if mode in ("answer", "both"):
        dv = device_side(b, prof, runs)
        show(f"device {prof}", [(a, t, s, f"{n} chip-runs") for a, t, s, n in dv])
    if mode == "both":
        compare(ks, dv)


if __name__ == "__main__":
    main()
