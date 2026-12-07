"""orrery against the device: run a captured program (orrery bundle) on orrery and print its zones next to the
device profile's, per (RISC, zone): the median over cores of each core's median over the device's runs.

    PYTHONPATH=. python tools/orrery_zones.py <bundle case dir> [program=I] [runs=ID,ID,..] [timing k=v ...]

program=I picks the bundle's I-th program (default 0); runs= the device runs (run host IDs) to compare with
(default: the runs of this program, zones.match_runs: the same cores and zones; the runs paired and the program are
printed first).
"""

import collections
import statistics
import sys

from orrery import cache, launch, zones
from orrery.bundle import Bundle


def main():
    root = sys.argv[1]
    timing = cache.default_timing()
    pi, runs, keep = 0, None, None
    for kv in sys.argv[2:]:
        k, v = kv.split("=")
        if k == "program":
            pi = int(v)
        elif k == "runs":
            runs = set(v.split(","))
        elif k == "keep_payload":
            keep = bool(int(v))
        else:
            timing[k] = int(v)
    b = Bundle.load(root)
    prog = b.programs[pi]
    res = launch.run_program(b, prog, timing, keep_payload=keep)
    rows = b.profile_rows()
    names = zones.device_zone_ids(rows)
    paddr = prog.hal("PROFILER")[0]
    sim = {}
    for cr in res.cores:
        for risc, zz in zones.sim_zones(res.run.l1_read, cr.tile, paddr, names).items():
            sim[(cr.physical[0], cr.physical[1], risc)] = zz
    if runs is None:
        sim_names = {z for zz in sim.values() for z in zz}
        runs = set(zones.match_runs(rows, {cr.physical for cr in res.cores}, sim_names))
    dev = zones.device_zones(rows, runs)  # keyed by the CSV's core_x / core_y: physical NoC 0 coordinates on BH

    def per_zone(d):
        acc = collections.defaultdict(list)
        for (_, _, risc), zs in d.items():
            for name, ds in zs.items():
                acc[(risc, name)].append(statistics.median(ds))
        return acc

    D, S = per_zone(dev), per_zone(sim)
    print(f"paired: device runs {zones.runs_label(b.report_rows(), sorted(runs))} with {zones.program_label(prog)}")
    print(f"{root} program {prog.d['program_id']}: orrery go -> last core done {res.cycles} cycles ({res.cycles / 1350:.1f} us at 1.35 GHz); "
          f"{res.wall_s:.3f} s wall ({res.boot_wall_s:.3f} s boot), {res.stats['events']} events, "
          f"L1 held {res.l1_held >> 20} MiB")
    print(f"{'risc':8} {'zone':14} {'device':>8} {'dev max':>8} {'orrery':>8} {'orrery max':>8} {'orrery/dev':>8}  cores")
    for k in sorted(set(D) | set(S)):
        d, s = D.get(k, []), S.get(k, [])
        dm = statistics.median(d) if d else float("nan")
        sm = statistics.median(s) if s else float("nan")
        print(f"{k[0]:8} {k[1]:14} {dm:8.0f} {max(d) if d else 0:8.0f} {sm:8.0f} {max(s) if s else 0:8.0f} "
              f"{sm / dm if d and s else float('nan'):8.2f}  {len(d)}/{len(s)}")


if __name__ == "__main__":
    main()
