"""cpp_device_perf_report.csv(.gz) -> classic_replays.csv as tools/orrery_step_replay.py --classic reads it:
session, chip, k, runtime_id, start_ns_from_chip_first, end_ns_from_chip_first, kernel_ns, cores. The traced replays'
rows only (METAL TRACE REPLAY SESSION ID set); per session and chip: the programs in DEVICE KERNEL START CYCLE order
(k from 0), start / end in ns from that chip's first program's kernel start (1.35 GHz), runtime id = GLOBAL CALL
COUNT >> 10. Standard library only.
    python3 tools/orrery_classic_csv.py <report.csv[.gz]> <out.csv> [--mhz 1350] [--trace-id ID]"""
import argparse, collections, csv, gzip, sys
ap = argparse.ArgumentParser()
ap.add_argument("report"); ap.add_argument("out"); ap.add_argument("--mhz", type=float, default=1350.0)
ap.add_argument("--trace-id", default="", help="only this METAL TRACE ID (default: every trace)")
a = ap.parse_args()
op = gzip.open if a.report.endswith(".gz") else open
rows = collections.defaultdict(list)
with op(a.report, "rt") as f:
    for r in csv.DictReader(f):
        s = (r.get("METAL TRACE REPLAY SESSION ID") or "").strip()
        if not s or (a.trace_id and (r.get("METAL TRACE ID") or "").strip() != a.trace_id):
            continue
        st_, en = int(r["DEVICE KERNEL START CYCLE"]), int(r["DEVICE KERNEL END CYCLE"])
        rows[(int(s), int(r["DEVICE ID"]))].append((st_, en, int(r["GLOBAL CALL COUNT"]) >> 10, int(r["CORE COUNT"])))
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["session", "chip", "k", "runtime_id", "start_ns_from_chip_first", "end_ns_from_chip_first", "kernel_ns", "cores"])
    for (s, c), lst in sorted(rows.items()):
        lst.sort()
        t0 = lst[0][0]
        for k, (st_, en, rid, cores) in enumerate(lst):
            a_, b_ = round((st_ - t0) * 1000 / a.mhz), round((en - t0) * 1000 / a.mhz)
            w.writerow([s, c, k, rid, a_, b_, float(b_ - a_), cores])
print(f"{len(rows)} session x chip lists, {sum(map(len, rows.values()))} rows -> {a.out}", file=sys.stderr)
