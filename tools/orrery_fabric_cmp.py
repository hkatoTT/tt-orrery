"""A many-chip capture's traced ops on orrery next to the device profile's (a multi-chip capture with the profiler on, e.g. of
the fabric bandwidth bench calib/device/files/test_fabric_bw.py or a fabric latency test): every enqueue run in order
on the booted system (as `orrery_mc.py seq`), and per traced op (its trace and its position in it) the median over
chips of orrery's go -> DONE against the median over chips and replay sessions of the device's DEVICE FW DURATION
(cpp_device_perf_report). The traced enqueues map to the profile's traces in order (the n-th group of consecutive
traced enqueues is METAL TRACE ID n, its k-th enqueue the trace's k-th op).

    PYTHONPATH=. python tools/orrery_fabric_cmp.py <case dir> [--threads 4] [--set k=v ..] [--labels a,b,c] [--gap 700]

--labels names the traces (e.g. the test's cases in order: col1,row1,col1+h2).
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery.cache import default_timing  # noqa: E402
from orrery.capture import Capture, MultiChip, run_sequence  # noqa: E402

CLK_GHZ = 1.35


def device_traced(root: Path) -> dict:
    """(trace id, position) -> [FW duration us] over devices and sessions."""
    rows = []
    for p in sorted((root / "prof").glob("cpp_device_perf_report*.csv.gz")):
        with gzip.open(p, "rt") as f:
            for r in csv.DictReader(f):
                if r.get("METAL TRACE ID", "") not in ("", None):
                    rows.append(r)
    per = collections.defaultdict(list)  # (trace, session, device) -> [(call count, us)]
    for r in rows:
        k = (int(r["METAL TRACE ID"]), int(r["METAL TRACE REPLAY SESSION ID"]), int(r["DEVICE ID"]))
        per[k].append((int(r["GLOBAL CALL COUNT"]), float(r["DEVICE FW DURATION [ns]"]) / 1e3))
    out = collections.defaultdict(list)
    for (trace, _s, _d), v in per.items():
        for i, (_c, us) in enumerate(sorted(v)):
            out[(trace, i)].append(us)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gap", type=int, default=700)
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    ap.add_argument("--labels", default="")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    t0 = time.perf_counter()
    cap = Capture.load(args.case)
    mc = MultiChip(cap, timing=timing, threads=args.threads)
    mc.start_eth_firmware()
    st = mc.replay()
    print(f"{args.case}: {len(cap.spec.chips)} chips, {len(cap.seq)} enqueues; booted ({len(st.waits_failed)} waits not "
          f"met) in {time.perf_counter() - t0:.1f} s", flush=True)
    out = run_sequence(mc, cap.seq, gap=lambda n, chip: args.gap, skip_unsupported=True)
    per = collections.defaultdict(list)
    for dev, progs in out.items():
        if str(dev).startswith("_"):
            continue
        for n, go, end in progs:
            per[n].append((end - go) / CLK_GHZ / 1e3)
    # the traced enqueues in groups (consecutive traced ones), each a trace
    groups, cur = [], []
    for e in cap.seq:
        if e.get("trace"):
            cur.append(e["n"])
        elif cur:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    dev = device_traced(args.case)
    labels = [v for v in args.labels.split(",") if v]
    print(f"{'trace':12s} {'op':>3s} {'enq':>4s} {'orrery us':>9s} {'device us':>10s} {'k/d':>6s}  (medians over chips"
          f"{'' if not dev else ' and sessions'})")
    for t, ns in enumerate(groups):
        name = labels[t] if t < len(labels) else f"trace {t}"
        for i, n in enumerate(ns):
            k = statistics.median(per[n]) if per.get(n) else float("nan")
            d = statistics.median(dev[(t, i)]) if dev.get((t, i)) else float("nan")
            print(f"{name:12s} {i:3d} {n:4d} {k:9.2f} {d:10.2f} {k / d if d == d and d else float('nan'):6.3f}")
    print(f"timing overrides: {' '.join(args.set) or 'none'}; {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
