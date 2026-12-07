"""A 32-chip step on orrery (orrery_step.py --out: every chip's programs as run) against the device's trace replays.

    python3 tools/orrery_step_replay.py <orrery_step --out json> --classic classic_replays.csv --eager programs_w0.csv
        [--replay programs_w1.csv] --names match_eager.csv [--top 28] [--out table.json]
    (or --capture <the step's capture> in place of --eager and --names: the same eager step's enqueues; without
    --replay the classic replays' own core counts are aligned and the start skew is left out)

- the op lengths from the classic profiler's replays (classic_replays.csv: session, chip, k, start / end from the
  chip's first kernel; the profiler costs next to nothing), the chips' start skew from the streaming profiler's replay
  window (programs_w*.csv: one time axis for all chips);
- the replay's programs (k = 0 .. its count) are matched to the eager step's enqueues (the capture's seq lines) by each
  program's core count on chip 0, with the eager-only enqueues skipped (a dynamic program over the skips; the eager
  window is the streaming profiler's programs_w0.csv); the eager k is the capture's seq line, orrery's n = k + the first
  enqueue's n (runtime id - 1 = n, as orrery_step.py). With both of the device's windows (--eager and --replay) the key
  is the core count and the set of RISCs that ran, and among equal matches the pairing whose eager and replay kernel
  times agree best wins (by core count alone the replay's KDA recurrence / finish can take the eager-only
  interleaved->sharded copies on the same 64 cores, and two 1-core programs can swap);
- prints the step (first start to last end on a chip) on each side; per chip (mean) the op time summed over the
  programs both ran, the device's time in programs orrery did not run, and the gaps between programs; then per op kind
  the mean length over chips (and replays), orrery / device, and the start skew.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import statistics


def cores_seq(path: str, chip: int = 0) -> list[int]:
    rows = [r for r in csv.DictReader(open(path)) if int(r["chip"]) == chip]
    rows.sort(key=lambda r: int(r["k"]))
    return [int(r["cores"]) for r in rows]


RISC_COLS = ("BRISC_ns", "NCRISC_ns", "TRISC0_ns", "TRISC1_ns", "TRISC2_ns", "ERISC0_ns", "ERISC1_ns")


def prog_seq(path: str, chip: int = 0) -> tuple[list, list[float]]:
    """A streaming profiler window (programs_w*.csv) on one chip, in k order: each program's key (its core count and
    which RISCs ran a kernel) and its kernel time (ns). The key tells apart programs with the same core count that run
    different kernel sets (e.g. a data-movement-only interleaved->sharded copy and a KDA op on the same 64 cores)."""
    rows = [r for r in csv.DictReader(open(path)) if int(r["chip"]) == chip]
    rows.sort(key=lambda r: int(r["k"]))
    keys = [(int(r["cores"]), tuple(bool((r.get(c) or "").strip()) for c in RISC_COLS)) for r in rows]
    return keys, [float(r["kernel_ns"] or 0) for r in rows]


def capture_eager(case: str, chip: int = 0) -> tuple[list[int], dict, int]:
    """(chip 0's core count per eager k, eager k -> kernel names, the first enqueue's runtime id) from the capture"""
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from orrery.capture import Capture  # noqa: PLC0415

    cap = Capture.load(case)
    seq = sorted(cap.seq, key=lambda e: e["n"])
    n0 = seq[0]["n"]
    cores, names = [], {}
    for e in seq:
        rg = next((rg for rg in e["ranges"] if chip in rg["devices"]), None)
        if rg is None:
            continue
        p = cap.program(rg["pid"])
        cores.append(sum(len(g["core_list"]) for g in p.groups()))
        names[e["n"] - n0] = "+".join(sorted(set(p.kernel_names)))[:50]
    return cores, names, n0 + 1


def align(c0: list, c1: list, d0: list[float] | None = None, d1: list[float] | None = None) -> tuple[dict, list, int]:
    """c1 (replay) into c0 (eager) with len(c0) - len(c1) skips in c0: replay k -> eager k, the skipped eager k's, and
    how many keys (core counts, or prog_seq's keys) matched. With both windows' kernel times d0 / d1 (the device's
    eager and replay), among the alignments with the most matches the one whose matched pairs' times agree best (the
    least sum of |log(d0 / d1)|) wins; without them, ties go to matching the later eager k. Both
    windows are the device's, so the tie-break does not look at orrery."""
    n0, n1 = len(c0), len(c1)
    skips = n0 - n1
    use_d = d0 is not None and d1 is not None
    big = 1 << 20  # (a match outweighs any time disagreement: each pair's cost is at most 64 / big of one match)

    def cost(i0: int, i1: int) -> float:
        a, b = max(d0[i0], 1.0), max(d1[i1], 1.0)
        return min(abs(math.log(a / b)), 64.0)

    neg = -float("inf")
    dp = [[neg] * (skips + 1) for _ in range(n1 + 1)]
    bk = [[None] * (skips + 1) for _ in range(n1 + 1)]
    for s in range(skips + 1):
        dp[0][s] = 0
    for i in range(1, n1 + 1):
        for s in range(skips + 1):
            hit = c1[i - 1] == c0[i - 1 + s]
            gain = big * hit - (cost(i - 1 + s, i - 1) if use_d and hit else 0.0) if use_d else float(hit)
            best, b = dp[i - 1][s] + gain, ("m", s)
            if s > 0 and dp[i][s - 1] > best:
                best, b = dp[i][s - 1], ("k", s - 1)
            dp[i][s], bk[i][s] = best, b
    i, s, m, skipped = n1, skips, {}, []
    while i > 0:
        t, ps = bk[i][s]
        if t == "m":
            m[i - 1] = i - 1 + s
            i -= 1
        else:
            skipped.append(i + s - 1)
            s = ps
    matched = sum(c1[i1] == c0[i0] for i1, i0 in m.items())
    return m, sorted(skipped), matched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--classic", required=True)
    ap.add_argument("--eager", help="the streaming profiler's eager window (programs_w0.csv); with --replay (and with "
                    "--capture when its core counts are the window's) the replay is matched to it by core count and "
                    "RISC set, ties by the two windows' kernel times")
    ap.add_argument("--replay", help="the streaming profiler's replay window (programs_w1.csv): the chips' start skew; "
                    "without it the classic replays' own core counts (chip 0, its first session) are aligned to the "
                    "eager step and the skew columns are left out (a classic profile alone, e.g. "
                    "tools/orrery_classic_csv.py from a cpp_device_perf_report)")
    ap.add_argument("--names", help="the eager match csv (runtime_id, kernels)")
    ap.add_argument("--capture", help="in place of --eager and --names: the step's capture (the same eager step): its "
                    "enqueues in order, chip 0's program's core count and kernel names each (runtime id = n + 1)")
    ap.add_argument("--top", type=int, default=28)
    ap.add_argument("--out", help="the per-op table (every op kind, the device's sum first) as JSON")
    ap.add_argument("--kspan", action="store_true", help="orrery's op time as the device profiler's (the json's kspans: "
                    "the earliest kernel start to the latest kernel end) in place of go -> the last DONE")
    args = ap.parse_args()
    if args.capture:
        eager, names, first = capture_eager(args.capture)
    else:
        assert args.eager and args.names, "--eager and --names, or --capture"
        eager = cores_seq(args.eager)
    if args.replay:
        rep_cores = cores_seq(args.replay)
    else:  # (the classic csv's chip 0, its first session: k in order)
        rs0 = [r for r in csv.DictReader(open(args.classic)) if int(r["chip"]) == 0]
        s_first = min(int(r["session"]) for r in rs0)
        rep_cores = [int(r["cores"]) for r in sorted((r for r in rs0 if int(r["session"]) == s_first),
                                                       key=lambda r: int(r["k"]))]
    if args.eager and args.replay and [x for x, _ in prog_seq(args.eager)[0]] == eager:
        # both of the device's windows: match by core count and RISC set, ties by the device's own kernel times
        (k0, d0), (k1, d1) = prog_seq(args.eager), prog_seq(args.replay)
        m, skipped, matched = align(k0, k1, d0, d1)
    else:
        if args.eager and args.replay:
            print("note: the eager window's core counts differ from the capture's: aligned by core counts only")
        m, skipped, matched = align(eager, rep_cores)
    print(f"replay -> eager: {matched} of {len(m)} programs' core counts match; eager-only k {skipped}")
    if not args.capture:
        names, first = {}, None
        for r in csv.DictReader(open(args.names)):
            rid = int(r["runtime_id"])
            first = rid if first is None else min(first, rid)
            names[rid] = r["kernels"][:50]
        names = {rid - first: nm for rid, nm in names.items()}  # eager k -> name
    d = json.load(open(args.json))
    n0 = min(n for v in d["progs"].values() for n, _, _ in v)
    first_n = first - 1  # orrery's n of eager k 0 (runtime id - 1)
    ks = collections.defaultdict(dict)
    for chip, v in d["progs"].items():
        spans = d.get("kspans", {}).get(chip) if args.kspan else None
        for j, (n, go, end) in enumerate(v):
            if spans and spans[j][1] >= spans[j][0]:
                go, end = spans[j]
            ks[n - first_n][int(chip)] = (go / 1350, end / 1350)
    cl = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in csv.DictReader(open(args.classic)):
        cl[int(r["session"])][m[int(r["k"])]][int(r["chip"])] = (int(r["start_ns_from_chip_first"]) / 1e3,
                                                                  int(r["end_ns_from_chip_first"]) / 1e3)
    st = collections.defaultdict(dict)
    for r in (csv.DictReader(open(args.replay)) if args.replay else ()):
        st[m[int(r["k"])]][int(r["chip"])] = (int(r["start_ns"]) / 1e3, int(r["end_ns"]) / 1e3)
    dev_k = set(next(iter(cl.values())).keys())
    common = sorted(k for k in dev_k if k in ks)
    print(f"programs: device {len(dev_k)}, orrery {len(ks)} (its first n {n0}), both {len(common)}")

    def per_chip(src, keys):
        out = []
        for c in sorted({c for k in keys for c in src[k]}):
            p = [src[k][c] for k in keys if c in src[k]]
            out.append((max(e for _, e in p) - min(s for s, _ in p), sum(e - s for s, e in p)))
        return out

    for s in sorted(cl):
        pc = per_chip(cl[s], sorted(dev_k))
        print(f"  device replay {s}: step {statistics.mean(x for x, _ in pc) / 1e3:.2f} ms (chip mean)")
    pk = per_chip(ks, sorted(ks))
    print(f"  orrery: step {statistics.mean(x for x, _ in pk) / 1e3:.2f} ms")
    s0 = sorted(cl)[len(cl) // 2]
    dc = per_chip(cl[s0], common)
    kc = per_chip(ks, common)
    only = sorted(k for k in dev_k if k not in ks)
    only_t = sum(statistics.mean(e - s for s, e in cl[s0][k].values()) for k in only)
    dall = per_chip(cl[s0], sorted(dev_k))
    print(f"per chip (mean, replay {s0}): the op time of the {len(common)} programs both ran: device "
          f"{statistics.mean(x for _, x in dc) / 1e3:.2f} ms, orrery {statistics.mean(x for _, x in kc) / 1e3:.2f} ms "
          f"({statistics.mean(x for _, x in kc) / statistics.mean(x for _, x in dc):.3f}); the device's programs orrery did "
          f"not run {len(only)}, {only_t / 1e3:.2f} ms; the gaps between programs: device "
          f"{(statistics.mean(x for x, _ in dall) - statistics.mean(x for _, x in dall)) / 1e3:.2f} ms, orrery "
          f"{(statistics.mean(x for x, _ in pk) - statistics.mean(x for _, x in pk)) / 1e3:.2f} ms")
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in common:
        cd = [e - s for ss in cl.values() if k in ss for s, e in ss[k].values()]
        kd = [e - g for g, e in ks[k].values()]
        r = rows[names.get(k, "?")]
        r["d"].append(statistics.mean(cd))
        r["k"].append(statistics.mean(kd))
        if k in st:
            r["sd"].append(max(s for s, _ in st[k].values()) - min(s for s, _ in st[k].values()))
        r["sk"].append(max(g for g, _ in ks[k].values()) - min(g for g, _ in ks[k].values()))
    print(f"{'op':50s} {'n':>4s} {'dev us':>8s} {'orrery us':>8s} {'k/d':>6s} {'skew dev':>9s} {'orrery':>6s} "
          f"{'sum dev ms':>10s} {'orrery':>6s}")
    table = []
    for nm, r in sorted(rows.items(), key=lambda kv: -sum(kv[1]["d"])):
        md = {x: statistics.mean(v) for x, v in r.items() if v}
        table.append({"op": nm, "n": len(r["d"]), "dev_us": md["d"], "orrery_us": md["k"], "k_over_d": md["k"] / md["d"],
                      "skew_dev_us": md.get("sd"), "skew_orrery_us": md["sk"], "sum_dev_ms": sum(r["d"]) / 1e3,
                      "sum_orrery_ms": sum(r["k"]) / 1e3})
    for t in table[: args.top]:
        print(f"{t['op']:50s} {t['n']:4d} {t['dev_us']:8.2f} {t['orrery_us']:8.2f} {t['k_over_d']:6.2f} "
              f"{t['skew_dev_us'] if t['skew_dev_us'] is not None else float('nan'):9.2f} {t['skew_orrery_us']:6.2f} "
              f"{t['sum_dev_ms']:10.3f} {t['sum_orrery_ms']:6.3f}")
    if args.out:
        json.dump({"ops": table, "skipped_eager_k": skipped, "matched": matched}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
