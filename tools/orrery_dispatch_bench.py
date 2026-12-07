"""The dispatch bench's results (calib/device/files/test_dispatch_bench.py with kernels/dispatch_bench_{dm,cmp}.cpp:
its dispatch-*.json outputs) as a table: per case the gaps between programs, the period (start to start), the kernels'
length, and the trace allocator's choices (stalls by programs back, binaries sent, the binary and runtime-arg bytes it
logged).

    python3 tools/orrery_dispatch_bench.py <dispatch-*.json> [--programs CASE]

A case's programs from the third on (the trace's first two start the dispatcher's pipeline). --programs prints that
case's programs one by one (replay 0): its start, length, the gap before it, and the allocator's line for it.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics


def med(v):
    return statistics.median(v) if v else float("nan")


def q(v, f):
    return sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--programs", default="")
    args = ap.parse_args()
    d = json.load(open(args.json))
    print(f"grid {d['grid']}, {d['n']} programs a trace, {d['replays']} replays")
    print(f"{'case':16s} {'gap med':>7s} {'p10':>6s} {'p90':>6s} {'period':>7s} {'kernel':>7s} | {'stalls by ago':24s} "
          f"{'sent':>4s} {'bin B':>7s} {'rta B':>7s} {'nb B':>5s}")
    for row in d["rows"]:
        gaps, per, ker = [], [], []
        for rp in row["replays"]:
            us = rp["us"]
            for i in range(2, len(us)):
                if us[i] is None or us[i - 1] is None:
                    continue
                gaps.append(us[i][0] - us[i - 1][1])
                per.append(us[i][0] - us[i - 1][0])
            ker += [x[1] - x[0] for x in us if x is not None]
        al = row["alloc"]
        agos = collections.Counter(a.get("sync_ago") for a in al if a.get("stall_first") or a.get("stall_before"))
        sent = sum(1 for a in al if a.get("send_binary"))
        binb = med([a.get("bin", 0) for a in al])
        rta = med([a.get("rta_bytes", 0) for a in al])
        nb = med([a.get("nb", 0) for a in al])
        print(f"{row['case']:16s} {med(gaps):7.3f} {q(gaps, .1):6.3f} {q(gaps, .9):6.3f} {med(per):7.3f} {med(ker):7.3f} | "
              f"{str(dict(sorted(agos.items()))):24s} {sent:4d} {binb:7.0f} {rta:7.0f} {nb:5.0f}")
        if row["case"] == args.programs:
            us = row["replays"][0]["us"]
            node = [j for j, k in enumerate(row["kinds"]) if k != "typecast"]  # (the stamped programs' nodes)
            kinds = [row["kinds"][j] for j in node]
            for i, x in enumerate(us):
                a = al[node[i]] if i < len(node) and node[i] < len(al) else {}
                g = "" if i == 0 or x is None or us[i - 1] is None else f"{x[0] - us[i - 1][1]:7.3f}"
                print(f"    {i:3d} {kinds[i] if i < len(kinds) else '?':12s} start {x[0] if x else float('nan'):9.3f} "
                      f"len {x[1] - x[0] if x else float('nan'):7.3f} gap {g:>7s} | sf {a.get('stall_first')} sb "
                      f"{a.get('stall_before')} ago {a.get('sync_ago')} sent {a.get('send_binary')} bin {a.get('bin')} "
                      f"rta {a.get('rta_bytes')}")


if __name__ == "__main__":
    main()
