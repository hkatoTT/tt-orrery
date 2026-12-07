"""Many cores writing to one at once (calib/device/files/test_xchg_bench.py) on orrery: the captured programs (core
(0, 0) alone writing to its grid row's 8 cores; the row's 8 cores swapping 8 KB as the experts op's partials, then a
gather to one core; the 64 cores, each row swapping at once; kernels/xchg_bench.cpp, a capture of the device run's
binary), each run from a booted chip; per case the cycles an item (median over the cores), the writes with their
barrier and the wait for the others' semaphores, read back from the cores' L1 records (the kernel times itself on the
wall clock), next to the device's (the test's XCHG_JSON output, xchg.json: the median over the cores and the chips).

    PYTHONPATH=. python tools/orrery_xchg.py <case dir with dump/> [--device xchg.json] [--set k=v ..]

(The pattern behind the experts op's wait for its row's partials, GC-PIN.)
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

MAGIC = 0xC0D5
KIND = {0: "swap", 1: "send", 2: "gather"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, help="the test's XCHG_JSON (xchg.json)")
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"] == "xchg_bench"), None)
        if k is None:
            continue
        cores = {tuple(int(v) for v in ck.split(",")): a for ck, a in k["runtime_args"].items()}
        arm = {1: "one", 8: "row", 64: "grid"}[len(cores)]
        res = launch.run_program(b, prog, timing, keep_payload=True)
        n = next(iter(cores.values()))[3]
        recs = {c: [] for c in range(n)}
        for core in sorted(cores):
            cr = next(c for c in res.cores if c.logical == core)
            cb = next(c for c in prog.cbs(core) if c["index"] == 0)
            raw = res.run.l1_read(cr.tile, cb["address"], 64 * n)
            for c in range(n):
                w = struct.unpack_from("<16I", raw, 64 * c)
                if w[0] == (MAGIC << 16) | c:
                    recs[c].append(w)
        print(f"{arm} (program {prog.id}; {len(cores)} cores; the program {res.cycles} cycles)")
        print(f"  {'case':22s} {'orrery item':>9s} {'writes':>7s} {'wait':>7s} | {'device':>8s} {'writes':>7s} {'wait':>7s} | {'k/d':>5s}")
        rows = dev["arms"][arm] if dev and arm in dev["arms"] else None
        for c in range(n):
            rs = recs[c]
            if not rs:
                print(f"  case {c}: no records")
                continue
            kind, size, items, T = rs[0][1], rs[0][2], rs[0][3], rs[0][4]
            recv = [w for w in rs if kind != 2 or w[5] == 0]
            send = [w for w in rs if kind != 2 or w[5] != 0]
            item = statistics.median(w[8] / items for w in recv)
            ws = statistics.median(w[6] / items for w in send)
            wt = statistics.median(w[7] / items for w in recv)
            line = f"  {KIND[kind]:6s} {size // 1024:3d} KB x {T if kind != 2 else T - 1:<6d} {item:9.1f} {ws:7.1f} {wt:7.1f}"
            if rows:
                r = rows[c]
                dr = [i for i, j in zip(range(len(r["j"])), r["j"]) if kind != 2 or j == 0]
                ds = [i for i, j in zip(range(len(r["j"])), r["j"]) if kind != 2 or j != 0]
                di = statistics.median(r["item"][i] for i in dr)
                dw = statistics.median(r["send"][i] for i in ds)
                dt = statistics.median(r["wait"][i] for i in dr)
                line += f" | {di:8.1f} {dw:7.1f} {dt:7.1f} | {item / di:5.2f}"
            print(line)


if __name__ == "__main__":
    main()
