"""The NoC multicast's rate (calib/device/files/test_nocmc_bench.py) on orrery: the captured programs (core (0, 0)'s
BRISC on NoC 0 and NCRISC on NoC 1, and the 8 cores (x, 0) multicasting down their columns at once on NoC 1;
kernels/nocmc_bench.cpp and nocmc_bg.cpp, a capture of the device run's binary; also core (0, 8) multicasting to
rectangles of 2 .. 64 cores below it, kinds 2 / 3 back to back with one barrier, and arms row / rects / row0: core
(0, 9) along its own row, as the router matmul's x), each run from a booted chip; each case's cycles a transfer read
back from the cores' L1 records (the kernel times itself on the wall clock), next to the device's (the test's
NOCMC_JSON output, nocmc.json: the median over the chips).

    PYTHONPATH=. python tools/orrery_nocmc.py <case dir with dump/> [--device nocmc.json] [--set k=v ..]

(The experts op's GC-XCOL column multicast runs at ~17 B/c on the device.)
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

MAGIC = 0xC0D3
SLOTS = 32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, help="the test's NOCMC_JSON (nocmc.json)")
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"] == "nocmc_bench"), None)
        if k is None:
            continue
        cores = {tuple(int(v) for v in ck.split(",")): a for ck, a in k["runtime_args"].items()}
        # (the arm by its records' slot base: brisc 0, ncrisc 32, contend 64, rect 96 (core (0, 8) on NoC 1
        # multicasting to rectangles of the cores below it))
        # (row 128, rects 160, row0 192)
        # (tiny 224; linked 256)
        # (rmx 288, lrect 320 / lrow0 352, xproj 384 / xprojbg 416: decode_matmul's x to the whole grid, without /
        # with every core streaming DRAM reads meanwhile)
        arms = ("brisc", "ncrisc", "contend", "rect", "row", "rects", "row0", "tiny", "linked", "rmx", "lrect", "lrow0", "xproj",
                "xprojbg", "xprojbgs", "xprojbgr", "xprojbgq",  # (448 / 480 / 512: the background on the sender only,
                "xprojbgr1", "xprojbgr2", "xprojbgr8", "xprojbgr2k")  # the receivers only, every fourth receiver; then the
        # receivers' background 1 / 2 / 8 requests in flight, 2 KB requests)
        arm = arms[min(a[1] for a in cores.values()) // SLOTS]
        res = launch.run_program(b, prog, timing, keep_payload=True)
        rows = dev["arms"][arm] if dev and arm in dev["arms"] else None
        print(f"{arm} (program {prog.id}; the program {res.cycles} cycles)")
        print(f"  {'case':34s} {'orrery':>9s} {'B/c':>6s} {'device':>9s} {'B/c':>6s} {'k/d':>6s}")
        recs = []
        for core, a in sorted(cores.items()):
            base, n = a[1], a[3]
            cr = next(c for c in res.cores if c.logical == core)
            cb = next(c for c in prog.cbs(core) if c["index"] == 0)
            raw = res.run.l1_read(cr.tile, cb["address"] + 64 * base, 64 * n)
            for c in range(n):
                recs.append((c, struct.unpack_from("<16I", raw, 64 * c)))
        for i, (c, w) in enumerate(recs):
            if w[0] != (MAGIC << 16) | c:
                print(f"  record {i}: none ({w[0]:#x})")
                continue
            size, reps = w[7], w[8]
            ku = w[10] / reps
            name = rows[i]["name"] if rows else f"kind {w[1]} dests {w[6]} {size} B"
            line = f"  {name:34s} {ku:9.1f} {size / ku:6.1f}"
            if rows:
                du = statistics.median(rows[i]["per_transfer"])
                line += f" {du:9.1f} {size / du:6.1f} {ku / du:6.2f}"
            print(line)


if __name__ == "__main__":
    main()
