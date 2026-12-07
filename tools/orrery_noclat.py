"""The NoC and DRAM latency probe (calib/device/files/test_noclat_bench.py) on orrery: the captured programs (BRISC on
NoC 0, NCRISC on NoC 1; kernels/noclat_bench.cpp, a capture of the device run's binary, e.g. under the mock), each run
from a booted chip; each case's cycles a transfer read back from the core's L1 records (the kernel times itself on the
wall clock, orrery's cycle count), next to the device's (the test's NOCLAT_JSON output, noclat.json: the median over
the chips).

    PYTHONPATH=. python tools/orrery_noclat.py <case dir with dump/> [--device noclat.json] [--set k=v ..]

The targets of orrery's noc_issue / noc_hop / noc_header and dram_latency.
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

KINDS = ["l1 read", "l1 write", "dram read", "atomic"]
MAGIC = 0xC0D2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, help="the test's NOCLAT_JSON (noclat.json)")
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    for prog in b.programs:
        k = next((k for k in prog.d["kernels"] if k["name"] == "noclat_bench"), None)
        if k is None:
            continue
        core_key, a = next(iter(k["runtime_args"].items()))
        core = tuple(int(v) for v in core_key.split(","))
        base, risc, n = a[1], "brisc" if a[2] == 0 else "ncrisc", a[4]
        res = launch.run_program(b, prog, timing, keep_payload=True)
        cr = next(c for c in res.cores if c.logical == core)
        cb = next(c for c in prog.cbs(core) if c["index"] == 0)
        raw = res.run.l1_read(cr.tile, cb["address"] + 64 * base, 64 * n)
        rows = dev["riscs"][risc] if dev and risc in dev["riscs"] else None
        print(f"{risc} (program {prog.id}, {n} cases; the program {res.cycles} cycles)")
        print(f"  {'case':34s} {'orrery':>8s} {'device':>8s} {'k/d':>6s}")
        for c in range(n):
            w = struct.unpack_from("<16I", raw, 64 * c)
            if w[0] != (MAGIC << 16) | c:
                print(f"  case {c}: no record ({w[0]:#x})")
                continue
            reps = w[5]
            ku = w[8] / reps
            name = rows[c]["name"] if rows else f"{KINDS[w[1]]} ({w[2]}, {w[3]}) {w[4]} B gap {w[6]}"
            line = f"  {name:34s} {ku:8.1f}"
            if rows:
                du = statistics.median(rows[c]["per_transfer"])
                line += f" {du:8.1f} {ku / du:6.2f}"
            print(line)


if __name__ == "__main__":
    main()
