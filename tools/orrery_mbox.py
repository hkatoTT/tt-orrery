"""The Tensix mailbox FIFO's depth (calib/device/files/test_mbox_bench.py, kernels/mbox_bench_cmp.cpp) on orrery: each
captured program (the unpack TRISC writes `words` words to the math TRISC's mailbox, stamping each write; the math
TRISC waits `delay` cycles, reads the count register, then the words) run from a booted chip, its record read back from
L1 (the kernel times itself on the wall clock), next to the device's (the test's MBOX_JSON output, mbox.json: the
median over the chips).

    PYTHONPATH=. python tools/orrery_mbox.py <case dir with dump/> [--device mbox.json] [--set k=v ..]

The timing key it calibrates: mailbox_depth (1 = ttsim's single slot).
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

M32 = 0xFFFFFFFF


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, help="the test's MBOX_JSON (mbox.json)")
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    progs = [p for p in sorted(b.programs, key=lambda p: p.d["program_id"])
             if any(k["name"] == "mbox_bench_cmp" for k in p.d["kernels"])]
    for i, prog in enumerate(progs):
        k = next(k for k in prog.d["kernels"] if k["name"] == "mbox_bench_cmp")
        (core, a), = ((tuple(int(v) for v in ck.split(",")), a) for ck, a in k["runtime_args"].items())
        rec_addr, words, delay = int(a[0]), int(a[1]), int(a[2])
        res = launch.run_program(b, prog, timing)
        cr = next(c for c in res.cores if c.logical == core)
        r = struct.unpack("<64I", res.run.l1_read(cr.tile, rec_addr, 256))
        writes = [(r[1] - r[17] + r[2 + j]) & M32 for j in range(words)]
        reads = list(r[27:27 + words])
        ok = r[0] == (0xB0B0 << 16) | 1 and r[16] == (0xB0B0 << 16) | 2 and list(r[19:19 + words]) == [0x100 + j for j in range(words)]
        print(f"words {words}, delay {delay}: orrery writes {writes}; reads {reads}; count {r[18]} / {r[35]}"
              f"{'' if ok else '  RECORD BAD'}")
        if dev:
            row = dev["rows"][i]
            mw = [int(statistics.median(w[j] for w in row["writes"])) for j in range(words)]
            mr = [int(statistics.median(x[j] for x in row["reads"])) for j in range(words)]
            print(f"  device writes {mw}; reads {mr}; count {sorted(set(row['count_before']))} / "
                  f"{sorted(set(row['count_after']))}")


if __name__ == "__main__":
    main()
