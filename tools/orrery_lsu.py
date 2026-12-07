"""L1 loads and the routing's top-k on each RISC (calib/device/files/test_lsu_bench.py, kernels/lsu_bench_{dm,cmp}.cpp)
on orrery: each captured program (one RISC of core (0, 0) running the cases of kernels/lsu_cases.h) run from a booted
chip, its records read back from L1, next to the device's (the test's LSU_JSON output, lsu.json: the median over the
chips).

    PYTHONPATH=. python tools/orrery_lsu.py <case dir with dump/> [--device lsu.json] [--set k=v ..]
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

RISCS = ["brisc", "ncrisc", "trisc0", "trisc1", "trisc2"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"].startswith("lsu_bench") and any(k["runtime_args"].values())), None)
        if k is None:
            continue
        (core, a), = ((tuple(int(v) for v in ck.split(",")), a) for ck, a in k["runtime_args"].items() if a)
        rec_addr, area, base, risc, nc = (int(v) for v in a[:5])
        cases = [(int(a[5 + 2 * c]), int(a[6 + 2 * c])) for c in range(nc)]
        res = launch.run_program(b, prog, timing)
        cr = next(c for c in res.cores if c.logical == core)
        for c, (op, n) in enumerate(cases):
            w = struct.unpack("<16I", res.run.l1_read(cr.tile, rec_addr + 64 * (base + c), 64))
            unit = n * 288 if op in (2, 3) else n * 7 if op == 5 else n
            line = f"{RISCS[risc]:6s} op {op} n {n}: orrery {w[4]:7d} ({w[4] / unit:.3f}) result {w[5]}"
            if dev:
                row = dev["riscs"][RISCS[risc]][c]
                dw = statistics.median(row["warm"])
                line += f" | device {dw:7.0f} ({dw / unit:.3f}) result {row['result']}  k/d {w[4] / dw:.3f}"
            print(line)


if __name__ == "__main__":
    main()
