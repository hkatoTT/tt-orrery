#!/usr/bin/env python3
"""Run the programs of a single-chip capture on the engine and compare their kernel time with the device's.

    python examples/run_program.py examples/captures/decode_matmul_x_proj      (from the repository root)

For each captured program: boot the chip as the capture recorded it, run the program, and print the cycles from the go
to the last core's DONE, in cycles and microseconds (at the capture's AI clock), next to the device's kernel durations
of the same op from the capture's device profile (prof/cpp_device_perf_report_*.csv.gz), when the capture has one.
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import cache, launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402

CLOCK_MHZ = 1350.0  # Blackhole's AI clock in the captures here (the profile's header says CHIP_FREQ[MHz]: 1350)


def device_kernel_us(b: Bundle) -> dict[str, list[float]]:
    """The device's kernel durations (us) per op name, from the capture's perf report."""
    out: dict[str, list[float]] = {}
    for r in b.report_rows():
        ns = r.get("DEVICE KERNEL DURATION [ns]", "")
        if ns:
            out.setdefault(r["OP NAME"], []).append(float(ns) / 1000.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture", type=Path)
    ap.add_argument("--program", type=int, default=None, help="one program (index); default: all")
    a = ap.parse_args()
    b = Bundle.load(a.capture)
    timing = cache.default_timing()
    dev = device_kernel_us(b)
    pis = range(len(b.programs)) if a.program is None else [a.program]
    for pi in pis:
        prog = b.programs[pi]
        res = launch.run_program(b, prog, timing)
        print(f"program {pi} ({', '.join(prog.kernel_names)}): {res.cycles} cycles = {res.cycles / CLOCK_MHZ:.2f} us "
              f"on {len(res.cores)} cores (simulated in {res.wall_s:.2f} s)")
    for op, us in sorted(dev.items()):
        print(f"device: {op}: {len(us)} runs, kernel median {statistics.median(us):.2f} us "
              f"(min {min(us):.2f}, max {max(us):.2f})")


if __name__ == "__main__":
    main()
