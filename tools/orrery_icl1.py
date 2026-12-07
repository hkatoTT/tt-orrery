"""icl1 on orrery: does an instruction cache miss cost more in a busy L1. calib/device/files/test_icl1_bench.py's
programs (kernels/icl1_dm.cpp, icl1_cmp.cpp) as captured without the device (one chip, 36 launches: 3 runs x 6 arms x
N 512 / 2048), run whole by tools/orrery_step.py under the timing of the environment (ORRERY_TIMING /
ORRERY_TIMING_SET); the timed core's records (logical (3, 4), 16 words a launch) read back with --peek, next to the
device's (the test's ORRERY_CALIB_ICL1_JSON output). Prints the calibration suite's form: a section line, then a row an arm
and N (cycles a pass, median over the runs): case, orrery, device.

    PYTHONPATH=. python tools/orrery_icl1.py <case dir with dump/> --device icl1.json[.gz] [--rec 0x15f700]
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import subprocess
import sys
from pathlib import Path

ARMS = ["i", "l", "r", "w", "n", "a"]
NS = [512, 2048]
PASSES = {512: 400, 2048: 100}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, required=True)
    ap.add_argument("--rec", default="0x15f700", help="the records' L1 address (the capture's test printed it)")
    a = ap.parse_args()
    op = gzip.open if a.device.suffix == ".gz" else open
    with op(a.device, "rt") as f:
        dev = json.load(f)
    runs = dev["runs"]
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, str(root / "tools/orrery_step.py"), str(a.case), "--keep-payload", "--threads", "1",
                          "--skip-unsupported", "--peek", f"3,4,{a.rec},{16 * runs * len(ARMS) * len(NS)}"],
                         capture_output=True, text=True, cwd=root)  # fmt: skip
    w = None
    for line in out.stdout.splitlines():
        if line.startswith("PEEK"):
            w = [int(v) for v in line.split(": ", 1)[1].split()]
    if w is None:
        sys.exit(f"no PEEK line: {out.stdout[-400:]} {out.stderr[-400:]}")
    ks, dv = {}, {}
    slot = 0
    for _ in range(runs):
        for arm in ARMS:
            for n in NS:
                x = w[16 * slot:16 * slot + 16]
                if x[0] == (0x1C100000 | slot) and x[2] == PASSES[n]:
                    ks.setdefault((arm, n), []).append(x[1] / PASSES[n])
                slot += 1
    for r in dev["rows"]:
        if r["ok"]:
            dv.setdefault((r["arm"], r["n"]), []).append(r["per_pass"])
    print("icl1 (cycles a pass of the timed TRISC1: arm, N; orrery, device)")
    for arm in ARMS:
        for n in NS:
            if (arm, n) in ks and (arm, n) in dv:
                print(f"  {arm}_N{n}  {statistics.median(ks[(arm, n)]):.1f}  {statistics.median(dv[(arm, n)]):.1f}")


if __name__ == "__main__":
    main()
