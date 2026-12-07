"""A device profiler zone log (profile_log_device.csv[.gz]) on the chips' common clock.

Each core's zone times are its own wall clock; on a Blackhole Galaxy the clocks of a chip's columns differ by up to
555 cycles (edges ahead, the middle behind; the clock skew bench's table, calib/data/bh-galaxy-clock.json). Compared
raw, a program's cores seem to start 0..690 cycles apart by column; on the common clock they start 0..225 apart, as
the go's multicast route gives (dispatch_go_spread 3). orrery has one clock: compare its zones with this script's output,
never with the raw log, whenever two cores' times meet (an op's span from its first start, one core's start against
another's, a read issued by one core and landed in another).

The log names a chip by its PCIe slot, not its device id, so each physical core gets the median over a Galaxy's
chips of its offset (calib/data/bh-galaxy-clock-phys.json; the columns' pattern is the same on every chip within one
~140-cycle step).

    python tools/orrery_zone_clock.py IN.csv[.gz] OUT.csv.gz [--clock calib/data/bh-galaxy-clock-phys.json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def physical_offsets(clock: Path) -> dict[tuple[int, int], float]:
    """(physical x, y) -> the clock offset (the median over a Galaxy's chips: calib/data/bh-galaxy-clock-phys.json)."""
    return {tuple(map(int, k.split(","))): v for k, v in json.loads(clock.read_text())["offsets"].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--clock", type=Path, default=ROOT / "calib/data/bh-galaxy-clock-phys.json")
    a = ap.parse_args()
    off = physical_offsets(a.clock)
    op = gzip.open if str(a.src).endswith(".gz") else open
    n = miss = 0
    with op(a.src, "rt") as f, gzip.open(a.dst, "wt") as g:
        g.write(f.readline())  # (the ARCH line)
        g.write(f.readline())  # (the header)
        for row in csv.reader(f):
            if len(row) > 5 and row[5].strip().isdigit():
                o = off.get((int(row[1]), int(row[2])))
                if o is None:
                    miss += 1
                else:
                    row[5] = str(int(row[5]) - int(round(o)))
                n += 1
            g.write(",".join(row) + "\n")
    print(f"orrery_zone_clock: {n} zone rows, {miss} on cores without an offset (left as they were) -> {a.dst}")


if __name__ == "__main__":
    main()
