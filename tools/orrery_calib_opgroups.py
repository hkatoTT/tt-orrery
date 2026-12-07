"""tools/orrery_fit.py's groups as rows for the calibration suite (orrery/calib/suite.py: the benches dramrows,
ring and ops): one line a target, "  <name>  orrery  device", under a line naming the group. The device values are
orrery_fit.py's (one machine's answers); the bundles from ORRERY_BUNDLES. DRAM rows: each grid row's median and the slowest core are rows of their own.

    PYTHONPATH=. python tools/orrery_calib_opgroups.py <group,..>      (dmm, exp, expw, blind, ring, dram)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import orrery_fit  # noqa: E402

from orrery import cache  # noqa: E402


def main() -> None:
    groups = set(sys.argv[1].split(","))
    timing = cache.default_timing()
    for g, name, dev, out in orrery_fit.evaluate(timing, groups):
        if g == "dram":
            rows, slow = out
            print(f"dram-{name.replace(' ', '-')}")
            for i, (k, d) in enumerate(zip(rows, dev[0])):
                print(f"  row {i}  {k:.3f}  {d:.3f}")
            print(f"  slowest  {slow:.3f}  {dev[1]:.3f}")
        else:
            print(g)
            print(f"  {name}  {out:.3f}  {dev:.3f}")


if __name__ == "__main__":
    main()
