"""The launch floor on orrery: the time a program of a long trace of the same small program takes, by its cores, its
kernels and its circular buffers (CBs), next to the device's. The device test traces N copies of one program a case
and prints "LF <case>: <us> us a program"; the capture is a mock's (capture/mock_plugin.py), assembled with a device
step capture's system (d_<name>, with its programs in c_<name>, and the capture's log cap_<name>.log). orrery runs chip
0 of the capture with tools/orrery_step.py (the dispatcher's kernel config ring planned with beam 8, as a GLM-5.3-Flash
decode step runs); a case's time a program = (end of its last traced program - end of its first) / (N - 2), the
device's from its "LF <case>: <us> us a program" lines.

    PYTHONPATH=. python tools/orrery_launchfloor.py <dir with d_<name>/, c_<name>/, cap_<name>.log> --name <name>
        --device <the device run's log> [--keep out.json]

Prints a section line and one row a case: "  <case>  <orrery us>  <device us>  <orrery / device>".
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MHZ = 1350.0
WARM = {"LGdm_same": 2, "LGdm_alt": 2, "LGrwc32_same": 2, "LGrwc32_alt": 2}  # cases with two warm-up enqueues


def cases_of(log: Path) -> tuple[list[str], int]:
    names, n = [], 0
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"LF (\w+): ", line)
        if m:
            names.append(m.group(1))
        m = re.search(r"LF grid .* (\d+) programs a trace", line)
        if m:
            n = int(m.group(1))
    return names, n


def device_of(raw: Path) -> dict[str, float]:
    out = {}
    for line in raw.read_text(errors="replace").splitlines():
        m = re.search(r"LF (\w+): ([0-9.]+) us a program", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--name", default="lfk69a")
    ap.add_argument("--device", type=Path)
    ap.add_argument("--keep", type=Path, help="keep orrery_step.py's output json here")
    a = ap.parse_args()
    names, n = cases_of(a.case / f"cap_{a.name}.log")
    env = dict(os.environ, PYTHONPATH=str(ROOT), ORRERY_SNAP_EARLY=os.environ.get("ORRERY_SNAP_EARLY", "1"))
    ts = env.get("ORRERY_TIMING_SET", "")
    if "dispatch_ring_beam" not in ts:
        env["ORRERY_TIMING_SET"] = ",".join(filter(None, [ts, "dispatch_ring_beam=8"]))
    with tempfile.TemporaryDirectory() as td:
        out = a.keep or Path(td) / "lf.json"
        r = subprocess.run([sys.executable, str(ROOT / "tools/orrery_step.py"), str(a.case / f"d_{a.name}"),
                            "--keep-payload", "--threads", "2", "--chips", "0", "--skip-unsupported", "--snap-changed",
                            "--out", str(out)], env=env, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            print(f"orrery_step.py failed ({r.returncode}): {r.stderr[-600:]}")
            sys.exit(1)
        o = json.loads(out.read_text())
    dev = device_of(a.device) if a.device else {}
    progs = sorted(o["progs"]["0"])
    print(f"launchfloor ({len(progs)} programs on chip 0, {n} a trace; us a program: orrery, device, orrery / device)")
    i = 0
    for nm in names:
        w = WARM.get(nm, 1)
        seg = progs[i + w: i + w + n]
        i += w + n
        ends = [p[2] for p in seg]
        per = (ends[-1] - ends[1]) / (len(ends) - 2) / MHZ
        d = dev.get(nm)
        print(f"  {nm:14s}  {per:8.3f}" + (f"  {d:8.3f}  {per / d:6.3f}" if d else ""))
    print(f"  (go -> end median {statistics.median((p[2] - p[1]) / MHZ for p in progs):.3f} us)")


if __name__ == "__main__":
    main()
