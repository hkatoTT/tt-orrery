#!/usr/bin/env python3
"""The calibration suite's data file for a machine from run_bench.sh's output (calib/device/README.md).

    python3 calib/device/make_data.py <ORRERY_CALIB_OUT copy> <machine> [--out calib/data/<machine>.json]

Maps each device bench's answers and captures (<out>/<bench>/..., capture<i>/dump for timed run i) to the suite's
benches (orrery/calib/suite.py): brbench feeds brbench and icache, tensixpipe feeds tensixpipe and guh, nocmc feeds
nocmc and nocmc5. xchg's XCHG_SMALL run names its arms row_s / grid_s: a copy with them renamed row / grid is written
for orrery_xchg.py. A bench whose files are missing is left out (and named).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

# suite bench -> (device bench, timed run, answer file or glob, capture run)
MAP = {
    "cpidiv": [("cpidiv", "cpidiv.json", 0)],
    "brbench": [("brbench", "brbench.json", 0)],
    "icache": [("brbench", "brbench.json", 0)],
    "lsu": [("lsu", "lsu.json", 0)],
    "tensix": [("tensix", "tensix-*.json", 0)],
    "tensixseq": [("tensixseq", "tensixseq-*.json", 0)],
    "tensixpipe": [("tensixpipe", "tensixpipe-*.json", 0)],
    "guh": [("tensixpipe", "tensixpipe-*.json", 0)],
    "noclat": [("noclat", "noclat.json", 0)],
    "nocstream": [("nocstream", "nocstream", 0)],
    "nocmc": [("nocmc", "nocmc.json", 0)],
    "nocmc5": [("nocmc", "nocmc.json", 0)],
    "nochops": [("nochops", "nochops.json", 0)],
    "xchg": [("xchg", "xchg.json", 0), ("xchg", "xchg-small-arms.json", 1)],
    "chan": [("chan", "kernel-all.csv.gz", 0)],
    "dramrw": [("dramrw", "dramrw.json.gz", 0)],
    "gsplit": [("gsplit", "gsplit.json.gz", 0)],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("machine")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    root = a.root.resolve()
    small = root / "xchg" / "xchg-small.json"
    if small.exists():
        d = json.loads(small.read_text())
        d["arms"] = {{"row_s": "row", "grid_s": "grid"}.get(k, k): v for k, v in d.get("arms", {}).items()}
        (root / "xchg" / "xchg-small-arms.json").write_text(json.dumps(d))
    benches, missing = {}, []
    for name, runs in MAP.items():
        out = []
        for dev_bench, ans, cap in runs:
            d = root / dev_bench
            hits = sorted(glob.glob(str(d / ans))) if "*" in ans else [str(d / ans)]
            dev = hits[-1] if hits else ""
            capdir = d / f"capture{cap}"
            ok_dev = dev and (Path(dev).exists() or Path(dev + "-one.json").exists())
            if ok_dev and (capdir / "dump").is_dir():
                out.append({"cap": f"$R/{dev_bench}/capture{cap}", "dev": "$R/" + str(Path(dev).relative_to(root)),
                            "job": f"{dev_bench}{'' if cap == 0 else '-' + str(cap)}"})
            else:
                missing.append(f"{name} ({dev_bench} run {cap})")
        if out:
            benches[name] = out if len(out) > 1 else out[0]
    data = {"_comment": f"made by calib/device/make_data.py from {root}", "machine": a.machine,
            "vars": {"R": "${env:ORRERY_CALIB_R:" + str(root) + "}"}, "benches": benches}
    out = a.out or Path(__file__).resolve().parents[1] / "data" / f"{a.machine}.json"
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {out}: {len(benches)} benches" + (f"; missing: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
