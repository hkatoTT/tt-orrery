"""The fabric pass-through bench (calib/device/files/test_fab_ar_bench.py, kernels/fab_ar_bench.cpp; a capture ships as
examples/captures/fab_ar, 32 chips, with the device's answer) on orrery next to the device: each case's second call
(its first traced one) alone on the booted 32-chip system (orrery_step.py --first k --count k+1 --zones-csv), its
zones' round length / send / wait (orrery/fabar.py) against the device profile's (the case's traced calls:
invocations 1 .. per_case-1 of each case, chip by chip).

    PYTHONPATH=. python tools/orrery_fabar.py <capture> --device <profile_log_device.csv[.gz]> [--threads 2]
        [--cases f1@1,..] [--per-case 7] [--set k=v,..] [--kernel-src K --compiled-as PATH] [--only a,b] [--json out]

--kernel-src / --compiled-as: for a capture without its ELF build logs, the zone ids are rebuilt from the kernel source
and the path the device build compiled it from (default for --compiled-as: $ORRERY_FABAR_COMPILED_AS).

Prints per case "<case> period: orrery <us> / device <us>" (and send, wait) and the mean |log| of the periods."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import fabar  # noqa: E402

CASES = "f1@1,f2@1,f1,f2,fm,bm,bm2,bml2,f1n,f2n,f1@64,f1@1:64,f2@1:64"


def bench_enqueues(cap: Path) -> list[int]:
    """the capture's enqueues whose programs run fab_ar_bench, in order"""
    seq = [json.loads(x) for x in (cap / "dump" / "seq.jsonl").read_text().splitlines() if x.strip()]
    names = {}
    out = []
    for e in seq:
        pids = [rg["pid"] for rg in e["ranges"]]
        hit = False
        for pid in pids[:1]:
            if pid not in names:
                d = json.loads((cap / "dump" / f"program_{pid}.json").read_text())
                names[pid] = " ".join(k.get("name", "") for k in d.get("kernels", []))
            hit = "fab_ar_bench" in names[pid]
        if hit:
            out.append(e["n"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, required=True)
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--per-case", type=int, default=7, help="device invocations a case (eager + 2 x traced reps)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--set", default="", help="ORRERY_TIMING_SET for the orrery runs")
    ap.add_argument("--kernel-src", type=Path, default=None, help="the bench kernel (zone ids when the capture's "
                    "build logs are not at hand)")
    ap.add_argument("--compiled-as", default=os.environ.get("ORRERY_FABAR_COMPILED_AS"),
                    help="with --kernel-src: the kernel's path as the device build compiled it (it enters the zone ids)")
    ap.add_argument("--only", default="", help="comma list: run only these cases (by name)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    cases = a.cases.split(",")
    ks = bench_enqueues(a.case)
    if len(ks) != 4 * len(cases):
        print(f"(warning: {len(ks)} bench enqueues for {len(cases)} cases of 4)")
    ids = fabar.zone_ids(a.kernel_src, a.compiled_as) if a.kernel_src else None
    dev = fabar.invocations(fabar.load(a.device, ids))
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    if a.set:
        env["ORRERY_TIMING_SET"] = a.set
    res, errs = {}, []
    with tempfile.TemporaryDirectory() as td:
        only = {c for c in a.only.split(",") if c}
        for i, case in enumerate(cases):
            if 4 * i + 1 >= len(ks):
                break
            if only and case not in only:
                continue
            k = ks[4 * i + 1]
            z = Path(td) / f"z{i}.csv"
            p = subprocess.run([sys.executable, str(root / "tools" / "orrery_step.py"), str(a.case), "--keep-payload",
                                "--threads", str(a.threads), "--until", "100000000", "--first", str(k), "--count",
                                str(k + 1), "--zones-csv", str(z)], env=env, capture_output=True, text=True)
            if p.returncode != 0 or not z.exists():
                print(f"{case}: orrery did not run ({p.stderr.strip().splitlines()[-1:] if p.stderr else ''})")
                continue
            ksum = fabar.summarize(fabar.invocations(fabar.load(z, ids)), [0])
            dsum = fabar.summarize(dev, list(range(a.per_case * i + 1, a.per_case * (i + 1))))
            res[case] = {"orrery": ksum, "device": dsum}
            if not ksum or not dsum:
                print(f"{case}: no zones (orrery {bool(ksum)}, device {bool(dsum)})")
                continue
            for key in ("period", "send", "wait"):
                print(f"{case} {key}: orrery {ksum[key]:.3f} / device {dsum[key]:.3f} us")
            errs.append(abs(math.log(ksum["period"] / dsum["period"])))
    if errs:
        print(f"mean |log| of the periods over {len(errs)} cases: {sum(errs) / len(errs):.4f}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
