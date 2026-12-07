"""One core's multicasts to rows, columns and squares of 1 / 2 / 4 / 8 cores and a far 2 x 2 on each NoC
(calib/device/files/test_nocmc_hops_bench.py, kernels/nocmc_bench.cpp; the target of noc_mc_hop_fixed: the port time a
packet by the hops to the farthest destination) on orrery, from the test's capture without the device (hops1 on NoC 1,
hops0 on NoC 0): each case's cycles a transfer from the sender's L1 records; with --device <NOCHOPS_JSON> the device's
median over the chips, k/d and the mean |log|.

    PYTHONPATH=. python tools/orrery_nochops.py --bundle <case dir with dump/> [--device f.json] [--quiet] [k=v ..]
"""
import argparse, json, math, statistics as st, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import launch
from orrery.bundle import Bundle
from orrery.cache import default_timing

ap = argparse.ArgumentParser()
ap.add_argument("--device")
ap.add_argument("--bundle", required=True)
ap.add_argument("--quiet", action="store_true")
ap.add_argument("kv", nargs="*")
a = ap.parse_args()
tm = default_timing()
for kv in a.kv:
    k, v = kv.split("="); tm[k] = int(v)
dev = json.load(open(a.device)) if a.device else None
b = Bundle.load(a.bundle)
out = {}
errs = []
for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
    k = next((k for k in prog.d["kernels"] if k["name"] == "nocmc_bench"), None)
    if k is None:
        continue
    (core, args), = [(tuple(int(v) for v in ck.split(",")), a2) for ck, a2 in k["runtime_args"].items()]
    base, n = args[1], args[3]
    arm = "hops1" if base == 0 else "hops0"
    res = launch.run_program(b, prog, tm, keep_payload=True)
    cr = next(c for c in res.cores if c.logical == core)
    cb = next(c for c in prog.cbs(core) if c["index"] == 0)
    raw = res.run.l1_read(cr.tile, cb["address"] + 64 * base, 64 * n)
    phys = cr.physical
    rows = dev["arms"][arm] if dev else None
    if not a.quiet:
        print(f"{arm} (sender logical {core}, physical {tuple(phys)})")
    for c in range(n):
        w = struct.unpack_from("<16I", raw, 64 * c)
        ca = args[4 + 8 * c: 12 + 8 * c]
        kind, x0, y0, x1, y1, dests, size, reps = ca
        ku = w[10] / reps if w[0] == (0xC0D3 << 16) | c else float("nan")
        out[(arm, c)] = ku
        line = f"  case {c:2d} kind {kind} rect ({x0},{y0})-({x1},{y1}) dests {dests:2d} {size // 1024:2d} KB  orrery {ku:8.1f}"
        if rows:
            du = st.median(rows[c]["per_transfer"])
            line = f"  {rows[c]['name']:24s} dests {dests:2d} orrery {ku:8.1f} device {du:8.1f} k/d {ku / du:5.2f}"
            errs.append(abs(math.log(ku / du)))
        if not a.quiet:
            print(line)
if errs:
    print(f"mean |log| {st.mean(errs):.3f} over {len(errs)} cases")
