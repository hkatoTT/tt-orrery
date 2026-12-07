"""The channel bench's G readers (the 64 gate | up cores) over a subset of the DRAM banks
(calib/device/files/test_dram_gsplit_bench.py, kernels/dram_wq_bench.cpp) on orrery, from the test's capture without
the device (its NoC 0 and NoC 1 programs): per arm G's time per grid row (median of the row's 8 cores, us) and the
slowest core; with --device <DRAM_GS_JSON> the device's next to it (median over the chips and runs), the errors and the
mean |log| over the rows.

    PYTHONPATH=. python tools/orrery_gsplit.py --bundle <case dir with dump/> [--arms a,b] [--device f.json.gz] [k=v ..]
"""
import argparse, copy, gzip, json, math, statistics as st, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import launch
from orrery.bundle import Bundle, Program
from orrery.cache import default_timing

ARMS = {"all": (0, 9, 0), "p04": (0, 36, 0), "p15": (1, 36, 0), "p26": (2, 36, 0), "p37": (3, 36, 0),
        "even": (0, 18, 0), "odd": (1, 18, 0), **{f"b{k}": (k, 72, 0) for k in range(8)},
        "all_n1": (0, 9, 1), "even_n1": (0, 18, 1), "odd_n1": (1, 18, 1)}
G_X0, G_X, G_SPAN, G_COUNT, MAGIC, MHZ = 4, 8, 896, 90, 0xD3A1, 1350.0
ap = argparse.ArgumentParser()
ap.add_argument("--arms", default=",".join(ARMS))
ap.add_argument("--device")
ap.add_argument("--bundle", required=True)
ap.add_argument("kv", nargs="*")
a = ap.parse_args()
tm = default_timing()
for kv in a.kv:
    k, v = kv.split("="); tm[k] = int(v)
dev = None
if a.device:
    dj = json.load(gzip.open(a.device, "rt"))
    dev = {}
    for r in dj["rows"]:
        rows, worst = {}, []
        for recs in r["chips"]:
            per = {}
            for rr in recs:
                run, lx, ly, role, dt = rr[:5]
                rows.setdefault(ly, []).append(dt / MHZ)
                per[run] = max(per.get(run, 0), dt / MHZ)
            worst += per.values()
        dev[r["arm"]] = ({y: st.median(v) for y, v in rows.items()}, st.median(worst))
b = Bundle.load(a.bundle)
progs = {}
for p in b.programs:
    k = next(k for k in p.d["kernels"] if k["name"] == "dram_wq_bench")
    progs[next(iter(k["runtime_args"].values()))[8] != 0] = p  # (slot 45: the NoC 1 program, captured second)
errs = []
for arm in a.arms.split(","):
    off, step, noc = ARMS[arm]
    prog = progs[bool(noc)]
    slot = 3 * list(ARMS).index(arm)
    d = copy.deepcopy(prog.d)
    for k in d["kernels"]:
        if k["name"] != "dram_wq_bench":
            continue
        a0 = next(iter(k["runtime_args"].values()))
        addr, rec = a0[0], a0[7]
        ra = {}
        for key in k["runtime_args"]:
            x, y = (int(v) for v in key.split(","))
            ra[key] = [addr, (y * G_X + x - G_X0) * G_SPAN + off, G_COUNT, 8, step, 2, 4, rec, slot]
        k["runtime_args"] = ra
    res = launch.run_program(b, Program(prog.path, d, prog.bins), tm, keep_payload=True)
    rows = {}
    for cr in res.cores:
        w = struct.unpack_from("<16I", res.run.l1_read(cr.tile, rec + 64 * slot, 64))
        if w[0] != (MAGIC << 16) | slot:
            continue
        rows.setdefault(cr.logical[1], []).append(((w[3] - w[2]) & 0xFFFFFFFF) / MHZ)
    km = {y: st.median(v) for y, v in rows.items()}
    kmax = max(max(v) for v in rows.values())
    line = f"{arm:7s} " + " ".join(f"{km[y]:6.1f}" for y in sorted(km)) + f" | {kmax:6.1f}"
    if dev and arm in dev:
        dr, dw = dev[arm]
        e = [km[y] / dr[y] - 1 for y in sorted(km)]
        errs += [abs(math.log(km[y] / dr[y])) for y in km]
        line += ("\n   dev " + " ".join(f"{dr[y]:6.1f}" for y in sorted(dr)) + f" | {dw:6.1f}"
                 + "\n   err " + " ".join(f"{100 * v:+5.0f}%" for v in e) + f" | {100 * (kmax / dw - 1):+5.0f}%")
    print(line, flush=True)
if errs:
    print(f"mean |log| over rows: {st.mean(errs):.3f}")
