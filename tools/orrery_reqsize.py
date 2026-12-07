"""The DRAM request size bench (calib/device/files/test_dram_reqsize_bench.py, kernels/dram_wq_bench.cpp): the channel
bench's G readers (the 64 gate | up cores) on one DRAM bank (0) with requests of 1 / 2 / 4 / 8 pages (the same bytes:
90 x 8 / r requests a core, a bank's next request r + 1 bank-local pages on), on NoC 0 and NoC 1: an endpoint's cost by
the request's size. As orrery_gsplit.py (the G readers over a subset of the DRAM banks) on orrery, from the test's
capture without the device (its NoC 0 and NoC 1 programs): per arm G's time per grid row (median of the row's 8 cores,
us) and the slowest core; with --device <DRAM_GS_JSON> the device's next to it (median over the chips and runs), the
errors and the mean |log| over the rows.

    PYTHONPATH=. python tools/orrery_reqsize.py --bundle <case dir with dump/> [--arms a,b] [--device f.json.gz]
        [k=v ..]
"""
import argparse, copy, gzip, json, math, statistics as st, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import launch
from orrery.bundle import Bundle, Program
from orrery.cache import default_timing

# name: (page offset, page step, noc, pages a request, requests a core)
ARMS = {"r1_b0": (0, 16, 0, 1, 720), "r2_b0": (0, 24, 0, 2, 360), "r4_b0": (0, 40, 0, 4, 180), "r8_b0": (0, 72, 0, 8, 90),
        "r1_b0_n1": (0, 16, 1, 1, 720), "r8_b0_n1": (0, 72, 1, 8, 90)}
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
    off, step, noc, rp, cnt = ARMS[arm]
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
            ra[key] = [addr, (y * G_X + x - G_X0) * G_SPAN + off, cnt, rp, step, 2, 4, rec, slot]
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
    nbytes = 64 * cnt * rp * 1088
    line = f"{arm:9s} " + " ".join(f"{km[y]:6.1f}" for y in sorted(km)) + f" | {kmax:6.1f} ({nbytes / (kmax * MHZ):.1f} B/c)"
    if dev and arm in dev:
        dr, dw = dev[arm]
        e = [km[y] / dr[y] - 1 for y in sorted(km)]
        errs += [abs(math.log(km[y] / dr[y])) for y in km]
        line += ("\n   dev " + " ".join(f"{dr[y]:6.1f}" for y in sorted(dr)) + f" | {dw:6.1f}"
                 + "\n   err " + " ".join(f"{100 * v:+5.0f}%" for v in e) + f" | {100 * (kmax / dw - 1):+5.0f}%")
    print(line, flush=True)
if errs:
    print(f"mean |log| over rows: {st.mean(errs):.3f}")
