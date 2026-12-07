"""The back-to-back NoC bench (calib/device/files/test_nocstream_bench.py, kernels/nocstream_bench.cpp; a capture of
the device run's binaries, e.g. under the mock) on orrery next to the device.
Each case alone (the program's runtime args rewritten: that case only, `reps` batches, the many-core programs aligned
on 2^align cycle boundaries as on the device), records read back from each core's L1.
  python tools/orrery_nocstream.py <bundle dir> <device prefix> [--reps 2] [--sets one,12,64,120]
     [--cases substr,..] [--risc brisc,ncrisc] [--one self] [--align 18]    (timing: ORRERY_TIMING / ORRERY_TIMING_SET)
The device files are <prefix>-one.json and <prefix>-many.json (e.g. nocstream-one.json / nocstream-many.json).
--one self: the one-core programs are test_nocstream_self's (the device's <prefix>-self.json); --one hold:
test_nocstream_hold's (<prefix>-hold.json: the polls a batch past the first a transfer, record word 14, printed after
the times); only the device files that exist are read."""
import argparse, copy, json, statistics, struct, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from orrery import launch
from orrery.bundle import Bundle, Program
from orrery.cache import default_timing
A0 = 9
ap = argparse.ArgumentParser(); ap.add_argument("case"); ap.add_argument("dev")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--sets", default="one,1,12,64,120")
ap.add_argument("--cases", default=""); ap.add_argument("--risc", default="brisc,ncrisc"); ap.add_argument("--align", type=int, default=18)
ap.add_argument("--one", default="one", choices=["one", "self", "hold", "hold2"])
a = ap.parse_args()
tm = default_timing()
b = Bundle.load(a.case)
_P = __import__("pathlib").Path
dev = {t: json.load(open(f"{a.dev}-{t}.json")) for t in ("one", "many", "self", "hold", "hold2") if _P(f"{a.dev}-{t}.json").exists()}
if a.one != "one":
    dev["one"] = dev[a.one]
progs = []
for prog in sorted(b.programs, key=lambda p: p.id):
    k = next((k for k in prog.d["kernels"] if k["name"] == "nocstream_bench"), None)
    if k is None: continue
    ra = k["runtime_args"]; first = next(iter(ra.values()))
    risc = "brisc" if first[2] == 0 else "ncrisc"; ncores = len(ra)
    test = "many" if first[6] else "one"
    progs.append((prog, k, risc, ncores, test))
# the device's programs in order per test: one: (brisc, ncrisc); many: risc x sets in order
want_sets = a.sets.split(","); want_cases = [c for c in a.cases.split(",") if c]
for prog, k, risc, ncores, test in progs:
    sname = "one" if test == "one" else str(ncores)
    if risc not in a.risc.split(",") or sname not in want_sets: continue
    drun = next(r for r in dev[test]["runs"] if r["risc"] == risc and r["set"] == sname)
    ra0 = next(iter(k["runtime_args"].values())); n = ra0[4]
    for c in range(n):
        name = drun["rows"][c]["name"]
        if want_cases and not any(w in name for w in want_cases): continue
        d2 = copy.deepcopy(prog.d)
        k2 = next(kk for kk in d2["kernels"] if kk["name"] == "nocstream_bench")
        for key, args in k2["runtime_args"].items():
            args[A0:A0 + 6] = args[A0 + 6 * c:A0 + 6 * c + 6]
            args[4] = 1; args[5] = a.reps
            if test == "many": args[6] = a.align
        p2 = Program(prog.path, d2, prog.bins)
        res = launch.run_program(b, p2, tm, keep_payload=True)
        per, kpolls = [], []
        for cr in res.cores:
            cb = next(x for x in p2.cbs(cr.logical) if x["index"] == 0)
            w = struct.unpack("<16I", res.run.l1_read(cr.tile, cb["address"], 64))
            if w[0] >> 16 != 0xC0D3: per.append(float("nan")); continue
            per.append(w[8] / a.reps)
            kpolls.append(w[14] / a.reps)
        dp = [statistics.median(p) for p in drun["rows"][c]["per_batch"]]
        dmx = [max(p) for p in drun["rows"][c]["per_batch"]]
        ksm, ksx = statistics.median(per), max(per)
        cnt = drun["rows"][c]["count"]
        print(f"{risc:6s} {sname:>4s} {name:36s} device {statistics.median(dp):9.1f} (slowest {statistics.median(dmx):9.1f})  "
              f"orrery {ksm:9.1f} (slowest {ksx:9.1f})  k/d {ksm / statistics.median(dp):5.2f} / {ksx / statistics.median(dmx):5.2f}"
              f"  [{res.wall_s:.1f} s]"
              + (f"  polls device {statistics.median(statistics.median(p) for p in drun['rows'][c]['polls']):6.2f} orrery "
                 f"{statistics.median(kpolls):6.2f}" if drun["rows"][c].get("polls") else ""), flush=True)
