"""The DRAM stride bench with shared paths (calib/device/files/test_dram_stride4_bench.py, the kernel of the stride
bench kernels/dram_stride3_bench.cpp): the cores of a row / two rows / a column each read one bank, so the traffic
shares one link, one endpoint or two saturated links in a row; one-page (2 KB) DRAM requests at a page step from 1 to
32 cores starting together (a barrier before each of the two runs), reads / writes / read-then-write-back, on orrery
from the test's capture (its programs, one a core set and NoC; each arm's runtime args set here as the test sets
them). Per arm, run 1 (the second, after the barrier): the cycles a request (the median over the cores), the span (the
first start to the last end, over the cores) a request, and the slowest / fastest core; with --device
<DRAM_STRIDE4_JSON> the device's next to it (the medians over the chips) and the mean |log| over the arms.

    PYTHONPATH=. python tools/orrery_dramstride4.py --bundle <case dir with dump/> [--device f.json] [--arms a,b]
        [--json out.json] [k=v ..]
"""
import argparse, copy, json, math, statistics as st, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orrery import launch  # noqa: E402
from orrery.bundle import Bundle, Program  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

COUNT, PAGE, MAGIC, M32 = 64, 2048, 0xD530, 0xFFFFFFFF
MODES = {"r": 0, "w": 1, "m": 2}
CORESETS = {"n1": (1, 1), "n2": (2, 1), "n4": (4, 1), "n8": (8, 1), "n16": (8, 2), "n32": (8, 4)}


def arms() -> dict:  # (the test's _arms, in its order: the slots a x 32 + core)
    a = {}
    R0, R01, C0 = (0, 0, 7, 0), (0, 0, 7, 1), (0, 0, 0, 3)
    a["w_c00_b1"] = ("w", 4, (0, 0, 0, 0), [1], 0)
    a["w_c00_b5"] = ("w", 4, (0, 0, 0, 0), [5], 0)
    a["w_r0_b1"] = ("w", 4, R0, [1] * 8, 0)
    a["w_r0_b5"] = ("w", 4, R0, [5] * 8, 0)
    a["w_r01_b1"] = ("w", 4, R01, [1] * 16, 0)
    a["w_r01_b5"] = ("w", 4, R01, [5] * 16, 0)
    a["w_r0b1_r1b5"] = ("w", 4, R01, [1] * 8 + [5] * 8, 0)
    a["w_r0b5_r1b1"] = ("w", 4, R01, [5] * 8 + [1] * 8, 0)
    a["w_c0_b5"] = ("w", 4, C0, [5] * 4, 0)
    a["w_c0_b1"] = ("w", 4, C0, [1] * 4, 0)
    a["w_r0_b15"] = ("w", 4, R0, [1, 5] * 4, 0)
    a["w_r01_b0"] = ("w", 4, R01, [0] * 16, 0)
    a["w_r0_rr"] = ("w", 4, R0, "rr", 0)
    a["w_r01_rr"] = ("w", 4, R01, "rr", 0)
    a["r_r0_b1"] = ("r", 4, R0, [1] * 8, 0)
    a["r_r01_b1"] = ("r", 4, R01, [1] * 16, 0)
    a["r_r01_b5"] = ("r", 4, R01, [5] * 16, 0)
    a["r_c0_b5"] = ("r", 4, C0, [5] * 4, 0)
    return a


ARMS = arms()


def first_and_step(banks, c):
    return (c * COUNT, 1) if banks == "rr" else (banks[c] + 8 * COUNT * c, 8)


def stats(per):
    """per: [(core, run1 cycles, run1 start, run1 end)] -> (median a request, span a request, slowest, fastest)."""
    t0 = min(p[2] for p in per)
    span = max((p[3] - t0) & M32 for p in per)
    cyc = [p[1] for p in per]
    return st.median(cyc) / COUNT, span / COUNT, max(cyc) / COUNT, min(cyc) / COUNT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--device")
    ap.add_argument("--arms", default="")
    ap.add_argument("--json")
    ap.add_argument("kv", nargs="*")
    a = ap.parse_args()
    tm = default_timing()
    for kv in a.kv:
        k, v = kv.split("=")
        tm[k] = int(v)
    dev = json.load(open(a.device))["arms"] if a.device else None
    b = Bundle.load(a.bundle)
    progs = [p for p in b.programs if any(k["name"] == "dram_stride3_bench" for k in p.d["kernels"])]

    def key_of(p):  # (ncores, noc 1 by the rectangle's corner order)
        k = next(k for k in p.d["kernels"] if k["name"] == "dram_stride3_bench")
        v = next(iter(k["runtime_args"].values()))
        return v[8], int(v[11] > v[13])

    by_key = {key_of(p): p for p in progs}
    errs, out = {"med": [], "span": []}, {}
    sel = a.arms.split(",") if a.arms else list(ARMS)
    for arm in sel:
        mode, depth, (x0, y0, x1, y1), banks, noc = ARMS[arm]
        nx, ny = x1 - x0 + 1, y1 - y0 + 1
        n = nx * ny
        prog = by_key[(n, noc)]
        ai = list(ARMS).index(arm)
        d = copy.deepcopy(prog.d)
        for k in d["kernels"]:
            if k["name"] != "dram_stride3_bench":
                continue
            ra = {}
            for key, v in k["runtime_args"].items():
                x, y = (int(t) for t in key.split(","))
                ci = y * nx + x
                first, step = first_and_step(banks, ci)
                ra[key] = [v[0], first, COUNT, step, MODES[mode], depth, v[6], ai * 32 + ci] + v[8:15]
            k["runtime_args"] = ra
        P = Program(prog.path, d, prog.bins)
        res = launch.run_program(b, P, tm, keep_payload=True)
        per = []
        for cr in res.cores:
            cb = next(c for c in P.cbs(cr.logical) if c["index"] == 0)
            w = struct.unpack_from("<16I", res.run.l1_read(cr.tile, cb["address"] + 4 * PAGE, 64))
            ci = cr.logical[1] * nx + cr.logical[0]
            if w[0] != (MAGIC << 16) | (ai * 32 + ci):
                continue
            per.append((ci, w[5], w[8], w[9]))
        km, ks, kw, kf = stats(per)
        out[arm] = {"orrery": [km, ks, kw, kf]}
        line = f"{arm:22s} orrery {km:7.1f} span {ks:7.1f} (cores {kf:6.1f}..{kw:7.1f})"
        if dev and arm in dev:
            rows = [stats([(v[0], v[2], v[5], v[6]) for v in chip]) for chip in dev[arm]["chips"] if chip]
            dm, ds, dw, df = (st.median(r[i] for r in rows) for i in range(4))
            errs["med"].append(abs(math.log(km / dm)))
            errs["span"].append(abs(math.log(ks / ds)))
            out[arm]["device"] = [dm, ds, dw, df]
            line += f" | device {dm:7.1f} span {ds:7.1f} (cores {df:6.1f}..{dw:7.1f}) | k/d {km / dm:.2f} span {ks / ds:.2f}"
        print(line, flush=True)
    if errs["med"]:
        print(f"mean |log| over {len(errs['med'])} arms: median a request {sum(errs['med']) / len(errs['med']):.3f}, "
              f"span {sum(errs['span']) / len(errs['span']):.3f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
