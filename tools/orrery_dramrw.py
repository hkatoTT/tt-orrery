"""DRAM reads with DRAM writes beside them on orrery: the programs of calib/device/files/test_dram_rw_bench.py
(kernels/dram_rw_bench.cpp) as captured without the device (the capture keeps one program a shape: G alone, W32 alone,
G + W32, G + W8; each arm's runtime args are made here as the test makes them), each run from a booted chip; every
core's record read back from its L1 shard, next to the device's (the test's DRAM_RW_JSON output, dramrw.json.gz: per
arm G's time per grid row, W's time and a write's ack, the median over the chips and runs).

    PYTHONPATH=. python tools/orrery_dramrw.py <case dir with dump/> [--device dramrw.json.gz] [--set k=v ..]
        [--arms a,b] [--harvest 0x..] [--detail]
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle, Program  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

BANKS, G_X0, G_X, G_Y, G_SPAN, G_COUNT = 8, 4, 8, 8, 896, 90
W_BASE, W_SPAN, MAGIC, MHZ = 64 * 896 // 8, 1792, 0xD3A0, 1350.0
ARMS = {  # (the test's)
    "g": (True, None), "w2k": (False, (8, "2k", 1, 0, 64)), "w64": (False, (8, "64", 1, 0, 128)),
    "g_w2k": (True, (8, "2k", 1, 0, 64)), "g_w64": (True, (8, "64", 1, 0, 128)),
    "g_w2k_i500": (True, (8, "2k", 1, 500, 64)), "g_w64_i100": (True, (8, "64", 1, 100, 128)),
    "g_w2k8": (True, (2, "2k", 1, 0, 64)), "w2kp": (False, (8, "2k", 0, 0, 256)),
    "g_w2kp": (True, (8, "2k", 0, 0, 256)), "w64hot": (False, (8, "hot", 0, 0, 256)),
}


def w_args(addr, x, y, kind, ack, interval, count, rec, slot):
    b, k = x + 4 * (y % 2), y // 2
    first = b + BANKS * (W_BASE + k * W_SPAN)
    if kind == "2k":
        nbytes, step = 2048, 16
    elif kind == "64":
        nbytes, step = 64, 8
    else:
        nbytes, step, first = 64, 0, BANKS * W_BASE
    return [addr, first, count, nbytes, step, interval, ack, rec, slot]


def shape(prog) -> tuple[bool, int]:
    """(G there, W's rows) of a captured program."""
    g, rows = False, 0
    for k in prog.d["kernels"]:
        if k["name"] != "dram_rw_bench":
            continue
        cores = [tuple(int(v) for v in c.split(",")) for c in k["runtime_args"]]
        if k["compile_time_args"][1] == 0:
            g = True
        else:
            rows = max(y for _, y in cores) + 1
    return g, rows


def arm_program(prog, arm: str, slot: int) -> Program:
    g, wc = ARMS[arm]
    d = copy.deepcopy(prog.d)
    for k in d["kernels"]:
        if k["name"] != "dram_rw_bench":
            continue
        any_args = next(iter(k["runtime_args"].values()))
        addr, rec = any_args[0], any_args[7]
        ra = {}
        for key in k["runtime_args"]:
            x, y = (int(v) for v in key.split(","))
            if k["compile_time_args"][1] == 0:
                i = y * G_X + (x - G_X0)
                ra[key] = [addr, i * G_SPAN, G_COUNT, 8, 9, 2, 4, rec, slot]
            else:
                ra[key] = w_args(addr, x, y, *wc[1:], rec, slot)
        k["runtime_args"] = ra
    return Program(prog.path, d, prog.bins)


def run_arm(b, progs, arm, timing, harvest=None) -> dict:
    g, wc = ARMS[arm]
    want = (g, wc[0] if wc else 0)
    prog = next(p for p in progs if shape(p) == want)
    slot = 3 * list(ARMS).index(arm)
    p2 = arm_program(prog, arm, slot)
    res = launch.run_program(b, p2, timing, keep_payload=True, harvest=harvest)
    rec = next(iter(next(k for k in p2.d["kernels"] if k["name"] == "dram_rw_bench")["runtime_args"].values()))[7]
    out = {"g_rows": {}, "w_t": [], "w_lat": [], "w_max": [], "cycles": res.cycles, "w_core": {}}
    for cr in res.cores:
        w = struct.unpack_from("<16I", res.run.l1_read(cr.tile, rec + 64 * slot, 64))
        if w[0] != (MAGIC << 16) | slot:
            continue
        dt = (w[3] - w[2]) & 0xFFFFFFFF
        if w[1] == 0:
            out["g_rows"].setdefault(cr.logical[1], []).append(dt / MHZ)
        else:
            out["w_t"].append(dt / MHZ)
            out["w_core"].setdefault(tuple(cr.logical), []).append(dt / MHZ)
            if wc and wc[2]:
                out["w_lat"].append(w[5] / max(w[4], 1))
                out["w_max"].append(w[6])
    return out


def device_arm(dev, arm) -> dict | None:
    row = next((r for r in dev["rows"] if r["arm"] == arm), None)
    if row is None:
        return None
    g, wc = ARMS[arm]
    out = {"g_rows": {}, "w_t": [], "w_lat": [], "w_max": [], "w_core": {}}
    for recs in row["chips"]:
        for r, lx, ly, role, dt, cnt, lsum, lmax, lmin, tl in recs:
            if role == 0:
                out["g_rows"].setdefault(ly, []).append(dt / MHZ)
            else:
                out["w_t"].append(dt / MHZ)
                out["w_core"].setdefault((lx, ly), []).append(dt / MHZ)
                if wc and wc[2]:
                    out["w_lat"].append(lsum / max(cnt, 1))
                    out["w_max"].append(lmax)
    return out


def med(v):
    return statistics.median(v) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--harvest", type=lambda s: int(s, 0), default=None)
    ap.add_argument("--detail", action="store_true", help="each writer's time (orrery / device median)")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(args.device, "rt")) if args.device else None
    b = Bundle.load(args.case)
    progs = [p for p in b.programs if any(k["name"] == "dram_rw_bench" for k in p.d["kernels"])]
    for arm in args.arms.split(","):
        k = run_arm(b, progs, arm, timing, args.harvest)
        d = device_arm(dev, arm) if dev else None
        rows = sorted(k["g_rows"])
        line = f"{arm:11s} G rows " + " ".join(
            f"{y}:{med(k['g_rows'][y]):.1f}" + (f"/{med(d['g_rows'].get(y, [])):.1f}" if d else "") for y in rows)
        if k["w_t"]:
            line += f" | W {med(k['w_t']):.2f}" + (f"/{med(d['w_t']):.2f}" if d else "") + " us"
        if k["w_lat"]:
            line += f", ack {med(k['w_lat']):.0f}" + (f"/{med(d['w_lat']):.0f}" if d else "") + " cycles"
        print(line + "   (orrery/device)", flush=True)
        if args.detail and k["w_core"]:
            for y in sorted({c[1] for c in k["w_core"]}):
                print("    W row %d: " % y + " ".join(
                    f"x{c[0]} {med(k['w_core'][c]):.2f}" + (f"/{med(d['w_core'].get(c, [])):.2f}" if d else "")
                    for c in sorted(k["w_core"]) if c[1] == y))


if __name__ == "__main__":
    main()
