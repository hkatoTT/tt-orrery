"""DRAM writes under a fixed read load, write by write, on orrery: the programs of
calib/device/files/test_dram_wq_bench.py (kernels/dram_wq_bench.cpp) as captured without the device (the capture keeps
one program a shape: G alone, W8 alone, G + W8, G + W32, G + W1, W32 alone; each arm's runtime args are made here as
the test makes them), each run from a booted chip; every core's record and every writer's log of bursts read back from
its L1 shard, next to the device's (the test's DRAM_WQ_JSON output: per arm G's time per grid row, W's time and its
bursts' ack latency, over the chips and runs). The arms of test_dram_wbw_bench.py (one bank's write rate) run from the
same kernel.

    PYTHONPATH=. python tools/orrery_dramwq.py <case dir with dump/> [--device dramwq.json.gz] [--set k=v ..]
        [--arms a,b]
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
W_BASE, W_SPAN, MAGIC, MHZ, PAGE, NREC, LOG = 64 * 896 // 8, 1792, 0xD3A1, 1350.0, 1088, 48, 128
ARMS = {  # (the test's) name: (G on, W: None or (rows, cols, kind, burst, interval, count))
    "w8_2k": (False, (2, 4, "2k", 1, 0, 64)),
    "g": (True, None),
    "g_w8_64": (True, (2, 4, "64", 1, 0, 128)),
    "g_w8_512": (True, (2, 4, "512", 1, 0, 128)),
    "g_w8_2k": (True, (2, 4, "2k", 1, 0, 64)),
    "g_w8_8k": (True, (2, 4, "8k", 1, 0, 32)),
    "g_w8_2k_b4": (True, (2, 4, "2k", 4, 0, 64)),
    "g_w8_2k_b16": (True, (2, 4, "2k", 16, 0, 64)),
    "g_w32_2k": (True, (8, 4, "2k", 1, 0, 64)),
    "g_w1_2k": (True, (1, 1, "2k", 1, 0, 64)),
    "w32hot_b1": (False, (8, 4, "hot", 1, 0, 64)),
    "w32hot_post": (False, (8, 4, "hot", 0, 0, 256)),
    # the write-rate arms (test_dram_wbw_bench.py): one bank's write rate, every writer 2 KB writes into bank 0 (each
    # its own 128 bank-local pages), a barrier every 16 writes / posted / each write acked
    "w8b0_b16": (False, (2, 4, "2k0", 16, 0, 64)),
    "w32b0_b16": (False, (8, 4, "2k0", 16, 0, 64)),
    "w32b0_post": (False, (8, 4, "2k0", 0, 0, 64)),
    "w32b0_b1": (False, (8, 4, "2k0", 1, 0, 64)),
}
SIZES = {"64": (64, 8), "512": (512, 8), "2k": (2048, 16), "8k": (8192, 64)}


def w_args(addr, x, y, kind, burst, interval, count, rec, slot, log):
    b, k = x + 4 * (y % 2), y // 2
    first = b + BANKS * (W_BASE + k * W_SPAN)
    if kind == "hot":
        nbytes, step, first = 64, 0, BANKS * W_BASE
    elif kind == "2k0":  # (the write-rate arms: bank 0, writer y * 4 + x's own 128 bank-local pages)
        nbytes, step, first = 2048, 16, BANKS * (W_BASE + (4 * y + x) * 128)
    else:
        nbytes, step = SIZES[kind]
    return [addr, first, count, nbytes, step, interval, burst, rec, slot, log]


def shape(prog) -> tuple[bool, int, int]:
    """(G there, W's rows, W's cols) of a captured program."""
    g, rows, cols = False, 0, 0
    for k in prog.d["kernels"]:
        if k["name"] != "dram_wq_bench":
            continue
        cores = [tuple(int(v) for v in c.split(",")) for c in k["runtime_args"]]
        if k["compile_time_args"][1] == 0:
            g = True
        else:
            rows = max(y for _, y in cores) + 1
            cols = max(x for x, _ in cores) + 1
    return g, rows, cols


def arm_program(prog, arm: str, slot: int) -> Program:
    g, wc = ARMS[arm]
    d = copy.deepcopy(prog.d)
    for k in d["kernels"]:
        if k["name"] != "dram_wq_bench":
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
                ra[key] = w_args(addr, x, y, *wc[2:], rec, slot, rec + 64 * NREC + 4 * LOG * slot)
        k["runtime_args"] = ra
    return Program(prog.path, d, prog.bins)


def run_arm(b, progs, arm, timing) -> dict:
    g, wc = ARMS[arm]
    want = (g, wc[0] if wc else 0, wc[1] if wc else 0)
    prog = next(p for p in progs if shape(p) == want)
    slot = 3 * list(ARMS).index(arm)
    p2 = arm_program(prog, arm, slot)
    res = launch.run_program(b, p2, timing, keep_payload=True)
    rec = next(iter(next(k for k in p2.d["kernels"] if k["name"] == "dram_wq_bench")["runtime_args"].values()))[7]
    out = {"g_rows": {}, "w_t": [], "lat": [], "ack_t": [], "w_core": {}}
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
            nb = min(w[12], 64)
            if wc and wc[3] and nb:
                lg = struct.unpack_from(f"<{LOG}I", res.run.l1_read(cr.tile, rec + 64 * NREC + 4 * LOG * slot, 4 * LOG))
                out["lat"] += lg[:nb]
                out["ack_t"] += lg[64:64 + nb]
    return out


def device_arm(dev, arm) -> dict | None:
    row = next((r for r in dev["rows"] if r["arm"] == arm), None)
    if row is None:
        return None
    out = {"g_rows": {}, "w_t": [], "lat": [], "ack_t": [], "w_core": {}}
    for recs in row["chips"]:
        for r in recs:
            run, lx, ly, role, dt = r[:5]
            if role == 0:
                out["g_rows"].setdefault(ly, []).append(dt / MHZ)
            else:
                out["w_t"].append(dt / MHZ)
                out["w_core"].setdefault((lx, ly), []).append(dt / MHZ)
                if len(r) > 11:
                    out["lat"] += r[11]
                    out["ack_t"] += r[12]
    return out


def med(v):
    return statistics.median(v) if v else float("nan")


def pct(v, q):
    return sorted(v)[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(args.device, "rt")) if args.device else None
    b = Bundle.load(args.case)
    progs = [p for p in b.programs if any(k["name"] == "dram_wq_bench" for k in p.d["kernels"])]
    for arm in args.arms.split(","):
        k = run_arm(b, progs, arm, timing)
        d = device_arm(dev, arm) if dev else None
        rows = sorted(k["g_rows"])
        line = f"{arm:12s} G rows " + " ".join(
            f"{y}:{med(k['g_rows'][y]):.1f}" + (f"/{med(d['g_rows'].get(y, [])):.1f}" if d else "") for y in rows)
        if k["w_t"]:
            line += f" | W {med(k['w_t']):.2f}" + (f"/{med(d['w_t']):.2f}" if d else "") + " us"
        if k["lat"]:
            line += (f", burst ack med {med(k['lat']):.0f}" + (f"/{med(d['lat']):.0f}" if d else "")
                     + f" p90 {pct(k['lat'], 0.9):.0f}" + (f"/{pct(d['lat'], 0.9):.0f}" if d else "")
                     + f" max {max(k['lat']):.0f}" + (f"/{max(d['lat']) if d['lat'] else 0:.0f}" if d else ""))
        print(line + "   (orrery/device)", flush=True)


if __name__ == "__main__":
    main()
