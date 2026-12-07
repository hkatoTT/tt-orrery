"""The decode matmul's weight stream alone (calib/device/files/test_dm_form_bench.py with its kernels
dm_form_reader.cpp / dm_form_ctrl.cpp) on orrery from the test's capture, next to
the device's records. Each arm (x its runs) is one program: the KDA o_proj's readers (or one bank's, or half a bank's)
streaming their rows of 2,176 B, 4 a chunk, up to `ahead` chunks in flight, on NoC 0 / both / NoC 1. Each reader writes
a record of 32 words at rec + 128 slot of its L1 (t0, t1 after its last chunk landed, the hand-over, the chunks'
landing times). orrery's are read back from the cores' L1 after the run, the device's from the test's records (every
chip, every run; the cores' wall clocks put on one time base with --clock).

Per arm: the span (us, the first t0 to the last t1 of a chip; the device: the mean over chips and runs), and per bank
the mean end of its readers (us from the chip's first t0), the bank's last end, the spread (last - first), the near /
far halves' mean ends (by the device's order within the bank: its 4 earliest / 4 latest readers), the bank's channel
use (its bytes / its last end / 47 B a cycle), and the correlation over cores of orrery's ends with the device's.

    PYTHONPATH=. python tools/orrery_dmform.py <capture dir> [--device <dm_form.json.gz>] [--arms a,b]
        [--clock calib/data/bh-galaxy-clock.json] [--cores] [--json out] [k=v ..]

Without --device: orrery only (the same numbers, no ratios). --cores: every reader's end, by bank.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

MAGIC, M32, MHZ, WORDS = 0xD6F0, 0xFFFFFFFF, 1350.0, 32
KERNEL = "dm_form_reader"
CHAN_BPC = 47.0  # (a DRAM channel's bytes a cycle, as measured on the device)


def recs_of_orrery(b: Bundle, prog, tm: dict) -> dict:
    """{(x, y) logical: record words} of one program run on orrery"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = launch.run_program(b, prog, tm, enqueue=None, snapshot=False)
    tile_of = {cr.logical: cr.tile for cr in r.cores}
    out = {}
    for k in prog.d["kernels"]:
        if k["name"] != KERNEL:
            continue
        for c, a in k["runtime_args"].items():
            x, y = map(int, c.split(","))
            if a[8] == 0:
                continue
            base = a[9] + 128 * a[10]
            w = [int.from_bytes(r.run.l1_read(tile_of[(x, y)], base + 4 * i, 4), "little") for i in range(WORDS)]
            if w[0] == ((MAGIC << 16) | a[10]):
                out[(x, y)] = w
    return out


def ends(recs: dict) -> dict:
    """{(x, y): (end us, start us, hand us)} from the chip's first t0"""
    if not recs:
        return {}
    t0 = min(w[4] for w in recs.values())
    return {xy: (((w[5] - t0) & M32) / MHZ, ((w[4] - t0) & M32) / MHZ, w[7] / MHZ if w[7] else None,
                 [(((w[4] - t0) & M32) + w[12 + c]) / MHZ for c in range(min(16, w[2]))])
            for xy, w in recs.items()}


def device_ends(path: str, clock: dict | None) -> dict:
    """arm -> [{(x, y): (end, start, hand)} per chip and run]"""
    d = json.load(gzip.open(path))
    gx, gy = d["grid"]
    reps, ids = d["reps"], d.get("device_ids") or []
    out = {}
    for arm in d["arms"]:
        runs = []
        for ci, chip in enumerate(d["recs"]):
            off = clock.get(ids[ci], {}) if clock is not None and ci < len(ids) else {}
            for r in range(reps):
                slot = d["all_arms"].index(arm) * reps + r
                got = {}
                for i in range(gx * gy):
                    w = [int(v) for v in chip[i][slot]]
                    if w[0] != ((MAGIC << 16) | slot):
                        continue
                    xy = (i % gx, i // gx)
                    o = int(round(off.get(xy, 0.0)))
                    w[4], w[5] = (w[4] - o) & M32, (w[5] - o) & M32
                    got[xy] = w
                if got:
                    runs.append(ends(got))
        out[arm] = runs
    return out


def mean_hand(runs: list) -> float:
    """the mean time (us from the chip's first t0) NoC 1 came to the readers that had it (the hand-over: x landed),
    over runs"""
    v = [e[1] + e[2] for r in runs for e in r.values() if e[2] is not None]
    return statistics.mean(v) if v else float("nan")


def mean_ends(runs: list) -> dict:
    acc = {}
    for e in runs:
        for xy, v in e.items():
            acc.setdefault(xy, []).append(v[0])
    return {xy: statistics.mean(v) for xy, v in acc.items()}


def quantiles(runs: list, cores: list, qs=(0.25, 0.5, 0.75, 1.0)) -> list:
    """the times (us) by which a bank's chunks (all its readers') had landed qs of them, mean over runs"""
    out = []
    for e in runs:
        t = sorted(x for c in cores if c in e for x in e[c][3])
        if t:
            out.append([t[max(0, int(round(q * len(t))) - 1)] for q in qs])
    return [statistics.mean(v) for v in zip(*out)] if out else []


def banks_of(spec: list) -> dict:
    """{bank: [(x, y) of its readers in m order]} from the test's CORES table (read from the test's source: the test
    imports ttnn) and the arm's spec"""
    import ast

    here = Path(__file__).resolve().parents[1] / "calib" / "device" / "files" / "test_dm_form_bench.py"
    src = here.read_text()
    start = src.index("CORES = {")
    cores = ast.literal_eval(src[start + len("CORES = "): src.index("}", start) + 1])
    banks, sub = spec[0], spec[1]
    return {b: [xy for m, xy in enumerate(cores[b]) if sub is None or m in sub] for b in banks}


def summary(m: dict, banks: dict, order: dict | None = None) -> dict:
    """bank means: last end, spread, near / far halves (by `order`: {bank: cores in the device's end order}), use"""
    last, spread, near, far, use = [], [], [], [], []
    for b, cores in banks.items():
        cs = [c for c in cores if c in m]
        if not cs:
            continue
        o = [c for c in (order or {}).get(b, cs) if c in m]
        h = len(o) // 2
        last.append(max(m[c] for c in cs))
        spread.append(max(m[c] for c in cs) - min(m[c] for c in cs))
        if h:
            near.append(statistics.mean(m[c] for c in o[:h]))
            far.append(statistics.mean(m[c] for c in o[h:]))
        use.append(len(cs) * 64 * 2176 / (max(m[c] for c in cs) * MHZ) / CHAN_BPC)
    f = lambda v: statistics.mean(v) if v else float("nan")  # noqa: E731
    return {"last": f(last), "spread": f(spread), "near": f(near), "far": f(far), "use": f(use)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--device", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--clock", default="", help="the device's per-core clock offsets (calib/data/*-clock.json)")
    ap.add_argument("--cores", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--rate", action="store_true", help="per bank: when 25 / 50 / 75 / 100 % of its chunks had landed")
    ap.add_argument("set", nargs="*", help="timing k=v")
    a = ap.parse_args()
    tm = default_timing()
    for kv in a.set:
        k, v = kv.split("=")
        tm[k] = int(v, 0)
    b = Bundle.load(a.bundle)
    progs = sorted((p for p in b.programs if any(k["name"] == KERNEL for k in p.d["kernels"])), key=lambda p: p.id)
    meta = json.load(gzip.open(Path(a.bundle) / "dm_form.json.gz"))  # (the capture's DM_FORM_JSON: arms, reps, spec)
    clock = None
    if a.clock:
        cj = json.loads(Path(a.clock).read_text())
        clock = {int(dv): {tuple(map(int, k.split(","))): float(v) for k, v in mm.items()} for dv, mm in cj["devices"].items()}
    dev = device_ends(a.device, clock) if a.device else {}
    rows, errs = [], []
    reps = meta["reps"]
    for ai, arm in enumerate(meta["arms"]):
        if a.arms and arm not in a.arms.split(","):
            continue
        spec = meta["spec"][arm]
        banks = banks_of(spec)
        kruns = []
        for r in range(reps):  # (the programs in the order made: arm by arm, run by run)
            kruns.append(ends(recs_of_orrery(b, progs[ai * reps + r], tm)))
        km = mean_ends(kruns)
        kspan = statistics.mean(max(v[0] for v in e.values()) for e in kruns if e)
        dm = mean_ends(dev.get(arm, [])) if arm in dev else {}
        ref = dm if dm else km  # (the halves by the device's order; orrery alone: its own)
        order = {bk: sorted([c for c in cs if c in ref], key=lambda c: ref[c]) for bk, cs in banks.items()}
        ks = summary(km, banks, order)
        row = {"arm": arm, "orrery_span": kspan, "orrery": ks, "orrery_hand": mean_hand(kruns)}
        line = (f"{arm:9s} span orrery {kspan:6.2f}" + "".join(f"  {n} {ks[n]:6.2f}" for n in ("last", "spread", "near",
                "far")) + f"  use {ks['use']:.3f}  hand {row['orrery_hand']:5.2f}")  # fmt: skip
        if dm:
            dspan = statistics.mean(max(v[0] for v in e.values()) for e in dev[arm] if e)
            ds = summary(dm, banks, order)
            cs = [c for c in dm if c in km]
            corr = float("nan")
            if len(cs) > 2:
                import numpy as np

                corr = float(np.corrcoef([dm[c] for c in cs], [km[c] for c in cs])[0, 1])
            row.update({"dev_span": dspan, "dev": ds, "corr": corr, "dev_hand": mean_hand(dev[arm])})
            errs.append(abs(math.log(kspan / dspan)))
            line = (f"{arm:9s} span {kspan:6.2f} / {dspan:6.2f} ({kspan / dspan:.3f})  last {ks['last']:6.2f} / "
                    f"{ds['last']:6.2f}  spread {ks['spread']:5.2f} / {ds['spread']:5.2f}  near {ks['near']:6.2f} / "
                    f"{ds['near']:6.2f}  far {ks['far']:6.2f} / {ds['far']:6.2f}  use {ks['use']:.3f} / {ds['use']:.3f}"
                    f"  corr {corr:+.2f}  hand {row['orrery_hand']:5.2f} / {row['dev_hand']:5.2f}")  # fmt: skip
        print(line)
        if a.rate:
            for bk, cs in banks.items():
                kq = quantiles(kruns, cs)
                dq = quantiles(dev[arm], cs) if dm else []
                print(f"   bank {bk} chunks landed 25/50/75/100 %: orrery " + " ".join(f"{v:6.2f}" for v in kq)
                      + ("  device " + " ".join(f"{v:6.2f}" for v in dq) if dq else ""))
        if a.cores:
            for bk, cs in banks.items():
                o = order[bk] if order else cs
                print(f"   bank {bk}: " + " ".join(f"{c[0]},{c[1]}" for c in o))
                print("     orrery   " + " ".join(f"{km.get(c, float('nan')):5.2f}" for c in o))
                if dm:
                    print("     device " + " ".join(f"{dm.get(c, float('nan')):5.2f}" for c in o))
        rows.append(row)
    if errs:
        print(f"mean |log(orrery / device)| of the spans over {len(errs)} arms: {statistics.mean(errs):.4f}")
    if a.json:
        Path(a.json).write_text(json.dumps({"rows": rows, "mean_abs_log": statistics.mean(errs) if errs else None}))


if __name__ == "__main__":
    main()
