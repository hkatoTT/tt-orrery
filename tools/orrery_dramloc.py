"""DRAM reads by core location (calib/device/files/test_dram_loc_bench.py with kernels/dram_many_bench.cpp, or
test_dram_dp_bench.py with kernels/dram_dp_bench.cpp: decode_prepare's reader bursts) on orrery from the test's
capture, next to the device's records, per core location.

The device's records are indexed by logical core; each chip's logical columns are mapped to its PHYSICAL Tensix columns
through its harvesting mask (the capture's dump/system.json, or --system), and only the chips whose harvested column is
on the same side as the chip orrery runs are taken (--same-harvest: only the chips harvested exactly as it). orrery runs the
capture's programs (one an arm, in id order when the capture has no seq.jsonl) with that chip's harvest (--harvest).

    PYTHONPATH=. python tools/orrery_dramloc.py <capture dir> --device <records.json.gz> [--arms a,b]
        [--kernel dram_many_bench|dram_dp_bench] [--metric wait|first|own] [--harvest H] [--same-harvest]
        [--system system.json] [--predict] [k=v ..]

Per arm: the mean over the cells (physical x, y) per physical column and per row, device / orrery / ratio, then a line
"SUM <arm> level <orrery mean / device mean> cell <mean |log(orrery / device)| over the cells> shape <the same after each
side divided by its mean> corr <..> slope <orrery on device>". --metric wait: the blocks' mean barrier wait (cycles,
record word 6 / count); first: the first block's (word 9: all cores starting together, as one op's burst); own: t1 - t0.
--predict: orrery only (the device column repeats orrery's), for a prediction written before the device runs.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics as st
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing, named_timing  # noqa: E402

MAGIC, M32 = 0xD5A0, 0xFFFFFFFF
TCOLS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16]  # (Blackhole's Tensix columns; mask bit i: TCOLS[i] off)


def phys_cols(mask: int) -> list[int]:
    return [c for i, c in enumerate(TCOLS) if not (mask >> i) & 1]


def value(w: list[int], metric: str) -> float:
    if metric == "wait":
        return w[6] / w[2]
    if metric == "first":
        return float(w[9])
    return float((w[5] - w[4]) & M32)


def orrery_arm(b: Bundle, prog, tm: dict, harvest: int, kernel: str) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = launch.run_program(b, prog, tm, enqueue=None, snapshot=False, harvest=harvest)
    tile_of = {cr.logical: cr.tile for cr in r.cores}
    out = {}
    for k in prog.d["kernels"]:
        if k["name"] != kernel:
            continue
        for c, a in k["runtime_args"].items():
            x, y = map(int, c.split(","))
            base = a[7] + 64 * a[8]
            w = [int.from_bytes(r.run.l1_read(tile_of[(x, y)], base + 4 * i, 4), "little") for i in range(16)]
            if w[0] == ((MAGIC << 16) | a[8]) and w[2]:
                out[(x, y)] = w
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--device", required=True)
    ap.add_argument("--arms", default="")
    ap.add_argument("--kernel", default="dram_many_bench")
    ap.add_argument("--metric", default="wait", choices=["wait", "first", "own"])
    ap.add_argument("--harvest", type=int, default=None)
    ap.add_argument("--same-harvest", action="store_true")
    ap.add_argument("--system", default="", help="the mesh's system.json (when the capture has none)")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("set", nargs="*", help="timing k=v (T=<name or file> for a whole set)")
    a = ap.parse_args()
    tm = default_timing()
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k == "T":
            src = json.loads(Path(v).read_text()) if v.endswith(".json") else named_timing(v)
            tm = {kk: vv for kk, vv in src.items() if not kk.startswith("_")}
        else:
            tm[k] = int(v, 0)
    d = json.load(gzip.open(a.device))
    recs, gx, gy = d["recs"], d["grid"][0], d["grid"][1]
    b = Bundle.load(a.bundle)
    by_id = {p.id: p for p in b.programs}
    sysj = Path(a.system) if a.system else Path(a.bundle) / "dump" / "system.json"
    devs = json.loads(sysj.read_text())["devices"]
    hv = a.harvest if a.harvest is not None else b.programs[0].harvest_mask()
    left = lambda m: 2 <= m <= 64  # noqa: E731
    chips = [i for i, v in enumerate(devs) if left(int(v["harvesting_mask"])) == left(hv)]
    if a.same_harvest:
        chips = [i for i in chips if int(devs[i]["harvesting_mask"]) == hv]
    seqf = Path(a.bundle) / "dump" / "seq.jsonl"
    if seqf.exists():
        seq = [json.loads(l) for l in seqf.read_text().splitlines() if l.strip()]
        seq = [e for e in seq if any(k["name"] == a.kernel for k in by_id[e["ranges"][0]["pid"]].d["kernels"])]
        progs = [launch.enqueue_program(b, by_id[e["ranges"][0]["pid"]], e["n"]) for e in seq]
    else:  # (a program dump without the enqueue record: the programs in id order, one enqueue each)
        ps = sorted((p for p in b.programs if any(k["name"] == a.kernel for k in p.d["kernels"])), key=lambda p: p.id)
        progs = [launch.enqueue_program(b, p, i) for i, p in enumerate(ps)]
    want = a.arms.split(",") if a.arms else d["arms"]
    kcols = phys_cols(hv)
    cs, ss = [], []
    for arm, prog in zip(d["arms"], progs):
        if arm not in want:
            continue
        slot = d["all_arms"].index(arm)
        kc = {(kcols[x], y): value(w, a.metric) for (x, y), w in orrery_arm(b, prog, tm, hv, a.kernel).items()}
        cell = {}
        for ci in chips:
            pc = phys_cols(int(devs[ci]["harvesting_mask"]))
            for i in range(gx * gy):
                w = [int(v) for v in recs[ci][i][slot]]
                if w[0] == ((MAGIC << 16) | slot) and w[2]:
                    cell.setdefault((pc[i % gx], i // gx), []).append(value(w, a.metric))
        dv = dict(kc) if a.predict else {c: st.mean(v) for c, v in cell.items()}
        common = sorted(set(dv) & set(kc))
        print(f"== {arm} ({a.metric}; device: {len(chips)} chips; orrery harvest {hv})")
        for key, name in ((0, "px"), (1, "y")):
            line = []
            for v in sorted({c[key] for c in common}):
                sel = [c for c in common if c[key] == v]
                dm, km = st.mean(dv[c] for c in sel), st.mean(kc[c] for c in sel)
                line.append(f"{name}{v}: {dm:.0f}/{km:.0f} {km / dm:.2f}")
            print("  " + " | ".join(line))
        xs, ys = [dv[c] for c in common], [kc[c] for c in common]
        mx, my = st.mean(xs), st.mean(ys)
        cov = sum((p - mx) * (q - my) for p, q in zip(xs, ys))
        vx, vy = sum((p - mx) ** 2 for p in xs), sum((q - my) ** 2 for q in ys)
        cerr = st.mean(abs(math.log(kc[c] / dv[c])) for c in common)
        serr = st.mean(abs(math.log((kc[c] / my) / (dv[c] / mx))) for c in common)
        cs.append(cerr), ss.append(serr)
        print(f"SUM {arm:8s} level {my / mx:.3f} cell {cerr:.4f} shape {serr:.4f} "
              f"corr {cov / math.sqrt(vx * vy) if vx and vy else 0:.3f} slope {cov / vx if vx else 0:.3f}")
    if cs:
        print(f"mean over {len(cs)} arms: cell {st.mean(cs):.4f}, shape {st.mean(ss):.4f}")


if __name__ == "__main__":
    main()
