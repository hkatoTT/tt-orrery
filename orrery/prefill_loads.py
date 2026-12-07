"""The prefill chunk's MoE gate | up (mp_gu5) per chip and layer, from a step capture's snapshots: each enqueue's seg
page (the reader's runtime arg 2, a 1 KB page interleaved over the DRAM banks: page 0 at bank 0; mp_common.hpp: words
128 .. 199 n[e], the pairs of the chip's 72 local experts), and its load (tile rows sum ceil(n / 32), active experts).
With the exact record: each (chip, layer)'s time against the load (least squares time = a + b rows + c active), the
residual's sd, and how a load model would place the per-layer arrival spread.
features(cap, e): the same loads as approx_step --local-loads features.

    PYTHONPATH=. python orrery/prefill_loads.py <case> [exact.json] [--kernel mp_gu5_reader]
"""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery.capture import Capture, read_snapshot  # noqa: E402

N_BANKS = 8


def seg_addr(cap, n, rg, kernel):
    p = cap.program(rg["pid"])
    ks = {k["id"]: k["name"] for k in p.d["kernels"]}
    line = cap.rta_lines(n).get(rg["pid"])
    if not line:
        return None
    r = json.loads(line[1])
    for kid, kv in r["kernels"].items():
        if ks.get(int(kid), ks.get(int(kid) & 0xFFFF)) == kernel:
            return next(iter(kv["rt"].values()))[2]
    return None


def counts(cap, e, kernel):
    """{chip: [n_e]} for an enqueue (None where the page is not in the snapshot)."""
    recs = read_snapshot(cap.root / "dump" / f"snap_{e['n']}.bin")
    out = {}
    for rg in e["ranges"]:
        addr = seg_addr(cap, e["n"], rg, kernel)
        if addr is None:
            continue
        for dev in rg["devices"]:
            for k, dv, x, y, a, d in recs:
                if k == "D" and dv == dev and a <= addr < a + len(d) and x == 0:
                    off = addr - a
                    w = struct.unpack_from("<256I", d, off) if off + 1024 <= len(d) else None
                    out[dev] = list(w[128:200]) if w else None
                    break
            else:
                out[dev] = None
    return out


KERNELS = ("mp_gu5_reader", "mp_dn_reader")  # (the readers whose runtime arg 2 is the seg page)


def features(cap, e):
    """approx_step --local-loads orrery/prefill_loads.py:features: for an enqueue of the prefill MoE's gate | up or
    down, {chip: (tile rows, active experts)} of each chip's seg page in its snapshot; None for any other enqueue."""
    names = {k for rg in e["ranges"] for k in cap.program(rg["pid"]).kernel_names}
    kern = next((k for k in KERNELS if k in names), None)
    if kern is None:
        return None
    out = {}
    for dev, ns in counts(cap, e, kern).items():
        if ns is not None:
            out[dev] = (sum((x + 31) // 32 for x in ns), sum(1 for x in ns if x))
    return out or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("exact", nargs="?")
    ap.add_argument("--kernel", default="mp_gu5_reader")
    a = ap.parse_args()
    cap = Capture.load(a.case)
    es = [e for e in cap.seq if any(a.kernel in cap.program(rg["pid"]).kernel_names for rg in e["ranges"])]
    print(f"{len(es)} enqueues with {a.kernel}")
    ex = None
    if a.exact:
        d = json.load(open(a.exact))
        ex = {int(c): {n: (g, dn) for n, g, dn in v} for c, v in d["progs"].items()}
    rows_all = []
    for li, e in enumerate(es):
        cn = counts(cap, e, a.kernel)
        feats = {}
        for dev, ns in cn.items():
            if ns is None:
                continue
            feats[dev] = (sum((x + 31) // 32 for x in ns), sum(1 for x in ns if x), sum(ns))
        if li < 3 or li == len(es) - 1:
            s = sorted(feats.items())[:4]
            print(f"layer {li} n {e['n']}: chips {len(feats)} of {len(cn)}; (rows, active, pairs) {s}")
        if ex:
            for dev, (r, act, pr) in feats.items():
                if e["n"] in ex.get(dev, {}):
                    g, dn = ex[dev][e["n"]]
                    rows_all.append((li, dev, r, act, pr, dn - g))
    if not rows_all:
        return
    import numpy as np  # noqa: PLC0415
    X = np.array([[1, r, act] for _, _, r, act, _, _ in rows_all], float)
    y = np.array([t for *_, t in rows_all], float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    print(f"fit time = {coef[0]:.0f} + {coef[1]:.0f} rows + {coef[2]:.0f} active (cycles); n {len(y)}; time sd "
          f"{y.std():.0f}, residual sd {res.std():.0f} (R2 {1 - res.var() / y.var():.3f})")
    by_l = {}
    for (li, dev, *_), t, f in zip(rows_all, y, X @ coef):
        by_l.setdefault(li, []).append((t, f))
    sp_t = [max(t for t, _ in v) - statistics.mean(t for t, _ in v) for v in by_l.values()]
    sp_f = [max(f for _, f in v) - statistics.mean(f for _, f in v) for v in by_l.values()]
    print(f"per layer max - mean over chips: exact {statistics.mean(sp_t):.0f} (sd {statistics.pstdev(sp_t):.0f}), "
          f"the fit's {statistics.mean(sp_f):.0f} (sd {statistics.pstdev(sp_f):.0f}); correlation "
          f"{np.corrcoef(sp_t, sp_f)[0, 1]:.3f}")


if __name__ == "__main__":
    main()
