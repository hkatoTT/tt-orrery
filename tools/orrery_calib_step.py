"""The step check of the calibration suite (calib/README.md): one captured decode step on orrery (orrery_step.py --out, any
chips) against the device's traced replays, per program (k) the kernel span (orrery's KSPAN, the device's classic
profiler), and a whole step's summary: the op sum orrery / device and the device-time-weighted mean
|log(orrery / device)| by kind (the kernels' names), by shape (kind and the device time in 2 us bins) and by program.

    PYTHONPATH=. python tools/orrery_calib_step.py <orrery_step --out json> [<json> ..] --dev <device dir> [--csv out.csv]

<device dir>: classic_replays.csv (the classic profiler's replays), programs_w0.csv / programs_w1.csv (the streaming
profiler's eager / replay windows) and match_eager_g1602.csv (the eager programs' kernel names; the file name the code
reads), as orrery_step_replay.py takes them. Several jsons: one line each (e.g. the default set and a fitted set on the
same chips).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orrery_step_replay import align, prog_seq  # noqa: E402


def load_runs(js) -> dict:
    """A orrery_step --out json, or several runs of the same capture as one (a list or 'a.json+b.json'): their programs'
    go / end (and kernel spans) averaged per chip and program, e.g. one run per profiled replay's data (each replay of
    the device's traced step routes other tokens), to compare with the replays' mean."""
    paths = js if isinstance(js, (list, tuple)) else str(js).split("+")
    ds = [json.load(open(p)) for p in paths]
    if len(ds) == 1:
        return ds[0]
    out = {"progs": {}, "kspans": {}}
    for chip in ds[0]["progs"]:
        runs = [d["progs"][chip] for d in ds]
        out["progs"][chip] = [[r[0][0], sum(x[1] for x in r) / len(r), sum(x[2] for x in r) / len(r)] for r in zip(*runs)]
        if all(chip in d.get("kspans", {}) for d in ds):
            sps = [d["kspans"][chip] for d in ds]
            out["kspans"][chip] = [[sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r)] for r in zip(*sps)]
    return out


def _sessions_ok(r: dict, sessions) -> bool:
    return sessions is None or int(r["session"]) in sessions


def per_k(js: str, ind: str, sessions=None) -> dict[int, tuple[str, float, float]]:
    """k -> (kernels, device us: mean over chips of the mean over replays, orrery us: mean over the run's chips), the
    programs both ran (with orrery's kernel spans where the json has them)."""
    (k0, d0), (k1, d1) = prog_seq(f"{ind}/programs_w0.csv"), prog_seq(f"{ind}/programs_w1.csv")
    m, _, _ = align(k0, k1, d0, d1)  # (core count and RISC set, ties by the device's eager / replay times)
    names, first = {}, None
    for r in csv.DictReader(open(f"{ind}/match_eager_g1602.csv")):
        rid = int(r["runtime_id"])
        first = rid if first is None else min(first, rid)
        if int(r["chip"]) == 0:
            names[rid] = r["kernels"]
    names = {rid - first: nm for rid, nm in names.items()}
    d = load_runs(js)
    ks: dict[int, dict[int, tuple[float, float]]] = collections.defaultdict(dict)
    for chip, v in d["progs"].items():
        sp = d.get("kspans", {}).get(chip)
        for j, (n, go, end) in enumerate(v):
            if sp and sp[j][1] >= sp[j][0]:
                go, end = sp[j]
            ks[n - (first - 1)][int(chip)] = (go / 1350, end / 1350)
    cl: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in csv.DictReader(open(f"{ind}/classic_replays.csv")):
        if not _sessions_ok(r, sessions):
            continue
        cl[int(r["session"])][m[int(r["k"])]][int(r["chip"])] = (int(r["start_ns_from_chip_first"]) / 1e3,
                                                                int(r["end_ns_from_chip_first"]) / 1e3)
    out = {}
    for k in sorted(set(next(iter(cl.values())).keys()) & set(ks)):
        per_chip = collections.defaultdict(list)
        for ss in cl.values():
            for c, (s, e) in ss.get(k, {}).items():
                per_chip[c].append(e - s)
        dm = statistics.mean(statistics.mean(v) for v in per_chip.values())
        km = statistics.mean(e - g for g, e in ks[k].values())
        out[k] = (names.get(k, "?"), dm, km)
    return out


def per_k_chip(js: str, ind: str, sessions=None) -> dict[tuple[int, int], tuple[str, float, float]]:
    """(k, chip) -> (kernels, the chip's device us: the mean over its replays, the chip's orrery us): per_k without the
    mean over chips (the device's chips differ by their harvested column's side, e.g.
    decode_matmul +1.2 % with it on the right, which the mean over chips cannot see)."""
    (k0, d0), (k1, d1) = prog_seq(f"{ind}/programs_w0.csv"), prog_seq(f"{ind}/programs_w1.csv")
    m, _, _ = align(k0, k1, d0, d1)
    names, first = {}, None
    for r in csv.DictReader(open(f"{ind}/match_eager_g1602.csv")):
        rid = int(r["runtime_id"])
        first = rid if first is None else min(first, rid)
        if int(r["chip"]) == 0:
            names[rid] = r["kernels"]
    names = {rid - first: nm for rid, nm in names.items()}
    d = load_runs(js)
    ks: dict[tuple[int, int], float] = {}
    for chip, v in d["progs"].items():
        sp = d.get("kspans", {}).get(chip)
        for j, (n, go, end) in enumerate(v):
            if sp and sp[j][1] >= sp[j][0]:
                go, end = sp[j]
            ks[(n - (first - 1), int(chip))] = (end - go) / 1350
    cl: dict = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{ind}/classic_replays.csv")):
        if not _sessions_ok(r, sessions):
            continue
        cl[(m[int(r["k"])], int(r["chip"]))].append(
            (int(r["end_ns_from_chip_first"]) - int(r["start_ns_from_chip_first"])) / 1e3)
    return {kc: (names.get(kc[0], "?"), statistics.mean(v), ks[kc]) for kc, v in sorted(cl.items()) if kc in ks}


def per_chip_metric(rows: dict[tuple[int, int], tuple[str, float, float]]) -> float:
    """The program metric with each chip's own device time: weighted mean |log(orrery / device)| over (k, chip)."""
    w = sum(dv for _, dv, kv in rows.values() if dv > 0 and kv > 0)
    return sum(dv * abs(math.log(kv / dv)) for _, dv, kv in rows.values() if dv > 0 and kv > 0) / w


def summary(rows: dict[int, tuple[str, float, float]]) -> dict[str, float]:
    def metric(key) -> float:
        g = collections.defaultdict(lambda: [0.0, 0.0])
        for k, (nm, dv, kv) in rows.items():
            x = g[key(k, nm, dv)]
            x[0] += dv
            x[1] += kv
        w = sum(v[0] for v in g.values())
        return sum(v[0] * abs(math.log(v[1] / v[0])) for v in g.values() if v[1] > 0 and v[0] > 0) / w

    dsum = sum(r[1] for r in rows.values())
    ksum = sum(r[2] for r in rows.values())
    return {"programs": len(rows), "dev_ms": dsum / 1e3, "orrery_ms": ksum / 1e3, "op_sum": ksum / dsum,
            "kind": metric(lambda k, nm, dv: nm[:50]), "shape": metric(lambda k, nm, dv: (nm[:50], round(dv / 2))),
            "program": metric(lambda k, nm, dv: k)}


def ratios(rows: dict[int, tuple[str, float, float]], kinds: list[str], after: list[str]) -> str:
    """orrery / device over the programs whose kernels start with a prefix (--kind-ratio), and over the programs of
    kind B right after one of kind A (--after A:B: e.g. the row all-reduce right after the experts op, whose time is
    the wait for the row's slowest experts op)."""
    def r(ks) -> str:
        ks = [k for k in ks if k in rows]
        d = sum(rows[k][1] for k in ks)
        return f"{sum(rows[k][2] for k in ks) / d:.4f}" if d > 0 else "-"
    out = [f"{p} {r([k for k, v in rows.items() if v[0].startswith(p)])}" for p in kinds]
    for ab in after:
        a, b = ab.split(":", 1)
        ks = [k + 1 for k, v in rows.items() if v[0].startswith(a) and rows.get(k + 1, ("",))[0].startswith(b)]
        out.append(f"{b} after {a} {r(ks)}")
    return "  ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+", help="orrery_step --out jsons, one line each; 'a.json+b.json' averages runs "
                    "of the same capture (load_runs)")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--per-chip", action="store_true", help="also the program metric with each chip's own device time "
                    "(per_k_chip: a run of several chips; the chips' differences, e.g. by the harvested column's side)")
    ap.add_argument("--sessions", default="", help="the device's replay sessions to average (e.g. 1,2; default all): "
                    "with a run whose data is that replay's (orrery_step --fill-l1-from, tools/orrery_route_fill.py)")
    ap.add_argument("--kind-ratio", default="", help="comma-separated kernel-name prefixes: orrery / device over each "
                    "kind's programs (e.g. dn_compute for GLM-5.3-Flash's MoE experts op)")
    ap.add_argument("--after", default="", help="comma-separated A:B: orrery / device over the programs of kind B right "
                    "after one of kind A (kernel-name prefixes, e.g. dn_compute:reduction,decode_matmul:reduction)")
    a = ap.parse_args()
    sessions = {int(v) for v in a.sessions.split(",")} if a.sessions else None
    print(f"{'run':40s} {'programs':>8s} {'dev ms':>8s} {'orrery ms':>8s} {'op sum':>7s} {'kind':>7s} {'shape':>7s} {'prog':>7s}")
    allrows = {}
    for js in a.jsons:
        rows = per_k(js, a.dev, sessions)
        allrows[js] = rows
        s = summary(rows)
        label = "+".join(Path(p).stem for p in js.split("+"))
        print(f"{label[:40]:40s} {s['programs']:8d} {s['dev_ms']:8.3f} {s['orrery_ms']:8.3f} {s['op_sum']:7.4f} "
              f"{s['kind']:7.4f} {s['shape']:7.4f} {s['program']:7.4f}"
              + (f"  per chip {per_chip_metric(per_k_chip(js, a.dev, sessions)):.4f}" if a.per_chip else "")
              + (f" | {ratios(rows, [v for v in a.kind_ratio.split(',') if v], [v for v in a.after.split(',') if v])}"
                 if a.kind_ratio or a.after else ""))
    if a.csv:
        with open(a.csv, "w") as f:
            w = csv.writer(f)
            w.writerow(["run", "k", "kernels", "dev_us", "orrery_us"])
            for js, rows in allrows.items():
                for k, (nm, dv, kv) in rows.items():
                    w.writerow([Path(js).stem, k, nm, f"{dv:.3f}", f"{kv:.3f}"])


if __name__ == "__main__":
    main()
