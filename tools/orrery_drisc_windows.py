"""The DRISC log's copies against the programs they run beside (a diagnostic).

    PYTHONPATH=<tree> python tools/orrery_drisc_windows.py LOG.npz [--case CAP --anchor KERNEL] [--label NAME:LO:HI ..]
        [--w1 W1.json] [--gap CYCLES] [--json OUT]
    PYTHONPATH=<tree> python tools/orrery_drisc_windows.py --compare STEP.npz ROUNDS.npz [ROUNDS.npz ..] --case CAP
        --anchor KERNEL [--w1 W1.json] [--json OUT]

LOG.npz is orrery_step --drisc-log's (the step: its programs in the log's meta) or approx_step --drisc-log's (the sample
rounds: each round's programs, as the system ran them, in the meta). Nothing here knows the program the DRAM cores run:
a DRAM core's activity is its DMA engine's reads (taken / landed) and the NoC commands its RISC issues; a window is a
stretch of that activity with no pause longer than --gap cycles; the writes are labelled by their far address
(--label, or from a W1 record with --w1: W1's landing "w1", W1X's regions "x" / "o", the rest "other").

Per enqueue (all, or those whose program has a kernel named like --anchor): on each chip, the DRISCs' bytes that land
(DMA) and that they write (by label) while the enqueue runs (its go .. its last DONE), how many DRAM cores were active
then, and the windows' starts and ends around it. --compare puts the step's numbers beside the sample rounds' at the
same anchor enqueues (the round's sampled enqueue and the one after it): what the rounds' copies overlap that the step's
do, per chip, with each enqueue's duration in both.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

import numpy as np

MHZ = 1356.3  # (cycles per us at the chips' clock, as approx_step's 1356.3)
L1_END = 1536 * 1024  # (a Tensix core's L1, Blackhole: the last W1X region's labels end there)


def load(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    recs = {}
    for c, t in meta["tiles"]:
        recs[(c, t)] = z[f"c{c}_t{t}"]
    return meta, recs


def labels_from_w1(path):
    """(name, lo, hi) address ranges of a W1 record's landing and W1X regions."""
    from orrery import drisc  # noqa: PLC0415
    w1 = json.loads(Path(path).read_text())
    out = []
    lo = int(w1["addr"])
    out.append(("w1", lo, lo + int(w1["c"]) * int(w1["slot"]) + 4096))
    lay = drisc.w1x_layout(w1["tables"][0]) if w1.get("tables") else None
    for r in (lay or {}).get("regions", []):
        out.append((r["name"], int(r["addr"]), L1_END))
    # (a W1X region's span is not in the record: it runs to the next region's start, the last to the L1's end)
    out.sort(key=lambda x: x[1])
    for i in range(len(out) - 1):
        n, a, b = out[i]
        out[i] = (n, a, min(b, out[i + 1][1]))
    return out


def ev_arrays(rec, labels):
    """A DRAM core's records as arrays (t, t_end, bytes, cat): cat 0 a DMA read landed (at t), 1 a DMA read taken, 2..
    a NoC write (t .. t_end) by label (2 + the label's index, 2 + len(labels) "other"); reads and atomics left out."""
    rec = np.asarray(rec, dtype=np.int64).reshape(-1, 9)
    kind, nk = rec[:, 5], rec[:, 6]
    keep = (kind == 0) | (kind == 1) | ((kind == 2) & ((nk == 1) | (nk == 2) | (nk == 3)))
    r = rec[keep]
    cat = np.where(r[:, 5] == 1, 0, np.where(r[:, 5] == 0, 1, 2 + len(labels)))
    w = r[:, 5] == 2
    for li, (_, lo, hi) in enumerate(labels):
        cat = np.where(w & (r[:, 2] >= lo) & (r[:, 2] < hi), 2 + li, cat)
    t = r[:, 0]
    te = np.where(w, np.maximum(r[:, 1], t), t)
    return t, te, r[:, 3], cat


def cat_names(labels):
    return ["dma", "take"] + [n for n, _, _ in labels] + ["other"]


def windows(arrs, gap, ncat):
    """Stretches of a core's activity with no pause over gap cycles: (starts, ends, bytes by cat [k, ncat])."""
    t, te, ln, cat = arrs
    if not len(t):
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, ncat), np.int64)
    o = np.argsort(t, kind="stable")
    t, te, ln, cat = t[o], te[o], ln[o], cat[o]
    run_end = np.maximum.accumulate(te)
    brk = np.ones(len(t), bool)
    brk[1:] = t[1:] > run_end[:-1] + gap
    wid = np.cumsum(brk) - 1
    k = int(wid[-1]) + 1
    starts = t[brk]
    ends = np.zeros(k, np.int64)
    np.maximum.at(ends, wid, te)
    by = np.zeros((k, ncat), np.int64)
    np.add.at(by, (wid, cat), ln)
    return starts, ends, by


class Chip:
    """A chip's DRISC activity, all its cores: cumulative bytes by cat at each event time, for any [go, end]."""

    def __init__(self, arrs_list, ncat):
        t = np.concatenate([a[0] for a in arrs_list]) if arrs_list else np.zeros(0, np.int64)
        ln = np.concatenate([a[2] for a in arrs_list]) if arrs_list else np.zeros(0, np.int64)
        cat = np.concatenate([a[3] for a in arrs_list]) if arrs_list else np.zeros(0, np.int64)
        o = np.argsort(t, kind="stable")
        self.t = t[o]
        oh = np.zeros((len(t), ncat), np.int64)
        oh[np.arange(len(t)), cat[o]] = ln[o]
        self.cum = np.vstack([np.zeros((1, ncat), np.int64), np.cumsum(oh, axis=0)])

    def during(self, go, end):
        i, j = np.searchsorted(self.t, go, "left"), np.searchsorted(self.t, end, "right")
        return self.cum[j] - self.cum[i]


def anchors_of(case, kernel):
    from orrery.capture import Capture  # noqa: PLC0415
    cap = Capture.load(Path(case))
    ns = [e["n"] for e in cap.seq
          if any(kernel in k for rg in e["ranges"] for k in cap.program(rg["pid"]).kernel_names)]
    order = [e["n"] for e in cap.seq]
    return ns, order


def per_chip(recs, labels):
    ncat = len(labels) + 3
    by = collections.defaultdict(list)
    for (c, t), rec in recs.items():
        by[c].append(ev_arrays(rec, labels))
    return {c: Chip(v, ncat) for c, v in by.items()}


def tile_windows(recs, labels, gap):
    ncat = len(labels) + 3
    return {k: windows(ev_arrays(r, labels), gap, ncat) for k, r in recs.items()}


def _row(ch, names, g, e):
    b = ch.during(g, e)
    return {"dur": int(e - g), "dma": int(b[0]), "wr": {names[k]: int(b[k]) for k in range(2, len(names)) if b[k]}}


def step_rows(meta, recs, labels, anchors, order, gap=None):
    """Per anchor enqueue n and chip: its duration, the DRISCs' bytes landed (dma) and written (wr, by label) while it
    runs, and the same for the enqueue after it (next, dur2, dma2, wr2); the step's programs from the meta."""
    progs = {int(c): {n: (g, e) for n, g, e in v} for c, v in meta["progs"].items()}
    chips = meta["chips"]
    pc = per_chip(recs, labels)
    names = cat_names(labels)
    pos = {n: i for i, n in enumerate(order)}
    rows = {}
    for n in anchors:
        nxt = order[pos[n] + 1] if pos[n] + 1 < len(order) else None
        for ci, cid in enumerate(chips):
            p = progs.get(cid, {})
            if n not in p or ci not in pc:
                continue
            row = _row(pc[ci], names, *p[n])
            if nxt is not None and nxt in p:
                r2 = _row(pc[ci], names, *p[nxt])
                row.update({"next": nxt, "dur2": r2["dur"], "dma2": r2["dma"], "wr2": r2["wr"]})
            rows[(n, ci)] = row
    return rows


def round_rows(meta, recs, labels, anchors, order):
    """As step_rows, at each round's sampled anchor enqueues (the round's programs as the system ran them)."""
    chips = meta["chips"]
    pc = per_chip(recs, labels)
    names = cat_names(labels)
    pos = {n: i for i, n in enumerate(order)}
    aset = set(anchors)
    rows = collections.defaultdict(list)
    seen = set()  # (approx_step's later run_approx calls take the rounds from the runs cache: the same records again)
    for rd in meta.get("rounds", []):
        key = (rd["kind"], rd["ri"], json.dumps(rd["rnd"], sort_keys=True),
               json.dumps(sorted(rd["progs"].items())[:1]))
        if key in seen:
            continue
        seen.add(key)
        for cid_s, v in rd["progs"].items():
            cid = int(cid_s)
            ci = chips.index(cid) if cid in chips else None
            if ci is None or ci not in pc:
                continue
            last = {n: (g, e) for n, g, e in v}
            for n in set(rd["rnd"].values()) & aset:
                if n not in last:
                    continue
                row = dict(_row(pc[ci], names, *last[n]), ri=rd["ri"])
                nxt = order[pos[n] + 1] if pos[n] + 1 < len(order) else None
                if nxt is not None and nxt in last:
                    r2 = _row(pc[ci], names, *last[nxt])
                    row.update({"next": nxt, "dur2": r2["dur"], "dma2": r2["dma"], "wr2": r2["wr"]})
                rows[(n, ci)].append(row)
    return rows


def kind_names(case):
    """Each enqueue's kind: its programs' kernel names, joined (the capture's order too)."""
    from orrery.capture import Capture  # noqa: PLC0415
    cap = Capture.load(Path(case))
    out = {}
    for e in cap.seq:
        ks = set()
        for rg in e["ranges"]:
            ks.update(cap.program(rg["pid"]).kernel_names)
        out[e["n"]] = "+".join(sorted(ks))
    return out


def by_kind(meta, recs, labels, kinds):
    """Per enqueue kind, summed over the step a chip (the step's programs from the meta): its enqueues' time and the
    DRISCs' bytes (by cat) landed / written while they run. {kind: (cycles, bytes by cat)}."""
    pc = per_chip(recs, labels)
    ncat = len(labels) + 3
    acc = collections.defaultdict(lambda: [0, np.zeros(ncat, np.int64)])
    chips = meta["chips"]
    for ci, cid in enumerate(chips):
        if ci not in pc:
            continue
        for n, g, e in meta["progs"].get(str(cid), []):
            a = acc[kinds.get(n, "?")]
            a[0] += e - g
            a[1] += pc[ci].during(g, e)
    return {k: (v[0] / len(chips), v[1] / len(chips)) for k, v in acc.items()}


def kb(x):
    return x / 1024.0


def summarize(rows, title):
    """Means over the rows of each anchor: us durations, KB a chip."""
    by_n = collections.defaultdict(list)
    for (n, ci), r in rows.items():
        for x in (r if isinstance(r, list) else [r]):
            by_n[n].append(x)
    print(f"{title}: {len(by_n)} anchor enqueues")
    print(f"{'n':>5s} {'chips':>5s} {'dur us':>8s} {'dma KB':>8s} {'wr KB (by label)':40s} | {'next':>5s} "
          f"{'dur2 us':>8s} {'dma2 KB':>8s} wr2 KB")
    for n in sorted(by_n):
        v = by_n[n]
        wr, wr2 = collections.Counter(), collections.Counter()
        for x in v:
            wr.update(x["wr"])
            wr2.update(x.get("wr2", {}))
        k = len(v)
        ws = " ".join(f"{a}:{kb(b) / k:.0f}" for a, b in sorted(wr.items()))
        ws2 = " ".join(f"{a}:{kb(b) / k:.0f}" for a, b in sorted(wr2.items()))
        d2 = [x["dur2"] for x in v if "dur2" in x]
        print(f"{n:5d} {k:5d} {statistics.mean(x['dur'] for x in v) / MHZ:8.2f} "
              f"{kb(statistics.mean(x['dma'] for x in v)):8.0f} {ws:40s} | {v[0].get('next', -1):5d} "
              f"{(statistics.mean(d2) / MHZ if d2 else 0):8.2f} "
              f"{kb(statistics.mean(x.get('dma2', 0) for x in v)):8.0f} {ws2}")
    return by_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="*", type=Path)
    ap.add_argument("--compare", nargs="+", type=Path, help="STEP.npz then one or more ROUNDS.npz")
    ap.add_argument("--case", type=Path, help="the capture (for --anchor: the enqueues' kernel names and order)")
    ap.add_argument("--anchor", help="a kernel name (substring): the enqueues to report")
    ap.add_argument("--label", action="append", default=[], help="NAME:LO:HI (hex or decimal): a far address range")
    ap.add_argument("--w1", type=Path, help="a W1 record: its landing and W1X regions as labels")
    ap.add_argument("--gap", type=int, default=4000, help="a window ends at a pause longer than this (cycles)")
    ap.add_argument("--by-kind", action="store_true", help="for step logs (one or two: a then b): per enqueue kind "
                    "(its kernel names, with --case), its time and the DRISCs' bytes while it runs, summed a chip")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    labels = [(n, int(lo, 0), int(hi, 0)) for n, lo, hi in (x.split(":") for x in a.label)]
    if a.w1:
        labels += labels_from_w1(a.w1)
    print("labels:", ", ".join(f"{n} {lo:#x}..{hi:#x}" for n, lo, hi in labels) or "none")
    anchors, order = (anchors_of(a.case, a.anchor) if a.anchor else ([], []))
    out = {}
    if a.by_kind:
        kinds = kind_names(a.case)
        names = cat_names(labels)
        res = [by_kind(*load(p), labels, kinds) for p in a.log]
        zero = (0, np.zeros(len(names)))
        top = sorted(set().union(*res), key=lambda k: -max(r.get(k, zero)[1][2:].sum() for r in res))
        print(f"per kind, a chip ({' | '.join(p.name for p in a.log)}): time us, then KB landed / written by label")
        for k in top[:30]:
            cells = []
            for r in res:
                t, b = r.get(k, (0, np.zeros(len(names))))
                cells.append(f"{t / MHZ:8.1f} us " + " ".join(f"{names[i]}:{b[i] / 1024:.0f}" for i in range(len(names))
                                                            if i != 1 and b[i]))
            print(f"  {k[:64]:64s} " + " | ".join(cells))
        out = {str(p): {k: [t, b.tolist()] for k, (t, b) in r.items()} for p, r in zip(a.log, res)}
    elif a.compare:
        ms, rs = load(a.compare[0])
        step = step_rows(ms, rs, labels, anchors, order, a.gap)
        rnd = collections.defaultdict(list)
        for p in a.compare[1:]:
            m2, r2 = load(p)
            for k, v in round_rows(m2, r2, labels, anchors, order).items():
                rnd[k].extend(v)
        keys = sorted(set(step) & set(rnd))
        print(f"compare: {len(keys)} (anchor, chip) in both; step {len(step)}, rounds {len(rnd)}")
        diff = collections.defaultdict(list)
        for k in keys:
            s, rr = step[k], rnd[k]
            for r in rr:
                diff["dur"].append((r["dur"] - s["dur"]) / MHZ)
                diff["dma"].append(kb(r["dma"] - s["dma"]))
                for lab in set(s["wr"]) | set(r["wr"]):
                    diff["wr_" + lab].append(kb(r["wr"].get(lab, 0) - s["wr"].get(lab, 0)))
                if "dur2" in r and "dur2" in s:
                    diff["dur2"].append((r["dur2"] - s["dur2"]) / MHZ)
                    diff["dma2"].append(kb(r["dma2"] - s["dma2"]))
                    for lab in set(s["wr2"]) | set(r["wr2"]):
                        diff["wr2_" + lab].append(kb(r["wr2"].get(lab, 0) - s["wr2"].get(lab, 0)))
        print("round - step at the same (anchor, chip), means (us / KB a chip):")
        for k in sorted(diff):
            v = diff[k]
            print(f"  {k:12s} {statistics.mean(v):+9.2f} (sd {statistics.pstdev(v):.2f}, {len(v)})")
        print("the step at those anchors:")
        summarize({k: step[k] for k in keys}, "step")
        print("the rounds at those anchors:")
        summarize({k: rnd[k] for k in keys}, "rounds")
        out = {"step": {f"{n},{c}": v for (n, c), v in step.items()},
               "rounds": {f"{n},{c}": v for (n, c), v in rnd.items()},
               "diff": {k: statistics.mean(v) for k, v in diff.items()}}
    else:
        for p in a.log:
            meta, recs = load(p)
            nrec = sum(len(r) for r in recs.values())
            tw = tile_windows(recs, labels, a.gap)
            nw = [len(w[0]) for w in tw.values()]
            print(f"{p.name}: {meta.get('source')} {len(recs)} DRAM cores, {nrec} records, windows a core "
                  f"{min(nw)}..{max(nw)} (gap {a.gap} cycles)")
            names = cat_names(labels)
            by = sum(w[2].sum(axis=0) for w in tw.values())
            lens = np.concatenate([(w[1] - w[0]) for w in tw.values()]) / MHZ
            if len(lens):
                print("  bytes (MB, all cores): " +
                      ", ".join(f"{names[k]} {by[k] / 2 ** 20:.1f}" for k in range(len(names)) if by[k]) +
                      f"; window length us median {np.median(lens):.2f}, max {lens.max():.1f}")
            if meta.get("source") == "orrery_step" and anchors:
                rows = step_rows(meta, recs, labels, anchors, order, a.gap)
                summarize(rows, "step")
                out[str(p)] = {f"{n},{c}": v for (n, c), v in rows.items()}
            elif anchors:
                rows = round_rows(meta, recs, labels, anchors, order)
                summarize(rows, "rounds")
                out[str(p)] = {f"{n},{c}": v for (n, c), v in rows.items()}
    if a.json:
        a.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
