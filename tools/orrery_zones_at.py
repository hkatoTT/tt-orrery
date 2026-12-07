"""The device profiler's zones of one enqueue on orrery, as the device's own profile reads them: the capture's enqueues 0 .. k run on the whole system (with the DRISCs of W1's landing when given), then the
zones the kernels left in their profiler buffers for enqueue k, on every chip: per zone and RISC, the median over chips
and cores of the first occurrence's start and the last one's end (cycles from the op's first kernel start on that chip)
and the mean duration, the form of a device profile's summary.

    PYTHONPATH=. python tools/orrery_zones_at.py <case> <k> [--zones Z,..] [--threads 4] [--drisc RECORD IMAGES IMAGE_RECORD]
        [--chips 0,1,..]
"""

from __future__ import annotations

import argparse
import collections
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import zones  # noqa: E402
from orrery.cache import default_timing  # noqa: E402
from orrery.capture import Capture, MultiChip, run_sequence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("k", type=int)
    ap.add_argument("--zones", default="H1-READY,H1-PEERS,H1-SEND,H1-X,GC-RX,GC-ROUTE,GC-RWAIT,DC-ROUTE,GC-XCOL,GC-PART,"
                    "GC-PIN,GC-FREE,DC-ARR,DC-COL,DC-H,ST-H1,ST-ROUTE,ST-ALL,RS-SEND")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--drisc", nargs=3)
    ap.add_argument("--chips", default="")
    ap.add_argument("--per-chip", action="store_true", help="also per chip: GC-XCOL's end (median over cores), H1-X's last end, the op's end")
    ap.add_argument("--core-ends", default="", help="also per chip and core: these zones' (comma separated) last end (cycles from "
                    "the op's first kernel start), one line a chip and zone: CORES <chip> <zone> x,y:end ...")
    ap.add_argument("--w1-counts", action="store_true", help="also per chip (with --drisc): the stream cores' W1 counts over "
                    "enqueues 0 .. k (stream_active.cpp: blocks taken from the landing, read again from DRAM)")
    ap.add_argument("--columns", default="", help="with --drisc: chip id:table column pairs in place of the chips' mesh "
                    "columns (e.g. 12:3,8:2: chip 12 runs column 3's DRISC table, chip 8 column 2's)")
    ap.add_argument("--chan-bin", type=int, default=0, help="DRAM channel usage (orrery's chan_stats, values unchanged) "
                    "over enqueue k's window [go, end] on each chip in bins of this many cycles: per chip, per kind "
                    "(NoC read / NoC write / DMA) the channels' busy and waited cycles, and the per-bin series (--chan-series)")
    ap.add_argument("--items", default="", help="also per chip and occurrence i of these zones (e.g. GC-PART,DC-H): "
                    "the median over the cores of the i-th start and end, one line each: ITEM <chip> <zone> <i> <start> <end> <cores>")
    ap.add_argument("--core-items", default="", help="also per chip, core and occurrence of these zones: CI <chip> <zone> "
                    "<x>,<y> <start>-<end> ... (cycles from the op's first kernel start)")
    ap.add_argument("--rtt", default="", help="chip ids: the NoC log on those chips, then per 20k-cycle bin of enqueue k "
                    "(from its go) and per kind of worker (gu: logical x 4-11, dn: x 0-3, the rest), the DRAM reads of 1 KB "
                    "or more: count, bytes, issue -> far end ready (median) and ready -> last byte in (median): RTT lines")
    ap.add_argument("--chan-series", default="", help="chip ids whose per-bin channel series to print (with --chan-bin)")
    a = ap.parse_args()
    t0 = time.time()
    cap = Capture.load(a.case)
    tm = default_timing()
    mc = MultiChip(cap, tm, threads=a.threads, dram_risc=bool(a.drisc))
    for r in mc.runs:
        r.keep_payload(True)
    mc.start_eth_firmware()
    mc.replay(wait_budget=5_000_000)
    cap.hostlog.clear()
    if a.drisc:
        from orrery import drisc  # noqa: PLC0415
        go_t = drisc.go_addr_from(cap.bundle.programs[0].hal("GO_MSG")[0])
        cols = [int(c.coord[-1]) if c.coord else i % 4 for i, c in enumerate(cap.spec.chips)]
        if a.columns:
            over = {int(k): int(v) for k, v in (p_.split(":") for p_ in a.columns.split(","))}
            cols = [over.get(c.id, cols[i]) for i, c in enumerate(cap.spec.chips)]
            print("DRISC tables by chip: " + " ".join(f"{c.id}:{cols[i]}" for i, c in enumerate(cap.spec.chips)))
        launch = drisc.w1_launch(a.drisc[0], a.drisc[1], a.drisc[2], go_t, cols)
        started = drisc.add_to_multichip(mc, launch)
        mc.sys.run(mc.sys.now + launch.boot_cycles)
        drisc.go(mc, started)
    def w1_counts():
        """per chip: the 96 stream cores' counts (stream_active.cpp, the landing's scratch + 2 KB: hits, again) summed"""
        import json  # noqa: PLC0415
        rec = json.loads(Path(a.drisc[0]).read_text())
        at = rec["addr"] + rec["c"] * rec["slot"] + 2048
        cores = [(x, y) for x in range(4, 12) for y in range(8)] + [(q % 4, q // 4) for q in range(32)]
        out_ = []
        for i in range(len(mc.runs)):
            h = g = rr = 0
            for c in cores:
                w = mc.runs[i].l1_read(mc.workers[i][c], at, 8)
                h += int.from_bytes(w[:4], "little"); g += int.from_bytes(w[4:], "little")
                nc = mc.runs[i].noc_counters(mc.workers[i][c])
                rr += nc[2] + nc[8]  # (the read responses on both NoCs: DRAM and L1 reads alike)
            out_.append((h, g, rr))
        return out_
    before = w1_counts() if a.w1_counts and a.drisc else None
    rtt_chips = [int(c) for c in a.rtt.split(",") if c]
    for c_ in rtt_chips:
        mc.runs[[c.id for c in cap.spec.chips].index(c_)].log_noc(True)
    if a.chan_bin:
        for r in mc.runs:
            r.chan_stats_on(a.chan_bin)
    out = run_sequence(mc, cap.seq[: a.k + 1], skip_unsupported=True, until=mc.sys.now + 200_000_000)
    if before is not None:
        for i, (b0, b1) in enumerate(zip(before, w1_counts())):
            print(f"W1 {cap.spec.chips[i].id} {cap.spec.chips[i].coord} hits {b1[0] - b0[0]} again {b1[1] - b0[1]} "
                  f"reads {(b1[2] - b0[2]) % (1 << 32)}")
    e = cap.seq[a.k]
    if a.chan_bin:
        series = {int(c) for c in a.chan_series.split(",") if c}
        print(f"CHAN columns: chip, the op window's cycles, then per kind (read, write, dma): busy (sum over channels), "
              f"waited (sum), serves; the busiest channel's busy share of the window")
        for i, c in enumerate(cap.spec.chips):
            progs = out.get(c.id) or out.get(str(c.id))
            if not progs:
                continue
            n_, go_, end_ = next(p for p in progs if p[0] == e["n"])
            b0, b1 = go_ // a.chan_bin, end_ // a.chan_bin
            st_ = mc.runs[i].chan_stats()
            tot = [[0, 0, 0] for _ in range(3)]
            per_ch = []
            for ch, bins in enumerate(st_):
                busy_ch = 0
                for b in range(b0, min(b1 + 1, len(bins))):
                    for k in range(3):
                        for j in range(3):
                            tot[k][j] += bins[b][k][j]
                        busy_ch += bins[b][k][0]
                per_ch.append(busy_ch)
            win = max(1, end_ - go_)
            print(f"CHAN {c.id} {c.coord} {win} " + " ".join(f"{tot[k][0]} {tot[k][1]} {tot[k][2]}" for k in range(3)) +
                  f" max {max(per_ch) / win:.3f} chans " + ",".join(f"{v / win:.2f}" for v in per_ch))
            if c.id in series:
                for b in range(b0, b1 + 1):
                    row = [[0, 0] for _ in range(3)]
                    for bins in st_:
                        if b < len(bins):
                            for k in range(3):
                                row[k][0] += bins[b][k][0]
                                row[k][1] += bins[b][k][1]
                    print(f"  SERIES {c.id} {b * a.chan_bin - go_} " + " ".join(f"{row[k][0]} {row[k][1]}" for k in range(3)))
    for c_ in rtt_chips:
        from orrery.system import tile_info  # noqa: PLC0415
        i_ = [c.id for c in cap.spec.chips].index(c_)
        run = mc.runs[i_]
        progs = out.get(c_) or out.get(str(c_))
        n_, go_, end_ = next(p for p in progs if p[0] == e["n"])
        kind = {}
        for lc, t in mc.workers[i_].items():
            kind[t] = "gu" if 4 <= lc[0] <= 11 and lc[1] < 8 else "dn" if lc[0] < 4 and lc[1] < 8 else "other"
        wset = set()
        for t in kind:
            (x_, y_), _, _ = tile_info(run, t)
            wset.add(x_ | (y_ << 6))
        issues = collections.defaultdict(collections.deque)
        for ent in sorted(run.noc_log(), key=lambda q: q["t_issue"]):
            if ent["kind"] == "read" and ent["tile"] in kind and ent["far_coord"] not in wset and ent["len"] >= 1024:
                issues[(ent["tile"], ent["far_coord"], ent["len"])].append(ent["t_issue"])
        bins = collections.defaultdict(list)
        for (t_ready, t_done, tile, noc, txn, far, ln) in sorted(run.read_responses(), key=lambda r: r[1]):
            q = issues.get((tile, far, ln))
            if not q:
                continue
            t_i = q.popleft()
            if t_i < go_ or tile not in kind:
                continue
            bins[((t_i - go_) // 20000, kind[tile])].append((t_ready - t_i, t_done - t_ready, ln))
        for (b, k_), v in sorted(bins.items()):
            print(f"RTT {c_} {b * 20} {k_} {len(v)} {sum(x[2] for x in v)} {int(st.median(x[0] for x in v))} "
                  f"{int(st.median(x[1] for x in v))}")
    ids = zones.elf_zone_ids(a.case)
    want = set(a.zones.split(","))
    idx = {c.id: i for i, c in enumerate(cap.spec.chips)}
    chips = [int(c) for c in a.chips.split(",")] if a.chips else [c.id for c in cap.spec.chips]
    acc = collections.defaultdict(lambda: ([], [], [], [], set()))
    ends, durs = [], []
    for chip in chips:
        rg = next((rg for rg in e["ranges"] if chip in rg["devices"]), None)
        if rg is None:
            continue
        prog = cap.program(rg["pid"])
        i = idx[chip]
        paddr = prog.hal("PROFILER")[0]
        progs = out.get(chip) or out.get(str(chip))
        n, go, end = next(p for p in progs if p[0] == e["n"])
        durs.append((end - go) / 1350)
        occ = collections.defaultdict(list)
        kst, kend = None, 0
        for g in prog.groups():
            for c in g["core_list"]:
                t = mc.workers[i][tuple(c)]
                for rv, risc in enumerate(zones.RISCS):
                    addr = paddr + 4 * zones.CONTROL_WORDS + rv * 4 * zones.VECTOR_WORDS
                    open_ = {}
                    for sid, typ, ts in zones.sim_markers(mc.runs[i].l1_read(t, addr, 4 * zones.VECTOR_WORDS)):
                        if ts < go:
                            continue
                        name = ids.get(sid, f"id{sid}")
                        if name.endswith("-KERNEL"):
                            if typ == 0:
                                kst = ts if kst is None else min(kst, ts)
                            else:
                                kend = max(kend, ts)
                        if typ == 0:
                            open_[name] = ts
                        elif typ == 1 and name in open_:
                            occ[(risc, name, tuple(c))].append((open_.pop(name), ts))
        if kst is None:
            continue
        ends.append(kend - kst)
        if a.per_chip:
            xc = [lst[-1][1] for (r_, nm, c), lst in occ.items() if nm == "GC-XCOL"]
            hx = [lst[-1][1] for (r_, nm, c), lst in occ.items() if nm == "H1-X"]
            # (then: GC-PART's sum of durations a core, median over the cores; GC-PART's last end; DC-H's last end)
            gp = [sum(e_ - s_ for s_, e_ in lst) for (r_, nm, c), lst in occ.items() if nm == "GC-PART"]
            ge = [lst[-1][1] for (r_, nm, c), lst in occ.items() if nm == "GC-PART"]
            dh = [lst[-1][1] for (r_, nm, c), lst in occ.items() if nm == "DC-H"]
            sa = [lst[-1][1] for (r_, nm, c), lst in occ.items() if nm == "ST-ALL"]  # (and the streams' last end)
            print(f"CHIP {chip} {int(st.median(xc) - kst) if xc else -1} {int(max(hx) - kst) if hx else -1} {kend - kst} "
                  f"{int(st.median(gp)) if gp else -1} {int(max(ge) - kst) if ge else -1} {int(max(dh) - kst) if dh else -1} "
                  f"{int(max(sa) - kst) if sa else -1}")
        if a.items:
            for zn in a.items.split(","):
                lsts = [lst for (r_, nm, c), lst in occ.items() if nm == zn]
                for j in range(max((len(l_) for l_ in lsts), default=0)):
                    se = [l_[j] for l_ in lsts if len(l_) > j]
                    print(f"ITEM {chip} {zn} {j} {int(st.median(x[0] for x in se) - kst)} "
                          f"{int(st.median(x[1] for x in se) - kst)} {len(se)}")
        if a.core_items:
            for zn in a.core_items.split(","):
                for (r_, nm, c), lst in sorted(occ.items(), key=lambda kv: kv[0][2]):
                    if nm == zn:
                        print(f"CI {chip} {zn} {c[0]},{c[1]} " + " ".join(f"{s_ - kst}-{e_ - kst}" for s_, e_ in lst))
        for zn in filter(None, a.core_ends.split(",")):
            ce = sorted((c, lst[-1][1] - kst) for (r_, nm, c), lst in occ.items() if nm == zn)
            print(f"CORES {chip} {zn} " + " ".join(f"{c[0]},{c[1]}:{v}" for c, v in ce))
        for (risc, name, c), lst in occ.items():
            if name not in want:
                continue
            v = acc[(risc, name)]
            v[0].append(lst[0][0] - kst)
            v[1].append(lst[-1][1] - kst)
            v[2].append(st.mean(b - s for s, b in lst))
            v[3].append(len(lst))
            v[4].add((chip, c))
    print(f"{a.case} k {a.k} n {e['n']}: {len(durs)} chips, go -> end median {st.median(durs):.2f} us; op end (last kernel "
          f"end) median {st.median(ends) if ends else 0:.0f}; {time.time() - t0:.0f} s")
    print(f"  {'risc':7} {'zone':8} {'n/core':>6} {'first start':>11} {'last end':>9} {'mean dur':>8}  cores")
    for k in sorted(acc, key=lambda k: st.median(acc[k][0])):
        v = acc[k]
        print(f"  {k[0]:7} {k[1]:8} {st.median(v[3]):6.0f} {st.median(v[0]):11.0f} {st.median(v[1]):9.0f} {st.median(v[2]):8.0f}"
              f"  {len(v[4]) // max(1, len(chips))}")


if __name__ == "__main__":
    main()
