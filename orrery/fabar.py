"""The fabric pass-through bench (calib/device/files/test_fab_ar_bench.py, kernels/fab_ar_bench.cpp): its
zones (the device's profile_log_device.csv or orrery_step.py --zones-csv, the same
format) -> per bench call and link core the rounds' lengths.

A call: FA-OPEN, then per round FA-SEND (the round's packets) and FA-WAIT (until every source column's packets of the
round are in). After the first round the row's chips run in lock step, so a round (one FA-SEND start to the next) is
one exchange started together on every chip -- on average: a ring whose chips wait only for their upstream
neighbours runs in a pattern that repeats every ring length of rounds (one long wait, then short rounds: the
one-way cases on the device), so a call's round length is the mean over windows of 4 rounds (the row ring's
length) of the FA-SEND starts' spacing, from round 2 on (the first round holds the start skew). Its send and wait
are medians over rounds 2 .. R-1 (the last round's wait may meet the next call's early packets)."""

from __future__ import annotations

import collections
import csv
import gzip
import re
import statistics as st
from pathlib import Path

ZONES = ("FA-OPEN", "FA-SEND", "FA-WAIT")
RING = 4  # the row ring's chips (an 8 x 4 mesh's rows)
CLOCK_MHZ = 1350


def _h16(s: str) -> int:
    """kernel_profiler::Hash16_CT (zones.py's _hash16)"""
    h = 2166136261
    for c in s.encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return ((h & 0xFFFF) ^ (h >> 16)) & 0xFFFF


def zone_ids(kernel_src: Path, compiled_as: str) -> dict[int, str]:
    """static id -> zone for a kernel compiled from the path `compiled_as` (its zones' lines read from `kernel_src`,
    the same file): for a capture whose ELF build logs are not at hand (an assembled one)"""
    ids = {}
    for i, line in enumerate(Path(kernel_src).read_text().splitlines()):
        m = re.search(r'DeviceZoneScopedN\("(FA-[A-Z]+)"\)', line)
        if m:
            ids[_h16(f"{m.group(1)},{compiled_as},{i + 1},KERNEL_PROFILER")] = m.group(1)
    return ids


def load(path: Path, ids: dict[int, str] | None = None) -> dict:
    """(chip, x, y) -> sorted [(cycle, zone, "ZONE_START" / "ZONE_END")] of the BRISCs' FA-* zones"""
    path = Path(path)
    f = gzip.open(path, "rt") if path.suffix == ".gz" else open(path)
    ev = collections.defaultdict(list)
    with f:
        next(f)
        for r in csv.reader(f):
            if len(r) < 12 or r[0].strip().startswith("PCIe") or r[3].strip() != "BRISC":
                continue
            name = r[10].strip()
            if name not in ZONES and ids:
                name = ids.get(int(r[4]) & 0xFFFF, name)
            if name in ZONES:
                ev[(int(r[0]), int(r[1]), int(r[2]))].append((int(r[5]), name, r[11].strip()))
    for k in ev:
        ev[k].sort()
    return ev


def calls(events: list) -> list[dict]:
    """one core's events split into calls at each FA-OPEN start: [{zone: [(start, end)]}]"""
    out, open_ = [], {}
    for t, z, ty in events:
        if z == "FA-OPEN" and ty == "ZONE_START":
            out.append(collections.defaultdict(list))
            open_ = {}
        if not out:
            continue
        if ty == "ZONE_START":
            open_[z] = t
        elif ty == "ZONE_END" and z in open_:
            out[-1][z].append((open_.pop(z), t))
    return out


def call_stats(c: dict) -> dict | None:
    """a call's round length, send and wait (medians over rounds 2 .. R-1, cycles), its first round and its open"""
    s, w = c.get("FA-SEND", []), c.get("FA-WAIT", [])
    if len(s) < 3:
        return None
    starts = [a for a, _ in s]
    per = [b - a for a, b in zip(starts, starts[1:])]
    win = [(starts[k + RING] - starts[k]) / RING for k in range(1, len(starts) - RING)]
    mid = slice(1, -1) if len(s) > 3 else slice(None)
    return {"period": sum(win) / len(win) if win else st.median(per[1:-1] or per),
            "send": st.median(b - a for a, b in s[mid]),
            "wait": st.median(b - a for a, b in w[mid]) if w else 0, "first": per[0],
            "open": (c["FA-OPEN"][0][1] - c["FA-OPEN"][0][0]) if c.get("FA-OPEN") else 0, "start": starts[0]}


def invocations(ev: dict, gap_cycles: int = 2_000) -> dict[int, list[list[dict]]]:
    """chip -> its bench invocations in time order, each the stats of its link cores' calls (one program's calls on
    its two link cores start within `gap_cycles` of each other; back-to-back traced calls of the short cases start
    10 us apart)"""
    per_chip = collections.defaultdict(list)
    for (chip, x, y), e in ev.items():
        for c in calls(e):
            cs = call_stats(c)
            if cs:
                per_chip[chip].append(cs)
    out = {}
    for chip, cs in per_chip.items():
        cs.sort(key=lambda d: d["start"])
        groups = []
        for d in cs:
            if groups and d["start"] - groups[-1][0]["start"] < gap_cycles:
                groups[-1].append(d)
            else:
                groups.append([d])
        out[chip] = groups
    return out


def summarize(inv: dict, which: list[int]) -> dict:
    """the median over chips, cores and the invocations at positions `which` (e.g. a case's traced calls) of each
    stat, us"""
    acc = collections.defaultdict(list)
    for chip, groups in inv.items():
        for i in which:
            if i < len(groups):
                for d in groups[i]:
                    for k in ("period", "send", "wait", "first", "open"):
                        acc[k].append(d[k] / CLOCK_MHZ)
    return {k: st.median(v) for k, v in acc.items()} | {"n": len(acc["period"])} if acc else {}
