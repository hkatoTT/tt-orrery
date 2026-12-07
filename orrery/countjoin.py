"""The count-join check: a counting semaphore that several cores raise, waited on at a threshold below its final count.

A core that waits for a word to reach T, the word raised by NoC atomics from several source cores, learns only that T
increments have landed, not whose. When T is the word's final count (every source done: a plain join) that is all it
needs. When the core waits at a lower threshold and then uses something a particular source made before its k-th
increment (a staged join: "a row tile from every slice"), a fast source's later increments can stand in for a slow
source's earlier one, and the core goes on with that source's data not there yet. The race needs another timing than
the one run, so a run's values (and the watcher) do not show it; the counts do (e.g. a GLM-5.3-Flash mHC write-read's
PART_RT counter, whose values differed on the device at 256 / 384 tokens only).

From one run with trace (waits kept) + trace_tx + log_noc on a chip:
  - each wait's parked L1 word, its values when parked / woken and the core's side-effect count (Run.wake_word),
  - each NoC atomic's issuer tile, far coordinate and word (Run.noc_log),
  - the programs' windows (go, end) on the chip (run_sequence's out).
Per program, per (tile, word) raised by atomics from >= 2 sources: the word's increments by source (C_s, a NoC atomic
counted as 1) and the waits on it by the tile's cores. A wait is an exit (the core went on past its loop) when the
core's side-effect count rose before its next park, or it has no next park in the program; its threshold T is at most
the value the loop could read before the core left it: the larger of the value it woke to and the word's increments in
the program landed by the core's next park (any word; else the wait's end), an increment landing halfway between its
issue and its t_done (t_done, the response back at the issuer, else t_issue). A woken core runs its loop again without
parking while the word moves, so an increment that lands after the wake but before the core gives up is the one it goes
on at: counting the exit at the woken value reported an equality wait for all sources as a join below the total (the
mHC write-read's ASPLIT mix core, noc_semaphore_wait(sem, 2 x slices), woken at 7 of 8,
on at 8 about 40 cycles after its resume). Source s is guaranteed only g_s = max(0, T - sum of
the others' C) increments by then; an exit with T < sum C and some source with g_s < T C_s / sum C (less than its
share) is a staged join: reported, with the sources, their counts and the thresholds seen. A word set by plain writes
(a per-source flag) or raised once by each source and waited on once for all of them is not.

Three kinds: "staged" (some source raises the word more than once and is not paced by the core: before an increment
after its first it did not wake from a wait by a NoC effect of the core, as a credit-based flow control does; a paced
source cannot run ahead), "once" (every source raises it once and the core goes on below the total: it takes the first T
arrivals, whose they are depends on the timing too; often a design that takes any T, so the weaker form) and "paced"
(every source that raises it more than once is paced by the core, but some only through another counted join: between
its first and last increment of the word it parked on a word of its own tile raised by NoC atomics from the core or
from a sibling consumer, a tile that parks on a word raised by all the word's other sources, a credit summed with
others', e.g. "the slot is free when its 4 down cores have released it", every down core waiting for the row's 8
arrivals: the experts op's h-slot hand-off, where a formal proof showed the pacing transitive; the credit need not come between each pair of increments, as a source with several slots
runs ahead without parking).
"Paced" joins are listed for review (for a hand-off proof, e.g. by happens-before), not counted as staged.

Nothing in the timing reads any of this. A pooled counter (any T increments will do, whoever made them) shows the same
form: the report is for review, not an alarm.
"""

from __future__ import annotations

import bisect
import collections


def setup(run) -> None:
    """Turn on what the check reads on one chip's run: the waits (trace kind 2 only, unless ORRERY_TRACE_KINDS says
    otherwise), trace_tx (the parked words) and the NoC log. Call before the run."""
    import os  # noqa: PLC0415

    os.environ.setdefault("ORRERY_TRACE_KINDS", "2")
    run.trace(True)
    run.trace_tx(True)
    run.log_noc(True)


def analyze(run, progs, coord_of, min_sources: int = 2) -> list[dict]:
    """The staged joins of one chip's run. progs: [(enqueue n, go, end)] in cycles (run_sequence's out for the chip);
    coord_of(tile) -> the tile's NoC coordinate as the NoC log gives far coordinates (x | y << 6)."""
    waits = [e for e in run.trace_events() if e[3] == 1]
    ww = run.wake_word()
    if len(ww) != len(waits):
        raise RuntimeError(f"count-join: {len(waits)} waits traced but {len(ww)} parked words (trace_tx on? "
                           "a library with orrery_wake_word?)")
    atomics = sorted((x for x in run.noc_log() if x["kind"] == "atomic"), key=lambda x: x["t_issue"])
    a_t = [x["t_issue"] for x in atomics]
    wl = sorted(((w[0], w[1], w[2], w[4], w[6], int(a), int(vp), int(vw), int(eff)) for w, (a, vp, vw, eff) in zip(waits, ww)
                 if int(a) != 0xFFFFFFFF), key=lambda r: r[0])
    w_t = [r[0] for r in wl]
    # every tile's parks: tile -> sorted [(wake time, parked word)], for the credit-loop test below
    parks = collections.defaultdict(list)
    for r in wl:
        parks[r[2]].append((r[1], r[5]))
    for v in parks.values():
        v.sort()
    # every tile's wakes by a NoC effect (the waker 3 << 28 | the effect's issuing tile | its kind << 16): (tile, waker
    # tile) -> sorted wake times, for the pacing test below
    woke = collections.defaultdict(list)
    for w in waits:
        if (int(w[7]) >> 28) == 3:
            woke[(w[2], int(w[7]) & 0xFFFF)].append(w[1])
    for v in woke.values():
        v.sort()
    found = []
    for n, go, end in progs:
        inc = collections.defaultdict(collections.Counter)  # (far coord, word) -> {source tile: count}
        times = collections.defaultdict(list)  # (far coord, word, source tile) -> its increments' issue times
        lands = collections.defaultdict(list)  # (far coord, word) -> its increments' landing times (halfway to t_done)
        for x in atomics[bisect.bisect_left(a_t, go):bisect.bisect_right(a_t, end)]:
            k = (x["far_coord"], x["far_addr"] & ~3)
            inc[k][x["tile"]] += 1
            times[k + (x["tile"],)].append(x["t_issue"])
            lands[k].append((x["t_issue"] + x.get("t_done", x["t_issue"])) // 2)
        for v in lands.values():
            v.sort()
        if not inc:
            continue
        by_hart = collections.defaultdict(list)  # (tile, hart) -> [(t0, t1, word, v_park, v_wake, effects, pc)]
        pwords = collections.defaultdict(set)  # tile -> the words it parked on in the program (the sibling test)
        for t0, t1, tile, track, pc, addr, vp, vw, eff in wl[bisect.bisect_left(w_t, go):bisect.bisect_right(w_t, end)]:
            by_hart[(tile, track)].append((t0, t1, addr, vp, vw, eff, pc))
            pwords[tile].add(addr)
        for (tile, hart), lst in by_hart.items():
            lst.sort()
            c = coord_of(tile)
            exits = collections.defaultdict(list)  # word -> [(T bound, t1, pc)]
            for i, (t0, t1, a, vp, vw, eff, pc) in enumerate(lst):
                nxt = lst[i + 1] if i + 1 < len(lst) else None
                if nxt is None or nxt[5] > eff:
                    # (the word's increments in this program landed before the core parked again: the most the loop can
                    # have read before it left, if the word starts the program at 0; else the woken value bounds it)
                    t_left = nxt[0] if nxt is not None else t1
                    exits[a].append((max(vw, bisect.bisect_right(lands.get((c, a), []), t_left)), t1, pc))
            for a, ex in exits.items():
                src = inc.get((c, a))
                if not src or len(src) < min_sources:
                    continue
                # a source paced by this core (credit-based flow control): before each of its increments after the
                # first, it woke from a wait by a NoC effect of this tile (a credit the core sent after using the stage
                # before); it cannot run ahead of the core, so a fast source cannot stand in for a slow one. A join
                # whose every source is paced so is not reported
                def paced(s_):
                    ts, wk = times[(c, a, s_)], woke.get((s_, tile), [])
                    return all(bisect.bisect_right(wk, t2) > bisect.bisect_right(wk, t1_) for t1_, t2 in zip(ts, ts[1:]))

                # paced through another counted join (a credit loop): between its first and last increment of the word,
                # the source parked on a word of its own tile raised by NoC atomics in the program (summed credits) from
                # this tile, or from a sibling consumer: a tile that itself parks in the program on a word raised by
                # every source of this word but itself (it releases only once it saw their arrivals, as this core
                # does: the experts op's "a slot is free when its 4 down cores released it" with every down core
                # waiting for the row's 8 gate|up arrivals); the "paced" kind, listed for review, not counted as staged
                need = set(src)

                def sibling(d):
                    if d == tile:
                        return True
                    if d not in sib:
                        cd = coord_of(d)
                        sib[d] = any(need - {d} <= set(inc.get((cd, z), ())) for z in pwords.get(d, ()))
                    return sib[d]

                def credit_loop(s_):
                    ts, cs_, pl = times[(c, a, s_)], coord_of(s_), parks.get(s_, [])
                    lo, hi = bisect.bisect_right(pl, (ts[0], 1 << 62)), bisect.bisect_left(pl, (ts[-1], -1))
                    return any(any(sibling(d) for d in inc.get((cs_, y), ())) for _, y in pl[lo:hi])
                sib = {}
                multi = any(cs >= 2 for cs in src.values())
                unpaced, looped = [], []
                for s_, cs in src.items():
                    if cs >= 2 and not paced(s_):
                        (looped if credit_loop(s_) else unpaced).append(s_)
                if multi and not unpaced and not looped:
                    continue
                total = sum(src.values())
                bad = []
                for T, t1, pc in ex:
                    if T >= total:
                        continue
                    short = {s: max(0, T - (total - cs)) for s, cs in src.items() if max(0, T - (total - cs)) * total < T * cs}
                    if short:
                        bad.append({"threshold_at_most": T, "t": t1, "pc": pc, "sources_short": len(short)})
                if bad:
                    found.append({"enqueue": n, "tile": tile, "hart": hart, "word": a, "total": total,
                                  "kind": ("staged" if unpaced else "paced") if multi else "once",
                                  "sources": dict(sorted(src.items())), "unpaced": len(unpaced),
                                  "paced_by_credit": len(looped), "exits": len(ex),
                                  "staged_exits": bad})
    return found


def line(f: dict, harts=("BRISC", "TRISC0", "TRISC1", "TRISC2", "NCRISC")) -> str:
    """One report line for a staged join."""
    s = f["staged_exits"]
    per = sorted(set(f["sources"].values()))
    return (f"enqueue {f['enqueue']} tile {f['tile']} {harts[f['hart']] if f['hart'] < 5 else f['hart']} word "
            f"0x{f['word']:x}: {len(f['sources'])} sources x {per} increments (total {f['total']}, {f.get('unpaced', '?')} "
            f"not paced by this core, {f.get('paced_by_credit', 0)} paced through another counted join), {f['exits']} exits, "
            f"{len(s)} below the total with a source short of its share (thresholds <= "
            f"{[e['threshold_at_most'] for e in s[:6]]}{' ...' if len(s) > 6 else ''}, pc 0x{s[0]['pc']:x})")
