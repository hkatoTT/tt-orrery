"""A window of enqueues inside a model capture on orrery exact, against the same window of another capture. A
whole-model capture (a prefill wave, a decode step) is long; a change to one op is
seen best inside its neighbours (their DRAM reads, the dispatch around it) but needs only the part around it. This
finds the window by kernel names, runs it (tools/orrery_step.py --first F --count L + 1, the arguments after -- passed
on) and prints each enqueue's op time over the chips (busiest and median, go -> end) and the window's span (the first
go to the last end over the chips). Nothing in orrery is changed; one orrery_step.py process a case, one at a time.

    PYTHONPATH=. python tools/orrery_window.py <case> --at KERNEL_RE [--nth N] [--from KERNEL_RE] [--after K]
        [--from-after KERNEL_RE] [--prelude SPEC,..] [--list] [--against CASE2] [--out DIR] [--bands FILE] [--mhz 1350] [-- --threads 4 ...]

The window ends at the N-th enqueue whose kernel names (the programs' kernel names joined by "+", sorted) match --at
(1-based; negative counts from the capture's end; default 1), plus --after enqueues (default 0); it starts at the
last enqueue at or before that end whose names match --from (default: the end itself). --list prints the window's
enqueues only (no orrery). --against: another case (the same model capture with a change), its window found by the same
rules; each enqueue's busiest-chip time there -> here, paired by position in the window (the windows must have the same
length). --out: where each case's orrery JSON / log go (kept; a case whose JSON is there is not run again; default
<case>/window). --bands FILE (orrery/bands.py): the known
error bands of orrery whose kernels the window's enqueues touch, scope "step" (a window runs inside its model). The case
is an assembled capture directory (dump/seq.jsonl, dump/program_*.json), as orrery_step.py takes it.

A window starts from the boot's image and its enqueues' snapshots only (orrery_step.py --first): a buffer that an EARLIER
program made on the device (not the host) holds the capture's zeros, so an op whose work depends on it runs on zeros
(a model's prefill MoE plan reading the real-token mask that the prefill's input unpack and the first MoE layer's
gather made: no pairs, the experts op empty). --prelude names those producers,
run before the window (orrery_step.py --prelude; their times are not in the window's table): a comma list of enqueue
indices or kernel-name regexes, a regex taking the last match before the window's first enqueue, REGEX@N its N-th
match from the capture's start (1-based) and REGEX@-N its N-th last before the window.

--against with windows of different lengths (a change that adds or removes enqueues) prints the two spans and the
busiest-chip times summed by kernel names, instead of the pairs by position.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


def kernel_names(dump: Path) -> dict[int, str]:
    names = {}
    for f in glob.glob(str(dump / "program_*.json")):
        j = json.loads(Path(f).read_text())
        names[int(j["program_id"])] = "+".join(sorted({k["name"] for k in j.get("kernels", [])}))
    return names


def enqueue_names(case: Path) -> list[str]:
    """Each enqueue's kernel names (its programs' names joined, sorted), in the capture's order."""
    dump = case / "dump"
    names = kernel_names(dump)
    out = []
    for line in (dump / "seq.jsonl").read_text().splitlines():
        e = json.loads(line)
        out.append("+".join(sorted({names.get(int(r["pid"]), "?") for r in e["ranges"]})))
    return out


def find_window(names: list[str], at: str, nth: int = 1, start: str = "", after: int = 0,
                start_after: str = "") -> tuple[int, int]:
    """(first, last) enqueue indices of the window (both included); ValueError when --at / --from find nothing."""
    hits = [i for i, n in enumerate(names) if re.search(at, n)]
    if not hits or nth == 0 or abs(nth) > len(hits):
        raise ValueError(f"--at {at!r}: {len(hits)} enqueues match, the {nth}th asked")
    end = hits[nth - 1] if nth > 0 else hits[nth]
    first = end
    if start:
        before = [i for i in range(end + 1) if re.search(start, names[i])]
        if not before:
            raise ValueError(f"--from {start!r}: no enqueue at or before {end} matches")
        first = before[-1]
    elif start_after:  # (the window opens right after the last enqueue before the end that matches: a layer between
        #                two of the same op, e.g. the mHC writes before and after a KDA layer)
        before = [i for i in range(end) if re.search(start_after, names[i])]
        if not before:
            raise ValueError(f"--from-after {start_after!r}: no enqueue before {end} matches")
        first = before[-1] + 1
    last = min(end + after, len(names) - 1)
    return first, last


def find_prelude(names: list[str], spec: str, first: int) -> list[int]:
    """--prelude's enqueue indices (sorted, all before `first`); ValueError when an item finds nothing."""
    out = set()
    for item in [x for x in spec.split(",") if x.strip()]:
        item = item.strip()
        if item.isdigit():
            i = int(item)
        else:
            rx, _, n = item.rpartition("@") if re.fullmatch(r".+@-?\d+", item) else (item, "", "")
            hits = [i for i, nm in enumerate(names[:first]) if re.search(rx, nm)]
            k = int(n) if n else -1
            if not hits or k == 0 or abs(k) > len(hits):
                raise ValueError(f"--prelude {item!r}: {len(hits)} enqueues before {first} match")
            i = hits[k - 1] if k > 0 else hits[k]
        if i >= first:
            raise ValueError(f"--prelude {item!r}: enqueue {i} is not before the window's first ({first})")
        out.add(i)
    return sorted(out)


def run_case(case: Path, first: int, last: int, out: Path, rest: list[str], prelude: list[int] | None = None) -> Path | None:
    out.mkdir(parents=True, exist_ok=True)
    tag = f"window_e{first}_{last}" + (("_p" + "-".join(map(str, prelude))) if prelude else "")
    js, log = out / f"{tag}.json", out / f"{tag}.log"
    if js.exists():
        return js
    step = Path(__file__).resolve().parent / "orrery_step.py"
    cmd = [sys.executable, str(step), str(case), "--first", str(first), "--count", str(last + 1), "--out", str(js)] + rest
    if prelude:
        cmd += ["--prelude", ",".join(map(str, prelude))]
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ))
    if rc != 0 or not js.exists():
        tail = log.read_text().strip().splitlines()[-1:] if log.exists() else []
        print(f"{case}: orrery_step failed (rc {rc}): {tail}", flush=True)
        return None
    return js


def per_enqueue(js: Path, first: int, last: int, mhz: float) -> tuple[dict[int, tuple[float, float]], float]:
    """{enqueue: (busiest, median) go -> end us} and the window's span us, from orrery_step's progs (cycles a chip)."""
    d = json.loads(js.read_text())
    per: dict[int, list[float]] = {}
    gos, ends = [], []
    for rows in d["progs"].values():
        for e, go, end in rows:
            if first <= int(e) <= last:
                per.setdefault(int(e), []).append((end - go) / mhz)
                gos.append(go)
                ends.append(end)
    times = {e: (max(v), statistics.median(v)) for e, v in per.items()}
    return times, ((max(ends) - min(gos)) / mhz if gos else float("nan"))


def main() -> None:
    argv = sys.argv[1:]
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--at", required=True, help="kernel-name regex of the enqueue the window ends at")
    ap.add_argument("--nth", type=int, default=1, help="which match (1-based; negative from the end)")
    ap.add_argument("--from", dest="start", default="", help="kernel-name regex of the window's first enqueue")
    ap.add_argument("--from-after", dest="start_after", default="", help="kernel-name regex: the window starts right "
                    "after the last enqueue before the --at one that matches (instead of --from)")
    ap.add_argument("--after", type=int, default=0, help="enqueues after the --at one")
    ap.add_argument("--prelude", default="", help="enqueues run before the window (indices or kernel-name regexes, "
                    "REGEX@N / REGEX@-N; see the module's doc): the producers of the buffers the window reads")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--against", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bands", type=Path, default=None)
    ap.add_argument("--mhz", type=float, default=1350.0, help="the AI clock the cycles are counted at")
    args = ap.parse_args(argv)
    if "--skip-unsupported" not in rest:
        rest = rest + ["--skip-unsupported"]
    cases = [args.case] + ([args.against] if args.against is not None else [])
    wins, names, pre = {}, {}, {}
    for c in cases:
        names[c] = enqueue_names(c)
        wins[c] = find_window(names[c], args.at, args.nth, args.start, args.after, args.start_after)
        f, l = wins[c]
        pre[c] = find_prelude(names[c], args.prelude, f) if args.prelude else []
        print(f"{c}: window {f}..{l} ({l - f + 1} enqueues)" + (f", prelude {pre[c]}" if pre[c] else ""), flush=True)
    same_len = True
    if args.against is not None:
        (fa, la), (fb, lb) = wins[args.case], wins[args.against]
        same_len = la - fa == lb - fb
        if not same_len:
            print(f"the windows differ in length ({la - fa + 1} here, {lb - fb + 1} there): spans and the times summed by "
                  "kernel names", flush=True)
    if args.list:
        for c in cases:
            f, l = wins[c]
            if c is not args.case:
                print(f"{c}:")
            for e in pre[c]:
                print(f"  (prelude) e{e}  {names[c][e][:100]}")
            for e in range(f, l + 1):
                print(f"  e{e}  {names[c][e][:110]}")
        return
    got = {}
    for c in cases:
        f, l = wins[c]
        t0 = time.time()
        js = run_case(c, f, l, args.out / c.name if args.out else c / "window", rest, pre[c])
        if js is None:
            continue
        got[c] = per_enqueue(js, f, l, args.mhz)
        print(f"{c}: orrery {time.time() - t0:.0f} s, span {got[c][1]:.1f} us", flush=True)
    if args.case not in got:
        return
    f, l = wins[args.case]
    times, span = got[args.case]
    other = got.get(args.against) if args.against is not None else None
    if other and not same_len:
        fo, lo = wins[args.against]
        sums: dict[str, list[float]] = {}
        for c, (ff, ll), tt, k in ((args.against, (fo, lo), other[0], 0), (args.case, (f, l), times, 1)):
            for e in range(ff, ll + 1):
                v = sums.setdefault(names[c][e][:80], [0.0, 0.0, 0, 0])
                v[k] += tt.get(e, (0.0,))[0]
                v[2 + k] += 1
        print("busiest-chip us summed by kernel names: there (n) -> here (n)")
        for nm, (a, b, na, nb) in sorted(sums.items(), key=lambda kv: -abs(kv[1][1] - kv[1][0])):
            print(f"  {a:9.1f} ({na}) -> {b:9.1f} ({nb})  {b - a:+8.1f}  {nm}")
        print(f"span: {other[1]:.1f} -> {span:.1f} us ({span - other[1]:+.1f})")
        return
    print("enqueue   busiest    median" + ("   there -> here (busiest)" if other else "") + "  kernels")
    for k, e in enumerate(range(f, l + 1)):
        b, m = times.get(e, (float("nan"), float("nan")))
        line = f"  e{e:<6d} {b:9.1f} {m:9.1f}"
        if other:
            fo = wins[args.against][0]
            bo = other[0].get(fo + k, (float("nan"),))[0]
            line += f"   {bo:9.1f} -> {b:9.1f} ({b - bo:+7.1f})"
        print(line + "  " + names[args.case][e][:80])
    if other:
        print(f"span: {other[1]:.1f} -> {span:.1f} us ({span - other[1]:+.1f})")
    else:
        print(f"span: {span:.1f} us")
    if args.bands is not None:
        kb = load_bands_module()
        items = []
        for k, e in enumerate(range(f, l + 1)):
            b = times.get(e, (None,))[0]
            ch = None
            if other:
                bo = other[0].get(wins[args.against][0] + k, (None,))[0]
                ch = (b - bo) if b is not None and bo is not None else None
            items.append((f"e{e}", names[args.case][e], b, ch))
        lines = kb.report(kb.load(args.bands), "step", items, env=kb.case_env(args.case))
        print(f"known bands ({args.bands.name}, in a model's window, busiest chip):" if lines else
              f"known bands ({args.bands.name}): none for these kernels")
        for line in lines:
            print("  " + line)


def load_bands_module():
    """orrery/bands.py by its path: the orrery package's __init__ needs numpy, these scripts do not."""
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "orrery" / "bands.py"
    spec = importlib.util.spec_from_file_location("orrery_bands", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["orrery_bands"] = mod  # (dataclasses look the module up by name)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    main()
