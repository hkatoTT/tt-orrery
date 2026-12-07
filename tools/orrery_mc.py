"""orrery on a many-chip capture.

    python3 tools/orrery_mc.py boot <case dir> [--threads N]          boot every chip, replay the host's setup; report
    python3 tools/orrery_mc.py seq <case dir> [--first N] [--count M]  then run the enqueues in order (each chip on its
                                                                       own, a dispatcher's gap between programs) and
                                                                       compare each with the device profile
The device profile's rows (DEVICE FW START / END CYCLE per op and chip) are matched to the enqueues by order within
each trace replay session (the captured enqueues of a trace are its replays' ops, in order).
"""

from __future__ import annotations

import argparse
import gzip
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery.capture import Capture, MultiChip, run_sequence  # noqa: E402

CLK_GHZ = 1.35


def profile_ops(root: Path) -> list[dict]:
    rows = []
    for p in sorted((root / "prof").glob("cpp_device_perf_report*.csv.gz")):
        with gzip.open(p, "rt") as f:
            header = None
            for line in f:
                cells = [c.strip() for c in line.rstrip("\n").split(",")]
                if header is None:
                    header = cells
                    continue
                rows.append(dict(zip(header, cells)))
    return rows


def symbols(case: Path) -> dict:
    """Per firmware (active_erisc, subordinate_active_erisc, brisc, ...): (start, end, name) of its functions, from the
    capture's disasm (objdump -t), for pcs in L1."""
    import re  # noqa: PLC0415
    pat = re.compile(r"^([0-9a-f]{8}) .{7} (\S+)\s+([0-9a-f]{8}) (\S+)$")
    out = {}
    for p in sorted((case / "disasm").glob("firmware__*.txt")):
        if "_weakened" in p.name:
            continue
        tag = p.name.split("__")[1]
        rows = []
        for line in p.read_text(errors="replace").splitlines():
            m = pat.match(line)
            if m and m.group(2).startswith(".text"):
                a, n = int(m.group(1), 16), int(m.group(3), 16)
                if n:
                    rows.append((a, a + n, m.group(4)))
        out[tag] = sorted(rows)
    return out


def where(syms: dict, tag: str, pc: int) -> str:
    for a, b, name in syms.get(tag, []):
        if a <= pc < b:
            return f"{tag}:{name}+0x{pc - a:x}"
    return f"{tag}:?"


def diagnose(mc: MultiChip, chips=(0,), syms=None) -> None:
    """Each active Ethernet tile's two cores and a few workers' BRISC: state, pc (and its function), time."""
    syms = syms or {}
    for i in chips:
        r = mc.runs[i]
        for t, _ in mc.eth_tiles[i][:2]:
            for slot, tag in ((0, "active_erisc"), (4, "subordinate_active_erisc")):
                h = r.hart(t, slot)
                print(f"  chip {i} eth tile {t} slot {slot}: {h.state} pc 0x{h.pc:x} ({where(syms, tag, h.pc)}) t {h.t} "
                      f"instret {h.instret}")
        for (lx, ly), t in list(mc.workers[i].items())[:1]:
            h = r.hart(t, 0)
            print(f"  chip {i} worker ({lx},{ly}) BRISC: {h.state} pc 0x{h.pc:x} ({where(syms, 'brisc', h.pc)}) t {h.t}")


def boot(args) -> MultiChip:
    t0 = time.perf_counter()
    cap = Capture.load(args.case)
    print(f"capture: {len(cap.spec.chips)} chips, {len(cap.spec.links)} links (each way), {len(cap.bundle.programs)} "
          f"programs, {len(cap.seq)} enqueues, hostlog {len(cap.hostlog)} records ({time.perf_counter() - t0:.1f} s)",
          flush=True)
    t1 = time.perf_counter()
    mc = MultiChip(cap, threads=args.threads)
    print(f"images loaded, engines started ({time.perf_counter() - t1:.1f} s)", flush=True)
    mc.start_eth_firmware()
    try:
        st = mc.replay(verbose=args.verbose)
    except Exception as e:  # noqa: BLE001
        print(f"replay FAILED: {e}", flush=True)
        diagnose(mc, range(len(mc.runs)) if args.verbose else (0, 1), symbols(args.case))
        raise SystemExit(1)
    print(f"replay: {st.writes} writes, {st.reg_writes} register writes, {st.resets} resets, {st.waits} waits "
          f"({len(st.waits_failed)} not met), skipped {st.skipped}; at {st.cycles} cycles ({st.cycles / CLK_GHZ / 1e3:.1f} "
          f"us), {st.wall_s:.1f} s; system {mc.sys.stats()}", flush=True)
    for w in st.waits_failed[:12]:
        print(f"  wait not met: chip {w[0]} core {w[1]} {w[2]}: wanted {w[3]}, has {w[4]}")
    diagnose(mc, (0,), symbols(args.case))
    return mc


def seq(args) -> None:
    mc = boot(args)
    entries = mc.cap.seq[args.first:args.first + args.count] if args.count else mc.cap.seq[args.first:]
    t0 = time.perf_counter()
    out = run_sequence(mc, entries, gap=lambda n, chip: args.gap, skip_unsupported=args.skip_unsupported)
    wall = time.perf_counter() - t0
    print(f"ran {len(entries)} enqueues: done {out['_done']}, end {out['_end']} cycles, {wall:.1f} s; {mc.sys.stats()}")
    per = {}
    for dev, progs in out.items():
        if str(dev).startswith("_"):
            continue
        for n, go, end in progs:
            per.setdefault(n, []).append((end - go) / CLK_GHZ / 1e3)
    for e in entries:
        v = per.get(e["n"], [])
        if v:
            print(f"  enqueue {e['n']} ({'trace' if e.get('trace') else 'eager'}, {len(e['ranges'])} ranges): "
                  f"orrery {statistics.median(v):.2f} us median over {len(v)} chips (max {max(v):.2f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("boot", "seq"):
        a = sub.add_parser(name)
        a.add_argument("case", type=Path)
        a.add_argument("--threads", type=int, default=1)
        a.add_argument("--verbose", action="store_true")
        if name == "seq":
            a.add_argument("--first", type=int, default=0)
            a.add_argument("--count", type=int, default=0)
            a.add_argument("--gap", type=int, default=700)
            a.add_argument("--skip-unsupported", action="store_true",
                           help="leave out a program orrery cannot run (e.g. dataflow buffers in a capture without the dispatcher's config words)")
    args = ap.parse_args()
    {"boot": boot, "seq": seq}[args.cmd](args)


if __name__ == "__main__":
    main()
