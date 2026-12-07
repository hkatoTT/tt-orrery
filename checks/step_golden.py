"""The multi-chip golden timing record (every chip's every program: enqueue n, go, the last DONE) of a captured run, to
check that a change keeps every simulated timing of the multi-chip path (run_sequence, the dispatcher, the Ethernet fabric) the same.

    python checks/step_golden.py record|check <file.json> [case] [--chips 0,4] [--count N] [--threads T] [--eth 0]
                                                     (from the repository root, PYTHONPATH=.)

The default case is examples/captures/fab_ar (32 chips, every enqueue); checks/step_fab_ar.json is its record under
the default timing set. record writes the record; check runs again and compares (exit 1 on any difference). Also prints
the wall times (engine, queuing) and the engine's counters, and on macOS the machine instructions and cycles of the run
itself (the enqueues, not the load or the boot: proc_pid_rusage before and after).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from orrery.cache import default_timing
from orrery.capture import Capture, MultiChip, run_sequence
from orrery.thp import reexec_for_thp


def run_counters():
    """macOS: this process's machine instructions and cycles so far (proc_pid_rusage, RUSAGE_INFO_V4's ri_instructions
    and ri_cycles), else None."""
    if sys.platform != "darwin":
        return None
    import ctypes
    import os

    class Info(ctypes.Structure):  # (rusage_info_v4: the uuid, then 64-bit fields; ri_instructions is the 30th)
        _fields_ = [("uuid", ctypes.c_uint8 * 16), ("v", ctypes.c_uint64 * 40)]

    r = Info()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(r)) != 0:
        return None
    return r.v[29], r.v[30]

reexec_for_thp()  # (Linux: glibc's malloc in huge pages, orrery/thp.py; ORRERY_THP=0: off)

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["record", "check", "run"])
ap.add_argument("file", type=Path)
ap.add_argument("case", type=Path, nargs="?",
                default=Path(__file__).resolve().parents[1] / "examples" / "captures" / "fab_ar")
ap.add_argument("--chips", default="", help="a subset of the chips (default: every chip)")
ap.add_argument("--count", type=int, default=0, help="the first N enqueues (default: all)")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--eth", type=int, default=1)
ap.add_argument("--window", type=int, default=0, help="the system's window (cycles; 0: the link latency)")
ap.add_argument("--prefix", action="store_true", help="check: compare each chip's programs as far as both have them")
ap.add_argument("--relative", action="store_true",
                help="check: times from the system's first go (the earliest first go of all chips) in each record, "
                     "so a shift of the whole step (the boot's end) is not a difference")
ap.add_argument("--save", type=Path, help="check: also write this run's record here")
ap.add_argument("--start-at", type=int, default=0,
                help="run the booted system idle to this time (cycles) before the first enqueue: the same start for "
                     "runs whose boot ends at different times (e.g. other windows)")
a = ap.parse_args()
t0 = time.perf_counter()
cap = Capture.load(a.case)
chips = [int(x) for x in a.chips.split(",")] if a.chips else []
skip = set()
if chips:
    cap = cap.subset(chips)
    fab = ("worker_writer", "multicast_writer", "tt_fabric_mux", "head_pick2_col", "h1_send")
    skip = {p.id for p in cap.bundle.programs if any(k in fab for k in p.kernel_names)}
t_load = time.perf_counter() - t0
mc = MultiChip(cap, default_timing(), threads=a.threads, window=a.window or None)
for r in mc.runs:
    r.keep_payload(True)
if chips:
    mc.sys.drop_unlinked(True)
if a.eth:
    mc.start_eth_firmware()
mc.replay(wait_budget=200_000 if chips else 5_000_000)
if a.start_at:
    booted = mc.sys.stats()["now"]
    if booted > a.start_at:
        sys.exit(f"the boot ended at {booted}, past --start-at {a.start_at}")
    mc.sys.run(a.start_at)
    print(f"booted at {booted}, idle to {mc.sys.stats()['now']}")
c0 = run_counters()
t1 = time.perf_counter()
entries = cap.seq[:a.count] if a.count else cap.seq
out = run_sequence(mc, entries, skip_unsupported=True, skip_pids=skip, until=mc.sys.now + 400_000_000)
wall = time.perf_counter() - t1
c1 = run_counters()
if c0 and c1:
    print(f"run: machine instructions {(c1[0] - c0[0]) / 1e9:.3f} G, cycles {(c1[1] - c0[1]) / 1e9:.3f} G")
rec = {str(c.id): out[c.id] for c in cap.spec.chips}
st = mc.sys.stats()
print(out["_wall"]); print(f"{len(entries)} enqueues on {len(cap.spec.chips)} chips: load {t_load:.1f} s, run {wall:.1f} s (engine "
      f"{out['_wall']['engine_s']:.1f}, queuing {out['_wall']['queuing_s']:.1f}); done {out['_done']}; {st}")
if a.mode == "record":
    a.file.write_text(json.dumps({"args": vars(a) | {"file": str(a.file), "case": str(a.case)}, "programs": rec}))
    print(f"recorded {sum(map(len, rec.values()))} programs")
elif a.mode == "check":
    d = json.loads(a.file.read_text())
    ref = d.get("programs") or {str(k): v for k, v in d["progs"].items()}  # (or orrery_step --out's progs)
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        a.save.write_text(json.dumps({"args": vars(a) | {"file": str(a.file), "case": str(a.case),
                                                         "save": str(a.save)}, "programs": rec}))
    if a.relative:
        def rel(r):
            t0 = min((p[0][1] for p in r.values() if p), default=0)
            return {c: [[n, go - t0, end - t0] for n, go, end in p] for c, p in r.items()}, t0
        ref, r0 = rel({c: [list(x) for x in v] for c, v in ref.items()})
        rec, g0 = rel({c: [list(x) for x in v] for c, v in rec.items()})
        print(f"relative: the record's first go {r0}, this run's {g0} (shift {g0 - r0:+d} cycles)")
    bad = 0
    for c, v in ref.items():
        got = [list(x) for x in rec.get(c, [])]
        if a.prefix:
            n = min(len(got), len(v))
            got, v = got[:n], v[:n]
        if got != v:
            bad += 1
            k = next((i for i, (x, y) in enumerate(zip(got, v)) if x != y), min(len(got), len(v)))
            print(f"  chip {c}: differs at program {k}: {got[k] if k < len(got) else None} vs {v[k] if k < len(v) else None}")
    print("STEP SAME" if not bad else f"STEP DIFFERS on {bad} chips")
    sys.exit(1 if bad else 0)
