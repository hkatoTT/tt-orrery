"""The golden timing records of the single-chip checks: every simulated timing a program's run gives, to check that a
change to the engine keeps every simulated cycle the same.

    python checks/golden.py record <out.json> [target ...]
    python checks/golden.py check <golden.json> [target ...]       (from the repository root, PYTHONPATH=.)

The targets are the single-chip captures under examples/captures (decode_matmul_x_proj: two decode matmul
programs; moe_experts_256: one MoE experts op). ORRERY_LIB picks the library (default:
engine/build). checks/golden.json is the record under the default timing set. Per program, two runs from the booted chip:
  plain: cycles, t_go / t_end, each core's DONE time, every profiler marker (static id, type, timestamp) of every
         RISC, the NoC counters of every core, each hart's pc / state / t / instret / parked cycles / registers,
         the engine's counters (events etc.)
  instrumented (log_noc + trace): a hash of the NoC log (every transaction's issue / done times and fields) and of
         the trace (every wait with its waker, every Tensix unit busy interval, every NoC transaction), each sorted.
Must match exactly: everything but the engine counters events / hart_runs / yields / by_kind (they count the
engine's own work; fewer is the point) and wall times.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

from orrery import cache, launch, zones
from orrery.bundle import Bundle
from orrery.thp import reexec_for_thp

J = str(Path(__file__).resolve().parents[1] / "examples" / "captures")
TARGETS = {  # name -> (capture dir under examples/captures, program indices)
    "decode_matmul_x_proj": ("decode_matmul_x_proj", [0, 1]),
    "moe_experts_256": ("moe_experts_256", [0]),
}
ENGINE_ONLY = ("events", "hart_runs", "yields", "events_hart_thread_effect_tile")


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def one(b: Bundle, pi: int) -> dict:
    prog = b.programs[pi]
    timing = cache.default_timing()
    res = launch.run_program(b, prog, timing)
    run = res.run
    paddr = prog.hal("PROFILER")[0]
    markers, noc_ctr, harts = {}, {}, {}
    for cr in res.cores:
        key = f"{cr.logical[0]},{cr.logical[1]}"
        per = {}
        for rv, risc in enumerate(zones.RISCS):
            addr = paddr + 4 * zones.CONTROL_WORDS + rv * 4 * zones.VECTOR_WORDS
            per[risc] = zones.sim_markers(run.l1_read(cr.tile, addr, 4 * zones.VECTOR_WORDS))
        markers[key] = per
        noc_ctr[key] = run.noc_counters(cr.tile)
        for rv in range(5):
            h = run.hart(cr.tile, rv)
            x, w = run.hart_regs(cr.tile, rv)
            harts[f"{key}/{rv}"] = [h.pc, h.state, h.t, h.instret, h.parked_cycles, x, w]
    stats = dict(res.stats)
    out = {
        "cycles": res.cycles, "t_go": res.t_go, "t_end": res.t_end, "boot_cycles": res.boot_cycles,
        "done": {f"{c.logical[0]},{c.logical[1]}": c.done_t for c in res.cores},
        "markers_hash": _h(markers), "n_markers": sum(len(v) for p in markers.values() for v in p.values()),
        "noc_counters_hash": _h(noc_ctr), "harts_hash": _h(harts),
        "stats_exact": {k: v for k, v in stats.items() if k not in ENGINE_ONLY},
        "stats_engine": {k: v for k, v in stats.items() if k in ENGINE_ONLY},
        "wall_s": res.wall_s,
    }
    # a few zone durations in the clear (for reading the record)
    out["markers_sample"] = json.loads(json.dumps({k: markers[k] for k in list(markers)[:2]}))
    del res, run
    # instrumented
    res2 = launch.run_program(b, prog, timing, log_noc=True, trace=True)
    nl = sorted((e["t_issue"], e["t_done"], e["tile"], e["kind"], e["noc"], e["posted"], e["far_coord"], e["len"],
                 e["local_addr"], e["far_addr"]) for e in res2.noc)
    tr = sorted(res2.run.trace_events())
    out["noc_log_hash"] = _h(nl)
    out["n_noc_log"] = len(nl)
    out["trace_hash"] = _h(tr)
    out["n_trace"] = len(tr)
    out["cycles_instrumented"] = res2.cycles
    return out


def run_targets(names):
    rec = {}
    for name in names:
        d, pis = TARGETS[name]
        b = Bundle.load(f"{J}/{d}")
        for pi in pis:
            t = time.time()
            r = one(b, pi)
            rec[f"{name}#{pi}"] = r
            print(f"{name}#{pi}: {r['cycles']} cycles, {r['stats_engine']['events']} events, "
                  f"{r['wall_s']:.2f} s ({time.time() - t:.1f} s both runs)", flush=True)
    return rec


def main():
    reexec_for_thp()  # (Linux: glibc's malloc in huge pages, orrery/thp.py; ORRERY_THP=0: off)
    mode, path = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or list(TARGETS)
    if mode == "record":
        rec = run_targets(names)
        with open(path, "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        return
    gold = json.load(open(path))
    rec = run_targets(names)
    bad = 0
    for k, r in rec.items():
        g = gold[k]
        diffs = [f for f in g if f not in ("stats_engine", "wall_s") and g[f] != r[f]]
        ev0, ev1 = g["stats_engine"]["events"], r["stats_engine"]["events"]
        print(f"{k}: {'SAME' if not diffs else 'DIFF ' + ','.join(diffs)}; events {ev0} -> {ev1} "
              f"({ev1 / ev0 - 1:+.1%}); wall {g['wall_s']:.2f} -> {r['wall_s']:.2f} s")
        bad += bool(diffs)
    print("ALL SAME" if not bad else f"{bad} DIFFERENT")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
