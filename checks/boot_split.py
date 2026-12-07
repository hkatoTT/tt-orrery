"""The boot's state cut and uncut: launch.boot runs the boot uncut whatever ORRERY_SPLIT_RUN says, since a run with
nothing left to do ends at its latest event's time, the engine's own accounting of the polling cores' last retries,
which the cuts move (a few cycles on the go). What the boot leaves must still be the same cut: every core's pc, state,
time, instructions, parked cycles and registers, and every core's L1, booted whole and cut into pieces of N cycles
(ORRERY_TURN_CHECK=1 too: every global step at its turn).

    python checks/boot_split.py [N]      (from the repository root, PYTHONPATH=.; default 37; the boots of the
                                          single-chip captures checks/golden.py runs)
"""

import hashlib
import os
import sys

from orrery import cache, launch
from orrery.bundle import Bundle

sys.path.insert(0, os.path.dirname(__file__))
import golden  # noqa: E402


def state(b: Bundle, prog, cut: int):
    run = launch.Run(prog.harvest_mask(), cache.default_timing())
    pl = launch.plan(b, prog, run.virtual_to_physical, run.tile_at, None)
    steps = launch.boot_steps(pl, 5_000_000)
    launch.apply_steps(run, steps[:-1])
    run.split_run(cut)
    t, _ = launch.apply_steps(run, steps[-1:])
    out = {}
    for cr in pl.cores:
        for rv in range(5):
            h = run.hart(cr.tile, rv)
            out[(cr.logical, rv)] = (h.pc, h.state, h.t, h.instret, h.parked_cycles, run.hart_regs(cr.tile, rv))
        out[(cr.logical, "l1")] = hashlib.sha256(run.l1_read(cr.tile, 0, 1536 << 10)).hexdigest()
    return t, out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 37
    os.environ["ORRERY_TURN_CHECK"] = "1"
    bad, k = 0, 0
    for name, (d, pis) in golden.TARGETS.items():
        b = Bundle.load(f"{golden.J}/{d}")
        for pi in pis:
            prog = b.programs[pi]
            (t0, s0), (t1, s1) = state(b, prog, 0), state(b, prog, n)
            diff = [x for x in s0 if s0[x] != s1[x]]
            k += 1
            bad += bool(diff)
            print(f"{name}#{pi}: boot {'SAME' if not diff else f'DIFF ({len(diff)} of {len(s0)}, e.g. {diff[0]})'}"
                  f" (its end: {t0} whole, {t1} cut, the engine's accounting)")
    print(f"boot cut at {n}: {'ALL SAME' if not bad else f'{bad} DIFFERENT'} ({k} boots)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
