"""Run a captured program on orrery and write its timeline as a Chrome / Perfetto trace (open in ui.perfetto.dev).

    PYTHONPATH=. python tools/orrery_trace.py <bundle case dir> <out.json> [program=I] [timing k=v ...]
"""

import sys
import time

from orrery import cache, launch, trace
from orrery.bundle import Bundle


def main():
    root, out = sys.argv[1], sys.argv[2]
    timing, pi = cache.default_timing(), 0
    for kv in sys.argv[3:]:
        k, v = kv.split("=")
        if k == "program":
            pi = int(v)
        else:
            timing[k] = int(v)
    b = Bundle.load(root)
    prog = b.programs[pi]
    ks = prog.kernels()
    roles = {tuple(c): "/".join(sorted({ks[k]["name"] for k in g["kernel_ids"]})) for g in prog.groups()
             for c in g["core_list"]}
    t0 = time.perf_counter()
    plain = launch.run_program(b, prog, timing)
    t1 = time.perf_counter()
    res = launch.run_program(b, prog, timing, trace=True)
    t2 = time.perf_counter()
    n = trace.chrome_trace(res, b, prog, out, roles=roles)
    t3 = time.perf_counter()
    print(f"{root} program {prog.d['program_id']}: {res.cycles} cycles (untraced {plain.cycles}); run {t1 - t0:.3f} s, "
          f"traced {t2 - t1:.3f} s, export {t3 - t2:.2f} s, {n} events -> {out}")


if __name__ == "__main__":
    main()
