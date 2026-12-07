"""One orrery timing against a fixed set of device targets: the decode matmuls (a KDA layer's x projection on both NoCs
/ on NoC 0, and its o projection), the MoE experts op without and with its weight reads, the row ring link bench and the
DRAM reads by grid row. Prints each target's device and orrery values with the error, per group the mean and the
largest |error|, and one summary line.

    PYTHONPATH=. python tools/orrery_fit.py [groups=dmm,exp,expw,blind,ring,dram] [timing k=v ..]

blind: a variant of the experts op (e5, and e5 with its matmuls removed) at 64 / 256 / 512 tokens whose device answers
were read only after orrery's predictions (the op's span).

Bundles: ORRERY_BUNDLES (default: the current directory) holds one bundle directory per arm, named as below. The device
values are one machine's answers: FW times for the matmuls, the op's span for the experts op, the ring's round (LB-RND
start to start, median over cores and rounds after the first), each grid row's median kernel time and the slowest core
for the DRAM reads. orrery's cycles are taken at 1,350 MHz.
"""

import collections
import os
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from orrery import cache, launch, zones
from orrery.bundle import Bundle

sys.path.insert(0, os.path.dirname(__file__))
import orrery_ring  # noqa: E402
import orrery_rows  # noqa: E402

MHZ = 1350.0
ROOT = os.environ.get("ORRERY_BUNDLES", ".")

# (name, bundle arm, program id, device us)
OPS = {
    "dmm": [("x_proj 2 NoCs", "decode_matmul_x_proj", 128, 62.7), ("x_proj NoC 0", "decode_matmul_x_proj", 192, 68.7),
            ("kda_o", "decode_matmul_o_proj", 128, 22.2)],
    "exp": [("today 256 (no weights)", "moe_experts_3_noweights", 398, 335.3), ("today 512 (no weights)", "moe_experts_3_noweights", 462, 358.9),
            ("e5 256 (no weights)", "moe_experts_v5_noweights", 398, 310.4), ("e5 512 (no weights)", "moe_experts_v5_noweights", 462, 343.5)],
    "expw": [("today 64", "moe_experts_3", 466, 476.2), ("today 256", "moe_experts_3", 530, 553.9),
             ("today 512", "moe_experts_3", 594, 582.0), ("e5 64", "moe_experts_v5_3", 466, 472.0),
             ("e5 256", "moe_experts_v5_3", 530, 566.5), ("e5 512", "moe_experts_v5_3", 594, 574.8)],
    # blind predictions (the device answers read after orrery's prediction; the op's span)
    "blind": [("blind e5 64", "moe_experts_v5_b", 466, 251.4), ("blind e5 256", "moe_experts_v5_b", 530, 310.2),
              ("blind e5 512", "moe_experts_v5_b", 594, 344.1), ("blind e5 no mm 64", "moe_experts_v5_nomm", 466, 201.9),
              ("blind e5 no mm 256", "moe_experts_v5_nomm", 530, 253.3),
              ("blind e5 no mm 512", "moe_experts_v5_nomm", 594, 323.7)],
}
RING = [4.83, 10.53, 21.10, 4.68, 9.03, 17.27, 21.29, 22.25, 17.28]  # the ring bench, in the bundle's program order
DRAM = {  # the DRAM rows bench: the rows y 2-9, then the slowest core
    "rr NoC 0": ([83.2, 80.0, 72.5, 61.9, 54.5, 46.1, 31.5, 31.2], 84.1),
    "rr NoC 1": ([75.7, 80.6, 85.5, 89.5, 92.6, 93.9, 94.7, 94.6], 129.5),
    "rr NoC b": ([81.8, 79.6, 72.0, 65.9, 54.6, 37.7, 36.9, 36.7], 88.8),
    "bank NoC 0": ([51.5, 59.2, 55.3, 46.8, 41.2, 37.7, 31.0, 29.8], 60.5),
    "bank NoC 1": ([114.7, 113.3, 112.5, 115.0, 115.6, 116.1, 116.3, 116.5], 124.4),
    "bank NoC b": ([58.1, 58.1, 58.9, 58.7, 58.3, 57.3, 58.1, 57.6], 63.0),
}

_BUNDLES = {}


def bundle(arm):
    if arm not in _BUNDLES:
        _BUNDLES[arm] = Bundle.load(os.path.join(ROOT, arm))
    return _BUNDLES[arm]


def program(arm, pid):
    return next(p for p in bundle(arm).programs if p.id == pid)


def markers(b, prog, timing):
    res = launch.run_program(b, prog, timing)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        path = f.name
    zones.sim_csv(path, res.run.l1_read, [(cr.physical[0], cr.physical[1], cr.tile) for cr in res.cores],
                  prog.hal("PROFILER")[0], zones.elf_zone_ids(b.root))
    lines = open(path).read().splitlines()
    os.unlink(path)
    return res, lines


def ring_round(lines):
    z = orrery_ring.zone_times(lines)
    per = collections.defaultdict(list)
    for (run, x, y, zone), v in z.items():
        if zone == "LB-RND":
            per[(run, x, y)] = sorted(a for a, _ in v)
    p = [(b - a) / MHZ for s in per.values() for a, b in zip(s[1:], s[2:])]
    return statistics.median(p)


def dram_rows(b, prog, lines, res):
    per = orrery_rows.spans(lines)
    phys = {cr.logical: cr.physical for cr in res.cores}
    _, by_logical = orrery_rows.label(prog)
    want = {phys[c] for c in by_logical if c in phys}
    rows = collections.defaultdict(list)
    for (run, x, y), cyc in per.items():
        if (x, y) in want:
            rows[y].append(cyc / MHZ)
    return [statistics.median(rows[y]) for y in sorted(rows)], max(max(v) for v in rows.values())


def evaluate(timing, groups):
    jobs = []
    for g in ("dmm", "exp", "expw", "blind"):
        if g in groups:
            for name, arm, pid, dev in OPS[g]:
                jobs.append((g, name, dev, lambda arm=arm, pid=pid: launch.run_program(bundle(arm), program(arm, pid),
                                                                                      timing).cycles / MHZ))
    if "ring" in groups:
        b = bundle("ring_bench")
        for i, prog in enumerate(b.programs):
            name, _ = orrery_ring.label(prog)
            jobs.append(("ring", name, RING[i], lambda prog=prog, b=b: ring_round(markers(b, prog, timing)[1])))
    if "dram" in groups:
        b = bundle("dram_row_bench")
        for name, prog in orrery_rows.case_programs(b):
            key = " ".join(name.split()[:1] + name.split()[-2:])  # "rr NoC 0"
            dev = DRAM[key]

            def f(prog=prog, b=b):
                res, lines = markers(b, prog, timing)
                return dram_rows(b, prog, lines, res)

            jobs.append(("dram", key, dev, f))
    with ThreadPoolExecutor(4) as ex:  # (4 threads at most)
        outs = list(ex.map(lambda j: j[3](), jobs))
    return [(g, name, dev, out) for (g, name, dev, _), out in zip(jobs, outs)]


def report(results, label=""):
    errs = collections.defaultdict(list)
    print(f"== {label}")
    for g, name, dev, out in results:
        if g == "dram":
            rows, slow = out
            e = [100 * (k - d) / d for k, d in zip(rows, dev[0])]
            eo = 100 * (slow - dev[1]) / dev[1]
            errs["dram rows"] += [abs(v) for v in e]
            errs["dram op"].append(abs(eo))
            print(f"  dram {name:11s} rows orrery " + " ".join(f"{v:5.1f}" for v in rows) + f" | op {slow:6.1f} "
                  f"(device {dev[1]:6.1f}, {eo:+5.1f} %); row errors " + " ".join(f"{v:+4.0f}" for v in e))
        else:
            e = 100 * (out - dev) / dev
            errs[g].append(abs(e))
            print(f"  {g:4s} {name:24s} device {dev:7.2f}  orrery {out:7.2f}  {e:+6.1f} %")
    summ = {g: (statistics.mean(v), max(v)) for g, v in errs.items()}
    print("  SUMMARY " + "; ".join(f"{g} mean |err| {m:.1f} % (max {x:.1f})" for g, (m, x) in summ.items()))
    return summ


if __name__ == "__main__":
    groups = {"dmm", "exp", "expw", "blind", "ring", "dram"}
    timing = cache.default_timing()
    over = []
    for kv in sys.argv[1:]:
        k, v = kv.split("=")
        if k == "groups":
            groups = set(v.split(","))
        else:
            timing[k] = int(v)
            over.append(kv)
    report(evaluate(timing, groups), " ".join(over) or "timing.json as it is")
