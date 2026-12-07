"""orrery against unmodified ttsim on a captured program: per core and RISC, the pcs executed and how often (outside
the wait loops: those orrery parked, the short loops that store nothing, the wall-clock delay loops), each tile's NoC
counters, and the control state each core leaves in L1 [0, unreserved) (the profiler's buffers, with timestamps,
left out).

    PYTHONPATH=. python tools/orrery_oracle.py <bundle case dir> [--program I] [--boot N] [--max-clocks N]

--boot N compares the firmware boot alone on the program's first N cores (the program is not run).
ttsim runs in a child process (its state is global, and it stops the process on what it does not support).
Build its library first: make -C engine oracle TTSIM=<ttsim src>.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter

from orrery import cache, launch, oracle
from orrery.bundle import Bundle

CHILD = r"""
import json, sys
from orrery.bundle import Bundle
from orrery import oracle
b = Bundle.load(sys.argv[1]); prog = b.programs[int(sys.argv[5])]
n = int(sys.argv[4])
o = oracle.run_ttsim(b, prog, max_clocks=int(sys.argv[2]), boot_only=n > 0, n_cores=n or None)
json.dump({"clocks": o.clocks, "wall_s": o.wall_s,
           "pc_counts": {f"{c[0]},{c[1]},{rv}": {str(p): n for p, n in m.items()} for (c, rv), m in o.pc_counts.items()},
           "noc": {f"{c[0]},{c[1]}": v for c, v in o.noc.items()},
           "l1_cores": [list(c) for c in o.l1]}, open(sys.argv[3], "w"))
with open(sys.argv[3] + ".l1", "wb") as f:
    for c in o.l1:
        f.write(o.l1[c])
"""
RISCS = ("BRISC", "TRISC0", "TRISC1", "TRISC2", "NCRISC")  # orrery's and ttsim's core numbering (RV32_ID_*) alike
NOC_NAMES = ("atomic_resp", "wr_ack", "rd_resp", "posted_atomic", "nonposted_wr", "posted_wr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--program", type=int, default=0, help="the bundle's program index")
    ap.add_argument("--max-clocks", type=int, default=50_000_000)
    ap.add_argument("--out", default=os.environ.get("ORRERY_ORACLE_OUT", "oracle_ttsim.json"),
                    help="the ttsim child's results (JSON; its L1 images in <out>.l1); default ORRERY_ORACLE_OUT or "
                    "oracle_ttsim.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, "-c", CHILD, a.case, str(a.max_clocks), a.out, str(a.boot), str(a.program)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print("ttsim stopped:", (r.stdout + r.stderr).strip().splitlines()[-3:])
        return
    tt = json.load(open(a.out))
    print(f"ttsim: {tt['clocks']} clocks, {time.perf_counter() - t0:.1f} s")
    b = Bundle.load(a.case)
    prog = b.programs[a.program]
    t1 = time.perf_counter()
    if a.boot:
        run, plan_cores = oracle.orrery_boot_counted(b, prog, cache.default_timing(), n_cores=a.boot)
        cores = [(cr.logical, cr.tile) for cr in plan_cores]
        print(f"orrery boot: {time.perf_counter() - t1:.3f} s")
    else:
        res = launch.run_program(b, prog, cache.default_timing(), count_pcs=True, harvest=oracle.TTSIM_HARVEST)
        run = res.run
        cores = [(cr.logical, cr.tile) for cr in res.cores]
        print(f"orrery: {res.cycles} cycles, {res.wall_s:.3f} s")
    agg = Counter()
    worst = []
    for logical, tile in cores:
        for rv, name in enumerate(RISCS):
            t = {int(p): n for p, n in tt["pc_counts"].get(f"{logical[0]},{logical[1]},{rv}", {}).items()}
            k = run.pc_counts(tile, rv)
            loops = run.wait_loops(tile, rv) + [(p, p) for p in run.wait_pcs(tile, rv)] + oracle.poll_loops(
                lambda a, tile=tile: int.from_bytes(run.l1_read(tile, a, 4), "little"), set(k) | set(t))
            c = oracle.compare_pcs(k, loops, t, run.clock_pcs(tile, rv))
            agg["all_orrery"] += sum(k.values())
            agg["all_ttsim"] += sum(t.values())
            same_set = not c["only_orrery"] and not c["only_ttsim"]
            agg["cores"] += 1
            agg["same_pc_set"] += same_set
            agg["same_counts"] += same_set and c["n_count_diffs"] == 0
            agg["with_timed"] += c["n_timed"] > 0
            agg["instr_orrery"] += c["instr_orrery"]
            agg["instr_ttsim"] += c["instr_ttsim"]
            if not (same_set and c["n_count_diffs"] == 0):
                worst.append((logical, name, c))
    print(f"cores x RISCs {agg['cores']}: same pc set {agg['same_pc_set']}, same counts {agg['same_counts']} "
          f"({agg['with_timed']} with a wall-clock delay loop set apart); instructions outside wait loops "
          f"orrery {agg['instr_orrery']} / ttsim {agg['instr_ttsim']} (all: orrery {agg['all_orrery']} / ttsim "
          f"{agg['all_ttsim']})")
    for logical, name, c in worst[:8]:
        print(" ", logical, name, {k: c[k] for k in ("only_orrery", "only_ttsim", "n_count_diffs", "instr_orrery",
                                                    "instr_ttsim")}, [(hex(p), v) for p, v in c["count_diffs"].items()][:4])
    noc_same, noc_diff = 0, []
    for logical, tile in cores:
        k, t = run.noc_counters(tile), tt["noc"].get(f"{logical[0]},{logical[1]}")
        if k == t:
            noc_same += 1
        else:
            noc_diff.append((logical, {f"noc{i // 6}.{NOC_NAMES[i % 6]}": (k[i], t[i]) for i in range(12) if k[i] != t[i]}))
    print(f"NoC counters: {noc_same} / {len(cores)} tiles identical")
    for d in noc_diff[:6]:
        print(" ", d)
    if a.boot:
        return
    un = prog.d["l1"]["unreserved_base"]
    plo, psize = prog.hal("PROFILER")
    blob = open(a.out + ".l1", "rb").read()
    tt_l1 = {tuple(c): blob[i * un:(i + 1) * un] for i, c in enumerate(tt["l1_cores"])}
    l1_same, l1_diff = 0, Counter()
    for logical, tile in cores:
        kb, tb = bytearray(run.l1_read(tile, 0, un)), bytearray(tt_l1[tuple(logical)])
        kb[plo:plo + psize] = tb[plo:plo + psize] = bytes(psize)
        if kb == tb:
            l1_same += 1
            continue
        lo = None
        for i in range(un + 1):
            d = i < un and kb[i] != tb[i]
            if d and lo is None:
                lo = i
            elif not d and lo is not None:
                l1_diff[(lo & ~15, i - lo)] += 1
                lo = None
    print(f"L1 [0, {un}) without the profiler buffers: {l1_same} / {len(cores)} cores identical")
    for (lo, n), cnt in l1_diff.most_common(8):
        print(f"  0x{lo:05x}: {n} B differ on {cnt} cores")


if __name__ == "__main__":
    main()
