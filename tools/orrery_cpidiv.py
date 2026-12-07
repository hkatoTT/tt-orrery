"""The RISC-V integer op cost probe on orrery (the calibration target of cpi.div / cpi.mul): the programs of
calib/device/files/test_cpidiv_bench.py (BRISC, NCRISC; kernels/cpidiv_bench.cpp) as captured (the same binary as the
device run; a capture under the mock 8 x 4 mesh without a device works too), each run from a booted chip; each case's
cycles a unit read back from the core's L1 records (the kernel times itself on the wall clock, which orrery gives as
its cycle count), next to the device's (the test's CPIDIV_JSON output, cpidiv.json: the median over the chips).

    PYTHONPATH=. python tools/orrery_cpidiv.py <case dir with dump/> [--device cpidiv.json] [--set cpi.div=8 ..]

A dep unit is `op q, a, d; xor z, q, q; add a, a, z`, so the op's own cycles = the unit - the add unit + 1; an ind
unit is the op alone (4 independent ones in turn; loads: 8 to 8 registers). The loads and stores (lw / lwloc from L1
/ local RAM, sw to 2 or 8 regions of 16 bytes, copy64 = 1/8 of a 64-byte row move) are orrery's load / store timing's
targets. Prints per RISC and case: orrery's unit (warm run), the device's,
the ratio, and both op's own cycles.
"""

from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402

OPS = ["add", "mul", "div", "divu", "rem", "remu", "lw", "sw", "copy64", "lwloc", "swlw", "swlwfar", "sh", "sb",
       "shld", "mask", "walk", "walk17", "walk18", "walk19", "walk20", "gap21", "gap22", "gap23", "gap24", "gap25",
       "gap26", "gap27", "gap28", "gap29", "gap30", "gap31", "gap32", "gap33",
       "walk34", "walk35", "walk36", "walk37", "walk38", "walk39", "walk40", "walk41", "walk42", "walk43", "walk44", "walk45", "walk46", "walk47", "walk48", "walk49",
       "walk50", "walk51", "walk52", "walk53", "widen16", "move32",
       "lsq56", "lsq57", "lsq58", "lsq59", "lsq60", "lsq61", "lsq62", "lsq63",
       "prwd64", "prwd65", "prwd66", "prwd67", "rq68", "rq69", "rq70", "rq71", "rq72", "rq73", "rq74", "rq75",
       "rq76", "rq77", "rq78", "rq79", "rq80", "rq81", "rq82", "rq83",
       "rq84", "rq85", "rq86", "rq87", "rq88", "rq89", "rq90", "rq91",
       "rq92", "rq93", "rq94", "rq95", "rq96", "rq97", "rq98", "rq99", "rq100", "rq101", "rq102",
       "rq103", "rq104", "rq105"]  # (the case sets, by the test's CPIDIV_SET: add .. remu the integer ops; lw ..
# copy64, swlw, sh / sb / shld the loads and stores; CPIDIV_SET=mem: mask (L1 words through a volatile pointer, word by
# word / 8 loads first), walk (the experts op's 0/1 tile walk, volatile / plain); CPIDIV_SET=walk: walk18 .. walk20,
# the walk's pick in inline assembly as compiled (W0) and with one thing changed: no store (W1), an add for the mul
# (W2), no load (W3), the store to a fixed address (W4);
# CPIDIV_SET=gap: gap21 .. gap28, a mul / add then K addis then its use, a byte store then K addis then a load;
# CPIDIV_SET=gap2: gap29 .. gap33, the byte store to a new region at more K, word stores to a new region;
# CPIDIV_SET=walk6: walk50 .. walk53, dn_ctrl's 0/1 tile build per item with the op's own code (a unit = an
# item: G slots' rec_onehot8 clear + set, or the row marks; a = G, d = the picks a unit);
# CPIDIV_SET=lsq: lsq56 .. lsq63, the store queue around a row move in inline assembly (2 forms an op);
# CPIDIV_SET=prwd: prwd64 .. prwd67, decode_prepare's widen loop (PR-S-WD) with the captured binary's instructions
# as they are and with one thing changed (the loop's start in its 64-byte line, its two local-RAM loads from L1 or not
# loaded, the mul as a slli; a unit = 8 turns); CPIDIV_SET=rq: rq68 .. rq76, a load to its own register then K
# independent addis (K = 0 .. 12; L1 or the local RAM; two loads then K): how far a core runs ahead of a load not back;
# CPIDIV_SET=rq2: rq77 .. rq83, the same with K 5 / 7 / 9 / 10 and K 0 / 2 / 6 with a 64-nop tail (the body past
# 256 B with the loads' spacing unchanged); CPIDIV_SET=rq3: rq84 .. rq91; CPIDIV_SET=rq4: rq92 .. rq99;
# CPIDIV_SET=wq: rq103 .. rq105;
# CPIDIV_SET=walk2: walk34, the walk set's W2 split: the mul with the store at tile + 1152 + k / the add at
# tile + 64 + k;
# CPIDIV_SET=walk3: walk35 .. walk40, the mul with its operand made 0 / 1 / 2 instructions before or from a load
# chain (mode 1 an add), byte stores 8 a 16-byte group / the same byte / a new group each followed by a load, and with
# the walk's spacing and no load); CPIDIV_SET=walk5: walk47 .. walk49, the walk with a token of its own a pick
# (each pick's byte in another 16-byte group, as dn_ctrl's rec_onehot8; the mem / walk sets' picks are all token 0)
MAGIC = 0xC0D1


RISCS = {0: "brisc", 1: "ncrisc", 2: "brisc+", 3: "ncrisc+"}  # (CPIDIV_BOTH: 2 / 3 the two together in one program)
# (CPIDIV_PARTNER: 4 + K BRISC timing the cases while NCRISC runs partner K, 16 + K: the partner, no records)
RISCS.update({4 + k: f"brisc~{k}" for k in range(12)})


def records_all(bundle: Bundle, prog, timing: dict) -> tuple[list[tuple[dict, list[dict]]], int]:
    """-> ([(the kernel's header args, one record a case) for each cpidiv kernel of the program], the program's cycles):
    one run; a program runs one kernel (BRISC or NCRISC) or, with CPIDIV_BOTH, both on the same core."""
    ks = [k for k in prog.d["kernels"] if k["name"] == "cpidiv_bench"]
    res = launch.run_program(bundle, prog, timing, keep_payload=True)
    out = []
    for k in ks:
        core_key, args = next(iter(k["runtime_args"].items()))
        core = tuple(int(v) for v in core_key.split(","))
        out_addr, base, risc, iters, n = args[:5]
        if risc >= 16:  # (CPIDIV_PARTNER: a partner on NCRISC writes no records)
            continue
        cases = [tuple(args[5 + 4 * c : 9 + 4 * c]) for c in range(n)]
        cr = next(c for c in res.cores if c.logical == core)
        cb = next(c for c in prog.cbs(core) if c["index"] == 0)
        raw = res.run.l1_read(cr.tile, cb["address"] + 64 * base, 64 * n)
        recs = []
        for c in range(n):
            w = struct.unpack_from("<16I", raw, 64 * c)
            assert w[0] == (MAGIC << 16) | c, f"case {c}: no record ({w[0]:#x}): the kernel did not finish it on orrery"
            op, mode, a, d = cases[c]
            recs.append({"op": OPS[op], "mode": "dep" if mode == 0 else "ind", "a": a, "d": d, "cold": w[6],
                         "warm": w[7], "value": w[8]})
        out.append(({"base": base, "risc": RISCS[risc], "iters": iters, "n": n}, recs))
    return out, res.cycles


def records(bundle: Bundle, prog, timing: dict) -> tuple[dict, list[dict], int]:
    """-> (the kernel's header args, one record a case, the program's cycles): the program's first cpidiv kernel."""
    got, cycles = records_all(bundle, prog, timing)
    return got[0][0], got[0][1], cycles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, help="the test's CPIDIV_JSON (cpidiv.json)")
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v (e.g. cpi.div=8)")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    dev = json.loads(args.device.read_text()) if args.device else None
    b = Bundle.load(args.case)
    for prog in b.programs:
        if not any(k["name"] == "cpidiv_bench" for k in prog.d["kernels"]):
            continue
        got, cycles = records_all(b, prog, timing)
        for hdr, recs in got:
            show(hdr, recs, cycles, prog, dev, timing)


def show(hdr: dict, recs: list[dict], cycles: int, prog, dev, timing: dict) -> None:
    if True:
        units = 8 * hdr["iters"]
        drows = None
        if dev is not None and hdr["risc"] in dev["riscs"]:
            assert dev["units"] == units, f"the device ran {dev['units']} units a case, the capture {units}"
            drows = dev["riscs"][hdr["risc"]]["rows"]
        k_add = recs[0]["warm"] / units
        d_add = statistics.median(drows[0]["unit_warm"]) if drows else None
        print(f"{hdr['risc']} (program {prog.id}, {hdr['n']} cases, {units} units a case; the program "
              f"{cycles} cycles); cpi.div {timing.get('cpi.div')}, cpi.mul {timing.get('cpi.mul')}")
        # (two spaces or more between the cells: the calibration suite splits a row there, and a wide value must
        # not run into its neighbour)
        print(f"  {'case':22s}  {'a':>10s} {'d':>10s}  {'orrery':>10s}  {'device':>10s}  {'k/d':>6s}  "
              f"{'op orrery':>9s}  {'op dev':>9s}")
        for c, r in enumerate(recs):
            ku = r["warm"] / units
            name = drows[c]["name"] if drows else f"{r['op']} {r['mode']}"
            line = f"  {name:22s}  {r['a']:#010x} {r['d']:#010x}  {ku:10.3f}"
            if drows:
                du = statistics.median(drows[c]["unit_warm"])
                line += f"  {du:10.3f}  {ku / du:6.2f}"
            else:
                line += " " * 20
            if r["mode"] == "dep":
                line += f"  {ku - k_add + 1:9.2f}"
                if drows:
                    line += f"  {du - d_add + 1:9.2f}"
            print(line)


if __name__ == "__main__":
    main()
