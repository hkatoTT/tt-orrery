"""The Tensix cost probe (calib/device/files/test_llk_cost.py's 25 forms and test_tensix_bench.py's 4 more, kernel
kernels/llk_cost.cpp) on orrery: the captured programs (a mock capture of the device run's binaries, one compute kernel
on one core, B Dest batches of n tiles), each run from a booted chip; a form's cost a tile is the difference of its two
programs (B = 40 and 8) over 32 n tiles, as the device's (the replays' difference: the programs' constants drop out),
next to the device's (the test's JSON: tensix-<time>.json, or llkcost-<time>.json for the 25).

    PYTHONPATH=. python tools/orrery_llkcost.py <case dir with dump/> [--device tensix.json ..] [--only f1,f2]
        [--units] [--forms dest|fmt|mmk|tdest] [--set k=v ..] [--json out.json]

A bundle of test_tensix_pipe.py (kernel tensix_pipe, the Tensix threads handing Dest over, unpack-to-dest then the
SFPU, the pack beside a writer core's NoC writes) is taken by its 16 forms: a form's cycles a tile from its two
programs, next to tensixpipe-<time>.json.

A bundle of test_tensix_seq.py (kernel tensix_seq, the math thread issuing one sequence U times a Dest batch) is taken
the same way: a form's cycles a unit = (its batch's cycles - the empty form's) / U, next to the device's
(tensixseq-<time>.json). Bundles of test_tt_push_bench.py (kernel tt_push_bench) and test_icache_bench.py are taken by
their forms too.

--units: a traced run of each program too; per Tensix unit (MATH, SFPU, UNPACK0 / 1, PACK, ...), the busy cycles a
tile (the two programs' difference) and the opcodes behind them. The device's cycles a tile are host time x 1.35 GHz:
a chip whose AI clock runs lower (power capping) would show more cycles than its Tensix spent.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import launch  # noqa: E402
from orrery.bundle import Bundle  # noqa: E402
from orrery.cache import default_timing  # noqa: E402
from orrery.tensix_names import opcode_name  # noqa: E402
from orrery.trace import UNITS  # noqa: E402

# test_llk_cost.VARIANTS then test_tensix_bench.EXTRA, in the tests' order: name -> (op, tiles, npack)
FORMS = [
    ("copy_bf16", 1, 8, 0), ("copy_bfp8", 1, 8, 0), ("copy_fp32", 1, 4, 0),
    ("pack_bf16", 10, 8, 8), ("pack_bfp8", 10, 8, 8), ("pack_fp32", 10, 4, 4),
    ("copy_pack_bf16", 1, 8, 8), ("copy_pack_bf16_n1", 1, 1, 1),
    ("matmul_bfp8_lofi", 2, 8, 0), ("matmul_bfp8_hifi2", 2, 8, 0), ("matmul_bfp8_hifi4", 2, 8, 0),
    ("matmul_bfp4_lofi", 2, 8, 0), ("matmul_fp32_hifi4", 2, 4, 0),
    ("fpu_mul_hifi4", 3, 8, 0), ("fpu_add", 4, 8, 0),
    ("sfpu_mul", 5, 4, 0), ("sfpu_exp", 6, 4, 0), ("sfpu_recip", 7, 4, 0), ("sfpu_sigmoid", 8, 4, 0),
    ("sfpu_typecast", 9, 4, 0), ("sfpu_mul_add_switch", 11, 4, 0), ("sfpu_mul_add", 12, 4, 0),
    ("transpose_bf16", 13, 8, 0), ("reduce_row_bf16", 14, 8, 0), ("spill_reload_bf16", 16, 8, 8),
    ("copy_fp32_u2d", 1, 4, 0), ("copy_bfp4", 1, 8, 0), ("pack_bfp4", 10, 8, 8), ("copy_pack_fp32", 1, 4, 4),
]

# test_tensix_dest_bench.FORMS (the FPU's Dest accumulation by fidelity, --forms dest), in order
DEST_FORMS = [
    ("fpu_mul_lofi", 3, 8, 0), ("fpu_mul_hifi2", 3, 8, 0), ("fpu_mul_hifi3", 3, 8, 0), ("fpu_mul_hifi4", 3, 8, 0),
    ("fpu_mul_hifi4_fp32", 3, 4, 0), ("fpu_add_hifi4", 4, 8, 0), ("reduce_row_lofi", 14, 8, 0),
    ("reduce_row_hifi2", 14, 8, 0), ("reduce_row_hifi4", 14, 8, 0), ("matmul_bf16_hifi4", 2, 8, 0),
]

# test_tensix_fmt_bench.FORMS (unpack / pack / matmul's SrcB by data format, --forms fmt), in order
_LOW, _ALL = ("bf16", "bfp8", "bfp4"), ("bf16", "bfp8", "bfp4", "fp8")
FMT_FORMS = ([(f"copy_{f}", 1, 8, 0) for f in _LOW] + [(f"copy_{f}_d32", 1, 4, 0) for f in _ALL + ("fp32",)]
             + [(f"pack_{f}", 10, 8, 8) for f in _LOW] + [(f"pack_d32_{f}", 10, 4, 4) for f in _ALL + ("fp32",)]
             + [(f"matmul_{f}_lofi", 2, 8, 0) for f in _LOW] + [(f"matmul_{f}_lofi_d32", 2, 4, 0) for f in _LOW]
             + [("matmul_bfp4_hifi2_d32", 2, 4, 0)] + [(f"copy_pack_{f}", 1, 8, 8) for f in _LOW]
             + [(f"copy_pack_{f}_d32", 1, 4, 4) for f in ("bfp8", "fp8")])
# test_tensix_fmt_bench.py's mmk forms (K tiles accumulated into one Dest tile, --forms mmk)
MMK_FORMS = ([(f"mmk_{fid}_k{k}", 17, k, 0) for fid in ("hifi4", "lofi") for k in (1, 2, 4, 8)]
             + [("mmk_hifi4_k4_d32", 17, 4, 0), ("mmk_hifi2_k4", 17, 4, 0)])
# test_tensix_fmt_bench.py's Dest transposes (--forms tdest; ORRERY_CALIB_LLK_ONLY in this order)
TDEST_FORMS = [("copy_bf16", 1, 8, 0), ("tdest32", 18, 4, 0), ("tdest16f", 19, 8, 0), ("tdest32f", 20, 4, 0)]


# test_tensix_seq.FORMS, in order: name -> (TSQ_OP, instructions a unit)
SEQ_FORMS = [
    ("empty", 0, 0), ("sfpnop", 1, 8), ("sfpmad_dep1", 2, 8), ("sfpmad_ind4", 3, 8), ("sfpmad_dep2", 4, 8),
    ("sfpload", 5, 8), ("sfpstore", 6, 8), ("sfpload_use", 7, 8), ("sfpstore_load_same", 8, 8),
    ("sfpstore_load_other", 9, 8), ("zeroacc", 10, 8), ("zeroacc_stall_sfpload", 11, 12),
    ("setrwc", 13, 8),  # (form 12, SETDVALID + MOVD2B + MOVB2D, is left out: a raw SETDVALID is ISA-unsupported on BH)
]


# test_tt_push_bench.FORMS (a TRISC's pushes and the SFPU's result latencies), in order: name -> (TPB_OP,
# Tensix instructions a unit)
TPB_FORMS = [
    ("empty", 0, 0), ("nop8", 1, 8), ("nop16", 2, 16), ("nop32", 3, 32), ("nop40", 4, 40), ("nop64", 5, 64),
    ("nop48_idle40", 6, 48), ("nop64_idle40", 7, 64), ("loadi40", 8, 40), ("setrwc40", 9, 40), ("exp_push", 10, 40),
    ("exp_replay32", 11, 40), ("mad_chain", 12, 32), ("iadd_chain", 13, 32), ("iadd_ind4", 14, 32),
    ("mov_chain", 15, 32), ("exexp_iadd", 16, 32), ("stoch_cast", 17, 32), ("loadi_same", 18, 32),
    ("loadi_two", 19, 32), ("abs_chain", 20, 32), ("setexp_chain", 21, 32),
    # (the Tensix cost probe's exp element row with its INCRWC kept, what an INCRWC waits for, and the fp32 Dest)
    ("exp_incr", 22, 40), ("exp_replay32_incr", 23, 40), ("store_incr", 24, 40), ("store_nop", 25, 40),
    ("nop39_incr", 26, 40), ("incr40", 27, 40), ("exp_push_f32", 10, 40), ("exp_incr_f32", 22, 40),
    ("exp_replay32_incr_f32", 23, 40), ("store_incr_f32", 24, 40), ("store_nop_f32", 25, 40),
    # (the cost probe's exp_tile as tt-llk emits it, a unit one tile, and what its STALLWAIT and SETRWCs wait for)
    ("tile_exp_f32", 28, 1291), ("tile_exp_nostall_f32", 29, 1290), ("tile_exp_nosetrwc_f32", 30, 1291),
    ("tile_exp_bare_f32", 31, 1290), ("stall_busy_f32", 32, 40), ("setrwc_busy_f32", 33, 40),
    # (tt-llk's exp_tile start, the SETC16 of the Dest target offset)
    ("tile4_llk_f32", 34, 5164), ("tile_setc16_f32", 35, 1292), ("setc16_busy_f32", 36, 41),
    # (the tile index and the switch between tiles)
    ("tile4_t0_f32", 37, 5164), ("tile_llk1_f32", 38, 1291), ("tile_llk2_f32", 39, 1291), ("tile_llk3_f32", 40, 1291),
    ("tile2_llk01_f32", 41, 2582),
]
# (a ring's placement against the instruction fetch's lines) ring_<r>_t<T>: TPB_OP 100 + 16 r + T / 4
TPB_FORMS += [(f"ring_{n}_t{t:02d}", 100 + 16 * r + t // 4, 32 * ti + 1)
              for r, (n, ti) in enumerate((("exp40", 40), ("nop40", 40), ("add40", 0), ("nop14", 14), ("add14", 0)))
              for t in range(0, 64, 4)]


def seq_main(args, b: Bundle, timing: dict, devs: list, kernel: str = "tensix_seq", forms: list = SEQ_FORMS) -> None:
    """The tensix_seq bundle (or tt_push_bench's, the same harness): each form's two programs (batches B lo, B hi; CT
    args units, batches) in capture order."""
    SEQ_FORMS = forms  # noqa: N806 (the forms of this bundle)
    progs = []
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"].startswith(kernel)), None)
        if k is not None:
            progs.append((prog, tuple(k["compile_time_args"][:2])))
    only = {v for v in args.only.split(",") if v}
    if only:  # (a capture of some forms, ORRERY_CALIB_TPB_ONLY / ORRERY_CALIB_SEQ_ONLY: those forms and "empty", in the same order)
        SEQ_FORMS = [f for f in SEQ_FORMS if f[0] in only or f[0] == "empty"]  # noqa: N806
    if len(progs) != 2 * len(SEQ_FORMS):
        print(f"(warning: {len(progs)} programs for {len(SEQ_FORMS)} forms: pairing in order)")
    rows, base = [], None
    print(f"{args.case}: {kernel}, {len(progs) // 2} forms; a batch = (cycles(B hi) - cycles(B lo)) / (B hi - B lo)")
    hdr = f"{'form':22s} {'U':>4s} {'batch':>8s} {'unit':>7s} {'/instr':>7s}"
    for name, _ in devs:
        hdr += f" {name[:9] + ' unit':>14s} {'/instr':>7s} {'k/d':>5s}"
    print(hdr)
    for i, (name, _op, ninst) in enumerate(SEQ_FORMS):
        if 2 * i + 1 >= len(progs):
            break
        (p0, a0), (p1, a1) = progs[2 * i], progs[2 * i + 1]
        units, b0, b1 = a0[0], a0[1], a1[1]
        r0 = launch.run_program(b, p0, timing, trace=args.units)
        r1 = launch.run_program(b, p1, timing, trace=args.units)
        batch = (r1.cycles - r0.cycles) / (b1 - b0)
        if name == "empty":
            base = batch
        unit = (batch - (base or 0.0)) / units
        row = {"form": name, "units": units, "cycles_a_batch": batch, "cycles_a_unit": unit, "instructions": ninst}
        line = f"{name:22s} {units:4d} {batch:8.1f} {unit:7.2f} {unit / ninst if ninst else 0:7.3f}"
        for dname, drows in devs:
            dr = drows.get(name)
            if dr is None or ninst == 0:
                line += f" {(dr or {}).get('cycles_a_batch', float('nan')):14.1f}" if dr else f" {'-':>14s}"
                continue
            du = dr["cycles_a_unit"]
            row[dname] = du
            line += f" {du:14.2f} {du / ninst:7.3f} {unit / du if du > 0 else float('nan'):5.2f}"
        print(line)
        if args.units:
            (u0, _), (u1, _) = units_busy(r0), units_busy(r1)
            den = (b1 - b0) * units
            ub = {u: (u1[u] - u0[u]) / den for u in UNITS if u1[u] - u0[u]}
            row["units_busy"] = ub
            print("    busy a unit: " + ", ".join(f"{u} {v:.1f}" for u, v in sorted(ub.items(), key=lambda x: -x[1])))
        rows.append(row)
    if args.json:
        args.json.write_text(json.dumps({"timing": {k: timing[k] for k in sorted(timing)}, "rows": rows}, indent=1))


# test_tensix_pipe.FORMS, in order: name -> tiles a batch (pairs for the fp32 forms)
PIPE_FORMS = [(f"cp_half_n{n}", n) for n in (1, 2, 4, 8)] + [(f"cp_full_n{n}", n) for n in (1, 2, 4, 8)] + [
    ("u2d_pack_p2", 2), ("u2d_add_pack_p2", 2), ("src_add_pack_p2", 2), ("pack_alone", 8), ("pack_w8k_self", 8),
    ("pack_w8k_other", 8), ("pack_w16k_self", 8), ("pack_w16k_other", 8),
    ("guh_t4", 2), ("guh_t8", 2), ("guh_t8_sum", 2)]  # (the experts op's h stage, an item a tile)


def pipe_main(args, b: Bundle, timing: dict, devs: list) -> None:
    """The tensix_pipe bundle: each form's two programs (batches B lo, B hi; the compute kernel's CT args
    tiles, batches) in capture order; a writer kernel too in the pack forms."""
    progs = []
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"] == "tensix_pipe" or
                  (k["name"].startswith("tensix_pipe") and not k["name"].startswith("tensix_pipe_writer"))), None)
        if k is not None:
            progs.append((prog, tuple(k["compile_time_args"][:2])))
    only = {v for v in args.only.split(",") if v}
    if len(progs) != 2 * len(PIPE_FORMS):
        print(f"(warning: {len(progs)} programs for {len(PIPE_FORMS)} forms: pairing in order)")
    print(f"{args.case}: tensix_pipe, {len(progs) // 2} forms; cycles a tile = (cycles(B hi) - cycles(B lo)) / "
          f"((B hi - B lo) n)")
    hdr = f"{'form':22s} {'B':>7s} {'orrery c':>9s} {'orrery/tile':>9s}"
    for name, _ in devs:
        hdr += f" {name[:9]:>9s} {'k/d':>5s}"
    print(hdr)
    rows = []
    for i, (name, tiles) in enumerate(PIPE_FORMS):
        if 2 * i + 1 >= len(progs):
            break
        if only and name not in only:
            continue
        (p0, a0), (p1, a1) = progs[2 * i], progs[2 * i + 1]
        assert a0[0] == tiles and a1[0] == tiles and a0[1] < a1[1], f"{name}: programs {a0} {a1}"
        r0 = launch.run_program(b, p0, timing, trace=args.units)
        r1 = launch.run_program(b, p1, timing, trace=args.units)
        per = (r1.cycles - r0.cycles) / ((a1[1] - a0[1]) * tiles)
        row = {"form": name, "batches": [a0[1], a1[1]], "tiles": tiles, "cycles": [r0.cycles, r1.cycles], "orrery": per}
        line = f"{name:22s} {a0[1]:>3d}/{a1[1]:<3d} {r1.cycles:9d} {per:9.1f}"
        for dname, drows in devs:
            dr = drows.get(name)
            if dr is None:
                line += f" {'-':>9s} {'':>5s}"
                continue
            dc = dr["cycles_a_tile"]
            row[dname] = dc
            line += f" {dc:9.1f} {per / dc if dc > 0 else float('nan'):5.2f}"
        print(line)
        if args.units:
            (u0, o0), (u1, o1) = units_busy(r0), units_busy(r1)
            den = (a1[1] - a0[1]) * tiles
            ub = {u: (u1[u] - u0[u]) / den for u in UNITS if u1[u] - u0[u]}
            row["units"] = ub
            print("    busy a tile: " + ", ".join(f"{u} {v:.1f}" for u, v in sorted(ub.items(), key=lambda x: -x[1])))
            od = {k: (o1[k] - o0[k]) / den for k in o1 if o1[k] - o0[k]}
            top = sorted(od.items(), key=lambda x: -x[1])[:10]
            print("    ops a tile: " + ", ".join(f"{op} {v:.2f}" for (_u, op), v in top))
        rows.append(row)
    if args.json:
        args.json.write_text(json.dumps({"timing": {k: timing[k] for k in sorted(timing)}, "rows": rows}, indent=1))


def icache_main(args, b: Bundle, timing: dict, devs: list) -> None:
    """The icache_bench bundle: per (RISC, N) two programs (passes P lo, P hi); a warm pass's cycles."""
    groups = collections.defaultdict(list)
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"].startswith("icache_bench")), None)
        if k is None:
            continue
        ct = k["compile_time_args"]
        if k["name"].startswith("icache_bench_dm"):
            risc = "brisc" if k["binaries"][0].get("processor_index") == 0 else "ncrisc"
        else:
            risc = f"trisc{ct[2]}"
        groups[(risc, ct[0])].append((ct[1], prog))
    drow = {}
    for p in args.device:
        for r in json.loads(p.read_text())["rows"]:
            if "risc" in r:
                drow[(r["risc"], r["instructions"])] = r
    print(f"{args.case}: icache_bench, {len(groups)} cases; a pass = (cycles(P hi) - cycles(P lo)) / (P hi - P lo)")
    print(f"{'risc':7s} {'bytes':>6s} {'orrery pass':>10s} {'/instr':>7s} {'device':>9s} {'/instr':>7s} {'k/d':>5s}")
    rows = []
    for (risc, n), ps in sorted(groups.items()):
        ps.sort(key=lambda x: x[0])
        (p0, a), (p1, c) = ps[0], ps[-1]
        r0, r1 = launch.run_program(b, a, timing), launch.run_program(b, c, timing)
        per = (r1.cycles - r0.cycles) / (p1 - p0)
        d = drow.get((risc, n))
        line = f"{risc:7s} {4 * n:6d} {per:10.1f} {per / n:7.3f}"
        if d:
            line += f" {d['cycles_a_pass']:9.1f} {d['cycles_a_pass'] / n:7.3f} {per / d['cycles_a_pass']:5.2f}"
        print(line)
        rows.append({"risc": risc, "bytes": 4 * n, "orrery_pass": per, "device_pass": d and d["cycles_a_pass"]})
    if args.json:
        args.json.write_text(json.dumps({"timing": {k: timing[k] for k in sorted(timing)}, "rows": rows}, indent=1))


def llk_programs(b: Bundle) -> list:
    """The bundle's llk_cost programs in capture order, each with its CT args (tiles, batches, npack)."""
    out = []
    for prog in sorted(b.programs, key=lambda p: p.d["program_id"]):
        k = next((k for k in prog.d["kernels"] if k["name"].startswith("llk_cost")), None)
        if k is not None:
            out.append((prog, tuple(k["compile_time_args"][:3])))
    return out


def pair_forms(progs: list, forms: list | None = None) -> list[tuple[str, int, object, object]]:
    """-> (form, tiles, program at the lower B, at the higher B): the capture's programs in the tests' order (each form's
    two batch counts in turn), checked against each form's CT args."""
    out, i = [], 0
    for name, _op, tiles, npack in (forms or FORMS):
        if i + 1 >= len(progs):
            break
        (p0, a0), (p1, a1) = progs[i], progs[i + 1]
        if (a0[0], a0[2]) != (tiles, npack) or (a1[0], a1[2]) != (tiles, npack) or a0[1] >= a1[1]:
            # a form the capture does not have (ORRERY_CALIB_LLK_ONLY): skip it, the programs stay for the next
            continue
        out.append((name, tiles, p0, p1))
        i += 2
    if i != len(progs):
        print(f"(warning: {len(progs) - i} programs not matched to a form)")
    return out


def units_busy(res) -> tuple[dict, dict]:
    """A traced run's Tensix unit busy cycles (summed over the run) and instruction counts per (unit, opcode)."""
    busy, ops = collections.Counter(), collections.Counter()
    for t0, t1, _tile, kind, track, n, a, _b in res.run.trace_events():
        if kind == 2:
            busy[UNITS[track]] += t1 - t0
            ops[(UNITS[track], opcode_name(a))] += n
    return busy, ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--device", type=Path, nargs="*", default=[], help="tensix-*.json / llkcost-*.json (the tests' JSON)")
    ap.add_argument("--only", default="", help="comma-separated forms")
    ap.add_argument("--units", action="store_true", help="per Tensix unit busy cycles a tile (traced runs)")
    ap.add_argument("--forms", default="", help="dest / fmt / mmk / tdest: the capture is test_tensix_dest_bench.py's (DEST_FORMS) / "
                    "test_tensix_fmt_bench.py's (FMT_FORMS)")
    ap.add_argument("--set", nargs="*", default=[], help="timing overrides k=v")
    ap.add_argument("--json", type=Path, help="write the rows here")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        key, v = kv.split("=")
        timing[key] = int(v)
    devs = []
    for p in args.device:
        d = json.loads(p.read_text())
        devs.append((p.name.split("-")[0], {r["form"]: r for r in d["rows"] if "form" in r}))
    only = {v for v in args.only.split(",") if v}
    b = Bundle.load(args.case)
    if any(k["name"].startswith("tensix_seq") for p in b.programs for k in p.d["kernels"]):
        seq_main(args, b, timing, devs)
        return
    if any(k["name"].startswith("tt_push_bench") for p in b.programs for k in p.d["kernels"]):
        seq_main(args, b, timing, devs, "tt_push_bench", TPB_FORMS)
        return
    if any(k["name"].startswith("icache_bench") for p in b.programs for k in p.d["kernels"]):
        icache_main(args, b, timing, devs)
        return
    if any(k["name"].startswith("tensix_pipe") for p in b.programs for k in p.d["kernels"]):
        pipe_main(args, b, timing, devs)
        return
    pairs = pair_forms(llk_programs(b), {"dest": DEST_FORMS, "fmt": FMT_FORMS, "mmk": MMK_FORMS, "tdest": TDEST_FORMS}.get(args.forms))
    hdr = f"{'form':22s} {'B':>7s} {'orrery c':>9s} {'orrery/tile':>9s}"
    for name, _ in devs:
        hdr += f" {name[:9]:>9s} {'k/d':>5s}"
    print(f"{args.case}: {len(pairs)} forms; cycles a tile = (cycles(B hi) - cycles(B lo)) / ((B hi - B lo) n)")
    print(hdr)
    rows = []
    for name, tiles, p0, p1 in pairs:
        if only and name not in only:
            continue
        b0 = p0.d["kernels"][0]["compile_time_args"][1]
        b1 = p1.d["kernels"][0]["compile_time_args"][1]
        r0 = launch.run_program(b, p0, timing, trace=args.units)
        r1 = launch.run_program(b, p1, timing, trace=args.units)
        per = (r1.cycles - r0.cycles) / ((b1 - b0) * tiles)
        row = {"form": name, "batches": [b0, b1], "tiles": tiles, "cycles": [r0.cycles, r1.cycles], "orrery": per}
        line = f"{name:22s} {b0:>3d}/{b1:<3d} {r1.cycles:9d} {per:9.1f}"
        for dname, drows in devs:
            dr = drows.get(name)
            if dr is None:
                line += f" {'-':>9s} {'':>5s}"
                continue
            dc = dr["cycles_a_tile"]
            row[dname] = dc
            line += f" {dc:9.1f} {per / dc if dc > 0 else float('nan'):5.2f}"
        print(line)
        if args.units:
            (u0, o0), (u1, o1) = units_busy(r0), units_busy(r1)
            den = (b1 - b0) * tiles
            ub = {u: (u1[u] - u0[u]) / den for u in UNITS if u1[u] - u0[u]}
            row["units"] = ub
            print("    busy a tile: " + ", ".join(f"{u} {v:.1f}" for u, v in sorted(ub.items(), key=lambda x: -x[1])))
            od = {k: (o1[k] - o0[k]) / den for k in o1 if o1[k] - o0[k]}
            row["ops"] = {f"{u}:{op}": v for (u, op), v in od.items()}
            top = sorted(od.items(), key=lambda x: -x[1])[:10]
            print("    ops a tile: " + ", ".join(f"{op} {v:.2f}" for (_u, op), v in top))
        rows.append(row)
    if args.json:
        args.json.write_text(json.dumps({"timing": {k: timing[k] for k in sorted(timing)}, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
