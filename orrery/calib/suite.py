"""The calibration benches: what each measures, the timing values it sets, its jobs and its comparator.

A bench that has a comparator here (`script`) can be evaluated: the comparator runs the bench's device-free capture on
orrery under a timing set and prints orrery's value next to the device's for every case; `parse` turns that print into
rows (case, orrery, device). The bench's error is the mean |log(orrery / device)| over its rows.

Where a machine's captures and device answers are is data (calib/data/<machine>.json, e.g. calib/data/bh-galaxy.json,
`Data`): the registry names the
inputs a comparator needs (`inputs`), the data file gives their paths.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[2]


@dataclass
class Row:
    case: str
    orrery: float
    dev: float

    @property
    def err(self) -> float:
        return abs(math.log(self.orrery / self.dev))


# ---------------------------------------------------------------------------------------------------------------------
# parsers of the comparators' prints


def _float(s: str) -> float | None:
    try:
        if s.lower().startswith("0x"):
            return None
        return float(s)
    except ValueError:
        return None


def parse_cells(orrery_i: int, dev_i: int) -> Callable[[str], list[Row]]:
    """Rows indented under a section line (a line at column 0: "brisc (program ..)", "brisc:  case .."), cells split
    by two or more spaces: the first cell names the case, the numeric cells after it hold orrery's value at orrery_i and
    the device's at dev_i (rows with fewer numeric cells have no device value and are skipped)."""

    def parse(text: str) -> list[Row]:
        rows, sec = [], ""
        for line in text.splitlines():
            if not line.strip():
                continue
            if not line[0].isspace():
                sec = line.split()[0].rstrip(":")
                continue
            cells = re.split(r"\s{2,}", line.strip())
            nums = [v for v in (_float(c) for c in cells[1:]) if v is not None]
            if len(nums) <= max(orrery_i, dev_i) or nums[orrery_i] <= 0 or nums[dev_i] <= 0:
                continue
            rows.append(Row(f"{sec} {cells[0]}".strip(), nums[orrery_i], nums[dev_i]))
        return rows

    return parse


def parse_llk(text: str) -> list[Row]:
    """orrery_llkcost.py: "form B orrery-c orrery/tile device k/d" (tensix / tensixpipe / guh), or with "/instr" in the
    header (tensixseq): "form U batch unit /instr device-unit device-/instr k/d"."""
    rows, seq = [], False
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "form":
            seq = "/instr" in line
            continue
        if seq and len(t) >= 8:
            k, d = _float(t[3]), _float(t[5])
        elif not seq and len(t) >= 6 and "/" in t[1]:
            k, d = _float(t[3]), _float(t[4])
        else:
            continue
        if k and d and k > 0 and d > 0:
            rows.append(Row(t[0], k, d))
    return rows


def parse_xchg(text: str) -> list[Row]:
    """orrery_xchg.py: "  kind size x T   orrery-item writes wait | device-item writes wait | k/d" under "arm (program ..)"."""
    rows, sec = [], ""
    for line in text.splitlines():
        if line and not line[0].isspace():
            sec = line.split()[0]
            continue
        parts = line.split("|")
        if len(parts) < 3:
            continue
        left = re.split(r"\s{2,}", parts[0].strip())
        nums = [v for v in (_float(c) for c in left) if v is not None]
        dev = [v for v in (_float(c) for c in parts[1].split()) if v is not None]
        if nums and dev and nums[0] > 0 and dev[0] > 0:
            name = " ".join(c for c in left if _float(c) is None)
            rows.append(Row(f"{sec} {name}", nums[0], dev[0]))
    return rows


_NOCHOPS = re.compile(r"^\s+(.+?)\s+dests\s+(\d+)\s+orrery\s+([\d.]+)\s+device\s+([\d.]+)")


def parse_nochops(text: str) -> list[Row]:
    rows, sec = [], ""
    for line in text.splitlines():
        if line and not line[0].isspace():
            sec = line.split()[0]
            continue
        m = _NOCHOPS.match(line)
        if m:
            rows.append(Row(f"{sec} {m.group(1)} d{m.group(2)}", float(m.group(3)), float(m.group(4))))
    return rows


_STREAM = re.compile(r"^(\w+)\s+(\S+)\s+(.+?)\s+device\s+([\d.]+) \(slowest\s+([\d.]+)\)\s+orrery\s+([\d.]+) "
                     r"\(slowest\s+([\d.]+)\)")


def parse_nocstream(text: str) -> list[Row]:
    """orrery_nocstream.py: the median core's time; for many-core sets also the slowest core's."""
    rows = []
    for line in text.splitlines():
        m = _STREAM.match(line)
        if not m:
            continue
        risc, s, name = m.group(1), m.group(2), m.group(3).strip()
        d, dx, k, kx = (float(m.group(i)) for i in (4, 5, 6, 7))
        if d > 0 and k > 0:
            rows.append(Row(f"{risc} {s} {name}", k, d))
        if s != "one" and dx > 0 and kx > 0:
            rows.append(Row(f"{risc} {s} {name} slowest", kx, dx))
    return rows


def parse_rowblocks(text: str) -> list[Row]:
    """orrery_gsplit.py / orrery_reqsize.py: per arm "<arm> v.. | slowest" then "dev v.. | slowest"."""
    rows, last = [], None
    for line in text.splitlines():
        t = line.split()
        if not t or "|" not in line:
            continue
        left, right = line.split("|", 1)
        lt = left.split()
        vals = [_float(x) for x in lt[1:]] + [_float(right.split()[0]) if right.split() else None]
        if lt[0] == "dev" and last is not None:
            arm, kv = last
            for i, (k, d) in enumerate(zip(kv, vals)):
                if k and d and k > 0 and d > 0:
                    rows.append(Row(f"{arm} {'slowest' if i == len(kv) - 1 else f'row {i}'}", k, d))
            last = None
        elif lt[0] not in ("err", "dev") and all(v is not None for v in vals):
            last = (lt[0], vals)
    return rows


def parse_chan(text: str) -> list[Row]:
    """orrery_chan.py both: "== orrery" then "== device", per arm the op (slowest core) and the G / D rows' medians."""
    side, arm, tab = None, None, {"orrery": {}, "device": {}}
    for line in text.splitlines():
        if line.startswith("== orrery"):
            side = "orrery"
        elif line.startswith("== device"):
            side = "device"
        elif side and line.strip().startswith("arm "):
            t = line.split()
            arm = t[1]
            tab[side][(arm, "op")] = float(t[t.index("core)") + 1])
        elif side and arm and re.match(r"^\s+[GD] rows", line):
            kind = line.split()[0]
            for y, v in re.findall(r"y(\d+):\s*([\d.]+)", line):
                tab[side][(arm, f"{kind} y{y}")] = float(v)
    return [Row(f"{a} {k}", v, tab["device"][(a, k)]) for (a, k), v in tab["orrery"].items()
            if (a, k) in tab["device"] and v > 0 and tab["device"][(a, k)] > 0]


def parse_dramrw(text: str) -> list[Row]:
    """orrery_dramrw.py / orrery_dramwq.py: "<arm> G rows i:k/d .. | W k/d us, ack k/d cycles"."""
    rows = []
    for line in text.splitlines():
        if "(orrery/device)" not in line:
            continue
        arm = line.split()[0]
        for i, k, d in re.findall(r"(\d+):([\d.]+)/([\d.]+)", line.split("|")[0]):
            rows.append(Row(f"{arm} G row {i}", float(k), float(d)))
        m = re.search(r"W ([\d.]+)/([\d.]+)", line)
        if m:
            rows.append(Row(f"{arm} W", float(m.group(1)), float(m.group(2))))
    return [r for r in rows if r.orrery > 0 and r.dev > 0]


_DWALL = re.compile(r"^(\S+ k\d+ (?:\S+ \d+ x \d+|row \d+)): orrery ([\d.]+) / device ([\d.]+)")


def parse_dramwall(text: str) -> list[Row]:
    """orrery_dramwall.py (--rows): "<arm> k<i> <w|r><noc> <bytes> x <count>: orrery <GB/s> / device <GB/s>" and
    "<arm> k<i> row <y>: orrery <us> / device <us>"."""
    return [Row(m.group(1), float(m.group(2)), float(m.group(3))) for m in map(_DWALL.match, text.splitlines())
            if m and float(m.group(2)) > 0 and float(m.group(3)) > 0]


_DSTRIDE = re.compile(r"^(\S+)\s+orrery\s+([\d.]+) span\s+([\d.]+) .*\| device\s+([\d.]+) span\s+([\d.]+)")


def parse_dramstride(text: str) -> list[Row]:
    """orrery_dramstride3.py / orrery_dramstride4.py: per arm a request's median and the span a request, orrery and device."""
    rows = []
    for m in map(_DSTRIDE.match, text.splitlines()):
        if m:
            rows.append(Row(f"{m.group(1)} median", float(m.group(2)), float(m.group(4))))
            rows.append(Row(f"{m.group(1)} span", float(m.group(3)), float(m.group(5))))
    return [r for r in rows if r.orrery > 0 and r.dev > 0]


_LSU = re.compile(r"^(\w+) op (\d+) n (\d+): orrery\s+(\d+).*\| device\s+(\d+)")


def parse_lsu(text: str) -> list[Row]:
    return [Row(f"{m.group(1)} op {m.group(2)} n {m.group(3)}", float(m.group(4)), float(m.group(5)))
            for m in map(_LSU.match, text.splitlines()) if m and float(m.group(4)) > 0 and float(m.group(5)) > 0]


_FABAR = re.compile(r"^(\S+) period: orrery ([\d.]+) / device ([\d.]+) us")


_DRAMREAD = re.compile(r"^(\S+)\s*: span orrery\s+([\d.]+) / device\s+([\d.]+) us .*block wait orrery\s+([\d.]+) / device\s+"
                       r"([\d.]+) cycles .*flush a block orrery ([\d.]+) / device ([\d.]+)")


def parse_dramread(text: str) -> list[Row]:
    """orrery_dramread.py: per arm "<arm>: span orrery <us> / device <us> us (r), block wait orrery <c> / device <c> cycles (r),
    writes' flush a block orrery <c> / device <c>": rows <arm> span, <arm> wait and, for the write arms, <arm> flush"""
    rows = []
    for m in map(_DRAMREAD.match, text.splitlines()):
        if not m:
            continue
        a = m.group(1)
        rows.append(Row(f"{a} span", float(m.group(2)), float(m.group(3))))
        rows.append(Row(f"{a} wait", float(m.group(4)), float(m.group(5))))
        if float(m.group(7)) > 0:
            rows.append(Row(f"{a} flush", float(m.group(6)), float(m.group(7))))
    return rows


_DLOC_ARM = re.compile(r"^== (\S+) \(")
_DLOC_CELL = re.compile(r"(px|y)(\d+): ([\d.]+)/([\d.]+) ")


_DMFORM = re.compile(r"^(\S+)\s+span\s+[\d.]+ / ")
_DMFORM_CELL = re.compile(r"(last|near|far)\s+([\d.]+) /\s+([\d.]+)")


def parse_dmform(text: str) -> list[Row]:
    """orrery_dmform.py --device: per arm "<arm> span <k> / <d> (r)  last <k> / <d>  spread ..  near <k> / <d>  far <k> /
    <d> .." (us): rows "<arm> last" (its banks' last reader's end), "<arm> near" / "<arm> far" (the mean end of a bank's
    4 earliest / 4 latest readers on the device)"""
    rows = []
    for line in text.splitlines():
        m = _DMFORM.match(line)
        if not m:
            continue
        for c in _DMFORM_CELL.finditer(line):
            rows.append(Row(f"{m.group(1)} {c.group(1)}", float(c.group(2)), float(c.group(3))))
    return rows


def parse_dramloc(text: str) -> list[Row]:
    """orrery_dramloc.py: per arm ("== <arm> (..)") its means per physical column and per row ("px<x>: <device>/<orrery>
    <ratio> | .." and "y<y>: .."): rows "<arm> px<x>" and "<arm> y<y>" (the location's shape and the arm's level)"""
    rows, arm = [], ""
    for line in text.splitlines():
        m = _DLOC_ARM.match(line)
        if m:
            arm = m.group(1)
            continue
        if arm and line.startswith("  "):
            for k, v, d, q in _DLOC_CELL.findall(line):
                if float(d) > 0 and float(q) > 0:
                    rows.append(Row(f"{arm} {k}{v}", float(q), float(d)))
    return rows


_KRC = re.compile(r"KRC (\S+) (\S+)\s*: a read written columns ([\d.]+) \(p90 [\d.]+\), other columns ([\d.]+) "
                  r"\(p90 [\d.]+\); device ([\d.]+) / ([\d.]+)")


def parse_drisc(text: str) -> list[Row]:
    """orrery_drisc_contention.py: "KDRC <layout> <arm> : .. <orrery> (us or cycles) ..; device <device>, .." (R / C1: the
    readers' slowest core, D / C2: a DRISC window); rows without windows (nan) are left out. The rc layouts
    (--dst-cols) also give "KRC <layout> <arm> : a read written columns <k> (..), other columns <k> (..); device <d> /
    <d>": a read's cycles on the written columns and on the others, two rows."""
    rows = []
    for line in text.splitlines():
        m = _KRC.match(line)
        if m:
            for side, k, d in (("written", m.group(3), m.group(5)), ("other", m.group(4), m.group(6))):
                if float(k) > 0 and float(d) > 0:
                    rows.append(Row(f"{m.group(1)} {m.group(2)} read {side}", float(k), float(d)))
            continue
        m = re.match(r"KDRC (\S+) (\S+)\s*: [^\d]*([\d.]+|nan) .*; device ([\d.]+)", line)
        if not m or m.group(3) == "nan":
            continue
        k, d = float(m.group(3)), float(m.group(4))
        if k > 0 and d > 0:
            rows.append(Row(f"{m.group(1)} {m.group(2)}", k, d))
    return rows


def parse_fabar(text: str) -> list[Row]:
    """orrery_fabar.py: per case "<case> period: orrery <us> / device <us> us" (a round's length; its send / wait lines
    are not rows)"""
    return [Row(m.group(1), float(m.group(2)), float(m.group(3))) for m in map(_FABAR.match, text.splitlines())
            if m and float(m.group(2)) > 0 and float(m.group(3)) > 0]


# ---------------------------------------------------------------------------------------------------------------------
# the benches


@dataclass
class Bench:
    name: str
    jobs: str           # how its device answers and captures were taken (informational)
    what: str           # what it measures
    sets: list[str]     # timing values it sets or checks
    code: str           # where the device side's test and kernel are
    minutes: float      # device minutes a job (watcher arm + timed arm, the mesh opened twice)
    script: str = ""    # its comparator (tools/), "" none
    argv: list[str] = field(default_factory=list)  # the comparator's arguments, {cap} / {dev} / {dev2} from the data
    parse: Callable[[str], list[Row]] | None = None
    inputs: tuple[str, ...] = ("cap", "dev")
    state: str = ""     # "core" (a core bench: sets one of the core values a new machine fits first), "check" (agrees
                        # with / checks a value), "post" (a value fitted after the core values), "op", "info"
    note: str = ""

    @property
    def evaluable(self) -> bool:
        return bool(self.script and self.parse)


D = "in calib/device/files"
C = "in calib/device/files (the {} bench)"

BENCHES: list[Bench] = [
    # RISC-V
    Bench("cpidiv", "device runs + captures",
          "RISC-V instruction costs: division (by the dividend's bit count), mul, dependent and independent loads from "
          "L1 / local RAM, stores, a load right after a store, writes of 16 bits or less (BRISC / NCRISC, 1 core)",
          ["rv_div (rv_div_fast / base / per4 / max)", "rv_lsu", "rv_load_inflight", "rv_store_load_word",
           "rv_store_load_wait", "cpi.mul (check)"],
          C.format("cpidiv") + ": test_cpidiv_bench.py, kernels/cpidiv_bench.cpp", 5,
          "orrery_cpidiv.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="core"),
    Bench("cpidiv-stores", "the cpidiv bench's store cases: device runs + captures",
          "cpidiv's store sets: store groups and their timeout, walking over 0 / 1 tiles (the form of dn_ctrl's "
          "rec_onehot8; one set runs the op's real code)",
          ["rv_store_drain_load", "rv_store_group_timeout", "rv_store_timeout_mode (after the core values)"],
          "a newer test_cpidiv_bench.py (the same interface)", 5,
          "orrery_cpidiv.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="the target of values fitted after the core values (rv_store_group_timeout etc.); not used to reproduce "
               "the core values"),
    Bench("rvlsq", "cpidiv with CPIDIV_SET=lsq (CPIDIV_ITERS 32 / 96, CPIDIV_BOTH), and with CPIDIV_PARTNER",
          "store sequences and row copies: nops after L8 S8, partly filled 16 B groups, 8 groups, stores first, 16 "
          "loads, 16 stores. BRISC and NCRISC at once in one program (brisc+ / ncrisc+: the two RISCs' L1 loads / stores "
          "overlap; the device takes 1.3-1.8x the time alone)",
          ["rv_store_drain_load (2 is a research switch)", "rv_l1_port (BRISC and NCRISC contend for the L1 port, "
           "default off)", "(CPIDIV_PARTNER: another RISC's polls and NoC reads / writes on the same core have no "
           "effect on the device)"],
          "calib/device/files: test_cpidiv_bench.py, kernels/cpidiv_bench.cpp", 4,
          "orrery_cpidiv.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="the forms where two RISCs use L1 at once (brisc+ / ncrisc+) are far off without the L1 port contention "
               "(rv_l1_port, default off). brisc~K are the rows with a partner RISC (CPIDIV_PARTNER; on the device "
               "nearly the same as alone)"),
    Bench("rvloop", "cpidiv with CPIDIV_SET=prwd (CPIDIV_ITERS 32 / 96), rq, rq3, rq4, rq5 and wq",
          "decode_prepare's expand loop (PR-S-WD) with the captured binary's instructions as they are (63 "
          "instructions: 8 loads, 2 local-RAM loads, a mul, 16 stores), at 4 loop start offsets, with the local-RAM "
          "loads from L1 / removed, the mul as slli. K independent addi after a load (K 0-12, L1 / local RAM, 2 "
          "loads): how far the core runs ahead before a load returns",
          ["rv_retire_queue (the length of the in-order retire queue)"],
          "calib/device/files: test_cpidiv_bench.py, kernels/cpidiv_bench.cpp", 4,
          "orrery_cpidiv.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="the device's expand loop takes 83.6 cycles an iteration (64 without a retire queue). The loop start "
               "offset moves it +-0.3 %, a local-RAM load adds 1.25 an iteration, the mul only 0.2: neither "
               "instruction fetch nor local RAM explains it; rv_retire_queue 4 gives 84. rq3: reading a load's value "
               "does not free the port (17.0 at positions 1-7); the cost dn_ctrl's pick adds is the sum of the "
               "load-after-store and load costs. rq4: the captured step's expand loop (.L39) takes 632 / 8 iterations "
               "on the device (625 with a load-retire port); whether the addresses are consecutive or in the same "
               "word does not matter. rq5: the row copy outside the reader's loop (16 loads + 16 stores) takes 76.9 an "
               "iteration on the device (70.4 modelled; with the loads as addi 60.0 / 58.7); the NoC issue of the h "
               "copy agrees at 97.6 an item. wq: the make_wq loop of the mHC write's reader (5 loads, 3 stores an "
               "iteration) takes 322 an outer iteration on the device (292 modelled); with the loads as addi both "
               "give 206.9, with the stores as nops the device gives 284: writes of groups that do not fill 4 words "
               "make the loads wait"),
    Bench("brbench", "device run + capture",
          "branch prediction: forward / backward branches, patterns, inner loops, the number of taken branches (the "
          "table size), jal (5 RISCs)",
          ["rv_bp 3", "rv_bp_miss", "rv_bp_entries", "cpi.branch_taken", "cpi.jump"],
          D + ": test_brbench.py, kernels/brbench_{dm,cmp}.cpp, brbench_cases.h", 5,
          "orrery_brbench.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="core"),
    Bench("icache", "brbench's instruction cache sets: device runs + captures",
          "instruction cache: straight-line code blocks (64-4,096 instructions) run in a loop, cold / warm iterations "
          "(5 RISCs)",
          ["rv_icache", "rv_ic_bytes_*", "rv_ic_ways", "rv_ic_miss", "rv_ic_line_bytes"],
          D + ": test_brbench.py", 5,
          "orrery_brbench.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="core",
          note="replaces an earlier icache bench (icache-*.json), which has no orrery comparator"),
    Bench("lsu", "device runs + capture",
          "L1 loads and the routing top-k on each RISC (checks the rv_lsu values and branch misses)",
          ["the rv_lsu values (check)", "rv_bp_miss (check)"], D + ": test_lsu_bench.py, kernels/lsu_*", 4,
          "orrery_lsu.py", ["{cap}", "--device", "{dev}"], parse_lsu, state="check"),
    Bench("mbox", "device run + capture", "the Tensix mailbox depth (how many words a writer can write without waiting)",
          ["mailbox_depth (5 on the device; the core values keep the default 1)"], D + ": test_mbox_bench.py", 4,
          state="info", note="the comparator orrery_mbox.py prints a table only (not rows)"),
    # Tensix
    Bench("tensix", "device run + captures", "the cost of one tile of a Tensix op, 29 forms (copy, pack, fpu, SFPU, "
          "matmul, transpose, reduce, unpack-to-dest, spill / reload)", ["tt_cost.UNPACR / PACR / ELW* / MOV*",
          "tt_unpack_dest_bytes_per_cycle", "tt_pack_dest_bytes_per_cycle"],
          C.format("tensix") + ": test_tensix_bench.py, test_llk_cost.py", 6,
          "orrery_llkcost.py", ["{cap}", "--device", "{dev}"], parse_llk, state="core"),
    Bench("tensixseq", "device run + captures", "Tensix instruction sequences, 13 forms (SFPU multiply-add chains, "
          "load / store, ZEROACC + STALLWAIT, SETRWC)", ["tt_sfpu_mad_latency", "tt_done_math", "tt_cost.SFP* (check)"],
          C.format("tensixseq") + ": test_tensix_seq.py", 5,
          "orrery_llkcost.py", ["{cap}", "--device", "{dev}"], parse_llk, state="core"),
    Bench("tensixpipe", "device run + capture", "how the 3 Tensix threads hand off, 16 forms (Dest hand-off between "
          "copy and pack, unpack-to-dest pairs, NoC writes during a pack)", ["tt_pack_dest_bytes_per_cycle",
          "tt_done_math", "noc_write_cmd_early (the writer's form)"], C.format("pipe") + ": test_tensix_pipe.py", 5,
          "orrery_llkcost.py", ["{cap}", "--device", "{dev}"], parse_llk, state="core"),
    Bench("guh", "device run + capture", "the MoE experts op's GU-H stage (adding partial sums + SwiGLU) on one core",
          ["the Tensix costs (check)"], C.format("pipe") + ": test_tensix_pipe.py, op 4", 6,
          "orrery_llkcost.py", ["{cap}", "--device", "{dev}"], parse_llk, state="core"),
    Bench("tensixdest", "device run + capture", "FPU accumulation in Dest: LoFi-HiFi4 multiplies, fp32 multiplies, "
          "HiFi4 adds, LoFi / HiFi2 / HiFi4 row reduces, a bf16 matmul (10 forms)", ["tt_dest_raw, tt_dest_raw_elw"],
          "calib/device/files/test_tensix_dest_bench.py and test_llk_cost.py", 4,
          "orrery_llkcost.py", ["{cap}", "--forms", "dest", "--device", "{dev}"], parse_llk, state="post",
          note="the forms of orrery_llkcost.py --forms dest"),
    Bench("tensixfmt", "device run + capture", "unpack and pack by format: bf16 / BFP8 / BFP4 / FP8 e4m3 / fp32 "
          "unpack + datacopy, pack only (from 16-bit and fp32 Dest), a matmul's SrcB, all three together (28 forms)",
          ["tt_pack_out_bytes_per_cycle, tt_pack_dest_x100, tt_pack_dest32_x100"],
          "calib/device/files/test_tensix_fmt_bench.py and test_llk_cost.py, kernels/llk_cost.cpp (from its own "
          "directory)", 4,
          "orrery_llkcost.py", ["{cap}", "--forms", "fmt", "--device", "{dev}"], parse_llk, state="post",
          note="the forms of orrery_llkcost.py --forms fmt"),
    Bench("tdest", "device run + capture", "transposing Dest (transpose_dest): within a 32-bit face, per 16-bit and "
          "32-bit face (the forms of the 1M-context top-512 and of KDA; MOVD2B / TRNSPSRCB / MOVB2A / MOVB2D; 3 forms "
          "and a copy_bf16 control)",
          ["tt_cost.MOVD2B, tt_cost.TRNSPSRCB, tt_cost.MOVB2A"],
          "calib/device/files/test_tensix_fmt_bench.py and test_llk_cost.py, kernels/llk_cost.cpp ops 18-20 (from its "
          "own directory)", 4,
          "orrery_llkcost.py", ["{cap}", "--forms", "tdest", "--device", "{dev}"], parse_llk, state="post",
          note="the forms of orrery_llkcost.py --forms tdest"),
    Bench("ttpush", "device runs + captures (three bench variants)",
          "how fast a TRISC pushes Tensix instructions and the SFPU result latency (SFPNOP 8-64 words, RISC-V nops "
          "after the push, an exp element row pushed / from replay, 10 SFPU chains: 22 forms); an exp element row's "
          "INCRWC and fp32 Dest (15 forms); tt-llk's exp_tile on one tile (STALLWAIT, the per-face SETRWC, the SETC16 "
          "at the tile's start) and on 4 tiles t = 0-3 (9 forms)",
          ["tt_push_q4, tt_push_burst (refuted on the device: one word a cycle; they stay off)"],
          "calib/device/files/test_tt_push_bench.py and kernels/tt_push_bench.cpp", 8,
          "orrery_llkcost.py", ["{cap}", "--device", "{dev}", "--only", "{only}"], parse_llk, state="post",
          note="only: the forms a partial capture holds (empty: all)"),
    # NoC
    Bench("noclat", "device run + capture", "one NoC / DRAM access's latency: L1 reads from each core of row 0 and "
          "column 0, 16-2,048 B, writes and acks, atomics, each DRAM bank (BRISC / NoC 0, NCRISC / NoC 1)",
          ["noc_issue", "noc_hop", "dram_latency", "noc_return_wrap"], C.format("noclat"), 5,
          "orrery_noclat.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="core"),
    Bench("nocstream", "device run + capture", "back-to-back NoC transfers from one and many cores (L1 / DRAM reads "
          "and writes, x1-x64, 1 / 12 / 64 / 120 cores)", ["noc_issue_hold", "noc_req_tick", "dram_port_min_cycles"],
          C.format("nocstream"), 6, "orrery_nocstream.py", ["{cap}", "{dev}", "--sets", "one,1,12"], parse_nocstream,
          state="core", note="the 64 / 120-core sets take 10 s a run, so the fit uses only one / 1 / 12"),
    Bench("nocself", "device run + capture", "one core's NoC loops (512 B writes / reads from its own zero region to "
          "its own L1, 16-word stores a tile, 512 B L1 writes to itself and to (6, 0), x1-x256: the MoE experts op's "
          "DC-PTZ stage taken apart)",
          ["cpi.load_mmio and the cost of one NoC command (one cycle short a command; check)"],
          "calib/device/files/test_nocstream_bench.py::test_nocstream_self and kernels/nocstream_bench.cpp", 3,
          "orrery_nocstream.py", ["{cap}", "{dev}", "--sets", "one", "--one", "self", "--reps", "4"], parse_nocstream,
          state="post", note="the cases of orrery_nocstream.py --one self"),
    Bench("nochold", "device run + capture", "when the NoC command port frees: 64 writes (32 / 512 / 2,048 B) and "
          "reads (32 / 512 B) to the core's own L1, each issued by hand after reading the port, the next read K nops "
          "later (K 0-12, 0-48 for 2,048 B). The time per command and the number of extra polls",
          ["noc_issue_hold"],
          "calib/device/files/test_nocstream_bench.py::test_nocstream_hold and kernels/nocstream_bench.cpp (kinds "
          "7 / 8)", 3,
          "orrery_nocstream.py", ["{cap}", "{dev}", "--sets", "one", "--one", "hold", "--reps", "4"], parse_nocstream,
          state="post", note="the cases of orrery_nocstream.py --one hold"),
    Bench("nochold2", "device run + capture", "continues nochold: around the time the port frees (K 0-3, writes "
          "512 / 32 B, reads 512 / 32 B), and the cost of one MMIO access (a NoC register read, a wall-clock read, a "
          "NoC register write, 16 / 64 accesses, K 0 / 2 / 4)",
          ["noc_issue_hold", "rv_mmio_use, rv_mmio_use_win (until an MMIO load's value can be used)"],
          "calib/device/files/test_nocstream_bench.py::test_nocstream_hold2 and kernels/nocstream_bench.cpp (kinds "
          "7-11)", 3,
          "orrery_nocstream.py", ["{cap}", "{dev}", "--sets", "one", "--one", "hold2", "--reps", "4"], parse_nocstream,
          state="post", note="the cases of orrery_nocstream.py --one hold2"),
    Bench("nocmc", "two device runs + captures",
          "one core's long writes and multicasts (NoC 0 / NoC 1, columns, rectangles, destination counts, 2-256 KB)",
          ["noc_link_bytes_per_cycle (the long writes' plateau)", "noc_mc_* (multicast)"], C.format("nocmc"), 5,
          "orrery_nocmc.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 2), state="core"),
    Bench("nocmc5", "two further device runs + captures",
          "back-to-back multicasts (separated from single transfers), rows, 16 B-32 KB",
          ["noc_mc_*_fixed", "noc_mc_n1_rowin"],
          D + ": test_nocmc_bench.py", 6,
          "orrery_nocmc.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 2), state="core"),
    Bench("nocmc7", "linked multicast / the rm_x form / NoC 0 rows: device runs + captures",
          "linked multicasts, DRAM read responses contending with the multicast port, NoC 0 rows",
          ["noc_mc_linked / noc_port_l1_bytes (not in the core values)"], D + ": test_nocmc_bench.py", 5,
          state="info", note="the target of switches left out of the core values"),
    Bench("nocmcx", "three further nocmc runs; the capture holds the last run's arms",
          "the form of decode_matmul's x multicast: 16 KB of linked data + a signal from the BRISC at (0, 0) over NoC 1 "
          "to a 12 x 10 grid, with / without reading up to 4 blocks ahead from DRAM, with a background of the "
          "receivers streaming DRAM on NoC 0 (1 / 2 / 4 / 8 in flight, 2 KB)",
          ["noc_mc_linked", "noc_port_l1_bytes", "noc_backpressure", "noc_xnoc_pct / noc_xnoc_window (not in the "
           "default set)"],
          D + ": test_nocmc_bench.py, kernels/nocmc_bg.cpp", 3,
          "orrery_nocmc.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 2), state="post",
          note="decode_matmul's x multicast taken apart"),
    Bench("nochops", "device run + capture", "the multicast port time by the hops to the farthest destination (rows, "
          "columns, squares, 1-8 cores, a far 2 x 2, NoC 0 / 1)", ["noc_mc_hop_fixed", "noc_mc_hop_base"],
          D + ": test_nocmc_hops_bench.py", 4,
          "orrery_nochops.py", ["--bundle", "{cap}", "--device", "{dev}"], parse_nochops, state="core"),
    Bench("mcwrap", "device run, no capture (orrery_mcwrap.py rewrites the sender and the arms into the nochops "
          "capture's program)",
          "the form of ttnn's 1D matmul in0 multicast: from (0, 0) over NoC 1 to a 12 x 3 rectangle (on NoC 1 about 26 "
          "hops to the farthest destination, wrapping around), linked or not, from the opposite corner (11, 2) and over "
          "NoC 0, rows, columns", ["noc_mc_linked",
          "noc_mc_linked_fixed (not in the default set)"],
          "calib/device/files/test_mc38_bench.py and kernels/nocmc_bench.cpp", 4,
          "orrery_mcwrap.py", ["--bundle", "{cap}", "--device", "{dev}"], parse_nochops, state="post"),
    Bench("xchg", "device runs + captures", "many cores writing to each other within a row (the MoE experts op's "
          "partial-sum exchange), 1-32 KB", ["noc_link_buffer", "noc_link_bytes_per_cycle (check)"], C.format("xchg"), 5,
          "orrery_xchg.py", ["{cap}", "--device", "{dev}"], parse_xchg, state="core"),
    Bench("intake", "two device runs, captured on the device runs (the first chip's program)",
          "a core's NoC intake shared between its own read responses and other cores' writes: 4 cores of row 1 read "
          "DRAM (2 pages one at a time / 8 pages, 8 in flight) or another core's L1 while 4 writers post 8 / 2 KB "
          "writes on NoC 0 / 1 from the same row / the same column",
          ["noc_link_vc_split, noc_in_vc (not in the default set)"],
          "calib/device/files/test_intake_bench.py (kernels/dram_wq_bench.cpp)", 3,
          "orrery_intake.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="device: under writes on the same NoC the reads take only 1.08x (d1) to 1.21x (d8); a single intake "
               "queue gives 3.7-36x. noc_link_vc_split 3 with noc_in_vc brings the error from 0.56 to 0.10 (either "
               "alone 0.53-0.55). The second run, a stream of read responses (8 KB, 8 in flight): 60.7 B/c alone; one "
               "response stream and one write stream share a link flit by flit (30.8 / 30.9 B/c). Queueing the "
               "responses behind the writes gives 1.32-4.6x, vc 3 0.95-1.39"),
    Bench("l1xread", "device runs (sets a-h)",
          "many cores reading other cores' L1 at once (readers, targets, sizes, reads in flight, VC, row rings)",
          ["noc_l1_net* (after the core values, research)"], D + ": test_l1_xread_bench*.py, kernels/l1_xread_bench*.cpp",
          3, state="post", note="no comparator in this repository"),
    Bench("clockskew", "two device runs", "each core's clock offset (the table offs_all.json that corrects zone times)",
          ["no timing value (the correction used when comparing device zones)"], D + ": test_clock_skew_bench.py", 5,
          state="info"),
    # DRAM
    Bench("dramrows", "device run + capture", "DRAM reads by grid row (rr / bank, NoC 0 / 1 / both)",
          ["noc_req_net / dram_port_* (older values, check)"], "test_dram_row_bench.py (not shipped)", 3,
          "orrery_calib_opgroups.py", ["dram"], parse_cells(0, 1), inputs=("env_ORRERY_BUNDLES",), state="check",
          note="the dram group of tools/orrery_fit.py; its device values are inside orrery_fit.py (one machine's "
               "only)"),
    Bench("ring", "device run + capture", "the row ring's links (the row's 8 cores pass S bytes around)",
          ["noc_link_* (check)"], "test_ring_link_bench.py (not shipped)", 3,
          "orrery_calib_opgroups.py", ["ring"], parse_cells(0, 1), inputs=("env_ORRERY_BUNDLES",), state="check",
          note="the ring group of tools/orrery_fit.py; its device values are inside orrery_fit.py (one machine's "
               "only)"),
    Bench("chan", "device run + captures", "a congested DRAM channel (gate / up-form reads of every bank + down-form "
          "reads of one bank, NoC 0 / 1)", ["dram_chan_queue"], "calib/device/files/test_dram_chan_bench.py", 7,
          "orrery_chan.py", ["both", "{cap}", "{dev}", "3"], parse_chan, state="core"),
    Bench("dramrw", "device run + capture", "DRAM writes beside DRAM reads (the write acks, the reads' time by row)",
          ["dram_write_issue"], D + ": test_dram_rw_bench.py", 6,
          "orrery_dramrw.py", ["{cap}", "--device", "{dev}"], parse_dramrw, state="core"),
    Bench("dramwq", "device run + capture", "DRAM writes under a read load, an ack per write",
          ["dram_wq_* (not in the core values)"], D + ": test_dram_wq_bench.py", 6, state="info"),
    Bench("gsplit", "device run + capture", "gate / up-form readers on a subset of the DRAM banks (18 arms, NoC 0 / 1)",
          ["noc_resp_hold"], D + ": test_dram_gsplit_bench.py", 5,
          "orrery_gsplit.py", ["--bundle", "{cap}", "--device", "{dev}"], parse_rowblocks, state="core"),
    Bench("reqsize", "device run", "requests of 1 / 2 / 4 / 8 pages to one bank (the same bytes)",
          ["the port's cost by request size (check)"],
          D + ": test_dram_reqsize_bench.py", 4, state="check"),
    Bench("drisc", "two device runs", "the DRAM cores' DMA (DRISC) contending with Tensix DRAM reads "
          "(64 cores reading 8 / 1 / 2 pages; in the second run a few cores reading one page at a time: the forms of "
          "W1's W2 copy and of mHC), with / without DRISC writes",
          ["dram_dma_bytes_per_cycle", "dram_dma_turns, dram_dma_turn_pct, dram_dma_queue (after the core values)"],
          "(not shipped: the device side needs DRAM-core DMA support in tt-metal)", 3,
          "orrery_drisc_contention.py", ["{cap}", "{img}", "--device", "{dev}", "--layouts", "{layouts}"], parse_drisc,
          state="post", note="dram_dma_bytes_per_cycle 42 was fitted to the op (the W1 window, about 1,091 cycles a "
          "block) and checked on the D arm (46.4 B/c on the device). The comparator needs the DRISC L1 images (the "
          "device run's DRC_IMAGES, {img}). Arms without a DRISC window (D0) are left out"),
    Bench("drammix", "device runs", "DRAM reads in the MoE experts op's form (the gate / up and down weight streams), "
          "one-bank arms, arbitration", ["a model of the rows' shares (not in the core values)"],
          D + ": test_dram_mix_bench.py", 5, state="info"),
    Bench("dramstride", "four device runs", "one-page requests a stride of pages apart from 1-32 cores: "
          "read / write / read and write back", ["the DRAM write model (dram_write_net, after the core values)"],
          D + ": test_dram_stride*_bench.py", 5, state="post"),
    Bench("dramstride3", "device run + capture", "one-page requests a stride of pages apart from "
          "1-32 cores (read / write / read and write back, 56 arms)", ["the DRAM write model (dram_write_net, after "
          "the core values)"],
          D + ": test_dram_stride3_bench.py", 5, "orrery_dramstride3.py", ["--bundle", "{cap}", "--device", "{dev}"],
          parse_dramstride, state="post"),
    Bench("dramstride4", "device run + capture", "one row / two rows / one column of cores to one "
          "bank (one link, one port, separating two consecutive links, 18 arms)", ["the DRAM write model "
          "(dram_write_net, after the core values)"],
          D + ": test_dram_stride4_bench.py", 5, "orrery_dramstride4.py", ["--bundle", "{cap}", "--device", "{dev}"],
          parse_dramstride, state="post"),
    Bench("dramwall", "device run + capture", "chip-wide DRAM writes: NoC 0 / 1 x 512 B-8 KB x 16 / 120 cores, both "
          "RISCs, to bank 0 (120 cores / one row / one core), reads, reads and writes at once (24 kernels, and the end "
          "time by grid row)",
          ["dram_write_net and its sub-switches, noc_l1_net_link_bytes (after the core values)"],
          "calib/device/files/test_dram_wall2_bench.py", 1,
          "orrery_dramwall.py", ["{cap}", "--device", "{dev}", "--rows", "--clock", "{clock}"], parse_dramwall,
          inputs=("cap", "dev", "clock"), state="post",
          note="the device time is 30 s after the mesh opens (watcher arm + timed arm)"),
    Bench("dramrows2", "device run + capture", "the rows' shares of DRAM reads (the form of the KDA recurrence): NoC 0 "
          "reads from the top 3 rows, NoC 1 reads from the bottom 7 rows, NoC 0 writes from the bottom 7 rows, their "
          "combinations, RISC / NoC swapped, 120-core reads (14 kernels, and the end time by grid row)",
          ["noc_req_wr_share (read requests and writes on the same VC; after the core values)"],
          "calib/device/files/test_dram_rows_bench.py", 1,
          "orrery_dramwall.py", ["{cap}", "--device", "{dev}", "--rows", "--clock", "{clock}"], parse_dramwall,
          inputs=("cap", "dev", "clock"), state="post",
          note="the device time is 20 s after the mesh opens (watcher arm + timed arm)"),
    Bench("dramws", "device run + capture", "small DRAM writes to bank 0: size 32-2,048 B x address pattern (all one "
          "address / one per writer / all the same column / a column per writer) x 1 / 12 / 120 writers, NoC 0 / 1 (22 "
          "arms)",
          ["dram_write_partial_cycles, dram_pw_same, dram_pw_recent (partial writes; after the core values)"],
          "calib/device/files/test_dram_wsmall_bench.py", 1,
          "orrery_dramwall.py", ["{cap}", "--device", "{dev}", "--rows", "--clock", "{clock}"], parse_dramwall,
          inputs=("cap", "dev", "clock"), state="post",
          note="the device time is 15 s after the mesh opens (watcher arm + timed arm)"),
    Bench("drammany", "device run, captured on the device run", "many cores' DRAM reads (the form of the DSA indexer's "
          "scores_reader: 4 pages a block, one barrier) by the gap between blocks, page size, bank count, reader count, "
          "address pattern and NoC (18 arms); and scores_writer's 64 B row writes + flush (with the reads / writes only "
          "/ 1 core / 12 cores, 5 arms)",
          ["noc_write_sent (when a write's sent count advances; after the core values)"],
          "calib/device/files/test_dram_many_bench.py and kernels/dram_many_bench.cpp", 6,
          "orrery_dramread.py", ["{cap}", "--device", "{dev}"], parse_dramread, state="post",
          note="the DSA indexer's reader / writer forms"),
    Bench("dramsize", "device run, captured on the device run", "DRAM read sizes (576 / 1,088 / 2,048 / 2,176 / 4,096 "
          "B) with 120 cores on one bank (one port's time, the NoC 1 port, two ports), 120 cores on 8 banks (mHC's 2 KB "
          "blocks), one at a time, and in the DRAM-sharded decode matmul form (64 cores, 8 a bank, NoC 0 + NoC 1) (21 "
          "arms + 2 controls). The device chips are split by their harvested column's side and compared with those on "
          "orrery's chip's side",
          ["dram_port_flow_bytes_per_cycle, dram_chan_frac (after the core values)"],
          "calib/device/files/test_dram_many_bench.py and kernels/dram_many_bench.cpp", 6,
          "orrery_dramread.py", ["{cap}", "--device", "{dev}", "--side", "auto"], parse_dramread, state="post",
          note="--side auto picks the device chips on orrery's chip's harvest side"),
    Bench("dramaddr", "device runs, no capture (orrery_dramread.py --synth writes the arms' runtime args into a "
          "captured dram_many_bench program)",
          "one bank (bank 0, NoC 0, 120 cores) read with each core's page s bank pages apart (s 1-32), consecutive / "
          "every-other sweeps over interleaved cores, every core on the same page, 1 / 4 / 8 at a time (120 cores, or "
          "30 cores) (15 arms): the effect of the banks and rows inside DRAM. Later runs: 1-8 cores of column 0, k at "
          "a time, streams D bank pages apart (u<n>x<k>, v<D>x<k>, c<n>d<D>x<k>)",
          ["dram_bank_n, dram_bank_lsb, dram_row_lsb, dram_row_miss, dram_row_cal, dram_row_close, dram_frfcfs, "
           "dram_chan_fair (after the core values)"],
          "calib/device/files/test_dram_many_bench.py and kernels/dram_many_bench.cpp", 6,
          "orrery_dramread.py", ["{cap}", "--device", "{dev}", "--side", "auto", "--synth"], parse_dramread, state="post",
          note="the banks and rows inside a DRAM channel"),
    Bench("dramloc", "three device runs with captures (two under the ttsim mock, with the drammany capture's "
          "system.json)",
          "DRAM reads by core location: every core reading 512 / 256 / 64 B from 8 banks, split by NoC 0 / NoC 1 / row "
          "(14 arms); decode_prepare's 96 reader cores reading their pair of banks (top rows NoC 1, bottom rows NoC "
          "0), a block of 64 eight times (12 arms); the same block once, all cores together (the step's block form, 8 "
          "arms). The device's logical cores are mapped to physical columns by each chip's harvesting and compared "
          "with the chips on the same side as orrery's chip (harvest 1024). Rows: each arm's mean block wait by "
          "physical column (px) and row (y)",
          ["dram_read_min_cycles, dram_read_min_bytes_per_cycle (after the core values, research)"],
          "calib/device/files/test_dram_loc_bench.py (kernels/dram_many_bench.cpp) and test_dram_dp_bench.py "
          "(kernels/dram_dp_bench.cpp)", 6,
          "orrery_dramloc.py", ["{cap}", "--device", "{dev}", "--kernel", "{kernel}", "--harvest", "1024", "--system", "{system}"],
          parse_dramloc, state="post", note="the rows give the location's shape (px / y) and the arm's level"),
    Bench("dmform", "two device runs, captured on the device runs",
          "only the weight-read stream of the decode matmul (decode_matmul): on the cores and pages of a KDA layer's "
          "o_proj, 64 reads of 2,176 B a core in blocks of 4, up to 2 blocks ahead; after the NoC 1 hand-off NoC 0 / 1 "
          "alternate by row (both NoCs from one RISC, by trid). 64 cores (8 banks) / 8 cores of one bank / 4 far and 4 "
          "near cores, NoC 0 only / both / NoC 1 only, the op's pages / every core on the same page / consecutive pages "
          "a core, 1-3 blocks ahead, a form that stops 3 blocks before the hand-off (second run). Rows: each arm's last "
          "reader's end per bank, and the mean end of the 4 cores that finish first / last on the device (us)",
          ["(check: the request network's parking shares and the port speed; after the core values)"],
          "calib/device/files/test_dm_form_bench.py and kernels/dm_form_reader.cpp, dm_form_ctrl.cpp", 6,
          "orrery_dmform.py", ["{cap}", "--device", "{dev}", "--clock", "{clock}"], parse_dmform,
          inputs=("cap", "dev", "clock"), state="post", note="the weight reads of a KDA layer's o_proj"),
    Bench("dramchain", "two device runs; the capture under the ttsim mock (sets c and w)",
          "the time of one chained DRAM read (set c) / write (set w, waiting for each ack) while 64 / 32 / 16 reader "
          "cores read every bank 1 / 2 / 4 / 16 at a time; also the readers' time by row",
          ["(check: the request network's and the DRAM port's arbitration order, write waits)"],
          "calib/device/files/test_dram_chain_bench.py (kernels/dram_wq_bench.cpp, roles 0 / 1)", 4,
          "orrery_dramchain.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="isolates the gap type pre_w1_gather_slowdown_missing"),
    Bench("launchfloor", "two device runs; captures under the ttsim mock (the system description from a device "
          "capture)",
          "the launch floor: one program's time when the same small program runs back to back in a trace, by core "
          "count (1 / 8 x 2 / 8 x 8 / 12 x 10), with / without runtime args, CB count (0 / 8 / 16 / 32), and how the "
          "CBs' core ranges split (second run: 60 one-core ranges, 5 every-other rows, 5 bands); the form of the "
          "dispatcher's writes (per-core entries and CB-config multicasts, one per range)",
          ["dispatch_w_rta", "dispatch_w_cb (base / col / row; rect / rect_col / rect_row in form 2)"],
          "test_launch_floor.py (a model-repository test, not shipped)", 4,
          "orrery_launchfloor.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="chip 0 only, with orrery_step.py (ring placement beam 8); the second capture needs its --name"),
    Bench("l1sr", "device run; the capture under the ttsim mock",
          "small reads from other cores' L1 (60 reader cores read 8 tensor pairs, pair-major [one pair's 256 B in one read, 8 pairs a 2 KB tile] / token-major [64 B four times, from 4 tiles], with the pages spread over 120 / 60 / 8 cores, 1 / 2 / 4 pairs, NoC 0 / 1, 16 arms): the cost of issuing one read, and a request's cost when the source core receives many",
          ["noc_l1_net_svc_gap (the interval at which the source's NIU takes requests one at a time), noc_issue (check)"],
          "calib/device/files/test_l1_small_read_bench.py (kernels/l1_small_read_bench.cpp)", 4,
          "orrery_l1sr.py", ["{cap}", "--device", "{dev}", "--cells"], parse_cells(0, 1), state="post",
          note="isolates the gap types l1_source_hotspot / kda_rec_small_reads_faster_device"),
    Bench("l1df", "device run; the capture under the ttsim mock",
          "small reads of remote L1 after DRAM reads (120 cores read DRAM 6 / 18 / 36 times, then L1 64 B x 128 / 256 B "
          "x 32, with / without a barrier between, half the readers, 10 arms): the read-request path and how many "
          "reads an NIU can hold",
          ["noc_req_l1 (read requests on one path), noc_niu_rd (the reads an NIU can hold)"],
          "calib/device/files/test_l1_dram_first_bench.py (kernels/l1_dram_first_bench.cpp)", 4,
          "orrery_l1df.py", ["{cap}", "--device", "{dev}", "--cells"], parse_cells(0, 1), state="post",
          note="isolates the gap type noc_req_path_shared_queue"),
    Bench("nreq", "device run; the capture under the ttsim mock",
          "the first of the NoC request-path benches (31 arms: read count or size [64 B-8 KB, 9-128 reads, 120 cores / "
          "1 core], reads after writes and writes after reads, NoC 0 / 1, RISC): the read-request path, the reads an "
          "NIU can hold, meeting writes",
          ["noc_req_l1, noc_niu_rd, noc_req_wr_share (check)"],
          "calib/device/files/test_noc_req_matrix_bench.py (kernels/noc_req_matrix_bench.cpp)", 4,
          "orrery_nreq.py", ["{cap}", "--device", "{dev}", "--cells"], parse_cells(0, 1), state="post",
          note="the first of six request-path benches (nreq, nreq2, nvc, nport, nload, nthru)"),
    Bench("nreq2", "device run; the capture under the ttsim mock",
          "the second request-path bench (46 arms, the write side: write count or size, posted, atomics, reads and "
          "writes from one RISC and from two RISCs, static VC 1 / 3, bank 0, NoC 1): when the NIU accepts a command, "
          "the read / write matrix within a VC set",
          ["dram_write_net_cmdq, dram_write_net_rdhold, noc_req_inject, noc_req_wr_share, noc_wr_req_share, "
           "noc_vc_static (check)"],
          "calib/device/files/test_noc_req_matrix2_bench.py (kernels/noc_req_matrix2_bench.cpp)", 4,
          "orrery_nreq2.py", ["{cap}", "--device", "{dev}", "--cells"], parse_cells(0, 1), state="post",
          note="isolates the gap type static_vc3_slower and others"),
    Bench("nvc", "device run; the capture under the ttsim mock",
          "the third request-path bench (35 arms, a map of the static VCs: reads only / writes only on VC 0-3, one "
          "core, the two RISCs' read VC x write VC, VC 3 L1 writes, DRAM writes with L1 reads, posted, reads after one "
          "RISC's writes, bank 0, NoC 1): the read VC has no effect; only VC 1 writes share the read requests' path; "
          "writes on the other VCs slow both when they meet reads at DRAM",
          ["(check: noc_vc_static, dram_read_net)"],
          "calib/device/files/test_noc_vc_bench.py (kernels/noc_req_matrix2_bench.cpp)", 4,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_noc_vc_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="isolates the gap type dram_vc_split_cost and others"),
    Bench("nport", "device run; the capture under the ttsim mock",
          "the fourth request-path bench (12 arms: where the cost of DRAM writes on VCs other than 1 appears: both "
          "RISCs of every core [the m_ arms again], cores split into readers and writers, both RISCs of every core on "
          "bank 0, each core on its own bank, half the cores, one RISC alternating writes and reads; each with a VC 1 "
          "control): the cost follows the load: large only for the scattered all-core form, small at half the load, on "
          "bank 0, or from one RISC",
          ["(check: dram_port_vc, dram_rw_turn, dram_read_net)"],
          "calib/device/files/test_noc_port_bench.py (kernels/noc_req_matrix2_bench.cpp)", 4,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_noc_port_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="isolates the gap type dram_vc_split_load_collapse and others"),
    Bench("nload", "device run; the capture under the ttsim mock",
          "the fifth request-path bench (14 arms: what the cost of DRAM writes on VCs other than 1 is: the m_ form on "
          "30 / 60 / 90 / 120 cores, reads and writes on 4 channels each from every core [the same 4 / other "
          "columns]; each with a VC 1 control): the cost is inside the network: largest when reads and writes use "
          "different DRAM columns (reads 2x), small on the same channels (+15 %), growing with the load. VC 1 writes "
          "tie the read issue to the write rate",
          ["(check: dram_port_vc, noc_req_wr_svc [experimental], dram_read_net)"],
          "calib/device/files/test_noc_load_bench.py (kernels/noc_req_matrix3_bench.cpp)", 4,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_noc_load_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="isolates the gap type vc3_write_cross_column"),
    Bench("nthru", "device run; the capture under the ttsim mock",
          "the sixth request-path bench (9 arms: VC 3 writes to another column from the cores left and right of x 9, "
          "and on NoC 1): whether the cost depends on the writes passing the routers of the reads' column",
          ["(check: noc_req_wr_svc [experimental], dram_read_net)"],
          "calib/device/files/test_noc_thru_bench.py (kernels/noc_req_matrix3_bench.cpp)", 4,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_noc_thru_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="continues nload"),
    Bench("rwov", "device run; the capture under the ttsim mock",
          "one core reads 16 x 2 KB on NoC 1 then barriers, 4 blocks (the block form of a ring reduce-scatter worker), "
          "while the core's other RISC writes on NoC 0 (or NoC 1) (64 B-8 KB, a flush after each, with gaps, L1 / "
          "DRAM / far / itself, 16 arms). Device: writes on the other NoC do not slow the reads; writes on the same "
          "NoC slow the read issue by 34 %; write + flush agrees with noc_write_sent 10",
          ["(check: noc_write_sent, noc_xnoc_*)"],
          "calib/device/files/test_rwov_bench.py (kernels/rwov_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_rwov_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="isolates the gap type ring_read_path_congestion"),
    Bench("rawr", "device run; the capture under the ttsim mock",
          "another core reads a page right after it is written (the ring's rhythm: the reader reads block c while the "
          "writer writes c + 1; new / old / two back, the writer's flush / ack, DRAM / L1, 2 KB / 1 KB, 11 arms). On "
          "the device too the reads do not wait for the writes",
          ["(check)"],
          "calib/device/files/test_rawr_bench.py (kernels/rawr_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_rawr_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="a companion of rwov"),
    Bench("rthru", "device run; the capture under the ttsim mock",
          "one core reads 16 x 2 KB of DRAM on NoC 0 then barriers, 4 blocks (a ring reduce-scatter worker's reader "
          "form), while 0-3 cores of the same row write 8 KB on NoC 0 beyond the reader's exit (+x) (a flush each, "
          "with gaps, no flush, 2 KB). Controls: turning at the reader's column, NoC 1, writers east of the reader (10 "
          "arms). Device: with the stream full the read issue takes 0.63 us more (the barrier 1.7x)",
          ["(check: l1_write_net 3, noc_req_wr_share 2, noc_req_inject 1)"],
          "calib/device/files/test_rthru_bench.py (kernels/rwov_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_rthru_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="a companion of rwov: writers crossing the reader's path"),
    Bench("rback", "device run; the capture under the ttsim mock",
          "one core reads 16 x 2 KB of DRAM on NoC 0 then barriers, 4 blocks; a light writer of the same row (8 KB, a "
          "flush each) writes 1 / 5 / 7 hops beyond the reader's exit, and a heavy writer to the north (8 KB back to "
          "back) fills that target's eject. Controls: each alone, the heavy writer on NoC 1, the light writer back to "
          "back (9 arms). Device: with the target 5-7 hops away the read issue takes 2.83 us a block, as with "
          "back-to-back writes (1 hop away: 1.12)",
          ["(check)"],
          "calib/device/files/test_rback_bench.py (kernels/rwov_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_rback_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="how back-pressure from a busy eject reaches the reader"),
    Bench("rbk2", "device run; the capture under the ttsim mock",
          "rback taken apart: the reader's DRAM channels (all / 0-3 / 3-6 / 4-7), the target 1 / 4 / 5 hops away, "
          "back-to-back writes 1 hop away, a light writer off the reader's path, a light writer west of the reader (21 "
          "arms). Device: only when the light writer's path is long enough to hold a whole 8 KB packet (8 hops or more, "
          "per chip by its harvesting) does the read issue take 2.8 us a block as with back-to-back writes, whatever "
          "the channels",
          ["(check)"],
          "calib/device/files/test_rbk2_bench.py (kernels/rwov_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_rbk2_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="follows rback"),
    Bench("rpk", "device run; the capture under the ttsim mock",
          "the rbk2 rule by packet size: the light writer's packets (a flush each, 96 packets) of 2 / 4 / 8 / 16 KB x "
          "path lengths of 2-16 hops, two placements (reader (5, 4) / writer (2, 4), reader (2, 4) / writer (1, 4)), "
          "20 arms. Device: only when 16 flits x (hops + 1) >= the packet's flits (from 2 hops for 2 KB, 4 for 4 KB, 8 "
          "for 8 KB, 16 for 16 KB) does the read issue slow to one read a packet",
          ["(check)"],
          "calib/device/files/test_rpk_bench.py (kernels/rwov_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_rpk_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="follows rbk2"),
    Bench("mwr", "device run; the capture under the ttsim mock",
          "mHC's write stage only: 32 cores (logical x 1-8, y 0-3) each write 16 + 8 + 8 KB to the other cores of rows "
          "0-3 in their column (NoC 0: 9-11 hops wrapping around to the rows above, 1-3 hops down). The same bytes as "
          "2 x 16 / 4 x 8 / 16 x 2 KB, up only / down only, NoC 1, one column only, a single writer (wrapping / short "
          "path): 20 arms. Device: the stage ends at 4.36 us, a single writer's 96 KB takes 1.68-1.72 us",
          ["(check)"],
          "calib/device/files/test_mwr_bench.py (kernels/mwr_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_mwr_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="mHC's write stage"),
    Bench("mwr2", "device run; the capture under the ttsim mock",
          "mHC's write stage + 48 DRAM reader cores crossing its paths (logical x 1-8, y 4-9, 4 blocks x 16 x 2 KB), 8 "
          "arms. Device: NoC 0 read responses slow the NoC 0 write stage from 4.36 to 6.06 us (+39 %; the wrapping "
          "streams the most, the short streams +0-0.5 us, 0 on the other NoC). Responses modelled as link "
          "reservations give only +0.2 us; passed through the flit network (dram_read_net 1) +0.6-2.5 us",
          ["(check)"],
          "calib/device/files/test_mwr2_bench.py (kernels/mwr_bench.cpp)", 3,
          "orrery_nreq2.py", ["{cap}", "--test", "calib/device/files/test_mwr2_bench.py", "--device", "{dev}", "--cells"],
          parse_cells(0, 1), state="post",
          note="follows mwr"),
    Bench("dprobe", "device run; the capture under the ttsim mock",
          "a single probe core's DRAM reads (2,176 B each) beside a flood reading every bank: steady (each flood core "
          "keeping d reads in flight) and in bursts (each flood core issuing b reads at once, the probe one read t "
          "cycles later; the page shifts every run, so the bank changes), 16 arms. Device: a read issued at a burst's "
          "start is not delayed (643 cycles; 638 alone); 400 / 1,200 cycles later it takes 622-3,272 depending on its "
          "bank's queue; bursts of 4 a core give 1,570 (2,517 if a full port's request blocks the other banks' "
          "requests in the queue), 16 a core 4,040",
          ["(check)"],
          "calib/device/files/test_dprobe_bench.py (kernels/dram_probe_bench.cpp)", 3,
          "orrery_dprobe.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="one probe read beside flood readers"),
    Bench("icl1", "device run; the capture under the ttsim mock",
          "whether an instruction-cache miss costs more when L1 is busy: one core's math TRISC refetches 8 KB of "
          "straight-line code every iteration (N 2048; 512 fits) while TRISC0 loops reading L1 words and TRISC2 loops "
          "writing them (l), with the core's own DRAM reads / writes / 8 KB writes to 4 neighbours (r / w / n), all "
          "of them (a). Device: under NoC traffic a miss stays 2 cycles; overlapped with the other RISCs' L1 reads / "
          "writes a line costs 2.1 more (3.0 for a)",
          ["(check: rv_ic_fill, rv_l1_port)"],
          "calib/device/files/test_icl1_bench.py (kernels/icl1_cmp.cpp, icl1_dm.cpp, icache_code.hpp)", 2,
          "orrery_icl1.py", ["{cap}", "--device", "{dev}"], parse_cells(0, 1), state="post",
          note="instruction fetch beside L1 traffic"),
    Bench("mread", "two device runs; the capture under the ttsim mock",
          "only the reads of the 120 cores that read DRAM in the mHC op (32 slice, 4 mix, 4 finisher, 80 write cores), "
          "with the op's banks, order and start delays (no writes, no L1 reads). The arms choose which readers run, "
          "the bank and start of mix's single read (CP, 4 KB x 2), and the op's own addresses (x*). The device records "
          "each core's clock, so the comparator maps them to one clock with the machine's clock table (without it the "
          "starts look 0-690 cycles apart by column: mostly clock offsets). The go arrival is dispatch_go_spread 3 "
          "(the go multicast's route)",
          ["dispatch_go_spread 3 (error 0.160 -> 0.053 against no spread)", "(check)"],
          "calib/device/files/test_mread_bench.py (kernels/dram_mread_bench.cpp, dram_mread2_bench.cpp)", 3,
          "orrery_mread.py", ["{cap}", "--test", "calib/device/files/test_mread_bench.py", "--device", "{dev}", "--clock",
                            "{clock}", "--cells"], parse_cells(0, 1), inputs=("cap", "dev", "clock"), state="post",
          note="the reads of the mHC op"),
    Bench("wbw", "device run", "DRAM write bandwidth", ["(check)"], D + ": test_dram_wbw_bench.py", 4, state="info"),
    # dispatch, fabric
    Bench("dispatch", "device runs (three benches)", "the gap between programs: core count, kernel set, "
                                                            "binaries, the previous program's length, the order in "
                                                            "which go reaches the cores",
          ["dispatch_preload", "dispatch_go_spread (go_offsets_wallclock.json, go_offsets.json)", "dispatch_ring_pre / base (checked on 32 chips)"],
          D + ": test_dispatch_bench*.py, kernels/dispatch_bench_*", 6, state="core",
          note="orrery_dispatch_bench.py prints only the device's table; the go arrival order is a table in the engine "
               "(go_offsets_wallclock.json)"),
    Bench("fabric", "fabric bandwidth and eth latency device runs", "fabric bandwidth and one packet's latency (row / "
          "column, 1-2 hops)",
          ["eth_* (C++ defaults; only the row's 37.5 / 41.2 us were used)"], "calib/device/files/test_fabric_bw.py", 8,
          state="check", note="the comparator orrery_fabric_cmp.py needs a multi-chip capture"),
    Bench("fabar", "two device runs, captured on the device runs (32 chips; the first is examples/captures/fab_ar)",
          "fabric pass-through, one feature at a time: one packet over 1 / 2 hops of the row ring (8 KB / 64 B), one "
          "stream of 16 / 64 packets, a 2-hop multicast (local + pass-through), alternating 2 / 1 hops, both "
          "directions, two links, the row all-reduce form (one sender RISC sending each packet both ways, fused inc), "
          "the length of 8 rounds, and streams of small packets (second run: 512 B / 2 KB / 4 KB x 64)",
          ["eth_latency, eth_frame_overhead, eth_noc_bytes_per_cycle (the speed of the eth tile's NIU)"],
          "calib/device/files/test_fab_ar_bench.py and kernels/fab_ar_bench.cpp", 9,
          "orrery_fabar.py", ["{cap}", "--device", "{dev}", "--threads", "2", "--cases", "{cases}"], parse_fabar, state="post",
          note="about 25 s a run (32 chips, 13 launches)"),
    Bench("dramceil", "device runs", "the DRAM read ceiling, program launch cost",
          ["(values of an analytic model; only checks here)"],
          "test_dram_ceiling.py, test_launch_cost.py (not shipped)", 5, state="info"),
    # op level and the step
    Bench("ops", "single-op device runs + captures (e.g. examples/captures/decode_matmul_x_proj, moe_experts_256)",
          "single ops: decode_matmul, the MoE experts op (without / with weights), blind cases",
          ["(calibration groups, agreement check)"], "model-repository tests (not shipped)", 5,
          "orrery_calib_opgroups.py", ["dmm,exp,expw,blind"], parse_cells(0, 1), inputs=("env_ORRERY_BUNDLES",), state="op",
          note="the dmm / exp / expw / blind groups of tools/orrery_fit.py; their device values are inside orrery_fit.py "
               "(one machine's only)"),
    Bench("devbench", "dev_bench.py device runs", "ops in the ops_sweep form in a one-chip trace (to check a new "
          "model's ops)", ["(op check)"], "dev_bench.py (not shipped)", 10, state="op"),
    Bench("step32", "a captured 32-chip decode step, its device replay profile, a 128-user step",
          "one 32-chip step",
          ["(the final check: 42.86-42.92 ms on the device)"], "the model's tests (not shipped)", 10, state="op",
          note="tens of minutes a run. If the fitted values equal the base set's, the base set's result holds"),
]

BY_NAME = {b.name: b for b in BENCHES}


# ---------------------------------------------------------------------------------------------------------------------
# a machine's data


class Data:
    """calib/data/<machine>.json: {"vars": {"J": "..."}, "benches": {bench: {"cap": path, "dev": path, ..}}}. A path
    may use $NAME from "vars" (each var itself may name an environment variable as ${env:NAME:default})."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        d = json.loads(self.path.read_text())
        self.vars = {}
        for k, v in d.get("vars", {}).items():
            m = re.fullmatch(r"\$\{env:(\w+):(.*)\}", v)
            self.vars[k] = os.environ.get(m.group(1), m.group(2)) if m else v
        self.benches: dict[str, dict] = d["benches"]
        self.step = {k: self.expand(v) for k, v in d.get("step", {}).items() if isinstance(v, str)} if "step" in d else {}
        self.machine = d.get("machine", self.path.stem)

    def expand(self, s: str) -> str:
        for k, v in sorted(self.vars.items(), key=lambda kv: -len(kv[0])):
            s = s.replace(f"${k}", v)
        return s

    def runs(self, bench: str) -> list[dict[str, str]]:
        """A bench's runs on this machine (one or more captures with their device answers)."""
        e = self.benches.get(bench)
        if e is None:
            return []
        runs = e if isinstance(e, list) else [e]
        return [{k: self.expand(v) for k, v in r.items() if isinstance(v, str)} for r in runs]

    def missing(self, bench: str) -> list[str]:
        out = []
        b = BY_NAME[bench]
        for r in self.runs(bench):
            for k in b.inputs:
                if k not in r:
                    out.append(f"{k} (not in the data file)")
                elif not any(Path(r[k] + x).exists() for x in ("", "-one.json", "-self.json", "-hold.json", "-hold2.json")):  # (env_: a directory)
                    out.append(r[k])
        return out
