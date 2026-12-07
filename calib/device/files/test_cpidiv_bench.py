"""The RISC-V integer divide cost on Blackhole (orrery's cpi.div). The Baby RISC-V document
(tt-isa-documentation,
BlackholeA0/TensixTile/BabyRISCV) says a divide holds EX1 for 2 cycles (divisor 0 or 1, or -2^31 / -1), else 6 to 33
cycles by the dividend's magnitude; this measures it. Also the loads and stores (orrery's cpi.load 7 holds the core; the
document has an L1 load's result 8 cycles later on an L0 miss, 2 from local RAM, and an L1 store queue that coalesces
stores into a 16-byte region at one a cycle, else one coalesced store every 5 cycles): dependent and independent
loads from L1 and local RAM, stores to 2 or 8 regions, and the KDA prepare reader's 64-byte row move.

tests/kernels/cpidiv_bench.cpp through ttnn.generic_op on one core (logical (0, 0)) of every chip, as two programs:
BRISC, then NCRISC. Each case: CPIDIV_ITERS x 8 units of one op, timed by the kernel on the chip's wall clock (AI
clock cycles), twice (the warm run reported). A dep unit is `op q, a, d; xor z, q, q; add a, a, z` (each op waits for
the one before), an ind unit the op alone (4 independent ones in turn). Per case: the cycles a unit (median over the
chips, and the range); for dep units, the op's own cycles = the unit - the add case's unit + 1 (add's own cycle, as
the Baby RISC-V document has it). Every chip's result is checked against the RISC-V rule ("value" columns).
No profiler, no model. Prints "CPIDIV" lines and a "RESULT" line.

    CPIDIV_ITERS  loop iterations a case (8 units each; default 64)
    CPIDIV_RISCS  "brisc,ncrisc" (default)
    CPIDIV_JSON   a path for every chip's records (JSON)

Run (a device test): ORRERY_DEVICE_TEST=1 pytest tests/orrery_calib/test_cpidiv_bench.py -s
"""

from __future__ import annotations

import json
import os
import statistics
import traceback

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("ORRERY_DEVICE_TEST") != "1", reason="a device test: set ORRERY_DEVICE_TEST=1"
)
ttnn = pytest.importorskip("ttnn")

from tests.orrery_calib.calib_common import DEVICE_PARAMS_TRACE, MESH_SHAPE  # noqa: E402

KERNEL = "tests/orrery_calib/kernels/cpidiv_bench.cpp"
OPS = ["add", "mul", "div", "divu", "rem", "remu", "lw", "sw", "copy64", "lwloc", "swlw", "swlwfar", "sh", "sb",
       "shld", "mask", "walk", "walk17", "walk18", "walk19", "walk20", "gap21", "gap22", "gap23", "gap24", "gap25",
       "gap26", "gap27", "gap28", "gap29", "gap30", "gap31", "gap32", "gap33", "walk34", "walk35", "walk36",
       "walk37", "walk38", "walk39", "walk40", "walk41", "walk42", "walk43", "walk44", "walk45", "walk46",
       "walk47", "walk48", "walk49", "walk50", "walk51", "walk52", "walk53", "widen16", "move32",
       "lsq56", "lsq57", "lsq58", "lsq59", "lsq60", "lsq61", "lsq62", "lsq63", "prwd64", "prwd65", "prwd66",
       "prwd67", "rq68", "rq69", "rq70", "rq71", "rq72", "rq73", "rq74", "rq75", "rq76", "rq77", "rq78", "rq79",
       "rq80", "rq81", "rq82", "rq83", "rq84", "rq85", "rq86", "rq87", "rq88", "rq89", "rq90", "rq91",
       "rq92", "rq93", "rq94", "rq95", "rq96", "rq97", "rq98", "rq99", "rq100", "rq101", "rq102",
       "rq103", "rq104", "rq105"]
MODES = ["dep", "ind"]
SLOTS = 64  # record slots a RISC (the rows tensor holds 2 x 64)
ITERS = int(os.environ.get("CPIDIV_ITERS", "64"))  # (for the expected values that are sums over the iterations)
M32 = 0xFFFFFFFF


def dividend(bits: int) -> int:
    """A dividend of `bits` bits (its top bit set, the rest a fixed pattern)."""
    return (1 << (bits - 1)) | (0x5A5A5A5A & ((1 << (bits - 1)) - 1))


def neg(v: int) -> int:
    return (-v) & M32


DIVIDEND_BITS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 16, 18, 20, 24, 28, 31, 32)
# (name, op, mode, a, d)
CASES = (
    [("add dep", "add", 0, 0x1234, 3), ("add dep big", "add", 0, 0xDA5A5A5A, 0x5A5A5A5A)]
    + [("add ind", "add", 1, 0x1234, 3)]
    + [("mul dep", "mul", 0, 0x1234, 3), ("mul dep big", "mul", 0, 0xDA5A5A5A, 0x5A5A5A5A)]
    + [("mul ind", "mul", 1, 0x1234, 3)]
    # divu by 3: the dividend's bits
    + [(f"divu a{b}b /3", "divu", 0, dividend(b), 3) for b in DIVIDEND_BITS]
    # divu of a 32-bit dividend: the divisor's bits, and a divisor above the dividend
    + [(f"divu a32b /d{b}b", "divu", 0, dividend(32), dividend(b)) for b in (8, 16, 24, 31)]
    + [("divu a13b /d31b", "divu", 0, dividend(13), dividend(31))]
    # the special cases, and a power of two
    + [("divu a32b /0", "divu", 0, dividend(32), 0), ("divu a32b /1", "divu", 0, dividend(32), 1),
       ("divu a32b /2", "divu", 0, dividend(32), 2), ("divu a13b /8", "divu", 0, dividend(13), 8)]  # fmt: skip
    # signed: the dividend's sign and magnitude
    + [("div a15b /3", "div", 0, dividend(15), 3), ("div -a15b /3", "div", 0, neg(dividend(15)), 3),
       ("div a15b /-3", "div", 0, dividend(15), neg(3)), ("div -2^31 /3", "div", 0, 0x80000000, 3),
       ("div a31b /3", "div", 0, dividend(31), 3), ("div -2^31 /-1", "div", 0, 0x80000000, M32),
       ("div a31b /0", "div", 0, dividend(31), 0)]  # fmt: skip
    + [(f"rem a{b}b /3", "rem", 0, dividend(b), 3) for b in (4, 16, 31)]
    + [(f"remu a{b}b /3", "remu", 0, dividend(b), 3) for b in (4, 16, 32)]
    # independent divides: does the next one wait?
    + [(f"divu ind a{b}b /3", "divu", 1, dividend(b), 3) for b in (4, 16, 32)]
    # loads and stores (a: the offset in the L1 scratch, d: the value the scratch holds / the stores write)
    + [("lw dep", "lw", 0, 0, 0x13572468), ("lw ind", "lw", 1, 0, 0x13572468)]
    + [("sw 2 regions", "sw", 0, 0, 0x2468ACE0), ("sw 8 regions", "sw", 1, 0, 0x2468ACE0)]
    + [("copy64 (1/8 row)", "copy64", 0, 0, 0x55AA33CC)]
    + [("lwloc dep", "lwloc", 0, 0, 0x0F1E2D3C), ("lwloc ind", "lwloc", 1, 0, 0x0F1E2D3C)]
    # a store, then a load of the same word / the same 16-byte region / another region
    + [("sw+lw same word", "swlw", 0, 0, 0x3C3C5A5A), ("sw+lw same region", "swlw", 1, 0, 0x3C3C5A5A),
       ("sw+lw other region", "swlwfar", 0, 0, 0x3C3C5A5A)]  # fmt: skip
    # stores narrower than a word, and a halfword store then a load of it
    + [("sh 1 region", "sh", 0, 0, 0x3C3C5A5A), ("sh 8 regions", "sh", 1, 0, 0x3C3C5A5A),
       ("sb 1 region", "sb", 0, 0, 0x3C3C5A5A),  # (sb 8 regions left out: the 64 record slots)
       ("sh+lhu same half", "shld", 0, 0, 0x3C3C5A5A), ("sh+lw its word", "shld", 1, 0, 0x3C3C5A5A)]  # fmt: skip
)
# CPIDIV_SET=mem: the loads and stores only, with L1 words read through a volatile pointer word by word (each used
# before the next load: the KDA prefill's mask writers' old form, ~17 cycles a word on the device) against 8 loads
# before any use, and the experts op's 0/1 tile walk (dn_ctrl's rec_onehot8: a pick's word, its tile index, a byte
# store; volatile as the op, and plain as the MoE down op's fast form). Without CPIDIV_SET: the default set above.
CASES_MEM = (
    [("add dep", "add", 0, 0x1234, 3), ("add ind", "add", 1, 0x1234, 3)]
    + [("lw dep", "lw", 0, 0, 0x13572468), ("lw ind", "lw", 1, 0, 0x13572468)]
    + [("sw 2 regions", "sw", 0, 0, 0x2468ACE0), ("sw 8 regions", "sw", 1, 0, 0x2468ACE0)]
    + [("sb 1 region", "sb", 0, 0, 0x3C3C5A5A)]
    + [("mask word by word", "mask", 0, 0, 0x13572468), ("mask 8 loads first", "mask", 1, 0, 0x13572468)]
    + [("walk volatile", "walk", 0, 0, 0x12340000), ("walk plain", "walk", 1, 0, 0x12340000)]
)
# CPIDIV_SET=walk: the 0/1 tile walk's pick in inline assembly and four variants each changing one thing (the kernel's
# walk18 .. walk20: W0 as compiled, W1 no store, W2 an add for the mul, W3 no load, W4 the store to a fixed address),
# against the compiled walk (the mem set's) and the lw / mul / add references
CASES_WALK = (
    [("add dep", "add", 0, 0x1234, 3), ("mul dep", "mul", 0, 0x1234, 3), ("lw dep", "lw", 0, 0, 0x13572468)]
    + [("walk volatile", "walk", 0, 0, 0x12340000)]
    + [("W0 pick as compiled", "walk18", 0, 0, 0x12340000), ("W1 no store", "walk18", 1, 0, 0x12340000),
       ("W2 add for mul", "walk19", 0, 0, 0x12340000), ("W3 no load", "walk19", 1, 0, 0x12340000),
       ("W4 store fixed addr", "walk20", 0, 0, 0x12340000)]  # fmt: skip
)
if os.environ.get("CPIDIV_SET", "") == "mem":
    CASES = CASES_MEM
if os.environ.get("CPIDIV_SET", "") == "walk":
    CASES = CASES_WALK
# CPIDIV_SET=gap: what follows a mul or a store (the kernel's gap21 .. gap28): a mul (or an add) then K = 0..3
# independent addis then its result used; a byte store (the same byte / a new region a unit) then K addis then an
# independent load and its use
CASES_GAP = (
    [(f"mul +{k} addi, use", f"gap{21 + k}", 0, 0x1234, 3) for k in range(4)]
    + [(f"add +{k} addi, use", f"gap{21 + k}", 1, 0x1234, 3) for k in range(4)]
    + [(f"sb same +{k} addi, lw", f"gap{25 + k}", 0, 0, 0x13572468) for k in range(4)]
    + [(f"sb new +{k} addi, lw", f"gap{25 + k}", 1, 0, 0x13572468) for k in range(4)]
    + [("lw dep", "lw", 0, 0, 0x13572468), ("mul dep", "mul", 0, 0x1234, 3)]
)
if os.environ.get("CPIDIV_SET", "") == "gap":
    CASES = CASES_GAP
# CPIDIV_SET=gap2: the gap set's byte store to a new region then K addis then a load, at K = 4 / 5 / 6 / 8 / 12, and
# word stores to a new region at K = 0 / 1 / 2 / 4 (the kernel's gap29 .. gap33)
CASES_GAP2 = (
    [("sb new +1 addi, lw", "gap26", 1, 0, 0x13572468), ("sb new +0 addi, lw", "gap25", 1, 0, 0x13572468)]
    + [(f"sb new +{k} addi, lw", f"gap{29 + i}", 0, 0, 0x13572468) for i, k in enumerate((4, 5, 6, 8, 12))]
    + [(f"sw new +{k} addi, lw", f"gap{29 + i}", 1, 0, 0x13572468) for i, k in enumerate((0, 1, 2, 4))]
    + [("lw dep", "lw", 0, 0, 0x13572468)]
)
if os.environ.get("CPIDIV_SET", "") == "gap2":
    CASES = CASES_GAP2
# CPIDIV_SET=walk2: the walk set's W0 / W2 / W4 again with the two W2 changes apart (walk34: mode 0 the mul with the
# store at tile + 1152 + k, mode 1 the add with the store at tile + 64 + k)
CASES_WALK2 = (
    [("W0 pick as compiled", "walk18", 0, 0, 0x12340000), ("W2 add for mul", "walk19", 0, 0, 0x12340000),
     ("W4 store fixed addr", "walk20", 0, 0, 0x12340000)]  # fmt: skip
    + [("W5 mul, store +1152", "walk34", 0, 0, 0x12340000), ("W6 add, store +64", "walk34", 1, 0, 0x12340000)]
    + [("W1 no store", "walk18", 1, 0, 0x12340000), ("lw dep", "lw", 0, 0, 0x13572468)]
)
# CPIDIV_SET=widen: the KDA prepare reader's widen_row and move_row32 (decode_prepare's PR-S-WD / PR-S-MV), next to
# copy64
CASES_WIDEN = (
    ("copy64 (1/8 row)", "copy64", 0, 0, 0x55AA33CC),
    ("widen16 (1/8 call)", "widen16", 0, 0, 0x55AA33CC),
    ("move32 (1/8 call)", "move32", 0, 0, 0x55AA33CC),
)
if os.environ.get("CPIDIV_SET", "") == "widen":
    CASES = CASES_WIDEN
# CPIDIV_SET=lsq: the store queue around a row move in inline assembly (the kernel's lq_* forms): L8 = the row's 8 words
# loaded, S8 = stored (2 filled 16-byte regions), Nk = k nops; S7 .. S4 leave the second region part filled or empty,
# S3+1 two regions part filled, far 8 regions 32 B apart, S8 L8 the stores (of d) first; with move32 / widen16 / copy64
# (compiled) beside them. Run at two CPIDIV_ITERS (the difference an iteration: the case's fixed part cancels). A unit =
# 1 / 8 of an iteration.
CASES_LSQ = (
    [("L8 S8", "lsq56", 0, 0, 0x55AA33CC), ("L8 S8 N2", "lsq56", 1, 0, 0x55AA33CC)]
    + [("L8 S8 N4", "lsq57", 0, 0, 0x55AA33CC), ("L8 S8 N6", "lsq57", 1, 0, 0x55AA33CC)]
    + [("L8 S8 N10", "lsq58", 0, 0, 0x55AA33CC), ("L8 N8 S8", "lsq58", 1, 0, 0x55AA33CC)]
    + [("L8 S7", "lsq59", 0, 0, 0x55AA33CC), ("L8 S6", "lsq59", 1, 0, 0x55AA33CC)]
    + [("L8 S5", "lsq60", 0, 0, 0x55AA33CC), ("L8 S4", "lsq60", 1, 0, 0x55AA33CC)]
    + [("L8 S3+1", "lsq61", 0, 0, 0x55AA33CC), ("L16 S8", "lsq61", 1, 0, 0x55AA33CC)]
    + [("L8 S8 far", "lsq62", 0, 0, 0x55AA33CC), ("S8 L8", "lsq62", 1, 0, 0x55AA33CC)]
    + [("L4 S8", "lsq63", 0, 0, 0x55AA33CC), ("L8 S16", "lsq63", 1, 0, 0x55AA33CC)]
    + list(CASES_WIDEN)
)
if os.environ.get("CPIDIV_SET", "") == "lsq":
    CASES = CASES_LSQ
# CPIDIV_SET=prwd: decode_prepare's widen loop (PR-S-WD) with the captured binary's 63 instructions as they are (the
# kernel's pw_* forms): as is with the loop at 16 bytes past a 64-byte line (the binary's), 0, 32 and 48; the lambda's
# two captures loaded from L1 in place of the local RAM, or not loaded (mv); the mul as a slli; both. An iteration = the
# zone's 2 x 32 turns, a unit = 8 turns. With widen16 (compiled) and L8 S8 beside them.
CASES_PRWD = (
    [("PW as is +16", "prwd64", 0, 0, 0x55AA33CC), ("PW as is +0", "prwd64", 1, 0, 0x55AA33CC),
     ("PW caps in L1", "prwd65", 0, 0, 0x55AA33CC), ("PW caps no load", "prwd65", 1, 0, 0x55AA33CC),
     ("PW mul as slli", "prwd66", 0, 0, 0x55AA33CC), ("PW no load no mul", "prwd66", 1, 0, 0x55AA33CC),
     ("PW as is +32", "prwd67", 0, 0, 0x55AA33CC), ("PW as is +48", "prwd67", 1, 0, 0x55AA33CC)]
    + [("widen16 (1/8 call)", "widen16", 0, 0, 0x55AA33CC), ("L8 S8", "lsq56", 0, 0, 0x55AA33CC)]
)
if os.environ.get("CPIDIV_SET", "") == "prwd":
    CASES = CASES_PRWD
# CPIDIV_SET=rq: how far a core runs ahead of a load not yet back (the kernel's rq_*): a unit = a load to its own
# register then K independent addis, K = 0 .. 12, from L1 (dep) or the local RAM (ind); two loads then K addis (rq76)
RQ_K = (0, 1, 2, 3, 4, 6, 8, 12)
CASES_RQ = (
    [(f"L1 load + {k} addi", f"rq{68 + i}", 0, 0, 0x13572468) for i, k in enumerate(RQ_K)]
    + [(f"local load + {k} addi", f"rq{68 + i}", 1, 0, 0x13572468) for i, k in enumerate(RQ_K) if k in (0, 2, 3, 6)]
    + [("2 L1 loads + 2 addi", "rq76", 0, 0, 0x13572468), ("2 L1 loads + 6 addi", "rq76", 1, 0, 0x13572468)]
    + [("lw ind", "lw", 1, 0, 0x13572468), ("lw dep", "lw", 0, 0, 0x13572468), ("add ind", "add", 1, 0x1234, 3)]
)
if os.environ.get("CPIDIV_SET", "") == "rq":
    CASES = CASES_RQ
# CPIDIV_SET=rq2: the rq set's step between K 6 and 8: K 5 / 7 / 9 / 10 (rq77..rq80), the local RAM's K 8 / 12, and K 0
# / 2 / 6 with a 64-nop tail after the 8 units (rq81..rq83: the body past 256 bytes, the loads' spacing as K's), each
# from L1 and the local RAM; the rq set's K 6 / 8 as controls
RQ2_K = {"rq77": 5, "rq78": 7, "rq79": 9, "rq80": 10, "rq81": 0, "rq82": 2, "rq83": 6}
CASES_RQ2 = (
    [(f"L1 load + {k} addi", op, 0, 0, 0x13572468) for op, k in RQ2_K.items() if op <= "rq80"]
    + [(f"local load + {k} addi", f"rq{68 + i}", 1, 0, 0x13572468) for i, k in enumerate(RQ_K) if k in (8, 12)]
    + [(f"{src} load + {k} addi + 64 nop", op, m, 0, 0x13572468) for op, k in RQ2_K.items() if op >= "rq81"
       for m, src in ((0, "L1"), (1, "local"))]
    + [(f"L1 load + {k} addi", f"rq{68 + i}", 0, 0, 0x13572468) for i, k in enumerate(RQ_K) if k in (6, 8)]
)
if os.environ.get("CPIDIV_SET", "") == "rq2":
    CASES = CASES_RQ2
# CPIDIV_SET=rq3: does a load hold its place in the retire order once its value is read: a load then 8 ALU instructions
# with the load read at position j (rq84 .. rq86), two loads back to back (the same 16-byte group or another line; rq87
# .. rq89), and dn_ctrl's 0/1 tile pick as the op's binary has it and three variants (rq90 / rq91); the rq set's K 4 / 8
# and two loads + 6, lw ind / dep as controls
CASES_RQ3 = [
    ("L1 load read at 1 of 8", "rq84", 0, 0, 0x13572468), ("L1 load read at 3 of 8", "rq84", 1, 0, 0x13572468),
    ("L1 load read at 5 of 8", "rq85", 0, 0, 0x13572468), ("L1 load read at 7 of 8", "rq85", 1, 0, 0x13572468),
    ("L1 load read at 9 (8 + 1)", "rq86", 0, 0, 0x13572468), ("L1 lhu read at 5 of 8", "rq86", 1, 0, 0x13572468),
    ("2 loads same grp, 1st read", "rq87", 0, 0, 0x13572468), ("2 loads far, 1st read", "rq87", 1, 0, 0x13572468),
    ("2 loads same grp, both read", "rq88", 0, 0, 0x13572468), ("2 loads far, both read", "rq88", 1, 0, 0x13572468),
    ("2 loads same grp, none read", "rq89", 0, 0, 0x13572468), ("2 loads far, none read", "rq89", 1, 0, 0x13572468),
    ("pick as compiled", "rq90", 0, 0, 0x13572468), ("pick, read right after", "rq90", 1, 0, 0x13572468),
    ("pick, no store", "rq91", 0, 0, 0x13572468), ("pick, no load", "rq91", 1, 0, 0x13572468),
    ("L1 load + 4 addi", "rq72", 0, 0, 0x13572468), ("L1 load + 8 addi", "rq74", 0, 0, 0x13572468),
    ("2 L1 loads + 6 addi", "rq76", 1, 0, 0x13572468), ("lw ind", "lw", 1, 0, 0x13572468),
    ("lw dep", "lw", 0, 0, 0x13572468),
]
if os.environ.get("CPIDIV_SET", "") == "rq3":
    CASES = CASES_RQ3
# CPIDIV_SET=rq4: decode_prepare's widen loop as a captured 32-chip decode step has it (.L39: 8 L1 loads among the
# address's ALU ops, 16 stores; a unit = 8 turns) as compiled / the stores as nops / the loads as addis / the 8 loads
# first, an earlier build's loop (prwd) beside it; L1 load bursts (loads +64 apart, 8 units a call): 3 / 4 loads + 8
# addis none read, 2 loads with the second read at j 3 / the first at j 7, 2 loads + 4 addis none read / the first read
# at j 1, 1 load + 4 addis read at j 1, 4 loads + 4 addis none read; a load of the next word a unit (+ 8 addis / read at
# j 5) against the rq .. rq3 sets' one word; dn_ctrl's pick without its store on one word (rq3's: words in turn); rq3's
# 2 loads none read / first read, K 4 / 8 and lw ind / dep as controls
CASES_RQ4 = [
    ("PS as compiled", "rq92", 0, 0, 0x13572468), ("PS stores as nops", "rq92", 1, 0, 0x13572468),
    ("PS loads as addis", "rq93", 0, 0, 0x13572468), ("PS 8 loads first", "rq93", 1, 0, 0x13572468),
    ("PW as is +16", "prwd64", 0, 0, 0x13572468),
    ("3 loads + 8, none read", "rq94", 0, 0, 0x13572468), ("4 loads + 8, none read", "rq94", 1, 0, 0x13572468),
    ("2 loads, 2nd read at j3", "rq95", 0, 0, 0x13572468), ("2 loads, 1st read at j7", "rq95", 1, 0, 0x13572468),
    ("2 loads + 4, none read", "rq96", 0, 0, 0x13572468), ("2 loads + 4, 1st at j1", "rq96", 1, 0, 0x13572468),
    ("1 load + 4, read at j1", "rq97", 0, 0, 0x13572468), ("4 loads + 4, none read", "rq97", 1, 0, 0x13572468),
    ("2 loads far, none read", "rq89", 1, 0, 0x13572468), ("2 loads far, 1st read", "rq87", 1, 0, 0x13572468),
    ("L1 load + 8 addi", "rq74", 0, 0, 0x13572468), ("L1 load + 4 addi", "rq72", 0, 0, 0x13572468),
    ("load + 8, words in turn", "rq98", 0, 0, 0x13572468), ("read at 5, words in turn", "rq98", 1, 0, 0x13572468),
    ("pick no store, same word", "rq99", 0, 0, 0x13572468), ("pick, no store", "rq91", 0, 0, 0x13572468),
    ("lw ind", "lw", 1, 0, 0x13572468), ("lw dep", "lw", 0, 0, 0x13572468),
]
if os.environ.get("CPIDIV_SET", "") == "rq4":
    CASES = CASES_RQ4
# CPIDIV_SET=rq5: decode_prepare's reader code outside the widen loop as a captured 32-chip decode step has it: the
# rejected users' row move (.L34 + .L33, a unit = one turn of 16 L1 loads then 16 stores and the frame loads) as
# compiled / its stores as nops / its row loads as addis / its frame loads as addis, and the history copies' NoC read
# issue (.L59 + .L57 + .L58, a unit = one list entry, 1.75 issues of 1 KB / 768 B / 256 B from this core's L1 to its L1,
# then the read barrier each call) / the same code with 64-byte reads, one an entry; the widen loop as compiled (rq92
# mode 0) beside them
CASES_RQ5 = [
    ("PS as compiled", "rq92", 0, 0, 0x13572468),
    ("MV as compiled", "rq100", 0, 0, 0x13572468), ("MV stores as nops", "rq100", 1, 0, 0x13572468),
    ("MV loads as addis", "rq101", 0, 0, 0x13572468), ("MV frame lw as li", "rq101", 1, 0, 0x13572468),
    ("HC as compiled", "rq102", 0, 0, 0x13572468), ("HC 64 B, one an entry", "rq102", 1, 0, 0x13572468),
]
if os.environ.get("CPIDIV_SET", "") == "rq5":
    CASES = CASES_RQ5
# CPIDIV_SET=wq: the mHC stream write reader's make_wq loop as a captured 32-chip decode step has it
# (reader_mhc_stream_write ncrisc: an outer turn of 19 instructions and 4 inner turns of 43, 5 L1 loads, 2 words and a
# half stored a turn; a unit = one outer turn) as compiled / the loads as addis / the stores as nops / the half store
# alone as a nop / the inner loop at 0 mod 64 / the first two loads one instruction apart; decode_prepare's widen loop
# (rq92) and lw ind / dep as controls
CASES_WQ = [
    ("WQ as compiled", "rq103", 0, 0, 0x13572468), ("WQ loads as addis", "rq103", 1, 0, 0x13572468),
    ("WQ stores as nops", "rq104", 0, 0, 0x13572468), ("WQ half store a nop", "rq104", 1, 0, 0x13572468),
    ("WQ inner at 0 mod 64", "rq105", 0, 0, 0x13572468), ("WQ load pair split", "rq105", 1, 0, 0x13572468),
    ("PS as compiled", "rq92", 0, 0, 0x13572468),
    ("lw ind", "lw", 1, 0, 0x13572468), ("lw dep", "lw", 0, 0, 0x13572468),
]
if os.environ.get("CPIDIV_SET", "") == "wq":
    CASES = CASES_WQ
if os.environ.get("CPIDIV_ONLY", ""):  # (a subset of the set's cases by their op names, e.g. "rq100,rq101")
    CASES = [c for c in CASES if c[1] in os.environ["CPIDIV_ONLY"].split(",")]
if os.environ.get("CPIDIV_SET", "") == "walk2":
    CASES = CASES_WALK2
# CPIDIV_SET=walk3: the mul with its operand made G = 0 / 1 / 2 instructions before or from a load chain (mode 1 an add:
# the reference), and byte stores 8 a group of 16 bytes / the same byte / a new group, each followed by a load, or with
# the walk's spacing and no load (the kernel's walk35 .. walk40)
CASES_WALK3 = (
    [(f"mul opnd +{g}", f"walk{35 + g}", 0, 0x1234, 3) for g in range(3)]
    + [(f"add opnd +{g}", f"walk{35 + g}", 1, 0x1234, 3) for g in range(3)]
    + [("mul from lw", "walk38", 0, 0, 0x13572468), ("add from lw", "walk38", 1, 0, 0x13572468)]
    + [("sb grp bytes, lw", "walk39", 0, 0, 0x13572468), ("sb same byte, lw", "walk39", 1, 0, 0x13572468)]
    + [("sb new grp, lw", "walk40", 0, 0, 0x13572468), ("sb grp bytes, 10", "walk40", 1, 0, 0x13572468)]
    + [("W0 pick as compiled", "walk18", 0, 0, 0x12340000), ("W1 no store", "walk18", 1, 0, 0x12340000)]
    + [("add dep", "add", 0, 0x1234, 3), ("lw dep", "lw", 0, 0, 0x13572468)]
)
if os.environ.get("CPIDIV_SET", "") == "walk3":
    CASES = CASES_WALK3
# CPIDIV_SET=walk4: walk3's store then load with the store's period (K addis after the use) and its gap to the load (G
# addis) apart (the kernel's walk41 .. walk46)
CASES_WALK4 = (
    [(f"sb same G0 K{k}", f"walk{41 + i // 2}", i % 2, 0, 0x13572468) for i, k in enumerate((0, 2, 4, 6, 8, 10))]
    + [("sb grp G0 K0", "walk44", 0, 0, 0x13572468), ("sb grp G0 K4", "walk44", 1, 0, 0x13572468)]
    + [("sb same G1 K7", "walk45", 0, 0, 0x13572468), ("sb same G2 K6", "walk45", 1, 0, 0x13572468)]
    + [("sb same G4 K4", "walk46", 0, 0, 0x13572468), ("sb same G6 K2", "walk46", 1, 0, 0x13572468)]
    + [("sb grp bytes, lw", "walk39", 0, 0, 0x13572468), ("sb new grp, lw", "walk40", 0, 0, 0x13572468)]
    + [("add dep", "add", 0, 0x1234, 3), ("lw dep", "lw", 0, 0, 0x13572468)]
)
if os.environ.get("CPIDIV_SET", "") == "walk4":
    CASES = CASES_WALK4
# CPIDIV_SET=walk5: the 0/1 tile walk with a token of its own a pick, as dn_ctrl's rec_onehot8 (each pick's byte in
# another 16-byte group; the mem / walk sets' picks were all token 0, one group): the kernel's walk47 .. walk49 (tokens
# d + 3 k, or d + 17 k over 4 tile rows), with the mem / walk sets' forms (token 0) beside them
CASES_WALK5 = (
    [("walk tok v S3", "walk47", 0, 0, 0x12340000), ("walk tok p S3", "walk47", 1, 0, 0x12340000)]
    + [("W0 tok S3", "walk48", 0, 0, 0x12340000), ("W2 tok S3", "walk48", 1, 0, 0x12340000)]
    + [("W0 tok S17", "walk49", 0, 0, 0x12340000), ("walk tok v S17", "walk49", 1, 0, 0x12340000)]
    + [("walk volatile", "walk", 0, 0, 0x12340000), ("walk plain", "walk", 1, 0, 0x12340000)]
    + [("W0 pick as compiled", "walk18", 0, 0, 0x12340000), ("W2 add for mul", "walk19", 0, 0, 0x12340000)]
    + [("sb new grp, lw", "walk40", 0, 0, 0x13572468), ("mul opnd +2", "walk37", 0, 0x1234, 3)]
    + [("add dep", "add", 0, 0x1234, 3), ("lw dep", "lw", 0, 0, 0x13572468)]
)
if os.environ.get("CPIDIV_SET", "") == "walk5":
    CASES = CASES_WALK5
# CPIDIV_SET=walk6: dn_ctrl's 0/1 tile build per item with the op's own code (the kernel's w6 namespace: packed_unit,
# rec_unit_picks, rec_onehot8 from moe_decode_experts_common.hpp) on records made in L1: walk50 = DC-BW (G slots: the
# unit of item i - 2 cleared, item i's set), walk51 = DC-BM (G slots' row marks), both with 2 records (64 tokens a row);
# walk52 / walk53 the same with 4. a = G, d = the picks a unit, mode 1: a unit's picks split over the records. A unit of
# the case is an item: its per-call cost (fixed + a pick) against G and d.
CASES_WALK6 = (
    [(f"BW G{g} p{p}", "walk50", 0, g, p) for g in (1, 8) for p in (0, 1, 4, 16, 32)]
    + [(f"BW G8 p{p} split", "walk50", 1, 8, p) for p in (4, 16, 32)]
    + [(f"BW G4 p{p}", "walk50", 0, 4, p) for p in (8, 32)]
    + [(f"BM G{g} p{p}", "walk51", 0, g, p) for g in (1, 8) for p in (1, 16, 32)]
    + [("BM G8 p32 split", "walk51", 1, 8, 32)]
    + [(f"BW r4 G8 p{p} split", "walk52", 1, 8, p) for p in (4, 32)]
    + [("add dep", "add", 0, 0x1234, 3), ("lw dep", "lw", 0, 0, 0x13572468)]
)
if os.environ.get("CPIDIV_SET", "") == "walk6":
    CASES = CASES_WALK6
assert len(CASES) <= SLOTS


def s32(v: int) -> int:
    return v - (1 << 32) if v & 0x80000000 else v


def expected(op: str, mode: int, a: int, d: int) -> int:
    """The kernel's result for a case: the op's value (dep), 0 (ind: equal values xor'ed), d (sw, copy64)."""
    if op in ("lw", "lwloc"):
        return d if mode == 0 else 0
    if op in ("rq84", "rq85", "rq86", "rq87", "rq88", "rq89", "rq90", "rq91", "rq92", "rq93", "rq94", "rq95", "rq96",
              "rq97", "rq98", "rq99", "rq100", "rq101", "rq102", "rq103", "rq104", "rq105"):  # (rq3 .. wq: the timing only)
        return None
    if op.startswith("rq"):  # (rq, rq2: the addis' count, 8 a call x K x iters; rq76 two loads a unit, K 2 / 6)
        k = (2, 6)[mode] if op == "rq76" else RQ2_K[op] if op in RQ2_K else RQ_K[int(op[2:]) - 68]
        return (8 * k * ITERS) & M32
    if op == "widen16" or op.startswith("prwd"):  # (widen / prwd: the widened row's first word, d's low half shifted up)
        return (d << 16) & M32
    if op in ("sw", "copy64", "swlw", "swlwfar", "move32") or op.startswith("lsq"):  # (lsq: the row's first word)
        return d
    if op == "sh":  # (the scratch's first word: its two halves d's low half (one region), or as it was (8 regions))
        return (d & 0xFFFF) * 0x10001 if mode == 0 else d
    if op == "sb":
        return (d & 0xFF) * 0x01010101 if mode == 0 else d
    if op == "mask":  # (the scratch's first word ANDed with 0xFFFF0000, kept by the later iterations)
        return d & 0xFFFF0000
    if op in ("walk50", "walk51", "walk52", "walk53"):  # (walk6: the tiles' / marks' word, not checked: the timing only)
        return None
    if op in ("walk47", "walk48", "walk49"):  # (walk5: the word pick 0 writes, zeroed first: its byte 0x40)
        return 0x40
    if op == "walk":  # (token d & 0xffff = 0: the tile's first mantissa word, picks 0..3's bytes 0x40)
        return 0x40404040
    if op.startswith("gap"):  # (gap, gap2: the sum over 8 x iters units of the op's result (mul / add) or the loaded word)
        k = int(op[3:])
        if k <= 24:
            val = (a * d) if mode == 0 else (a + d)
        elif k >= 29:
            val = d
        else:
            val = d
        return (val * 8 * ITERS) & M32
    if op in ("walk35", "walk36", "walk37"):  # (walk3: 8 x iters units of (a + 1) * d or (a + 1) + d)
        return ((((a + 1) * d) if mode == 0 else (a + 1 + d)) * 8 * ITERS) & M32
    if op == "walk38":  # (walk3: the loaded word d & 2047 times / plus 1088)
        return ((((d & 2047) * 1088) if mode == 0 else ((d & 2047) + 1088)) * 8 * ITERS) & M32
    if op in ("walk41", "walk42", "walk43", "walk44", "walk45", "walk46"):  # (walk4: the loaded word d, 8 x iters)
        return (d * 8 * ITERS) & M32
    if op == "walk39" or (op, mode) == ("walk40", 0):  # (walk3: the loaded word d, 8 x iters)
        return (d * 8 * ITERS) & M32
    if op == "walk40":  # (walk3 mode 1: no load: acc stays 0)
        return 0
    if op == "walk34":  # (walk2: the stored bytes' word at tile + 1152 / tile + 64)
        return 0x40404040
    if op in ("walk18", "walk19", "walk20"):  # (walk: W1 the xor of 8 x iters equal addresses: 0; W2 the bytes at 1088 on)
        return 0 if (op, mode) == ("walk18", 1) else 0x40404040
    if op == "shld":  # (lhu: d's low half; lw: the word, its low half d's: d)
        return d & 0xFFFF if mode == 0 else d
    return rv(op, a, d) if mode == 0 else 0


def rv(op: str, a: int, d: int) -> int:
    """The RISC-V M extension's result (32 bits)."""
    if op == "add":
        return (a + d) & M32
    if op == "mul":
        return (a * d) & M32
    if op in ("divu", "remu"):
        if d == 0:
            return M32 if op == "divu" else a
        return (a // d) if op == "divu" else (a % d)
    sa, sd = s32(a), s32(d)
    if sd == 0:
        return M32 if op == "div" else a
    if sa == -(1 << 31) and sd == -1:
        return 0x80000000 if op == "div" else 0
    q = abs(sa) // abs(sd) * (1 if (sa < 0) == (sd < 0) else -1)  # toward zero
    return (q if op == "div" else sa - q * sd) & M32


def program(res, risc: str, iters: int, key: int):
    core = ttnn.CoreCoord(0, 0)
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    # (CPIDIV_BOTH: risc "both" = one program with the BRISC and NCRISC kernels together, risc args 2 / 3, so that
    # their L1 loads and stores overlap as a reader's and a writer's do in an op)
    kernels = []
    # (CPIDIV_PARTNER: risc "~K" = BRISC timing the cases (risc arg 4 + K) with NCRISC running partner K (16 + K) on
    # the same core: 0 an L1 poll behind a fence, 1 without it, 2 an NIU register poll, 3 NoC writes of its L1 to its
    # own L1, 4 NoC reads from DRAM into its L1; the kernel's partner())
    partner = int(risc[1:]) if risc.startswith("~") else None
    for r in (("brisc", "ncrisc") if risc == "both" or partner is not None else (risc,)):
        base = 0 if r == "brisc" else SLOTS
        rcode = (0 if r == "brisc" else 1) + (2 if risc == "both" else 0)
        if partner is not None:
            rcode = 4 + partner if r == "brisc" else 16 + partner
        args = [res.buffer_address(), base, rcode, iters, len(CASES)]
        for _, op, mode, a, d in CASES:
            args += [OPS.index(op), mode, a, d]
        rt = ttnn.RuntimeArgs()
        rt[0][0] = args
        config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0 if r == "brisc" else ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0 if r == "brisc" else ttnn.NOC.NOC_1,
        )
        kernels.append(ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            core_ranges=cr,
            compile_time_args=[0, key],  # (a program a RISC: generic_op's cache does not see the runtime args)
            runtime_args=rt,
            config=config,
        ))
    cbs = [
        ttnn.CBDescriptor(
            # the records, then the loads' and stores' scratch (walk6's: 64 KB more, its records, lists and tiles)
            total_size=2 * SLOTS * 64 + 8192 + (65536 if os.environ.get("CPIDIV_SET", "") in ("walk6", "prwd", "rq4", "rq5") else 0),
            core_ranges=cr,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
        )
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS_TRACE], indirect=True)
def test_cpidiv_bench(mesh_device):
    try:
        bench(mesh_device)
    except Exception as e:
        print(f"SOFT-FAIL\n{traceback.format_exc()}", flush=True)
        if "timeout" in str(e).lower():  # (a device timeout fails the test)
            raise


def bench(mesh):
    iters = int(os.environ.get("CPIDIV_ITERS", "64"))
    riscs = os.environ.get("CPIDIV_RISCS", "brisc,ncrisc").split(",")
    if os.environ.get("CPIDIV_BOTH", "") == "1":  # (then the two together, recorded as "brisc+" / "ncrisc+")
        riscs = riscs + ["both"]
    # (CPIDIV_PARTNER=0,1,.. then BRISC with each partner on NCRISC, recorded as "brisc~K")
    riscs = riscs + [f"~{k}" for k in os.environ.get("CPIDIV_PARTNER", "").split(",") if k != ""]
    assert mesh.dram_grid_size().x == 8
    dram = ttnn.DRAM_MEMORY_CONFIG
    rm = ttnn.ROW_MAJOR_LAYOUT
    res = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 2 * SLOTS, 16]), ttnn.uint32, rm, mesh, dram)
    dummy = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 16]), ttnn.uint32, rm, mesh, dram)
    units = 8 * iters
    print(f"CPIDIV {len(CASES)} cases, {iters} iterations x 8 units a case, RISCs {riscs}, "
          f"{mesh.get_num_devices()} chips, one core (logical 0, 0) each", flush=True)  # fmt: skip
    out = {"iters": iters, "units": units, "cases": [list(c) for c in CASES], "riscs": {}}
    bad_total = 0
    for i, prisc in enumerate(riscs):
        ttnn.generic_op([dummy, res], program(res, prisc, iters, 1 + i))
        ttnn.synchronize_device(mesh)
        for risc in (("brisc+", "ncrisc+") if prisc == "both" else (f"brisc{prisc}",) if prisc.startswith("~") else (prisc,)):
            base = 0 if risc.startswith("brisc") else SLOTS
            chips = []
            for chip in ttnn.get_device_tensors(res):
                rec = (ttnn.to_torch(chip).to(torch.int64)[0, 0] & M32).tolist()
                chips.append(rec[base : base + len(CASES)])
            rows = []
            for c, (name, op, mode, a, d) in enumerate(CASES):
                recs = [ch[c] for ch in chips]
                ok_magic = all(r[0] == ((0xC0D1 << 16) | c) for r in recs)
                warm = [r[7] / units for r in recs]
                cold = [r[6] / units for r in recs]
                want = expected(op, mode, a, d)
                bad = 0 if want is None else sum(1 for r in recs if r[8] != want)
                bad_total += bad + (0 if ok_magic else 1)
                rows.append({"name": name, "op": op, "mode": MODES[mode], "a": a, "d": d,
                             "unit_warm": warm, "unit_cold": cold, "value_bad": bad, "magic_ok": ok_magic})  # fmt: skip
            add_unit = statistics.median(rows[0]["unit_warm"])
            for r in rows:
                med = statistics.median(r["unit_warm"])
                own = f"op {med - add_unit + 1:6.2f}" if r["mode"] == "dep" else " " * 9
                lo, hi, cold = min(r["unit_warm"]), max(r["unit_warm"]), statistics.median(r["unit_cold"])
                value = "ok" if r["value_bad"] == 0 and r["magic_ok"] else f"BAD {r['value_bad']}"
                print(f"CPIDIV {risc:6s} {r['name']:18s} a {r['a']:#010x} d {r['d']:#010x}: unit {med:7.3f} cycles "
                      f"({lo:.3f}..{hi:.3f}; cold {cold:.3f})  {own}  value {value}", flush=True)  # fmt: skip
                r["unit_med"] = med
            out["riscs"][risc] = {"add_unit": add_unit, "rows": rows}
            divu = [(r["name"], r["unit_med"] - add_unit + 1) for r in rows if r["op"] == "divu" and r["mode"] == "dep"]
            print(f"CPIDIV {risc} divu by the dividend's bits (op cycles): "
                  + ", ".join(f"{n.split()[1]}{n.split()[2]} {v:.1f}" for n, v in divu), flush=True)  # fmt: skip
    path = os.environ.get("CPIDIV_JSON")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"RESULT cpidiv: {len(riscs)} RISCs x {len(CASES)} cases on {mesh.get_num_devices()} chips; "
          f"bad values / records {bad_total}", flush=True)  # fmt: skip
    for t in (res, dummy):
        ttnn.deallocate(t)
