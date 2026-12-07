// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The RISC-V integer op cost probe (tests/test_cpidiv_bench.py; orrery's cpi.div / cpi.mul).
// One RISC runs the cases in turn. A case: `iters` loop iterations of 8 units of one op
// (add, mul, div, divu, rem, remu), timed on the chip's wall clock (RISCV_DEBUG_REG_WALL_CLOCK_L, AI clock cycles):
//   dep (mode 0): op q, a, d; xor z, q, q; add a, a, z   (the next op waits for this one's result: its latency; a and
//                 d stay the same, z is 0)
//   ind (mode 1): op q_k, a, d for k = 0..3, twice      (no dependence between them: what the op holds the pipe for)
// Each case runs twice (the first warms the instruction cache) and writes a record of 16 words to L1 (CB `cb`, at
// 64 x (base + case)) and to page base + case of the DRAM rows `out` (64-byte pages over the 8 banks):
//   0 magic 0xC0D1 << 16 | case, 1 op, 2 mode, 3 a, 4 d, 5 iters, 6 cycles cold, 7 cycles warm, 8 the result (dep: the
//   last q; ind: q0 ^ q1 ^ q2 ^ q3), 9 risc, 10 x, 11 y (this core's NoC 0 coordinates), 12-15 0.
// The loads and stores (orrery's L1 load latency 8 on an L0 miss, 2 to the core's local RAM, and the
// store queue's coalescing: one store a cycle into a 16-byte region, else one coalesced store every 5 cycles):
//   lw (op 6)      dep: lw q, 0(a); xor z, q, q; add a, a, z (the load's latency); ind: 8 loads to 8 registers
//                  from 8 words in turn (how many are in flight). a = the L1 scratch + the case's a.
//   sw (op 7)      8 stores of d: mode 0 to 8 consecutive words (2 regions of 16 bytes), mode 1 32 bytes apart (8
//                  regions)
//   copy64 (op 8)  one 64-byte row moved (16 loads, then 16 stores, as the KDA prepare reader's move_row64) an
//                  iteration (a unit is 1 / 8 of a row)
//   lwloc (op 9)   lw's two modes from the core's local RAM (a buffer on the stack)
//   swlw (op 10)   a store, then a load that depends on nothing but waits for the store's data or not:
//                  sw d, 0(a); lw q, X(a); xor z, q, q; add a, a, z, with X = 0 (mode 0: the same word), 4 (mode 1:
//                  the same 16-byte region); op 11 mode 0: X = 32 (another region, the control). Whether the core hands
//                  a stored word to a load at once or the load waits for the store to drain (orrery's rv_lsu
//                  store queue)
//   sh (op 12)     8 halfword stores of d: mode 0 to 8 consecutive halfwords (one 16-byte region), mode 1 32 bytes
//                  apart (8 regions): an L1 store narrower than a word (the experts op's unit lists, rec_units, write
//                  uint16s: does the L1 read, merge and write back the word?)
//   sb (op 13)     the same with byte stores (mode 0: 8 consecutive bytes)
//   shld (op 14)   a halfword store, then a load of it: mode 0 lhu of the same halfword, mode 1 lw of its word;
//                  the load's result xor'ed into the address (as swlw)
// The scratch's words (and the local buffer's) hold d before each case; the result is the value loaded (lw dep,
// lwloc dep), 0 (ind: 8 equal values xor'ed), the scratch's first word (sw: d) or the moved row's first word (copy64).
// The ops are inline assembly (copy64: the reader's C++ loop), so the compiler neither folds nor reorders them, and
// the orrery run of the same binary executes the same instructions.
// Runtime args: out, base, risc, iters, n cases, then 4 words a case: op, mode, a, d. Compile-time args: cb, a key.
// CB `cb`: 16 KB, the records in its first 8 KB, the scratch after them (walk6: 64 KB more, from scratch + 8 KB).
#include "api/dataflow/dataflow_api.h"

#define CPIDIV_U(OP) OP " %[q], %[a], %[d]\n\txor %[z], %[q], %[q]\n\tadd %[a], %[a], %[z]\n\t"
#define CPIDIV_DEP8(OP) \
    CPIDIV_U(OP) CPIDIV_U(OP) CPIDIV_U(OP) CPIDIV_U(OP) CPIDIV_U(OP) CPIDIV_U(OP) CPIDIV_U(OP) CPIDIV_U(OP)
#define CPIDIV_I4(OP) \
    OP " %[q0], %[a], %[d]\n\t" OP " %[q1], %[a], %[d]\n\t" OP " %[q2], %[a], %[d]\n\t" OP " %[q3], %[a], %[d]\n\t"
#define CPIDIV_IND8(OP) CPIDIV_I4(OP) CPIDIV_I4(OP)

#define CPIDIV_DEF(NAME, OP)                                                                                       \
    static uint32_t __attribute__((noinline)) dep_##NAME(uint32_t a, uint32_t d, uint32_t iters) {                \
        uint32_t q = 0, z = 0;                                                                                    \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_DEP8(OP) : [a] "+r"(a), [q] "=&r"(q), [z] "=&r"(z) : [d] "r"(d));                \
        }                                                                                                         \
        return q;                                                                                                 \
    }                                                                                                             \
    static uint32_t __attribute__((noinline)) ind_##NAME(uint32_t a, uint32_t d, uint32_t iters) {                \
        uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;                                                                  \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_IND8(OP)                                                                          \
                         : [q0] "=&r"(q0), [q1] "=&r"(q1), [q2] "=&r"(q2), [q3] "=&r"(q3)                         \
                         : [a] "r"(a), [d] "r"(d));                                                               \
        }                                                                                                         \
        return q0 ^ q1 ^ q2 ^ q3;                                                                                 \
    }

// loads and stores: a = an address
#define CPIDIV_LU(OP) OP " %[q], 0(%[a])\n\txor %[z], %[q], %[q]\n\tadd %[a], %[a], %[z]\n\t"
#define CPIDIV_LDEP8(OP) \
    CPIDIV_LU(OP) CPIDIV_LU(OP) CPIDIV_LU(OP) CPIDIV_LU(OP) CPIDIV_LU(OP) CPIDIV_LU(OP) CPIDIV_LU(OP) CPIDIV_LU(OP)
#define CPIDIV_LIND8                                                                                         \
    "lw %[q0], 0(%[a])\n\tlw %[q1], 4(%[a])\n\tlw %[q2], 8(%[a])\n\tlw %[q3], 12(%[a])\n\t"                     \
    "lw %[q4], 16(%[a])\n\tlw %[q5], 20(%[a])\n\tlw %[q6], 24(%[a])\n\tlw %[q7], 28(%[a])\n\t"

static uint32_t __attribute__((noinline)) dep_lw(uint32_t a, uint32_t iters) {
    uint32_t q = 0, z = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        asm volatile(CPIDIV_LDEP8("lw") : [a] "+r"(a), [q] "=&r"(q), [z] "=&r"(z) : : "memory");
    }
    return q;
}
static uint32_t __attribute__((noinline)) ind_lw(uint32_t a, uint32_t iters) {
    uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0, q4 = 0, q5 = 0, q6 = 0, q7 = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        asm volatile(CPIDIV_LIND8
                     : [q0] "=&r"(q0), [q1] "=&r"(q1), [q2] "=&r"(q2), [q3] "=&r"(q3), [q4] "=&r"(q4), [q5] "=&r"(q5),
                       [q6] "=&r"(q6), [q7] "=&r"(q7)
                     : [a] "r"(a)
                     : "memory");
    }
    return q0 ^ q1 ^ q2 ^ q3 ^ q4 ^ q5 ^ q6 ^ q7;
}
static void __attribute__((noinline)) sw_near(uint32_t a, uint32_t d, uint32_t iters) {
    for (uint32_t i = 0; i < iters; ++i) {
        asm volatile(
            "sw %[d], 0(%[a])\n\tsw %[d], 4(%[a])\n\tsw %[d], 8(%[a])\n\tsw %[d], 12(%[a])\n\t"
            "sw %[d], 16(%[a])\n\tsw %[d], 20(%[a])\n\tsw %[d], 24(%[a])\n\tsw %[d], 28(%[a])\n\t"
            :
            : [a] "r"(a), [d] "r"(d)
            : "memory");
    }
}
static void __attribute__((noinline)) sw_far(uint32_t a, uint32_t d, uint32_t iters) {
    for (uint32_t i = 0; i < iters; ++i) {
        asm volatile(
            "sw %[d], 0(%[a])\n\tsw %[d], 32(%[a])\n\tsw %[d], 64(%[a])\n\tsw %[d], 96(%[a])\n\t"
            "sw %[d], 128(%[a])\n\tsw %[d], 160(%[a])\n\tsw %[d], 192(%[a])\n\tsw %[d], 224(%[a])\n\t"
            :
            : [a] "r"(a), [d] "r"(d)
            : "memory");
    }
}
// narrow stores: 8 consecutive halfwords / bytes (one 16-byte region), or 32 bytes apart (8 regions)
#define CPIDIV_NARROW(NAME, ST, S0, S1, S2, S3, S4, S5, S6, S7)                                                       \
    static void __attribute__((noinline)) NAME(uint32_t a, uint32_t d, uint32_t iters) {                          \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(ST " %[d], " S0 "(%[a])\n\t" ST " %[d], " S1 "(%[a])\n\t" ST " %[d], " S2 "(%[a])\n\t"          \
                         ST " %[d], " S3 "(%[a])\n\t" ST " %[d], " S4 "(%[a])\n\t" ST " %[d], " S5 "(%[a])\n\t"          \
                         ST " %[d], " S6 "(%[a])\n\t" ST " %[d], " S7 "(%[a])\n\t"                                      \
                         :                                                                                        \
                         : [a] "r"(a), [d] "r"(d)                                                                 \
                         : "memory");                                                                             \
        }                                                                                                         \
    }
CPIDIV_NARROW(sh_near, "sh", "0", "2", "4", "6", "8", "10", "12", "14")
CPIDIV_NARROW(sh_far, "sh", "0", "32", "64", "96", "128", "160", "192", "224")
CPIDIV_NARROW(sb_near, "sb", "0", "1", "2", "3", "4", "5", "6", "7")
CPIDIV_NARROW(sb_far, "sb", "0", "32", "64", "96", "128", "160", "192", "224")
// a halfword store, then a load of it (lhu, or lw of its word), the result into the address (op 14)
#define CPIDIV_SHL(LD) "sh %[d], 0(%[a])\n\t" LD " %[q], 0(%[a])\n\txor %[z], %[q], %[q]\n\tadd %[a], %[a], %[z]\n\t"
#define CPIDIV_SHL8(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD) CPIDIV_SHL(LD)
#define CPIDIV_SHLD(NAME, LD)                                                                                    \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t d, uint32_t iters) {                      \
        uint32_t q = 0, z = 0;                                                                                    \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_SHL8(LD) : [a] "+r"(a), [q] "=&r"(q), [z] "=&r"(z) : [d] "r"(d) : "memory");     \
        }                                                                                                         \
        return q;                                                                                                 \
    }
CPIDIV_SHLD(sh_lhu, "lhu")
CPIDIV_SHLD(sh_lw, "lw")

// a store, then a dependent-free load of the same word / region / another region (op 10 / 11)
#define CPIDIV_SL(X) "sw %[d], 0(%[a])\n\tlw %[q], " X "(%[a])\n\txor %[z], %[q], %[q]\n\tadd %[a], %[a], %[z]\n\t"
#define CPIDIV_SL8(X) CPIDIV_SL(X) CPIDIV_SL(X) CPIDIV_SL(X) CPIDIV_SL(X) CPIDIV_SL(X) CPIDIV_SL(X) CPIDIV_SL(X) CPIDIV_SL(X)
#define CPIDIV_SWLW(NAME, X)                                                                                     \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t d, uint32_t iters) {                      \
        uint32_t q = 0, z = 0;                                                                                    \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_SL8(X) : [a] "+r"(a), [q] "=&r"(q), [z] "=&r"(z) : [d] "r"(d) : "memory");        \
        }                                                                                                         \
        return q;                                                                                                 \
    }
CPIDIV_SWLW(swlw_word, "0")
CPIDIV_SWLW(swlw_region, "4")
CPIDIV_SWLW(swlw_far, "32")

// the KDA prepare reader's move_row64 (its 16 loads back to back, then the 16 stores)
static void __attribute__((noinline)) copy64(uint32_t from, uint32_t to, uint32_t iters) {
    for (uint32_t i = 0; i < iters; ++i) {
        volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
        const uint32_t v0 = f[0], v1 = f[1], v2 = f[2], v3 = f[3], v4 = f[4], v5 = f[5], v6 = f[6], v7 = f[7];
        const uint32_t v8 = f[8], v9 = f[9], v10 = f[10], v11 = f[11], v12 = f[12], v13 = f[13], v14 = f[14];
        const uint32_t v15 = f[15];
        t[0] = v0, t[1] = v1, t[2] = v2, t[3] = v3, t[4] = v4, t[5] = v5, t[6] = v6, t[7] = v7;
        t[8] = v8, t[9] = v9, t[10] = v10, t[11] = v11, t[12] = v12, t[13] = v13, t[14] = v14, t[15] = v15;
    }
}


// (CPIDIV_SET=widen) the KDA prepare reader's widen_row (8 loads of bf16 pairs, then 16 fp32 words stored, each a
// shift or a mask of one: decode_prepare's PR-S-WD, 5,284 cycles on the device against 4,103 in orrery) and move_row32
// (8 loads, 8 stores: PR-S-MV, 0.94); an iteration = one call (a unit = 1 / 8 of it)
static void __attribute__((noinline)) widen16(uint32_t from, uint32_t to, uint32_t iters) {
    for (uint32_t i = 0; i < iters; ++i) {
        volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
        const uint32_t v0 = f[0], v1 = f[1], v2 = f[2], v3 = f[3], v4 = f[4], v5 = f[5], v6 = f[6], v7 = f[7];
        t[0] = v0 << 16, t[1] = v0 & 0xFFFF0000u, t[2] = v1 << 16, t[3] = v1 & 0xFFFF0000u;
        t[4] = v2 << 16, t[5] = v2 & 0xFFFF0000u, t[6] = v3 << 16, t[7] = v3 & 0xFFFF0000u;
        t[8] = v4 << 16, t[9] = v4 & 0xFFFF0000u, t[10] = v5 << 16, t[11] = v5 & 0xFFFF0000u;
        t[12] = v6 << 16, t[13] = v6 & 0xFFFF0000u, t[14] = v7 << 16, t[15] = v7 & 0xFFFF0000u;
    }
}
static void __attribute__((noinline)) move32(uint32_t from, uint32_t to, uint32_t iters) {
    for (uint32_t i = 0; i < iters; ++i) {
        volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
        const uint32_t v0 = f[0], v1 = f[1], v2 = f[2], v3 = f[3], v4 = f[4], v5 = f[5], v6 = f[6], v7 = f[7];
        t[0] = v0, t[1] = v1, t[2] = v2, t[3] = v3, t[4] = v4, t[5] = v5, t[6] = v6, t[7] = v7;
    }
}

// CPIDIV_SET=lsq: the store queue around a row move in
// inline assembly (the order exact): L8 = 8 loads of the row `f` into 8 registers, S8 = those 8 words stored to the row
// `t` (2 regions of 16 bytes, each filled), Nk = k nops; a unit = 1 / 8 of an iteration (as move32). Which of: the
// last group's drain (closed by itself when full, or by a later store / timeout), the next iteration's loads waiting
// for it, or the stores' issue, makes the device's move32 4 cycles longer an iteration than orrery
#define LQ_L8 "lw t0, 0(%[f])\n\tlw t1, 4(%[f])\n\tlw t2, 8(%[f])\n\tlw t3, 12(%[f])\n\t" \
              "lw t4, 16(%[f])\n\tlw t5, 20(%[f])\n\tlw t6, 24(%[f])\n\tlw a3, 28(%[f])\n\t"
#define LQ_L8B "lw a4, 32(%[f])\n\tlw a5, 36(%[f])\n\tlw a6, 40(%[f])\n\tlw a7, 44(%[f])\n\t" \
               "lw s2, 48(%[f])\n\tlw s3, 52(%[f])\n\tlw s4, 56(%[f])\n\tlw s5, 60(%[f])\n\t"
#define LQ_L4 "lw t0, 0(%[f])\n\tlw t1, 4(%[f])\n\tlw t2, 8(%[f])\n\tlw t3, 12(%[f])\n\t"
#define LQ_SA "sw t0, 0(%[t])\n\tsw t1, 4(%[t])\n\tsw t2, 8(%[t])\n\tsw t3, 12(%[t])\n\t"
#define LQ_SB "sw t4, 16(%[t])\n\tsw t5, 20(%[t])\n\tsw t6, 24(%[t])\n\tsw a3, 28(%[t])\n\t"
#define LQ_S8 LQ_SA LQ_SB
#define LQ_N2 "nop\n\tnop\n\t"
#define LQ_N4 LQ_N2 LQ_N2
#define LQ_N8 LQ_N4 LQ_N4
#define LQ_FN(NAME, BODY)                                                                                     \
    static void __attribute__((noinline)) NAME(uint32_t from, uint32_t to, uint32_t d, uint32_t iters) {       \
        for (uint32_t i = 0; i < iters; ++i) {                                                                 \
            asm volatile(BODY                                                                                  \
                         :                                                                                     \
                         : [f] "r"(from), [t] "r"(to), [d] "r"(d)                                              \
                         : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a3", "a4", "a5", "a6", "a7", "s2", "s3",  \
                           "s4", "s5", "memory");                                                              \
        }                                                                                                      \
    }
LQ_FN(lq_l8s8, LQ_L8 LQ_S8)
LQ_FN(lq_l8s8n2, LQ_L8 LQ_S8 LQ_N2)
LQ_FN(lq_l8s8n4, LQ_L8 LQ_S8 LQ_N4)
LQ_FN(lq_l8s8n6, LQ_L8 LQ_S8 LQ_N4 LQ_N2)
LQ_FN(lq_l8s8n10, LQ_L8 LQ_S8 LQ_N8 LQ_N2)
LQ_FN(lq_l8n8s8, LQ_L8 LQ_N8 LQ_S8)
LQ_FN(lq_l8s7, LQ_L8 LQ_SA "sw t4, 16(%[t])\n\tsw t5, 20(%[t])\n\tsw t6, 24(%[t])\n\t")
LQ_FN(lq_l8s6, LQ_L8 LQ_SA "sw t4, 16(%[t])\n\tsw t5, 20(%[t])\n\t")
LQ_FN(lq_l8s5, LQ_L8 LQ_SA "sw t4, 16(%[t])\n\t")
LQ_FN(lq_l8s4, LQ_L8 LQ_SA)
LQ_FN(lq_l8s3p1, LQ_L8 "sw t0, 0(%[t])\n\tsw t1, 4(%[t])\n\tsw t2, 8(%[t])\n\tsw t4, 16(%[t])\n\t")
LQ_FN(lq_l16s8, LQ_L8 LQ_L8B LQ_S8)
LQ_FN(lq_l8s8far, LQ_L8 "sw t0, 0(%[t])\n\tsw t1, 32(%[t])\n\tsw t2, 64(%[t])\n\tsw t3, 96(%[t])\n\t"
                        "sw t4, 128(%[t])\n\tsw t5, 160(%[t])\n\tsw t6, 192(%[t])\n\tsw a3, 224(%[t])\n\t")
LQ_FN(lq_s8l8, "sw %[d], 0(%[t])\n\tsw %[d], 4(%[t])\n\tsw %[d], 8(%[t])\n\tsw %[d], 12(%[t])\n\t"
               "sw %[d], 16(%[t])\n\tsw %[d], 20(%[t])\n\tsw %[d], 24(%[t])\n\tsw %[d], 28(%[t])\n\t" LQ_L8)
LQ_FN(lq_l4s8, LQ_L4 "sw t0, 0(%[t])\n\tsw t1, 4(%[t])\n\tsw t2, 8(%[t])\n\tsw t3, 12(%[t])\n\t"
               "sw t0, 16(%[t])\n\tsw t1, 20(%[t])\n\tsw t2, 24(%[t])\n\tsw t3, 28(%[t])\n\t")
LQ_FN(lq_l8s16, LQ_L8 LQ_S8 "sw t0, 32(%[t])\n\tsw t1, 36(%[t])\n\tsw t2, 40(%[t])\n\tsw t3, 44(%[t])\n\t"
                "sw t4, 48(%[t])\n\tsw t5, 52(%[t])\n\tsw t6, 56(%[t])\n\tsw a3, 60(%[t])\n\t")

// CPIDIV_SET=prwd: decode_prepare's widen loop (PR-S-WD, the reader's inner loop over q: device 81.5 cycles a turn in
// the op, 63 in orrery) with the instructions of the captured
// binary as they are (the captured op's reader_decode_prepare ncrisc, .L43 at 0x7290: 63 instructions: the source row's
// address from q, 8 L1 loads, the destination's address through 2 loads of the lambda's captures from the local RAM
// (s10: the column stride, s11: the base) and a mul, 16 stores of the widened words, the loop's bne). One iteration is
// the zone's body: 2 halves (s0 = 0, 16) x 32 turns (a unit = 1 / 8 iteration = 8 turns). Variants changing one thing:
// PW_LDM / PW_LDB the captures' loads (lw from local RAM as compiled, lw from L1, or mv: no load), PW_MUL the mul (or a
// slli giving the same address), PW_PAD the loop's start (the bytes past a 64-byte line: the binary's 16, or 0, 32, 48)
#define PW_BODY(LDM, MUL, LDB)                                                                                        \
    "srli a3, a1, 4\n\tandi a5, a1, 15\n\tslli a3, a3, 10\n\tadd a5, a5, s0\n\tslli a5, a5, 5\n\tadd a3, a3, s1\n\t"  \
    "add a3, a3, a5\n\tlw t6, 0(a3)\n\tlw t5, 4(a3)\n\taddi a4, a1, 12\n\tlw t4, 8(a3)\n\t" LDM                       \
    "srli s6, a4, 5\n\tlw t3, 12(a3)\n\tadd s6, s6, s3\n\t" MUL                                                          \
    "andi a5, a4, 16\n\tlw a7, 16(a3)\n\tslli a5, a5, 7\n\tadd a5, s6, a5\n\tandi a4, a4, 15\n\t" LDB                 \
    "lw a6, 20(a3)\n\tadd a4, a4, s0\n\tslli a4, a4, 6\n\tadd a5, a5, s6\n\tadd a5, a5, a4\n\tslli s6, t6, 16\n\t"     \
    "lw a4, 24(a3)\n\tand t6, t6, a0\n\tlw a3, 28(a3)\n\tsw s6, 0(a5)\n\tsw t6, 4(a5)\n\tslli t6, t5, 16\n\t"          \
    "sw t6, 8(a5)\n\tand t5, t5, a0\n\tsw t5, 12(a5)\n\tslli t5, t4, 16\n\tsw t5, 16(a5)\n\tand t4, t4, a0\n\t"        \
    "sw t4, 20(a5)\n\tslli t4, t3, 16\n\tsw t4, 24(a5)\n\tand t3, t3, a0\n\tsw t3, 28(a5)\n\tslli t3, a7, 16\n\t"      \
    "sw t3, 32(a5)\n\tand a7, a7, a0\n\tsw a7, 36(a5)\n\tslli a7, a6, 16\n\tsw a7, 40(a5)\n\tand a6, a6, a0\n\t"       \
    "sw a6, 44(a5)\n\tslli a6, a4, 16\n\tsw a6, 48(a5)\n\tand a4, a4, a0\n\tsw a4, 52(a5)\n\tslli a4, a3, 16\n\t"      \
    "sw a4, 56(a5)\n\tand a3, a3, a0\n\taddi a1, a1, 1\n\tsw a3, 60(a5)\n\tbne a1, s2, 1b\n\t"
#define PW_LDM_LW "lw a5, 0(s10)\n\t"
#define PW_LDM_MV "mv a5, s10\n\t"
#define PW_LDB_LW "lw s6, 0(s11)\n\t"
#define PW_LDB_MV "mv s6, s11\n\t"
#define PW_MUL_MUL "mul s6, s6, a5\n\t"
#define PW_MUL_SLL "slli s6, s6, 12\n\t"
#define PW_FN(NAME, PAD, LDM, MUL, LDB)                                                                               \
    static void __attribute__((noinline)) NAME(uint32_t src, uint32_t mp, uint32_t bp, uint32_t iters) {             \
        asm volatile("mv s1, %[src]\n\tmv s10, %[mp]\n\tmv s11, %[bp]\n\tmv t0, %[it]\n\tli s2, 32\n\tli s3, 0\n\t"   \
                     "lui a0, 0xffff0\n\t"                                                                          \
                     "3:\n\tli s0, 0\n\t"                                                                          \
                     "2:\n\tli a1, 0\n\t.balign 64\n\t" PAD "1:\n\t" PW_BODY(LDM, MUL, LDB)                          \
                     "bnez s0, 4f\n\tli s0, 16\n\tj 2b\n\t"                                                        \
                     "4:\n\taddi t0, t0, -1\n\tbnez t0, 3b\n\t"                                                    \
                     :                                                                                              \
                     : [src] "r"(src), [mp] "r"(mp), [bp] "r"(bp), [it] "r"(iters)                                  \
                     : "t0", "t3", "t4", "t5", "t6", "a0", "a1", "a3", "a4", "a5", "a6", "a7", "s0", "s1", "s2",    \
                       "s3", "s6", "s10", "s11", "memory");                                                        \
    }
#define PW_P16 "nop\n\tnop\n\tnop\n\tnop\n\t"
#define PW_P32 PW_P16 PW_P16
#define PW_P48 PW_P32 PW_P16
PW_FN(pw_asis16, PW_P16, PW_LDM_LW, PW_MUL_MUL, PW_LDB_LW)
PW_FN(pw_asis0, "", PW_LDM_LW, PW_MUL_MUL, PW_LDB_LW)
PW_FN(pw_asis32, PW_P32, PW_LDM_LW, PW_MUL_MUL, PW_LDB_LW)
PW_FN(pw_asis48, PW_P48, PW_LDM_LW, PW_MUL_MUL, PW_LDB_LW)
PW_FN(pw_noload, PW_P16, PW_LDM_MV, PW_MUL_MUL, PW_LDB_MV)
PW_FN(pw_nomul, PW_P16, PW_LDM_LW, PW_MUL_SLL, PW_LDB_LW)
PW_FN(pw_neither, PW_P16, PW_LDM_MV, PW_MUL_SLL, PW_LDB_MV)
// (the destination: base + 768 holds the first turn's first word, the source's first word shifted up)
static uint32_t prwd(uint32_t which, uint32_t scratch, volatile uint32_t* local, uint32_t iters) {
    const uint32_t base = scratch + 4096;
    volatile tt_l1_ptr uint32_t* cap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 16384);  // (in L1)
    local[0] = 4096, local[1] = base;  // (the captures: the column stride, the base, in the local RAM)
    cap[0] = 4096, cap[1] = base;
    const uint32_t lm = reinterpret_cast<uint32_t>(&local[0]), lb = reinterpret_cast<uint32_t>(&local[1]);
    switch (which) {
        case 0: pw_asis16(scratch, lm, lb, iters); break;
        case 1: pw_asis0(scratch, lm, lb, iters); break;
        case 2: pw_asis16(scratch, scratch + 16384, scratch + 16388, iters); break;  // (the captures in L1)
        case 3: pw_noload(scratch, 4096, base, iters); break;
        case 4: pw_nomul(scratch, lm, lb, iters); break;
        case 5: pw_neither(scratch, 4096, base, iters); break;
        case 6: pw_asis32(scratch, lm, lb, iters); break;
        default: pw_asis48(scratch, lm, lb, iters); break;
    }
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 768)[0];
}

// CPIDIV_SET=rq: how far a core runs ahead of a load
// not yet back (decode_prepare's widen loop as captured, 83.6 cycles a turn on the device, 64 in orrery; orrery with a
// retire-order queue of 4 in place of 8 gives 84, the loop's variants within 2 %). A unit = one load (to its own
// register, 8 a call: no load waits for an earlier one's register) then K independent addis (a chain on a4); the
// loads from L1 (RQ_L1) or the core's local RAM (RQ_LOC), or two loads then K addis (RQ_L2). A queue of Q entries
// retired in order gives a unit max(K + 1, 8 / Q-ish) for K < Q - 1 and about K + 9 - Q past it; without one, K + 1.
#define RQ_A1 "addi a4, a4, 1\n\t"
#define RQ_A2 RQ_A1 RQ_A1
#define RQ_A3 RQ_A2 RQ_A1
#define RQ_A4 RQ_A2 RQ_A2
#define RQ_A6 RQ_A4 RQ_A2
#define RQ_A8 RQ_A4 RQ_A4
#define RQ_A12 RQ_A8 RQ_A4
#define RQ_U(R, ADDS) "lw " R ", 0(%[a])\n\t" ADDS
#define RQ_U8(ADDS) RQ_U("t0", ADDS) RQ_U("t1", ADDS) RQ_U("t2", ADDS) RQ_U("t3", ADDS) RQ_U("t4", ADDS) \
    RQ_U("t5", ADDS) RQ_U("t6", ADDS) RQ_U("a3", ADDS)
#define RQ_V(R1, R2, ADDS) "lw " R1 ", 0(%[a])\n\tlw " R2 ", 4(%[a])\n\t" ADDS
#define RQ_V8(ADDS) RQ_V("t0", "t1", ADDS) RQ_V("t2", "t3", ADDS) RQ_V("t4", "t5", ADDS) RQ_V("t6", "a3", ADDS) \
    RQ_V("a5", "a6", ADDS) RQ_V("a7", "s2", ADDS) RQ_V("s3", "s4", ADDS) RQ_V("s5", "s6", ADDS)
#define RQ_FN(NAME, BODY)                                                                                       \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t iters) {                              \
        uint32_t acc = 0;                                                                                     \
        for (uint32_t i = 0; i < iters; ++i) {                                                               \
            asm volatile("mv a4, %[c]\n\t" BODY "mv %[c], a4\n\t"                                            \
                         : [c] "+r"(acc)                                                                     \
                         : [a] "r"(a)                                                                        \
                         : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a3", "a4", "a5", "a6", "a7", "s2", "s3", \
                           "s4", "s5", "s6", "memory");                                                      \
        }                                                                                                    \
        return acc;                                                                                          \
    }
RQ_FN(rq_k0, RQ_U8(""))
RQ_FN(rq_k1, RQ_U8(RQ_A1))
RQ_FN(rq_k2, RQ_U8(RQ_A2))
RQ_FN(rq_k3, RQ_U8(RQ_A3))
RQ_FN(rq_k4, RQ_U8(RQ_A4))
RQ_FN(rq_k6, RQ_U8(RQ_A6))
RQ_FN(rq_k8, RQ_U8(RQ_A8))
RQ_FN(rq_k12, RQ_U8(RQ_A12))
RQ_FN(rq2_k2, RQ_V8(RQ_A2))
RQ_FN(rq2_k6, RQ_V8(RQ_A6))

// CPIDIV_SET=rq2: rq's step between K 6 and 8 (an
// L1 load costs ~3 cycles more than its slot at K 2..6 and ~7 at K 8 / 12): K 5 / 7 / 9 / 10, and K 0 / 2 / 6 with a
// tail of 64 nops after the 8 units (the loop body past 256 bytes with the loads' spacing unchanged: does the body's
// size, not K, give the step?); the loads from L1 (mode 0) or the local RAM (mode 1)
#define RQ_A5 RQ_A4 RQ_A1
#define RQ_A7 RQ_A6 RQ_A1
#define RQ_A9 RQ_A8 RQ_A1
#define RQ_A10 RQ_A8 RQ_A2
#define RQ_N8 "nop\n\tnop\n\tnop\n\tnop\n\tnop\n\tnop\n\tnop\n\tnop\n\t"
#define RQ_N64 RQ_N8 RQ_N8 RQ_N8 RQ_N8 RQ_N8 RQ_N8 RQ_N8 RQ_N8
RQ_FN(rq_k5, RQ_U8(RQ_A5))
RQ_FN(rq_k7, RQ_U8(RQ_A7))
RQ_FN(rq_k9, RQ_U8(RQ_A9))
RQ_FN(rq_k10, RQ_U8(RQ_A10))
RQ_FN(rqn_k0, RQ_U8("") RQ_N64)
RQ_FN(rqn_k2, RQ_U8(RQ_A2) RQ_N64)
RQ_FN(rqn_k6, RQ_U8(RQ_A6) RQ_N64)

// CPIDIV_SET=rq3: does a load still hold its place
// in the retire order once its value has been read (rq2: an L1 load not read costs ~7 cycles over its slot at K >= 8;
// the routing's top-k and dn_ctrl's 0/1 tile walk read their loads' values early)? A unit = an L1 load to its own
// register, then 8 ALU instructions on the a4 chain, one of them `add a4, a4, R` (the load read) at position j:
//   rq84 j 1 (mode 0) / 3 (mode 1), rq85 j 5 / 7, rq86 j 9 (mode 0: after the 8 addis) / lhu with j 5 (mode 1)
// two loads back to back (the second at +4: the same 16-byte group, mode 0; at +64: another line, mode 1), then
//   rq87 the first read at j 2, 7 addis (the second never read); rq88 both read (j 2, 3), 6 addis; rq89 none read, 8
// and dn_ctrl's pick (moe_decode_experts_common.hpp rec_onehot8, as the op's binary has it: lw; 4 independent; the
// load read at position 5; the tile place; mul; sb into the slot's bfp8 tile, a new 16-byte group a pick), 8 picks a
// unit-group unrolled (a unit = a pick): rq90 as compiled (mode 0) / the load read right after it (mode 1, the same
// instructions moved); rq91 the store a nop (mode 0) / the load an addi making the same pick words (mode 1)
#define RQ3_ADD(R) "add a4, a4, " R "\n\t"
#define RQ3_C(R, LD, PRE, POST) LD " " R ", 0(%[a])\n\t" PRE RQ3_ADD(R) POST
#define RQ3_C8(LD, PRE, POST) RQ3_C("t0", LD, PRE, POST) RQ3_C("t1", LD, PRE, POST) RQ3_C("t2", LD, PRE, POST)        \
    RQ3_C("t3", LD, PRE, POST) RQ3_C("t4", LD, PRE, POST) RQ3_C("t5", LD, PRE, POST) RQ3_C("t6", LD, PRE, POST)     \
    RQ3_C("a3", LD, PRE, POST)
#define RQ3_P(R1, R2, OFF, BODY) "lw " R1 ", 0(%[a])\n\tlw " R2 ", " OFF "(%[a])\n\t" BODY
#define RQ3_P8(OFF, B0, B1, B2, B3, B4, B5, B6, B7) RQ3_P("t0", "t1", OFF, B0) RQ3_P("t2", "t3", OFF, B1)              \
    RQ3_P("t4", "t5", OFF, B2) RQ3_P("t6", "a3", OFF, B3) RQ3_P("a5", "a6", OFF, B4) RQ3_P("a7", "s2", OFF, B5)        \
    RQ3_P("s3", "s4", OFF, B6) RQ3_P("s5", "s6", OFF, B7)
#define RQ3_R1(R1, R2) RQ3_ADD(R1) RQ_A7
#define RQ3_R2(R1, R2) RQ3_ADD(R1) RQ3_ADD(R2) RQ_A6
#define RQ3_PF(NAME, OFF, F)                                                                                  \
    RQ_FN(NAME, RQ3_P8(OFF, F("t0", "t1"), F("t2", "t3"), F("t4", "t5"), F("t6", "a3"), F("a5", "a6"),         \
                       F("a7", "s2"), F("s3", "s4"), F("s5", "s6")))
#define RQ3_NONE(R1, R2) RQ_A8
RQ_FN(rq3_j1, RQ3_C8("lw", "", RQ_A7))
RQ_FN(rq3_j3, RQ3_C8("lw", RQ_A2, RQ_A5))
RQ_FN(rq3_j5, RQ3_C8("lw", RQ_A4, RQ_A3))
RQ_FN(rq3_j7, RQ3_C8("lw", RQ_A6, RQ_A1))
RQ_FN(rq3_j9, RQ3_C8("lw", RQ_A8, ""))
RQ_FN(rq3_h5, RQ3_C8("lhu", RQ_A4, RQ_A3))
RQ3_PF(rq3_p1s, "4", RQ3_R1)
RQ3_PF(rq3_p1f, "64", RQ3_R1)
RQ3_PF(rq3_p2s, "4", RQ3_R2)
RQ3_PF(rq3_p2f, "64", RQ3_R2)
RQ3_PF(rq3_p0s, "4", RQ3_NONE)
RQ3_PF(rq3_p0f, "64", RQ3_NONE)
// the pick: t2 the pick words, t3 the pick's index, a6 1088 (the tile row), t6 the tile, s6 the byte (0x40)
#define PK_LW "lw a5, 0(t2)\n\t"
#define PK_IND "srli a1, t3, 4\n\tandi s1, t3, 15\n\taddi t3, t3, 1\n\taddi t2, t2, 4\n\t"
#define PK_USE "srli t1, a5, 3\n\t"
#define PK_REST "andi t1, t1, 2\n\tadd t1, t1, a1\n\tslli t1, t1, 4\n\tandi a1, a5, 15\n\tsrli a5, a5, 5\n\t"     \
    "add a1, t1, a1\n\tandi a5, a5, 2047\n\tslli a1, a1, 4\n\tmul a5, a5, a6\n\tadd a1, a1, s1\n\t"               \
    "add a5, a5, t6\n\tadd a5, a5, a1\n\t"
// (after the store, a branch never taken: the op's loop branch between the store and the next pick's load)
#define PK_SB "sb s6, 0(a5)\n\tbnez zero, 1f\n1:\n\t"
#define PK_NOP "nop\n\tbnez zero, 1f\n1:\n\t"
// (mode 1 of rq90: the load read right after it; mode 1 of rq91: the pick word made by an addi, (7 k + 3) mod 32 as
// the words in L1 hold, t5 the next word)
#define PK_LWX "addi a5, t5, 0\n\taddi t5, t5, 7\n\tandi t5, t5, 31\n\t"
#define PK8(X) X X X X X X X X
#define PK_FN(NAME, BODY)                                                                                     \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t tile, uint32_t iters) {               \
        uint32_t acc = 0;                                                                                     \
        for (uint32_t i = 0; i < iters; ++i) {                                                               \
            asm volatile("mv t2, %[a]\n\tli t3, 0\n\tli a6, 1088\n\tmv t6, %[tb]\n\tli s6, 64\n\tli t5, 3\n\t" \
                         BODY "add %[c], %[c], t3\n\t"                                                       \
                         : [c] "+r"(acc)                                                                     \
                         : [a] "r"(a), [tb] "r"(tile)                                                        \
                         : "t1", "t2", "t3", "t5", "t6", "a1", "a5", "a6", "s1", "s6", "memory");           \
        }                                                                                                    \
        return acc;                                                                                          \
    }
PK_FN(pk_asis, PK8(PK_LW PK_IND PK_USE PK_REST PK_SB))
PK_FN(pk_use1, PK8(PK_LW PK_USE PK_IND PK_REST PK_SB))
PK_FN(pk_nosb, PK8(PK_LW PK_IND PK_USE PK_REST PK_NOP))
PK_FN(pk_nold, PK8(PK_LWX PK_IND PK_USE PK_REST PK_SB))

// CPIDIV_SET=rq4: decode_prepare's widen loop as a
// captured 32-chip decode step has it (reader_decode_prepare brisc, .L39 at 0x6508: 61 instructions: the source row's
// address from a6, 8 L1 loads among the destination's address (one mul), 16 stores of the widened words, the bne;
// 63 cycles a turn in orrery, 74.5 with the load retire hold), and its variants: the stores as nops, the loads as addis
// (the same registers' values: addresses), the 8 loads first (s4 / s7 for a3 / a0). The registers as the binary has
// them: s0 the source, s2 the half (0, 16), s3 0, s10 the column stride, s6 the destination's base, a1 0xffff0000, s1
// 32 turns. One iteration = 2 halves x 32 turns, a unit = 8 turns (as prwd). And L1 load bursts a unit (8 units a call,
// registers rotating over 4 sets): 3 / 4 loads (+64 apart) then 8 addis, none read; 2 loads with the second read at
// j 3 / the first at j 7; 2 loads + 4 addis none read / the first read at j 1; 1 load + 4 addis read at j 1; 4 loads +
// 4 addis none read
#define PS_ADDR "srli a0, a6, 4\n\tandi a4, a6, 15\n\tslli a0, a0, 10\n\tadd a4, a4, s2\n\tslli a4, a4, 5\n\t"      \
    "add a0, a0, s0\n\tadd a0, a0, a4\n\t"
#define PS_BODY(L0, L1, L2, L3, L4, L5, L6, L7, S)                                                                    \
    PS_ADDR L0 L1 L2 "addi a3, a6, 12\n\t" L3 "srli a4, a3, 5\n\t" L4 "andi s8, a3, 16\n\tadd a4, a4, s3\n\t"           \
    "slli s8, s8, 7\n\tmul a4, a4, s10\n\tandi a3, a3, 15\n\t" L5 "add a4, s8, a4\n\tadd a3, a3, s2\n\t"               \
    "slli a3, a3, 6\n\tadd a4, a4, s6\n\tadd a4, a4, a3\n\tslli s8, t0, 16\n\t" L6 "and t0, t0, a1\n\t" L7              \
    S("s8", "0") S("t0", "4") "slli t0, t6, 16\n\t" S("t0", "8") "and t6, t6, a1\n\t" S("t6", "12")                     \
    "slli t6, t5, 16\n\t" S("t6", "16") "and t5, t5, a1\n\t" S("t5", "20") "slli t5, t4, 16\n\t" S("t5", "24")         \
    "and t4, t4, a1\n\t" S("t4", "28") "slli t4, t3, 16\n\t" S("t4", "32") "and t3, t3, a1\n\t" S("t3", "36")          \
    "slli t3, t1, 16\n\t" S("t3", "40") "and t1, t1, a1\n\t" S("t1", "44") "slli t1, a3, 16\n\t" S("t1", "48")         \
    "and a3, a3, a1\n\t" S("a3", "52") "slli a3, a0, 16\n\t" S("a3", "56") "and a0, a0, a1\n\taddi a6, a6, 1\n\t"     \
    S("a0", "60") "bne a6, s1, 1b\n\t"
#define PS_SW(R, O) "sw " R ", " O "(a4)\n\t"
#define PS_NOSW(R, O) "nop\n\t"
#define PS_L(R, O) "lw " R ", " O "(a0)\n\t"
#define PS_A(R, O) "addi " R ", a0, " O "\n\t"
#define PS_ASIS PS_BODY(PS_L("t0", "0"), PS_L("t6", "4"), PS_L("t5", "8"), PS_L("t4", "12"), PS_L("t3", "16"),       \
                        PS_L("t1", "20"), PS_L("a3", "24"), PS_L("a0", "28"), PS_SW)
#define PS_NOST PS_BODY(PS_L("t0", "0"), PS_L("t6", "4"), PS_L("t5", "8"), PS_L("t4", "12"), PS_L("t3", "16"),       \
                        PS_L("t1", "20"), PS_L("a3", "24"), PS_L("a0", "28"), PS_NOSW)
#define PS_NOLD PS_BODY(PS_A("t0", "0"), PS_A("t6", "4"), PS_A("t5", "8"), PS_A("t4", "12"), PS_A("t3", "16"),       \
                        PS_A("t1", "20"), PS_A("a3", "24"), PS_A("a0", "28"), PS_SW)
// (the loads first: the same 61 instructions, a3 / a0's loads into s4 / s7)
#define PS_FIRST                                                                                                     \
    PS_ADDR PS_L("t0", "0") PS_L("t6", "4") PS_L("t5", "8") PS_L("t4", "12") PS_L("t3", "16") PS_L("t1", "20")        \
    PS_L("s4", "24") PS_L("s7", "28") "addi a3, a6, 12\n\tsrli a4, a3, 5\n\tandi s8, a3, 16\n\tadd a4, a4, s3\n\t"     \
    "slli s8, s8, 7\n\tmul a4, a4, s10\n\tandi a3, a3, 15\n\tadd a4, s8, a4\n\tadd a3, a3, s2\n\t"                     \
    "slli a3, a3, 6\n\tadd a4, a4, s6\n\tadd a4, a4, a3\n\tslli s8, t0, 16\n\tand t0, t0, a1\n\t"                      \
    PS_SW("s8", "0") PS_SW("t0", "4") "slli t0, t6, 16\n\t" PS_SW("t0", "8") "and t6, t6, a1\n\t" PS_SW("t6", "12")    \
    "slli t6, t5, 16\n\t" PS_SW("t6", "16") "and t5, t5, a1\n\t" PS_SW("t5", "20") "slli t5, t4, 16\n\t"              \
    PS_SW("t5", "24") "and t4, t4, a1\n\t" PS_SW("t4", "28") "slli t4, t3, 16\n\t" PS_SW("t4", "32")                  \
    "and t3, t3, a1\n\t" PS_SW("t3", "36") "slli t3, t1, 16\n\t" PS_SW("t3", "40") "and t1, t1, a1\n\t"               \
    PS_SW("t1", "44") "slli t1, s4, 16\n\t" PS_SW("t1", "48") "and s4, s4, a1\n\t" PS_SW("s4", "52")                  \
    "slli a3, s7, 16\n\t" PS_SW("a3", "56") "and s7, s7, a1\n\taddi a6, a6, 1\n\t" PS_SW("s7", "60")                   \
    "bne a6, s1, 1b\n\t"
#define PS_FN(NAME, BODY)                                                                                             \
    static void __attribute__((noinline)) NAME(uint32_t src, uint32_t dst, uint32_t iters) {                         \
        asm volatile("mv s0, %[src]\n\tmv s6, %[dst]\n\tmv s5, %[it]\n\tli s1, 32\n\tli s3, 0\n\tli s10, 4096\n\t"    \
                     "lui a1, 0xffff0\n\t"                                                                          \
                     "3:\n\tli s2, 0\n\t"                                                                          \
                     "2:\n\tli a6, 0\n\t.balign 64\n\tnop\n\tnop\n\t"                                             \
                     "1:\n\t" BODY                                                                                 \
                     "bnez s2, 4f\n\tli s2, 16\n\tj 2b\n\t"                                                        \
                     "4:\n\taddi s5, s5, -1\n\tbnez s5, 3b\n\t"                                                    \
                     :                                                                                              \
                     : [src] "r"(src), [dst] "r"(dst), [it] "r"(iters)                                              \
                     : "t0", "t1", "t3", "t4", "t5", "t6", "a0", "a1", "a3", "a4", "a6", "s0", "s1", "s2", "s3",    \
                       "s4", "s5", "s6", "s7", "s8", "s10", "memory");                                              \
    }
PS_FN(ps_asis, PS_ASIS)
PS_FN(ps_nost, PS_NOST)
PS_FN(ps_nold, PS_NOLD)
PS_FN(ps_first, PS_FIRST)
// (the destination: base + 768 holds the first turn's first word, the source's first word shifted up: 12 << 6 = 768)
static uint32_t prps(uint32_t which, uint32_t scratch, uint32_t iters) {
    const uint32_t base = scratch + 4096;
    switch (which) {
        case 0: ps_asis(scratch, base, iters); break;
        case 1: ps_nost(scratch, base, iters); break;
        case 2: ps_nold(scratch, base, iters); break;
        default: ps_first(scratch, base, iters); break;
    }
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + 768)[0];
}
// the bursts: a unit = N loads (+64 apart) from %[a], then the ALU part; register sets rotate A B C D A B C D
#define RQ4_L(R, O) "lw " R ", " O "(%[a])\n\t"
#define RQ4_U4(L, B, R1, R2, R3, R4) L(R1, R2, R3, R4) B(R1, R2, R3, R4)
#define RQ4_8(L, B) RQ4_U4(L, B, "t0", "t1", "t2", "t3") RQ4_U4(L, B, "t4", "t5", "t6", "a3")                        \
    RQ4_U4(L, B, "a5", "a6", "a7", "s2") RQ4_U4(L, B, "s3", "s4", "s5", "s6") RQ4_U4(L, B, "t0", "t1", "t2", "t3")   \
    RQ4_U4(L, B, "t4", "t5", "t6", "a3") RQ4_U4(L, B, "a5", "a6", "a7", "s2") RQ4_U4(L, B, "s3", "s4", "s5", "s6")
#define RQ4_LD1(R1, R2, R3, R4) RQ4_L(R1, "0")
#define RQ4_LD2(R1, R2, R3, R4) RQ4_L(R1, "0") RQ4_L(R2, "64")
#define RQ4_LD3(R1, R2, R3, R4) RQ4_L(R1, "0") RQ4_L(R2, "64") RQ4_L(R3, "128")
#define RQ4_LD4(R1, R2, R3, R4) RQ4_L(R1, "0") RQ4_L(R2, "64") RQ4_L(R3, "128") RQ4_L(R4, "192")
#define RQ4_N8(R1, R2, R3, R4) RQ_A8
#define RQ4_N4(R1, R2, R3, R4) RQ_A4
#define RQ4_R2J3(R1, R2, R3, R4) RQ_A2 RQ3_ADD(R2) RQ_A5
#define RQ4_R1J7(R1, R2, R3, R4) RQ_A6 RQ3_ADD(R1) RQ_A1
#define RQ4_R1J1A4(R1, R2, R3, R4) RQ3_ADD(R1) RQ_A3
RQ_FN(rq4_l3n8, RQ4_8(RQ4_LD3, RQ4_N8))
RQ_FN(rq4_l4n8, RQ4_8(RQ4_LD4, RQ4_N8))
RQ_FN(rq4_p2j3, RQ4_8(RQ4_LD2, RQ4_R2J3))
RQ_FN(rq4_p1j7, RQ4_8(RQ4_LD2, RQ4_R1J7))
RQ_FN(rq4_l2n4, RQ4_8(RQ4_LD2, RQ4_N4))
RQ_FN(rq4_l2j1a4, RQ4_8(RQ4_LD2, RQ4_R1J1A4))
RQ_FN(rq4_l1j1a4, RQ4_8(RQ4_LD1, RQ4_R1J1A4))
RQ_FN(rq4_l4n4, RQ4_8(RQ4_LD4, RQ4_N4))
// (the same address against words in turn: the bursts above and the rq .. rq3 units all load one word; dn_ctrl's pick
// and the widen loop load words in turn) a unit = an L1 load of the next word (8 units: 2 16-byte groups) then 8 addis /
// the load read at j 5 of 8; and dn_ctrl's pick without its store with every pick's word the same (rq91 mode 0:
// words in turn)
#define RQ4_W(R, O, ADDS) "lw " R ", " O "(%[a])\n\t" ADDS
#define RQ4_W8(A) RQ4_W("t0", "0", A) RQ4_W("t1", "4", A) RQ4_W("t2", "8", A) RQ4_W("t3", "12", A) RQ4_W("t4", "16", A) \
    RQ4_W("t5", "20", A) RQ4_W("t6", "24", A) RQ4_W("a3", "28", A)
RQ_FN(rq4_w8, RQ4_W8(RQ_A8))
#define RQ4_WJ5(R, O) "lw " R ", " O "(%[a])\n\t" RQ_A4 RQ3_ADD(R) RQ_A3
RQ_FN(rq4_wj5, RQ4_WJ5("t0", "0") RQ4_WJ5("t1", "4") RQ4_WJ5("t2", "8") RQ4_WJ5("t3", "12") RQ4_WJ5("t4", "16")
                   RQ4_WJ5("t5", "20") RQ4_WJ5("t6", "24") RQ4_WJ5("a3", "28"))
#define PK_IND0 "srli a1, t3, 4\n\tandi s1, t3, 15\n\taddi t3, t3, 1\n\taddi t2, t2, 0\n\t"
PK_FN(pk_nosb_same, PK8(PK_LW PK_IND0 PK_USE PK_REST PK_NOP))

// CPIDIV_SET=rq5: decode_prepare's reader code outside the widen loop, as a captured 32-chip decode step has it
// (reader_decode_prepare brisc). MV: the rejected users' row move
// (.L34 + .L33 at 0x6d08: the source / destination address from the frame words, the bltu, 16 L1 loads of a 64-byte row
// then 16 stores, the frame load, the bne: 56 instructions a turn), a unit = one turn, 8 turns a call (a3 7 .. 0); the
// frame words on the stack (the core's local RAM, as the binary's sp), the step's bltu taken (the saved rows' source).
// Mode 1 of rq100: the stores as nops; rq101: the 16 row loads as addis / the 5 frame loads as addis. HC: the history
// copies' NoC read issue (.L59 + .L57 + .L58 at 0x69f0: the address arithmetic (a mul, a minu), the command buffer's
// poll, the 5 register writes and the issued count's load / add / store, the bltu to the next list entry), a unit = one
// list entry (1 issue at row offset 0 mod 16, else 2: 7 issues every 4 entries; reads of 1 KB / 768 B + 256 B from this
// core's L1 to its L1), 8 entries a call, then the read barrier; mode 1 of rq102: the same code with s11 1 (64-byte
// reads, one an entry: the issue with little transfer). MV's mode 1 of rq101: the frame loads as immediates (addi).
#define MV_L(R, O) "lw " R ", " O "(a4)\n\t"
#define MV_A(R, O) "addi " R ", a4, " O "\n\t"
#define MV_S(R, O) "sw " R ", " O "(a5)\n\t"
#define MV_N(R, O) "nop\n\t"
#define MV_FL(R, O) "lw " #R ", " #O "(sp)\n\t"
#define MV_FA(R, O) "addi " #R ", zero, " MV_V##O "\n\t"  // (the frame word's value as an immediate)
#define MV_V12 "0"
#define MV_V16 "2047"
#define MV_V20 "-64"
#define MV_V24 "100"
#define MV_V28 "0"
#define MV_BODY(L, S, FL)                                                                                             \
    "1:\n\t" FL(a0, 28) FL(a7, 16) "srli a4, a2, 0x5\n\tadd a4, a4, a0\n\tandi a6, a2, 16\n\tmul a4, a4, a7\n\t" \
    "andi a0, a2, 15\n\tslli a6, a6, 0x7\n\tadd a4, a4, a6\n\t" FL(a7, 24) "add a6, a0, s10\n\t" FL(a0, 12)     \
    "slli a5, a3, 0x8\n\tadd a0, a4, a0\n\tadd a5, a5, s8\n\tslli a6, a6, 0x6\n\tmv a4, a1\n\tbltu a3, a7, 2f\n\t"       \
    "add a4, a0, a6\n\t"                                                                                              \
    "2:\n\t" L("s6", "0") L("s3", "4") L("s2", "8") L("s1", "12") L("s0", "16") L("t2", "20") L("t0", "24")            \
    L("t6", "28") L("t5", "32") L("t4", "36") L("t3", "40") L("t1", "44") L("a7", "48") L("a6", "52") L("a0", "56")    \
    L("a4", "60") S("s6", "0") S("s3", "4") S("s2", "8") S("s1", "12") S("s0", "16") S("t2", "20") S("t0", "24")       \
    S("t6", "28") S("t5", "32") S("t4", "36") S("t3", "40") S("t1", "44") S("a7", "48") S("a6", "52") S("a0", "56")    \
    S("a4", "60") FL(a5, 20) "addi a3, a3, -1\n\tsub a1, a1, a5\n\tli a5, -1\n\taddi a2, a2, -4\n\tbne a3, a5, 1b\n\t"
// the frame (48 bytes below sp, the binary's offsets): 12 0 (a0), 16 the mul's operand, 20 the source's step back
// (-64: the next row up), 24 the bltu's bound (above every a3: taken), 28 0
#define MV_FN(NAME, BODY)                                                                                             \
    static uint32_t __attribute__((noinline)) NAME(uint32_t src, uint32_t dst, uint32_t iters) {                     \
        uint32_t out = 0;                                                                                          \
        asm volatile("addi sp, sp, -48\n\tsw zero, 12(sp)\n\tli t0, 4096\n\tsw t0, 16(sp)\n\tli t0, -64\n\t"          \
                     "sw t0, 20(sp)\n\tli t0, 100\n\tsw t0, 24(sp)\n\tsw zero, 28(sp)\n\tmv s8, %[dst]\n\tli s10, 0\n\t" \
                     "mv s5, %[it]\n\t"                                                                             \
                     "3:\n\tli a3, 7\n\tmv a1, %[src]\n\tli a2, 28\n\t.balign 64\n\tnop\n\tnop\n\t" BODY                 \
                     "addi s5, s5, -1\n\tbnez s5, 3b\n\taddi sp, sp, 48\n\tmv %[o], a1\n\t"                               \
                     : [o] "=&r"(out)                                                                               \
                     : [src] "r"(src), [dst] "r"(dst), [it] "r"(iters)                                              \
                     : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s0", \
                       "s1", "s2", "s3", "s5", "s6", "s8", "s10", "memory");                                        \
        return out;                                                                                                \
    }
MV_FN(mv_asis, MV_BODY(MV_L, MV_S, MV_FL))
MV_FN(mv_nost, MV_BODY(MV_L, MV_N, MV_FL))
MV_FN(mv_nold, MV_BODY(MV_A, MV_S, MV_FL))
MV_FN(mv_nofl, MV_BODY(MV_L, MV_S, MV_FA))
// CPIDIV_SET=wq: the mHC stream write's reader
// (reader_mhc_stream_write, ncrisc, as a captured 32-chip decode step has it) round loop
// that makes the W / Q rows (make_wq: 5 fp32 words a turn rounded to bf16, 2 packed words and a half stored), its
// outer loop at +0x4b8 and inner at +0x504 (43 instructions, 4 turns an outer turn): 67 cycles an inner turn in
// orrery's step, NCRISC without the load retire hold ~1 us less a program. The registers as the binary has them: a1 the
// source (+64 an outer turn), t5 the fifth word's offset (4096 here), t3 / s8 the destinations, s0 0x7fff, a7
// 0xffff0000, t1 the outer count (1 .. 8: t6 9), t0 0 / t2 0 (the bgeu never taken), the Zba words as the binary's
// (sh3add a5, t2, t1; sh1add s7, a0, t3; sh1add a2, a2, s8; sh2add a4, a4, t3). A unit = one outer turn (8 a call).
// Modes: rq103 as compiled / the 5 loads as addis (the same registers' values: addresses); rq104 the 3 stores as nops /
// the half store alone as a nop; rq105 the inner loop at 0 mod 64 (the step's at 52) / the two loads at +0x504 apart
// by the next instruction (lw a4 one later: the loads' pair split)
#define WQ_OUTER                                                                                                      \
    "slli a3, t1, 2\n\t.word 0x2063e7b3\n\tandi a3, a3, 12\n\tslli a0, a3, 4\n\tbgeu t0, t1, 9f\n\t"                  \
    "addi a2, a3, 768\n\tadd a0, a0, a2\n\tli s9, 2\n\tsrli a2, a5, 4\n\t.word 0x21c52bb3\n\tadd a2, a2, s9\n\t"       \
    "slli a2, a2, 4\n\tadd a2, a2, a3\n\tslli a2, a2, 4\n\tandi a5, a5, 15\n\tadd a2, a2, a5\n\taddi s9, a0, 64\n\t"  \
    ".word 0x21862633\n\tmv a3, a1\n\t"
#define WQ_INNER(L, SW0, SW1, SH)                                                                                     \
    L("s11", "0", "a3") L("a4", "16", "a3") "srli a5, s11, 16\n\tandi a5, a5, 1\n\tadd s11, s11, s0\n\tadd a5, a5, s11\n\tsrli s11, a4, 16\n\t"          \
    "andi s11, s11, 1\n\tadd a4, a4, s0\n\tadd a4, s11, a4\n\tand a4, a4, a7\n\t" L("s11", "32", "a3") "srli a5, a5, 16\n\t"            \
    "or a5, a5, a4\n\t" SW0 L("a4", "48", "a3") "srli a5, s11, 16\n\tandi a5, a5, 1\n\tadd s11, s11, s0\n\tadd a5, a5, s11\n\t"        \
    "srli s11, a4, 16\n\tandi s11, s11, 1\n\tadd a4, a4, s0\n\tadd a4, s11, a4\n\tadd s11, t5, a3\n\t" L("s11", "0", "s11")             \
    "and a4, a4, a7\n\tsrli a5, a5, 16\n\tor a5, a5, a4\n\tsrli a4, a0, 1\n\t.word 0x21c74733\n\t" SW1                \
    "srli a5, s11, 16\n\tandi a5, a5, 1\n\tadd s11, s11, s0\n\tadd a5, a5, s11\n\tsrli a5, a5, 16\n\t" SH            \
    "addi a0, a0, 16\n\taddi s7, s7, 32\n\taddi a3, a3, 4\n\taddi a2, a2, 32\n\tbne s9, a0, 2b\n\t"
#define WQ_L(R, O, B) "lw " R ", " O "(" B ")\n\t"
#define WQ_A(R, O, B) "addi " R ", " B ", " O "\n\t"
#define WQ_SW0 "sw a5, 0(s7)\n\t"
#define WQ_SW1 "sw a5, 4(a4)\n\t"
#define WQ_SH "sh a5, 0(a2)\n\t"
#define WQ_NOP "nop\n\t"
#define WQ_LOOP(INNER) WQ_OUTER "2:\n\t" INNER "addi t1, t1, 1\n\taddi a1, a1, 64\n\tbne t1, t6, 1b\n\t"
// (the split pair: lw s11 then one ALU op that does not read it, then lw a4: the binary's pair one instruction apart;
// the srli moved up reads s11 later than as compiled: a different order, kept to the binary's count)
#define WQ_SPLIT                                                                                                      \
    "lw s11, 0(a3)\n\tsrli a5, s11, 16\n\tlw a4, 16(a3)\n\tandi a5, a5, 1\n\tadd s11, s11, s0\n\tadd a5, a5, s11\n\t" \
    "srli s11, a4, 16\n\tandi s11, s11, 1\n\tadd a4, a4, s0\n\tadd a4, s11, a4\n\tand a4, a4, a7\n\t"                 \
    "lw s11, 32(a3)\n\tsrli a5, a5, 16\n\tor a5, a5, a4\n\tsw a5, 0(s7)\n\tlw a4, 48(a3)\n\tsrli a5, s11, 16\n\t"     \
    "andi a5, a5, 1\n\tadd s11, s11, s0\n\tadd a5, a5, s11\n\tsrli s11, a4, 16\n\tandi s11, s11, 1\n\t"               \
    "add a4, a4, s0\n\tadd a4, s11, a4\n\tadd s11, t5, a3\n\tlw s11, 0(s11)\n\tand a4, a4, a7\n\tsrli a5, a5, 16\n\t" \
    "or a5, a5, a4\n\tsrli a4, a0, 1\n\t.word 0x21c74733\n\tsw a5, 4(a4)\n\tsrli a5, s11, 16\n\tandi a5, a5, 1\n\t"  \
    "add s11, s11, s0\n\tadd a5, a5, s11\n\tsrli a5, a5, 16\n\tsh a5, 0(a2)\n\t"                                      \
    "addi a0, a0, 16\n\taddi s7, s7, 32\n\taddi a3, a3, 4\n\taddi a2, a2, 32\n\tbne s9, a0, 2b\n\t"
// ALIGN: the nops after .balign 64 that put the inner loop's first instruction where the step has it (the outer
// loop's 19 instructions = 76 bytes before it): 10 nops -> 40 + 76 = 116 = 52 mod 64; 3 nops -> 12 + 76 = 88 = 24
// mod 64 ... 13 nops -> 0 mod 64
#define WQ_FN(NAME, NOPS, BODY)                                                                                       \
    static uint32_t __attribute__((noinline)) NAME(uint32_t src, uint32_t dst, uint32_t dsth, uint32_t iters) {      \
        uint32_t out = 0;                                                                                          \
        asm volatile("lui s0, 8\n\taddi s0, s0, -1\n\tlui a7, 0xffff0\n\tli t0, 0\n\tli t2, 0\n\tli t5, 4096\n\t"     \
                     "mv t3, %[dst]\n\tmv s8, %[dsth]\n\tmv a6, %[it]\n\t"                                          \
                     "3:\n\tmv a1, %[src]\n\tli t1, 1\n\tli t6, 9\n\t.balign 64\n\t.rept " #NOPS "\n\tnop\n\t.endr\n\t" \
                     "1:\n\t" BODY "addi a6, a6, -1\n\tbnez a6, 3b\n\t9:\n\tmv %[o], a5\n\t"                         \
                     : [o] "=&r"(out)                                                                               \
                     : [src] "r"(src), [dst] "r"(dst), [dsth] "r"(dsth), [it] "r"(iters)                            \
                     : "t0", "t1", "t2", "t3", "t5", "t6", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s0", "s7", \
                       "s8", "s9", "s11", "memory");                                                                \
        return out;                                                                                                \
    }
WQ_FN(wq_asis, 10, WQ_LOOP(WQ_INNER(WQ_L, WQ_SW0, WQ_SW1, WQ_SH)))
WQ_FN(wq_nold, 10, WQ_LOOP(WQ_INNER(WQ_A, WQ_SW0, WQ_SW1, WQ_SH)))
WQ_FN(wq_nost, 10, WQ_LOOP(WQ_INNER(WQ_L, WQ_NOP, WQ_NOP, WQ_NOP)))
WQ_FN(wq_nosh, 10, WQ_LOOP(WQ_INNER(WQ_L, WQ_SW0, WQ_SW1, WQ_NOP)))
WQ_FN(wq_al0, 13, WQ_LOOP(WQ_INNER(WQ_L, WQ_SW0, WQ_SW1, WQ_SH)))
WQ_FN(wq_split, 10, WQ_LOOP(WQ_SPLIT))
// the sources at scratch + 16 KB (8 x 64 B; the fifth words 4 KB on), the destinations at + 32 KB (~2.2 KB: 2 words
// a turn, 32 B apart) and + 40 KB (~1.6 KB: a half a turn, 32 B apart)
static uint32_t wq_run(uint32_t which, uint32_t scratch, uint32_t iters) {
    const uint32_t src = scratch + 16384, dst = scratch + 32768, dsth = scratch + 40960;
    switch (which) {
        case 0: return wq_asis(src, dst, dsth, iters);
        case 1: return wq_nold(src, dst, dsth, iters);
        case 2: return wq_nost(src, dst, dsth, iters);
        case 3: return wq_nosh(src, dst, dsth, iters);
        case 4: return wq_al0(src, dst, dsth, iters);
        default: return wq_split(src, dst, dsth, iters);
    }
}
static_assert(NOC_RET_ADDR_LO - NOC_TARG_ADDR_LO == 12 && NOC_TARG_ADDR_COORDINATE - NOC_TARG_ADDR_LO == 8 &&
                  NOC_AT_LEN_BE - NOC_TARG_ADDR_LO == 32 && NOC_CMD_CTRL - NOC_TARG_ADDR_LO == 64,
              "the binary's command buffer offsets");
// HC: a4 = the read command buffer's NOC_TARG_ADDR_LO + 2048 (the binary's offsets -2048 / -2040 / -2036 / -2016 /
// -1984), s5 = the issued count's address - 4, s9 = CMD_CTRL's value, t5 this core's coordinate, t6 / s0 the list
// (on the stack) and its end, s3 the row base (+4 an entry), s11 16 (the face's rows and the run's rows), t0 15, t2 the
// source, s6 0, s1 0, s2 0, s10 0
static uint32_t __attribute__((noinline)) hc_run(uint32_t wide, uint32_t src, uint32_t dst, uint32_t iters) {
    const uint32_t cmd = (read_cmd_buf << NOC_CMD_BUF_OFFSET_BIT) + (noc_index << NOC_INSTANCE_OFFSET_BIT) +
                         NOC_TARG_ADDR_LO + 2048;
    const uint64_t me = get_noc_addr(my_x[noc_index], my_y[noc_index], 0, noc_index);
    const uint32_t coord = (uint32_t)(me >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
    volatile uint32_t* cnt = &noc_reads_num_issued[noc_index];
    const uint32_t before = *cnt;
    const uint32_t s9 = NOC_CTRL_SEND_REQ;
    const uint32_t rows = wide ? 16 : 1;  // (s11: 16 the binary's; 1: 64-byte reads, one an entry)
    uint32_t issued = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        const uint32_t c0 = *cnt;
        volatile uint32_t prm[10] = {dst, dst + 1024, dst + 2048, cmd, reinterpret_cast<uint32_t>(cnt) - 4, s9, coord, src, rows, rows - 1};
        asm volatile(
            "lw t1, 0(%[p])\n\tlw a1, 4(%[p])\n\tlw a2, 8(%[p])\n\taddi sp, sp, -48\n\t"
            "sw t1, 0(sp)\n\tsw a1, 4(sp)\n\tsw a2, 8(sp)\n\tsw t1, 12(sp)\n\t"
            "sw a1, 16(sp)\n\tsw a2, 20(sp)\n\tsw t1, 24(sp)\n\tsw a1, 28(sp)\n\t"
            "lw a4, 12(%[p])\n\tlw s5, 16(%[p])\n\tlw s9, 20(%[p])\n\tlw t5, 24(%[p])\n\tlw t2, 28(%[p])\n\t"
            "mv t6, sp\n\taddi s0, sp, 32\n\t"
            "lw s11, 32(%[p])\n\tlw t0, 36(%[p])\n\tli s3, 0\n\tli s6, 0\n\tli s1, 0\n\tli s2, 0\n\tli s10, 0\n\t"
            "lw a7, 0(t6)\n\t.balign 64\n\t.rept 11\n\tnop\n\t.endr\n\t"
            "6:\n\tli t3, 0\n\t"
            "4:\n\tadd a2, t3, s3\n\tslli a1, t3, 0x6\n\tsrli a3, a2, 0x5\n\tadd a7, s6, a7\n\tadd a3, a3, s2\n\t"
            "add a7, a7, a1\n\tmul a3, a3, s10\n\tandi a1, a2, 16\n\tslli a1, a1, 0x7\n\tandi a2, a2, 15\n\t"
            "add a1, a1, a3\n\tadd a3, a2, s1\n\tadd a1, a1, t2\n\tslli a3, a3, 0x6\n\tsub a2, s11, a2\n\t"
            "add a1, a1, a3\n\tsub a3, s11, t3\n\tminu a2, a2, a3\n\tslli t4, a2, 0x6\n\t"
            "5:\n\tlw a3, -1984(a4)\n\tbnez a3, 5b\n\tsw a7, -2036(a4)\n\tsw a1, -2048(a4)\n\tlw a3, 4(s5)\n\t"
            "sw t5, -2040(a4)\n\tsw t4, -2016(a4)\n\taddi a3, a3, 1\n\tsw s9, -1984(a4)\n\tadd t3, t3, a2\n\t"
            "sw a3, 4(s5)\n\tbltu t0, t3, 7f\n\tlw a7, 0(t6)\n\tj 4b\n\t"
            "7:\n\taddi t6, t6, 4\n\tbeq s0, t6, 8f\n\tlw a7, 0(t6)\n\taddi s3, s3, 4\n\tj 6b\n\t"
            "8:\n\taddi sp, sp, 48\n\t"
            :
            : [p] "r"(prm)
            : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a1", "a2", "a3", "a4", "a7", "s0", "s1", "s2", "s3", "s5", "s6",
              "s9", "s10", "s11", "memory");
        issued += *cnt - c0;
        noc_async_read_barrier(noc_index);
    }
    (void)before;
    return issued;
}

// (CPIDIV_SET=mem) L1 words through a volatile pointer, as the KDA prefill's mask writers did: word by word, each load's
// AND and store before the next load (mask1), or 8 loads before any store (mask8); a unit = one word
#define CPIDIV_MASK_M 0xFFFF0000u
static void __attribute__((noinline)) mask1(uint32_t a, uint32_t iters) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    for (uint32_t i = 0; i < iters; ++i) {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            w[k] = w[k] & CPIDIV_MASK_M;
        }
    }
}
static void __attribute__((noinline)) mask8(uint32_t a, uint32_t iters) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    for (uint32_t i = 0; i < iters; ++i) {
        const uint32_t v0 = w[0], v1 = w[1], v2 = w[2], v3 = w[3], v4 = w[4], v5 = w[5], v6 = w[6], v7 = w[7];
        w[0] = v0 & CPIDIV_MASK_M, w[1] = v1 & CPIDIV_MASK_M, w[2] = v2 & CPIDIV_MASK_M, w[3] = v3 & CPIDIV_MASK_M;
        w[4] = v4 & CPIDIV_MASK_M, w[5] = v5 & CPIDIV_MASK_M, w[6] = v6 & CPIDIV_MASK_M, w[7] = v7 & CPIDIV_MASK_M;
    }
}
// (mem) dn_ctrl's 0/1 tile walk (moe_decode_experts_common.hpp rec_onehot8 over rec_unit_picks): a unit = one pick:
// its word loaded (the record's token | weight), the token's place in a bfp8 tile's mantissas computed, a byte stored
// there. walkv: through volatile pointers (as the op), walkp: plain loads (the MoE down op's fast form). The picks are
// the scratch's words 0..7 (d: token d & 0xffff), the tile 1 KB after them; the result is the last byte stored's word.
template <typename P>
static inline void walk_one(P p, uint32_t tile, uint32_t k) {
    const uint32_t n = p[k] & 0xffff;
    const uint32_t y = n % 32, x = k;
    volatile tt_l1_ptr uint8_t* t8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile + (n / 32) * 1088 + 64);
    t8[((y / 16) * 2 + x / 16) * 256 + (y % 16) * 16 + x % 16] = 0x40;
}
static void __attribute__((noinline)) walkv(uint32_t a, uint32_t tile, uint32_t iters) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    for (uint32_t i = 0; i < iters; ++i) {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            walk_one(p, tile, k);
        }
    }
}
static void __attribute__((noinline)) walkp(uint32_t a, uint32_t tile, uint32_t iters) {
    for (uint32_t i = 0; i < iters; ++i) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(a);
        asm volatile("" ::: "memory");  // (the plain loads read again each iteration, as each item's walk does)
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            walk_one(p, tile, k);
        }
    }
}

// (CPIDIV_SET=walk) the 0/1 tile walk's pick (walkv's code as the compiler made it: lw;
// srli / slli / andi x3; mul by 1088; add / slli / add / add; sb) in inline assembly, and four variants each changing
// one thing, to find where the device spends the ~1.4 cycles a pick orrery does not (21.2 against 19.8):
//   walk18 mode 0  the pick as compiled (W0)          mode 1  no store: the address xor'ed into a register (W1)
//   walk19 mode 0  an add in place of the mul (W2)    mode 1  no load: the pick's word from a register (W3)
//   walk20 mode 0  the store to a fixed address (its address not from the chain: W4)
// Picks 0..7 from the scratch's words (token d & 0xffff), the tile 1 KB after the scratch (its byte 64 + ...), the
// value the last byte stored's word (W0, W2, W3, W4) or 0 (W1: the xor of an even number of equal addresses).
#define CPIDIV_PICK(LD, MUL, ST, K)                                                                            \
    LD                                                                                                         \
    "srli %[y], %[t], 5\n"                                                                                     \
    "slli %[x], %[t], 1\n"                                                                                     \
    "andi %[y], %[y], 2047\n"                                                                              \
    "andi %[t], %[t], 15\n"                                                                                    \
    MUL                                                                                                        \
    "andi %[x], %[x], 32\n"                                                                                    \
    "add %[x], %[x], %[t]\n"                                                                                   \
    "slli %[x], %[x], 4\n"                                                                                     \
    "add %[y], %[y], %[tb]\n"                                                                                  \
    "add %[y], %[y], %[x]\n"                                                                                   \
    ST
#define CPIDIV_LD(K) "lw %[t], " K "(%[p])\n"
#define CPIDIV_LDR(K) "addi %[t], %[dv], 0\n"
#define CPIDIV_MUL "mul %[y], %[y], %[m]\n"
#define CPIDIV_ADDM "add %[y], %[y], %[m]\n"
#define CPIDIV_SB(K) "sb %[v], " K "(%[y])\n"
#define CPIDIV_XO(K) "xor %[acc], %[acc], %[y]\n"
#define CPIDIV_SBF(K) "sb %[v], " K "(%[tb])\n"
#define CPIDIV_WALK8(LDM, MUL, STM)                                                                               \
    CPIDIV_PICK(LDM("0"), MUL, STM("0"), "0") CPIDIV_PICK(LDM("4"), MUL, STM("1"), "1")                          \
    CPIDIV_PICK(LDM("8"), MUL, STM("2"), "2") CPIDIV_PICK(LDM("12"), MUL, STM("3"), "3")                        \
    CPIDIV_PICK(LDM("16"), MUL, STM("4"), "4") CPIDIV_PICK(LDM("20"), MUL, STM("5"), "5")                       \
    CPIDIV_PICK(LDM("24"), MUL, STM("6"), "6") CPIDIV_PICK(LDM("28"), MUL, STM("7"), "7")
#define CPIDIV_WALKF(NAME, LDM, MUL, STM)                                                                         \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t tile, uint32_t d, uint32_t iters) {       \
        uint32_t t = 0, x = 0, y = 0, acc = 0;                                                                    \
        const uint32_t m = 1088, tb = tile + 64, v = 0x40;                                                        \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_WALK8(LDM, MUL, STM)                                                              \
                         : [t] "=&r"(t), [x] "=&r"(x), [y] "=&r"(y), [acc] "+r"(acc)                              \
                         : [p] "r"(a), [m] "r"(m), [tb] "r"(tb), [v] "r"(v), [dv] "r"(d)                          \
                         : "memory");                                                                             \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_WALKF(walk_w0, CPIDIV_LD, CPIDIV_MUL, CPIDIV_SB)
CPIDIV_WALKF(walk_w1, CPIDIV_LD, CPIDIV_MUL, CPIDIV_XO)
CPIDIV_WALKF(walk_w2, CPIDIV_LD, CPIDIV_ADDM, CPIDIV_SB)
CPIDIV_WALKF(walk_w3, CPIDIV_LDR, CPIDIV_MUL, CPIDIV_SB)
CPIDIV_WALKF(walk_w4, CPIDIV_LD, CPIDIV_MUL, CPIDIV_SBF)

// (CPIDIV_SET=gap) what follows a mul or a store: a unit = an op, then K independent addis,
// then an instruction that uses the op's result (mul) or a load (store):
//   mulk  (ops 21..24, mode 0)  mul y, y0, m; K x addi x, x, 1; add acc, acc, y          (K = 0, 1, 2, 3)
//   addk  (ops 21..24, mode 1)  the same with an add in place of the mul (the reference)
//   sblk  (ops 25..28, mode 0)  sb v, 0(tb); K x addi; lw t, 0(p); add acc, acc, t       (the same byte every unit)
//   sbnk  (ops 25..28, mode 1)  the same with the store to a new 16-byte region every unit (8 regions, 16 B apart)
// The value: acc (mulk / addk: 8 x iters x the op's result + 0; sb: 8 x iters x the loaded word).
#define CPIDIV_ADDI1 "addi %[x], %[x], 1\n"
#define CPIDIV_GAP0 ""
#define CPIDIV_GAP1 CPIDIV_ADDI1
#define CPIDIV_GAP2 CPIDIV_ADDI1 CPIDIV_ADDI1
#define CPIDIV_GAP3 CPIDIV_ADDI1 CPIDIV_ADDI1 CPIDIV_ADDI1
#define CPIDIV_OPU(OP, GAP) OP " %[y], %[y0], %[m]\n" GAP "add %[acc], %[acc], %[y]\n"
#define CPIDIV_OPU8(OP, GAP) CPIDIV_OPU(OP, GAP) CPIDIV_OPU(OP, GAP) CPIDIV_OPU(OP, GAP) CPIDIV_OPU(OP, GAP) \
    CPIDIV_OPU(OP, GAP) CPIDIV_OPU(OP, GAP) CPIDIV_OPU(OP, GAP) CPIDIV_OPU(OP, GAP)
#define CPIDIV_OPK(NAME, OP, GAP)                                                                                 \
    static uint32_t __attribute__((noinline)) NAME(uint32_t y0, uint32_t m, uint32_t iters) {                     \
        uint32_t x = 0, y = 0, acc = 0;                                                                           \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_OPU8(OP, GAP) : [x] "+r"(x), [y] "=&r"(y), [acc] "+r"(acc)                        \
                         : [y0] "r"(y0), [m] "r"(m) : "memory");                                                  \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_OPK(mulk0, "mul", CPIDIV_GAP0)
CPIDIV_OPK(mulk1, "mul", CPIDIV_GAP1)
CPIDIV_OPK(mulk2, "mul", CPIDIV_GAP2)
CPIDIV_OPK(mulk3, "mul", CPIDIV_GAP3)
CPIDIV_OPK(addk0, "add", CPIDIV_GAP0)
CPIDIV_OPK(addk1, "add", CPIDIV_GAP1)
CPIDIV_OPK(addk2, "add", CPIDIV_GAP2)
CPIDIV_OPK(addk3, "add", CPIDIV_GAP3)
#define CPIDIV_SBU(OFF, GAP) "sb %[v], " OFF "(%[tb])\n" GAP "lw %[t], 0(%[p])\n" "add %[acc], %[acc], %[t]\n"
#define CPIDIV_SBK(NAME, GAP, O0, O1, O2, O3, O4, O5, O6, O7)                                                     \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t tile, uint32_t iters) {                   \
        uint32_t x = 0, t = 0, acc = 0;                                                                           \
        const uint32_t tb = tile + 64, v = 0x40;                                                                  \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_SBU(O0, GAP) CPIDIV_SBU(O1, GAP) CPIDIV_SBU(O2, GAP) CPIDIV_SBU(O3, GAP)          \
                         CPIDIV_SBU(O4, GAP) CPIDIV_SBU(O5, GAP) CPIDIV_SBU(O6, GAP) CPIDIV_SBU(O7, GAP)          \
                         : [x] "+r"(x), [t] "=&r"(t), [acc] "+r"(acc)                                             \
                         : [p] "r"(a), [tb] "r"(tb), [v] "r"(v) : "memory");                                      \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_SBK(sblk0, CPIDIV_GAP0, "0", "0", "0", "0", "0", "0", "0", "0")
CPIDIV_SBK(sblk1, CPIDIV_GAP1, "0", "0", "0", "0", "0", "0", "0", "0")
CPIDIV_SBK(sblk2, CPIDIV_GAP2, "0", "0", "0", "0", "0", "0", "0", "0")
CPIDIV_SBK(sblk3, CPIDIV_GAP3, "0", "0", "0", "0", "0", "0", "0", "0")
CPIDIV_SBK(sbnk0, CPIDIV_GAP0, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk1, CPIDIV_GAP1, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk2, CPIDIV_GAP2, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk3, CPIDIV_GAP3, "0", "16", "32", "48", "64", "80", "96", "112")

// (CPIDIV_SET=gap2) the store-to-a-new-region case of gap (sb new + K = 1..3
// addis, lw: ~16.6 cycles a unit on the device whatever K, against 11 + K with K = 0 or the same byte) at more gaps,
// and with word stores:
//   ops 29..33 mode 0: sb to a new 16-byte region a unit, K = 4 / 5 / 6 / 8 / 12 addis, then lw and its use
//   ops 29..32 mode 1: sw to a new 16-byte region a unit, K = 0 / 1 / 2 / 4 addis, then lw and its use
#define CPIDIV_GAP4 CPIDIV_GAP2 CPIDIV_GAP2
#define CPIDIV_GAP5 CPIDIV_GAP4 CPIDIV_ADDI1
#define CPIDIV_GAP6 CPIDIV_GAP4 CPIDIV_GAP2
#define CPIDIV_GAP8 CPIDIV_GAP4 CPIDIV_GAP4
#define CPIDIV_GAP12 CPIDIV_GAP8 CPIDIV_GAP4
CPIDIV_SBK(sbnk4, CPIDIV_GAP4, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk5, CPIDIV_GAP5, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk6, CPIDIV_GAP6, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk8, CPIDIV_GAP8, "0", "16", "32", "48", "64", "80", "96", "112")
CPIDIV_SBK(sbnk12, CPIDIV_GAP12, "0", "16", "32", "48", "64", "80", "96", "112")
#define CPIDIV_SWU(OFF, GAP) "sw %[v], " OFF "(%[tb])\n" GAP "lw %[t], 0(%[p])\n" "add %[acc], %[acc], %[t]\n"
#define CPIDIV_SWK(NAME, GAP)                                                                                     \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t tile, uint32_t iters) {                   \
        uint32_t x = 0, t = 0, acc = 0;                                                                           \
        const uint32_t tb = tile + 64, v = 0x40404040;                                                            \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_SWU("0", GAP) CPIDIV_SWU("16", GAP) CPIDIV_SWU("32", GAP) CPIDIV_SWU("48", GAP)   \
                         CPIDIV_SWU("64", GAP) CPIDIV_SWU("80", GAP) CPIDIV_SWU("96", GAP) CPIDIV_SWU("112", GAP) \
                         : [x] "+r"(x), [t] "=&r"(t), [acc] "+r"(acc)                                             \
                         : [p] "r"(a), [tb] "r"(tb), [v] "r"(v) : "memory");                                      \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_SWK(swnk0, CPIDIV_GAP0)
CPIDIV_SWK(swnk1, CPIDIV_GAP1)
CPIDIV_SWK(swnk2, CPIDIV_GAP2)
CPIDIV_SWK(swnk4, CPIDIV_GAP4)

// (CPIDIV_SET=walk2) walk's W2 changed two things (the mul to an add, and so the store's
// address from tile + 64 + k to tile + 1152 + k): op 34 mode 0 = the mul kept, the store at tile + 1152 + k (fixed);
// mode 1 = the add, the store at tile + 64 + k (fixed). With W0 (mul, tile + 64 + k), W2 (add, tile + 1152 + k) and
// W4 (mul, fixed tile + 64 + k) they split the 0.5 cycle a pick between the mul and the store's address.
#define CPIDIV_SBF2(K) "sb %[v], " K "(%[tb2])\n"
#define CPIDIV_WALKF2(NAME, LDM, MUL, STM, OFF)                                                                   \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t tile, uint32_t d, uint32_t iters) {       \
        uint32_t t = 0, x = 0, y = 0, acc = 0;                                                                    \
        const uint32_t m = 1088, tb = tile + 64, v = 0x40, tb2 = tile + 64 + OFF;                                 \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_WALK8(LDM, MUL, STM)                                                              \
                         : [t] "=&r"(t), [x] "=&r"(x), [y] "=&r"(y), [acc] "+r"(acc)                              \
                         : [p] "r"(a), [m] "r"(m), [tb] "r"(tb), [v] "r"(v), [dv] "r"(d), [tb2] "r"(tb2)          \
                         : "memory");                                                                             \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_WALKF2(walk_w5, CPIDIV_LD, CPIDIV_MUL, CPIDIV_SBF2, 1088)
CPIDIV_WALKF2(walk_w6, CPIDIV_LD, CPIDIV_ADDM, CPIDIV_SBF2, 0)


// (CPIDIV_SET=walk3) the walk's two leftovers (the mul ~0.5 and the store
// ~0.6 cycle a pick more on the device than in orrery, while gap's mul and store cases agree):
//   walk35 / 36 / 37  an addi makes the mul's operand, G = 0 / 1 / 2 independent addis, the mul (mode 0; mode 1 an
//                     add), 3 independent addis, the result used (gap's mulk3 had a loop-invariant operand)
//   walk38            the operand from a load: lw; andi; mul (mode 1 add); 3 addis; use (the walk's chain)
//   walk39            sb v, K(tb); lw t, 0(p); use; 8 addis: mode 0 K = 0..7 (bytes of one 16-byte group, as the
//                     walk's 8 picks of a token), mode 1 K = 0 (the same byte)
//   walk40            mode 0: as walk39 with K = 0, 16, .. 112 (a new group each); mode 1: sb v, K(tb) K = 0..7 and 10
//                     addis, no load (the walk's spacing between its stores)
#define CPIDIV_MFU(OP, GAP) "addi %[y], %[y0], 1\n" GAP OP " %[y], %[y], %[m]\n" CPIDIV_GAP3 "add %[acc], %[acc], %[y]\n"
#define CPIDIV_MFU8(OP, GAP) CPIDIV_MFU(OP, GAP) CPIDIV_MFU(OP, GAP) CPIDIV_MFU(OP, GAP) CPIDIV_MFU(OP, GAP) \
    CPIDIV_MFU(OP, GAP) CPIDIV_MFU(OP, GAP) CPIDIV_MFU(OP, GAP) CPIDIV_MFU(OP, GAP)
#define CPIDIV_MFK(NAME, OP, GAP)                                                                                 \
    static uint32_t __attribute__((noinline)) NAME(uint32_t y0, uint32_t m, uint32_t iters) {                     \
        uint32_t x = 0, y = 0, acc = 0;                                                                           \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_MFU8(OP, GAP) : [x] "+r"(x), [y] "=&r"(y), [acc] "+r"(acc)                        \
                         : [y0] "r"(y0), [m] "r"(m) : "memory");                                                  \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_MFK(mfm0, "mul", CPIDIV_GAP0)
CPIDIV_MFK(mfa0, "add", CPIDIV_GAP0)
CPIDIV_MFK(mfm1, "mul", CPIDIV_GAP1)
CPIDIV_MFK(mfa1, "add", CPIDIV_GAP1)
CPIDIV_MFK(mfm2, "mul", CPIDIV_GAP2)
CPIDIV_MFK(mfa2, "add", CPIDIV_GAP2)
#define CPIDIV_MLU(OP) "lw %[t], 0(%[p])\n" "andi %[y], %[t], 2047\n" OP " %[y], %[y], %[m]\n" CPIDIV_GAP3 \
    "add %[acc], %[acc], %[y]\n"
#define CPIDIV_MLK(NAME, OP)                                                                                      \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t iters) {                                  \
        uint32_t x = 0, y = 0, t = 0, acc = 0;                                                                    \
        const uint32_t m = 1088;                                                                                  \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(CPIDIV_MLU(OP) CPIDIV_MLU(OP) CPIDIV_MLU(OP) CPIDIV_MLU(OP)                              \
                         CPIDIV_MLU(OP) CPIDIV_MLU(OP) CPIDIV_MLU(OP) CPIDIV_MLU(OP)                              \
                         : [x] "+r"(x), [y] "=&r"(y), [t] "=&r"(t), [acc] "+r"(acc)                               \
                         : [p] "r"(a), [m] "r"(m) : "memory");                                                    \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_MLK(mlm, "mul")
CPIDIV_MLK(mla, "add")
#define CPIDIV_GAP10 CPIDIV_GAP8 CPIDIV_GAP2
#define CPIDIV_SBL(OFF) "sb %[v], " OFF "(%[tb])\n" "lw %[t], 0(%[p])\n" "add %[acc], %[acc], %[t]\n" CPIDIV_GAP8
#define CPIDIV_SBL8(O0, O1, O2, O3, O4, O5, O6, O7) CPIDIV_SBL(O0) CPIDIV_SBL(O1) CPIDIV_SBL(O2) CPIDIV_SBL(O3) \
    CPIDIV_SBL(O4) CPIDIV_SBL(O5) CPIDIV_SBL(O6) CPIDIV_SBL(O7)
#define CPIDIV_SBS(OFF) "sb %[v], " OFF "(%[tb])\n" CPIDIV_GAP10
#define CPIDIV_SBQ(NAME, BODY)                                                                                    \
    static uint32_t __attribute__((noinline)) NAME(uint32_t a, uint32_t tile, uint32_t iters) {                   \
        uint32_t x = 0, t = 0, acc = 0;                                                                           \
        const uint32_t tb = tile + 64, v = 0x40;                                                                  \
        for (uint32_t i = 0; i < iters; ++i) {                                                                    \
            asm volatile(BODY : [x] "+r"(x), [t] "=&r"(t), [acc] "+r"(acc)                                        \
                         : [p] "r"(a), [tb] "r"(tb), [v] "r"(v) : "memory");                                      \
        }                                                                                                         \
        return acc;                                                                                               \
    }
CPIDIV_SBQ(sbg8, CPIDIV_SBL8("0", "1", "2", "3", "4", "5", "6", "7"))
CPIDIV_SBQ(sbg1, CPIDIV_SBL8("0", "0", "0", "0", "0", "0", "0", "0"))
CPIDIV_SBQ(sbgn, CPIDIV_SBL8("0", "16", "32", "48", "64", "80", "96", "112"))
CPIDIV_SBQ(sbgs, CPIDIV_SBS("0") CPIDIV_SBS("1") CPIDIV_SBS("2") CPIDIV_SBS("3") CPIDIV_SBS("4") CPIDIV_SBS("5")
                 CPIDIV_SBS("6") CPIDIV_SBS("7"))


// (CPIDIV_SET=walk4) walk3's store then load (+1.7 / +2.2 cycles a unit to the group stored
// before, none to a new group, none in gap where the stores came every 11-14 cycles): a unit = sb; G addis; lw; use;
// K addis, so the store's period and its gap to the load apart:
//   walk41 .. walk43  the same byte, G = 0, K = 0 / 2, 4 / 6, 8 / 10 (the period)
//   walk44            the group's bytes 0..7, G = 0, K = 0 / 4
//   walk45 / walk46   the same byte, period as K = 8: G = 1, K = 7 / G = 2, K = 6; G = 4, K = 4 / G = 6, K = 2
#define CPIDIV_GAP7 CPIDIV_GAP6 CPIDIV_ADDI1
#define CPIDIV_GAP10 CPIDIV_GAP8 CPIDIV_GAP2
#define CPIDIV_SGU(OFF, G, K) "sb %[v], " OFF "(%[tb])\n" G "lw %[t], 0(%[p])\n" "add %[acc], %[acc], %[t]\n" K
#define CPIDIV_SG8(G, K, O0, O1, O2, O3, O4, O5, O6, O7) CPIDIV_SGU(O0, G, K) CPIDIV_SGU(O1, G, K) CPIDIV_SGU(O2, G, K) \
    CPIDIV_SGU(O3, G, K) CPIDIV_SGU(O4, G, K) CPIDIV_SGU(O5, G, K) CPIDIV_SGU(O6, G, K) CPIDIV_SGU(O7, G, K)
#define CPIDIV_SAME(G, K) CPIDIV_SG8(G, K, "0", "0", "0", "0", "0", "0", "0", "0")
#define CPIDIV_GRP(G, K) CPIDIV_SG8(G, K, "0", "1", "2", "3", "4", "5", "6", "7")
CPIDIV_SBQ(sgs_0_0, CPIDIV_SAME(CPIDIV_GAP0, CPIDIV_GAP0))
CPIDIV_SBQ(sgs_0_2, CPIDIV_SAME(CPIDIV_GAP0, CPIDIV_GAP2))
CPIDIV_SBQ(sgs_0_4, CPIDIV_SAME(CPIDIV_GAP0, CPIDIV_GAP4))
CPIDIV_SBQ(sgs_0_6, CPIDIV_SAME(CPIDIV_GAP0, CPIDIV_GAP6))
CPIDIV_SBQ(sgs_0_8, CPIDIV_SAME(CPIDIV_GAP0, CPIDIV_GAP8))
CPIDIV_SBQ(sgs_0_10, CPIDIV_SAME(CPIDIV_GAP0, CPIDIV_GAP10))
CPIDIV_SBQ(sgg_0_0, CPIDIV_GRP(CPIDIV_GAP0, CPIDIV_GAP0))
CPIDIV_SBQ(sgg_0_4, CPIDIV_GRP(CPIDIV_GAP0, CPIDIV_GAP4))
CPIDIV_SBQ(sgs_1_7, CPIDIV_SAME(CPIDIV_GAP1, CPIDIV_GAP7))
CPIDIV_SBQ(sgs_2_6, CPIDIV_SAME(CPIDIV_GAP2, CPIDIV_GAP6))
CPIDIV_SBQ(sgs_4_4, CPIDIV_SAME(CPIDIV_GAP4, CPIDIV_GAP4))
CPIDIV_SBQ(sgs_6_2, CPIDIV_SAME(CPIDIV_GAP6, CPIDIV_GAP2))

CPIDIV_DEF(add, "add")
CPIDIV_DEF(mul, "mul")
CPIDIV_DEF(div, "div")
CPIDIV_DEF(divu, "divu")
CPIDIV_DEF(rem, "rem")
CPIDIV_DEF(remu, "remu")

// (CPIDIV_SET=walk5) the walk with a token of its own a pick, as dn_ctrl's rec_onehot8
// (transposed: y = the token's row in the tile, so each pick's byte lands in another 16-byte group): the scratch's
// words 0..7 at a hold the tokens (d & 0xffff) + k S, the upper half as d's
//   walk47  mode 0 walkv, mode 1 walkp, S = 3 (one tile row, 8 rows of the tile apart)
//   walk48  mode 0 W0 (the pick as compiled, inline assembly), mode 1 W2 (an add for the mul), S = 3
//   walk49  mode 0 W0, mode 1 walkv, S = 17 (the tokens over 4 tile rows: the mul's product changes)
// (the result: the word pick 0 writes, zeroed first: 0x40 for d's token 0)
// (CPIDIV_SET=walk6) dn_ctrl's 0/1 tile build per item, with the op's own code: packed_unit,
// rec_unit_picks and rec_onehot8 copied from moe_decode_experts_common.hpp under a w6_ prefix,
// on records made here as route_build makes them (local = 72 experts; `rows` records of rec_bytes each: cnt[e] uint8,
// off[e] uint16 at rec_off, the picks from rec_hdr on, a uint32 each: weight bits << 16 | token). The units: 3 G of
// `d` picks each (unit u: expert u, its picks in record 0 (mode 0) or split over the records (mode 1), tokens
// (7 u + 3 k) mod (32 rows)); item j (a unit of the case, the units here per item) is
//   walk50  (dn_ctrl's DC-BW: the slots' walk) for s < G: rec_onehot8(unit G (j+1 mod 3) + s, 0) then
//           rec_onehot8(unit G (j mod 3) + s, 0x40) into the slot's bfp8 tiles (transposed, row stride G x 1088)
//   walk51  (DC-BM: the scatter's row marks) for s < G: rec_unit_picks(unit G (j mod 3) + s) or'ing 1 << s into
//           the marks word of the pick's tile row
// a = G (1 .. 8), rows: 2 (op 50 / 51) or 4 (op 52 / 53, the same walks). iters x 8 items. The result: the marks' or
// (walk51), or the tiles' first mantissa word of slot 0's first tile row (walk50).
namespace w6 {
constexpr uint32_t local = 72;
constexpr uint32_t rec_off() { return (local + 3) / 4 * 4; }
constexpr uint32_t rec_hdr() { return (rec_off() + 2 * local + 63) / 64 * 64; }
constexpr uint32_t rec_bytes() { return rec_hdr() + 4 * 32 * 16; }
struct UnitLists {
    uint32_t start, size, expert;
};
struct PackedUnit {
    uint32_t start, size, expert;
    bool live;
};
template <uint32_t G>
inline PackedUnit packed_unit(const UnitLists& l, uint32_t n, uint32_t i, uint32_t s) {
    const uint32_t u = G * i + s;
    volatile tt_l1_ptr uint16_t* start = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l.start);
    volatile tt_l1_ptr uint16_t* size = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l.size);
    volatile tt_l1_ptr uint16_t* expert = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l.expert);
    if (u >= n) {
        return {0, 0, expert[0], false};
    }
    return {start[u], size[u], expert[u], true};
}
template <uint32_t rows, typename F>
inline void rec_unit_picks(uint32_t recs, const PackedUnit& u, F&& fn) {
    uint32_t skip = u.start, i = 0;
    for (uint32_t b = 0; b < rows && i < u.size; ++b) {
        const uint32_t rec = recs + b * rec_bytes();
        const uint32_t c = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(rec)[u.expert];
        if (skip >= c) {
            skip -= c;
            continue;
        }
        const uint32_t first = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rec + rec_off())[u.expert] + skip;
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + rec_hdr()) + first;
        uint32_t take = c - skip;
        if (take > u.size - i) {
            take = u.size - i;
        }
        for (uint32_t k = 0; k < take; ++k) {
            fn(i++, p[k]);
        }
        skip = 0;
    }
}
template <uint32_t rows>
inline void rec_onehot8(
    uint32_t dst, uint32_t recs, const PackedUnit& u, bool transposed, uint8_t value, uint32_t row_stride) {
    rec_unit_picks<rows>(recs, u, [&](uint32_t i, uint32_t pick) {
        const uint32_t n = pick & 0xffff;
        const uint32_t y = transposed ? n % 32 : i, x = transposed ? i : n % 32;
        volatile tt_l1_ptr uint8_t* t8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst + (n / 32) * row_stride + 64);
        t8[((y / 16) * 2 + x / 16) * 256 + (y % 16) * 16 + x % 16] = value;
    });
}
// the records and unit lists at area (records, then the lists, then the tiles: G x rows x 1088 bytes, zeroed)
template <uint32_t rows>
inline UnitLists make(uint32_t area, uint32_t G, uint32_t size, uint32_t split) {
    const uint32_t n = 3 * G;
    for (uint32_t b = 0; b < rows; ++b) {
        const uint32_t rec = area + b * rec_bytes();
        volatile tt_l1_ptr uint8_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(rec);
        volatile tt_l1_ptr uint16_t* off = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rec + rec_off());
        volatile tt_l1_ptr uint32_t* pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec + rec_hdr());
        uint32_t o = 0;
        for (uint32_t e = 0; e < local; ++e) {
            // (expert e < n: unit e's picks, all in record 0 or size / rows a record and the rest in the last)
            uint32_t c = 0, k0 = 0;
            if (e < n) {
                if (split) {
                    c = size / rows + (b == rows - 1 ? size % rows : 0);
                    k0 = b * (size / rows);
                } else {
                    c = b == 0 ? size : 0;
                }
            }
            cnt[e] = c;
            off[e] = o;
            for (uint32_t k = 0; k < c; ++k) {
                pk[o + k] = (0x3f80u << 16) | ((7 * e + 3 * (k0 + k)) % (32 * rows));
            }
            o += c;
        }
    }
    const uint32_t lists = area + rows * rec_bytes();
    const UnitLists l{lists, lists + 2 * 64, lists + 4 * 64};
    volatile tt_l1_ptr uint16_t* st = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l.start);
    volatile tt_l1_ptr uint16_t* sz = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l.size);
    volatile tt_l1_ptr uint16_t* ex = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l.expert);
    for (uint32_t u = 0; u < n; ++u) {
        st[u] = 0, sz[u] = size, ex[u] = u;
    }
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lists + 6 * 64);
    for (uint32_t w = 0; w < G * rows * 1088 / 4; ++w) {
        t[w] = 0;
    }
    return l;
}
template <uint32_t G, uint32_t rows>
static uint32_t __attribute__((noinline)) bw(uint32_t recs, UnitLists ul, uint32_t tiles, uint32_t items) {
    constexpr uint32_t ptile = 1088, row_stride = G * ptile;
    for (uint32_t j = 0; j < items; ++j) {
        const uint32_t i = j % 3, prev = (j + 1) % 3;
        for (uint32_t s = 0; s < G; ++s) {
            const uint32_t dst = tiles + s * ptile;
            if (j >= 2) {
                rec_onehot8<rows>(dst, recs, packed_unit<G>(ul, 3 * G, prev, s), true, 0, row_stride);
            }
            rec_onehot8<rows>(dst, recs, packed_unit<G>(ul, 3 * G, i, s), true, 0x40, row_stride);
        }
    }
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles + 64)[0];
}
template <uint32_t G, uint32_t rows>
static uint32_t __attribute__((noinline)) bm(uint32_t recs, UnitLists ul, uint32_t marks, uint32_t items) {
    volatile tt_l1_ptr uint32_t* hits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(marks);
    uint32_t acc = 0;
    for (uint32_t j = 0; j < items; ++j) {
        for (uint32_t r = 0; r < rows; ++r) {
            hits[r] = 0;
        }
        for (uint32_t s = 0; s < G; ++s) {
            rec_unit_picks<rows>(recs, packed_unit<G>(ul, 3 * G, j % 3, s), [&](uint32_t, uint32_t pick) {
                hits[(pick & 0xffff) / 32] |= 1u << s;
            });
        }
        acc |= hits[0];
    }
    return acc;
}
template <uint32_t rows>
static uint32_t run(uint32_t op, uint32_t area, uint32_t G, uint32_t size, uint32_t split, uint32_t items) {
    // (the records and lists made by the case's first run only: its key in the word before them; the second, timed
    // warm, finds them and walks at once, the tiles as the first run left them)
    volatile tt_l1_ptr uint32_t* key = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(area - 4);
    const uint32_t want = 0xB0000000u | (op << 24) | (rows << 20) | (G << 12) | (size << 4) | split;
    const uint32_t lists = area + rows * rec_bytes();
    UnitLists l{lists, lists + 2 * 64, lists + 4 * 64};
    if (*key != want) {
        l = make<rows>(area, G, size, split);
        *key = want;
    }
    const uint32_t recs = area, tiles = area + rows * rec_bytes() + 6 * 64;
    if (op == 0) {
        switch (G) {
            case 1: return bw<1, rows>(recs, l, tiles, items);
            case 2: return bw<2, rows>(recs, l, tiles, items);
            case 4: return bw<4, rows>(recs, l, tiles, items);
            default: return bw<8, rows>(recs, l, tiles, items);
        }
    }
    switch (G) {
        case 1: return bm<1, rows>(recs, l, tiles, items);
        case 2: return bm<2, rows>(recs, l, tiles, items);
        case 4: return bm<4, rows>(recs, l, tiles, items);
        default: return bm<8, rows>(recs, l, tiles, items);
    }
}
}  // namespace w6

static uint32_t run_case(uint32_t op, uint32_t mode, uint32_t a, uint32_t d, uint32_t iters, uint32_t scratch,
                         volatile uint32_t* local) {
    if (op >= 6) {  // the scratch's 64 words and the local buffer's 16 hold d
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
        for (uint32_t i = 0; i < 64; ++i) {
            w[i] = d;
        }
        for (uint32_t i = 0; i < 16; ++i) {
            local[i] = d;
        }
        w[64] = 0;  // the copy's destination's first word
        const uint32_t at = scratch + a;
        if (op == 90 || op == 91 || op == 99) {  // (rq3: dn_ctrl's pick: the pick words, tokens (7 k + 3) mod 32, a new row each)
            volatile tt_l1_ptr uint32_t* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
            for (uint32_t i = 0; i < 8; ++i) {
                q[i] = (7 * i + 3) % 32;
            }
        }
        if (op >= 47 && op <= 49) {  // (walk5: a token of its own a pick)
            volatile tt_l1_ptr uint32_t* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
            const uint32_t step = op == 49 ? 17 : 3;
            for (uint32_t i = 0; i < 8; ++i) {
                q[i] = (d & 0xffff0000u) | ((d + step * i) & 0xffffu);
            }
            // (the words pick 0 writes, zeroed: the result is then its byte alone, 0x40, for d's token 0)
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0] = 0;
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64 + 1088)[0] = 0;
        }
        switch (op * 2 + (mode & 1)) {
            case 12: return dep_lw(at, iters);
            case 13: return ind_lw(at, iters);
            case 14: sw_near(at, d, iters); return w[0];
            case 15: sw_far(at, d, iters); return w[0];
            case 16: copy64(scratch, scratch + 256, iters); return w[64];
            case 108: widen16(scratch, scratch + 256, iters); return w[64];  // (widen)
            case 110: move32(scratch, scratch + 256, iters); return w[64];   // (widen)
            // (CPIDIV_SET=lsq, the store queue around a row move; every form stores d (the row's first word) first)
            case 112: lq_l8s8(scratch, scratch + 256, d, iters); return w[64];
            case 113: lq_l8s8n2(scratch, scratch + 256, d, iters); return w[64];
            case 114: lq_l8s8n4(scratch, scratch + 256, d, iters); return w[64];
            case 115: lq_l8s8n6(scratch, scratch + 256, d, iters); return w[64];
            case 116: lq_l8s8n10(scratch, scratch + 256, d, iters); return w[64];
            case 117: lq_l8n8s8(scratch, scratch + 256, d, iters); return w[64];
            case 118: lq_l8s7(scratch, scratch + 256, d, iters); return w[64];
            case 119: lq_l8s6(scratch, scratch + 256, d, iters); return w[64];
            case 120: lq_l8s5(scratch, scratch + 256, d, iters); return w[64];
            case 121: lq_l8s4(scratch, scratch + 256, d, iters); return w[64];
            case 122: lq_l8s3p1(scratch, scratch + 256, d, iters); return w[64];
            case 123: lq_l16s8(scratch, scratch + 256, d, iters); return w[64];
            case 124: lq_l8s8far(scratch, scratch + 256, d, iters); return w[64];
            case 125: lq_s8l8(scratch, scratch + 256, d, iters); return w[64];
            case 126: lq_l4s8(scratch, scratch + 256, d, iters); return w[64];
            case 127: lq_l8s16(scratch, scratch + 256, d, iters); return w[64];
            // (CPIDIV_SET=rq, a load then K independent addis; L1 (mode 0) or local RAM (mode 1); the result: the
            // addis' count, 8 x K x iters)
            case 136: return rq_k0(at, iters);
            case 137: return rq_k0(reinterpret_cast<uint32_t>(local), iters);
            case 138: return rq_k1(at, iters);
            case 139: return rq_k1(reinterpret_cast<uint32_t>(local), iters);
            case 140: return rq_k2(at, iters);
            case 141: return rq_k2(reinterpret_cast<uint32_t>(local), iters);
            case 142: return rq_k3(at, iters);
            case 143: return rq_k3(reinterpret_cast<uint32_t>(local), iters);
            case 144: return rq_k4(at, iters);
            case 145: return rq_k4(reinterpret_cast<uint32_t>(local), iters);
            case 146: return rq_k6(at, iters);
            case 147: return rq_k6(reinterpret_cast<uint32_t>(local), iters);
            case 148: return rq_k8(at, iters);
            case 149: return rq_k8(reinterpret_cast<uint32_t>(local), iters);
            case 150: return rq_k12(at, iters);
            case 151: return rq_k12(reinterpret_cast<uint32_t>(local), iters);
            case 152: return rq2_k2(at, iters);
            case 153: return rq2_k6(at, iters);
            // (CPIDIV_SET=rq2, the same with K 5 / 7 / 9 / 10 and the 64-nop tail; the result as rq's)
            case 154: return rq_k5(at, iters);
            case 155: return rq_k5(reinterpret_cast<uint32_t>(local), iters);
            case 156: return rq_k7(at, iters);
            case 157: return rq_k7(reinterpret_cast<uint32_t>(local), iters);
            case 158: return rq_k9(at, iters);
            case 159: return rq_k9(reinterpret_cast<uint32_t>(local), iters);
            case 160: return rq_k10(at, iters);
            case 161: return rq_k10(reinterpret_cast<uint32_t>(local), iters);
            case 162: return rqn_k0(at, iters);
            case 163: return rqn_k0(reinterpret_cast<uint32_t>(local), iters);
            case 164: return rqn_k2(at, iters);
            case 165: return rqn_k2(reinterpret_cast<uint32_t>(local), iters);
            case 166: return rqn_k6(at, iters);
            case 167: return rqn_k6(reinterpret_cast<uint32_t>(local), iters);
            // (CPIDIV_SET=rq3, a load read at position j / two loads / dn_ctrl's pick; the result: not checked)
            case 168: return rq3_j1(at, iters);
            case 169: return rq3_j3(at, iters);
            case 170: return rq3_j5(at, iters);
            case 171: return rq3_j7(at, iters);
            case 172: return rq3_j9(at, iters);
            case 173: return rq3_h5(at, iters);
            case 174: return rq3_p1s(at, iters);
            case 175: return rq3_p1f(at, iters);
            case 176: return rq3_p2s(at, iters);
            case 177: return rq3_p2f(at, iters);
            case 178: return rq3_p0s(at, iters);
            case 179: return rq3_p0f(at, iters);
            case 180: return pk_asis(at, scratch + 1024, iters);
            case 181: return pk_use1(at, scratch + 1024, iters);
            case 182: return pk_nosb(at, scratch + 1024, iters);
            case 183: return pk_nold(at, scratch + 1024, iters);
            // (CPIDIV_SET=rq4, the step's widen loop and its variants, the load bursts)
            case 184: case 185: case 186: case 187: return prps(op * 2 + (mode & 1) - 184, scratch, iters);
            case 188: return rq4_l3n8(at, iters);
            case 189: return rq4_l4n8(at, iters);
            case 190: return rq4_p2j3(at, iters);
            case 191: return rq4_p1j7(at, iters);
            case 192: return rq4_l2n4(at, iters);
            case 193: return rq4_l2j1a4(at, iters);
            case 194: return rq4_l1j1a4(at, iters);
            case 195: return rq4_l4n4(at, iters);
            case 196: return rq4_w8(at, iters);
            case 197: return rq4_wj5(at, iters);
            case 198: return pk_nosb_same(at, scratch + 1024, iters);
            // (CPIDIV_SET=rq5, the step reader's row move and history copy issue as compiled; the rows at
            // scratch + 16 KB (8 x 64 B), the destinations at + 32 KB (8 x 256 B) / the copies' sources at + 20 KB
            // (4 KB), their destinations at + 40 KB (3 x 1 KB))
            case 200: return mv_asis(scratch + 16384, scratch + 32768, iters);
            case 201: return mv_nost(scratch + 16384, scratch + 32768, iters);
            case 202: return mv_nold(scratch + 16384, scratch + 32768, iters);
            case 203: return mv_nofl(scratch + 16384, scratch + 32768, iters);
            case 204: return hc_run(1, scratch + 20480, scratch + 40960, iters);
            case 205: return hc_run(0, scratch + 20480, scratch + 40960, iters);
            // (CPIDIV_SET=wq, the mHC stream write reader's make_wq loop as compiled and its variants)
            case 206: case 207: case 208: case 209: case 210: case 211:
                return wq_run(op * 2 + (mode & 1) - 206, scratch, iters);
            // (CPIDIV_SET=prwd, decode_prepare's widen loop as captured and its variants)
            case 128: case 129: case 130: case 131: case 132: case 133: case 134: case 135:
                return prwd(op * 2 + (mode & 1) - 128, scratch, local, iters);
            case 18: return dep_lw(reinterpret_cast<uint32_t>(local), iters);
            case 19: return ind_lw(reinterpret_cast<uint32_t>(local), iters);
            case 20: return swlw_word(at, d, iters);
            case 21: return swlw_region(at, d, iters);
            case 22: return swlw_far(at, d, iters);
            case 24: sh_near(at, d, iters); return w[0];
            case 25: sh_far(at, d, iters); return w[0];
            case 26: sb_near(at, d, iters); return w[0];
            case 27: sb_far(at, d, iters); return w[0];
            case 28: return sh_lhu(at, d, iters);
            case 29: return sh_lw(at, d, iters);
            case 30: mask1(at, iters); return w[0];
            case 31: mask8(at, iters); return w[0];
            case 32: walkv(at, scratch + 1024, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 33: walkp(at, scratch + 1024, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 36: walk_w0(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 37: return walk_w1(at, scratch + 1024, d, iters);
            case 38: walk_w2(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64 + 1088)[0];
            case 39: walk_w3(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 40: walk_w4(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 42: return mulk0(a, d, iters);
            case 43: return addk0(a, d, iters);
            case 44: return mulk1(a, d, iters);
            case 45: return addk1(a, d, iters);
            case 46: return mulk2(a, d, iters);
            case 47: return addk2(a, d, iters);
            case 48: return mulk3(a, d, iters);
            case 49: return addk3(a, d, iters);
            case 50: return sblk0(at, scratch + 1024, iters);
            case 51: return sbnk0(at, scratch + 1024, iters);
            case 52: return sblk1(at, scratch + 1024, iters);
            case 53: return sbnk1(at, scratch + 1024, iters);
            case 54: return sblk2(at, scratch + 1024, iters);
            case 55: return sbnk2(at, scratch + 1024, iters);
            case 56: return sblk3(at, scratch + 1024, iters);
            case 57: return sbnk3(at, scratch + 1024, iters);
            case 58: return sbnk4(at, scratch + 1024, iters);
            case 59: return swnk0(at, scratch + 1024, iters);
            case 60: return sbnk5(at, scratch + 1024, iters);
            case 61: return swnk1(at, scratch + 1024, iters);
            case 62: return sbnk6(at, scratch + 1024, iters);
            case 63: return swnk2(at, scratch + 1024, iters);
            case 64: return sbnk8(at, scratch + 1024, iters);
            case 65: return swnk4(at, scratch + 1024, iters);
            case 66: return sbnk12(at, scratch + 1024, iters);
            case 68: walk_w5(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64 + 1088)[0];
            case 69: walk_w6(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 70: return mfm0(a, d, iters);
            case 71: return mfa0(a, d, iters);
            case 72: return mfm1(a, d, iters);
            case 73: return mfa1(a, d, iters);
            case 74: return mfm2(a, d, iters);
            case 75: return mfa2(a, d, iters);
            case 76: return mlm(at, iters);
            case 77: return mla(at, iters);
            case 78: return sbg8(at, scratch + 1024, iters);
            case 79: return sbg1(at, scratch + 1024, iters);
            case 80: return sbgn(at, scratch + 1024, iters);
            case 81: return sbgs(at, scratch + 1024, iters);
            case 82: return sgs_0_0(at, scratch + 1024, iters);
            case 83: return sgs_0_2(at, scratch + 1024, iters);
            case 84: return sgs_0_4(at, scratch + 1024, iters);
            case 85: return sgs_0_6(at, scratch + 1024, iters);
            case 86: return sgs_0_8(at, scratch + 1024, iters);
            case 87: return sgs_0_10(at, scratch + 1024, iters);
            case 88: return sgg_0_0(at, scratch + 1024, iters);
            case 89: return sgg_0_4(at, scratch + 1024, iters);
            case 90: return sgs_1_7(at, scratch + 1024, iters);
            case 91: return sgs_2_6(at, scratch + 1024, iters);
            case 92: return sgs_4_4(at, scratch + 1024, iters);
            case 93: return sgs_6_2(at, scratch + 1024, iters);
            case 94: walkv(at, scratch + 1024, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 95: walkp(at, scratch + 1024, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 96: walk_w0(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 97: walk_w2(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64 + 1088)[0];
            case 98: walk_w0(at, scratch + 1024, d, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            case 99: walkv(at, scratch + 1024, iters); return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 1024 + 64)[0];
            // (walk6: dn_ctrl's 0/1 tile build: a = G, d = the picks a unit, mode = split over the records; 8 x iters items)
            case 100: return w6::run<2>(0, scratch + 8192, a, d, 0, 8 * iters);
            case 101: return w6::run<2>(0, scratch + 8192, a, d, 1, 8 * iters);
            case 102: return w6::run<2>(1, scratch + 8192, a, d, 0, 8 * iters);
            case 103: return w6::run<2>(1, scratch + 8192, a, d, 1, 8 * iters);
            case 104: return w6::run<4>(0, scratch + 8192, a, d, 0, 8 * iters);
            case 105: return w6::run<4>(0, scratch + 8192, a, d, 1, 8 * iters);
            case 106: return w6::run<4>(1, scratch + 8192, a, d, 0, 8 * iters);
            case 107: return w6::run<4>(1, scratch + 8192, a, d, 1, 8 * iters);
            default: return 0xDEADBEEF;
        }
    }
    switch (op * 2 + (mode & 1)) {
        case 0: return dep_add(a, d, iters);
        case 1: return ind_add(a, d, iters);
        case 2: return dep_mul(a, d, iters);
        case 3: return ind_mul(a, d, iters);
        case 4: return dep_div(a, d, iters);
        case 5: return ind_div(a, d, iters);
        case 6: return dep_divu(a, d, iters);
        case 7: return ind_divu(a, d, iters);
        case 8: return dep_rem(a, d, iters);
        case 9: return ind_rem(a, d, iters);
        case 10: return dep_remu(a, d, iters);
        case 11: return ind_remu(a, d, iters);
        default: return 0xDEADBEEF;
    }
}

// (CPIDIV_PARTNER): NCRISC as a partner on BRISC's core
// while BRISC times the cases (risc 4 + K), until BRISC writes the program's key to the flag (at ring + 12 KB, 16-byte
// aligned): K 0 polls the flag behind a fence (noc_semaphore_wait's loop), 1 the same without the fence, 2 polls its
// NIU's status register (no L1 load in the loop but the flag's, once every 64 polls), 3 writes 1 KB of its L1 to its
// own L1 through the NoC and waits for the acks, 4 reads 1 KB from DRAM into its L1 and waits. Which other users of a
// core's L1 slow a RISC's loads and stores (decode_prepare's widen loop: 81.5 cycles a turn in the op, 51 alone)
static void partner(uint32_t kind, uint32_t ring, uint32_t out_addr, uint32_t key) {
    volatile tt_l1_ptr uint32_t* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 12288);
    const uint32_t src = ring + 12288 + 64, dst = src + 1024;
    switch (kind) {
        case 0:
            do {
                asm volatile("fence" ::: "memory");
            } while (*flag != key);
            break;
        case 1:
            while (*flag != key) {
            }
            break;
        case 2:
            for (;;) {
                for (uint32_t i = 0; i < 64; ++i) {
                    (void)NOC_STATUS_READ_REG(noc_index, NIU_MST_WR_ACK_RECEIVED);
                }
                asm volatile("fence" ::: "memory");
                if (*flag == key) break;
            }
            break;
        case 3: {
            const uint64_t self = get_noc_addr(my_x[noc_index], my_y[noc_index], dst, noc_index);
            do {
                noc_async_write(src, self, 1024, noc_index);
                noc_async_write_barrier(noc_index);
                asm volatile("fence" ::: "memory");
            } while (*flag != key);
            break;
        }
        default: {
            const uint64_t from = get_noc_addr_from_bank_id<true>(0, out_addr, noc_index);
            do {
                noc_async_read(from, dst, 1024, noc_index);
                noc_async_read_barrier(noc_index);
                asm volatile("fence" ::: "memory");
            } while (*flag != key);
            break;
        }
    }
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t risc = get_arg_val<uint32_t>(2);
    const uint32_t iters = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t B = 8;  // DRAM banks (the rows' 64-byte pages interleaved over them)

    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ring = get_write_ptr(cb);
    constexpr uint32_t key = get_compile_time_arg_val(1);
    if (risc >= 16) {  // (a partner, CPIDIV_PARTNER)
        partner(risc - 16, ring, out_addr, key);
        return;
    }
    // (risc 2 / 3 = BRISC / NCRISC of one program running both (CPIDIV_BOTH): NCRISC's scratch 4 KB on, apart)
    const uint32_t scratch = ring + 8192 + (risc == 3 ? 4096 : 0);
    volatile uint32_t local[16];  // on the stack: the core's local RAM
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t op = get_arg_val<uint32_t>(5 + 4 * c);
        const uint32_t mode = get_arg_val<uint32_t>(6 + 4 * c);
        const uint32_t a = get_arg_val<uint32_t>(7 + 4 * c);
        const uint32_t d = get_arg_val<uint32_t>(8 + 4 * c);
        uint32_t t[2], v = 0;
        for (uint32_t r = 0; r < 2; ++r) {
            const uint32_t t0 = clk[0];
            v = run_case(op, mode, a, d, iters, scratch, local);
            t[r] = clk[0] - t0;
        }
        const uint32_t slot = base + c;
        volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 64 * slot);
        rec[0] = (0xC0D1u << 16) | c;
        rec[1] = op;
        rec[2] = mode;
        rec[3] = a;
        rec[4] = d;
        rec[5] = iters;
        rec[6] = t[0];
        rec[7] = t[1];
        rec[8] = v;
        rec[9] = risc;
        rec[10] = my_x[0];
        rec[11] = my_y[0];
        for (uint32_t i = 12; i < 16; ++i) {
            rec[i] = 0;
        }
    }
    if (risc >= 4) {  // (the partner stops)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 12288)[0] = key;
    }
    // the records to DRAM after every case (no NoC traffic while a case is timed)
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t slot = base + c;
        noc_async_write(
            ring + 64 * slot, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, noc_index), 64,
            noc_index);
    }
    noc_async_write_barrier(noc_index);
}
