// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A TRISC's pushes of Tensix instructions and the SFPU's result latencies (tests/test_tt_push_bench.py; orrery's
// Tensix front end): a compute kernel alone on one core whose math thread issues one
// fixed sequence (TPB_OP, a define) `units` times a Dest batch, `batches` batches (the host times trace replays at two
// batch counts, as tests/test_tensix_seq.py: the difference over the batches is the units' time). The unit loop is
// kept a loop (no unrolling, so the compiler makes no REPLAY of its own); the values in Dest and the SFPU registers do
// not matter for the time.
//   0       nothing (a batch's own cost)
//   1 .. 5  SFPNOP x 8 / 16 / 32 / 40 / 64 pushed word by word (the push rate: llk_cost's exp pushes 40 words an element
//           row and takes ~51 cycles, tensix_seq's 8-word units ~10)
//   6, 7    SFPNOP x 48 / 64 pushed, then 40 RISC-V nops (the pushes after an idle stretch: a burst allowance)
//   8       SFPLOADI x 40 (4 registers in turn) pushed; 9 SETRWC (no clear) x 40 pushed (the rate by instruction kind)
//   10      tt-llk's exp element row (llk_cost's sfpu_exp form: its 40 words as the SFPI compiler made them, the INCRWC
//           made an SFPNOP so that Dest's counter stays) pushed word by word
//   11      the same 40 words: the first 32 from the replay buffer (recorded once before the batches), the last 8
//           pushed (as llk_cost's sigmoid takes its exp)
//   12 .. 21  32 instructions from the replay buffer (recorded once; one REPLAY pushed a unit): the SFPU's result
//           latencies without the pushes in the way
//           12 SFPMAD, each on the one before's result (control: tensix_seq's chain, 2 cycles each)
//           13 SFPIADD (immediate, no CC), each on the one before's result
//           14 SFPIADD on 4 registers in turn (control of 13)
//           15 SFPMOV, each on the one before's result
//           16 (SFPEXEXP, then SFPIADD on its result) x 16 (exp's pair)
//           17 (SFP_STOCH_RND, then SFPCAST of its result) x 16 (exp's pair)
//           18 (SFPLOADI lower half, then upper half of the same register) x 16 (exp's constants)
//           19 the same halves into two registers (control of 18)
//           20 SFPABS, each on the one before's result
//           21 SFPSETEXP, each on the one before's result
//   22 .. 27  llk_cost's exp: its element row with the INCRWC kept, and what the INCRWC waits for
//           22 exp's 40 words as llk_cost has them (the INCRWC, rwc_d 2, kept: Dest's counter moves 2 rows a unit)
//           23 the same, the first 32 from the replay buffer (sigmoid's pattern: REPLAY, 8 pushed, INCRWC last)
//           24 SFPLOAD, 37 SFPNOP, SFPSTORE, INCRWC (a store's write to Dest still on its way at the INCRWC)
//           25 the same with the INCRWC an SFPNOP (control of 24)
//           26 39 SFPNOP, INCRWC (the SFPU busy without Dest at the INCRWC)
//           27 INCRWC x 40 (INCRWC's own push, as 9's SETRWC)
//   28 .. 33  llk_cost's exp_tile as tt-llk emits it, a unit one tile: the
//           STALLWAIT(STALL_SFPU, MATH) at the tile's start (word 0xa2800010), 4 faces of 8 element rows (each the 40
//           words with the INCRWC, a RISC-V loop as tt-llk's) and 2 SETRWC a face (D = CR + 8: 0x37120004), the SETRWC
//           that resets D at the tile's end (0x37000004)
//           28 the whole tile; 29 without the STALLWAIT; 30 the face SETRWCs made SFPNOPs; 31 neither
//           32 SFPLOAD, 37 SFPNOP, SFPSTORE, STALLWAIT(STALL_SFPU, MATH) (what the tile's STALLWAIT waits for)
//           33 SFPLOAD, 37 SFPNOP, SFPSTORE, SETRWC (D = CR + 8) (what a face's SETRWC waits for)
//   34 .. 36  the tile's start as tt-llk has it (28 .. 33 matched orrery, so the 8.6 cycles a row of
//           llk_cost's exp are elsewhere): _llk_math_eltwise_sfpu_start_ = set_dst_write_addr (a TT_SETC16 of the Dest
//           target offset, its value made at run time) + the STALLWAIT, _done_ = the SETRWC reset
//           34 four tiles t = 0 .. 3 a unit, each llk's exp_tile (start_(t), 4 faces of 8 rows + inc_dst_face_addr,
//              done_): llk_cost's sfpu_exp batch of 4 tiles
//           35 28 with the SETC16 of tile 0 before its STALLWAIT (one tile a unit)
//           36 SFPLOAD, 37 SFPNOP, SFPSTORE, the SETC16 of tile 0, STALLWAIT(STALL_SFPU, MATH) (what the SETC16 waits for)
//   37 .. 41  where the 4-tile form (34) spends its extra cycles (tile4_llk 6,167 cycles = 48.2 a row
//           on the device, 5,654 in orrery; one tile at t = 0 1,410 on both): the tile index and the switch between tiles
//           37 four tiles at t = 0 a unit (34's loop, the index 0 each time); 38 / 39 / 40 one tile a unit at t = 1 / 2 / 3
//           (34's tile); 41 two tiles a unit, t = 0 then 1
//   100 .. 179  a loop's placement against the instruction fetch's lines (on the
//           device a 2-tile form paid ~4 cycles a turn when its row loop crossed one more 64-byte line): a unit is 32
//           turns of a ring (its body, addi, bnez) placed at the target offset T (0 .. 60 bytes past a 64-byte line in
//           L1, op - 100 = 16 x ring + T / 4), then the SETRWC that resets D. The ring sits where the dispatcher put
//           the kernel (its config ring moves the text by multiples of 16 bytes), so the kernel holds 16 copies, copy
//           k 4 k bytes (mod 64) past copy 0, and jumps to the copy that lands at T in L1 (lla of copy 0, its address
//           mod 64: the same placement on any ring slot and on orrery). Rings: 0 llk_cost's exp element row with
//           its INCRWC (40 words, fp32 Dest as 22), 1 40 SFPNOP, 2 40 dependent addi (no Tensix instruction), 3 14
//           SFPNOP, 4 14 addi (a ring of 42 instructions, 168 bytes, or of 16, 64 bytes)
// Compile-time args: units a batch, batches.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "lltt.h"
#define TPB_X2(I) I; I
#define TPB_X4(I) TPB_X2(I); TPB_X2(I)
#define TPB_X8(I) TPB_X4(I); TPB_X4(I)
#define TPB_X16(I) TPB_X8(I); TPB_X8(I)
#define TPB_X32(I) TPB_X16(I); TPB_X16(I)
#define TPB_NOP8 TPB_X8(TTI_SFPNOP)
#define RV_NOP8 __asm__ __volatile__("nop; nop; nop; nop; nop; nop; nop; nop")
namespace {
using namespace ckernel;

// llk_cost's sfpu_exp element row (bin_64_0_1.bin, 0x204 .. 0x2a0), the INCRWC (0x38008000) made an SFPNOP
#define TPB_EXP_A                                                                                         \
    TTI_INSN(0x7010e000); TTI_INSN(0x7132aa3b); TTI_INSN(0x71383fb8); TTI_INSN(0x86013930);              \
    TTI_INSN(0x710115a5); TTI_INSN(0x8e009337); TTI_INSN(0x90000320); TTI_INSN(0x71427200);              \
    TTI_INSN(0x7148bf31); TTI_INSN(0x84024140); TTI_INSN(0x7112be8e); TTI_INSN(0x7118b5bf);              \
    TTI_INSN(0x84021410); TTI_INSN(0x71422f6e); TTI_INSN(0x71483c09); TTI_INSN(0x84001400);              \
    TTI_INSN(0x7142adad); TTI_INSN(0x71483d2a); TTI_INSN(0x84001400); TTI_INSN(0x7142aa28);              \
    TTI_INSN(0x71483e2a); TTI_INSN(0x84001400); TTI_INSN(0x7142fffb); TTI_INSN(0x71483eff);              \
    TTI_INSN(0x84001400); TTI_INSN(0x7d000330); TTI_INSN(0x84001a00); TTI_INSN(0x89000320);              \
    TTI_INSN(0x84001a10); TTI_INSN(0x747f8000); TTI_INSN(0x77000131); TTI_INSN(0x79000234)
#define TPB_EXP_B                                                                                         \
    TTI_INSN(0x79f01321); TTI_INSN(0x7c000300); TTI_INSN(0x82000100); TTI_INSN(0x79fff331);              \
    TTI_INSN(0x7c000900); TTI_INSN(0x8a00300a); TTI_INSN(0x7200e000); TTI_SFPNOP

#define TPB_EXP_B_INCR                                                                                    \
    TTI_INSN(0x79f01321); TTI_INSN(0x7c000300); TTI_INSN(0x82000100); TTI_INSN(0x79fff331);              \
    TTI_INSN(0x7c000900); TTI_INSN(0x8a00300a); TTI_INSN(0x7200e000); TTI_INSN(0x38008000)
#define TPB_NOP37 TPB_X32(TTI_SFPNOP); TPB_X4(TTI_SFPNOP); TTI_SFPNOP
#define TPB_STALL_SFPU_MATH TTI_INSN(0xa2800010)
#define TPB_SETRWC_FACE TTI_INSN(0x37120004)
#define TPB_SETRWC_TILE TTI_INSN(0x37000004)

// llk_cost's exp_tile (forms 28 .. 31, 35)
template <bool stall, bool setrwc, bool setc16 = false>
inline __attribute__((always_inline)) void tpb_tile() {
    if constexpr (setc16) {
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    }
    if constexpr (stall) {
        TPB_STALL_SFPU_MATH;
    }
#pragma GCC unroll 1
    for (uint32_t f = 0; f < 4; ++f) {
#pragma GCC unroll 1
        for (uint32_t r = 0; r < 8; ++r) {
            TPB_EXP_A; TPB_EXP_B_INCR;
        }
        if constexpr (setrwc) {
            TPB_SETRWC_FACE; TPB_SETRWC_FACE;
        } else {
            TTI_SFPNOP; TTI_SFPNOP;
        }
    }
    TPB_SETRWC_TILE;
}

// tt-llk's exp_tile(t) (form 34): _llk_math_eltwise_sfpu_start_(t), 4 faces (8 rows, then inc_dst_face_addr), done_
inline __attribute__((always_inline)) void tpb_llk_tile(uint32_t t) {
    _llk_math_eltwise_sfpu_start_(t);
#pragma GCC unroll 1
    for (uint32_t f = 0; f < 4; ++f) {
#pragma GCC unroll 1
        for (uint32_t r = 0; r < 8; ++r) {
            TPB_EXP_A; TPB_EXP_B_INCR;
        }
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

// The ring forms 100 .. 179: 16 copies of the ring, copy k's first instruction 4 k bytes (mod 64) past
// copy 0's (no .balign: a text aligned to 64 is not what tt-metal's ELF loader takes); the copy whose L1 address is T
// past a 64-byte line runs (lla of copy 0 and its address mod 64: the same placement on any ring slot and on orrery)
#define TPB_RING_TAIL "addi %0, %0, -1\n\tbnez %0, 5"
#define TPB_RING_COPY(K, BODY) \
    ".skip (50b + " #K " * 4 - .) & 63\n5" #K ":\n\t" BODY TPB_RING_TAIL #K "b\n\tj 99f\n\t"
#define TPB_RING_ASM(BODY)                                                                                     \
    ".option push\n\t.option norvc\n\t.option norelax\n\t"                                                      \
    "lla t2, 50f\n\tandi t2, t2, 63\n\tli t3, %1\n\tsub t3, t3, t2\n\tandi t3, t3, 60\n\t"                     \
    "lla t4, 40f\n\tadd t4, t4, t3\n\tjr t4\n40:\n\t"                                                          \
    "j 50f\n\tj 51f\n\tj 52f\n\tj 53f\n\tj 54f\n\tj 55f\n\tj 56f\n\tj 57f\n\t"                                 \
    "j 58f\n\tj 59f\n\tj 510f\n\tj 511f\n\tj 512f\n\tj 513f\n\tj 514f\n\tj 515f\n"                             \
    "50:\n\t" BODY TPB_RING_TAIL "0b\n\tj 99f\n\t"                                                             \
    TPB_RING_COPY(1, BODY) TPB_RING_COPY(2, BODY) TPB_RING_COPY(3, BODY)                                        \
    TPB_RING_COPY(4, BODY) TPB_RING_COPY(5, BODY) TPB_RING_COPY(6, BODY) TPB_RING_COPY(7, BODY)                \
    TPB_RING_COPY(8, BODY) TPB_RING_COPY(9, BODY) TPB_RING_COPY(10, BODY) TPB_RING_COPY(11, BODY)              \
    TPB_RING_COPY(12, BODY) TPB_RING_COPY(13, BODY) TPB_RING_COPY(14, BODY) TPB_RING_COPY(15, BODY)            \
    "99:\n\t.option pop\n\t"
// llk_cost's exp element row with its INCRWC (22's 40 words, swizzled as TTI_INSN's .4byte)
#define TPB_RING_EXP \
    ".4byte 0xc0438001\n\t.4byte 0xc4caa8ed\n\t.4byte 0xc4e0fee1\n\t.4byte 0x1804e4c2\n\t" \
    ".4byte 0xc4045695\n\t.4byte 0x38024cde\n\t.4byte 0x40000c82\n\t.4byte 0xc509c801\n\t" \
    ".4byte 0xc522fcc5\n\t.4byte 0x10090502\n\t.4byte 0xc44afa39\n\t.4byte 0xc462d6fd\n\t" \
    ".4byte 0x10085042\n\t.4byte 0xc508bdb9\n\t.4byte 0xc520f025\n\t.4byte 0x10005002\n\t" \
    ".4byte 0xc50ab6b5\n\t.4byte 0xc520f4a9\n\t.4byte 0x10005002\n\t.4byte 0xc50aa8a1\n\t" \
    ".4byte 0xc520f8a9\n\t.4byte 0x10005002\n\t.4byte 0xc50bffed\n\t.4byte 0xc520fbfd\n\t" \
    ".4byte 0x10005002\n\t.4byte 0xf4000cc1\n\t.4byte 0x10006802\n\t.4byte 0x24000c82\n\t" \
    ".4byte 0x10006842\n\t.4byte 0xd1fe0001\n\t.4byte 0xdc0004c5\n\t.4byte 0xe40008d1\n\t" \
    ".4byte 0xe7c04c85\n\t.4byte 0xf0000c01\n\t.4byte 0x08000402\n\t.4byte 0xe7ffccc5\n\t" \
    ".4byte 0xf0002401\n\t.4byte 0x2800c02a\n\t.4byte 0xc8038001\n\t.4byte 0xe0020000\n\t"
#define TPB_RING_NOP40 ".rept 40\n\t.4byte 0x3c000002\n\t.endr\n\t"
#define TPB_RING_ADD40 ".rept 40\n\taddi t1, t1, 1\n\t.endr\n\t"
#define TPB_RING_NOP14 ".rept 14\n\t.4byte 0x3c000002\n\t.endr\n\t"
#define TPB_RING_ADD14 ".rept 14\n\taddi t1, t1, 1\n\t.endr\n\t"

template <uint32_t ring, uint32_t T>
inline __attribute__((always_inline)) void tpb_ring() {
    uint32_t n = 32;
    if constexpr (ring == 0) {
        asm volatile(TPB_RING_ASM(TPB_RING_EXP) : "+r"(n) : "n"(T) : "t1", "t2", "t3", "t4", "memory");
    } else if constexpr (ring == 1) {
        asm volatile(TPB_RING_ASM(TPB_RING_NOP40) : "+r"(n) : "n"(T) : "t1", "t2", "t3", "t4", "memory");
    } else if constexpr (ring == 2) {
        asm volatile(TPB_RING_ASM(TPB_RING_ADD40) : "+r"(n) : "n"(T) : "t1", "t2", "t3", "t4", "memory");
    } else if constexpr (ring == 3) {
        asm volatile(TPB_RING_ASM(TPB_RING_NOP14) : "+r"(n) : "n"(T) : "t1", "t2", "t3", "t4", "memory");
    } else {
        asm volatile(TPB_RING_ASM(TPB_RING_ADD14) : "+r"(n) : "n"(T) : "t1", "t2", "t3", "t4", "memory");
    }
    TPB_SETRWC_TILE;
}

constexpr uint32_t IADD_IMM = 5;  // (SFPIADD_MOD1_ARG_IMM | SFPIADD_MOD1_CC_NONE)

// the replay forms' 32 instructions, recorded once (op 11: exp's first 32 words)
template <uint32_t op>
inline __attribute__((always_inline)) void tpb_record() {
    if constexpr (op == 11 || (op >= 12 && op <= 21) || op == 23) {
        lltt::record<lltt::NoExec>(0, 32);
    }
    if constexpr (op == 11 || op == 23) {
        TPB_EXP_A;
    } else if constexpr (op == 12) {
        TPB_X32(TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, 0));
    } else if constexpr (op == 13) {
        TPB_X32(TTI_SFPIADD(1, p_sfpu::LREG3, p_sfpu::LREG3, IADD_IMM));
    } else if constexpr (op == 14) {
        TPB_X8(TTI_SFPIADD(1, p_sfpu::LREG0, p_sfpu::LREG0, IADD_IMM); TTI_SFPIADD(1, p_sfpu::LREG1, p_sfpu::LREG1, IADD_IMM);
               TTI_SFPIADD(1, p_sfpu::LREG2, p_sfpu::LREG2, IADD_IMM); TTI_SFPIADD(1, p_sfpu::LREG3, p_sfpu::LREG3, IADD_IMM));
    } else if constexpr (op == 15) {
        TPB_X32(TTI_SFPMOV(0, p_sfpu::LREG3, p_sfpu::LREG3, 0));
    } else if constexpr (op == 16) {
        TPB_X16(TTI_SFPEXEXP(0, p_sfpu::LREG1, p_sfpu::LREG3, 1); TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG3, 4));
    } else if constexpr (op == 17) {
        TPB_X16(TTI_SFP_STOCH_RND(0, 0, 9, p_sfpu::LREG3, p_sfpu::LREG3, 7);
                TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, 0));
    } else if constexpr (op == 18) {
        TPB_X16(TTI_SFPLOADI(p_sfpu::LREG4, 2, 0x7200); TTI_SFPLOADI(p_sfpu::LREG4, 8, 0xbf31));
    } else if constexpr (op == 19) {
        TPB_X16(TTI_SFPLOADI(p_sfpu::LREG4, 2, 0x7200); TTI_SFPLOADI(p_sfpu::LREG5, 8, 0xbf31));
    } else if constexpr (op == 20) {
        TPB_X32(TTI_SFPABS(0, p_sfpu::LREG3, p_sfpu::LREG3, 0));
    } else if constexpr (op == 21) {
        TPB_X32(TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG1, 0));
    }
}

template <uint32_t op>
inline __attribute__((always_inline)) void tpb_unit() {
    if constexpr (op == 1) {
        TPB_NOP8;
    } else if constexpr (op == 2) {
        TPB_X2(TPB_NOP8);
    } else if constexpr (op == 3) {
        TPB_X4(TPB_NOP8);
    } else if constexpr (op == 4) {
        TPB_X4(TPB_NOP8); TPB_NOP8;
    } else if constexpr (op == 5) {
        TPB_X8(TPB_NOP8);
    } else if constexpr (op == 6) {
        TPB_X4(TPB_NOP8); TPB_X2(TPB_NOP8);
        TPB_X4(RV_NOP8); RV_NOP8;
    } else if constexpr (op == 7) {
        TPB_X8(TPB_NOP8);
        TPB_X4(RV_NOP8); RV_NOP8;
    } else if constexpr (op == 8) {
        TPB_X8(TTI_SFPLOADI(p_sfpu::LREG0, 2, 0x1234); TTI_SFPLOADI(p_sfpu::LREG1, 2, 0x1234);
               TTI_SFPLOADI(p_sfpu::LREG2, 2, 0x1234); TTI_SFPLOADI(p_sfpu::LREG3, 2, 0x1234);
               TTI_SFPLOADI(p_sfpu::LREG4, 2, 0x1234));
    } else if constexpr (op == 9) {
        TPB_X8(TPB_X4(TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F)); TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
    } else if constexpr (op == 10) {
        TPB_EXP_A; TPB_EXP_B;
    } else if constexpr (op == 11) {
        lltt::replay(0, 32);
        TPB_EXP_B;
    } else if constexpr (op >= 12 && op <= 21) {
        lltt::replay(0, 32);
    } else if constexpr (op == 22) {
        TPB_EXP_A; TPB_EXP_B_INCR;
    } else if constexpr (op == 23) {
        lltt::replay(0, 32);
        TPB_EXP_B_INCR;
    } else if constexpr (op == 24) {
        TTI_INSN(0x7010e000); TPB_NOP37; TTI_INSN(0x7200e000); TTI_INSN(0x38008000);
    } else if constexpr (op == 25) {
        TTI_INSN(0x7010e000); TPB_NOP37; TTI_INSN(0x7200e000); TTI_SFPNOP;
    } else if constexpr (op == 26) {
        TPB_NOP37; TTI_SFPNOP; TTI_SFPNOP; TTI_INSN(0x38008000);
    } else if constexpr (op == 27) {
        TPB_X8(TPB_X4(TTI_INSN(0x38008000)); TTI_INSN(0x38008000));
    } else if constexpr (op == 28) {
        tpb_tile<true, true>();
    } else if constexpr (op == 29) {
        tpb_tile<false, true>();
    } else if constexpr (op == 30) {
        tpb_tile<true, false>();
    } else if constexpr (op == 31) {
        tpb_tile<false, false>();
    } else if constexpr (op == 32) {
        TTI_INSN(0x7010e000); TPB_NOP37; TTI_INSN(0x7200e000); TPB_STALL_SFPU_MATH;
    } else if constexpr (op == 33) {
        TTI_INSN(0x7010e000); TPB_NOP37; TTI_INSN(0x7200e000); TPB_SETRWC_FACE;
    } else if constexpr (op == 34) {
#pragma GCC unroll 1
        for (uint32_t t = 0; t < 4; ++t) {
            tpb_llk_tile(t);
        }
    } else if constexpr (op == 35) {
        tpb_tile<true, true, true>();
    } else if constexpr (op == 36) {
        TTI_INSN(0x7010e000); TPB_NOP37; TTI_INSN(0x7200e000);
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
        TPB_STALL_SFPU_MATH;
    } else if constexpr (op == 37) {
#pragma GCC unroll 1
        for (uint32_t t = 0; t < 4; ++t) {
            tpb_llk_tile(0);
        }
    } else if constexpr (op >= 38 && op <= 40) {
        tpb_llk_tile(op - 37);
    } else if constexpr (op == 41) {
        tpb_llk_tile(0);
        tpb_llk_tile(1);
    } else if constexpr (op >= 100 && op < 180) {
        tpb_ring<(op - 100) / 16, ((op - 100) % 16) * 4>();
    }
}

template <uint32_t op, uint32_t units>
inline void tpb_batch() {
#pragma GCC unroll 1
    for (uint32_t u = 0; u < units; ++u) {
        tpb_unit<op>();
    }
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t units = get_compile_time_arg_val(0);
    constexpr uint32_t batches = get_compile_time_arg_val(1);
    constexpr uint32_t CB_A = 0, CB_OUT = 16;
    compute_kernel_hw_startup(CB_A, CB_OUT);
    copy_init(CB_A);         // (the math thread's address modifiers 0 .. 3)
    exp_tile_init<false>();  // (ADDR_MOD_7 with zero increments and the programmable constants, as the exp form)
    MATH((tpb_record<TPB_OP>()));
    for (uint32_t b = 0; b < batches; ++b) {
        tile_regs_acquire();
        MATH((tpb_batch<TPB_OP, units>()));
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}
