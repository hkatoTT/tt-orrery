// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensix instructions' own costs (tests/test_tensix_seq.py; orrery's Tensix back end):
// a compute kernel alone on one core whose math thread issues one fixed instruction
// sequence (TSQ_OP, a define) `units` times a Dest batch, `batches` batches (the host times trace replays at two batch
// counts: the difference over the batches is the units' time). Only the forms the LLK itself uses, so that nothing
// waits on what never comes: SFPU instructions (no waits), FPU instructions that read no Src (ZEROACC, SETRWC), the
// SFPU's wait for the FPU (STALLWAIT, as the LLK's SFPU start), and SrcB taken by the math thread itself (SETDVALID,
// MOVD2B, MOVB2D, CLEARDVALID: the LLK's 32-bit unpack-to-dest broadcast). The unpacker and the packer do nothing but
// the Dest batch's hand-over (tile_regs_*). The values in Dest and the SFPU registers do not matter for the time.
//   0  nothing (a batch's own cost)
//   1  SFPNOP x 8
//   2  SFPMAD x 8, each on the one before's result (a chain: the result latency)
//   3  SFPMAD x 8 on 4 registers in turn (independent: the issue rate)
//   4  SFPMAD x 8 on 2 registers in turn (each on the result 2 before)
//   5  SFPLOAD x 8 from Dest to 4 registers in turn
//   6  SFPSTORE x 8 from 4 registers to Dest
//   7  (SFPLOAD, then an SFPMAD on the loaded register) x 4 (the load's latency to its use)
//   8  (SFPSTORE to a Dest row, then SFPLOAD of the same row) x 4 (Dest written then read by the SFPU)
//   9  (SFPSTORE to a Dest row, then SFPLOAD of another row) x 4 (the control of 8)
//   10 ZEROACC of one Dest row x 8 (an FPU instruction on Dest, no Src)
//   11 (ZEROACC of a row, STALLWAIT SFPU for MATH, SFPLOAD of that row) x 4 (the FPU's write, then the SFPU reads)
//   12 (SETDVALID SrcB, MOVD2B one row, MOVB2D 8 rows x 2, CLEARDVALID SrcB) x 2 (Dest -> SrcB -> Dest); NOT RUN by the
//      test: tt-llk's audit calls a raw SETDVALID on Blackhole ISA-unsupported (MOVB2D might wait for SrcB forever)
//   13 SETRWC x 8 (no Src cleared)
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
#define TSQ_X2(I) I; I
#define TSQ_X4(I) TSQ_X2(I); TSQ_X2(I)
#define TSQ_X8(I) TSQ_X4(I); TSQ_X4(I)
namespace {
using namespace ckernel;
constexpr uint32_t LD = sfpi::SFPLOAD_MOD0_FMT_SRCB, ST = sfpi::SFPSTORE_MOD0_FMT_SRCB;

template <uint32_t op>
inline __attribute__((always_inline)) void tsq_unit() {
    if constexpr (op == 1) {
        TSQ_X8(TTI_SFPNOP);
    } else if constexpr (op == 2) {
        TSQ_X8(TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, 0));
    } else if constexpr (op == 3) {
        TSQ_X2(TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG0, p_sfpu::LREG0, 0);
               TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpu::LREG1, 0);
               TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG2, p_sfpu::LREG2, 0);
               TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG3, p_sfpu::LREG3, 0));
    } else if constexpr (op == 4) {
        TSQ_X4(TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpu::LREG0, 0);
               TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG1, p_sfpu::LREG1, 0));
    } else if constexpr (op == 5) {
        TSQ_X2(TTI_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_7, 0); TTI_SFPLOAD(p_sfpu::LREG1, LD, ADDR_MOD_7, 2);
               TTI_SFPLOAD(p_sfpu::LREG2, LD, ADDR_MOD_7, 4); TTI_SFPLOAD(p_sfpu::LREG3, LD, ADDR_MOD_7, 6));
    } else if constexpr (op == 6) {
        TSQ_X2(TTI_SFPSTORE(p_sfpu::LREG0, ST, ADDR_MOD_7, 0); TTI_SFPSTORE(p_sfpu::LREG1, ST, ADDR_MOD_7, 2);
               TTI_SFPSTORE(p_sfpu::LREG2, ST, ADDR_MOD_7, 4); TTI_SFPSTORE(p_sfpu::LREG3, ST, ADDR_MOD_7, 6));
    } else if constexpr (op == 7) {
        TSQ_X4(TTI_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_7, 0);
               TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpu::LREG1, 0));
    } else if constexpr (op == 8) {
        TSQ_X4(TTI_SFPSTORE(p_sfpu::LREG0, ST, ADDR_MOD_7, 8); TTI_SFPLOAD(p_sfpu::LREG1, LD, ADDR_MOD_7, 8));
    } else if constexpr (op == 9) {
        TSQ_X4(TTI_SFPSTORE(p_sfpu::LREG0, ST, ADDR_MOD_7, 8); TTI_SFPLOAD(p_sfpu::LREG1, LD, ADDR_MOD_7, 40));
    } else if constexpr (op == 10) {
        TSQ_X8(TTI_ZEROACC(p_zeroacc::CLR_SPECIFIC, 0, 0, ADDR_MOD_1, 4));
    } else if constexpr (op == 11) {
        TSQ_X4(TTI_ZEROACC(p_zeroacc::CLR_SPECIFIC, 0, 0, ADDR_MOD_1, 4);
               TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
               TTI_SFPLOAD(p_sfpu::LREG0, LD, ADDR_MOD_7, 8));
    } else if constexpr (op == 12) {
        TSQ_X2(TTI_SETDVALID(0b10);
               TTI_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movd2b::MOV_1_ROW, 0);
               TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, 16);
               TTI_MOVB2D(p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET, ADDR_MOD_3, p_movb2d::MOV_8_ROW_BRCST, 24);
               TTI_CLEARDVALID(0b10, 0));
    } else if constexpr (op == 13) {
        TSQ_X8(TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F));
    }
}

template <uint32_t op, uint32_t units>
inline void tsq_batch() {
    for (uint32_t u = 0; u < units; ++u) {
        tsq_unit<op>();
    }
}
}  // namespace
#endif

void kernel_main() {
    constexpr uint32_t units = get_compile_time_arg_val(0);
    constexpr uint32_t batches = get_compile_time_arg_val(1);
    constexpr uint32_t CB_A = 0, CB_OUT = 16;
    compute_kernel_hw_startup(CB_A, CB_OUT);
    copy_init(CB_A);           // (the math thread's address modifiers 0 .. 3)
    exp_tile_init<false>();    // (ADDR_MOD_7 with zero increments, as the LLK's SFPU init)
    for (uint32_t b = 0; b < batches; ++b) {
        tile_regs_acquire();
        MATH((tsq_batch<TSQ_OP, units>()));
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
    }
}
