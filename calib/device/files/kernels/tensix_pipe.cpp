// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensix threads working together (tests/test_tensix_pipe.py): what the unpack,
// math and pack threads cost a tile when they hand Dest over to each other, which the one-operation forms of
// tests/kernels/llk_cost.cpp do not show. A compute kernel alone on one core runs `batches` Dest batches; nothing waits
// on another RISC (the unpacker reads whatever CB 0 holds, the packer writes CB 16 by index without a push).
//   1  copy `tiles` tiles CB 0 -> Dest, then pack them to CB 16 (the Dest hand-over each batch: tile_regs_acquire /
//      commit / wait / release, with the program's Dest sync, full or half)
//   2  `tiles` pairs: copy two fp32 tiles CB 0 -> Dest (unpack-to-dest when the program asks), with PIPE_SFPU the
//      SFPU's add of the pair into the first (its init each pair, as ttnn's eltwise_binary_sfpu_kernel.cpp), then pack
//      the first of each pair (the experts op's h stage, GU-H, in small)
//   3  the pack alone, `tiles` tiles a batch (as llk_cost's op 10; with a writer core putting NoC writes into this
//      core's L1 or another core's: tests/kernels/tensix_pipe_writer.cpp)
//   4  the experts op's h (gu_compute.cpp's sum_h, as it is): per item, PIPE_T pairs of fp32 partials from CB 0
//      (unpack-to-dest) added in fp32 Dest, then with PIPE_TAIL h = silu(min(g, limit)) * clamp(u, -limit, limit)
//      times CB 1's column broadcast, rounded to bf16, packed to CB 16; `tiles` items a batch, a Dest hand-over each
// Compile-time args: tiles a batch, batches.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/hardtanh.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/cb_api.h"

namespace {
constexpr uint32_t CB_A = 0, CB_WCOL = 1, CB_OUT = 16;
constexpr uint32_t FMT_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t FMT_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
constexpr uint32_t limit_bits = 0x41200000u, neg_limit_bits = 0xC1200000u;  // (GLM's swiglu limit 10)
}  // namespace

void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr uint32_t batches = get_compile_time_arg_val(1);
    constexpr uint32_t op = PIPE_OP;

    compute_kernel_hw_startup(CB_A, CB_OUT);
    if constexpr (op == 1 || op == 2) {
        copy_init(CB_A);
    }

#if PIPE_OP == 4
    for (uint32_t b = 0; b < batches; ++b) {
        for (uint32_t it = 0; it < tiles; ++it) {  // as gu_compute.cpp's sum_h, an item
            tile_regs_acquire();
            copy_init(CB_A);
            copy_tile(CB_A, 0, 0);
            copy_tile(CB_A, 1, 1);
            for (uint32_t j = 1; j < PIPE_T; ++j) {
                copy_init(CB_A);
                copy_tile(CB_A, 2 * j, 2);
                copy_tile(CB_A, 2 * j + 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
            }
#if PIPE_TAIL
            typecast_tile_init<FMT_FP32, FMT_BF16>();
            typecast_tile<FMT_FP32, FMT_BF16>(0);
            typecast_tile<FMT_FP32, FMT_BF16>(1);
            unary_min_tile_init();
            unary_min_tile(0, limit_bits);
            silu_tile_init();
            silu_tile(0);
            hardtanh_tile_init();
            hardtanh_tile(1, neg_limit_bits, limit_bits);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            unary_bcast_init<BroadcastType::COL>(CB_WCOL);
            unary_bcast<BroadcastType::COL>(CB_WCOL, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            typecast_tile_init<FMT_FP32, FMT_BF16>();
            typecast_tile<FMT_FP32, FMT_BF16>(0);
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, CB_OUT, it);
            tile_regs_release();
        }
    }
    return;
#endif
    for (uint32_t b = 0; b < batches; ++b) {
        tile_regs_acquire();
        if constexpr (op == 1) {
            for (uint32_t t = 0; t < tiles; ++t) {
                copy_tile(CB_A, t, t);
            }
        } else if constexpr (op == 2) {
            for (uint32_t t = 0; t < tiles; ++t) {
                copy_tile(CB_A, 2 * t, 2 * t);
                copy_tile(CB_A, 2 * t + 1, 2 * t + 1);
#if PIPE_SFPU
                add_binary_tile_init();  // (each pair, as ttnn's eltwise_binary_sfpu_kernel.cpp)
                add_binary_tile(2 * t, 2 * t + 1, 2 * t);
#endif
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile<true>(op == 2 ? 2 * t : t, CB_OUT, t);
        }
        tile_regs_release();
    }
}
