// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// orrery's Tensix table (tests/test_llk_cost.py): a compute kernel alone on one core that runs
// `batches` Dest batches of `tiles` tiles of one LLK operation (LLK_OP, a define), then packs `pack` tiles a batch.  No
// data movement kernel: the unpacker reads whatever its CBs hold (the values do not matter for the time) and the packer
// writes out of order into its CB by index, so nothing waits on another RISC, except in the spill / reload form (16),
// which hands each batch through CB 24 on the compute's own threads.
//   1 copy (unpack + datacopy)   2 matmul   3 FPU mul   4 FPU add   5 SFPU mul   6 SFPU exp   7 SFPU recip
//   8 SFPU sigmoid   9 SFPU typecast fp32 -> bf16   10 nothing (the pack alone)   11 SFPU mul and add with an init
//   before each (the switches)   12 the same with the inits once   13 transpose   14 reduce (row sum)
//   16 copy, pack to CB 24, then copy from CB 24 and pack (the spill and reload)
//   17 matmul accumulating all `tiles` K tiles into Dest tile 0 (an output tile's K loop: each MVMUL block on the
//      rows the one before wrote)
//   18 transpose_dest<true, false> of each Dest tile (32-bit Dest, within the faces: the 1M top-512's form, its
//      MOVD2B / TRNSPSRCB / MOVB2A / MOVB2D)   19 transpose_dest<false,
//      true> (16-bit Dest, the faces too)   20 transpose_dest<true, true> (32-bit Dest, the faces too)
// Compile-time args: tiles a batch, batches, tiles packed a batch.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/cb_api.h"

namespace {
constexpr uint32_t CB_A = 0, CB_B = 1, CB_OUT = 16, CB_MID = 24;
constexpr uint32_t FMT_FP32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t FMT_BF16 = static_cast<uint32_t>(DataFormat::Float16_b);
}  // namespace

void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr uint32_t batches = get_compile_time_arg_val(1);
    constexpr uint32_t npack = get_compile_time_arg_val(2);
    constexpr uint32_t op = LLK_OP;

    if constexpr (op == 2 || op == 17) {
        compute_kernel_hw_startup(CB_A, CB_B, CB_OUT);
        matmul_init(CB_A, CB_B);
    } else if constexpr (op == 3 || op == 4 || op == 14) {
        compute_kernel_hw_startup(CB_A, CB_B, CB_OUT);
    } else {
        compute_kernel_hw_startup(CB_A, CB_OUT);
    }
    if constexpr (op == 1 || op == 16) {
        copy_init(CB_A);
    } else if constexpr (op == 3) {
        mul_init(CB_A, CB_B, false);
    } else if constexpr (op == 4) {
        add_init(CB_A, CB_B);
    } else if constexpr (op == 5) {
        mul_binary_tile_init();
    } else if constexpr (op == 6) {
        exp_tile_init<false>();
    } else if constexpr (op == 7) {
        recip_tile_init();
    } else if constexpr (op == 8) {
        sigmoid_tile_init();
    } else if constexpr (op == 9) {
        typecast_tile_init<FMT_FP32, FMT_BF16>();
    } else if constexpr (op == 12) {
        mul_binary_tile_init();
    } else if constexpr (op == 13) {
        transpose_init(CB_A);
    } else if constexpr (op == 18) {
        transpose_dest_init<true, false>(CB_A);
    } else if constexpr (op == 19) {
        transpose_dest_init<false, true>(CB_A);
    } else if constexpr (op == 20) {
        transpose_dest_init<true, true>(CB_A);
    } else if constexpr (op == 14) {
        reconfig_data_format(CB_B, CB_A);  // (REDUCE_ROW SUM: the scaler to SrcA, the data to SrcB)
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_A, CB_B, CB_OUT);
    }

    for (uint32_t b = 0; b < batches; ++b) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < tiles; ++t) {
            if constexpr (op == 1 || op == 16) {
                copy_tile(CB_A, t, t);
            } else if constexpr (op == 2) {
                matmul_tiles(CB_A, CB_B, t, t, t);
            } else if constexpr (op == 17) {
                matmul_tiles(CB_A, CB_B, t, t, 0);
            } else if constexpr (op == 3) {
                mul_tiles(CB_A, CB_B, t, t, t);
            } else if constexpr (op == 4) {
                add_tiles(CB_A, CB_B, t, t, t);
            } else if constexpr (op == 5) {
                mul_binary_tile(t, t, t);
            } else if constexpr (op == 6) {
                exp_tile<false>(t);
            } else if constexpr (op == 7) {
                recip_tile(t);
            } else if constexpr (op == 8) {
                sigmoid_tile(t);
            } else if constexpr (op == 9) {
                typecast_tile<FMT_FP32, FMT_BF16>(t);
            } else if constexpr (op == 11) {
                mul_binary_tile_init();
                mul_binary_tile(t, t, t);
                add_binary_tile_init();
                add_binary_tile(t, t, t);
            } else if constexpr (op == 12) {
                mul_binary_tile(t, t, t);
                add_binary_tile(t, t, t);
            } else if constexpr (op == 13) {
                transpose_tile(CB_A, t, t);
            } else if constexpr (op == 18) {
                transpose_dest<true, false>(t);
            } else if constexpr (op == 19) {
                transpose_dest<false, true>(t);
            } else if constexpr (op == 20) {
                transpose_dest<true, true>(t);
            } else if constexpr (op == 14) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_A, CB_B, t, 0, 0);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (op == 16) {
            cb_reserve_back(CB_MID, tiles);
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile<true>(t, CB_MID, t);
            }
            cb_push_back(CB_MID, tiles);
        } else {
            for (uint32_t t = 0; t < npack; ++t) {
                pack_tile<true>(t, CB_OUT, t);
            }
        }
        tile_regs_release();
        if constexpr (op == 16) {  // the reload: a second batch from CB 24, packed to CB 16
            cb_wait_front(CB_MID, tiles);
            tile_regs_acquire();
            copy_init(CB_MID);
            for (uint32_t t = 0; t < tiles; ++t) {
                copy_tile(CB_MID, t, t);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < tiles; ++t) {
                pack_tile<true>(t, CB_OUT, t);
            }
            tile_regs_release();
            cb_pop_front(CB_MID, tiles);
            copy_init(CB_A);
        }
    }
}
