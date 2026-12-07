// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode matmul's compute as the consumer of
// dm_form_reader.cpp's weight CB (tests/test_dm_form_bench.py's cb arms): decode_matmul_compute.cpp's main path for one
// tile row of x (mt 1, one K slice), unchanged: per sub-block of sb columns, per chunk of cr K rows, x waited on as it
// lands (CB_X, pushed chunk by chunk by dm_form_ctrl.cpp), the chunk's weights waited on (CB_W), matmul_block on its
// rows (CT arg 0 = 1: none, the weights only consumed, as the op's test switch d2), popped; the sub-block packed to
// CB_OUT (no consumer: 2 tiles of room). Runtime args: ncb (0: an idle core), kc, cr, sb. Compile-time args: no_matmul,
// cb_x, cb_w, cb_out.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t ncb = get_arg_val<uint32_t>(0);
    const uint32_t kc = get_arg_val<uint32_t>(1);
    const uint32_t cr = get_arg_val<uint32_t>(2);
    const uint32_t sb = get_arg_val<uint32_t>(3);
    constexpr bool no_matmul = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t CB_X = get_compile_time_arg_val(1);
    constexpr uint32_t CB_W = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    if (ncb == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_OUT);  // matmul: in0 -> SrcB, in1 -> SrcA
    CircularBuffer x(CB_X), w(CB_W);
    const uint32_t slot = cr * sb, per_sub = (kc + cr - 1) / cr;
    for (uint32_t c0 = 0; c0 < ncb; c0 += sb) {
        const uint32_t sbw = ncb - c0 < sb ? ncb - c0 : sb;
        tile_regs_acquire();
        fill_tile_init();
        for (uint32_t i = 0; i < sbw; ++i) {
            fill_tile(i, 0.0f);
        }
        matmul_block_init(CB_X, CB_W, 0, sbw, 1, kc);
        for (uint32_t g = 0; g < per_sub; ++g) {
            const uint32_t rows = kc - g * cr < cr ? kc - g * cr : cr;
            if (c0 == 0) {
                x.wait_front(g * cr + rows);  // x arrives in chunks
            }
            w.wait_front(slot);
            for (uint32_t r = 0; r < rows && !no_matmul; ++r) {
                matmul_block(CB_X, CB_W, g * cr + r, r * sb, 0, 0, sbw, 1, kc);
            }
            w.pop_front(slot);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CB_OUT, sbw);
        for (uint32_t i = 0; i < sbw; ++i) {
            pack_tile(i, CB_OUT);
        }
        cb_push_back(CB_OUT, sbw);
        tile_regs_release();
    }
    x.pop_front(kc);
}
