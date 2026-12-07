// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Small reads from other cores' L1, one read list a reader (tests/test_l1_small_read_bench.py; a
// bench telling a hot source tile apart from small reads simply running faster: KDA's recurrence reader read a pair's
// T rows as one 256 B read from a tile three or four cores read at once, or as T reads of 64 B from T tiles, and the
// second ran 7 % faster on the device). Runtime args: 0 rec (an L1 shard on this core), 1 slot, 2 count, 3 n_targets,
// 4 .. 3 + n_targets the targets (NoC x | y << 8), then `count` words (target index << 16 | offset >> 4): read i
// takes `bytes` from that target's L1 at this program's source CB's address (the same on every core) plus the offset,
// into a scratch ring. Every read is issued at once (as the recurrence reader issues its bundle), then one barrier.
// The core times itself on the wall clock (AI clock cycles) and writes 16 words at rec + 64 slot: 0 magic
// 0xD3A2 << 16 | slot, 1 count, 2 t0 (before the first read), 3 t1 (after the barrier), 4 t at the last issue,
// 5 bytes, 6 the logical-free NoC x | y << 8 of this core. CT args: 0 source CB, 1 ring CB, 2 bytes, 3 the ring's
// bytes, 4 the arm's number (unused: a generic_op program is cached by its CT args, cores and CBs).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t n_targets = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_src = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dst = get_compile_time_arg_val(1);
    constexpr uint32_t bytes = get_compile_time_arg_val(2);
    constexpr uint32_t ring_bytes = get_compile_time_arg_val(3);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t src = get_local_cb_interface(cb_src).fifo_wr_ptr;
    const uint32_t ring = get_local_cb_interface(cb_dst).fifo_wr_ptr;
    const uint32_t list = 4 + n_targets;
    const uint32_t t0 = clk[0];
    uint32_t dst = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t w = get_arg_val<uint32_t>(list + i);
        const uint32_t xy = get_arg_val<uint32_t>(4 + (w >> 16));
        const uint64_t from = get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, src + ((w & 0xFFFF) << 4));
        noc_async_read(from, ring + dst, bytes);
        dst += bytes;
        if (dst >= ring_bytes) {
            dst = 0;
        }
    }
    const uint32_t t_issue = clk[0];
    noc_async_read_barrier();
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 64 * slot);
    rec[0] = (0xD3A2u << 16) | slot;
    rec[1] = count;
    rec[2] = t0;
    rec[3] = t1;
    rec[4] = t_issue;
    rec[5] = bytes;
    rec[6] = my_x[0] | (my_y[0] << 8);
}
