// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dram_mread2_bench.cpp (dram_mread_bench.cpp with exact DRAM addresses; tests/test_mread_bench.py): a core reads a list
// of (DRAM bank, address) of `bytes` each (mHC's start replayed with the op's own addresses), after a start delay,
// `group` reads a transaction id (ids 1 .. 8), then waits for the groups one by one, timing each on the wall clock.
// Compile-time args: none used but the CB index (0).
//   runtime args: n (reads), bytes, group, rec, slot, delay, (unused), then n pairs (bank, address)
// Record of 32 words at rec + 128 slot as dram_mread_bench.cpp (magic 0xD3A3).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t_entry = clk[0];
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t bytes = get_arg_val<uint32_t>(1);
    const uint32_t group = get_arg_val<uint32_t>(2);
    const uint32_t rec_addr = get_arg_val<uint32_t>(3);
    const uint32_t slot = get_arg_val<uint32_t>(4);
    const uint32_t delay = get_arg_val<uint32_t>(5);
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint32_t slots = get_local_cb_interface(cb).fifo_size / (bytes ? bytes : 1);
    const uint8_t own = noc_index;
    const uint32_t groups = n == 0 ? 0 : (n + group - 1) / group;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
    while (clk[0] - t_entry < delay) {
    }
    const uint32_t t0 = clk[0];
    for (uint32_t i = 0; i < n; ++i) {
        if (i % group == 0) {
            noc_async_read_set_trid(1 + i / group, own);
        }
        const uint32_t bank = get_arg_val<uint32_t>(7 + 2 * i);
        const uint32_t addr = get_arg_val<uint32_t>(8 + 2 * i);
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, addr - bank_to_dram_offset[bank], own),
                       ring + (i % slots) * bytes, bytes, own);
    }
    const uint32_t t_last = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 128 * slot);
    for (uint32_t g = 0; g < groups; ++g) {
        noc_async_read_barrier_with_trid(1 + g, own);
        rec[16 + g] = clk[0];
    }
    noc_async_read_set_trid(0, own);
    noc_async_read_barrier(own);
    const uint32_t t1 = clk[0];
    rec[0] = (0xD3A3u << 16) | slot;
    rec[1] = n;
    rec[2] = t_entry;
    rec[3] = t0;
    rec[4] = t1;
    rec[5] = t_last;
    rec[6] = own;
    rec[7] = my_x[0];
    rec[8] = my_y[0];
    rec[9] = groups;
}
