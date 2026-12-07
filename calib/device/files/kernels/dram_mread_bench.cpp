// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dram_mread_bench.cpp (from dram_probe_bench.cpp; tests/test_mread_bench.py): a core reads a given list of pages of
// a DRAM tensor (mHC's start replayed as DRAM reads only: each core's own bank order), after a start delay, `group`
// reads a transaction id (ids 1 .. 8), then waits for the groups one by one, timing each on the wall clock.
// Compile-time args: cb, then the tensor's accessor.
//   runtime args: addr, n (reads), req_pages (pages a read, from the listed page on in its bank), group (reads a
//   transaction id; n / group <= 8), rec, slot, delay (cycles from the kernel's start), then n page indices
// Record of 32 words at rec + 128 slot (an L1 shard on this core, no NoC): 0 magic 0xD3A2 << 16 | slot, 1 n, 2 t at
// the kernel's start, 3 t0 (before the first read), 4 t1 (after the last group), 5 t at the last issue, 6 noc, 7 x,
// 8 y, 9 groups, 16 + g the time group g's reads all landed.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t_entry = clk[0];
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t req_pages = get_arg_val<uint32_t>(2);
    const uint32_t group = get_arg_val<uint32_t>(3);
    const uint32_t rec_addr = get_arg_val<uint32_t>(4);
    const uint32_t slot = get_arg_val<uint32_t>(5);
    const uint32_t delay = get_arg_val<uint32_t>(6);
    const auto s = TensorAccessor(args, addr);
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint32_t ring_bytes = get_local_cb_interface(cb).fifo_size;
    const uint8_t own = noc_index;
    const uint32_t bytes = req_pages * s.get_aligned_page_size();
    const uint32_t slots = ring_bytes / bytes;
    const uint32_t groups = n == 0 ? 0 : (n + group - 1) / group;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
    while (clk[0] - t_entry < delay) {
    }
    const uint32_t t0 = clk[0];
    for (uint32_t i = 0; i < n; ++i) {
        if (i % group == 0) {
            noc_async_read_set_trid(1 + i / group, own);
        }
        noc_async_read(s.get_noc_addr(get_arg_val<uint32_t>(7 + i), 0, own), ring + (i % slots) * bytes, bytes, own);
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
    rec[0] = (0xD3A2u << 16) | slot;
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
