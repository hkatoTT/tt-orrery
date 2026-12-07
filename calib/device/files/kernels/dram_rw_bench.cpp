// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM reads with DRAM writes beside them (tests/test_dram_rw_bench.py; orrery's DRAM write path).
// Compile-time args: cb, role (0 reader, 1 writer), then the tensor's accessor.
// Reader (dram_read_bench.cpp's loop, its ids and barriers on its own NOC): `count` requests of `req_pages` pages,
// request i from page first + i page_step, `group` requests a transaction id, `depth` ids in flight.
//   runtime args: addr, first, count, req_pages, page_step, depth, group, rec, slot
// Writer: `count` writes of `bytes` from the CB ring to page first + i page_step (0: the same page each time); with
// `interval` each write issues no sooner than that many cycles after the previous one; with ack_each each write waits
// for its ack (noc_async_write_barrier) before the next, its latency (issue to ack) summed and its min / max kept.
//   runtime args: addr, first, count, bytes, page_step, interval, ack_each, rec, slot
// Both time themselves on the wall clock (AI clock cycles) and write a record of 16 words at rec + 64 slot (an L1
// shard on this core, no NoC): 0 magic 0xD3A0 << 16 | slot, 1 role, 2 t0 (before the first request), 3 t1 (after the
// last barrier), 4 count, 5 latency sum, 6 latency max, 7 latency min, 8 t at the last issue, 9 noc, 10 x, 11 y.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t role = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<2>();
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t rec_addr = get_arg_val<uint32_t>(7);
    const uint32_t slot = get_arg_val<uint32_t>(8);
    const auto s = TensorAccessor(args, addr);
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint8_t own = noc_index;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t t0 = 0, t1 = 0, t_last = 0, lat_sum = 0, lat_max = 0, lat_min = 0xFFFFFFFFu;
    if constexpr (role == 0) {
        const uint32_t req_pages = get_arg_val<uint32_t>(3);
        const uint32_t page_step = get_arg_val<uint32_t>(4);
        const uint32_t depth = get_arg_val<uint32_t>(5);
        const uint32_t group = get_arg_val<uint32_t>(6);
        const uint32_t bytes = req_pages * s.get_aligned_page_size();
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
        t0 = clk[0];
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t sl = (i / group) % depth;
            if (i % group == 0) {
                if (i >= depth * group) {
                    noc_async_read_barrier_with_trid(sl + 1, own);
                }
                noc_async_read_set_trid(sl + 1, own);
            }
            noc_async_read(s.get_noc_addr(first + i * page_step, 0, own), ring + (sl * group + i % group) * bytes, bytes,
                           own);
        }
        t_last = clk[0];
        noc_async_read_barrier(own);
        noc_async_read_set_trid(0, own);
        t1 = clk[0];
    } else {
        const uint32_t bytes = get_arg_val<uint32_t>(3);
        const uint32_t page_step = get_arg_val<uint32_t>(4);
        const uint32_t interval = get_arg_val<uint32_t>(5);
        const bool ack_each = get_arg_val<uint32_t>(6) != 0;
        t0 = clk[0];
        uint32_t prev = t0 - interval;
        for (uint32_t i = 0; i < count; ++i) {
            if (interval) {
                while (clk[0] - prev < interval) {
                }
            }
            const uint32_t ta = clk[0];
            prev = ta;
            noc_async_write(ring, s.get_noc_addr(first + i * page_step, 0, own), bytes, own);
            if (ack_each) {
                noc_async_write_barrier(own);
                const uint32_t l = clk[0] - ta;
                lat_sum += l;
                lat_max = l > lat_max ? l : lat_max;
                lat_min = l < lat_min ? l : lat_min;
            }
        }
        t_last = clk[0];
        noc_async_write_barrier(own);
        t1 = clk[0];
    }
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 64 * slot);
    rec[0] = (0xD3A0u << 16) | slot;
    rec[1] = role;
    rec[2] = t0;
    rec[3] = t1;
    rec[4] = count;
    rec[5] = lat_sum;
    rec[6] = lat_max;
    rec[7] = lat_min;
    rec[8] = t_last;
    rec[9] = own;
    rec[10] = my_x[0];
    rec[11] = my_y[0];
}
