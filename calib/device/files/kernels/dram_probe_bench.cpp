// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dram_probe_bench.cpp (test_dprobe_bench.py): dram_wq_bench.cpp with a reader's start delay (runtime arg 9, cycles)
// DRAM writes under a fixed read load, write by write (tests/test_dram_wq_bench.py; orrery's DRAM channel
// write queue): dram_rw_bench.cpp with the writer's ack in bursts and a
// log of every burst. Compile-time args: cb, role (0 reader, 1 writer), then the tensor's accessor.
// Reader (as dram_rw_bench.cpp's): `count` requests of `req_pages` pages, request i from page first + i page_step,
// `group` requests a transaction id, `depth` ids in flight.
//   runtime args: addr, first, count, req_pages, page_step, depth, group, rec, slot, delay
// Writer: `count` writes of `bytes` from the CB ring to page first + i page_step (0: the same page each time); with
// `interval` each write issues no sooner than that many cycles after the previous one; `burst` k > 0: after every k
// writes a write barrier (1: each write acked before the next), the burst's latency (its first issue to its ack)
// summed, min / max kept and logged (the first 64 bursts: at log + 4 b the latency, at log + 256 + 4 b the ack's time
// after t0); 0: all posted, one barrier at the end.
//   runtime args: addr, first, count, bytes, page_step, interval, burst, rec, slot, log (0: no log)
// Both time themselves on the wall clock (AI clock cycles) and write a record of 16 words at rec + 64 slot (an L1
// shard on this core, no NoC): 0 magic 0xD3A1 << 16 | slot, 1 role, 2 t0 (before the first request), 3 t1 (after the
// last barrier), 4 count, 5 latency sum, 6 latency max, 7 latency min, 8 t at the last issue, 9 noc, 10 x, 11 y,
// 12 bursts.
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
    uint32_t t0 = 0, t1 = 0, t_last = 0, lat_sum = 0, lat_max = 0, lat_min = 0xFFFFFFFFu, bursts = 0;
    if constexpr (role == 0) {
        const uint32_t req_pages = get_arg_val<uint32_t>(3);
        const uint32_t page_step = get_arg_val<uint32_t>(4);
        const uint32_t depth = get_arg_val<uint32_t>(5);
        const uint32_t group = get_arg_val<uint32_t>(6);
        const uint32_t bytes = req_pages * s.get_aligned_page_size();
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
        const uint32_t delay = get_arg_val<uint32_t>(9);  // (dram_probe_bench: spin this many cycles first)
        if (delay) {
            const uint32_t ts = clk[0];
            while (clk[0] - ts < delay) {
            }
        }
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
        const uint32_t burst = get_arg_val<uint32_t>(6);
        const uint32_t log = get_arg_val<uint32_t>(9);
        volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(log);
        t0 = clk[0];
        uint32_t prev = t0 - interval, tb = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (interval) {
                while (clk[0] - prev < interval) {
                }
            }
            const uint32_t ta = clk[0];
            prev = ta;
            if (burst && i % burst == 0) {
                tb = ta;
            }
            noc_async_write(ring, s.get_noc_addr(first + i * page_step, 0, own), bytes, own);
            if (burst && (i % burst == burst - 1 || i == count - 1)) {
                noc_async_write_barrier(own);
                const uint32_t te = clk[0];
                const uint32_t l = te - tb;
                lat_sum += l;
                lat_max = l > lat_max ? l : lat_max;
                lat_min = l < lat_min ? l : lat_min;
                if (log && bursts < 64) {
                    lg[bursts] = l;
                    lg[64 + bursts] = te - t0;
                }
                ++bursts;
            }
        }
        t_last = clk[0];
        noc_async_write_barrier(own);
        t1 = clk[0];
    }
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 64 * slot);
    rec[0] = (0xD3A1u << 16) | slot;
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
    rec[12] = bursts;
}
