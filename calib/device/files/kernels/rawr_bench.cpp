// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rawr_bench.cpp (tests/test_rawr_bench.py): does a core's read of
// pages another core has just written (the ring reduce-scatter's reader reading the intermediate chunk the fabric
// receiver wrote a moment before) wait for those writes? Two roles in the ring's rhythm:
//   writer (CT role 0): chunk 0, then for c >= 1: wait until the reader has started chunk c - 1, write chunk c (n
//     transactions of `bytes`: DRAM pages, or the L1 of n cores), its wait (0 none, 1 flush, 2 write barrier = acks),
//     then increment the reader's semaphore;
//   reader (CT role 1): for each chunk c: wait for the writer's increment c + 1, increment the writer's semaphore (it
//     may write chunk c + 1 now), read n x `bytes` (mode 0 fresh: chunk c's pages / L1 slots just written; 1 old: a
//     set nobody writes; 2 the pages chunk c - 2 wrote), then a read barrier.
// Runtime args: 0 rec, 1 slot, 2 the DRAM tensor's address, 3 chunks (<= 4 timed: phases), 4 n, 5 bytes, 6 mode, 7 the
// writer's wait, 8 L1 (0 DRAM pages, 1 the L1 of n cores: their sink CB), 9 the partner's NoC xy, 10 the page base of
// this pair, 11 the old set's page base, 12 .. 12 + n - 1 the L1 cores' NoC xy (L1 mode).
// CT args: 0 role, 1 sink CB, 2 land CB, 3 src CB, 4 the arm's number (orrery_nreq2's key), 5 the RISC, 6 the sink's
// bytes, 7 the land's bytes, 8 the kernel's index, then the DRAM tensor's accessor.
// The record (16 words at rec + 128 slot + 64 risc): matrix3's (noc_req_matrix2_bench.cpp): 0 magic 0xD3A4 << 16 |
// slot, 1 phases, 2 t0, 3 t1, 4 .. 11 per chunk (up to 4) t after its issue and t after its barrier (the writer: after
// its writes, after its wait), 12 xy, 13 risc, 14 kernel index.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sink = get_compile_time_arg_val(1);
    constexpr uint32_t cb_land = get_compile_time_arg_val(2);
    constexpr uint32_t cb_src = get_compile_time_arg_val(3);
    constexpr uint32_t risc = get_compile_time_arg_val(5);
    constexpr uint32_t sink_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t land_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t kidx = get_compile_time_arg_val(8);
    constexpr auto dargs = TensorAccessorArgs<9>();
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t dram_addr = get_arg_val<uint32_t>(2);
    const uint32_t chunks = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t bytes = get_arg_val<uint32_t>(5);
    const uint32_t mode = get_arg_val<uint32_t>(6);
    const uint32_t wwait = get_arg_val<uint32_t>(7);
    const uint32_t l1 = get_arg_val<uint32_t>(8);
    const uint32_t pxy = get_arg_val<uint32_t>(9);
    const uint32_t pbase = get_arg_val<uint32_t>(10);
    const uint32_t obase = get_arg_val<uint32_t>(11);
    const auto s = TensorAccessor(dargs, dram_addr);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t sink = get_local_cb_interface(cb_sink).fifo_wr_ptr;
    const uint32_t land = get_local_cb_interface(cb_land).fifo_wr_ptr;
    const uint32_t src = get_local_cb_interface(cb_src).fifo_wr_ptr;
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* semp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    const uint64_t psem = get_noc_addr(pxy & 0xFF, (pxy >> 8) & 0xFF, sem);
    // chunk c's transaction i: DRAM page pbase + (c mod 4) n + i (4 chunks' sets in turn), or the L1 slot (c mod 4) n + i
    // (sink offset ((c mod 4) n + i) bytes mod sink_bytes) of core i
    auto addr = [&](uint32_t base, uint32_t c, uint32_t i) -> uint64_t {
        const uint32_t k = (c & 3) * n + i;
        if (l1) {
            const uint32_t xy = get_arg_val<uint32_t>(12 + i);
            return get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, sink + (((base + k) * bytes) % sink_bytes));
        }
        return s.get_noc_addr(base + k);
    };
    uint32_t ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t t0 = clk[0];
    for (uint32_t c = 0; c < chunks; ++c) {
        if constexpr (role == 0) {
            if (c >= 1) {
                while (*semp < c) {
                    invalidate_l1_cache();
                }
            }
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write(src + ((i * bytes) & 0x7FFF), addr(pbase, c, i), bytes);
            }
            const uint32_t ta = clk[0];
            if (wwait == 1) {
                noc_async_writes_flushed();
            } else if (wwait == 2) {
                noc_async_write_barrier();
            }
            noc_semaphore_inc(psem, 1);
            if (c < 4) {
                ts[2 * c] = ta;
                ts[2 * c + 1] = clk[0];
            }
        } else {
            while (*semp < c + 1) {
                invalidate_l1_cache();
            }
            const uint32_t tw = clk[0];
            noc_semaphore_inc(psem, 1);
            uint32_t at = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t a = mode == 0 ? addr(pbase, c, i) : mode == 1 ? addr(obase, c, i) : addr(pbase, c + 2, i);
                noc_async_read(a, land + at, bytes);
                at += bytes;
                if (at + bytes > land_bytes) {
                    at = 0;
                }
            }
            const uint32_t ti = clk[0];
            noc_async_read_barrier();
            if (c < 4) {
                ts[2 * c] = ti - (tw - (c == 0 ? t0 : ts[2 * c - 1]));  // (issue counted from the semaphore's arrival)
                ts[2 * c + 1] = clk[0] - (tw - (c == 0 ? t0 : ts[2 * c - 1]));
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 128 * slot + 64 * risc);
    rec[0] = (0xD3A4u << 16) | slot;
    rec[1] = chunks < 4 ? chunks : 4;
    rec[2] = t0;
    rec[3] = t1;
    for (uint32_t k = 0; k < 8; ++k) {
        rec[4 + k] = ts[k];
    }
    rec[12] = my_x[0] | (my_y[0] << 8);
    rec[13] = risc;
    rec[14] = kidx;
}
