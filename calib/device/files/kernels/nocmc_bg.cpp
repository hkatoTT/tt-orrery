// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The background of tests/test_nocmc_bench.py's arm xprojbg: every core of the grid streams DRAM reads on its
// own while the sender multicasts x, as decode_matmul's weight stream (decode_matmul_weights.cpp: RISCV_1, NoC 0)
// runs under its control kernel's x multicast (orrery's linked multicast in a step).
// `total` bytes in requests of `req` bytes, each a whole page of the DRAM buffer `src` (its pages of `req`
// bytes interleaved over the 8 banks; this core's first page `first`, wrapped at `pages`), up to `inflight` requests
// in flight (a read barrier every `inflight`), into the CB area past what the sender's kinds use. Times itself and
// writes one record (16 words) at its slot: 0 magic 0xB6 << 16 | slot, 1 total, 2 req, 3 cycles, 14 / 15 its x / y.
// Runtime args: out, slot, src, total, req, inflight, first, pages. Compile-time args: cb, a key.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t src = get_arg_val<uint32_t>(2);
    const uint32_t total = get_arg_val<uint32_t>(3);
    const uint32_t req = get_arg_val<uint32_t>(4);
    const uint32_t inflight = get_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t pages = get_arg_val<uint32_t>(7);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t B = 8;

    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ring = get_write_ptr(cb);
    const uint32_t land = ring + 8192 + 196608;  // (past the sender's data, semaphore and x reads in the area)
    const uint32_t n = total / req;
    const uint32_t t0 = clk[0];
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t pg = (first + i) % pages;
        noc_async_read(get_noc_addr_from_bank_id<true>(pg % B, src + (pg / B) * req, noc_index), land, req, noc_index);
        if ((i + 1) % inflight == 0) {
            noc_async_read_barrier(noc_index);
        }
    }
    noc_async_read_barrier(noc_index);
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 64 * slot);
    rec[0] = (0xB6u << 16) | slot;
    rec[1] = total;
    rec[2] = req;
    rec[3] = t1 - t0;
    rec[14] = my_x[noc_index];
    rec[15] = my_y[noc_index];
    noc_async_write(ring + 64 * slot, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, noc_index),
                    64, noc_index);
    noc_async_write_barrier(noc_index);
}
