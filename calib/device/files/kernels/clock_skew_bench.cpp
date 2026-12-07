// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Two-way clock comparison of a reference core R with every other core (tests/test_clock_skew_bench.py; orrery's
// fidelity). R's BRISC (role 0, NoC 0) pings each target C in turn K times: it
// reads its wall clock t1 and increments C's semaphore 0 over NoC 0; C's NCRISC (role 1, NoC 1) waits for it, reads its
// own wall clock tc and increments R's semaphore 1 over NoC 1 (NoC 1 routes y first the other way: the reverse of the
// NoC 0 path R -> C), and R reads t2 when it sees it. d1 = tc - t1 = off + lat1, d2 = t2 - tc = lat2 - off: C's clock
// offset from R's, off = (d1 - d2) / 2 when lat1 = lat2, and the round trip d1 + d2.
// Records (64-byte pages of the DRAM result tensor over the 8 banks): R's page base + j for target j: t1[0..K), then
// t2[0..K); target j's page base + 128 + j: 0 magic 0xC10C << 16 | j, 1..K tc, K + 1 / K + 2 its x / y.
// Runtime args, role 0 (only R's): is_ref, out, base, ntargets, then a word a target: x | y << 8 | j << 16.
// Role 1: is_ref, out, base, j, R's x, R's y. Compile-time args: role, cb (64 bytes of scratch), K (8 at most), the
// arm (unused: only makes each arm's program its own).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr uint32_t cb = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    static_assert(K >= 1 && K <= 8, "K");
    constexpr uint32_t B = 8;  // (the result tensor's 64-byte pages over the DRAM banks)
    const uint32_t is_ref = get_arg_val<uint32_t>(0);
    const uint32_t out = get_arg_val<uint32_t>(1);
    const uint32_t base = get_arg_val<uint32_t>(2);
    const uint32_t sem_ping = get_semaphore(0);
    const uint32_t sem_pong = get_semaphore(1);
    const uint8_t own = noc_index;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t scr = get_local_cb_interface(cb).fifo_wr_ptr;
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    if constexpr (role == 0) {
        if (!is_ref) {
            return;
        }
        const uint32_t n = get_arg_val<uint32_t>(3);
        volatile tt_l1_ptr uint32_t* pong = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_pong);
        uint32_t seen = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t w = get_arg_val<uint32_t>(4 + i);
            const uint64_t a = get_noc_addr(w & 0xFF, (w >> 8) & 0xFF, sem_ping, own);
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t t1 = clk[0];
                noc_semaphore_inc(a, 1, own);
                ++seen;
                noc_semaphore_wait_min(pong, seen);
                const uint32_t t2 = clk[0];
                rec[k] = t1;
                rec[K + k] = t2;
            }
            const uint32_t p = base + (w >> 16);
            noc_async_write(scr, get_noc_addr_from_bank_id<true>(p % B, out + (p / B) * 64, own), 64, own);
            noc_async_write_barrier(own);
        }
        noc_async_atomic_barrier(own);
    } else {
        if (is_ref) {
            return;
        }
        const uint32_t j = get_arg_val<uint32_t>(3);
        const uint64_t a = get_noc_addr(get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5), sem_pong, own);
        volatile tt_l1_ptr uint32_t* ping = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ping);
        for (uint32_t k = 0; k < K; ++k) {
            noc_semaphore_wait_min(ping, k + 1);
            const uint32_t tc = clk[0];
            noc_semaphore_inc(a, 1, own);
            rec[1 + k] = tc;
        }
        rec[0] = (0xC10Cu << 16) | j;
        rec[K + 1] = my_x[own];
        rec[K + 2] = my_y[own];
        const uint32_t p = base + 128 + j;
        noc_async_write(scr, get_noc_addr_from_bank_id<true>(p % B, out + (p / B) * 64, own), 64, own);
        noc_async_write_barrier(own);
        noc_async_atomic_barrier(own);
    }
}
