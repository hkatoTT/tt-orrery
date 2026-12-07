// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// icl1 (test_icl1_bench.py): does an instruction cache miss cost more when the core's L1 is busy?
// The math TRISC times `passes` passes over N x 4 bytes of straight-line code (icache_code.hpp: N 512 fits the cache,
// N 2048 = 8 KB refetches every 32-byte line each pass) on the wall clock, after one warm pass, while the other RISCs
// and other cores load the core's L1 or not (the arm). lmode bit 0: TRISC0 loads L1 words in a loop (`spin` loads, a
// 32-byte stride over 32 KB at buf), bit 1: TRISC2 stores them (another 32 KB). The record (16 words at rec + 64 slot):
// magic | slot, cycles, passes, N, the loaders' sums.
// Compile-time args: N, passes, lmode, spin, buf. Runtime args: rec, slot.
#include <cstdint>
#include "api/compute/common.h"
#include "icache_code.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t passes = get_compile_time_arg_val(1);
    constexpr uint32_t lmode = get_compile_time_arg_val(2);
    constexpr uint32_t spin = get_compile_time_arg_val(3);
    constexpr uint32_t buf = get_compile_time_arg_val(4);
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    volatile uint32_t* rec = reinterpret_cast<volatile uint32_t*>(rec_addr + 64 * slot);
#if defined(TRISC_MATH)
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    icache_pass<N>();
    const uint32_t t0 = clk[0];
    icache_run<N>(passes);
    const uint32_t t1 = clk[0];
    rec[0] = 0x1C100000u | slot;
    rec[1] = t1 - t0;
    rec[2] = passes;
    rec[3] = N;
#elif defined(TRISC_UNPACK)
    if constexpr (lmode & 1) {
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(buf);
        uint32_t s = 0;
        for (uint32_t i = 0; i < spin; ++i) {
            s += p[(i * 8) & 8191];
        }
        rec[4] = s;
    }
#elif defined(TRISC_PACK)
    if constexpr (lmode & 2) {
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(buf + 32768);
        for (uint32_t i = 0; i < spin; ++i) {
            p[(i * 8) & 8191] = i;
        }
        rec[5] = spin;
    }
#endif
}
