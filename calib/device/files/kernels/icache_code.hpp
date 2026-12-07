// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// tests/test_icache_bench.py's code (icache_bench_dm.cpp, icache_bench_cmp.cpp): one pass = a function of N
// straight-line `addi t0, t0, 1` (4 bytes each: N x 4 bytes of code, each depending on the one before: one a cycle when
// fetched from the instruction cache), called `passes` times. The firmware invalidates every core's instruction cache
// before each program (tt-1xx/brisc.cc), so the first pass is cold; the host's difference between two pass counts is
// a warm pass's time: N cycles while the code fits the cache, more once it does not (each pass fetches it again).
#pragma once
#include <cstdint>

template <uint32_t N>
__attribute__((noinline)) void icache_pass() {
    asm volatile(".rept %0\n\taddi t0, t0, 1\n\t.endr" : : "i"(N) : "t0");
}

template <uint32_t N>
inline void icache_run(uint32_t passes) {
    for (uint32_t p = 0; p < passes; ++p) {
        icache_pass<N>();
    }
}
