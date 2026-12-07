// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The instruction cache probe on one TRISC (tests/test_icache_bench.py, icache_code.hpp): that TRISC runs `passes`
// passes over N x 4 bytes of straight-line RISC-V code (no Tensix instruction); the other two return at once. No CB, no
// Dest. Compile-time args: N, passes, the TRISC (0 unpack, 1 math, 2 pack).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "icache_code.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t passes = get_compile_time_arg_val(1);
    constexpr uint32_t which = get_compile_time_arg_val(2);
    if constexpr (which == 0) {
        UNPACK((icache_run<N>(passes)));
    } else if constexpr (which == 1) {
        MATH((icache_run<N>(passes)));
    } else {
        PACK((icache_run<N>(passes)));
    }
}
