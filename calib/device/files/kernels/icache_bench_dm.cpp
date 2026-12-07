// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The instruction cache probe on BRISC or NCRISC (tests/test_icache_bench.py, icache_code.hpp): `passes` passes over
// N x 4 bytes of straight-line code. Compile-time args: N, passes. No NoC, no CB.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "icache_code.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t passes = get_compile_time_arg_val(1);
    icache_run<N>(passes);
}
