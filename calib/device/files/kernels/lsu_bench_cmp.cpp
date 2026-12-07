// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The load / top-k bench on one TRISC (tests/test_lsu_bench.py; the cases in lsu_cases.h): compile-time arg 0 names
// it (0 unpack, 1 math, 2 pack), the other two return at once. No Tensix instructions.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "lsu_cases.h"

void kernel_main() {
    constexpr uint32_t which = get_compile_time_arg_val(0);
#if defined(TRISC_UNPACK)
    constexpr uint32_t me = 0;
#elif defined(TRISC_MATH)
    constexpr uint32_t me = 1;
#else
    constexpr uint32_t me = 2;
#endif
    if constexpr (me == which) {
        LSU_MAIN();
    }
}
