// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The data movement side of tests/test_ifetch_quiet_bench.py (kernels/ifq_cmp.cpp): spin `spin` turns of a
// register-only loop (no L1 access), so that this RISC's firmware does not wait in L1 while the math TRISC times its
// rings. Compile-time args: spin.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    uint32_t m = get_compile_time_arg_val(0);
    asm volatile(
        "1:\n"
        "addi %0, %0, -1\n"
        "bnez %0, 1b\n"
        : "+r"(m));
}
