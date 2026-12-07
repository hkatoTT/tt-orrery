// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The RISC-V branch bench on BRISC or NCRISC (tests/test_brbench.py; the cases in brbench_cases.h). No NoC: the
// records go to an L1 shard on this core. Compile-time args: a key (one program a RISC: generic_op's cache).
#include "api/dataflow/dataflow_api.h"
#include "brbench_cases.h"

void kernel_main() {
    constexpr uint32_t key = get_compile_time_arg_val(0);
    static_assert(key < 0x10000u, "a key");
    BRB_MAIN();
}
