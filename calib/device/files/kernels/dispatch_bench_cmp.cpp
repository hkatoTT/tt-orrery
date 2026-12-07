// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The dispatch bench's compute kernel (tests/test_dispatch_bench.py): nothing on the three TRISCs, only their three
// binaries in the kernel group (the dispatcher writes them; with `pad` nops in a branch never taken, each that much
// larger). Compile-time args: key (only makes the binaries another program's), pad (nops). Runtime args: spin (never
// 0xFFFFFFFF).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t key = get_compile_time_arg_val(0);
    constexpr uint32_t pad = get_compile_time_arg_val(1);
    static_assert(key < 0x10000000u, "a key");
    if constexpr (pad > 0) {
        if (get_arg_val<uint32_t>(0) == 0xFFFFFFFFu) {
            asm volatile(".rept %0\n\tnop\n\t.endr" : : "i"(pad));
        }
    }
}
