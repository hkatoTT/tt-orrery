// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The NoC writer next to tests/kernels/tensix_pipe.cpp's pack (tests/test_tensix_pipe.py): one RISC on another core
// writes `writes` x `bytes` a batch into core (x, y)'s L1, `batches` batches, as fast as the NoC takes them (one
// barrier at the end), so the program is the pack's when a batch's writes take less than its pack. The bytes go from
// and to the program's CB 25, at the same address on every core of the program; nothing reads them. Compile-time
// args: batches, writes a batch, bytes a write, a key. Runtime args: the target core's NoC x, y.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t batches = get_compile_time_arg_val(0);
    constexpr uint32_t writes = get_compile_time_arg_val(1);
    constexpr uint32_t bytes = get_compile_time_arg_val(2);
    constexpr uint32_t CB_LAND = 25;
    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);
    const uint32_t area = get_write_ptr(CB_LAND);
    const uint64_t dst = get_noc_addr(x, y, area);
    for (uint32_t b = 0; b < batches; ++b) {
        for (uint32_t w = 0; w < writes; ++w) {
            noc_async_write(area, dst, bytes);
        }
    }
    noc_async_write_barrier();
}
