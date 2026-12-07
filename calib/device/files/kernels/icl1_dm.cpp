// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// icl1's NoC traffic (test_icl1_bench.py, kernels/icl1_cmp.cpp). Runtime args: mode, count, DRAM
// address, local L1 buffer, target NoC x | y << 8, target L1 address, bytes. mode 1: read `count` DRAM pages (2 KB,
// cycling 64 pages) into the local buffer (8 slots), a read barrier every 8; mode 2: write the local buffer's slots to
// DRAM pages 64 .. 127, a write barrier every 8; mode 3: write `count` packets of `bytes` from the local buffer to the
// target core's L1 (4 slots), flushed every 4; 0: nothing. Compile-time args: the DRAM tensor's accessor args.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t mode = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t dram_addr = get_arg_val<uint32_t>(2);
    const uint32_t lbuf = get_arg_val<uint32_t>(3);
    const uint32_t txy = get_arg_val<uint32_t>(4);
    const uint32_t taddr = get_arg_val<uint32_t>(5);
    const uint32_t bytes = get_arg_val<uint32_t>(6);
    constexpr auto dargs = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(dargs, dram_addr);
    if (mode == 1) {
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_read(s.get_noc_addr(i & 63), lbuf + (i & 7) * bytes, bytes);
            if ((i & 7) == 7) {
                noc_async_read_barrier();
            }
        }
        noc_async_read_barrier();
    } else if (mode == 2) {
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_write(lbuf + (i & 7) * bytes, s.get_noc_addr(64 + (i & 63)), bytes);
            if ((i & 7) == 7) {
                noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();
    } else if (mode == 3) {
        const uint64_t t = get_noc_addr(txy & 0xFF, (txy >> 8) & 0xFF, taddr);
        for (uint32_t i = 0; i < count; ++i) {
            noc_async_write(lbuf + (i & 3) * bytes, t + (i & 3) * bytes, bytes);
            if ((i & 3) == 3) {
                noc_async_writes_flushed();
            }
        }
        noc_async_write_barrier();
    }
}
