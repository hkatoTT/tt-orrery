// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reads from other cores' L1 (tests/test_l1_xread_bench.py): `count` reads of
// `bytes` each into a scratch ring, read i from the core runtime arg 2 + i % n_targets names (NoC x | y << 8), at
// this program's source CB's address there (the same on every core of its range) plus (i / n_targets % 8) x bytes.
// `group` reads share a transaction id and `depth` ids are in flight: depth x group reads at once (all of them when
// count <= depth x group, as the DSA absorb op's reader issues its reads). CT arg 5 is the arm's number, unused: a
// generic_op program is cached by its CT args, cores and CBs, not its runtime args.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t n_targets = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_src = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dst = get_compile_time_arg_val(1);
    constexpr uint32_t bytes = get_compile_time_arg_val(2);
    constexpr uint32_t depth = get_compile_time_arg_val(3);
    constexpr uint32_t group = get_compile_time_arg_val(4);
    if (count == 0 || n_targets == 0) {
        return;
    }
    const uint32_t src = get_local_cb_interface(cb_src).fifo_wr_ptr;
    const uint32_t ring = get_local_cb_interface(cb_dst).fifo_wr_ptr;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = (i / group) % depth;
        if (i % group == 0) {
            if (i >= depth * group) {
                noc_async_read_barrier_with_trid(slot + 1, noc_index);  // the slot's previous group has landed
            }
            noc_async_read_set_trid(slot + 1, noc_index);
        }
        const uint32_t xy = get_arg_val<uint32_t>(2 + i % n_targets);
        const uint64_t from = get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, src + ((i / n_targets) % 8) * bytes);
        noc_async_read(from, ring + (slot * group + i % group) * bytes, bytes);
    }
    noc_async_read_barrier(noc_index);
    noc_async_read_set_trid(0, noc_index);
}
