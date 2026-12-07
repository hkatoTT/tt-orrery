// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A DRAM read rate probe (tests/test_dram_read_bench.py): `count` requests of `req_pages` pages each from an
// interleaved DRAM tensor into a scratch ring in L1 (the data is dropped), request i from page first + i page_step.
// With req_pages > 1 a request covers pages p, p + B, .., which are adjacent in bank p mod B (B the DRAM banks;
// page_step = B req_pages walks one bank); with page_step 1 every request is one page of the next bank.  `group`
// requests share a transaction id and `depth` ids are in flight: up to depth x group requests at once.  With `both`
// (runtime arg 7) the requests alternate between NOC0 and NOC1 (one NOC's reads cap at ~47 GB/s a DRAM bank, both
// reach ~64); only this RISC reads on the core, so the two NOCs'
// read command buffer and counters are its own.  In the dedicated NoC mode the kernel's entry syncs the software
// counters of its own NOC only (ncrisck.cc: noc_local_state_init(NOC_INDEX)): the other NOC's start at 0 against a
// hardware count raised by earlier programs, and a barrier on it would wait forever, so sync it here.
// The transaction ids and barriers go to this RISC's own NOC (noc_index) and, with `both`, the other one: they were
// NOC 0 and NOC 1 by number, right for NCRISC (NOC 0) but not for BRISC on NOC 1 alone, whose barriers then waited on
// NOC 0, whose software counters it never synced, for ever (the device hung).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t req_pages = get_arg_val<uint32_t>(3);
    const uint32_t page_step = get_arg_val<uint32_t>(4);
    const uint32_t depth = get_arg_val<uint32_t>(5);
    const uint32_t group = get_arg_val<uint32_t>(6);
    const bool both = get_arg_val<uint32_t>(7) != 0;
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    if (count == 0) {
        return;
    }
    if (both) {  // and its transaction id counters (earlier programs' multicasts can leave them non-zero)
        noc_local_state_init(1 - noc_index);
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, 1 - noc_index);
    }
    const auto s = TensorAccessor(args, addr);
    const uint32_t bytes = req_pages * s.get_aligned_page_size();
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint8_t own = noc_index, other = 1 - noc_index;
    // this NOC's transaction id counters too (ids 1-15, the ones used here): earlier programs can leave them non-zero
    // (BRISC reading on NOC 1 alone included)
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t slot = (i / group) % depth;
        if (i % group == 0) {
            if (i >= depth * group) {
                noc_async_read_barrier_with_trid(slot + 1, own);  // the slot's previous group has landed
                if (both) {
                    noc_async_read_barrier_with_trid(slot + 1, other);
                }
            }
            noc_async_read_set_trid(slot + 1, own);
            if (both) {
                noc_async_read_set_trid(slot + 1, other);
            }
        }
        const uint8_t noc = both ? static_cast<uint8_t>(i & 1) : own;
        noc_async_read(
            s.get_noc_addr(first + i * page_step, 0, noc), ring + (slot * group + i % group) * bytes, bytes, noc);
    }
    noc_async_read_barrier(own);
    noc_async_read_set_trid(0, own);
    if (both) {
        noc_async_read_barrier(other);
        noc_async_read_set_trid(0, other);
    }
}
