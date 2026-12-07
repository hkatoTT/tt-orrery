// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM requests of one page each at a page step (tests/test_dram_stride_bench.py; orrery's DRAM model:
// whether a scattered page's request costs more than a streamed one, as the paged
// KV cache's update (paged_update_cache) and the GLM DSA's paged cache / KDA state read and write). `count` requests,
// request i to page first + i page_step of an interleaved tensor (one page `bytes` bytes):
//   mode 0  reads, `depth` transaction ids in flight (a read barrier on the oldest one before reusing it)
//   mode 1  writes (posted), one write barrier at the end
//   mode 2  read then write back each page (the read's barrier, then the write, posted), as update_cache's reader /
//           compute / writer one tile at a time
// Each run twice, the second timed on the wall clock; a record of 16 words, written to the DRAM result tensor's page
// `slot` (64-byte pages over the 8 banks): 0 magic 0xD510 << 16 | slot, 1 mode, 2 page_step, 3 count, 4 cold cycles,
// 5 warm cycles, 14 / 15 this core's x / y.
// Runtime args: addr, first, count, page_step, mode, depth, out, slot. Compile-time args: cb, then the accessor. CB cb:
// depth pages of data, then 64 bytes of record.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t step = get_arg_val<uint32_t>(3);
    const uint32_t mode = get_arg_val<uint32_t>(4);
    const uint32_t depth = get_arg_val<uint32_t>(5);
    const uint32_t out_addr = get_arg_val<uint32_t>(6);
    const uint32_t slot = get_arg_val<uint32_t>(7);
    const auto s = TensorAccessor(args, addr);
    const uint32_t bytes = s.get_aligned_page_size();
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint8_t own = noc_index;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t t[2] = {0, 0};
    for (uint32_t r = 0; r < 2; ++r) {
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
        const uint32_t t0 = clk[0];
        if (mode == 0) {
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t sl = i % depth;
                if (i >= depth) {
                    noc_async_read_barrier_with_trid(sl + 1, own);
                }
                noc_async_read_set_trid(sl + 1, own);
                noc_async_read(s.get_noc_addr(first + i * step, 0, own), ring + sl * bytes, bytes, own);
            }
            noc_async_read_barrier(own);
            noc_async_read_set_trid(0, own);
        } else if (mode == 1) {
            for (uint32_t i = 0; i < count; ++i) {
                noc_async_write(ring + (i % depth) * bytes, s.get_noc_addr(first + i * step, 0, own), bytes, own);
            }
            noc_async_write_barrier(own);
        } else {
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t a = s.get_noc_addr(first + i * step, 0, own);
                const uint32_t l1 = ring + (i % depth) * bytes;
                noc_async_read(a, l1, bytes, own);
                noc_async_read_barrier(own);
                noc_async_write(l1, a, bytes, own);
            }
            noc_async_write_barrier(own);
        }
        t[r] = clk[0] - t0;
    }
    const uint32_t rec_l1 = ring + depth * bytes;
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_l1);
    rec[0] = (0xD510u << 16) | slot;
    rec[1] = mode;
    rec[2] = step;
    rec[3] = count;
    rec[4] = t[0];
    rec[5] = t[1];
    rec[14] = my_x[noc_index];
    rec[15] = my_y[noc_index];
    constexpr uint32_t B = 8;  // (the result tensor's 64-byte pages over the DRAM banks, as tests/kernels/nocmc_bench.cpp)
    noc_async_write(rec_l1, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, own), 64, own);
    noc_async_write_barrier(own);
}
