// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// decode_prepare's reader burst (orrery's NoC / DRAM model;
// tests/test_dram_dp_bench.py). In a captured 32-chip decode step, decode_prepare's reader issues, a
// unit, 4 groups of 16 DRAM reads (2 of 512 B, 10 of 256 B, 4 of 64 B) back to back, the first two groups to one bank
// and the last two to the next, then one read barrier (PR-S-RD). Here core k does that `count` times: group g's read i
// goes to bank b0 (g < 2) or b1 (g >= 2), bank-local page base + ((g % 2) 16 + i) pstride of an interleaved tensor of
// 512 B pages (offset 0), into the CB; one barrier a block, then `gap` cycles of spin.
// Runtime args: addr, base, count, b0, b1, pstride, gap, rec, slot.
// Compile-time args: cb, arm (unused but for the program cache), then the accessor.
// A record of 16 words at rec + 64 slot of this core's L1 (as dram_many_bench.cpp's): 0 0xD5A0 << 16 | slot, 1 64,
// 2 count, 3 512, 4 t0, 5 t1 (wall clock, low words), 6 the blocks' barrier waits summed (the first read's issue to the
// barrier's end), 7 the longest, 8 the shortest, 9 the first block's, 10 the last block's, 11 gap, 12 / 13 0,
// 14 / 15 this core's x / y.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<2>();
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t b0 = get_arg_val<uint32_t>(3);
    const uint32_t b1 = get_arg_val<uint32_t>(4);
    const uint32_t pstride = get_arg_val<uint32_t>(5);
    const uint32_t gap = get_arg_val<uint32_t>(6);
    const uint32_t rec_addr = get_arg_val<uint32_t>(7);
    const uint32_t slot = get_arg_val<uint32_t>(8);
    const auto s = TensorAccessor(args, addr);
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint8_t own = noc_index;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t wsum = 0, wmax = 0, wmin = 0xFFFFFFFFu, wfirst = 0, wlast = 0;
    const uint32_t t0 = clk[0];
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t tb = clk[0];
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t bank = g < 2 ? b0 : b1;
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t len = i < 2 ? 512 : (i < 12 ? 256 : 64);
                const uint32_t page = (base + ((g % 2) * 16 + i) * pstride) * 8 + bank;
                noc_async_read(s.get_noc_addr(page, 0, own), ring + (g * 16 + i) * 512, len, own);
            }
        }
        noc_async_read_barrier(own);
        uint32_t te = clk[0];
        const uint32_t w = te - tb;
        wsum += w;
        wmax = w > wmax ? w : wmax;
        wmin = w < wmin ? w : wmin;
        if (j == 0) {
            wfirst = w;
        }
        wlast = w;
        if (gap) {
            while (clk[0] - te < gap) {
            }
        }
    }
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 64 * slot);
    rec[0] = (0xD5A0u << 16) | slot;
    rec[1] = 64;
    rec[2] = count;
    rec[3] = 512;
    rec[4] = t0;
    rec[5] = t1;
    rec[6] = wsum;
    rec[7] = wmax;
    rec[8] = wmin;
    rec[9] = wfirst;
    rec[10] = wlast;
    rec[11] = gap;
    rec[12] = 0;
    rec[13] = 0;
    rec[14] = my_x[own];
    rec[15] = my_y[own];
}
