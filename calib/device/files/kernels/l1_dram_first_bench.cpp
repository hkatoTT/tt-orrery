// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM reads first, then small reads from other cores' L1 (tests/test_l1_dram_first_bench.py; a bench
// for a device / orrery gap: KDA's 128-user recurrence reader issues its first batch's 18 DRAM reads
// (the saved slot, 4 KB + 2,112 B, and 16 state tiles of 2 KB) at the op's start, then about 132 reads of 64 B from the
// prepare's L1 tensors on other cores, and on the device the top rows took 20 - 30 us to issue those L1 reads, whatever
// their count, while orrery issued them in 7 - 11 us and waited for them to arrive instead).
// Runtime args: 0 rec (an L1 shard on this core), 1 slot, 2 count (L1 reads), 3 n_targets, 4 the DRAM tensor's address,
// 5 its first page for this core, 6 dram_n (DRAM reads), 7 .. 6 + n_targets the targets (NoC x | y << 8), then `count`
// words (target index << 16 | offset >> 4): L1 read i takes `bytes` from that target's L1 at this program's source CB's
// address (the same on every core) plus the offset, into a scratch ring. DRAM read i reads page first + i (4 KB pages of
// an interleaved DRAM tensor: i = 0 the whole page, i = 1 2,112 B, then 2,048 B each, as the recurrence's slot and
// state) into the DRAM CB. CT args: 0 source CB, 1 ring CB, 2 bytes, 3 the ring's bytes, 4 the arm's number (a
// generic_op program is cached by its CT args, cores and CBs), 5 the DRAM CB, 6 mode (0 no DRAM reads, 1 the L1 reads
// right behind the DRAM reads, 2 a barrier between), then the DRAM tensor's accessor.
// Every read is issued at once, then one barrier. The core times itself on the wall clock (AI clock cycles) and writes
// 16 words at rec + 64 slot: 0 magic 0xD3A2 << 16 | slot, 1 count, 2 t0 (before the first read), 3 t1 (after the last
// barrier), 4 t at the last L1 issue, 5 bytes, 6 the NoC x | y << 8 of this core, 7 t after the DRAM issue, 8 t after
// the DRAM barrier (mode 2; else 0), 9 dram_n.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t n_targets = get_arg_val<uint32_t>(3);
    const uint32_t dram_addr = get_arg_val<uint32_t>(4);
    const uint32_t dram_first = get_arg_val<uint32_t>(5);
    const uint32_t dram_n = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_src = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dst = get_compile_time_arg_val(1);
    constexpr uint32_t bytes = get_compile_time_arg_val(2);
    constexpr uint32_t ring_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t cb_dram = get_compile_time_arg_val(5);
    constexpr uint32_t mode = get_compile_time_arg_val(6);
    constexpr auto dargs = TensorAccessorArgs<7>();
    const auto s = TensorAccessor(dargs, dram_addr);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t src = get_local_cb_interface(cb_src).fifo_wr_ptr;
    const uint32_t ring = get_local_cb_interface(cb_dst).fifo_wr_ptr;
    const uint32_t dbuf = get_local_cb_interface(cb_dram).fifo_wr_ptr;
    const uint32_t list = 7 + n_targets;
    const uint32_t t0 = clk[0];
    uint32_t t_dram = t0, t_dbar = 0;
    if constexpr (mode != 0) {
        uint32_t at = 0;
        for (uint32_t i = 0; i < dram_n; ++i) {
            const uint32_t n = i == 0 ? 4096 : i == 1 ? 2112 : 2048;
            noc_async_read(s.get_noc_addr(dram_first + i), dbuf + at, n);
            at += i == 0 ? 4096 : i == 1 ? 2112 + 64 : 2048;
        }
        t_dram = clk[0];
        if constexpr (mode == 2) {
            noc_async_read_barrier();
            t_dbar = clk[0];
        }
    }
    uint32_t dst = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t w = get_arg_val<uint32_t>(list + i);
        const uint32_t xy = get_arg_val<uint32_t>(7 + (w >> 16));
        const uint64_t from = get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, src + ((w & 0xFFFF) << 4));
        noc_async_read(from, ring + dst, bytes);
        dst += bytes;
        if (dst >= ring_bytes) {
            dst = 0;
        }
    }
    const uint32_t t_issue = clk[0];
    noc_async_read_barrier();
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 64 * slot);
    rec[0] = (0xD3A2u << 16) | slot;
    rec[1] = count;
    rec[2] = t0;
    rec[3] = t1;
    rec[4] = t_issue;
    rec[5] = bytes;
    rec[6] = my_x[0] | (my_y[0] << 8);
    rec[7] = t_dram;
    rec[8] = t_dbar;
    rec[9] = dram_n;
}
