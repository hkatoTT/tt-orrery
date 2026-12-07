// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Many readers on few DRAM banks (orrery's DRAM model;
// tests/test_dram_many_bench.py). Each core reads `count` blocks of an interleaved tensor (one page `bytes` bytes, the
// tensor's aligned page size): block j is `nb` reads, of pages first + j jstep + c cstep (c < nb), issued back to back
// into the CB, then one read barrier (as the DSA indexer's scores_reader reads a K block: 4 tile pages, then a barrier);
// with `gap` > 0 the core then spins `gap` cycles on the wall clock before the next block (the compute's time between
// two blocks, so that the reads come spread out or together). With nw > 0 the core then writes `wbytes` bytes to each
// of nw pages of a second interleaved tensor (pages wpage + q wstride, q < nw, at byte offset (wjb + j) wbytes mod
// its page),
// each write followed by noc_async_writes_flushed (wmode 1: as the scores_writer writes a unit's 64-byte row) or the
// writes back to back and one flush (wmode 2); nb 0: the writes alone.
// Runtime args: addr, first, count, nb, cstep, jstep, gap, rec, slot, waddr, wpage, nw, wstride, wbytes, wmode, wjb
// (the writes' offset is ((wjb + j) wbytes) mod the page).
// Compile-time args: cb, arm (unused but for the program cache: one program an arm), then the two accessors.
// A record of 16 words at rec + 64 slot of this core's L1 (a height-sharded L1 tensor): 0 0xD5A0 << 16 | slot, 1 nb,
// 2 count, 3 bytes, 4 t0, 5 t1 (wall clock, low words), 6 the blocks' barrier waits summed (issue of its first read to
// the barrier's end), 7 the longest, 8 the shortest, 9 the first block's, 10 the last block's, 11 gap, 12 the writes'
// waits summed (each write's issue to its flush's end), 13 the longest, 14 / 15 this core's x / y.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<2>();
    constexpr auto wargs = TensorAccessorArgs<args.next_compile_time_args_offset()>();
    const uint32_t addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t nb = get_arg_val<uint32_t>(3);
    const uint32_t cstep = get_arg_val<uint32_t>(4);
    const uint32_t jstep = get_arg_val<uint32_t>(5);
    const uint32_t gap = get_arg_val<uint32_t>(6);
    const uint32_t rec_addr = get_arg_val<uint32_t>(7);
    const uint32_t slot = get_arg_val<uint32_t>(8);
    const uint32_t waddr = get_arg_val<uint32_t>(9);
    const uint32_t wpage = get_arg_val<uint32_t>(10);
    const uint32_t nw = get_arg_val<uint32_t>(11);
    const uint32_t wstride = get_arg_val<uint32_t>(12);
    const uint32_t wbytes = get_arg_val<uint32_t>(13);
    const uint32_t wmode = get_arg_val<uint32_t>(14);
    const uint32_t wjb = get_arg_val<uint32_t>(15);
    const auto s = TensorAccessor(args, addr);
    const auto sw = TensorAccessor(wargs, waddr);
    const uint32_t wpage_bytes = sw.get_aligned_page_size();
    const uint32_t bytes = s.get_aligned_page_size();
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint8_t own = noc_index;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t wsum = 0, wmax = 0, wmin = 0xFFFFFFFFu, wfirst = 0, wlast = 0, xsum = 0, xmax = 0;
    const uint32_t t0 = clk[0];
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t base = first + j * jstep;
        const uint32_t tb = clk[0];
        for (uint32_t c = 0; c < nb; ++c) {
            noc_async_read(s.get_noc_addr(base + c * cstep, 0, own), ring + c * bytes, bytes, own);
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
        if (nw) {
            const uint32_t off = ((wjb + j) * wbytes) % wpage_bytes;
            for (uint32_t q = 0; q < nw; ++q) {
                const uint32_t tw = clk[0];
                noc_async_write(ring, sw.get_noc_addr(wpage + q * wstride, off, own), wbytes, own);
                if (wmode == 1) {
                    noc_async_writes_flushed(own);
                    const uint32_t x = clk[0] - tw;
                    xsum += x;
                    xmax = x > xmax ? x : xmax;
                }
            }
            if (wmode != 1) {
                const uint32_t tw = clk[0];
                noc_async_writes_flushed(own);
                const uint32_t x = clk[0] - tw;
                xsum += x;
                xmax = x > xmax ? x : xmax;
            }
            te = clk[0];
        }
        if (gap) {
            while (clk[0] - te < gap) {
            }
        }
    }
    noc_async_write_barrier(own);
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 64 * slot);
    rec[0] = (0xD5A0u << 16) | slot;
    rec[1] = nb;
    rec[2] = count;
    rec[3] = bytes;
    rec[4] = t0;
    rec[5] = t1;
    rec[6] = wsum;
    rec[7] = wmax;
    rec[8] = wmin;
    rec[9] = wfirst;
    rec[10] = wlast;
    rec[11] = gap;
    rec[12] = xsum;
    rec[13] = xmax;
    rec[14] = my_x[own];
    rec[15] = my_y[own];
}
