// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The NoC request path's bench matrix (tests/test_noc_req_matrix_bench.py):
// a core issues up to 4 phases of NoC transactions back to back on its kernel's NoC,
// each phase `count` transactions of `bytes` of one kind, with or without a barrier after it, and times every phase's
// issue and barrier on the wall clock. Kinds: 0 DRAM read (pages first + i of an interleaved row-major DRAM tensor of
// 8 KB pages, into the DRAM CB), 1 L1 read (from another core's source CB: target (reader + 1 + 7 i) mod targets,
// offset (i * bytes) mod the source's size), 2 DRAM write (from the ring to pages wfirst + i), 3 L1 write (into another
// core's sink CB, the same targets and offsets as kind 1).
// Runtime args: 0 rec (an L1 shard on this core), 1 slot, 2 reader index, 3 n_targets, 4 the DRAM tensor's address,
// 5 its first read page for this core, 6 its first write page, 7 n_phases, 8 .. 8 + 4 n_phases - 1 the phases (kind |
// barrier << 8 (1 read barrier, 2 write barrier, 3 both), count, bytes, 0), then n_targets words (NoC x | y << 8).
// CT args: 0 source CB, 1 ring CB, 2 DRAM CB, 3 sink CB, 4 the arm's number (a generic_op program is cached by its CT
// args, cores and CBs), 5 the RISC (0 / 1), 6 the source's bytes, 7 the DRAM CB's bytes, then the tensor's accessor.
// After the phases: a read barrier and a write barrier. The record (16 words at rec + 128 slot + 64 risc): 0 magic
// 0xD3A3 << 16 | slot, 1 n_phases, 2 t0, 3 t1 (after the final barriers), 4 .. 11 per phase t after its issue and t
// after its barrier (0 if none), 12 the NoC x | y << 8 of this core, 13 the RISC.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t me = get_arg_val<uint32_t>(2);
    const uint32_t n_targets = get_arg_val<uint32_t>(3);
    const uint32_t dram_addr = get_arg_val<uint32_t>(4);
    const uint32_t rfirst = get_arg_val<uint32_t>(5);
    const uint32_t wfirst = get_arg_val<uint32_t>(6);
    const uint32_t n_phases = get_arg_val<uint32_t>(7);
    constexpr uint32_t cb_src = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ring = get_compile_time_arg_val(1);
    constexpr uint32_t cb_dram = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sink = get_compile_time_arg_val(3);
    constexpr uint32_t risc = get_compile_time_arg_val(5);
    constexpr uint32_t src_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t dcb_bytes = get_compile_time_arg_val(7);
    constexpr auto dargs = TensorAccessorArgs<8>();
    const auto s = TensorAccessor(dargs, dram_addr);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t src = get_local_cb_interface(cb_src).fifo_wr_ptr;
    const uint32_t ring = get_local_cb_interface(cb_ring).fifo_wr_ptr;
    const uint32_t dbuf = get_local_cb_interface(cb_dram).fifo_wr_ptr;
    const uint32_t sink = get_local_cb_interface(cb_sink).fifo_wr_ptr;
    const uint32_t tlist = 8 + 4 * n_phases;
    uint32_t ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t t0 = clk[0];
    for (uint32_t ph = 0; ph < n_phases; ++ph) {
        const uint32_t kb = get_arg_val<uint32_t>(8 + 4 * ph);
        const uint32_t count = get_arg_val<uint32_t>(9 + 4 * ph);
        const uint32_t bytes = get_arg_val<uint32_t>(10 + 4 * ph);
        const uint32_t kind = kb & 0xFF, bar = (kb >> 8) & 0xFF;
        uint32_t at = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (kind == 0) {
                noc_async_read(s.get_noc_addr(rfirst + i), dbuf + at, bytes);
                at += bytes;
                if (at + bytes > dcb_bytes) {
                    at = 0;
                }
            } else if (kind == 2) {
                noc_async_write(ring + ((i * bytes) & 0x7FFF), s.get_noc_addr(wfirst + i), bytes);
            } else {
                const uint32_t xy = get_arg_val<uint32_t>(tlist + (me + 1 + 7 * i) % n_targets);
                const uint32_t off = (i * bytes) % src_bytes;
                if (kind == 1) {
                    noc_async_read(get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, src + off), dbuf + at, bytes);
                    at += bytes;
                    if (at + bytes > dcb_bytes) {
                        at = 0;
                    }
                } else {
                    noc_async_write(ring + ((i * bytes) & 0x7FFF), get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, sink + off),
                                    bytes);
                }
            }
        }
        ts[2 * ph] = clk[0];
        if (bar & 1) {
            noc_async_read_barrier();
        }
        if (bar & 2) {
            noc_async_write_barrier();
        }
        if (bar) {
            ts[2 * ph + 1] = clk[0];
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 128 * slot + 64 * risc);
    rec[0] = (0xD3A3u << 16) | slot;
    rec[1] = n_phases;
    rec[2] = t0;
    rec[3] = t1;
    for (uint32_t k = 0; k < 8; ++k) {
        rec[4 + k] = ts[k];
    }
    rec[12] = my_x[0] | (my_y[0] << 8);
    rec[13] = risc;
}
