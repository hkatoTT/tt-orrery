// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The NoC multicast's rate (tests/test_nocmc_bench.py; orrery's NoC): the
// experts op's GC-XCOL multicasts a 256 KB slice of x from a grid column's top core to the 7 cores below it and runs
// at ~17 B/c on the device, against ~58 for one core's 2 KB unicasts. One RISC on each core given cases runs
// them in turn. A case: `reps` transfers one at a time (a write or a multicast of `size` bytes from this core's CB
// area to the same address on the target, then the write barrier), timed on the chip's wall clock, twice (the warm
// run reported). Kinds:
//   0  a write to core (x0, y0)
//   1  a multicast to the rectangle (x0, y0) .. (x1, y1) (NoC coordinates in the NoC's own corner order; it may hold
//      this core: `dests` counts the others), as the experts op's noc_async_write_multicast
//   2  kind 1's multicasts back to back, one write barrier after the last (its time: the run's); 3 the same with
//      kind 0's writes (the stream's rate, against kinds 0 / 1's transfer and its acks one at a time)
//   4  kind 2 with linked multicasts (NOC_CMD_VC_LINKED: the path kept for the next packet), the last unlinked
//   5  back to back, each a linked multicast of `size` and then a 4-byte semaphore multicast (unlinked) to the
//      same rectangle, as the router matmul's x sender (kernels/router/rm_x.cpp); 6 the same with the data unlinked
//   7  rm_x's reads alone: `reps` chunks of `size` bytes, each 2 KB pages read from the DRAM buffer `src` (the
//      runtime arg after the cases; 128 pages over the 8 banks, wrapped), a transaction id a chunk, up to 4 chunks in
//      flight (rm_x.cpp's AHEAD), each chunk's read barrier before the next past 4; 8 the same with each chunk then
//      multicast (linked) to the rectangle and a 4-byte semaphore multicast after it, rm_x's form; 9 the same with the
//      data multicast unlinked
// Records (16 words, L1 at the CB + 64 slot and DRAM page slot): 0 magic 0xC0D3 << 16 | case, 1 kind, 2 x0, 3 y0, 4 x1,
// 5 y1, 6 dests, 7 size, 8 reps, 9 cold sum, 10 warm sum, 11 warm min, 12 warm max, 13 risc, 14 this core's x, 15 y.
// Runtime args: out, base slot, risc, n cases, then 8 words a case: kind, x0, y0, x1, y1, dests, size, reps; then
// the DRAM buffer the kinds 7..9 read (0 if none).
// Compile-time args: cb, a key. CB `cb`: 8 KB of records, then the area (the transfers' source and destination).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t risc = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t B = 8;  // DRAM banks (the records' 64-byte pages interleaved over them)

    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ring = get_write_ptr(cb);
    const uint32_t area = ring + 8192;
    const uint32_t sem = area + 65536;  // the semaphore word the kinds 5 / 6 multicast (past their data)
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem) = 1;
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t kind = get_arg_val<uint32_t>(4 + 8 * c);
        const uint32_t x0 = get_arg_val<uint32_t>(5 + 8 * c), y0 = get_arg_val<uint32_t>(6 + 8 * c);
        const uint32_t x1 = get_arg_val<uint32_t>(7 + 8 * c), y1 = get_arg_val<uint32_t>(8 + 8 * c);
        const uint32_t dests = get_arg_val<uint32_t>(9 + 8 * c);
        const uint32_t size = get_arg_val<uint32_t>(10 + 8 * c);
        const uint32_t reps = get_arg_val<uint32_t>(11 + 8 * c);
        const uint64_t a = kind == 0 || kind == 3 ? get_noc_addr(x0, y0, area, noc_index)
                                                  : get_noc_multicast_addr(x0, y0, x1, y1, area, noc_index);
        uint32_t sum[2] = {0, 0}, mn = ~0u, mx = 0;
        for (uint32_t r = 0; r < 2; ++r) {
            if (kind >= 7) {  // rm_x's form: tagged DRAM reads a chunk, up to AHEAD chunks ahead, then (8 / 9) its multicast
                constexpr uint32_t PAGE = 2048, AHEAD = 4, TRID0 = 9, NPG = 128;
                const uint32_t src = get_arg_val<uint32_t>(4 + 8 * n);
                const uint32_t per = size / PAGE;
                noc_async_read_set_trid(0, noc_index);
                noc_async_write_set_trid(0, noc_index);
                reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, noc_index);
                const uint32_t t0 = clk[0];
                uint32_t done = 0, pg = 0;
                auto finish = [&](uint32_t q) {
                    noc_async_read_barrier_with_trid(TRID0 + q % (AHEAD + 1), noc_index);
                    if (kind >= 8) {
                        noc_async_write_multicast(area, a, size, dests, kind == 8, noc_index);
                        noc_semaphore_set_multicast(sem, get_noc_multicast_addr(x0, y0, x1, y1, sem, noc_index),
                                                    dests, false, noc_index);
                    }
                };
                for (uint32_t q = 0; q < reps; ++q) {
                    if (q - done == AHEAD) {
                        finish(done);
                        ++done;
                    }
                    noc_async_read_set_trid(TRID0 + q % (AHEAD + 1), noc_index);
                    for (uint32_t i = 0; i < per; ++i, ++pg) {
                        noc_async_read(get_noc_addr_from_bank_id<true>(pg % B, src + (pg % NPG / B) * PAGE, noc_index),
                                       area + 131072 + i * PAGE, PAGE, noc_index);  // (past the records in the area)
                    }
                }
                for (; done < reps; ++done) {
                    finish(done);
                }
                noc_async_read_set_trid(0, noc_index);
                noc_async_write_barrier(noc_index);
                sum[r] = clk[0] - t0;
                mn = mx = sum[r];
                continue;
            }
            if (kind >= 2) {  // back to back, one barrier at the end: the run's whole time
                const uint32_t t0 = clk[0];
                for (uint32_t i = 0; i < reps; ++i) {
                    if (kind == 3) {
                        noc_async_write(area, a, size, noc_index);
                    } else if (kind == 4) {  // linked, the last one not (its path let go)
                        noc_async_write_multicast(area, a, size, dests, i + 1 < reps, noc_index);
                    } else if (kind >= 5) {  // the data (linked for 5), then the semaphore's word
                        noc_async_write_multicast(area, a, size, dests, kind == 5, noc_index);
                        noc_semaphore_set_multicast(sem, get_noc_multicast_addr(x0, y0, x1, y1, sem, noc_index),
                                                    dests, false, noc_index);
                    } else {
                        noc_async_write_multicast(area, a, size, dests, false, noc_index);
                    }
                }
                noc_async_write_barrier(noc_index);
                sum[r] = clk[0] - t0;
                mn = mx = sum[r];
                continue;
            }
            for (uint32_t i = 0; i < reps; ++i) {
                const uint32_t t0 = clk[0];
                if (kind == 0) {
                    noc_async_write(area, a, size, noc_index);
                } else {
                    noc_async_write_multicast(area, a, size, dests, false, noc_index);
                }
                noc_async_write_barrier(noc_index);
                const uint32_t d = clk[0] - t0;
                sum[r] += d;
                if (r == 1) {
                    mn = d < mn ? d : mn;
                    mx = d > mx ? d : mx;
                }
            }
        }
        const uint32_t slot = base + c;
        volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 64 * slot);
        rec[0] = (0xC0D3u << 16) | c;
        rec[1] = kind;
        rec[2] = x0;
        rec[3] = y0;
        rec[4] = x1;
        rec[5] = y1;
        rec[6] = dests;
        rec[7] = size;
        rec[8] = reps;
        rec[9] = sum[0];
        rec[10] = sum[1];
        rec[11] = mn;
        rec[12] = mx;
        rec[13] = risc;
        rec[14] = my_x[noc_index];
        rec[15] = my_y[noc_index];
    }
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t slot = base + c;
        noc_async_write(
            ring + 64 * slot, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, noc_index), 64,
            noc_index);
    }
    noc_async_write_barrier(noc_index);
}
