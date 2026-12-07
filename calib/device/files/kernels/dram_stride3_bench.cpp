// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DRAM requests of one page each at a page step, the cores starting together (tests/test_dram_stride3_bench.py; orrery's
// DRAM model). As dram_stride_bench.cpp, with a barrier before each of the two runs, so the second run is as contended
// as the first: dram_stride_bench.cpp's writes finished their first runs from 5,000 to 65,000 cycles by the core's place,
// and each core's second run met only the first runs still going.
// `count` requests, request i to page first + i page_step of an interleaved tensor (one page `bytes` bytes):
//   mode 0  reads, `depth` transaction ids in flight (a read barrier on the oldest one before reusing it)
//   mode 1  writes (non-posted), one write barrier at the end
//   mode 2  read then write back each page (the read's barrier, then the write), as update_cache's reader / compute /
//           writer one tile at a time
// The barrier (ncores > 1): every core increments semaphore 0 of the coordinator (cx, cy: the arm's core 0, slot mod 32 0); the coordinator waits for all
// of them, then multicasts semaphore 1 = the run's number (1, 2) to the rectangle (mx0, my0) .. (mx1, my1) of the arm's
// cores, itself included (the rectangle in this NoC's corner order); every core waits for it, then starts.
// A record of 16 words, written to the DRAM result tensor's page `slot` (64-byte pages over the 8 banks): 0 magic
// 0xD530 << 16 | slot, 1 mode, 2 page_step, 3 count, 4 / 5 the runs' cycles, 6 / 7 run 0's start / end and 8 / 9 run
// 1's on the wall clock (its low word), 10 depth, 11 ncores, 14 / 15 this core's x / y.
// Runtime args: addr, first, count, page_step, mode, depth, out, slot, ncores, cx, cy, mx0, my0, mx1, my1.
// Compile-time args: cb, then the accessor. CB cb: 4 pages of data, then 64 bytes of record. Semaphores 0 and 1.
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
    const uint32_t ncores = get_arg_val<uint32_t>(8);
    const uint32_t cx = get_arg_val<uint32_t>(9);
    const uint32_t cy = get_arg_val<uint32_t>(10);
    const uint32_t mx0 = get_arg_val<uint32_t>(11);
    const uint32_t my0 = get_arg_val<uint32_t>(12);
    const uint32_t mx1 = get_arg_val<uint32_t>(13);
    const uint32_t my1 = get_arg_val<uint32_t>(14);
    const auto s = TensorAccessor(args, addr);
    const uint32_t bytes = s.get_aligned_page_size();
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const uint8_t own = noc_index;
    const uint32_t sem_cnt = get_semaphore(0);
    const uint32_t sem_go = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_cnt);
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
    const bool coord = slot % 32 == 0;  // (the arm's core 0: the test's slot a x 32 + core)
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t t0[2] = {0, 0}, t1[2] = {0, 0};
    for (uint32_t r = 0; r < 2; ++r) {
        if (ncores > 1) {
            noc_semaphore_inc(get_noc_addr(cx, cy, sem_cnt, own), 1, own);
            if (coord) {
                noc_semaphore_wait_min(cnt, ncores * (r + 1));
                *go = r + 1;
                noc_semaphore_set_multicast_loopback_src(
                    sem_go, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_go, own), ncores, false, own);
            }
            noc_semaphore_wait_min(go, r + 1);
        }
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, own);
        t0[r] = clk[0];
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
        t1[r] = clk[0];
    }
    const uint32_t rec_l1 = ring + 4 * bytes;
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_l1);
    rec[0] = (0xD530u << 16) | slot;
    rec[1] = mode;
    rec[2] = step;
    rec[3] = count;
    rec[4] = t1[0] - t0[0];
    rec[5] = t1[1] - t0[1];
    rec[6] = t0[0];
    rec[7] = t1[0];
    rec[8] = t0[1];
    rec[9] = t1[1];
    rec[10] = depth;
    rec[11] = ncores;
    rec[12] = 0;
    rec[13] = 0;
    rec[14] = my_x[own];
    rec[15] = my_y[own];
    constexpr uint32_t B = 8;  // (the result tensor's 64-byte pages over the DRAM banks, as tests/kernels/nocmc_bench.cpp)
    noc_async_write(rec_l1, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, own), 64, own);
    noc_async_write_barrier(own);
    noc_async_atomic_barrier(own);
}
