// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode matmul's weight stream alone (orrery's DRAM model;
// tests/test_dm_form_bench.py): the reading loop of decode_matmul_weights.cpp (ttnn experimental
// deepseek_prefill decode_matmul) with its compute and control kernels taken away. Row r (r < rows) is one request of
// `sbw` adjacent tile pages of one bank: pages page0 + r rstride + 8 c (c < sbw; 8 = the DRAM banks), sbw x the tile's
// bytes. A chunk is cr rows; up to `ahead` chunks are in flight, each with its own transaction id (1 .. ahead + 1),
// "landed" in order (a chunk's reads waited on by its id). Mode 1: NoC 0 only (this RISC's NoC). Mode 2: NoC 0 until
// the control kernel (dm_form_ctrl.cpp, BRISC, NoC 1) has claimed NoC 1's transaction ids and set sem_noc1, then rows
// alternate between the two NoCs (r odd on NoC 1), as decode_matmul's stream does once x has landed; at most `ahead0`
// chunks in flight until then (0: `ahead`). Mode 3: waits for sem_noc1, then NoC 1 only. Mode 0: nothing (an idle core).
// The landed bytes go to a ring of (ahead + 1) chunk slots in CB `cb`'s space (no consumer: an endless compute).
// At the end sets sem_done (the control kernel ends after it: its NoC 1 counts are this RISC's).
// gate G (mode 2, 0: none): until NoC 1 comes, at most G chunks issued in all, then wait for it (decode matmul's
// weight CB of ahead + 1 chunk slots, which its compute starts to free only once x has landed).
// cbm 1 (arg 14): the ring is CB `cb` itself with decode_matmul_weights.cpp's flow
// control: room for the chunks in flight and the next reserved before it is issued (the CB holds ahead + 1 chunk
// slots), each landed chunk pushed to the consumer (dm_form_cons.cpp, decode_matmul_compute.cpp's loop).
// Runtime args: w_addr, page0, rstride, rows, cr, sbw, ahead, ahead0, mode, rec, slot, lx, ly, gate, cbm.
// Compile-time args: sem_noc1, sem_done, cb (the ring: its L1 space), the run's slot (unused but for the program cache:
// one program a run, as generic_op keys its cache by compile-time args, not runtime args), then the weights' accessor.
// A record of 32 words at rec + 128 slot: 0 0xD6F0 << 16 | slot, 1 mode, 2 chunks, 3 rows, 4 t0, 5 t1 (wall clock, low
// words; t1 after the last chunk landed), 6 the first chunk on both NoCs (chunks: none), 7 the time NoC 1 came (- t0,
// 0: never), 8 lx, 9 ly, 10 ahead, 11 cr, 12 .. 27 the times chunks 0 .. 15 landed (- t0; chunk c at 12 + c for
// c < 16, the last 16 chunks when more), 28 the requests on NoC 1, 29 the total bytes read.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t sem_noc1 = get_compile_time_arg_val(0);
    constexpr uint32_t sem_done = get_compile_time_arg_val(1);
    constexpr uint32_t cb = get_compile_time_arg_val(2);
    constexpr auto w_args = TensorAccessorArgs<4>();
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t page0 = get_arg_val<uint32_t>(1);
    const uint32_t rstride = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t cr = get_arg_val<uint32_t>(4);
    const uint32_t sbw = get_arg_val<uint32_t>(5);
    const uint32_t ahead = get_arg_val<uint32_t>(6);
    const uint32_t ahead0 = get_arg_val<uint32_t>(7);
    const uint32_t mode = get_arg_val<uint32_t>(8);
    const uint32_t rec_addr = get_arg_val<uint32_t>(9);
    const uint32_t slot = get_arg_val<uint32_t>(10);
    if (mode == 0) {
        return;
    }
    const auto s_w = TensorAccessor(w_args, w_addr);
    const uint32_t ring = get_local_cb_interface(cb).fifo_wr_ptr;
    const bool cbm = get_arg_val<uint32_t>(14) != 0;
    CircularBuffer wcb(cb);
    const uint32_t tile = s_w.get_aligned_page_size();
    const uint32_t req = sbw * tile, depth = ahead + 1, chunks = (rows + cr - 1) / cr;
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 128 * slot);
    volatile tt_l1_ptr uint32_t* hand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_noc1));
    for (uint32_t i = 12; i < 28; ++i) {
        rec[i] = 0;
    }
    const uint8_t own = noc_index;  // NoC 0
    const uint8_t other = 1 - noc_index;
    uint32_t pushed = 0, first2 = chunks, n1 = 0, thand = 0;
    bool both = false;
    const uint32_t t0 = clk[0];
    if (mode == 3) {  // NoC 1 only: wait for it
        do {
            invalidate_l1_cache();
        } while (*hand == 0);
        both = true;
        first2 = 0;
        thand = clk[0] - t0;
    }
    auto landed = [&](uint32_t c) {
        if (mode != 3) {
            noc_async_read_barrier_with_trid(c % depth + 1, own);
        }
        if (c >= first2) {
            noc_async_read_barrier_with_trid(c % depth + 1, other);
        }
        if (c + 16 >= chunks) {
            rec[12 + (c + 16 - chunks)] = clk[0] - t0;
        } else if (c < 16) {
            rec[12 + c] = clk[0] - t0;
        }
    };
    for (uint32_t issued = 0; issued < chunks; ++issued) {
        const uint32_t lim = both || ahead0 == 0 ? ahead : ahead0;
        while (issued - pushed >= lim) {
            landed(pushed);
            if (cbm) {
                wcb.push_back(cr * sbw);
            }
            ++pushed;
        }
        if (cbm) {
            wcb.reserve_back((issued - pushed + 1) * cr * sbw);  // room for the ones in flight and this one
        }
        if (mode == 2 && !both) {
            invalidate_l1_cache();
            const uint32_t gate = get_arg_val<uint32_t>(13);
            if (gate != 0 && issued >= gate) {
                while (*hand == 0) {
                    invalidate_l1_cache();
                }
            }
            if (*hand != 0) {
                both = true;
                first2 = issued;
                thand = clk[0] - t0;
            }
        }
        if (mode != 3) {
            noc_async_read_set_trid(issued % depth + 1, own);
        }
        if (both) {
            noc_async_read_set_trid(issued % depth + 1, other);
        }
        const uint32_t dst = ring + (issued % depth) * cr * req;
        const uint32_t r0 = issued * cr;
        const uint32_t nr = rows - r0 < cr ? rows - r0 : cr;
        for (uint32_t r = 0; r < nr; ++r) {
            const uint32_t page = page0 + (r0 + r) * rstride;
            const uint8_t k = mode == 3 ? other : both && ((r0 + r) & 1) ? other : own;
            n1 += k == other ? 1 : 0;
            noc_async_read(s_w.get_noc_addr(page, 0, k), dst + r * req, req, k);
        }
    }
    for (; pushed < chunks; ++pushed) {
        landed(pushed);
        if (cbm) {
            wcb.push_back(cr * sbw);
        }
    }
    const uint32_t t1 = clk[0];
    if (mode != 3) {
        noc_async_read_set_trid(0, own);
    }
    if (both) {
        noc_async_read_set_trid(0, other);
#if ASSERT_ENABLED
        for (uint32_t id = 1; id <= NOC_MAX_TRANSACTION_ID; ++id) {
            ASSERT(ncrisc_noc_read_with_transaction_id_flushed(other, id), DebugAssertNCriscNOCReadsFlushedTripped);
        }
#endif
    }
    noc_async_atomic_barrier();
    rec[0] = (0xD6F0u << 16) | slot;
    rec[1] = mode;
    rec[2] = chunks;
    rec[3] = rows;
    rec[4] = t0;
    rec[5] = t1;
    rec[6] = first2;
    rec[7] = thand;
    rec[8] = get_arg_val<uint32_t>(11);
    rec[9] = get_arg_val<uint32_t>(12);
    rec[10] = ahead;
    rec[11] = cr;
    rec[28] = n1;
    rec[29] = rows * req;
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done)), 1);
}
