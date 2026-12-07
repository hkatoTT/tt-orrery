// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The decode matmul's NoC 1 hand-over alone (the partner of dm_form_reader.cpp; tests/test_dm_form_bench.py):
// on BRISC (NoC 1, dedicated NoC mode) as decode_matmul_ctrl.cpp does it on the cores
// that read weights on both NoCs: first NoC 1's command buffers' transaction ids set to 0 and its outstanding counts of
// ids 1 .. 15 cleared (earlier programs can leave them non-zero), then, `delay` cycles of wall clock later (decode
// matmul: when x has landed), sem_noc1 set: from then on the reader (NCRISC) also reads on NoC 1. Having handed over,
// it waits for the reader's sem_done, then (assert builds) takes NoC 1's NIU read count as its own, as
// decode_matmul_ctrl.cpp's end does. delay 0xFFFFFFFF: no hand-over (returns).
// xmc != 0: the hand-over comes from x itself, as decode_matmul_ctrl.cpp's part 1:
//   xmc 1 / 2, the sender (logical (0, 0)): x's `chunks` chunks of `per` 2 KB tiles (bf16 x of the o_proj form: one tile
//   row, 64 tiles, x_chunk 8), xmc 1 read from DRAM (pages over the 8 banks, transaction ids 9 .. 13, up to 4 chunks
//   ahead) into its x area, xmc 2 already in L1 (no reads); each chunk then multicast (linked) to the rectangle (mc0 ..
//   mc1 in NoC 1's corner order, `dests` cores: the sender in it, not counted), and a 4-byte semaphore word c + 1
//   multicast to sem_x after it. The sender does not hand over (its reader is on NoC 0 only, as the op's position 0).
//   xmc 3, a reader of the rectangle: waits for sem_x >= c + 1 for each chunk (x landed), then sets sem_noc1 (as the op's
//   receivers with ks 1), then waits for sem_done. xmc 4: an idle core of the rectangle (returns: x lands, unused).
// cbm (arg 12) != 0: x's area is pushed to its CB chunk by chunk as it lands (the sender after each chunk's
// multicasts), for the consumer dm_form_cons.cpp, as decode_matmul_ctrl.cpp's xcb.
// Runtime args: delay, xmc, x_addr, chunks, per, mc0x, mc0y, mc1x, mc1y, dests, rec, slot, cbm. Compile-time args: sem_noc1,
// sem_done, sem_x, cb_x (the x area: the same L1 address on every core), cb_w (the sender's semaphore words).
// Records (xmc 1 .. 3, the reader's record at rec + 128 slot): word 30 the wall clock (low word) when x had landed
// (receivers) / when the last chunk's multicasts were issued and their writes flushed (sender), 31 this kernel's start.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t sem_noc1 = get_compile_time_arg_val(0);
    constexpr uint32_t sem_done = get_compile_time_arg_val(1);
    constexpr uint32_t sem_x = get_compile_time_arg_val(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w = get_compile_time_arg_val(4);
    const uint32_t delay = get_arg_val<uint32_t>(0);
    const uint32_t xmc = get_arg_val<uint32_t>(1);
    if (xmc == 4 || (xmc == 0 && delay == 0xFFFFFFFFu)) {
        return;
    }
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t t0 = clk[0];
    noc_async_read_set_trid(0, noc_index);
    noc_async_write_set_trid(0, noc_index);
    ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK & ~1u, noc_index);
    if (xmc == 0) {
        while (clk[0] - t0 < delay) {
        }
    } else {
        const uint32_t x_addr = get_arg_val<uint32_t>(2);
        const uint32_t chunks = get_arg_val<uint32_t>(3);
        const uint32_t per = get_arg_val<uint32_t>(4);
        const uint32_t mc0x = get_arg_val<uint32_t>(5), mc0y = get_arg_val<uint32_t>(6);
        const uint32_t mc1x = get_arg_val<uint32_t>(7), mc1y = get_arg_val<uint32_t>(8);
        const uint32_t dests = get_arg_val<uint32_t>(9);
        volatile tt_l1_ptr uint32_t* rec =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(10) + 128 * get_arg_val<uint32_t>(11));
        const uint32_t xbase = get_write_ptr(cb_x);
        const bool cbm = get_arg_val<uint32_t>(12) != 0;
        if (cbm) {
            cb_reserve_back(cb_x, chunks * per);
        }
        const uint32_t sem_addr = get_semaphore(sem_x);
        constexpr uint32_t PAGE = 2048, B = 8, AHEAD = 4, X_TRID0 = 9;
        if (xmc == 3) {  // a reader: x lands chunk by chunk
            volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
            for (uint32_t c = 0; c < chunks; ++c) {
                noc_semaphore_wait_min(sem, c + 1);
                if (cbm) {
                    cb_push_back(cb_x, per);
                }
            }
            rec[30] = clk[0];
            rec[31] = t0;
        } else {  // the sender
            const uint32_t words = get_write_ptr(cb_w);
            auto finish = [&](uint32_t c) {
                if (xmc == 1) {
                    noc_async_read_barrier_with_trid(X_TRID0 + c % (AHEAD + 1));
                }
                const uint32_t src = xbase + c * per * PAGE;
                noc_async_write_multicast(src, get_noc_multicast_addr(mc0x, mc0y, mc1x, mc1y, src), per * PAGE, dests, true);
                volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words + 64 * c);
                *word = c + 1;
                noc_semaphore_set_multicast(words + 64 * c, get_noc_multicast_addr(mc0x, mc0y, mc1x, mc1y, sem_addr), dests);
                if (cbm) {
                    cb_push_back(cb_x, per);
                }
            };
            uint32_t done = 0;
            for (uint32_t c = 0; c < chunks; ++c) {
                if (xmc == 1) {
                    if (c - done == AHEAD) {
                        finish(done);
                        ++done;
                    }
                    noc_async_read_set_trid(X_TRID0 + c % (AHEAD + 1));
                    for (uint32_t i = 0; i < per; ++i) {
                        const uint32_t pg = c * per + i;
                        noc_async_read(get_noc_addr_from_bank_id<true>(pg % B, x_addr + (pg / B) * PAGE, noc_index),
                                       xbase + pg * PAGE, PAGE, noc_index);
                    }
                }
            }
            for (; done < chunks; ++done) {
                finish(done);
            }
            noc_async_read_set_trid(0);
            noc_async_writes_flushed();
            rec[30] = clk[0];
            rec[31] = t0;
            noc_async_write_barrier();
            noc_async_atomic_barrier();
            return;  // (the sender's reader reads on NoC 0 only: no hand-over)
        }
    }
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_noc1)), 1);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done));
    do {
        invalidate_l1_cache();
    } while (*done == 0);
    noc_async_atomic_barrier();
#if ASSERT_ENABLED
    noc_reads_num_issued[noc_index] = NOC_STATUS_READ_REG(noc_index, NIU_MST_RD_RESP_RECEIVED);
#endif
}
