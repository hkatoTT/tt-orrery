// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Many cores writing to one at once (tests/test_xchg_bench.py; orrery's NoC): the
// experts op's gate | up row swaps its fp32 partials each item (gu_ctrl.cpp before GC-PIN: every core of a grid row
// writes 8 KB to each of the row's 8 cores, itself too, then raises the 7 others' arrival semaphore and waits for
// theirs), and orrery's wait for them (GC-PIN) was ~0.17 of the device's. One RISC on each core given cases runs them in
// turn, `items` items each, timed on the chip's wall clock. Kinds:
//   0  swap: write `size` bytes to each of the T peers (this core's own slot in their area), the write barrier, an
//      increment of the T - 1 others' semaphore `case`, then wait until T - 1 a item have come (as the op)
//   1  send: the same writes and barrier, no semaphores (one core alone: its out port to T destinations)
//   2  gather: the peers but peer 0 write `size` bytes to peer 0 and raise its semaphore; peer 0 waits for T - 1 a
//      item (the in port of one core with T - 1 writers)
// Records (16 words, L1 at the CB + 64 case, DRAM page slot = base + core id x n cases + case): 0 magic 0xC0D5 << 16 | case, 1 kind, 2 size, 3 items,
// 4 T, 5 this core's index j, 6 send sum (writes + barrier), 7 wait sum (the semaphore), 8 item sum, 9 item max, 10
// item min, 11 cold item sum (the first pass), 12 this core's x, 13 y, 14 the core's id, 15 0.
// Runtime args: out, base slot, core id, n cases, j, T, then T (x, y) peers (NoC coordinates), then 3 words a case:
// kind, size, items. Compile-time args: cb, a key. CB `cb`: 8 KB of records, then the area (T slots of the largest size).
// Semaphores 0 .. n cases - 1: one a case.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t core_id = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t j = get_arg_val<uint32_t>(4);
    const uint32_t T = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t B = 8;  // DRAM banks (the records' 64-byte pages interleaved over them)
    constexpr uint32_t MAXT = 8;

    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ring = get_write_ptr(cb);
    const uint32_t area = ring + 8192;
    uint32_t px[MAXT], py[MAXT];
    for (uint32_t c = 0; c < T && c < MAXT; ++c) {
        px[c] = get_arg_val<uint32_t>(6 + 2 * c);
        py[c] = get_arg_val<uint32_t>(7 + 2 * c);
    }
    const uint32_t a0 = 6 + 2 * T;
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t kind = get_arg_val<uint32_t>(a0 + 3 * k);
        const uint32_t size = get_arg_val<uint32_t>(a0 + 3 * k + 1);
        const uint32_t items = get_arg_val<uint32_t>(a0 + 3 * k + 2);
        const uint32_t sem_addr = get_semaphore(k);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        uint32_t s_send = 0, s_wait = 0, s_item = 0, mx = 0, mn = ~0u, cold = 0;
        uint32_t got = 0;  // arrivals expected so far (the semaphore counts up over both passes)
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t i = 0; i < items; ++i) {
                const uint32_t t0 = clk[0];
                if (kind == 0 || kind == 1) {
                    for (uint32_t c = 0; c < T; ++c) {
                        noc_async_write(area + c * size, get_noc_addr(px[c], py[c], area + j * size, noc_index), size,
                                        noc_index);
                    }
                    noc_async_write_barrier(noc_index);
                } else if (j != 0) {
                    noc_async_write(area, get_noc_addr(px[0], py[0], area + j * size, noc_index), size, noc_index);
                    noc_async_write_barrier(noc_index);
                }
                const uint32_t t1 = clk[0];
                if (kind == 0) {
                    for (uint32_t c = 0; c < T; ++c) {
                        if (c != j) {
                            noc_semaphore_inc(get_noc_addr(px[c], py[c], sem_addr, noc_index), 1, noc_index);
                        }
                    }
                    got += T - 1;
                    noc_semaphore_wait_min(sem, got);
                } else if (kind == 2) {
                    if (j != 0) {
                        noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_addr, noc_index), 1, noc_index);
                    } else {
                        got += T - 1;
                        noc_semaphore_wait_min(sem, got);
                    }
                }
                const uint32_t t2 = clk[0];
                if (r == 0) {
                    cold += t2 - t0;
                } else {
                    s_send += t1 - t0;
                    s_wait += t2 - t1;
                    s_item += t2 - t0;
                    mx = (t2 - t0) > mx ? (t2 - t0) : mx;
                    mn = (t2 - t0) < mn ? (t2 - t0) : mn;
                }
            }
        }
        noc_async_atomic_barrier(noc_index);
        volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 64 * k);
        rec[0] = (0xC0D5u << 16) | k;
        rec[1] = kind;
        rec[2] = size;
        rec[3] = items;
        rec[4] = T;
        rec[5] = j;
        rec[6] = s_send;
        rec[7] = s_wait;
        rec[8] = s_item;
        rec[9] = mx;
        rec[10] = mn;
        rec[11] = cold;
        rec[12] = my_x[noc_index];
        rec[13] = my_y[noc_index];
        rec[14] = core_id;
        rec[15] = 0;
    }
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t slot = base + core_id * n + k;
        noc_async_write(
            ring + 64 * k, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, noc_index), 64,
            noc_index);
    }
    noc_async_write_barrier(noc_index);
}
