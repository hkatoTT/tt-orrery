// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The NoC and DRAM latency probe (tests/test_noclat_bench.py; orrery's noc_issue / noc_hop / dram_latency).
// One RISC on one core runs the cases in turn. A case: `reps` transfers one at a time,
// each waiting for its barrier before the next, each timed on the chip's wall clock (AI clock cycles); the case runs
// twice (the first warms the code and the routes). Kinds:
//   0  read `size` bytes from core (x, y)'s L1 (this program's CB on every core: the same address there)
//   1  write `size` bytes to core (x, y)'s L1, waiting for its ack
//   2  read `size` bytes from DRAM bank x at the DRAM buffer + 64 y (bank-local)
//   3  a semaphore increment (an atomic) at core (x, y)'s L1 word, waiting for its ack
// With gap > 0 the RISC first idles `gap` cycles before each transfer (a DRAM channel or a route idle in between);
// the idle time is not counted. Records (16 words, L1 at the CB + 64 (base + case) and DRAM page base + case): 0 magic
// 0xC0D2 << 16 | case, 1 kind, 2 x, 3 y, 4 size, 5 reps, 6 gap, 7 cold sum, 8 warm sum, 9 warm min, 10 warm max,
// 11 risc, 12 this core's x, 13 y, 14-15 0.
// Runtime args: out, base, risc, dram, n cases, then 6 words a case: kind, x, y, size, reps, gap. Compile-time args:
// cb, a key. CB `cb`: 16 KB: the records (8 KB), the area other cores read and write (4 KB, 64-byte aligned), this
// core's landing area (4 KB).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t risc = get_arg_val<uint32_t>(2);
    const uint32_t dram_addr = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t B = 8;  // DRAM banks (the records' 64-byte pages interleaved over them)

    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ring = get_write_ptr(cb);
    const uint32_t area = (ring + 8192 + 63) & ~63u;  // (the same on every core: the same CB)
    const uint32_t landing = area + 4096;
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t kind = get_arg_val<uint32_t>(5 + 6 * c);
        const uint32_t x = get_arg_val<uint32_t>(6 + 6 * c);
        const uint32_t y = get_arg_val<uint32_t>(7 + 6 * c);
        const uint32_t size = get_arg_val<uint32_t>(8 + 6 * c);
        const uint32_t reps = get_arg_val<uint32_t>(9 + 6 * c);
        const uint32_t gap = get_arg_val<uint32_t>(10 + 6 * c);
        const uint64_t a = kind == 2 ? get_noc_addr_from_bank_id<true>(x, dram_addr + 64 * y, noc_index)
                                     : get_noc_addr(x, y, area, noc_index);
        uint32_t sum[2] = {0, 0}, mn = ~0u, mx = 0;
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t i = 0; i < reps; ++i) {
                if (gap) {
                    const uint32_t g0 = clk[0];
                    while (clk[0] - g0 < gap) {
                    }
                }
                const uint32_t t0 = clk[0];
                if (kind == 0 || kind == 2) {
                    noc_async_read(a, landing, size, noc_index);
                    noc_async_read_barrier(noc_index);
                } else if (kind == 1) {
                    noc_async_write(landing, a, size, noc_index);
                    noc_async_write_barrier(noc_index);
                } else {
                    noc_semaphore_inc(a, 1, noc_index);
                    noc_async_atomic_barrier(noc_index);
                }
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
        rec[0] = (0xC0D2u << 16) | c;
        rec[1] = kind;
        rec[2] = x;
        rec[3] = y;
        rec[4] = size;
        rec[5] = reps;
        rec[6] = gap;
        rec[7] = sum[0];
        rec[8] = sum[1];
        rec[9] = mn;
        rec[10] = mx;
        rec[11] = risc;
        rec[12] = my_x[noc_index];
        rec[13] = my_y[noc_index];
        rec[14] = 0;
        rec[15] = 0;
    }
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t slot = base + c;
        noc_async_write(
            ring + 64 * slot, get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, noc_index), 64,
            noc_index);
    }
    noc_async_write_barrier(noc_index);
}
