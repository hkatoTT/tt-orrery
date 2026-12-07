// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// What shifts a loop's turn by 4 / 8 / 16 cycles from program to program (tests/test_ifetch_quiet_bench.py; orrery's
// instruction fetch): the device showed the same
// binary at the same L1 address taking a ring of 42 RISC-V instructions in 42.8 + 4 k cycles, k fixed for a program and
// drawn anew at each one. Here the math TRISC times `turns` turns of a ring on the wall clock (ring 0: 40 dependent addi,
// addi, bnez: 168 bytes; ring 1: 14 of them, 64 bytes) and writes the cycles to an L1 record; the other TRISCs either
// return at once (their firmware then waits in L1 for the next go: the default) or spin `spin` turns of a register-only
// loop (no L1 access) while it runs (QUIET 1). With the data movement kernels of ifq_dm.cpp spinning as well, no RISC
// but the timed one touches L1 during its rings.
// Compile-time args: turns, spin, the record's L1 address, the slot (unused but for the program cache). Defines: RING,
// QUIET.
#include <cstdint>
#include "api/compute/common.h"

void kernel_main() {
    constexpr uint32_t turns = get_compile_time_arg_val(0);
    constexpr uint32_t spin = get_compile_time_arg_val(1);
    constexpr uint32_t rec_addr = get_compile_time_arg_val(2);
#if defined(TRISC_MATH)
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    uint32_t n = turns, a = 0;
    const uint32_t t0 = clk[0];
#if RING == 0
    asm volatile(
        ".option push\n"
        ".option norvc\n"
        "1:\n"
        ".rept 40\n"
        "addi %0, %0, 1\n"
        ".endr\n"
        "addi %1, %1, -1\n"
        "bnez %1, 1b\n"
        ".option pop\n"
        : "+r"(a), "+r"(n));
#else
    asm volatile(
        ".option push\n"
        ".option norvc\n"
        "1:\n"
        ".rept 14\n"
        "addi %0, %0, 1\n"
        ".endr\n"
        "addi %1, %1, -1\n"
        "bnez %1, 1b\n"
        ".option pop\n"
        : "+r"(a), "+r"(n));
#endif
    const uint32_t t1 = clk[0];
    volatile uint32_t* rec = reinterpret_cast<volatile uint32_t*>(rec_addr);
    rec[0] = 0xD1F00000u | RING;
    rec[1] = t1 - t0;
    rec[2] = turns;
    rec[3] = a;
    uint32_t pc;
    asm volatile("auipc %0, 0" : "=r"(pc));
    rec[4] = pc;
#else
#if QUIET
    uint32_t m = spin;
    asm volatile(
        "1:\n"
        "addi %0, %0, -1\n"
        "bnez %0, 1b\n"
        : "+r"(m));
#endif
#endif
}
