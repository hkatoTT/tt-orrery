// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The dispatch bench's data movement kernel (tests/test_dispatch_bench.py; orrery's
// dispatcher). On BRISC (role 0) it spins `spin` cycles and stamps its start and end on the chip's wall
// clock (AI clock cycles) into this core's record of program `idx`: the stamp tensor's shard, at the same L1 address on
// every core, written by this core only (no NoC). On NCRISC (role 1) it returns at once (one more binary in the kernel
// group). `pad` nops in a branch never taken set the binary's size; `key` only makes the binary another program's.
// Compile-time args: role, pad (nops), key, rta (the runtime args a core: the dispatcher writes them all; the kernel
// reads the first three). Runtime args: idx, spin (cycles), tag, then rta - 3 words. Common runtime args: the records'
// L1 address. Record (64 bytes at address + 64 idx): 0 start, 1 end, 2 idx, 3 tag, 4 key, 5 0xD15B.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr uint32_t pad = get_compile_time_arg_val(1);
    constexpr uint32_t key = get_compile_time_arg_val(2);
    static_assert(key < 0x10000000u, "a key");
    const uint32_t spin = get_arg_val<uint32_t>(1);
    if constexpr (pad > 0) {
        if (spin == 0xFFFFFFFFu) {  // (never: the code is only there for its size)
            asm volatile(".rept %0\n\tnop\n\t.endr" : : "i"(pad));
        }
    }
    if constexpr (role == 0) {
        volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        const uint32_t t0 = clk[0];
        while (clk[0] - t0 < spin) {
        }
        const uint32_t t1 = clk[0];
        const uint32_t idx = get_arg_val<uint32_t>(0);
        volatile tt_l1_ptr uint32_t* rec =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0) + 64 * idx);
        rec[0] = t0;
        rec[1] = t1;
        rec[2] = idx;
        rec[3] = get_arg_val<uint32_t>(2);
        rec[4] = key;
        rec[5] = 0xD15Bu;
    }
}
