// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensix mailbox FIFO's depth (tests/test_mbox_bench.py; orrery's mailbox_depth):
// the unpack TRISC writes `words` words to the math TRISC's mailbox (cb_api.h's get_tile_address writes one
// to math and one to pack per call), stamping the wall clock after each write; the math TRISC waits `delay` cycles,
// reads the mailbox's count register (mailbox_not_empty's word), then reads the words, stamping each. A write that
// finds the FIFO full waits for a read: the stamps show after how many words the writer waited. No Tensix
// instructions, no NoC; the reader reads every word written, so nothing is left in the mailbox.
// Records (an L1 shard on this core, 64 words at rec_addr): [0] 0xB0B0 << 16 | 1 (writer done), [1] the writer's
// start (wall clock), [2 + i] write i's stamp after the start; [16] 0xB0B0 << 16 | 2 (reader done), [17] the reader's
// start, [18] the count register before the reads, [19 + i] word i read, [27 + i] read i's stamp after the start,
// [35] the count register after the reads. Runtime args: rec_addr, words (<= 8), delay.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t words = get_arg_val<uint32_t>(1);
    const uint32_t delay = get_arg_val<uint32_t>(2);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    volatile uint32_t* rec = reinterpret_cast<volatile uint32_t*>(rec_addr);
#if defined(TRISC_UNPACK)
    const uint32_t t0 = clk[0];
    rec[1] = t0;
    for (uint32_t i = 0; i < words; ++i) {
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 0x100u + i);
        rec[2 + i] = clk[0] - t0;
    }
    rec[0] = (0xB0B0u << 16) | 1;
#elif defined(TRISC_MATH)
    const uint32_t t0 = clk[0];
    rec[17] = t0;
    while (clk[0] - t0 < delay) {
    }
    rec[18] = ckernel::mailbox_base[ckernel::ThreadId::UnpackThreadId][1];
    for (uint32_t i = 0; i < words; ++i) {
        rec[19 + i] = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        rec[27 + i] = clk[0] - t0;
    }
    rec[35] = ckernel::mailbox_base[ckernel::ThreadId::UnpackThreadId][1];
    rec[16] = (0xB0B0u << 16) | 2;
#endif
}
