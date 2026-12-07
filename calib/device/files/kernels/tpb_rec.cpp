// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// tt_push_bench's recorder (tests/test_tt_push_bench.py with
// ORRERY_CALIB_TPB_REC=1): on BRISC of the bench's core, where this program's kernel config sits in L1 (the dispatcher's
// ring slot): the launch message's kernel_config_base and the 5 processors' kernel_text_offset, BRISC's own pc, a
// tag; 8 words written into slot `slot` (32 bytes each) of a DRAM record (a uint32 row-major tensor). Runs once at the
// program's start and ends; the compute kernel's timing is not touched.
// Runtime args: the record's DRAM address (interleaved, a 256-byte page), the slot.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/dev_msgs.h"

void kernel_main() {
    const uint32_t dram = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t l1 = get_write_ptr(0);  // (CB 0's L1 as scratch: nothing reads its values)
    tt_l1_ptr mailboxes_t* const mb = (tt_l1_ptr mailboxes_t*)(MEM_MAILBOX_BASE);
    const launch_msg_t* lm = &(mb->launch[mb->launch_msg_rd_ptr]);
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    w[0] = lm->kernel_config.kernel_config_base[0];
    for (uint32_t p = 0; p < 5; p++) {
        w[1 + p] = lm->kernel_config.kernel_text_offset[p];
    }
    uint32_t pc;
    asm volatile("auipc %0, 0" : "=r"(pc));
    w[6] = pc;
    w[7] = 0x27a27a27u;
    const InterleavedAddrGen<true> g = {.bank_base_address = dram, .page_size = 256};
    noc_async_write(l1, get_noc_addr(0, g) + slot * 32, 32);
    noc_async_write_barrier();
}
