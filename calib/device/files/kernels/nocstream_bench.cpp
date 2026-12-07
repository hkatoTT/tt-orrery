// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Back-to-back NoC transfers (tests/test_nocstream_bench.py; orrery's noc_issue_hold / noc_req_tick).
// noclat_bench.cpp waits for a barrier after every transfer (latency only); here a
// batch issues `count` transfers one after another and waits for one barrier at the end, so the batch's time against
// `count` gives the issue interval (how long one command holds the command buffer and the NIU) apart from the latency.
// A case: `reps` batches (each timed on the chip's wall clock, AI clock cycles), run twice (the first warms the code
// and the routes). Kinds:
//   0  read `size` bytes from core (x, y)'s L1 (this program's CB on every core: the same address there)
//   1  write `size` bytes to core (x, y)'s L1 (acked; the barrier waits for the acks)
//   2  read `size` bytes from DRAM bank x (y: 0 one bank; 1 the banks in turn, this core's index + i)
//   3  write `size` bytes to DRAM bank x (y as for 2; acked)
//   4  write `size` (<= MEM_ZEROS_SIZE) bytes of the core's zero region to its own L1 (a loopback write, as the experts
//      op's zero_tiles<by_write>), transfer i at `big` + i x size
//   5  read `size` bytes of the core's zero region into its own L1 (zero_tiles' read form), at `big` + i x size
//   6  no NoC: 16 word stores of 0x7f7f7f7f at `big` + i x size (the 0/1 tiles' exponents, dn_ctrl's DC-PTZ)
//   7  the command buffer's free time after a write: `count` writes of `size` bytes
//      from the landing to the core's own L1 at `big` + i x max(64, size), each issued by hand right after polling the write
//      command buffer (the library's register writes, no counters; polls past the first counted), then K = `mode`
//      nops before the next poll; the counters once a batch, then the barrier. Record word 14: the warm polls.
//   8  as 7 for reads (the read command buffer; `size` bytes of the core's own landing into `big` + i x max(64, size))
//   9  no transfer: `count` reads of the write command buffer's NOC_CMD_CTRL register, K = `mode` nops after each
//      (the cost of a NoC register read)
//  10  as 9 with the wall clock register (RISCV_DEBUG_REG_WALL_CLOCK_L: an MMIO read off the NoC's registers)
//  11  as 9 with writes of the write command buffer's NOC_TARG_ADDR_LO (no issue: a NoC register write)
// mode 0: the plain calls (noc_async_read / noc_async_write); mode 1: the one-packet calls with state (set once,
// then only the addresses a transfer, as the DSA SDPA's row reads and writes do).
// Transfers in a batch go to (and land at) addresses `stride` = max(64, size) apart, wrapped in an 8 KB window: the
// source and destination offsets agree mod 64 (Blackhole's small transfers need that).
// With align = A > 0 (several cores at once): each batch starts when the chip's wall clock next reaches a multiple of
// 2^A (the same instant on every core: the cores start within a few thousand cycles and a batch takes far less than
// 2^A), so the cores' batches overlap; the last warm batch's start is recorded (a core that entered just across a
// boundary from the others runs a period apart: the test checks the starts).
// (Kinds 7 / 8: mode is K, not the call form.)
// Records (16 words a case, L1 at the CB + 64 (slot) and DRAM page `slot`): 0 magic 0xC0D3 << 16 | case, 1 kind, 2 x,
// 3 y, 4 size, 5 count, 6 mode, 7 cold sum, 8 warm sum, 9 warm min, 10 warm max, 11 risc, 12 this core's x, 13 y,
// 14 the last warm batch's start (wall clock, low word), 15 reps.
// Runtime args: out, base (this core's first slot), risc, dram, n cases, reps, align, (unused), core index, then 6 words
// a case: kind, x, y, size, count, mode. Compile-time args: cb, a key. CB `cb`: 8 KB records + 8 KB area + 8 KB landing
// (+ count x size bytes at `big`, the landing's end, for kinds 4 .. 6).
#include "api/dataflow/dataflow_api.h"

// kinds 7 / 8: `count` transfers, each right after a poll of the command buffer (the polls past the first returned),
// then K nops (the same instructions on the device and on orrery: one binary)
template <uint32_t K, bool WR>
__attribute__((noinline)) uint32_t issue_probe(uint32_t noc, uint32_t src, uint32_t dst, uint32_t coord, uint32_t size,
                                               uint32_t count, uint32_t step) {
    constexpr uint32_t buf = WR ? write_cmd_buf : read_cmd_buf;
    const uint32_t ctrl = NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) |
                          NOC_CMD_RESP_MARKED;
    uint32_t polls = 0;
    for (uint32_t i = 0; i < count; ++i) {
        while (NOC_CMD_BUF_READ_REG(noc, buf, NOC_CMD_CTRL) != NOC_CTRL_STATUS_READY) {
            polls++;
        }
        if constexpr (WR) {  // (ncrisc_noc_fast_write's register writes)
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_CTRL, ctrl);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_TARG_ADDR_LO, src);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_LO, dst);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_COORDINATE, coord);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_AT_LEN_BE, size);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        } else {  // (ncrisc_noc_fast_read's, the dedicated mode: the read's control word set at init)
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_RET_ADDR_LO, dst);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_TARG_ADDR_LO, src);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_TARG_ADDR_COORDINATE, coord);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_AT_LEN_BE, size);
            NOC_CMD_BUF_WRITE_REG(noc, buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        }
        if constexpr (K > 0) {
            asm volatile(".rept %0\n\tnop\n\t.endr" ::"i"(K));
        }
        dst += step;
    }
    return polls;
}

// kinds 9 .. 11: `count` MMIO reads (9: the write command buffer's NOC_CMD_CTRL, 10: the wall clock) or writes (11: its
// NOC_TARG_ADDR_LO) back to back, K nops after each; returns the reads' or (so the reads stay)
template <uint32_t K, uint32_t KIND>
__attribute__((noinline)) uint32_t reg_probe(uint32_t noc, uint32_t v, uint32_t count) {
    uint32_t acc = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if constexpr (KIND == 9) {
            acc |= NOC_CMD_BUF_READ_REG(noc, write_cmd_buf, NOC_CMD_CTRL);
        } else if constexpr (KIND == 10) {
            acc |= *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        } else {
            NOC_CMD_BUF_WRITE_REG(noc, write_cmd_buf, NOC_TARG_ADDR_LO, v + i);
        }
        if constexpr (K > 0) {
            asm volatile(".rept %0\n\tnop\n\t.endr" ::"i"(K));
        }
    }
    return acc;
}

template <uint32_t KIND>
uint32_t reg_probe_k(uint32_t k, uint32_t noc, uint32_t v, uint32_t count) {
    switch (k) {
        case 0: return reg_probe<0, KIND>(noc, v, count);
        case 2: return reg_probe<2, KIND>(noc, v, count);
        case 4: return reg_probe<4, KIND>(noc, v, count);
        default: return ~0u;
    }
}

template <bool WR>
uint32_t issue_probe_k(uint32_t k, uint32_t noc, uint32_t src, uint32_t dst, uint32_t coord, uint32_t size,
                       uint32_t count, uint32_t step) {
#define ORRERY_PROBE_K(n) \
    case n: return issue_probe<n, WR>(noc, src, dst, coord, size, count, step);
    switch (k) {
        ORRERY_PROBE_K(0) ORRERY_PROBE_K(1) ORRERY_PROBE_K(2) ORRERY_PROBE_K(3) ORRERY_PROBE_K(4) ORRERY_PROBE_K(5) ORRERY_PROBE_K(6)
        ORRERY_PROBE_K(7) ORRERY_PROBE_K(8) ORRERY_PROBE_K(9) ORRERY_PROBE_K(10) ORRERY_PROBE_K(12) ORRERY_PROBE_K(16)
        ORRERY_PROBE_K(24) ORRERY_PROBE_K(28) ORRERY_PROBE_K(30) ORRERY_PROBE_K(32) ORRERY_PROBE_K(34) ORRERY_PROBE_K(36)
        ORRERY_PROBE_K(40) ORRERY_PROBE_K(48)
        default: return ~0u;
    }
#undef ORRERY_PROBE_K
}

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t risc = get_arg_val<uint32_t>(2);
    const uint32_t dram_addr = get_arg_val<uint32_t>(3);
    const uint32_t n = get_arg_val<uint32_t>(4);
    const uint32_t reps = get_arg_val<uint32_t>(5);
    const uint32_t align = get_arg_val<uint32_t>(6);
    const uint32_t core_index = get_arg_val<uint32_t>(8);
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t B = 8;         // DRAM banks (the records' 64-byte pages interleaved over them)
    constexpr uint32_t WIN = 8192;    // the window the transfers' addresses wrap in
    constexpr uint32_t A0 = 9;        // the first case's argument

    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t ring = get_write_ptr(cb);
    const uint32_t area = (ring + 8192 + 63) & ~63u;  // (the same on every core: the same CB)
    const uint32_t landing = area + WIN;
    const uint32_t big = landing + WIN;  // (kinds 4 .. 6: count x size bytes from here, no wrap)
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t kind = get_arg_val<uint32_t>(A0 + 6 * c);
        const uint32_t x = get_arg_val<uint32_t>(A0 + 1 + 6 * c);
        const uint32_t y = get_arg_val<uint32_t>(A0 + 2 + 6 * c);
        const uint32_t size = get_arg_val<uint32_t>(A0 + 3 + 6 * c);
        const uint32_t count = get_arg_val<uint32_t>(A0 + 4 + 6 * c);
        const uint32_t mode = get_arg_val<uint32_t>(A0 + 5 + 6 * c);
        const uint32_t stride = size < 64 ? 64 : size;
        const bool dram = kind >= 2;
        const bool rd = kind == 0 || kind == 2;
        uint32_t sum[2] = {0, 0}, mn = ~0u, mx = 0, last_start = 0, polls = 0;
        for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t b = 0; b < reps; ++b) {
                if (align) {
                    const uint32_t next = ((clk[0] >> align) + 1) << align;
                    while ((int32_t)(clk[0] - next) < 0) {
                    }
                }
                const uint32_t t0 = clk[0];
                if (kind >= 9) {
                    const uint32_t p = kind == 9    ? reg_probe_k<9>(mode, noc_index, landing, count)
                                       : kind == 10 ? reg_probe_k<10>(mode, noc_index, landing, count)
                                                    : reg_probe_k<11>(mode, noc_index, landing, count);
                    if (r == 1) {
                        polls |= p;
                    }
                } else if (kind >= 7) {
                    const uint64_t me = get_noc_addr(x, y, 0, noc_index);
                    const uint32_t coord = (uint32_t)(me >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                    const uint32_t p = kind == 7 ? issue_probe_k<true>(mode, noc_index, landing, big, coord, size, count, stride)
                                                 : issue_probe_k<false>(mode, noc_index, landing, big, coord, size, count, stride);
                    if (r == 1) {
                        polls += p;
                    }
                    if (kind == 7) {
                        noc_nonposted_writes_num_issued[noc_index] += count;
                        noc_nonposted_writes_acked[noc_index] += count;
                        noc_async_write_barrier(noc_index);
                    } else {
                        noc_reads_num_issued[noc_index] += count;
                        noc_async_read_barrier(noc_index);
                    }
                } else if (kind >= 4) {
                    if (kind == 4) {
                        for (uint32_t i = 0; i < count; ++i) {
                            noc_async_write(MEM_ZEROS_BASE, get_noc_addr(big + i * size, noc_index), size, noc_index);
                        }
                        noc_async_write_barrier(noc_index);
                    } else if (kind == 5) {
                        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE, noc_index);
                        for (uint32_t i = 0; i < count; ++i) {
                            noc_async_read(zeros, big + i * size, size, noc_index);
                        }
                        noc_async_read_barrier(noc_index);
                    } else {
                        for (uint32_t i = 0; i < count; ++i) {
                            volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(big + i * size);
                            for (uint32_t w = 0; w < 16; ++w) {
                                e[w] = 0x7f7f7f7fu;
                            }
                        }
                    }
                } else if (mode == 1) {
                    // the far address's coordinate and the size once (the first transfer's), then addresses only
                    const uint32_t bank0 = y ? (x + core_index) % B : x;
                    const uint64_t a0 = dram ? get_noc_addr_from_bank_id<true>(bank0, dram_addr, noc_index)
                                             : get_noc_addr(x, y, area, noc_index);
                    if (rd) {
                        noc_async_read_one_packet_set_state(a0, size, 0, noc_index);
                    } else {
                        noc_async_write_one_packet_set_state(a0, size, noc_index);
                    }
                    const uint32_t far0 = dram ? dram_addr : area;
                    for (uint32_t i = 0; i < count; ++i) {
                        const uint32_t off = (i * stride) & (WIN - 1);
                        if (rd) {
                            noc_async_read_one_packet_with_state(far0 + off, landing + off, 0, noc_index);
                        } else {
                            noc_async_write_one_packet_with_state(landing + off, far0 + off, noc_index);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < count; ++i) {
                        const uint32_t off = (i * stride) & (WIN - 1);
                        const uint64_t a =
                            dram ? get_noc_addr_from_bank_id<true>(y ? (x + core_index + i) % B : x, dram_addr + off,
                                                                   noc_index)
                                 : get_noc_addr(x, y, area + off, noc_index);
                        if (rd) {
                            noc_async_read(a, landing + off, size, noc_index);
                        } else {
                            noc_async_write(landing + off, a, size, noc_index);
                        }
                    }
                }
                if (kind >= 4) {
                } else if (rd) {
                    noc_async_read_barrier(noc_index);
                } else {
                    noc_async_write_barrier(noc_index);
                }
                const uint32_t d = clk[0] - t0;
                sum[r] += d;
                if (r == 1) {
                    mn = d < mn ? d : mn;
                    mx = d > mx ? d : mx;
                    last_start = t0;
                }
            }
        }
        const uint32_t slot = base + c;
        volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring + 64 * (c & 127));
        rec[0] = (0xC0D3u << 16) | c;
        rec[1] = kind;
        rec[2] = x;
        rec[3] = y;
        rec[4] = size;
        rec[5] = count;
        rec[6] = mode;
        rec[7] = sum[0];
        rec[8] = sum[1];
        rec[9] = mn;
        rec[10] = mx;
        rec[11] = risc;
        rec[12] = my_x[noc_index];
        rec[13] = my_y[noc_index];
        rec[14] = kind >= 7 ? polls : last_start;
        rec[15] = reps;
        noc_async_write(
            ring + 64 * (c & 127), get_noc_addr_from_bank_id<true>(slot % B, out_addr + (slot / B) * 64, noc_index),
            64, noc_index);
        noc_async_write_barrier(noc_index);
    }
}
