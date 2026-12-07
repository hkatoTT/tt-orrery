// mwr_bench.cpp: rwov_bench.cpp + a fixed target per phase
// (aux bits 4 .. 6: the target list's index + 1; 0: as before, (reader + 1 + 7 i) mod targets) and a size pattern
// (aux bit 7: the phase's first transaction is twice the phase's bytes, as mHC's write stage sends 16 KB then two 8 KB to
// each peer). For the bench test_mwr_bench.py: mHC's write stage alone (each core of a column writes its peers).
// rwov_bench.cpp: noc_req_matrix3_bench.cpp (the NoC request
// path bench matrix kernel) + two aux bits: a flush after each write and a gap after each
// transaction. For the bench test_rwov_bench.py: one core reading on NoC 1 while the same core's other RISC writes
// on NoC 0 (the ring reduce-scatter worker's form).
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The NoC request path's bench matrix, part 2: the write side (tests/test_noc_req_matrix2_bench.py).
// As part 1's kernel (noc_req_matrix_bench.cpp: up to 4 phases of NoC
// transactions back to back on the kernel's NoC, each phase's issue and barrier timed on the wall clock), with each
// phase's 4th word choosing the static VC, the page stride and the page set, posted writes, atomics and reads and
// writes taking turns. Kinds: 0 DRAM read (into the DRAM CB), 1 L1 read (another core's source CB: target (reader + 1
// + 7 i) mod targets, offset (i * bytes) mod the source's size), 2 DRAM write (from the ring), 3 L1 write (into another
// core's sink CB, targets and offsets as kind 1), 4 atomic increment of a word in another core's sink CB (targets as
// kind 1, offset (i * 64) mod the sink's size), 5 a DRAM read and a DRAM write in turn (count pairs, pages as kinds 0
// and 2). DRAM page of transaction i: base + (i * stride) mod span, base = this core's first page (args 5 / 6) or, with
// the shared page set, page 0 (reads) / the shared write pages (arg 8) for every core alike; span = the core's pages
// (132 reads, 40 writes) or the shared set's (args 9 / 10).
// Runtime args: 0 rec, 1 slot, 2 reader index, 3 n_targets, 4 the DRAM tensor's address, 5 its first read page for
// this core, 6 its first write page, 7 n_phases, 8 the shared write pages' first page, 9 the shared read span, 10 the
// shared write span, 11 .. 11 + 4 n_phases - 1 the phases (kind | barrier << 8 (1 read, 2 write, 3 both, 4 atomic,
// 8 posted flush), count, bytes, aux = vc + 1 (0: the API's default, NOC_UNICAST_WRITE_VC) | stride << 8 (0: 1) |
// shared << 16 | posted << 17 | bank by core << 18: the base + the reader's index, so that with stride 8 each core's
// transactions stay on one bank and the cores spread over the banks), then n_targets words (NoC x | y << 8).
// CT args: 0 source CB, 1 ring CB, 2 DRAM CB, 3 sink CB, 4 the arm's number, 5 the RISC (0 / 1), 6 the source's bytes,
// 7 the DRAM CB's bytes, 8 the kernel's index in its arm, then the tensor's accessor. After the phases: the read,
// write, posted-flush and atomic barriers of the kinds this kernel issued only (the NIU's counters are per NoC, shared
// by the core's RISCs, and each barrier waits for them to equal this RISC's own count: with two RISCs on one NoC a
// barrier of a kind only the other RISC issued never ends; orrery found it, exact run of the mock capture). The record (16 words at rec + 128 slot + 64 risc): 0 magic 0xD3A4 << 16 | slot, 1
// n_phases, 2 t0, 3 t1 (after the final barriers), 4 .. 11 per phase t after its issue and t after its barrier (0 if
// none), 12 the NoC x | y << 8 of this core, 13 the RISC, 14 the kernel's index.
#include "api/dataflow/dataflow_api.h"

inline uint32_t pg(uint32_t base, uint32_t j, bool bset, uint32_t off) {
    return bset ? 8 * (base / 8 + j / 4) + (j & 3) + off : base + j;
}

void kernel_main() {
    const uint32_t rec_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot = get_arg_val<uint32_t>(1);
    const uint32_t me = get_arg_val<uint32_t>(2);
    const uint32_t n_targets = get_arg_val<uint32_t>(3);
    const uint32_t dram_addr = get_arg_val<uint32_t>(4);
    const uint32_t rfirst = get_arg_val<uint32_t>(5);
    const uint32_t wfirst = get_arg_val<uint32_t>(6);
    const uint32_t n_phases = get_arg_val<uint32_t>(7);
    const uint32_t wshared = get_arg_val<uint32_t>(8);
    const uint32_t rspan_sh = get_arg_val<uint32_t>(9);
    const uint32_t wspan_sh = get_arg_val<uint32_t>(10);
    constexpr uint32_t cb_src = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ring = get_compile_time_arg_val(1);
    constexpr uint32_t cb_dram = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sink = get_compile_time_arg_val(3);
    constexpr uint32_t risc = get_compile_time_arg_val(5);
    constexpr uint32_t src_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t dcb_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t kidx = get_compile_time_arg_val(8);
    constexpr auto dargs = TensorAccessorArgs<9>();
    const auto s = TensorAccessor(dargs, dram_addr);
    volatile tt_reg_ptr uint32_t* clk = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t src = get_local_cb_interface(cb_src).fifo_wr_ptr;
    const uint32_t ring = get_local_cb_interface(cb_ring).fifo_wr_ptr;
    const uint32_t dbuf = get_local_cb_interface(cb_dram).fifo_wr_ptr;
    const uint32_t sink = get_local_cb_interface(cb_sink).fifo_wr_ptr;
    const uint32_t tlist = 11 + 4 * n_phases;
    uint32_t ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t used = 0;  // 1 reads, 2 non-posted writes, 4 atomics, 8 posted writes
    const uint32_t t0 = clk[0];
    for (uint32_t ph = 0; ph < n_phases; ++ph) {
        const uint32_t kb = get_arg_val<uint32_t>(11 + 4 * ph);
        const uint32_t count = get_arg_val<uint32_t>(12 + 4 * ph);
        const uint32_t bytes = get_arg_val<uint32_t>(13 + 4 * ph);
        const uint32_t aux = get_arg_val<uint32_t>(14 + 4 * ph);
        const uint32_t kind = kb & 0xFF, bar = (kb >> 8) & 0xFF;
        const uint32_t vc = (aux & 0xF) ? (aux & 0xF) - 1 : NOC_UNICAST_WRITE_VC;
        const uint32_t stride = ((aux >> 8) & 0xFF) ? ((aux >> 8) & 0xFF) : 1;
        const bool shared = (aux >> 16) & 1, posted = (aux >> 17) & 1, corebank = (aux >> 18) & 1;
        // matrix3: bank set (aux bit 19): transaction i's page is 8 (base / 8 + j / 4) + j mod 4 + off,
        // j = (i stride) mod span, off = aux bits 20 .. 22: the transactions cycle the 4 banks off .. off + 3 only
        const bool bset = (aux >> 19) & 1;
        const uint32_t boff = (aux >> 20) & 7;
        // rwov: aux bit 23 = noc_async_writes_flushed() after each write (as the ring reduce-scatter's
        // writer after each packet), aux bits 24 .. 31 = a gap of 16 x that many cycles (wall clock) after each transaction
        const bool flush_each = (aux >> 23) & 1;
        const uint32_t gap = ((aux >> 24) & 0xFF) * 16;
        // mwr: aux bits 4 .. 6 = a fixed target (index + 1), bit 7 = the first transaction twice the bytes
        const uint32_t fixed_t = (aux >> 4) & 7;
        const bool first_double = (aux >> 7) & 1;
        const uint32_t rbase = (shared ? 0 : rfirst) + (corebank ? me : 0), rspan = shared ? rspan_sh : 132;
        const uint32_t wbase = (shared ? wshared : wfirst) + (corebank ? me : 0), wspan = shared ? wspan_sh : 40;
        used |= (kind == 0 || kind == 1 || kind == 5) ? 1 : 0;
        used |= (kind == 2 || kind == 3 || kind == 5) ? (posted ? 8 : 2) : 0;
        used |= kind == 4 ? 4 : 0;
        uint32_t at = 0;
        for (uint32_t i = 0; i < count; ++i) {
            if (kind == 0 || kind == 5) {
                noc_async_read(s.get_noc_addr(pg(rbase, (i * stride) % rspan, bset, boff)), dbuf + at, bytes, noc_index, vc);
                at += bytes;
                if (at + bytes > dcb_bytes) {
                    at = 0;
                }
            }
            if (kind == 2 || kind == 5) {
                const uint64_t a = s.get_noc_addr(pg(wbase, (i * stride) % wspan, bset, boff));
                if (posted) {
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(ring + ((i * bytes) & 0x7FFF), a, bytes, noc_index,
                                                                         vc);
                } else {
                    noc_async_write(ring + ((i * bytes) & 0x7FFF), a, bytes, noc_index, vc);
                }
            } else if (kind == 1 || kind == 3 || kind == 4) {
                const uint32_t xy = get_arg_val<uint32_t>(tlist + (fixed_t ? fixed_t - 1 : (me + 1 + 7 * i) % n_targets));
                if (kind == 1) {
                    const uint32_t off = (i * bytes) % src_bytes;
                    noc_async_read(get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, src + off), dbuf + at, bytes, noc_index, vc);
                    at += bytes;
                    if (at + bytes > dcb_bytes) {
                        at = 0;
                    }
                } else if (kind == 3) {
                    const uint32_t nb = (first_double && i == 0) ? 2 * bytes : bytes;
                    const uint32_t off = (first_double ? (i ? (i + 1) * bytes : 0) : i * bytes) % src_bytes;
                    const uint64_t a = get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, sink + off);
                    if (posted) {
                        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(ring + ((i * bytes) & 0x7FFF), a, nb,
                                                                             noc_index, vc);
                    } else {
                        noc_async_write(ring + (first_double ? 0 : ((i * bytes) & 0x7FFF)), a, nb, noc_index, vc);
                    }
                } else {
                    const uint32_t off = (i * 64) % src_bytes;
                    noc_semaphore_inc(get_noc_addr(xy & 0xFF, (xy >> 8) & 0xFF, sink + off), 1, noc_index, vc);
                }
            }
            if (flush_each && (kind == 2 || kind == 3 || kind == 5)) {
                noc_async_writes_flushed();
            }
            if (gap) {
                const uint32_t tg = clk[0];
                while (clk[0] - tg < gap) {
                }
            }
        }
        ts[2 * ph] = clk[0];
        if (bar & 1) {
            noc_async_read_barrier();
        }
        if (bar & 2) {
            noc_async_write_barrier();
        }
        if (bar & 4) {
            noc_async_atomic_barrier();
        }
        if (bar & 8) {
            noc_async_posted_writes_flushed();
        }
        if (bar) {
            ts[2 * ph + 1] = clk[0];
        }
    }
    if (used & 1) {
        noc_async_read_barrier();
    }
    if (used & 2) {
        noc_async_write_barrier();
    }
    if (used & 8) {
        noc_async_posted_writes_flushed();
    }
    if (used & 4) {
        noc_async_atomic_barrier();
    }
    const uint32_t t1 = clk[0];
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_addr + 128 * slot + 64 * risc);
    rec[0] = (0xD3A4u << 16) | slot;
    rec[1] = n_phases;
    rec[2] = t0;
    rec[3] = t1;
    for (uint32_t k = 0; k < 8; ++k) {
        rec[4 + k] = ts[k];
    }
    rec[12] = my_x[0] | (my_y[0] << 8);
    rec[13] = risc;
    rec[14] = kidx;
}
