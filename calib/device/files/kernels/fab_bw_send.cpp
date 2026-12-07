// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fabric bandwidth test (tests/test_fabric_bw.py): one sender RISC, one link, one way.  Sends `packets` packets of
// `bytes` bytes from this core's stage (CB c_0) over the fabric to the same core of the ring neighbour `dst_chip` (1
// hop), into its landing CB (c_1, the same address on every chip; each packet overwrites the last: a bandwidth test,
// no data checked), the last packet fused with an increment of that core's semaphore 0 once written.  Then, on BRISC,
// waits for `expect` increments of this core's own semaphore 0 (the neighbours' streams into this core: the op ends
// only when every byte has landed) and sets it back to 0.
// Compile-time arg 3 `posted` sends the payload and the header as posted NoC writes (the
// worker's side of a packet without the write acks); arg 4 `hops` (1 when 0) makes the stream a multicast of that many
// hops the neighbour's way (every chip on the way lands it and the next router forwards it: a router with two
// exits, as the decode's x column gather and row all-reduce have).  The wait for the incoming streams is bounded (a
// stream that never lands ends the op instead of hanging it: that call's time is then wrong).
#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

static_assert(std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>, "fabric bw: 2D fabric");

using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

void kernel_main() {
    constexpr uint32_t cb_stage = 0, cb_land = 1, sem_id = 0;
    constexpr bool waiter = get_compile_time_arg_val(0) != 0;  // (BRISC: waits for this core's incoming streams)
    constexpr bool posted = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t hops = get_compile_time_arg_val(4) > 1 ? get_compile_time_arg_val(4) : 1;
    constexpr uint32_t WAIT_LIMIT = 1u << 27;

    size_t a = 0;
    const uint32_t packets = get_arg_val<uint32_t>(a++);
    const uint32_t bytes = get_arg_val<uint32_t>(a++);
    const uint32_t mesh_id = get_arg_val<uint32_t>(a++);
    const uint32_t dst_chip = get_arg_val<uint32_t>(a++);
    const uint32_t me_x = get_arg_val<uint32_t>(a++);  // this core's NoC x, y (the same core on the neighbour)
    const uint32_t me_y = get_arg_val<uint32_t>(a++);
    const uint32_t expect = get_arg_val<uint32_t>(a++);
    const uint32_t active = get_arg_val<uint32_t>(a++);  // 0: no stream from this RISC (only the wait)
    // non-zero: land in DRAM instead, the neighbour's interleaved buffer at this address (pages of `bytes`), packet i
    // into page (i + first) mod `pages`
    const uint32_t dram = get_arg_val<uint32_t>(a++);
    const uint32_t pages = get_arg_val<uint32_t>(a++);
    const uint32_t first = get_arg_val<uint32_t>(a++);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);

    const uint32_t stage = get_read_ptr(cb_stage);
    const uint32_t land = get_write_ptr(cb_land);
    const uint32_t sem = get_semaphore(sem_id);
    if (active != 0) {
        conn.open_start();
        PacketHeaderPool::reset();
        Header h = PacketHeaderPool::allocate_header();
        Header last = PacketHeaderPool::allocate_header();
        if constexpr (hops > 1) {
            uint16_t hh[4] = {0, 0, 0, 0};
            hh[get_next_hop_router_direction(mesh_id, dst_chip)] = hops;
            fabric_set_mcast_route(h, dst_chip, mesh_id, hh[0], hh[1], hh[2], hh[3]);
            fabric_set_mcast_route(last, dst_chip, mesh_id, hh[0], hh[1], hh[2], hh[3]);
        } else {
            fabric_set_unicast_route(h, dst_chip, mesh_id);
            fabric_set_unicast_route(last, dst_chip, mesh_id);
        }
        const uint64_t dst = safe_get_noc_addr(me_x, me_y, land, 0);
        const uint64_t dsem = safe_get_noc_addr(me_x, me_y, sem, 0);
        h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, bytes);
        last->to_noc_fused_unicast_write_atomic_inc(
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, dsem, 1, true}, bytes);
        conn.open_finish();
        for (uint32_t i = 0; i < packets; ++i) {
            Header hd = i + 1 == packets ? last : h;
            if (dram != 0) {
                const InterleavedAddrGen<true> gen = {.bank_base_address = dram, .page_size = bytes};
                const uint64_t d = get_noc_addr((i + first) % pages, gen);
                if constexpr (posted) {  // (the header is rewritten)
                    noc_async_posted_writes_flushed();
                } else {
                    noc_async_writes_flushed();
                }
                if (i + 1 == packets) {
                    hd->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{d, dsem, 1, true}, bytes);
                } else {
                    hd->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{d}, bytes);
                }
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_without_header_non_blocking_from_address<posted>(stage, bytes);
            conn.send_payload_flush_non_blocking_from_address<posted>(
                reinterpret_cast<uint32_t>(hd), sizeof(PACKET_HEADER_TYPE));
        }
        if constexpr (posted) {
            noc_async_posted_writes_flushed();
        }
        conn.close();
        noc_async_write_barrier();
    }
    if constexpr (waiter) {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        for (uint32_t k = 0; k < WAIT_LIMIT; ++k) {
            invalidate_l1_cache();
            if (*s >= expect) {
                break;
            }
        }
        noc_semaphore_set(s, 0);
    }
}
