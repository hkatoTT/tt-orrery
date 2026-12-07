// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fabric pass-through bench (test_fab_ar_bench.py): the row all-reduce's
// traffic (ttnn all_reduce_async's writer: each packet a fused write + semaphore increment, sent to the forward and
// the backward neighbour as line multicasts of 1 or 2 hops) taken apart one piece at a time. One RISC (BRISC) a link
// core: `rounds` rounds, each sends `packets` packets of `bytes` from the stage (CB c_0) into the same core of the
// destination chips' landing (CB c_1), then waits until every source column's increments of this round are in
// (exp[s] per round from source column s, counted in 4 global semaphores: they keep their counts across launches, so
// a neighbour's early packets of the next call are not lost), then the next round. Every chip of a ring then runs in
// lock step after the first round: a round's length is one exchange started together on every chip, whatever the
// chips' start skew. Zones (a profiler build only): FA-OPEN, per round FA-SEND and FA-WAIT.
//   compile-time args: fwd_on, bwd_on, mix (packet i: forward 2 hops when i is even else 1, backward the other way),
//   forward hops, backward hops (when not mix), local (an 8 KB write to this core's own landing per packet, as the
//   all-reduce's local copy), rounds, last_inc (only a round's last packet a fused write + increment, the others plain
//   writes: what a packet's increment costs, as in test_fabric_bw.py)
#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

static_assert(std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>, "fab ar: 2D fabric");

using Header = volatile tt_l1_ptr PACKET_HEADER_TYPE*;

namespace {
FORCE_INLINE void set_route(Header h, uint32_t mesh_id, uint32_t dst_chip, uint32_t hops) {
    uint16_t hh[4] = {0, 0, 0, 0};
    hh[get_next_hop_router_direction(mesh_id, dst_chip)] = hops;
    fabric_set_mcast_route(h, dst_chip, mesh_id, hh[0], hh[1], hh[2], hh[3]);
}

template <typename Conn>
FORCE_INLINE void send(Conn& conn, Header h, uint32_t stage, uint32_t bytes, uint64_t dst, uint64_t sem, bool inc) {
    if (inc) {
        h->to_noc_fused_unicast_write_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst, sem, 1, false},
                                                 bytes);
    } else {
        h->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{dst}, bytes);
    }
    conn.wait_for_empty_write_slot();
    conn.send_payload_without_header_non_blocking_from_address(stage, bytes);
    conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), sizeof(PACKET_HEADER_TYPE));
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_stage = 0, cb_land = 1;
    constexpr bool fwd_on = get_compile_time_arg_val(0) != 0;
    constexpr bool bwd_on = get_compile_time_arg_val(1) != 0;
    constexpr bool mix = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t hf = get_compile_time_arg_val(3);
    constexpr uint32_t hb = get_compile_time_arg_val(4);
    constexpr bool local = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t rounds = get_compile_time_arg_val(6);
    constexpr bool last_inc = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t WAIT_LIMIT = 1u << 26;

    size_t a = 0;
    const uint32_t packets = get_arg_val<uint32_t>(a++);
    const uint32_t bytes = get_arg_val<uint32_t>(a++);
    const uint32_t mesh_id = get_arg_val<uint32_t>(a++);
    const uint32_t fwd_chip = get_arg_val<uint32_t>(a++);
    const uint32_t bwd_chip = get_arg_val<uint32_t>(a++);
    const uint32_t me_x = get_arg_val<uint32_t>(a++);
    const uint32_t me_y = get_arg_val<uint32_t>(a++);
    const uint32_t my_col = get_arg_val<uint32_t>(a++);
    uint32_t sem_addr[4], exp[4];
    for (uint32_t s = 0; s < 4; ++s) {
        sem_addr[s] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t s = 0; s < 4; ++s) {
        exp[s] = get_arg_val<uint32_t>(a++);
    }
    tt::tt_fabric::WorkerToFabricEdmSender conn_f, conn_b;
    if constexpr (fwd_on) {
        conn_f = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    }
    if constexpr (bwd_on) {
        conn_b = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    }

    const uint32_t stage = get_read_ptr(cb_stage);
    const uint32_t land = get_write_ptr(cb_land);
    const uint64_t dst = safe_get_noc_addr(me_x, me_y, land, 0);
    const uint64_t dsem = safe_get_noc_addr(me_x, me_y, sem_addr[my_col], 0);
    Header f1, f2, b1, b2;
    {
        DeviceZoneScopedN("FA-OPEN");
        if constexpr (fwd_on) {
            conn_f.open_start();
        }
        if constexpr (bwd_on) {
            conn_b.open_start();
        }
        PacketHeaderPool::reset();
        f1 = PacketHeaderPool::allocate_header();
        f2 = PacketHeaderPool::allocate_header();
        b1 = PacketHeaderPool::allocate_header();
        b2 = PacketHeaderPool::allocate_header();
        if constexpr (fwd_on) {
            set_route(f1, mesh_id, fwd_chip, mix ? 1 : hf);
            set_route(f2, mesh_id, fwd_chip, mix ? 2 : hf);
            conn_f.open_finish();
        }
        if constexpr (bwd_on) {
            set_route(b1, mesh_id, bwd_chip, mix ? 1 : hb);
            set_route(b2, mesh_id, bwd_chip, mix ? 2 : hb);
            conn_b.open_finish();
        }
    }
    for (uint32_t r = 1; r <= rounds; ++r) {
        {
            DeviceZoneScopedN("FA-SEND");
            for (uint32_t i = 0; i < packets; ++i) {
                const bool even = (i & 1) == 0;
                const bool inc = !last_inc || i + 1 == packets;
                if constexpr (local) {
                    noc_async_write(stage, get_noc_addr(land), bytes);
                }
                if constexpr (fwd_on) {
                    send(conn_f, (mix && even) ? f2 : f1, stage, bytes, dst, dsem, inc);
                }
                if constexpr (bwd_on) {
                    send(conn_b, (mix && !even) ? b2 : b1, stage, bytes, dst, dsem, inc);
                }
                noc_async_writes_flushed();
            }
        }
        {
            DeviceZoneScopedN("FA-WAIT");
            for (uint32_t s = 0; s < 4; ++s) {
                if (exp[s] == 0) {
                    continue;
                }
                volatile tt_l1_ptr uint32_t* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr[s]);
                const uint32_t want = r * exp[s];
                for (uint32_t k = 0; k < WAIT_LIMIT; ++k) {
                    invalidate_l1_cache();
                    if (*c >= want) {
                        break;
                    }
                }
            }
        }
    }
    if constexpr (fwd_on) {
        conn_f.close();
    }
    if constexpr (bwd_on) {
        conn_b.close();
    }
    noc_async_write_barrier();
    // this call's counts off (an atomic add of the two's complement: a neighbour's early packets of the next call stay)
    for (uint32_t s = 0; s < 4; ++s) {
        if (exp[s] != 0) {
            noc_semaphore_inc(get_noc_addr(sem_addr[s]), 0u - rounds * exp[s]);
        }
    }
    noc_async_atomic_barrier();
}
