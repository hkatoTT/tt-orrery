// SPDX-License-Identifier: Apache-2.0
// orrery: the Ethernet tiles (orrery's own; ttsim has no Ethernet). Their registers as the firmware and the fabric
// routers use them (tt-metal tt_eth_ss_regs.h, tunneling.h, dev_mem_map.h), and the transmitter's timing: a command
// on a transmit queue sends L1 bytes (or a register value) to the tile at the other end of the link, where they land
// after the serialization and the link's latency. Which chip and channel that is, and when the bytes cross over, is
// the system's (system.cpp); a Sim only queues what its tiles send (eth_out) and lands what it is given (eth_inject).
#include <algorithm>
#include <cstring>

#include "chip.h"
#include "orrery.h"
#include "sim.h"

namespace orrery {

namespace {
// transmit queue registers (offsets in a queue's window)
constexpr uint32_t kTxqCmd = 0x4, kTxqStatus = 0x8, kTxqSrc = 0x14, kTxqSize = 0x18, kTxqDest = 0x1C, kTxqRegData = 0x44;
constexpr uint32_t kTxqAcceptAhead = 0x6C;  // DATA_PACKET_ACCEPT_AHEAD: packets accepted before the earlier ones are sent
constexpr uint32_t kTxqCmdRaw = 1, kTxqCmdData = 2, kTxqCmdReg = 4, kTxqCmdFlush = 8;
constexpr uint32_t kTxqStatusOngoing = 1u << 16;  // ETH_TXQ_STATUS_CMD_ONGOING_BIT on Blackhole
// the PTP timer (eth_fw_api.h ETH_CORE_A_ETH_CTRL_A_PTP_TIMER_A_CFR_TIMER_LO/HI): the base firmware's link checks
constexpr uint32_t kPtpLo = 0xFFB98850u, kPtpHi = 0xFFB98854u;
// the PCS status (eth_fw_api.h ETH_CORE_A_ETH_CTRL_A_PCS_STATUS_REG_ADDR): 1 = the link is up (every modelled link is)
constexpr uint32_t kPcsStatus = 0xFFB9800Cu;
// the controller's other register windows whose values orrery only keeps: the RISC controls past the debug registers
// (interrupt modes, ...), the receive queues and the MAC (packet configuration, routing)
bool eth_kept_reg(uint32_t a) {
    return (a >= 0xFFB14000u && a <= 0xFFB14FFFu) || (a >= 0xFFB94000u && a <= 0xFFB9FFFFu);
}
}  // namespace

Acc Tile::eth_mmio_rd32(uint32_t rv, uint32_t a, uint32_t* out, bool* handled) {
    const ChipSpec& s = chip->spec;
    *handled = true;
    for (size_t k = 0; k < s.eth_harts.size(); k++)
        if (a == s.eth_harts[k].reset_pc_reg) return *out = eth_reset_pc[k], Acc::Done;
    if (a >= s.eth_txq_base && a < s.eth_txq_base + s.eth_txqs * s.eth_txq_stride) {
        uint32_t q = (a - s.eth_txq_base) / s.eth_txq_stride, off = (a - s.eth_txq_base) % s.eth_txq_stride;
        ORRERY_CHECK(off < 0x100 && !(off & 3), "Ethernet tile %u: TXQ%u register 0x%x not modelled", id, q, off);
        bool busy = sim && sim->eth_txq_busy(id, q);
        if (off == kTxqCmd) return *out = busy ? 1 : 0, Acc::Done;  // 1 while a command is ongoing
        if (off == kTxqStatus) return *out = (txq[q][off / 4] & ~kTxqStatusOngoing) | (busy ? kTxqStatusOngoing : 0), Acc::Done;
        return *out = txq[q][off / 4], Acc::Done;
    }
    if (a == kPtpLo || a == kPtpHi) return *out = a == kPtpLo && sim ? sim->tm.eth_ptp_value : 0, Acc::Done;
    if (a == kPcsStatus) return *out = 1, Acc::Done;
    if (eth_kept_reg(a)) {
        auto it = eth_regs.find(a);
        *out = it == eth_regs.end() ? 0 : it->second;
        return Acc::Done;
    }
    *handled = false;
    return Acc::Done;
}

Acc Tile::eth_mmio_wr32(uint32_t rv, uint32_t a, uint32_t v, bool* handled) {
    const ChipSpec& s = chip->spec;
    *handled = true;
    for (size_t k = 0; k < s.eth_harts.size(); k++)
        if (a == s.eth_harts[k].reset_pc_reg) return eth_reset_pc[k] = v, Acc::Done;
    if (a >= s.eth_txq_base && a < s.eth_txq_base + s.eth_txqs * s.eth_txq_stride) {
        uint32_t q = (a - s.eth_txq_base) / s.eth_txq_stride, off = (a - s.eth_txq_base) % s.eth_txq_stride;
        ORRERY_CHECK(off < 0x100 && !(off & 3), "Ethernet tile %u: TXQ%u register 0x%x not modelled", id, q, off);
        if (off == kTxqCmd) {
            ORRERY_CHECK(v == kTxqCmdRaw || v == kTxqCmdData || v == kTxqCmdReg || v == kTxqCmdFlush,
                       "Ethernet tile %u: TXQ%u command 0x%x (one-hot expected)", id, q, v);
            ORRERY_CHECK(sim != nullptr, "Ethernet tile %u: a transmit without the timing engine", id);
            sim->eth_tx(*this, q, v);
            return Acc::Done;
        }
        txq[q][off / 4] = v;
        return Acc::Done;
    }
    if (a == kPtpLo || a == kPtpHi || eth_kept_reg(a)) return eth_regs[a] = v, Acc::Done;
    *handled = false;
    return Acc::Done;
}

// ---------------------------------------------------------------- the transmitter (Sim)

bool Sim::eth_txq_busy(uint32_t tile, uint32_t q) { return t_cur_time_eth() < eth_tx_[tile].txq_done[q]; }

void Sim::eth_tx(Tile& t, uint32_t q, uint32_t cmd) {
    const uint64_t now = t_cur_time_eth();
    EthTx& x = eth_tx_[t.id];
    ORRERY_CHECK(now >= x.txq_done[q], "Ethernet tile %u: TXQ%u command 0x%x while the previous one is ongoing", t.id, q, cmd);
    if (cmd == 8) return;  // a MAC queue flush: nothing is queued that has not been sent
    EthMsg m{};
    m.tile = t.id;
    m.seq = x.seq++;  // (the tile's own order: the same whatever order the chip's tiles sent in at one time)
    eth_seq++;
    m.sent = now;
    m.addr = t.txq[q][kTxqDest / 4];
    uint64_t wire;
    if (cmd == kTxqCmdReg) {
        m.reg = 1;
        m.value = t.txq[q][kTxqRegData / 4];
        wire = tm.eth_reg_bytes;
    } else {
        const uint32_t src = t.txq[q][kTxqSrc / 4], len = t.txq[q][kTxqSize / 4];
        ORRERY_CHECK(len && src + len <= t.l1.size && m.addr + len <= chip.spec.eth_l1_bytes,
                   "Ethernet tile %u: TXQ%u send of %u bytes from 0x%x to 0x%x", t.id, q, len, src, m.addr);
        m.data.resize(len);
        t.l1.read(src, m.data.data(), len);
        const uint64_t frames = (len + tm.eth_frame_bytes - 1) / tm.eth_frame_bytes;
        wire = len + frames * tm.eth_frame_overhead;
    }
    const uint64_t ser = (wire * 1000 + tm.eth_bytes_per_kcycle - 1) / tm.eth_bytes_per_kcycle;
    const uint64_t ready = now + tm.eth_cmd_cycles;
    if (cmd == kTxqCmdReg) {
        // A register write rides its queue: after that queue's data (the fabric's completions follow their
        // payload), but between another queue's frames (the MAC takes the queues' frames in turn: a credit on the
        // receiver's queue does not wait behind the sender's backlog of data)
        uint64_t start = ready;
        if (x.link_free > ready) {
            const uint64_t frame = ((uint64_t(tm.eth_frame_bytes) + tm.eth_frame_overhead) * 1000 + tm.eth_bytes_per_kcycle - 1) /
                                   tm.eth_bytes_per_kcycle;
            start += (x.link_free - ready) % frame;  // the end of the frame on the wire
            x.link_free += ser;                      // (its bytes push the backlog back)
        }
        x.txq_done[q] = start + ser;
        m.t = std::max(start + ser + (tm.eth_reg_latency ? tm.eth_reg_latency : tm.eth_latency), x.last_land[q]);
    } else {
        const uint64_t start = std::max(ready, x.link_free);
        x.link_free = start + ser;
        // the command is done once the queue has taken it: with DATA_PACKET_ACCEPT_AHEAD = N, once fewer than N
        // earlier sends are still being serialized; with N = 0, once it is sent
        const uint32_t ahead = t.txq[q][kTxqAcceptAhead / 4];
        auto& pend = x.pending;
        while (!pend.empty() && pend.front() <= ready) pend.pop_front();
        if (ahead == 0) {
            x.txq_done[q] = start + ser;
        } else {
            x.txq_done[q] = ready;
            if (pend.size() >= ahead) x.txq_done[q] = std::max(x.txq_done[q], pend[pend.size() - ahead]);
        }
        pend.push_back(start + ser);
        m.t = std::max(start + ser + tm.eth_latency, x.last_land[q]);
    }
    x.last_land[q] = m.t;
    eth_out.push_back(std::move(m));
    // the queue's pollers see the command done
    uint32_t e = new_effect();
    Effect& ef = effects_[e];
    ef.kind = Effect::EthTxDone;
    ef.tile = t.id;
    ef.a = q;
    schedule_effect(x.txq_done[q], e);
}

void Sim::eth_inject(uint32_t tile, const EthMsg& m, uint32_t from) {
    ORRERY_CHECK(tile < chip.tiles.size() && chip.tiles[tile]->kind == 'E', "eth_inject: tile %u is not an Ethernet tile", tile);
    ORRERY_CHECK(m.t >= H().now, "eth_inject: a message landing at %llu, before the engine's time %llu",
               (unsigned long long)m.t, (unsigned long long)H().now);
    uint32_t e = new_effect();
    Effect& ef = effects_[e];
    ef.kind = Effect::EthLand;
    ef.tile = tile;
    // (its key: the sending chip, its tile and the tile's order, the same whatever the system's windows and the order
    // the sending chip's tiles ran in)
    ORRERY_CHECK(m.tile < 512 && from < 1024, "eth_inject: tile %u of chip %u (the key's room)", m.tile, from);
    ef.key = (uint64_t(chip.tiles.size() + 2 + (uint64_t(from) << 9) + m.tile) << 40) | (m.seq & ((1ull << 40) - 1));
    ef.a = m.addr;
    ef.b = m.reg;
    ef.c = m.value;
    ef.data = m.data;
    schedule_effect(m.t, e);
}

void Sim::eth_apply(uint32_t e) {
    Effect& ef = effects_[e];
    Tile& t = *chip.tiles[ef.tile];
    if (ef.kind == Effect::EthTxDone) {
        const ChipSpec& s = chip.spec;
        l1_written(t.id, s.eth_txq_base + ef.a * s.eth_txq_stride, 0x100);  // wakes the queue's pollers
    } else if (!ef.b) {  // data into the L1
        t.l1.write(ef.a, ef.data.data(), uint32_t(ef.data.size()));
        l1_written(t.id, ef.a, uint32_t(ef.data.size()));
    } else if (ef.a < t.l1.size) {  // a register write to an L1 word
        t.l1.wr32(ef.a, ef.c);
        l1_written(t.id, ef.a, 4);
    } else {
        ORRERY_CHECK(t.mmio_wr32(0xFE, ef.a, ef.c) == Acc::Done, "Ethernet tile %u: a remote register write stalled", t.id);
    }
    std::vector<uint8_t>().swap(ef.data);  // (not kept in the slot when it is reused)
    free_effect(e);
}

void Sim::stop_hart(uint32_t tile, uint32_t rv) {
    HartInfo& hi = harts_[tile * 5 + rv];
    hi.state = HartInfo::Off;
    ghost(hq(tile * 5 + rv));
    hq_set(tile * 5 + rv, ~0ull);
}

}  // namespace orrery
