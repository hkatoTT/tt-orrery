// SPDX-License-Identifier: Apache-2.0
// orrery: the Tensix front end (FIFO, MOP expander, REPLAY).
//
// Ported from ttsim (https://github.com/tenstorrent/ttsim, Apache-2.0, Copyright 2025-2026
// Tenstorrent USA, Inc.), src/tensix.cpp: tensix_push_inst_fifo, replay_expander, mop_cfg,
// mop_ingest, mop_step_inst, mop_next, tensix_frontend_step, tensix_can_push_inst,
// tensix_push_inst (the TT_ARCH_VERSION == 1 paths). Changes: the FIFO is a ring (tensix.h Ring).
#include "tensix.h"

#include <algorithm>
#include <climits>

#include "orrery.h"
#include "tensix_isa.h"

namespace orrery {

namespace {
constexpr uint32_t OP_NOP = 0x02, OP_MOP = 0x01, OP_MOP_CFG = 0x03, OP_REPLAY = 0x04;
inline bool is_nop(uint32_t inst) { return (inst >> 24) == OP_NOP; }
// A REPLAY's playback, the fast case of frontend_fill's loop (speed only): when the next min(left, room) words of the
// buffer hold no NOP, the loop moves exactly those, one each (a NOP alone is eaten without taking a place), so they go
// at once (the room was reserved); returns how many it moved (0: the loop below does the work). A call:
// frontend_fill's own control flow stays as its PGO profile knows it.
[[gnu::always_inline]] inline uint32_t replay_fast(Ring<uint32_t>& f, const uint32_t* buf, uint32_t& idx, uint32_t& left,
                                                   uint32_t room) {
    const uint32_t n = std::min(left, room);
    uint32_t nops = 0;
    for (uint32_t i = 0; i < n; i++) nops |= uint32_t(is_nop(buf[idx + i]));
    if (nops || n == 0) return 0;
    f.push_n(buf + idx, n);
    idx += n, left -= n;
    return n;
}
enum MopStep { MOP_STEP_END, MOP_STEP_EMIT, MOP_STEP_SKIP };

MopStep mop_step_inst(const MopState& m, uint32_t iter, uint32_t step, uint32_t* p_inst) {
    const uint32_t* cfg = m.cfg;
    if (!bits<23, 23>(m.inst)) {
        uint32_t flags = cfg[1];
        if ((m.zmask >> iter) & 1) {
            static const uint8_t seq[2] = {7, 8};
            if (step >= 1 + (flags & 1)) return MOP_STEP_END;
            *p_inst = cfg[seq[step]];
        } else {
            uint32_t n = 1 + ((flags & 2) ? 3 : 0) + (flags & 1);
            if (step >= n) return MOP_STEP_END;
            *p_inst = (step == 0) ? cfg[3] : ((flags & 2) && (step <= 3)) ? cfg[3 + step] : cfg[2];
        }
        return MOP_STEP_EMIT;
    }
    uint32_t outer_loop_len = cfg[0];
    uint32_t start_op = cfg[2], end_op0 = cfg[3], end_op1 = cfg[4], loop_op = cfg[5], loop_op1 = cfg[6];
    uint32_t inner_loop_len = cfg[1];
    uint32_t loop_op_flip = 0;
    if (!is_nop(loop_op1)) {
        loop_op_flip = loop_op ^ loop_op1;
        inner_loop_len *= 2;
    }
    if (step == 0) {
        *p_inst = start_op;
        return is_nop(start_op) ? MOP_STEP_SKIP : MOP_STEP_EMIT;
    } else if (step <= inner_loop_len) {
        uint32_t j = step - 1;
        if (j + 1 < inner_loop_len) *p_inst = loop_op ^ ((j & 1) ? loop_op_flip : 0);
        else if (iter + 1 < outer_loop_len) *p_inst = cfg[8];
        else *p_inst = cfg[7];
    } else if (step == inner_loop_len + 1) {
        *p_inst = end_op0;
        return is_nop(end_op0) ? MOP_STEP_SKIP : MOP_STEP_EMIT;
    } else if (step == inner_loop_len + 2) {
        *p_inst = end_op1;
        return (is_nop(end_op0) || is_nop(end_op1)) ? MOP_STEP_SKIP : MOP_STEP_EMIT;
    } else {
        return MOP_STEP_END;
    }
    return MOP_STEP_EMIT;
}
}  // namespace

void TensixFront::push_fifo(uint32_t t, uint32_t inst) {
    if (is_nop(inst)) return;  // NOPs are eaten here, as in ttsim
    th_[t].fifo.push_back(inst);
    if (!th_[t].raw.empty() && th_[t].raw.back().first == th_[t].cur_raw) th_[t].raw.back().second++;
    else th_[t].raw.push_back({th_[t].cur_raw, 1, th_[t].fifo_in, th_[t].cur_at, th_[t].cur_who});
    th_[t].fifo_in++;
    th_[t].pushed++;
    ORRERY_CHECK(th_[t].fifo.size() < kTtFifoSize, "Tensix thread %u: instruction FIFO overflow", t);
}

void TensixFront::replay_expander(uint32_t t, uint32_t inst) {
    if (th_[t].replay_left) {
        ORRERY_CHECK((inst >> 24) != OP_REPLAY, "nested REPLAY loaded inside a REPLAY buffer: inst=0x%x", inst);
        th_[t].replay_buf[th_[t].replay_index++] = inst;
        th_[t].replay_left--;
        if (th_[t].replay_exec_while_loading) push_fifo(t, inst);
    } else if ((inst >> 24) == OP_REPLAY) {
        ORRERY_CHECK(!(inst & 0xF83C0Cu), "REPLAY inst=0x%x sets unused bits", inst);
        uint32_t load_mode = bits<0, 0>(inst), exec_while_loading = bits<1, 1>(inst);
        ORRERY_CHECK(load_mode || !exec_while_loading, "REPLAY execute_while_loading without load_mode");
        uint32_t len = bits<13, 4>(inst), start_idx = bits<23, 14>(inst);
        ORRERY_CHECK(len || !load_mode || exec_while_loading, "REPLAY len=0 recording without exec");
        ORRERY_CHECK(len, "REPLAY len=0 (64 entries) not modelled");
        ORRERY_CHECK(start_idx + len <= kReplayEntries, "REPLAY start_idx=%u len=%u wraps", start_idx, len);
        if (load_mode) {
            th_[t].replay_index = start_idx;
            th_[t].replay_left = len;
            th_[t].replay_exec_while_loading = exec_while_loading;
        } else {
            th_[t].replay_play_index = start_idx;
            th_[t].replay_play_left = len;
            th_[t].replay_play_raw = th_[t].cur_raw | kRawExpands;
            th_[t].replay_play_at = th_[t].cur_at;
            th_[t].replay_play_who = th_[t].cur_who;
        }
    } else {
        push_fifo(t, inst);
    }
}

void TensixFront::mop_ingest(uint32_t t, uint32_t inst) {
    uint32_t zlo = bits<15, 0>(inst), loop_count = bits<22, 16>(inst), mop_type = bits<23, 23>(inst);
    const uint32_t* cfg = th_[t].mop_cfg;
    if (!mop_type) {
        ORRERY_CHECK(loop_count <= 31, "MOP loop_count=%u", loop_count);
        ORRERY_CHECK(cfg[1] <= 3, "MOP flags=0x%x", cfg[1]);
    } else {
        ORRERY_CHECK(!zlo && !loop_count, "MOP type 1 with zlo/loop_count");
        ORRERY_CHECK((cfg[0] | cfg[1]) <= 0x3FF, "MOP outer=0x%x inner=0x%x", cfg[0], cfg[1]);
        ORRERY_CHECK(cfg[0] && (cfg[1] || !is_nop(cfg[2]) || !is_nop(cfg[3])), "MOP expands to nothing");
        ORRERY_CHECK(cfg[1], "MOP inner_loop_len=0 not modelled");
    }
    MopState& m = th_[t].mop;
    m.busy = true;
    m.inst = inst;
    m.zmask = zlo | (uint32_t(th_[t].mop_zmask_hi16) << 16);
    std::copy(cfg, cfg + 9, m.cfg);
    m.iter = 0;
    m.step = 0;
    m.raw = th_[t].cur_raw;
    m.at = th_[t].cur_at;
    m.who = th_[t].cur_who;
}

bool TensixFront::mop_next(uint32_t t, uint32_t* p_inst) {
    MopState& m = th_[t].mop;
    uint32_t iters = bits<23, 23>(m.inst) ? m.cfg[0] : bits<22, 16>(m.inst) + 1;
    while (m.iter < iters) {
        MopStep s = mop_step_inst(m, m.iter, m.step, p_inst);
        if (s == MOP_STEP_END) {
            m.iter++;
            m.step = 0;
            continue;
        }
        m.step++;
        if (s == MOP_STEP_EMIT) return true;
    }
    m.busy = false;
    return false;
}

void TensixFront::frontend_step(uint32_t t) {
    const bool was = expanding(t), mop_was = th_[t].mop.busy;
    frontend_fill(t);
    if (mop_was && !th_[t].mop.busy) th_[t].mop_idle_at = now;
    if (was && !expanding(t)) th_[t].exp_idle_at = now;
}

void TensixFront::frontend_fill(uint32_t t) {
    while (th_[t].fifo.size() < kTtFifoSize - 1) {
        if (th_[t].replay_play_left) {
            // the playback's words one by one into the FIFO (push_fifo each: NOPs eaten), as far as there is room, in
            // one go: every one of them belongs to the same push (one raw run)
            th_[t].cur_raw = th_[t].replay_play_raw;
            th_[t].cur_at = th_[t].replay_play_at;
            th_[t].cur_who = th_[t].replay_play_who;
            Ring<uint32_t>& f = th_[t].fifo;
            f.reserve_more(th_[t].replay_play_left);
            uint32_t k = 0, idx = th_[t].replay_play_index, left = th_[t].replay_play_left;
            const uint32_t room = uint32_t(kTtFifoSize - 1 - f.size());
            k = replay_fast(f, th_[t].replay_buf, idx, left, room);
            while (left && k < room) {
                const uint32_t inst = th_[t].replay_buf[idx++];
                left--;
                if (is_nop(inst)) continue;
                f.push_back(inst);
                k++;
            }
            th_[t].replay_play_index = idx;
            th_[t].replay_play_left = left;
            if (k) {
                if (!th_[t].raw.empty() && th_[t].raw.back().first == th_[t].cur_raw) th_[t].raw.back().second += k;
                else th_[t].raw.push_back({th_[t].cur_raw, k, th_[t].fifo_in, th_[t].cur_at, th_[t].cur_who});
                th_[t].fifo_in += k;
                th_[t].pushed += k;
            }
            continue;
        }
        uint32_t inst;
        if (!th_[t].mop.busy || !mop_next(t, &inst)) break;
        th_[t].cur_raw = th_[t].mop.raw;  // a REPLAY the MOP emits plays back as part of it
        th_[t].cur_at = th_[t].mop.at;
        th_[t].cur_who = th_[t].mop.who;
        replay_expander(t, inst);
    }
}

size_t TensixFront::buffered(uint32_t t) const {
    // The pushes that start at or past gate_fifo wait in the MOP buffer, except a MOP or REPLAY starting right at the
    // boundary, which is in the expander. The early-issued instructions still waiting at `now` come first (the ahead
    // times rise, so those are a suffix). Counted as all the waiting pushes less those starting before the gate: only
    // the first gate_fifo instructions are walked. Consecutive runs belong to different pushes (a push number rises),
    // except across the ahead / FIFO boundary (one push split by an early issue).
    size_t skip = size_t(std::upper_bound(th_[t].ahead.begin(), th_[t].ahead.end(), now) - th_[t].ahead.begin());
    const auto& ar = th_[t].ahead_raw;
    const auto& rw = th_[t].raw;
    size_t i = 0;
    while (i < ar.size() && skip >= ar[i].second) skip -= ar[i++].second;
    size_t runs = (ar.size() - i) + rw.size();
    if (i < ar.size() && !rw.empty() && ar.back().first == rw.front().first) runs--;
    size_t pos = 0, before = 0;
    uint32_t last = ~0u;
    bool expands_at_gate = false;
    auto visit = [&](uint32_t r, uint32_t n) {  // false once past the gate
        if (r != last) {
            if (pos >= gate_fifo) {
                expands_at_gate = pos == gate_fifo && (r & kRawExpands);
                return false;
            }
            before++;
            last = r;
        }
        pos += n;
        return true;
    };
    bool going = true;
    for (size_t k = i; going && k < ar.size(); k++) going = visit(ar[k].first, uint32_t(ar[k].second - (k == i ? skip : 0)));
    for (size_t k = 0; going && k < rw.size(); k++) going = visit(rw[k].first, rw[k].second);
    size_t buf = runs - before;
    if (expands_at_gate) buf--;
    return buf;
}

void TensixFront::pop(uint32_t t, uint64_t issued) {
    const uint32_t r = th_[t].raw.front().first;
    ORRERY_CHECK(th_[t].ahead.empty() || issued >= th_[t].ahead.back(), "Tensix thread %u: issue times out of order", t);
    th_[t].ahead.push_back(issued);
    if (!th_[t].ahead_raw.empty() && th_[t].ahead_raw.back().first == r) th_[t].ahead_raw.back().second++;
    else th_[t].ahead_raw.push_back({r, 1, th_[t].ahead_in});
    th_[t].ahead_in++;
    th_[t].fifo.pop_front();
    if (--th_[t].raw.front().second == 0) th_[t].raw.pop_front();
}

int64_t TensixFront::push_threshold(uint32_t t) const {
    // the mop_buffer-th push from the back: in raw (its runs from the back, all pushes but a first one continuing the
    // last early-issued run), else in ahead_raw; a list's first run starts at the list's front
    const uint32_t m = th_[t].mop_buffer;
    const auto& ar = th_[t].ahead_raw;
    const auto& rw = th_[t].raw;
    const size_t na = ar.size(), nr = rw.size();
    if (m == 0) return INT64_MIN;
    const size_t from_raw = nr - (na && nr && ar.back().first == rw.front().first ? 1 : 0);
    if (m <= from_raw) {
        const size_t k = nr - m;
        const PushRun& u = rw[k];
        const int64_t pos = int64_t(th_[t].ahead.size()) +
                            (k ? int64_t(uint32_t(u.start - (th_[t].fifo_in - uint32_t(th_[t].fifo.size())))) : 0);
        return (u.first & kRawExpands) ? pos : pos + 1;
    }
    const size_t m2 = m - from_raw;
    if (m2 > na) return INT64_MIN;
    const size_t k = na - m2;
    const PushRun& u = ar[k];
    const int64_t pos = k ? int64_t(uint32_t(u.start - (th_[t].ahead_in - uint32_t(th_[t].ahead.size())))) : 0;
    return (u.first & kRawExpands) ? pos : pos + 1;
}

void TensixFront::push_starts(uint32_t t, std::vector<std::pair<uint32_t, bool>>& starts) const {
    starts.clear();
    uint32_t pos = 0, last = ~0u;
    auto visit = [&](uint32_t r, uint32_t n) {
        if (r != last) starts.push_back({pos, (r & kRawExpands) != 0}), last = r;
        pos += n;
    };
    for (const PushRun& u : th_[t].ahead_raw) visit(u.first, u.second);
    for (const PushRun& u : th_[t].raw) visit(u.first, u.second);
}

size_t TensixFront::buffered_after(const std::vector<std::pair<uint32_t, bool>>& starts, size_t d, uint32_t gate_fifo) {
    // the pushes starting at gate_fifo or later once d instructions have left the front (the push holding the new
    // front starts at 0: below the gate), less one if the push right at the gate is in the expander (as buffered())
    const uint32_t g = uint32_t(gate_fifo + d);
    auto it = std::lower_bound(starts.begin(), starts.end(), std::pair<uint32_t, bool>{g, false},
                               [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t buf = size_t(starts.end() - it);
    if (it != starts.end() && it->first == g && it->second) buf--;
    return buf;
}

bool TensixFront::can_push(uint32_t t, bool bypass_mop) const {
    if (expanding_now(t)) return false;
    if (bypass_mop) return occupancy(t) < 10;  // BRISC's path: 8-entry request FIFO + 2-entry buffer
    // (fewer runs of pushes waiting than the MOP buffer holds: no need to walk them)
    if (th_[t].raw.size() + th_[t].ahead_raw.size() < th_[t].mop_buffer) return true;
    if (!gate_fifo) return buffered(t) < th_[t].mop_buffer;
    const int64_t thr = push_threshold(t);
    const bool fast = thr == INT64_MIN || ahead_issued(t, thr - int64_t(gate_fifo), now);
#ifdef ORRERY_XCHECK
    ORRERY_CHECK(fast == (buffered(t) < th_[t].mop_buffer), "push_threshold disagrees with buffered()");
#endif
    return fast;
}

uint32_t TensixFront::push_adds(uint32_t t, uint32_t inst, bool bypass_mop) const {
    const uint32_t op = inst >> 24;
    if (th_[t].replay_left) return 1;  // recorded (and maybe executed while loading)
    if (op == OP_REPLAY) return bits<0, 0>(inst) ? 0 : kReplayEntries;
    if (bypass_mop || op != OP_MOP) return op == OP_MOP_CFG ? 0 : 1;
    // a MOP: its instructions (an upper bound), each a REPLAY's playback if any of the ops it emits is one
    const uint32_t* cfg = th_[t].mop_cfg;
    uint64_t n;
    if (!bits<23, 23>(inst)) n = uint64_t(bits<22, 16>(inst) + 1) * 5;
    else n = uint64_t(cfg[0]) * (uint64_t(cfg[1]) * 2 + 3);
    for (int k = 2; k <= 8; k++)
        if ((cfg[k] >> 24) == OP_REPLAY) {
            n *= kReplayEntries;
            break;
        }
    return uint32_t(std::min<uint64_t>(n, kTtFifoSize));
}

void TensixFront::push(uint32_t t, uint32_t inst, bool bypass_mop) {
    uint32_t op = inst >> 24;
    th_[t].cur_raw = (++th_[t].raw_seq & ~kRawExpands) | ((op == OP_MOP || op == OP_REPLAY) ? kRawExpands : 0);
    th_[t].cur_at = now;
    th_[t].cur_who = pusher;
    if (bypass_mop) {
        replay_expander(t, inst);
        frontend_step(t);
        return;
    }
    switch (op) {
        case OP_MOP: mop_ingest(t, inst); break;
        case OP_MOP_CFG:
            ORRERY_CHECK(!(inst & 0xFF0000u), "MOP_CFG inst=0x%x", inst);
            th_[t].mop_zmask_hi16 = uint16_t(bits<15, 0>(inst));
            break;
        default: replay_expander(t, inst); break;
    }
    frontend_step(t);
}

}  // namespace orrery
