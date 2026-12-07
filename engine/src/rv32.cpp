// SPDX-License-Identifier: Apache-2.0
// orrery: RV32 instruction semantics of the BH baby RISC cores.
//
// Ported from ttsim (https://github.com/tenstorrent/ttsim, Apache-2.0, Copyright 2025-2026
// Tenstorrent USA, Inc.): src/riscv_impl.h (the XLEN == 32, TT_ARCH_VERSION == 1 paths),
// src/riscv_float.h, and sfpu_mad() from src/tensix.cpp. Changes: one switch instead of a
// generated table; memory and Tensix accesses go through the Bus so a scheduler can hold a
// core (Acc::Yield) as well as the hardware (Acc::Stall); the RV64, WH, vector and
// compressed paths are left out.
#include "rv32.h"

#include <algorithm>
#include <bit>
#include <cstdarg>
#include <cstring>

#include "chip.h"  // ReadTrack (a fetch from the memo logs its read)
#include "orrery.h"

namespace orrery {

void fail(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    throw Error(buf);
}

const char* cls_name(Cls c) {
    static const char* names[] = {"alu", "mul", "div", "branch", "branch_taken", "jump", "load_local",
                                  "store_local", "load", "store", "load_mmio", "store_mmio", "amo", "csr",
                                  "fence", "pause", "fp", "tti"};
    static_assert(std::size(names) == size_t(Cls::Count));
    return names[size_t(c)];
}

namespace {

constexpr uint32_t CSR_CFG0 = 0x7C0;

inline int32_t imm_i(uint32_t inst) { return int32_t(inst) >> 20; }
inline int32_t imm_u(uint32_t inst) { return int32_t(inst & 0xFFFFF000u); }
inline int32_t imm_s(uint32_t inst) { return int32_t((inst & 0xFE000000u) | ((inst & 0xF80u) << 13)) >> 20; }
inline int32_t imm_b(uint32_t inst) {
    uint32_t imm = 0;
    imm |= ((inst >> 8) & 15) << 1;
    imm |= ((inst >> 25) & 0x3F) << 5;
    imm |= ((inst >> 7) & 1) << 11;
    imm |= ((inst >> 31) & 1) << 12;
    return int32_t(imm << 19) >> 19;
}
inline int32_t imm_j(uint32_t inst) {
    uint32_t imm = 0;
    imm |= ((inst >> 21) & 0x3FF) << 1;
    imm |= ((inst >> 20) & 1) << 11;
    imm |= inst & 0x000FF000u;
    imm |= ((inst >> 31) & 1) << 20;
    return int32_t(imm << 11) >> 11;
}

inline uint32_t mulh(uint32_t a, uint32_t b) { return uint32_t((int64_t(int32_t(a)) * int64_t(int32_t(b))) >> 32); }
inline uint32_t mulhsu(uint32_t a, uint32_t b) { return uint32_t((int64_t(int32_t(a)) * int64_t(uint64_t(b))) >> 32); }
inline uint32_t mulhu(uint32_t a, uint32_t b) { return uint32_t((uint64_t(a) * uint64_t(b)) >> 32); }
inline uint32_t divs(uint32_t a, uint32_t b) {
    if (a == 0x80000000u && b == 0xFFFFFFFFu) return 0x80000000u;
    return b ? uint32_t(int32_t(a) / int32_t(b)) : 0xFFFFFFFFu;
}
inline uint32_t rems(uint32_t a, uint32_t b) {
    if (a == 0x80000000u && b == 0xFFFFFFFFu) return 0;
    return b ? uint32_t(int32_t(a) % int32_t(b)) : a;
}
inline uint32_t orc_b(uint32_t x) {
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    return (x & 0x01010101u) * 0xFF;
}
inline uint32_t brev8(uint32_t x) {
    x = ((x & 0x55555555u) << 1) | ((x & 0xAAAAAAAAu) >> 1);
    x = ((x & 0x33333333u) << 2) | ((x & 0xCCCCCCCCu) >> 2);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x & 0xF0F0F0F0u) >> 4);
    return x;
}

// riscv_float.h
inline bool fp32_is_nan(uint32_t x) { return (x & 0x7FFFFFFFu) > 0x7F800000u; }
inline uint32_t fp32_classify(uint32_t x) {
    bool sign = x >> 31;
    uint32_t exp = (x >> 23) & 255, man = x & 0x7FFFFF;
    if (exp == 255) {
        if (!man) return sign ? (1u << 0) : (1u << 7);
        return (man & 0x400000) ? (1u << 9) : (1u << 8);
    } else if (exp == 0) {
        if (!man) return sign ? (1u << 3) : (1u << 4);
        return sign ? (1u << 2) : (1u << 5);
    }
    return sign ? (1u << 1) : (1u << 6);
}
inline uint32_t fp32_min_max(uint32_t a, uint32_t b, bool is_max) {
    if (fp32_is_nan(a)) return fp32_is_nan(b) ? 0x7FC00000u : b;
    if (fp32_is_nan(b)) return a;
    if (std::bit_cast<float>(a) == std::bit_cast<float>(b)) return is_max ? (a & b) : (a | b);
    return ((std::bit_cast<float>(a) < std::bit_cast<float>(b)) != is_max) ? a : b;
}
inline int64_t fp32_round_to_integer(uint32_t x) {
    return int64_t((double(std::bit_cast<float>(x)) + 0x1.8p52) - 0x1.8p52);
}
inline uint32_t fp32_to_i32(uint32_t x) {
    float f = std::bit_cast<float>(x);
    if (fp32_is_nan(x) || f >= 0x1p31f) return 0x7FFFFFFFu;
    return (f <= -0x1p31f) ? 0x80000000u : uint32_t(fp32_round_to_integer(x));
}
inline uint32_t fp32_to_u32(uint32_t x) {
    float f = std::bit_cast<float>(x);
    if (fp32_is_nan(x) || f >= 0x1p32f) return 0xFFFFFFFFu;
    return (x & 0x80000000u) ? 0 : uint32_t(fp32_round_to_integer(x));
}

inline void set_x(Hart& h, uint32_t r, uint32_t v) {
    if (r) [[likely]] h.x[r] = v;
}

constexpr uint32_t kL1Top = 0x01000000u;  // below: L1 (the core's own RAM and the registers are at 0xFF...)

inline bool is_local(const Hart& h, uint32_t addr, unsigned size) {
    return addr >= h.lmem_base && addr - h.lmem_base + size <= h.lmem_size;
}

// The access outcome as a step outcome; Done never gets here.
inline Step stop(Acc a) { return a == Acc::Stall ? Step::Stall : Step::Yield; }

// --- the pipeline timing (RvPipe, Timing::rv_lsu) ---
// The integer registers an instruction word reads and writes (0: none; x0 is never waited for).
inline void pipe_regs(uint32_t inst, uint32_t* rs1, uint32_t* rs2, uint32_t* rd) {
    *rs1 = *rs2 = *rd = 0;
    if ((inst & 3) != 3) return;  // a Tensix instruction
    const uint32_t r1 = bits<19, 15>(inst), r2 = bits<24, 20>(inst), d = bits<11, 7>(inst);
    switch (bits<6, 2>(inst)) {
        case 0x00: *rs1 = r1; *rd = d; break;             // loads
        case 0x08: *rs1 = r1; *rs2 = r2; break;           // stores
        case 0x04: *rs1 = r1; *rd = d; break;             // OP-IMM
        case 0x0C: *rs1 = r1; *rs2 = r2; *rd = d; break;  // OP (and M)
        case 0x0D: case 0x05: case 0x1B: *rd = d; break;  // LUI, AUIPC, JAL
        case 0x19: *rs1 = r1; *rd = d; break;             // JALR
        case 0x18: *rs1 = r1; *rs2 = r2; break;           // branches
        case 0x0B: *rs1 = r1; *rs2 = r2; *rd = d; break;  // AMO
        case 0x1C: *rs1 = bits<14, 14>(inst) ? 0 : r1; *rd = d; break;  // CSR (the I forms read no register)
        case 0x01: case 0x09: *rs1 = r1; break;           // FP loads / stores (the integer base)
        default: break;
    }
}

// Before an instruction enters EX1: its sources (and destination) ready, room in the retire-order queue.
[[gnu::noinline]] void pipe_issue_wait(Hart& h, uint32_t inst);
// (Timing::rv_load_retire_use) an instruction issuing at t reads rs1 / rs2: a load still holding its entry for one of
// them (its own completion past t) completes at t, and the retire times from it on follow (in order)
[[gnu::noinline]] void pipe_ret_use(RvPipe& p, uint32_t rs1, uint32_t rs2, uint64_t t) {
    uint32_t first = ~0u;
    for (uint32_t r : {rs1, rs2}) {
        const uint32_t s = r ? p.rslot[r] : 0;
        if (!s) continue;
        p.rslot[r] = 0;
        const uint32_t k = s - 1;
        if (p.n - k > 16 || p.own[k % 16] <= t) continue;
        p.own[k % 16] = t;
        first = std::min(first, k);
    }
    if (first == ~0u) return;
    uint64_t prev = first && p.n - (first - 1) <= 16 ? p.ret[(first - 1) % 16] : 0;
    for (uint32_t j = first; j < p.n; j++) prev = p.ret[j % 16] = std::max(p.own[j % 16], prev);
    p.last_ret = prev;
}
// (the test in a call of its own: pipe_issue_wait's control flow as its PGO profile has it)
[[gnu::always_inline]] inline void pipe_ret_use_if(RvPipe& p, uint32_t rs1, uint32_t rs2, uint64_t t) {
    if (p.ret_slot) [[unlikely]] pipe_ret_use(p, rs1, rs2, t);
}
[[gnu::always_inline]] inline void pipe_issue(Hart& h, uint32_t inst) {
    RvPipe& p = *h.pipe;
    const uint64_t t = *h.tp;
    if (t >= p.hz) [[likely]] {  // (nothing recorded can hold it: RvPipe::hz)
        p.issue_t = t;
        return;
    }
    pipe_issue_wait(h, inst);
}
void pipe_issue_wait(Hart& h, uint32_t inst) {
    RvPipe& p = *h.pipe;
    uint64_t t = *h.tp;
    uint32_t rs1, rs2, rd;
    pipe_regs(inst, &rs1, &rs2, &rd);
    t = std::max(t, std::max(p.ready[rs1], p.ready[rs2]));
    t = std::max(t, p.ready[rd]);
    pipe_ret_use_if(p, rs1, rs2, t);
    if (p.n >= p.rq && !(p.rq_bypass && bits<6, 2>(inst) <= 0x01)) t = std::max(t, p.ret[(p.n - p.rq) % 16]);
    if (p.ahead && bits<6, 2>(inst) > 0x01) [[unlikely]] {  // (rv_load_ahead: not a load; LOAD 0x00, LOAD-FP 0x01)
        if (p.miss_n - p.ahead_k > 16) p.ahead_k = p.miss_n - 16;
        while (p.ahead_k < p.miss_n && p.n - p.miss_pos[p.ahead_k % 16] >= p.ahead)
            t = std::max(t, p.miss_done[p.ahead_k % 16]), p.ahead_k++;
    }
    *h.tp = t;
    p.issue_t = t;
}
// pipe_issue_wait with the word's registers given (DecOp::pr1 / pr2 / prd, pipe_regs' at decode): a block's instruction
// (exec_block, exec) needs no decode of the word here, where pipe_regs' switch on the opcode (an indirect branch a word)
// was most of the slow path's time; the same steps in the same order (speed only)
[[gnu::noinline]] void pipe_issue_wait_r(Hart& h, uint32_t inst, uint32_t rs1, uint32_t rs2, uint32_t rd) {
    RvPipe& p = *h.pipe;
    uint64_t t = *h.tp;
    t = std::max(t, std::max(p.ready[rs1], p.ready[rs2]));
    t = std::max(t, p.ready[rd]);
    pipe_ret_use_if(p, rs1, rs2, t);
    if (p.n >= p.rq && !(p.rq_bypass && bits<6, 2>(inst) <= 0x01)) t = std::max(t, p.ret[(p.n - p.rq) % 16]);
    if (p.ahead && bits<6, 2>(inst) > 0x01) [[unlikely]] {  // (rv_load_ahead: not a load; LOAD 0x00, LOAD-FP 0x01)
        if (p.miss_n - p.ahead_k > 16) p.ahead_k = p.miss_n - 16;
        while (p.ahead_k < p.miss_n && p.n - p.miss_pos[p.ahead_k % 16] >= p.ahead)
            t = std::max(t, p.miss_done[p.ahead_k % 16]), p.ahead_k++;
    }
    *h.tp = t;
    p.issue_t = t;
}
// pipe_issue for a memo entry (its registers from DecOp)
[[gnu::always_inline]] inline void pipe_issue_op(Hart& h, const DecOp& op) {
    RvPipe& p = *h.pipe;
    const uint64_t t = *h.tp;
    if (t >= p.hz) [[likely]] {  // (nothing recorded can hold it: RvPipe::hz)
        p.issue_t = t;
        return;
    }
    // (most words that come here are held by none of what pipe_issue_wait_r looks at: their registers ready, the retire
    // queue's entry rq back retired; then the same, with no call)
    uint64_t m = std::max(std::max(p.ready[op.pr1], p.ready[op.pr2]), p.ready[op.prd]);
    if (p.n >= p.rq) m = std::max(m, p.ret[(p.n - p.rq) % 16]);
    if (t >= m && !(p.ret_slot | p.ahead)) {
        p.issue_t = t;
        return;
    }
    pipe_issue_wait_r(h, op.inst, op.pr1, op.pr2, op.prd);
}

// A store or a flush: the L0 lines it touches dropped (all, with all).
inline void l0_drop(RvPipe& p, uint32_t addr, bool all) {
    if (!p.l0_lines) return;
    const uint32_t tag = addr / p.l0_line_bytes + 1;
    for (uint32_t i = 0; i < p.l0_lines; i++)
        if (all || p.l0_tag[i] == tag) p.l0_tag[i] = 0;
}

// The store queue's open group closes at t: it drains after the group before it.
[[gnu::noinline]] uint64_t sq_port(RvPipe& p, uint64_t t);
inline void sq_close(RvPipe& p, uint64_t t) {
    if (p.open_region == ~0u) return;
    p.last_end = (p.l1p ? sq_port(p, std::max(t, p.last_end)) : std::max(t, p.last_end)) + p.grp;
    p.g_region[p.gn % 16] = p.open_region;
    p.g_mask[p.gn % 16] = uint8_t(p.open_mask);
    p.g_end[p.gn % 16] = p.last_end;
    p.g_close[p.gn % 16] = t;
    p.g_to_closed[p.gn % 16] = 0;
    p.gn++;
    p.open_region = ~0u;
}

// (Timing::rv_l1_port) the open group's write: its drain starts when the tile's L1 port is free from t on (its hold
// lp_st cycles, lp_st + lp_rmw for a group with a word not stored: read, merge, write)
uint64_t sq_port(RvPipe& p, uint64_t t) {
    const bool part = p.open_mask != 0xFu;
    const uint64_t at = p.l1p->take(t, p.lp_st + (part ? p.lp_rmw : 0));
    if (part && p.lp_rmw_ld) p.l1p->ld_block = std::max(p.l1p->ld_block, at + p.lp_rmw_ld);  // (rv_l1_port_rmw_load)
    return at;
}

// (Timing::rv_l1_port) a load missing L0 at t: the first time from t the port is free (lp_ld cycles), lp_wait more if
// it was taken at t
[[gnu::noinline]] uint64_t ld_port(RvPipe& p, uint32_t addr, uint64_t t) {
    if (p.l0_lines) {  // (a hit in L0 does not use the port)
        const uint32_t tag = addr / p.l0_line_bytes + 1;
        for (uint32_t i = 0; i < p.l0_lines; i++)
            if (p.l0_tag[i] == tag) return t;
    }
    const uint64_t t0 = std::max(t, p.l1p->ld_block);
    const uint64_t a = p.l1p->take(t0, p.lp_ld);
    return a > t0 ? a + p.lp_wait : t0;
}

// The open group's timeout (Timing::rv_store_group_timeout): an open group not closed by g_to cycles after its last
// store (g_to_open: its first) closes then, before an access at t later than that.
inline void sq_timeout(RvPipe& p, uint64_t t) {
    if (!p.g_to || p.open_region == ~0u || ((p.g_to_open & 4) && p.open_cnt < 2)) return;
    const uint64_t dl = ((p.g_to_open & 1) ? p.open_t : p.open_last) + p.g_to;
    if (dl < t) sq_close(p, dl), p.g_to_closed[(p.gn - 1) % 16] = 1;
}

// An L1 store at the core's time: joins the open group or opens one (waiting for room). (Tried again after a yield
// or a stall, it joins the group it opened: the same time.)
inline void pipe_store(Hart& h, uint32_t addr) {
    RvPipe& p = *h.pipe;
    l0_drop(p, addr, false);
    const uint32_t region = addr >> 4;
    const uint32_t word = 1u << ((addr >> 2) & 3);
    const uint32_t gap = addr > p.last_addr ? addr - p.last_addr : p.last_addr - addr;
    p.last_addr = addr;
    uint64_t t = *h.tp;
    // (tried again after a yield or a stall: the queue already holds it, in the group it joined or opened, at the time
    // of its first try; joining again would count it twice in the group (open_cnt: rv_store_timeout_mode 4) and move the
    // group's last store (open_last) to the retry's time, so the queue would depend on how often a store was tried)
    if (p.n == p.st_n) return;
    sq_timeout(p, t);
    p.st_n = p.n;
    if (region == p.open_region && gap <= 4) {
        p.open_mask |= word;
        p.open_last = t;
        p.open_cnt++;
        return;
    }
    sq_close(p, t);
    // the new open group and the closed ones not yet drained: at most sq (the closed group sq back has drained)
    if (p.gn >= p.sq) t = std::max(t, p.g_end[(p.gn - p.sq) % 16]);
    *h.tp = t;
    p.issue_t = std::max(p.issue_t, t);
    p.open_region = region;
    p.open_mask = word;
    p.open_t = p.open_last = t;
    p.open_cnt = 1;
}

inline void pipe_load_commit(Hart& h, uint32_t addr);

// (rv_store_drain_load 2) a load at t waits for the closed group draining at t (the groups drain in turn: the one whose
// drain [end - grp, end) holds t, past its first cycle), to that drain's end
inline uint64_t sq_drain_any(const RvPipe& p, uint64_t t) {
    for (uint32_t k = 1; k <= p.sq && k <= p.gn && k <= 16; k++) {
        const uint64_t end = p.g_end[(p.gn - k) % 16];
        if (end <= t) break;  // (and every group before it: drained)
        if (end - p.grp + 1 < t) return end;
    }
    return t;
}

// An L1 load at the core's time: if its region is still in the store queue, the queue drains first. With late
// (rv_load_commit), its miss (the loads in flight, the L0 line) is recorded at pipe_load_commit, once the load is
// done: tried again after a yield or a stall, a load waits as it did the first time (the queue drained then; one miss
// in flight, not one a try), so the result does not depend on how often it was tried (a system's windows, the events
// pending).
inline void pipe_load(Hart& h, uint32_t addr) {
    RvPipe& p = *h.pipe;
    const uint32_t region = addr >> 4;
    const uint32_t word = p.sq_word ? 1u << ((addr >> 2) & 3) : 0xFu;
    uint64_t t = *h.tp;
    // (tried again after a yield or a stall: the store queue's answer of its first try. Asked again at a later time, a
    // timeout (rv_store_group_timeout) or a drain (rv_store_drain_load) could hold it where its first try was not held,
    // and the result would depend on how often and when the load was tried: the threads, the tile groups)
    if (p.n == p.ld_n) {
        t = std::max(t, p.ld_t);
        goto queued;
    }
    {
    sq_timeout(p, t);
    bool hit = region == p.open_region && (p.open_mask & word);
    for (uint32_t k = 1; !hit && k <= p.sq && k <= p.gn && k <= 16; k++) {
        const uint32_t g = (p.gn - k) % 16;
        hit = p.g_region[g] == region && (p.g_mask[g] & word) && p.g_end[g] > t;
    }
    if (hit) {
        sq_close(p, t);
        t = std::max(t, p.last_end) + p.st_ld;
    } else if (p.sq_drain_ld == 2) {
        t = sq_drain_any(p, t);
    } else if (p.sq_drain_ld) {
        // (rv_store_drain_load: the group the last store closed, draining from that store on (no backlog in the queue),
        // holds a load that comes after the drain's first cycle and before its end + st_ld, whatever word it reads;
        // a drain queued behind others does not: device benches storing a new region a unit, or copying 64 bytes
        // over 4 regions)
        if (p.gn) {
            const uint32_t g = (p.gn - 1) % 16;
            const uint64_t end = p.g_end[g], start = end - p.grp;
            // (rv_store_timeout_mode 2: a drain the timeout began holds a load only once a store to the same region
            // has come since it began: a device bench with a store to a new group every unit, a load in that drain,
            // not held)
            const bool to_ok = !(p.g_to_open & 2) || !p.g_to_closed[g] ||
                               (p.open_region == p.g_region[g] && p.open_t >= p.g_close[g]);
            if (start == p.g_close[g] && start + 1 < t && t < end + p.st_ld && to_ok) t = end + p.st_ld;
        }
    }
    if (p.l1p) t = ld_port(p, addr, t);
    p.ld_n = p.n, p.ld_t = t;
    }
queued:
    p.cur_lat = p.lat_l1;
    p.pend_miss = false;
    if (p.l0_lines) {  // the L0 data cache
        const uint32_t tag = addr / p.l0_line_bytes + 1;
        for (uint32_t i = 0; i < p.l0_lines; i++)
            if (p.l0_tag[i] == tag) {
                p.cur_lat = uint32_t(std::max<uint64_t>(p.l0_hit, p.l0_ready[i] > t ? p.l0_ready[i] - t : 0));
                *h.tp = t;
                p.issue_t = t;
                return;
            }
    }
    if (p.inflight && p.miss_n >= p.inflight) t = std::max(t, p.miss_done[(p.miss_n - p.inflight) % 16]);
    *h.tp = t;
    p.issue_t = t;
    p.pend_t = t;
    p.pend_miss = true;
    if (!p.late) pipe_load_commit(h, addr);  // (at each try: the rule before rv_load_commit)
}

inline void pipe_load_commit(Hart& h, uint32_t addr) {
    RvPipe& p = *h.pipe;
    if (!p.pend_miss) return;
    p.pend_miss = false;
    const uint64_t t = p.pend_t;
    p.miss_pos[p.miss_n % 16] = p.n;
    p.miss_done[p.miss_n++ % 16] = t + p.lat_l1;
    if (p.l0_lines) {
        const uint32_t i = p.l0_next++ % p.l0_lines;
        p.l0_tag[i] = addr / p.l0_line_bytes + 1;
        p.l0_ready[i] = t + p.lat_l1;
    }
}

}  // namespace

// (rv_load_retire) an L1 load missing L0 retires lat_ret cycles from its issue, its value ready sooner; with
// rv_load_retire_use its groups and holds: c, the completion so far, as it then stands (*rd 0: its slot kept)
[[gnu::noinline]] static uint64_t pipe_load_hold(Hart& h, RvPipe& p, uint64_t c, uint32_t* rdp) {
    uint32_t rd = *rdp;
    // (ret_use 2 / 3 / 5: a load right after a held one takes its group's hold)
    const bool next = p.ret_use != 4 && p.ret_use >= 2 && p.n == p.ld_last_n + 1;
    bool ride = false;  // (ret_use 4 / 5: another word of a 16-byte region a held load still holds)
    if (!next && p.ret_use >= 4) {  // (with next the region does not matter: the loop only reads, speed only)
        const uint32_t a = h.mem_addr;
        for (uint32_t k = 0; k < 4 && !ride; k++)
            ride = p.hl_addr[k] && (p.hl_addr[k] - 1) >> 4 == a >> 4 && p.hl_addr[k] - 1 != a && p.hl_end[k] > p.issue_t;
    }
    if (ride || next) {
        if (p.ret_use == 2 && rd) p.rslot[rd] = p.grp_first + 1, rd = 0;
    } else {
        c = std::max(c, p.issue_t + p.lat_ret);
        p.grp_first = p.n;
        if (p.ret_use <= 2 && rd) p.rslot[rd] = p.n + 1, rd = 0;  // (rd 0: the slot kept below)
        if (p.ret_use >= 4) p.hl_addr[p.hl_n % 4] = h.mem_addr + 1, p.hl_end[p.hl_n++ % 4] = c;
    }
    p.ld_last_n = p.n;
    *rdp = rd;
    return c;
}
// (rv_load_retire_use) the instruction's own completion, and its destination's slot let go
[[gnu::always_inline]] static inline void pipe_ret_own_if(RvPipe& p, uint32_t rd, uint64_t c) {
    if (p.ret_slot) [[unlikely]] {  // (RvPipe::ret_slot: with ret_use 3 / 4 / 5 nothing reads own[], no slot is set)
        if (rd) p.rslot[rd] = 0;
        p.own[p.n % 16] = c;
    }
}
void rv32_pipe_done_any(Hart& h, uint64_t t_after) {
    RvPipe& p = *h.pipe;
    uint64_t c = t_after;
    switch (h.cls) {
        case Cls::Load: c = p.issue_t + p.cur_lat; break;
        case Cls::Amo: l0_drop(p, 0, true); break;
        case Cls::LoadLocal: c = p.issue_t + p.lat_local; break;
        case Cls::Mul: c = p.issue_t + p.lat_mul; break;
        case Cls::Fence: {  // waits for every pending result and the store queue; drops the L0
            l0_drop(p, 0, true);
            sq_close(p, t_after);
            c = std::max(t_after, std::max(p.last_ret, p.last_end));
            *h.tp = c;
            break;
        }
        default: break;
    }
    uint32_t rs1, rs2, rd;
    pipe_regs(h.inst, &rs1, &rs2, &rd);
    if (rd) p.ready[rd] = c;
    // (rv_load_retire: an L1 load missing L0 retires lat_ret cycles from its issue, its value ready sooner)
    // (the block and the end below in calls of their own: rv32_pipe_done_any's control flow as its PGO profile has
    // it)
    if (p.lat_ret && h.cls == Cls::Load && p.cur_lat == p.lat_l1) [[unlikely]] c = pipe_load_hold(h, p, c, &rd);
    pipe_ret_own_if(p, rd, c);
    c = std::max(c, p.last_ret);
    p.ret[p.n % 16] = c;
    p.last_ret = c;
    p.n++;
    p.hz = std::max(p.hz, c);  // (c: the largest value recorded, ready[rd] <= c)
}

namespace {

Step do_load(Hart& h, uint32_t inst, uint32_t pc) {
    uint32_t funct3 = bits<14, 12>(inst);
    uint32_t rd = bits<11, 7>(inst);
    uint32_t addr = h.x[bits<19, 15>(inst)] + uint32_t(imm_i(inst));
    unsigned size;
    bool sext;
    switch (funct3) {
        case 0: size = 1; sext = true; break;   // LB
        case 1: size = 2; sext = true; break;   // LH
        case 2: size = 4; sext = false; break;  // LW
        case 4: size = 1; sext = false; break;  // LBU
        case 5: size = 2; sext = false; break;  // LHU
        default: fail("pc=0x%x: load funct3=%u", pc, funct3);
    }
    ORRERY_CHECK(!(addr & (size - 1)), "pc=0x%x: unaligned load addr=0x%x size=%u", pc, addr, size);
    uint32_t v;
    h.mem_addr = addr;
    if (is_local(h, addr, size)) {
        uint8_t* p = h.lmem + (addr - h.lmem_base);
        v = size == 4 ? *(uint32_t*)p : size == 2 ? *(uint16_t*)p : *p;
        h.cls = Cls::LoadLocal;
    } else {
        if (h.pipe && addr < kL1Top) pipe_load(h, addr);
        bool mmio = false;
        Acc a = h.bus->load(h, addr, size, &v, &mmio);
        if (a != Acc::Done) return stop(a);
        if (h.pipe && addr < kL1Top) pipe_load_commit(h, addr);
        h.cls = mmio ? Cls::LoadMmio : Cls::Load;
    }
    if (sext) v = size == 1 ? uint32_t(int32_t(int8_t(v))) : uint32_t(int32_t(int16_t(v)));
    h.mem_value = v;
    set_x(h, rd, v);
    return Step::Ok;
}

template <bool Pipe>
Step store_value(Hart& h, uint32_t pc, uint32_t addr, unsigned size, uint32_t v) {
    ORRERY_CHECK(!(addr & (size - 1)), "pc=0x%x: unaligned store addr=0x%x size=%u", pc, addr, size);
    h.mem_addr = addr;
    h.mem_value = v;
    if constexpr (Pipe) {
        if (addr < kL1Top) pipe_store(h, addr);
    }
    if (is_local(h, addr, size)) {
        uint8_t* p = h.lmem + (addr - h.lmem_base);
        if (size == 4) *(uint32_t*)p = v;
        else if (size == 2) *(uint16_t*)p = uint16_t(v);
        else *p = uint8_t(v);
        h.cls = Cls::StoreLocal;
        return Step::Ok;
    }
    bool mmio = false;
    Acc a = h.bus->store(h, addr, size, v, &mmio);
    if (a != Acc::Done) return stop(a);
    h.cls = mmio ? Cls::StoreMmio : Cls::Store;
    return Step::Ok;
}

Step do_store_value(Hart& h, uint32_t pc, uint32_t addr, unsigned size, uint32_t v) {
    return h.pipe ? store_value<true>(h, pc, addr, size, v) : store_value<false>(h, pc, addr, size, v);
}

Step do_store(Hart& h, uint32_t inst, uint32_t pc) {
    uint32_t funct3 = bits<14, 12>(inst);
    uint32_t addr = h.x[bits<19, 15>(inst)] + uint32_t(imm_s(inst));
    uint32_t v = h.x[bits<24, 20>(inst)];
    unsigned size;
    switch (funct3) {
        case 0: size = 1; break;
        case 1: size = 2; break;
        case 2: size = 4; break;
        default: fail("pc=0x%x: store funct3=%u", pc, funct3);
    }
    return do_store_value(h, pc, addr, size, size == 4 ? v : size == 2 ? (v & 0xFFFF) : (v & 0xFF));
}

uint32_t alu_reg(uint32_t inst, uint32_t a, uint32_t b, uint32_t pc, Cls* cls) {
    uint32_t funct3 = bits<14, 12>(inst);
    uint32_t funct7 = inst >> 25;
    *cls = Cls::Alu;
    switch ((funct7 << 3) | funct3) {
        case (0 << 3) | 0: return a + b;
        case (32 << 3) | 0: return a - b;
        case (0 << 3) | 1: return a << (b & 31);
        case (0 << 3) | 2: return int32_t(a) < int32_t(b);
        case (0 << 3) | 3: return a < b;
        case (0 << 3) | 4: return a ^ b;
        case (0 << 3) | 5: return a >> (b & 31);
        case (32 << 3) | 5: return uint32_t(int32_t(a) >> (b & 31));
        case (0 << 3) | 6: return a | b;
        case (0 << 3) | 7: return a & b;
        case (1 << 3) | 0: *cls = Cls::Mul; return a * b;
        case (1 << 3) | 1: *cls = Cls::Mul; return mulh(a, b);
        case (1 << 3) | 2: *cls = Cls::Mul; return mulhsu(a, b);
        case (1 << 3) | 3: *cls = Cls::Mul; return mulhu(a, b);
        case (1 << 3) | 4: *cls = Cls::Div; return divs(a, b);
        case (1 << 3) | 5: *cls = Cls::Div; return b ? a / b : 0xFFFFFFFFu;
        case (1 << 3) | 6: *cls = Cls::Div; return rems(a, b);
        case (1 << 3) | 7: *cls = Cls::Div; return b ? a % b : a;
        // Zba / Zbb
        case (5 << 3) | 4: return uint32_t(std::min(int32_t(a), int32_t(b)));
        case (5 << 3) | 5: return std::min(a, b);
        case (5 << 3) | 6: return uint32_t(std::max(int32_t(a), int32_t(b)));
        case (5 << 3) | 7: return std::max(a, b);
        case (16 << 3) | 2: return (a << 1) + b;
        case (16 << 3) | 4: return (a << 2) + b;
        case (16 << 3) | 6: return (a << 3) + b;
        case (32 << 3) | 4: return a ^ ~b;
        case (32 << 3) | 6: return a | ~b;
        case (32 << 3) | 7: return a & ~b;
        case (48 << 3) | 1: return std::rotl(a, int(b & 31));
        case (48 << 3) | 5: return std::rotr(a, int(b & 31));
        case (4 << 3) | 4: return (a & 0xFFFF) | (b << 16);  // PACK (ZEXT.H when rs2 = x0)
        default: fail("pc=0x%x: alu funct3=%u funct7=%u", pc, funct3, funct7);
    }
}

uint32_t alu_imm(uint32_t inst, uint32_t a, uint32_t pc) {
    uint32_t funct3 = bits<14, 12>(inst);
    int32_t imm = imm_i(inst);
    switch (funct3) {
        case 0: return a + uint32_t(imm);
        case 1:
            if (imm >= 0 && imm < 32) return a << imm;
            switch (imm) {
                case 0x600: return std::countl_zero(a);
                case 0x601: return std::countr_zero(a);
                case 0x602: return std::popcount(a);
                case 0x604: return uint32_t(int32_t(int8_t(a)));
                case 0x605: return uint32_t(int32_t(int16_t(a)));
                default: fail("pc=0x%x: alu_imm funct3=1 imm=0x%x", pc, imm);
            }
        case 2: return int32_t(a) < imm;
        case 3: return a < uint32_t(imm);
        case 4: return a ^ uint32_t(imm);
        case 5:
            if (imm >= 0 && imm < 32) return a >> imm;
            if (imm >= 0x400 && imm < 0x420) return uint32_t(int32_t(a) >> (imm & 31));
            if (imm == 0x287) return orc_b(a);
            if (imm >= 0x600 && imm < 0x620) return std::rotr(a, imm & 31);
            if (imm == 0x698) return __builtin_bswap32(a);
            if (imm == 0x687) return brev8(a);
            fail("pc=0x%x: alu_imm funct3=5 imm=0x%x", pc, imm);
        case 6: return a | uint32_t(imm);
        case 7: return a & uint32_t(imm);
    }
    return 0;
}

uint32_t read_csr(Hart& h, uint32_t csr, uint32_t pc) {
    ORRERY_CHECK(csr == CSR_CFG0, "pc=0x%x: csr=0x%x", pc, csr);
    return h.cfg0;
}
void write_csr(Hart& h, uint32_t csr, uint32_t v, uint32_t pc) {
    ORRERY_CHECK(csr == CSR_CFG0, "pc=0x%x: csr=0x%x", pc, csr);
    ORRERY_CHECK(!(v & ~0x106000Au), "pc=0x%x: cfg0=0x%x sets bits not modelled", pc, v);
    h.cfg0 = v;
}

Step do_csr(Hart& h, uint32_t inst, uint32_t pc) {
    uint32_t funct3 = bits<14, 12>(inst);
    uint32_t rd = bits<11, 7>(inst);
    uint32_t rs1 = bits<19, 15>(inst);
    uint32_t csr = bits<31, 20>(inst);
    h.cls = Cls::Csr;
    if (funct3 == 0) {
        if (inst == 0x00000073u) fail("pc=0x%x: ecall", pc);
        if (inst == 0x00100073u) fail("pc=0x%x: ebreak", pc);
        fail("pc=0x%x: system inst=0x%x", pc, inst);
    }
    uint32_t src = (funct3 & 4) ? rs1 : h.x[rs1];
    uint32_t old;
    switch (funct3 & 3) {
        case 1:  // CSRRW(I)
            old = rd ? read_csr(h, csr, pc) : 0;
            write_csr(h, csr, src, pc);
            break;
        case 2:  // CSRRS(I)
            old = read_csr(h, csr, pc);
            if (rs1) write_csr(h, csr, old | src, pc);
            break;
        case 3:  // CSRRC(I)
            old = read_csr(h, csr, pc);
            if (rs1) write_csr(h, csr, old & ~src, pc);
            break;
        default: fail("pc=0x%x: csr funct3=%u", pc, funct3);
    }
    set_x(h, rd, old);
    return Step::Ok;
}

Step do_fence(Hart& h, uint32_t inst, uint32_t pc) {
    uint32_t funct3 = bits<14, 12>(inst);
    ORRERY_CHECK(funct3 == 0, "pc=0x%x: fence.i is not supported on the baby RISCs", pc);
    ORRERY_CHECK((!bits<11, 7>(inst) && !bits<19, 15>(inst)), "pc=0x%x: fence with registers", pc);
    uint32_t mode = bits<31, 20>(inst);
    if (mode == 0x010) {  // PAUSE, also a fence on Blackhole
        h.cls = Cls::Pause;
        return Step::Ok;
    }
    ORRERY_CHECK(mode == 0x011 || mode == 0x023 || mode == 0x031 || mode == 0x033 || mode == 0x0FF,
               "pc=0x%x: fence_mode=0x%x", pc, mode);
    h.cls = Cls::Fence;
    return Step::Ok;
}

Step do_amo(Hart& h, uint32_t inst, uint32_t pc) {
    ORRERY_CHECK((bits<14, 12>(inst) == 2), "pc=0x%x: only 32-bit AMOs", pc);
    uint32_t funct5 = bits<31, 27>(inst);
    ORRERY_CHECK(funct5 != 2 && funct5 != 3, "pc=0x%x: babyrisc supports Zaamo but not LR/SC", pc);
    uint32_t addr = h.x[bits<19, 15>(inst)];
    ORRERY_CHECK(!(addr & 3), "pc=0x%x: unaligned amo addr=0x%x", pc, addr);
    uint32_t old;
    Acc a = h.bus->amo(h, addr, funct5, h.x[bits<24, 20>(inst)], &old);
    if (a != Acc::Done) return stop(a);
    h.cls = Cls::Amo;
    h.mem_addr = addr;
    h.mem_value = old;
    set_x(h, bits<11, 7>(inst), old);
    return Step::Ok;
}

void check_fmt_rm(uint32_t pc, uint32_t fmt, uint32_t rm, bool need_dyn) {
    ORRERY_CHECK(fmt == 0, "pc=0x%x: babyrisc supports single precision only (fmt=%u)", pc, fmt);
    if (need_dyn) ORRERY_CHECK(rm == 7, "pc=0x%x: rounding mode %u not modelled", pc, rm);
}

Step do_fp(Hart& h, uint32_t inst, uint32_t pc) {
    uint32_t opc = bits<6, 2>(inst);
    uint32_t rd = bits<11, 7>(inst), rs1 = bits<19, 15>(inst), rs2 = bits<24, 20>(inst);
    h.cls = Cls::Fp;
    if (opc == 0x01) {  // FLW
        ORRERY_CHECK((bits<14, 12>(inst) == 2), "pc=0x%x: only FLW", pc);
        uint32_t addr = h.x[rs1] + uint32_t(imm_i(inst));
        uint32_t v;
        if (is_local(h, addr, 4)) {
            ORRERY_CHECK(!(addr & 3), "pc=0x%x: unaligned flw", pc);
            v = *(uint32_t*)(h.lmem + (addr - h.lmem_base));
        } else {
            bool mmio = false;
            Acc a = h.bus->load(h, addr, 4, &v, &mmio);
            if (a != Acc::Done) return stop(a);
        }
        h.f[rd] = v;
        return Step::Ok;
    }
    if (opc == 0x09) {  // FSW
        ORRERY_CHECK((bits<14, 12>(inst) == 2), "pc=0x%x: only FSW", pc);
        uint32_t addr = h.x[rs1] + uint32_t(imm_s(inst));
        Step s = do_store_value(h, pc, addr, 4, h.f[rs2]);
        h.cls = Cls::Fp;
        return s;
    }
    if (opc >= 0x10 && opc <= 0x13) {  // FMADD, FMSUB, FNMSUB, FNMADD
        check_fmt_rm(pc, bits<26, 25>(inst), bits<14, 12>(inst), true);
        uint32_t a = h.f[rs1], b = h.f[rs2], c = h.f[bits<31, 27>(inst)];
        bool neg_product = opc == 0x12 || opc == 0x13;
        bool neg_addend = opc == 0x11 || opc == 0x13;
        if (neg_product) a ^= 0x80000000u;
        if (neg_addend) c ^= 0x80000000u;
        h.f[rd] = sfpu_mad(a, b, c);
        return Step::Ok;
    }
    ORRERY_CHECK(opc == 0x14, "pc=0x%x: fp opcode 0x%x", pc, opc);
    uint32_t funct7 = bits<31, 25>(inst), funct3 = bits<14, 12>(inst);
    check_fmt_rm(pc, funct7 & 3, funct3, false);
    uint32_t a = h.f[rs1], b = h.f[rs2];
    switch (funct7) {
        case 0x00: check_fmt_rm(pc, 0, funct3, true); h.f[rd] = sfpu_mad(a, 0x3F800000u, b); break;
        case 0x04: check_fmt_rm(pc, 0, funct3, true); h.f[rd] = sfpu_mad(a, 0x3F800000u, b ^ 0x80000000u); break;
        case 0x08: check_fmt_rm(pc, 0, funct3, true); h.f[rd] = sfpu_mad(a, b, (a ^ b) & 0x80000000u); break;
        case 0x10:
            ORRERY_CHECK(funct3 <= 2, "pc=0x%x: fsgnj funct3=%u", pc, funct3);
            h.f[rd] = funct3 == 0 ? (a & 0x7FFFFFFFu) | (b & 0x80000000u)
                    : funct3 == 1 ? (a & 0x7FFFFFFFu) | (~b & 0x80000000u)
                                  : a ^ (b & 0x80000000u);
            break;
        case 0x14:
            ORRERY_CHECK(funct3 <= 1, "pc=0x%x: fmin/fmax funct3=%u", pc, funct3);
            h.f[rd] = fp32_min_max(a, b, funct3 == 1);
            break;
        case 0x50: {
            float fa = std::bit_cast<float>(a), fb = std::bit_cast<float>(b);
            ORRERY_CHECK(funct3 <= 2, "pc=0x%x: fcmp funct3=%u", pc, funct3);
            set_x(h, rd, funct3 == 0 ? fa <= fb : funct3 == 1 ? fa < fb : fa == fb);
            break;
        }
        case 0x60:
            ORRERY_CHECK(funct3 == 0 || funct3 == 7, "pc=0x%x: fcvt rm=%u", pc, funct3);
            ORRERY_CHECK(rs2 <= 1, "pc=0x%x: fcvt.w rs2=%u", pc, rs2);
            set_x(h, rd, rs2 == 0 ? fp32_to_i32(a) : fp32_to_u32(a));
            break;
        case 0x68:
            ORRERY_CHECK(funct3 == 0 || funct3 == 7, "pc=0x%x: fcvt rm=%u", pc, funct3);
            ORRERY_CHECK(rs2 <= 1, "pc=0x%x: fcvt.s rs2=%u", pc, rs2);
            h.f[rd] = rs2 == 0 ? std::bit_cast<uint32_t>(float(int32_t(h.x[rs1])))
                               : std::bit_cast<uint32_t>(float(h.x[rs1]));
            break;
        case 0x70:
            ORRERY_CHECK(!rs2 && funct3 <= 1, "pc=0x%x: fmv.x.w/fclass", pc);
            set_x(h, rd, funct3 == 0 ? a : fp32_classify(a));
            break;
        case 0x78:
            ORRERY_CHECK(!rs2 && funct3 == 0, "pc=0x%x: fmv.w.x", pc);
            h.f[rd] = h.x[rs1];
            break;
        default: fail("pc=0x%x: fp funct7=0x%x (no FDIV/FSQRT on the baby RISCs)", pc, funct7);
    }
    return Step::Ok;
}

// One instruction, its word already fetched: the whole decode and execution (every kind of word).
Step step_raw(Hart& h, uint32_t inst, uint32_t pc) {
    h.inst = inst;
    if (h.pipe) pipe_issue(h, inst);
    Step s = Step::Ok;
    uint32_t next = pc + 4;
    if ((inst & 3) != 3) {  // a Tensix instruction: rotated and pushed to this thread's FIFO
        Acc a = h.bus->tti(h, (inst << 30) | (inst >> 2));
        if (a != Acc::Done) return stop(a);
        h.cls = Cls::Tti;
        h.pc = next;
        h.instret++;
        return Step::Ok;
    }
    uint32_t rd = bits<11, 7>(inst);
    switch (bits<6, 2>(inst)) {
        case 0x00: s = do_load(h, inst, pc); break;
        case 0x01: case 0x09: case 0x10: case 0x11: case 0x12: case 0x13: case 0x14:
            s = do_fp(h, inst, pc);
            break;
        case 0x03: s = do_fence(h, inst, pc); break;
        case 0x04: {
            uint32_t v = alu_imm(inst, h.x[bits<19, 15>(inst)], pc);
            set_x(h, rd, v);
            h.cls = Cls::Alu;
            break;
        }
        case 0x05: set_x(h, rd, pc + uint32_t(imm_u(inst))); h.cls = Cls::Alu; break;  // AUIPC
        case 0x08: s = do_store(h, inst, pc); break;
        case 0x0B: s = do_amo(h, inst, pc); break;
        case 0x0C: {
            Cls c;
            const uint32_t ra = h.x[bits<19, 15>(inst)], rb = h.x[bits<24, 20>(inst)];
            uint32_t v = alu_reg(inst, ra, rb, pc, &c);
            if (c == Cls::Div) [[unlikely]]
                h.div_a = ra, h.div_b = rb;
            set_x(h, rd, v);
            h.cls = c;
            break;
        }
        case 0x0D: set_x(h, rd, uint32_t(imm_u(inst))); h.cls = Cls::Alu; break;  // LUI
        case 0x18: {
            uint32_t a = h.x[bits<19, 15>(inst)], b = h.x[bits<24, 20>(inst)];
            bool taken;
            switch (bits<14, 12>(inst)) {
                case 0: taken = a == b; break;
                case 1: taken = a != b; break;
                case 4: taken = int32_t(a) < int32_t(b); break;
                case 5: taken = int32_t(a) >= int32_t(b); break;
                case 6: taken = a < b; break;
                case 7: taken = a >= b; break;
                default: fail("pc=0x%x: branch funct3=%u", pc, bits<14, 12>(inst));
            }
            if (taken) {
                next = pc + uint32_t(imm_b(inst));
                ORRERY_CHECK(!(next & 3), "pc=0x%x: unaligned branch target 0x%x", pc, next);
                h.cls = Cls::BranchTaken;
            } else {
                h.cls = Cls::Branch;
            }
            break;
        }
        case 0x19: {  // JALR
            ORRERY_CHECK((bits<14, 12>(inst) == 0), "pc=0x%x: jalr funct3", pc);
            uint32_t target = (h.x[bits<19, 15>(inst)] + uint32_t(imm_i(inst))) & ~1u;
            ORRERY_CHECK(!(target & 3), "pc=0x%x: unaligned jalr target 0x%x", pc, target);
            set_x(h, rd, next);
            next = target;
            h.cls = Cls::Jump;
            break;
        }
        case 0x1B: {  // JAL
            uint32_t target = pc + uint32_t(imm_j(inst));
            ORRERY_CHECK(!(target & 3), "pc=0x%x: unaligned jal target 0x%x", pc, target);
            set_x(h, rd, next);
            next = target;
            h.cls = Cls::Jump;
            break;
        }
        case 0x1C: s = do_csr(h, inst, pc); break;
        case 0x15: case 0x01 + 0x20:
        default:
            fail("pc=0x%x: cannot decode inst=0x%08x (opcode 0x%x)", pc, inst, bits<6, 0>(inst));
    }
    if (s != Step::Ok) return s;
    h.pc = next;
    h.instret++;
    return Step::Ok;
}

// ---------------------------------------------------------------- the decode memo
//
// The kinds a word decodes to. The common words get their own case in exec() (fields and immediates taken out once,
// the work as in step_raw); every other word, and every word with a field step_raw refuses, is SLOW: exec() hands the
// word to step_raw, so it is checked, refused or executed exactly as without the memo, when it executes.
enum Kind : uint8_t {
    // (K_JALB: a JAL to an earlier pc (or its own) with rd = x0, executed as K_JAL; run_step ends a block before it,
    // with SLOW: the kinds up to K_JALB. K_ALUI / K_ALUR, the uncommon ALU words, next: every kind after them is one
    // of exec_block's (kBlockKinds), so that run_step_one tells them with one compare, block_kind; speed only)
    K_SLOW, K_JALB, K_ALUI, K_ALUR, K_TTI,
    K_LB, K_LH, K_LW, K_LBU, K_LHU, K_SB, K_SH, K_SW,
    K_ADDI, K_SLTI, K_SLTIU, K_XORI, K_ORI, K_ANDI, K_SLLI, K_SRLI, K_SRAI,
    K_ADD, K_SUB, K_SLL, K_SLT, K_SLTU, K_XOR, K_SRL, K_SRA, K_OR, K_AND, K_MUL,
    K_LUI, K_AUIPC,
    K_BEQ, K_BNE, K_BLT, K_BGE, K_BLTU, K_BGEU,
    K_JAL, K_JALR,
};

DecOp decode(uint32_t inst, uint32_t pc) {
    DecOp d{inst, K_SLOW, uint8_t(bits<11, 7>(inst)), uint8_t(bits<19, 15>(inst)), uint8_t(bits<24, 20>(inst)), 0};
    if ((inst & 3) != 3) {
        d.k = K_TTI;
        d.imm = (inst << 30) | (inst >> 2);
        return d;
    }
    const uint32_t f3 = bits<14, 12>(inst), f7 = inst >> 25;
    switch (bits<6, 2>(inst)) {
        case 0x00: {  // loads (funct3 3, 6, 7: step_raw refuses them)
            static const uint8_t k[8] = {K_LB, K_LH, K_LW, K_SLOW, K_LBU, K_LHU, K_SLOW, K_SLOW};
            d.k = k[f3];
            d.imm = uint32_t(imm_i(inst));
            break;
        }
        case 0x08: {  // stores
            static const uint8_t k[8] = {K_SB, K_SH, K_SW, K_SLOW, K_SLOW, K_SLOW, K_SLOW, K_SLOW};
            d.k = k[f3];
            d.imm = uint32_t(imm_s(inst));
            break;
        }
        case 0x04: {
            const int32_t imm = imm_i(inst);
            d.imm = uint32_t(imm);
            switch (f3) {
                case 0: d.k = K_ADDI; break;
                case 2: d.k = K_SLTI; break;
                case 3: d.k = K_SLTIU; break;
                case 4: d.k = K_XORI; break;
                case 6: d.k = K_ORI; break;
                case 7: d.k = K_ANDI; break;
                case 1: d.k = imm >= 0 && imm < 32 ? K_SLLI : K_ALUI; break;
                case 5:
                    if (imm >= 0 && imm < 32) d.k = K_SRLI;
                    else if (imm >= 0x400 && imm < 0x420) d.k = K_SRAI, d.imm = uint32_t(imm & 31);
                    else d.k = K_ALUI;
                    break;
            }
            break;
        }
        case 0x0C:
            switch ((f7 << 3) | f3) {
                case (0 << 3) | 0: d.k = K_ADD; break;
                case (32 << 3) | 0: d.k = K_SUB; break;
                case (0 << 3) | 1: d.k = K_SLL; break;
                case (0 << 3) | 2: d.k = K_SLT; break;
                case (0 << 3) | 3: d.k = K_SLTU; break;
                case (0 << 3) | 4: d.k = K_XOR; break;
                case (0 << 3) | 5: d.k = K_SRL; break;
                case (32 << 3) | 5: d.k = K_SRA; break;
                case (0 << 3) | 6: d.k = K_OR; break;
                case (0 << 3) | 7: d.k = K_AND; break;
                case (1 << 3) | 0: d.k = K_MUL; break;
                default: d.k = K_ALUR; break;  // alu_reg at execution (it refuses what it does not know)
            }
            break;
        case 0x0D: d.k = K_LUI; d.imm = uint32_t(imm_u(inst)); break;
        case 0x05: d.k = K_AUIPC; d.imm = pc + uint32_t(imm_u(inst)); break;
        case 0x18: {
            static const uint8_t k[8] = {K_BEQ, K_BNE, K_SLOW, K_SLOW, K_BLT, K_BGE, K_BLTU, K_BGEU};
            d.imm = pc + uint32_t(imm_b(inst));
            d.k = (d.imm & 3) ? K_SLOW : k[f3];  // a misaligned target: step_raw's check when taken
            break;
        }
        case 0x1B:
            d.imm = pc + uint32_t(imm_j(inst));
            if (!(d.imm & 3)) d.k = d.imm <= pc && d.rd == 0 ? K_JALB : K_JAL;
            break;
        case 0x19:
            if (f3 == 0) d.k = K_JALR, d.imm = uint32_t(imm_i(inst));
            break;
        default: break;  // FP, fence, AMO, CSR, system, undefined: step_raw
    }
    return d;
}

// (a memo entry: decode's, and the registers pipe_regs finds in the word, DecOp::pr1 / pr2 / prd)
DecOp decode_memo(uint32_t inst, uint32_t pc) {
    DecOp d = decode(inst, pc);
    uint32_t rs1, rs2, rd;
    pipe_regs(inst, &rs1, &rs2, &rd);
    d.pr1 = uint8_t(rs1), d.pr2 = uint8_t(rs2), d.prd = uint8_t(rd);
    return d;
}

template <unsigned size, bool sext, bool Pipe>
inline Step exec_load(Hart& h, const DecOp& op, uint32_t pc) {  // do_load
    const uint32_t addr = h.x[op.rs1] + op.imm;
    ORRERY_CHECK(!(addr & (size - 1)), "pc=0x%x: unaligned load addr=0x%x size=%u", pc, addr, size);
    uint32_t v;
    h.mem_addr = addr;
    if (is_local(h, addr, size)) {
        uint8_t* p = h.lmem + (addr - h.lmem_base);
        v = size == 4 ? *(uint32_t*)p : size == 2 ? *(uint16_t*)p : *p;
        h.cls = Cls::LoadLocal;
    } else {
        if constexpr (Pipe) {
            if (addr < kL1Top) pipe_load(h, addr);
        }
        bool mmio = false;
        Acc a = h.bus->load(h, addr, size, &v, &mmio);
        if (a != Acc::Done) return stop(a);
        if constexpr (Pipe) {
            if (addr < kL1Top) pipe_load_commit(h, addr);
        }
        h.cls = mmio ? Cls::LoadMmio : Cls::Load;
    }
    if (sext) v = size == 1 ? uint32_t(int32_t(int8_t(v))) : uint32_t(int32_t(int16_t(v)));
    h.mem_value = v;
    set_x(h, op.rd, v);
    return Step::Ok;
}

template <unsigned size, bool Pipe>
inline Step exec_store(Hart& h, const DecOp& op, uint32_t pc) {  // do_store
    const uint32_t addr = h.x[op.rs1] + op.imm;
    const uint32_t v = h.x[op.rs2];
    return store_value<Pipe>(h, pc, addr, size, size == 4 ? v : size == 2 ? (v & 0xFFFF) : (v & 0xFF));
}

// (Count false: a block's instruction, whose h.instret the block adds when it ends, run_step_one; speed only)
template <bool Pipe, bool Count = true>
[[gnu::always_inline]] inline Step exec(Hart& h, const DecOp& op, uint32_t pc) {
    h.inst = op.inst;
    if constexpr (Pipe) {
        if (op.k != K_SLOW) pipe_issue_op(h, op);
    }
    uint32_t next = pc + 4;
    const uint32_t a = h.x[op.rs1], b = h.x[op.rs2];
    Step s = Step::Ok;
    switch (op.k) {
        case K_SLOW: return step_raw(h, op.inst, pc);
        case K_TTI: {
            Acc r = h.bus->tti(h, op.imm);
            if (r != Acc::Done) return stop(r);
            h.cls = Cls::Tti;
            break;
        }
        case K_LB: s = exec_load<1, true, Pipe>(h, op, pc); break;
        case K_LH: s = exec_load<2, true, Pipe>(h, op, pc); break;
        case K_LW: s = exec_load<4, false, Pipe>(h, op, pc); break;
        case K_LBU: s = exec_load<1, false, Pipe>(h, op, pc); break;
        case K_LHU: s = exec_load<2, false, Pipe>(h, op, pc); break;
        case K_SB: s = exec_store<1, Pipe>(h, op, pc); break;
        case K_SH: s = exec_store<2, Pipe>(h, op, pc); break;
        case K_SW: s = exec_store<4, Pipe>(h, op, pc); break;
        case K_ADDI: set_x(h, op.rd, a + op.imm); h.cls = Cls::Alu; break;
        case K_SLTI: set_x(h, op.rd, int32_t(a) < int32_t(op.imm)); h.cls = Cls::Alu; break;
        case K_SLTIU: set_x(h, op.rd, a < op.imm); h.cls = Cls::Alu; break;
        case K_XORI: set_x(h, op.rd, a ^ op.imm); h.cls = Cls::Alu; break;
        case K_ORI: set_x(h, op.rd, a | op.imm); h.cls = Cls::Alu; break;
        case K_ANDI: set_x(h, op.rd, a & op.imm); h.cls = Cls::Alu; break;
        case K_SLLI: set_x(h, op.rd, a << op.imm); h.cls = Cls::Alu; break;
        case K_SRLI: set_x(h, op.rd, a >> op.imm); h.cls = Cls::Alu; break;
        case K_SRAI: set_x(h, op.rd, uint32_t(int32_t(a) >> op.imm)); h.cls = Cls::Alu; break;
        case K_ALUI: set_x(h, op.rd, alu_imm(op.inst, a, pc)); h.cls = Cls::Alu; break;
        case K_ADD: set_x(h, op.rd, a + b); h.cls = Cls::Alu; break;
        case K_SUB: set_x(h, op.rd, a - b); h.cls = Cls::Alu; break;
        case K_SLL: set_x(h, op.rd, a << (b & 31)); h.cls = Cls::Alu; break;
        case K_SLT: set_x(h, op.rd, int32_t(a) < int32_t(b)); h.cls = Cls::Alu; break;
        case K_SLTU: set_x(h, op.rd, a < b); h.cls = Cls::Alu; break;
        case K_XOR: set_x(h, op.rd, a ^ b); h.cls = Cls::Alu; break;
        case K_SRL: set_x(h, op.rd, a >> (b & 31)); h.cls = Cls::Alu; break;
        case K_SRA: set_x(h, op.rd, uint32_t(int32_t(a) >> (b & 31))); h.cls = Cls::Alu; break;
        case K_OR: set_x(h, op.rd, a | b); h.cls = Cls::Alu; break;
        case K_AND: set_x(h, op.rd, a & b); h.cls = Cls::Alu; break;
        case K_MUL: set_x(h, op.rd, a * b); h.cls = Cls::Mul; break;
        case K_ALUR: {
            Cls c;
            uint32_t v = alu_reg(op.inst, a, b, pc, &c);
            if (c == Cls::Div) [[unlikely]]
                h.div_a = a, h.div_b = b;
            set_x(h, op.rd, v);
            h.cls = c;
            break;
        }
        case K_LUI: set_x(h, op.rd, op.imm); h.cls = Cls::Alu; break;
        case K_AUIPC: set_x(h, op.rd, op.imm); h.cls = Cls::Alu; break;
#define ORRERY_BRANCH(K, COND)                          \
    case K:                                           \
        if (COND) {                                   \
            next = op.imm;                            \
            h.cls = Cls::BranchTaken;                 \
        } else {                                      \
            h.cls = Cls::Branch;                      \
        }                                             \
        break;
        ORRERY_BRANCH(K_BEQ, a == b)
        ORRERY_BRANCH(K_BNE, a != b)
        ORRERY_BRANCH(K_BLT, int32_t(a) < int32_t(b))
        ORRERY_BRANCH(K_BGE, int32_t(a) >= int32_t(b))
        ORRERY_BRANCH(K_BLTU, a < b)
        ORRERY_BRANCH(K_BGEU, a >= b)
#undef ORRERY_BRANCH
        case K_JAL: case K_JALB:
            set_x(h, op.rd, next);
            next = op.imm;
            h.cls = Cls::Jump;
            break;
        case K_JALR: {
            uint32_t target = (a + op.imm) & ~1u;
            ORRERY_CHECK(!(target & 3), "pc=0x%x: unaligned jalr target 0x%x", pc, target);
            set_x(h, op.rd, next);
            next = target;
            h.cls = Cls::Jump;
            break;
        }
        default: __builtin_unreachable();
    }
    if (s != Step::Ok) return s;
    h.pc = next;
    if constexpr (Count) h.instret++;
    return Step::Ok;
}

// The core moved to another page (or pc is misaligned): its L1 bytes and memo entries, or false (fetch as without
// the memo: the bus checks pc, a page L1 does not hold yet reads as zeros).
// (no direct fetch: a misaligned pc, or no memo; then the fetch cache stays empty (base ~0), so that lookup comes here
// at every word and hands back nullptr: the block loop asks lookup without asking for the memo first, memo_cond)
[[gnu::always_inline]] inline bool no_fetch_page(const Hart& h, uint32_t pc) { return (pc & 3) || !h.memo; }
bool fetch_page(Hart& h, uint32_t pc) {
    if (no_fetch_page(h, pc)) return false;
    ReadTrack* track = nullptr;
    const uint8_t* l1 = h.bus->code_page(h, pc, &track);
    if (!l1) return false;
    h.fc.base = pc & ~(DecodeMemo::kPage - 1);
    h.fc.l1 = l1;
    h.fc.track = track;
    h.fc.ops = h.memo->page(pc / DecodeMemo::kPage);
    return true;
}

}  // namespace

DecOp* DecodeMemo::page(uint32_t p) {
    std::unique_ptr<DecOp[]>& pg = pages[p];
    if (!pg) {
        // every entry starts as word 0 decoded (a Tensix push of 0 at any pc): a valid entry for that word
        pg.reset(new DecOp[kPage / 4 * kWays]);
        for (uint32_t i = 0; i < kPage / 4 * kWays; i++) pg[i] = decode_memo(0, 0);
    }
    return pg.get();
}

namespace {
// The memo's entry for the word at h.pc (decoding it if neither entry holds that word), or nullptr when the core
// cannot fetch there directly (fetch through the bus then).
[[gnu::always_inline]] inline const DecOp* lookup(Hart& h, uint32_t pc) {
    if ((pc & ~(DecodeMemo::kPage - 1)) != h.fc.base && !fetch_page(h, pc)) {
        h.fc.base = ~0u;
        return nullptr;
    }
    uint32_t w;
    memcpy(&w, h.fc.l1 + (pc & (DecodeMemo::kPage - 1)), 4);
    if (h.fc.track) [[unlikely]]
        h.fc.track->read_small(pc, 4);  // the read fetch() logs (SparseMem::rd32): the word decides what runs
    // (each way's entries side by side, DecodeMemo::kWayStride apart: the first way, which nearly every lookup ends
    // at, takes half the cache lines of interleaved ways for code run in order; speed only, the same entries)
    DecOp* e = h.fc.ops + (pc & (DecodeMemo::kPage - 1)) / 4;
    if (e[0].inst == w) [[likely]]
        return &e[0];
    DecOp* e1 = e + DecodeMemo::kWayStride;
    if (e1->inst == w) return e1;
    *e1 = e[0];
    e[0] = decode_memo(w, pc);
    h.memo->decodes++;
    return &e[0];
}
}  // namespace

Step rv32_step(Hart& h) {
    const uint32_t pc = h.pc;
    if (h.ic) [[unlikely]]
        if (!h.ic->fetch_ordered(pc, h.tp)) return Step::Yield;
    if (h.memo) {
        if (const DecOp* op = lookup(h, pc)) return h.pipe ? exec<true>(h, *op, pc) : exec<false>(h, *op, pc);
    }
    return step_raw(h, h.bus->fetch(h, pc), pc);
}

namespace {
// How run_step tells a block instruction from the stepped one (both forms run the same exec and give the same values):
// the one-dispatch form dispatches each instruction once (exec) and reads what it did; the other looks at its kind
// first (a switch) and dispatches it after (exec's switch). The one-dispatch form, which runs the common kinds with
// their class's bookkeeping fixed at compile time (exec_block), is the faster one on both hosts measured (32 chips x
// 100 enqueues of a captured decode step: on macOS (arm64, Apple clang) cycles -3.3 %; on Linux (x86-64, clang-20,
// the cores without the branch predictor) user CPU -6.0 / -6.6 %), so every host takes it. ORRERY_ONE_DISPATCH=0 at
// build time: the look first on any host.
#if defined(ORRERY_ONE_DISPATCH)
constexpr bool kOneDispatch = ORRERY_ONE_DISPATCH != 0;
#else
constexpr bool kOneDispatch = true;
#endif
// (the one-dispatch form for the cores with the branch predictor (Timing::rv_bp, on in the default timing) even with
// ORRERY_ONE_DISPATCH=0: on Linux that form was the faster one with the predictor on. Values the same either way.
// ORRERY_ONE_DISPATCH_BP=0 at build time: kOneDispatch alone decides)
#if defined(ORRERY_ONE_DISPATCH_BP)
constexpr bool kOneDispatchBp = ORRERY_ONE_DISPATCH_BP != 0;
#else
constexpr bool kOneDispatchBp = true;
#endif
// (the form for one instantiation; a variable, so that run_step's own control flow stays as the PGO profile knows it)
template <bool BP>
constexpr bool kOneDispatchFor = kOneDispatch || (BP && kOneDispatchBp);

// rv32_pipe_done_any for a memo entry of a class with no latency of its own (the switch's default: the value ready
// when the instruction ends), its destination from the entry (DecOp::prd, pipe_regs' at decode): the same steps in
// the same order, inline, with no switch on the opcode (speed only)
[[gnu::always_inline]] inline void pipe_done_def(Hart& h, uint64_t t_after, uint32_t rd) {
    RvPipe& p = *h.pipe;
    uint64_t c = t_after;
    if (rd) p.ready[rd] = c;
    pipe_ret_own_if(p, rd, c);
    c = std::max(c, p.last_ret);
    p.ret[p.n % 16] = c;
    p.last_ret = c;
    p.n++;
    p.hz = std::max(p.hz, c);
}
// A block instruction's bookkeeping after it ran (run_step_one), for its class C known where it is called: its cost
// (cpi, the predictor's for a branch or jump, a divide's by its operands) and the pipeline (rv32_pipe_done), the same
// steps in the same order with the tests on C made at compile time (speed only)
template <bool Pipe, bool BP, Cls C>
[[gnu::always_inline]] inline void post_cls(Hart& h, const uint32_t* cpi, uint64_t* t, uint32_t pc, bool back,
                                            const DecOp& op) {
    const uint32_t inst = op.inst;
    uint64_t ta = *t + cpi[size_t(C)];
    if constexpr (BP && (C == Cls::Branch || C == Cls::BranchTaken)) ta += h.bp->extra(pc, C == Cls::BranchTaken, back);
    if constexpr (BP && C == Cls::Jump) ta += h.bp->jump(pc, inst);
    if constexpr (C == Cls::Div) {
        if (h.div) [[unlikely]] ta = ta + div_cycles(h.div, bits<14, 12>(h.inst), h.div_a, h.div_b) - cpi[size_t(Cls::Div)];
    }
    *t = ta;
    if constexpr (Pipe) {
        if constexpr (C == Cls::Load || C == Cls::Amo || C == Cls::LoadLocal || C == Cls::Mul || C == Cls::Fence) {
            rv32_pipe_done_any(h, ta);
        } else {
            RvPipe& p = *h.pipe;
            if (ta >= p.hz) [[likely]] p.n++;
            else pipe_done_def(h, ta, op.prd);
        }
    }
}
template <bool Pipe, bool BP>
[[gnu::always_inline]] inline void post_block(Hart& h, Cls c, const uint32_t* cpi, uint64_t* t, uint32_t pc, bool back,
                                              const DecOp& op) {
#define ORRERY_POST(X) case Cls::X: post_cls<Pipe, BP, Cls::X>(h, cpi, t, pc, back, op); break;
    switch (c) {
        ORRERY_POST(Alu) ORRERY_POST(Mul) ORRERY_POST(Div) ORRERY_POST(Branch) ORRERY_POST(BranchTaken) ORRERY_POST(Jump)
        ORRERY_POST(LoadLocal) ORRERY_POST(StoreLocal) ORRERY_POST(Load) ORRERY_POST(Store) ORRERY_POST(LoadMmio)
        ORRERY_POST(StoreMmio) ORRERY_POST(Amo) ORRERY_POST(Csr) ORRERY_POST(Fence) ORRERY_POST(Pause) ORRERY_POST(Fp)
        ORRERY_POST(Tti)
        default: __builtin_unreachable();
    }
#undef ORRERY_POST
}

// A block instruction of the common kinds as exec<Pipe, false> runs it, with run_step_one's bookkeeping after it for
// the class each case gives (post_cls: the tests on the class made at compile time): 0, it ran and stays in the
// block; 1, it ran and ends the block as the stepped one (a load from outside local memory, a taken branch to an
// earlier pc); 2, the bus held it (*s, nothing changed). With Hart::load_cont (the engine's), a load from outside local
// memory that the bus took stays in the block: its cost and pipeline as a stepped one's, then the engine's bookkeeping
// for it (Bus::loaded: run_hart's steps after a stepped load, in their order), 0. The same steps in the same order as
// exec and the bookkeeping
// (speed only: exec's common end and run_step_one's look at the class are a chain of compares at every instruction).
// The other kinds go through exec (kBlockKinds).
constexpr uint64_t kBlockKinds = [] {
    uint64_t m = 0;
    for (int k : {K_TTI, K_LB, K_LH, K_LW, K_LBU, K_LHU, K_SB, K_SH, K_SW, K_ADDI, K_SLTI, K_SLTIU, K_XORI, K_ORI, K_ANDI,
                  K_SLLI, K_SRLI, K_SRAI, K_ADD, K_SUB, K_SLL, K_SLT, K_SLTU, K_XOR, K_SRL, K_SRA, K_OR, K_AND, K_MUL,
                  K_LUI, K_AUIPC, K_BEQ, K_BNE, K_BLT, K_BGE, K_BLTU, K_BGEU, K_JAL, K_JALR})
        m |= 1ull << k;
    return m;
}();
// (one of exec_block's kinds: every kind after K_ALUR, kBlockKinds, one compare in place of the mask's bit; a call, so
// that run_step_one's control flow is the one its PGO profile has)
static_assert(kBlockKinds == (((2ull << K_JALR) - 1) & ~((2ull << K_ALUR) - 1)), "kBlockKinds: the kinds after K_ALUR");
[[gnu::always_inline]] inline bool block_kind(uint8_t k) { return k > K_ALUR; }
template <bool Pipe, bool BP>
[[gnu::always_inline]] inline int exec_block(Hart& h, const DecOp& op, uint32_t pc, const uint32_t* cpi, uint64_t* t,
                                             uint64_t* eff, Step* s_out) {
    h.inst = op.inst;
    if constexpr (Pipe) pipe_issue_op(h, op);  // (op.k != K_SLOW here)
    const uint32_t next = pc + 4;
    const uint32_t a = h.x[op.rs1], b = h.x[op.rs2];
    auto done = [&]<Cls C>(uint32_t to, bool back) __attribute__((always_inline)) {
        h.cls = C;
        h.pc = to;
        post_cls<Pipe, BP, C>(h, cpi, t, pc, back, op);
        if constexpr (C == Cls::StoreLocal || C == Cls::Store || C == Cls::StoreMmio || C == Cls::Tti) ++*eff;
        return 0;
    };
#define ORRERY_ALU(K, V) \
    case K: set_x(h, op.rd, V); return done.template operator()<Cls::Alu>(next, op.imm <= pc);
#define ORRERY_LOAD(K, SZ, SX)                                       \
    case K: {                                                      \
        const Step s = exec_load<SZ, SX, Pipe>(h, op, pc);         \
        if (s != Step::Ok) return *s_out = s, 2;                   \
        if (h.cls == Cls::LoadLocal) return done.template operator()<Cls::LoadLocal>(next, op.imm <= pc); \
        if (!h.load_cont) return h.pc = next, 1;                    \
        if (h.cls == Cls::Load) done.template operator()<Cls::Load>(next, false); \
        else done.template operator()<Cls::LoadMmio>(next, false);  \
        h.bus->loaded(h);                                          \
        return 0;                                                  \
    }
#define ORRERY_STORE(K, SZ)                                                         \
    case K: {                                                                     \
        const Step s = exec_store<SZ, Pipe>(h, op, pc);                           \
        if (s != Step::Ok) return *s_out = s, 2;                                  \
        const bool bk = op.imm <= pc;                                             \
        if (h.cls == Cls::StoreLocal) return done.template operator()<Cls::StoreLocal>(next, bk); \
        if (h.cls == Cls::Store) return done.template operator()<Cls::Store>(next, bk);           \
        return done.template operator()<Cls::StoreMmio>(next, bk);                \
    }
#define ORRERY_BR(K, COND)                                                      \
    case K:                                                                   \
        if (COND) {                                                           \
            if (op.imm <= pc) return h.cls = Cls::BranchTaken, h.pc = op.imm, 1; \
            return done.template operator()<Cls::BranchTaken>(op.imm, false); \
        }                                                                     \
        return done.template operator()<Cls::Branch>(next, op.imm <= pc);
    switch (op.k) {
        case K_TTI: {
            const Acc r = h.bus->tti(h, op.imm);
            if (r != Acc::Done) return *s_out = stop(r), 2;
            return done.template operator()<Cls::Tti>(next, op.imm <= pc);
        }
        ORRERY_LOAD(K_LB, 1, true) ORRERY_LOAD(K_LH, 2, true) ORRERY_LOAD(K_LW, 4, false) ORRERY_LOAD(K_LBU, 1, false)
        ORRERY_LOAD(K_LHU, 2, false)
        ORRERY_STORE(K_SB, 1) ORRERY_STORE(K_SH, 2) ORRERY_STORE(K_SW, 4)
        ORRERY_ALU(K_ADDI, a + op.imm) ORRERY_ALU(K_SLTI, int32_t(a) < int32_t(op.imm)) ORRERY_ALU(K_SLTIU, a < op.imm)
        ORRERY_ALU(K_XORI, a ^ op.imm) ORRERY_ALU(K_ORI, a | op.imm) ORRERY_ALU(K_ANDI, a & op.imm)
        ORRERY_ALU(K_SLLI, a << op.imm) ORRERY_ALU(K_SRLI, a >> op.imm) ORRERY_ALU(K_SRAI, uint32_t(int32_t(a) >> op.imm))
        ORRERY_ALU(K_ADD, a + b) ORRERY_ALU(K_SUB, a - b) ORRERY_ALU(K_SLL, a << (b & 31))
        ORRERY_ALU(K_SLT, int32_t(a) < int32_t(b)) ORRERY_ALU(K_SLTU, a < b) ORRERY_ALU(K_XOR, a ^ b)
        ORRERY_ALU(K_SRL, a >> (b & 31)) ORRERY_ALU(K_SRA, uint32_t(int32_t(a) >> (b & 31))) ORRERY_ALU(K_OR, a | b)
        ORRERY_ALU(K_AND, a & b) ORRERY_ALU(K_LUI, op.imm) ORRERY_ALU(K_AUIPC, op.imm)
        case K_MUL: set_x(h, op.rd, a * b); return done.template operator()<Cls::Mul>(next, op.imm <= pc);
        ORRERY_BR(K_BEQ, a == b) ORRERY_BR(K_BNE, a != b) ORRERY_BR(K_BLT, int32_t(a) < int32_t(b))
        ORRERY_BR(K_BGE, int32_t(a) >= int32_t(b)) ORRERY_BR(K_BLTU, a < b) ORRERY_BR(K_BGEU, a >= b)
        case K_JAL: set_x(h, op.rd, next); return done.template operator()<Cls::Jump>(op.imm, op.imm <= pc);
        case K_JALR: {
            const uint32_t target = (a + op.imm) & ~1u;
            ORRERY_CHECK(!(target & 3), "pc=0x%x: unaligned jalr target 0x%x", pc, target);
            set_x(h, op.rd, next);
            return done.template operator()<Cls::Jump>(target, op.imm <= pc);
        }
        default: __builtin_unreachable();
    }
#undef ORRERY_ALU
#undef ORRERY_LOAD
#undef ORRERY_STORE
#undef ORRERY_BR
}

// (true: lookup itself hands back nullptr without a memo, fetch_page / no_fetch_page, so the block loop need not load
// h.memo at every word; the test stays a call, so that run_step_one's control flow is the one its PGO profile has;
// speed only)
[[gnu::always_inline]] inline bool memo_cond(const Hart&) { return true; }
// (ORRERY_LOOP_BODY, rv32.h: on arm64 inlined into rv32_run_step, and with it into Sim::run_hart's loop)
template <bool Pipe, bool IC, bool BP = false>
ORRERY_LOOP_BODY Step run_step_one(Hart& h, uint32_t max, const uint32_t* cpi, uint64_t* t, uint64_t* effects, uint64_t* count,
                  uint32_t* n, uint32_t* pc_out) {
    // (the kinds whose instructions count as stores for the engine (Sim::run_hart: effects): a store, local or not, a
    // TTI the bus took)
    constexpr uint32_t kEff = (1u << uint32_t(Cls::StoreLocal)) | (1u << uint32_t(Cls::Store)) |
                              (1u << uint32_t(Cls::StoreMmio)) | (1u << uint32_t(Cls::Tti));
    // (the block's instructions and stores counted here and added when it ends: nothing reads *count or *effects while
    // the block runs, Sim::run_hart reads them after; *n is k, and *pc_out the stepped instruction's pc. An instruction
    // refused (an exception) leaves them as they were: the run stops there.)
    uint32_t k = 0;
    uint64_t eff = 0;
    for (;; k++) {
        const uint32_t pc = h.pc;
        if constexpr (IC) {  // (the instruction cache: a missed line's cost before it runs; rv_ic_fill: in turn)
            if (!h.ic->fetch_ordered(pc, t)) [[unlikely]] {
                *n = k, *count += k, *effects += eff, *pc_out = pc;
                h.instret += k;
                return Step::Yield;
            }
        }
        const DecOp* op = memo_cond(h) ? lookup(h, pc) : nullptr;
        if (!op) {
            *n = k, *count += k, *effects += eff, *pc_out = pc;
            h.instret += k;  // (the block's: exec<Pipe, false> left them to here)
            return step_raw(h, h.bus->fetch(h, pc), pc);
        }
        // the stepped instruction without a look: past the budget, a SLOW word, a JAL to an earlier pc with
        // rd = x0 (the engine's wait detection looks at it)
        if (k >= max || op->k <= K_JALB) [[unlikely]] {
            *n = k, *count += k, *effects += eff, *pc_out = pc;
            h.instret += k;
            return exec<Pipe>(h, *op, pc);
        }
        // Every other one is dispatched once (exec), and what it did tells whether it is a block instruction or
        // the stepped one, as the look at its kind before the dispatch (the form below) tells: a load from outside
        // local memory (an ordered step), a taken branch to an earlier pc (wait detection), or an access the bus
        // held (yield, stall: nothing has changed) is the stepped one and ends the block; a store past local
        // memory or a TTI the bus took stays in it (the engine's bookkeeping for it as for a stepped one: its
        // cost, the pipeline, one instruction, one side effect). An ordered step later in the block sees the
        // events these made (Sim::push keeps the earliest).
        if (block_kind(op->k)) [[likely]] {  // (exec_block: the common kinds)
            Step s = Step::Ok;
            const int r = exec_block<Pipe, BP>(h, *op, pc, cpi, t, &eff, &s);
            if (r == 0) [[likely]] continue;
            *n = k, *count += k, *effects += eff, *pc_out = pc;
            h.instret += k + (r == 1);  // (the block's and this one's if it ran)
            return s;
        }
        const bool back = op->imm <= pc;
        const Step s = exec<Pipe, false>(h, *op, pc);
        const Cls c = h.cls;
        if (s != Step::Ok || c == Cls::Load || c == Cls::LoadMmio || (c == Cls::BranchTaken && back)) {
            *n = k, *count += k, *effects += eff, *pc_out = pc;
            h.instret += k + (s == Step::Ok);  // (the block's and this one's if it ran: exec<Pipe, false>)
            return s;
        }
        post_block<Pipe, BP>(h, c, cpi, t, pc, back, *op);
        eff += (kEff >> uint32_t(c)) & 1;
    }
}

template <bool Pipe, bool IC, bool BP = false>
Step run_step_look(Hart& h, uint32_t max, const uint32_t* cpi, uint64_t* t, uint64_t* effects, uint64_t* count,
                   uint32_t* n, uint32_t* pc_out) {
    // (the block's instructions and stores counted here and added when it ends: nothing reads *count or *effects while
    // the block runs, Sim::run_hart reads them after; *n is k, and *pc_out the stepped instruction's pc. An instruction
    // refused (an exception) leaves them as they were: the run stops there.)
    uint32_t k = 0;
    uint64_t eff = 0;
    for (;; k++) {
        const uint32_t pc = h.pc;
        if constexpr (IC) {  // (the instruction cache: a missed line's cost before it runs; rv_ic_fill: in turn)
            if (!h.ic->fetch_ordered(pc, t)) [[unlikely]] {
                *n = k, *count += k, *effects += eff, *pc_out = pc;
                h.instret += k;
                return Step::Yield;
            }
        }
        const DecOp* op = h.memo ? lookup(h, pc) : nullptr;
        if (!op) {
            *n = k, *count += k, *effects += eff, *pc_out = pc;
            return step_raw(h, h.bus->fetch(h, pc), pc);
        }
        bool local = k < max, tried = false;  // tried: a TTI or a store past local memory, run in the block below
        if (local) {
            const uint32_t a = h.x[op->rs1], b = h.x[op->rs2];
            switch (op->k) {  // the instructions that stay inside the core
                case K_LB: case K_LBU: local = is_local(h, a + op->imm, 1); break;
                case K_LH: case K_LHU: local = !((a + op->imm) & 1) && is_local(h, a + op->imm, 2); break;
                case K_LW: local = !((a + op->imm) & 3) && is_local(h, a + op->imm, 4); break;
                case K_SB: local = is_local(h, a + op->imm, 1), tried = !local; break;
                case K_SH: local = !((a + op->imm) & 1) && is_local(h, a + op->imm, 2), tried = !local; break;
                case K_SW: local = !((a + op->imm) & 3) && is_local(h, a + op->imm, 4), tried = !local; break;
                case K_BEQ: local = !(a == b && op->imm <= pc); break;
                case K_BNE: local = !(a != b && op->imm <= pc); break;
                case K_BLT: local = !(int32_t(a) < int32_t(b) && op->imm <= pc); break;
                case K_BGE: local = !(int32_t(a) >= int32_t(b) && op->imm <= pc); break;
                case K_BLTU: local = !(a < b && op->imm <= pc); break;
                case K_BGEU: local = !(a >= b && op->imm <= pc); break;
                case K_SLOW: case K_JALB: local = false; break;
                case K_TTI: local = false, tried = true; break;
                default: break;  // ALU, LUI, AUIPC, JAL (not K_JALB), JALR
            }
        }
        if (tried && k < max) {
            // A Tensix push or a store past local memory in the block: the same exec as stepped; if the bus holds
            // it (yield, stall: nothing has changed) the block ends with it as the stepped one. Done: the
            // engine's bookkeeping for such a stepped instruction (its cost, the pipeline, one instruction, one
            // side effect). An ordered step later in the block sees the events these made (Sim::push keeps the
            // earliest)
            const Step s = exec<Pipe>(h, *op, pc);
            if (s != Step::Ok) {
                *n = k, *count += k, *effects += eff, *pc_out = pc;
                return s;
            }
            *t += cpi[size_t(h.cls)];
            if constexpr (Pipe) rv32_pipe_done(h, *t);
            eff++;
            continue;
        }
        if (!local) {
            *n = k, *count += k, *effects += eff, *pc_out = pc;
            return exec<Pipe>(h, *op, pc);
        }
        exec<Pipe>(h, *op, pc);  // Step::Ok: nothing here can stall or yield
        *t += cpi[size_t(h.cls)];
        if constexpr (BP) {
            if (h.cls == Cls::Branch || h.cls == Cls::BranchTaken) *t += h.bp->extra(pc, h.cls == Cls::BranchTaken, op->imm <= pc);
            else if (h.cls == Cls::Jump) *t += h.bp->jump(pc, op->inst);
        }
        if (h.cls == Cls::Div && h.div) [[unlikely]]  // (in 64 bits: the cost may be below cpi.div)
            *t = *t + div_cycles(h.div, bits<14, 12>(h.inst), h.div_a, h.div_b) - cpi[size_t(Cls::Div)];
        if constexpr (Pipe) rv32_pipe_done(h, *t);
        if (h.cls == Cls::StoreLocal) eff++;
    }
}

// (the host's form: kOneDispatch, and kOneDispatchBp for the cores with the branch predictor)
template <bool Pipe, bool IC, bool BP = false>
[[gnu::always_inline]] inline Step run_step(Hart& h, uint32_t max, const uint32_t* cpi, uint64_t* t, uint64_t* effects,
                                            uint64_t* count, uint32_t* n, uint32_t* pc_out) {
    if constexpr (kOneDispatchFor<BP>) return run_step_one<Pipe, IC, BP>(h, max, cpi, t, effects, count, n, pc_out);
    else return run_step_look<Pipe, IC, BP>(h, max, cpi, t, effects, count, n, pc_out);
}

}  // namespace

// (ORRERY_LOOP_BODY, rv32.h: on arm64 inlined where it is called, Sim::run_hart's loop: sim.cpp, across the files with LTO)
ORRERY_LOOP_BODY Step rv32_run_step(Hart& h, uint32_t max, const uint32_t* cpi, uint64_t* t, uint64_t* effects,
                                  uint64_t* count, uint32_t* n, uint32_t* pc_out) {
    if (h.bp) [[unlikely]] {  // (the branch predictor, Timing::rv_bp: its own instances, none of its cost off)
        if (h.ic) return h.pipe ? run_step<true, true, true>(h, max, cpi, t, effects, count, n, pc_out)
                                : run_step<false, true, true>(h, max, cpi, t, effects, count, n, pc_out);
        return h.pipe ? run_step<true, false, true>(h, max, cpi, t, effects, count, n, pc_out)
                      : run_step<false, false, true>(h, max, cpi, t, effects, count, n, pc_out);
    }
    if (h.ic) [[unlikely]]
        return h.pipe ? run_step<true, true>(h, max, cpi, t, effects, count, n, pc_out)
                      : run_step<false, true>(h, max, cpi, t, effects, count, n, pc_out);
    return h.pipe ? run_step<true, false>(h, max, cpi, t, effects, count, n, pc_out)
                     : run_step<false, false>(h, max, cpi, t, effects, count, n, pc_out);
}

// sfpu_mad, ttsim src/tensix.cpp, the TT_ARCH_VERSION >= 1 branch.
uint32_t sfpu_mad(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t a_exp = (a >> 23) & 255, b_exp = (b >> 23) & 255, c_exp = (c >> 23) & 255;
    uint32_t product_sign = (a ^ b) & 0x80000000u;
    uint32_t c_sign = c & 0x80000000u;
    int32_t product_exp = int32_t(a_exp + b_exp) - 127;
    if (a_exp == 255 || b_exp == 255 || c_exp == 255 || product_exp >= 255) {
        bool invalid_product = ((a & 0x7FFFFFFFu) > 0x7F800000u) || ((b & 0x7FFFFFFFu) > 0x7F800000u) ||
                               (a_exp == 255 && !b_exp) || (b_exp == 255 && !a_exp);
        bool product_inf = a_exp == 255 || b_exp == 255;
        if (invalid_product || ((c & 0x7FFFFFFFu) > 0x7F800000u) || (c_exp == 255 && product_inf && c_sign != product_sign))
            return 0x7FC00000u;
        return c_exp == 255 ? c : (product_sign | 0x7F800000u);
    }
    uint32_t product_man = 0;
    if (!a_exp || !b_exp || product_exp < 0) {
        return c_exp ? c : (c_sign & product_sign);
    } else {
        uint64_t product = uint64_t((a & 0x7FFFFF) | 0x800000) * ((b & 0x7FFFFF) | 0x800000);
        product_man = uint32_t(product >> 20) | ((product & 0xFFFFF) != 0);
    }
    uint32_t c_man = c_exp ? ((c & 0x7FFFFF) | 0x800000) << 3 : 0;
    int32_t aligned_exp = product_exp;
    if (product_exp < int32_t(c_exp)) {
        uint32_t shift = c_exp - product_exp;
        uint32_t original = product_man;
        product_man = shift < 28 ? (product_man >> shift) : 0;
        if (product_man) product_man |= ((product_man << shift) != original);
        aligned_exp = c_exp;
    } else if (product_exp > int32_t(c_exp)) {
        uint32_t shift = product_exp - c_exp;
        uint32_t original = c_man;
        c_man = shift < 27 ? (c_man >> shift) : 0;
        if (c_man) c_man |= ((c_man << shift) != original);
    }
    int32_t sum = (product_sign ? -int32_t(product_man) : int32_t(product_man)) + (c_sign ? -int32_t(c_man) : int32_t(c_man));
    if (sum == 0) return product_sign & c_sign;
    uint64_t result64 = std::bit_cast<uint64_t>(double(sum)) + ((uint64_t(aligned_exp) - 153) << 52);
    uint32_t ret = std::bit_cast<uint32_t>(float(std::bit_cast<double>(result64)));
    return (ret & 0x7F800000u) ? ret : (ret & 0x80000000u);
}

std::string rv32_disasm(uint32_t inst, uint32_t pc) {
    char buf[96];
    uint32_t rd = bits<11, 7>(inst), rs1 = bits<19, 15>(inst), rs2 = bits<24, 20>(inst), f3 = bits<14, 12>(inst);
    if ((inst & 3) != 3) {
        snprintf(buf, sizeof(buf), "tti 0x%08x", (inst << 30) | (inst >> 2));
        return buf;
    }
    switch (bits<6, 2>(inst)) {
        case 0x00: snprintf(buf, sizeof(buf), "l%s x%u, %d(x%u)", (const char*[]){"b", "h", "w", "?", "bu", "hu", "?", "?"}[f3], rd, imm_i(inst), rs1); break;
        case 0x08: snprintf(buf, sizeof(buf), "s%s x%u, %d(x%u)", (const char*[]){"b", "h", "w", "?", "?", "?", "?", "?"}[f3], rs2, imm_s(inst), rs1); break;
        case 0x04: snprintf(buf, sizeof(buf), "op-imm.%u x%u, x%u, %d", f3, rd, rs1, imm_i(inst)); break;
        case 0x0C: snprintf(buf, sizeof(buf), "op.%u.%u x%u, x%u, x%u", f3, inst >> 25, rd, rs1, rs2); break;
        case 0x0D: snprintf(buf, sizeof(buf), "lui x%u, 0x%x", rd, inst >> 12); break;
        case 0x05: snprintf(buf, sizeof(buf), "auipc x%u, 0x%x", rd, inst >> 12); break;
        case 0x18: snprintf(buf, sizeof(buf), "b.%u x%u, x%u, 0x%x", f3, rs1, rs2, pc + imm_b(inst)); break;
        case 0x1B: snprintf(buf, sizeof(buf), "jal x%u, 0x%x", rd, pc + imm_j(inst)); break;
        case 0x19: snprintf(buf, sizeof(buf), "jalr x%u, %d(x%u)", rd, imm_i(inst), rs1); break;
        case 0x1C: snprintf(buf, sizeof(buf), "system.%u x%u, x%u, 0x%x", f3, rd, rs1, inst >> 20); break;
        case 0x03: snprintf(buf, sizeof(buf), "fence 0x%x", inst >> 20); break;
        case 0x0B: snprintf(buf, sizeof(buf), "amo.%u x%u, x%u, (x%u)", inst >> 27, rd, rs2, rs1); break;
        default: snprintf(buf, sizeof(buf), ".word 0x%08x", inst); break;
    }
    return buf;
}

}  // namespace orrery
