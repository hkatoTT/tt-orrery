// SPDX-License-Identifier: Apache-2.0
// orrery: one RV32 core ("hart") of a Tensix tile, executing the compiled firmware and kernels.
// Instruction semantics ported from ttsim src/riscv_impl.h (see ../NOTICE).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// (speed only) Where the engine's per-instruction loops are compiled: on arm64 (macOS) with their bodies inlined
// (rv32_run_step and the core's block, run_step_one, into Sim::run_hart's loop; Sim::tt_execute into
// Sim::run_thread's), the calls' entries and exits gone (the callee-saved registers saved and restored at each
// stepped RISC-V instruction, each Tensix instruction issued one by one); on x86 (Linux, clang-20) the inlined loops
// ran slower, so the calls stay. The values are the same either way (the same code);
// -DORRERY_LOOP_INLINE=0 / 1 at build time takes either form on any host.
#ifndef ORRERY_LOOP_INLINE
#if defined(__aarch64__)
#define ORRERY_LOOP_INLINE 1
#else
#define ORRERY_LOOP_INLINE 0
#endif
#endif
#if ORRERY_LOOP_INLINE
#define ORRERY_LOOP_BODY __attribute__((always_inline))
#else
#define ORRERY_LOOP_BODY
#endif

namespace orrery {

// The outcome of an access to anything outside the core's own registers and local memory.
//   Done:  the access happened.
//   Stall: the hardware cannot take it now (a full FIFO, an empty mailbox); the instruction is
//          retried later, as ttsim replays it.
//   Yield: the scheduler holds the core here (another agent must reach this time first); the
//          instruction is retried later with nothing changed.
enum class Acc : uint8_t { Done = 0, Stall = 1, Yield = 2 };

// What the last instruction was, for the cost table and the wait detection.
enum class Cls : uint8_t {
    Alu, Mul, Div, Branch, BranchTaken, Jump, LoadLocal, StoreLocal, Load, Store,
    LoadMmio, StoreMmio, Amo, Csr, Fence, Pause, Fp, Tti, Count
};
const char* cls_name(Cls c);

struct Hart;
struct ReadTrack;  // chip.h: the read tracking of a memory (orrery/reuse.py)

// The decode memo (orrery's own, not in ttsim): each instruction word decoded once, kept by its pc, and used again while
// L1 still holds the same word there. One per chip, shared by every core (they run the same firmware and kernels at
// the same addresses). An entry is used only when its word equals the word L1 holds at its pc now (read at every
// execution, as the plain path fetches it): a write to L1 (by a core, the NoC or the host) needs no notice, and two
// tiles with different code at one pc each find their own word (two entries a pc). Executing a memo entry does what
// executing the word does (rv32_step without the memo): same checks, same side effects in the same order.
struct DecOp {
    uint32_t inst;  // the word this was decoded from
    uint8_t k;      // what to do (rv32.cpp's kinds)
    uint8_t rd, rs1, rs2;
    uint32_t imm;   // the immediate, or what the word and its pc fix (a branch's or JAL's target, AUIPC's value)
    // the integer registers the word reads and writes for the pipeline timing (rv32.cpp pipe_regs: 0 for none), so that
    // pipe_issue's slow path in a block (pipe_issue_wait_r) needs no decode of the word; and 16 bytes an entry (a word's
    // entry at an index shifted, not multiplied by 12); speed only
    uint8_t pr1 = 0, pr2 = 0, prd = 0, pad = 0;
};
struct DecodeMemo {
    static constexpr uint32_t kPage = 4096, kWays = 2;
    static constexpr uint32_t kWayStride = kPage / 4;  // (a page's entries: way 0 of every word, then way 1)
    explicit DecodeMemo(uint32_t bytes) : pages((bytes + kPage - 1) / kPage) {}
    std::vector<std::unique_ptr<DecOp[]>> pages;  // per 4 KiB of L1: kWays entries a word, by way (made when first executed)
    uint64_t decodes = 0;                         // words decoded (entries made)
    DecOp* page(uint32_t p);
};
// Where a core last fetched: the L1 page's bytes and the memo's entries for it (base = the page's address; ~0: none).
// Only valid for the core's own tile and chip: a copy of a core (Tile::copy_state_from) starts afresh.
// track: that L1's read tracking when it is on (nullptr: off); a fetch through the memo reads the word from the page
// directly, so it logs the read itself, as fetch() does through SparseMem::rd32.
struct FetchCache {
    uint32_t base = ~0u;
    const uint8_t* l1 = nullptr;
    DecOp* ops = nullptr;
    ReadTrack* track = nullptr;
};

// Everything outside the core: L1, MMIO, the Tensix instruction FIFO. The tile implements it. (Hidden, as Tile: with
// the Makefile's -fwhole-program-vtables, LTO sees every implementation in the library and calls Tile's directly)
struct __attribute__((visibility("hidden"))) Bus {
    virtual ~Bus() = default;
    virtual uint32_t fetch(Hart& h, uint32_t pc) = 0;
    // size 1, 2 or 4; *value gets the zero-extended data
    virtual Acc load(Hart& h, uint32_t addr, unsigned size, uint32_t* value, bool* mmio) = 0;
    virtual Acc store(Hart& h, uint32_t addr, unsigned size, uint32_t value, bool* mmio) = 0;
    virtual Acc amo(Hart& h, uint32_t addr, uint32_t funct5, uint32_t src, uint32_t* old) = 0;
    virtual Acc tti(Hart& h, uint32_t tensix_word) = 0;
    // The bytes of the 4 KiB page of L1 holding pc when instructions are fetched from L1 there and the page exists
    // (stays at that address while it lives), else nullptr: the core then fetches through fetch(). *track gets that
    // memory's read tracking (nullptr: off), which a fetch from the page must log as fetch() would.
    virtual const uint8_t* code_page(Hart& h, uint32_t pc, ReadTrack** track) { return nullptr; }
    // (speed only) A load past local memory the bus took, with Hart::load_cont (rv32_run_step's block goes on past it
    // in place of stepping it): the engine's bookkeeping for it as for a stepped one, after its cost and pipeline
    // (h.cls Load or LoadMmio, h.mem_addr / mem_value as it left them)
    virtual void loaded(Hart& h) {}
};

// The core's pipeline timing (Timing::rv_lsu; from tt-isa-documentation's Baby RISC-V page). Off (Hart::pipe
// nullptr): every instruction holds the core for its class's cpi. On:
//  - an instruction enters EX1 when its source registers (and its destination: a write after a pending one waits)
//    are ready and the retire-order queue (rq entries, in order) has room;
//  - a load holds EX1 one cycle (cpi 1) and its result is ready lat_l1 (L1, L0 missed) or lat_local (the core's own
//    RAM) cycles after it entered; a multiply's result lat_mul after; other results when their cpi has passed;
//  - L1 stores go into a store queue: a store into the same 16-byte region as the queue's open group, starting within
//    4 bytes of the store before, joins it; any other opens a new group (the open one closes then) and the groups
//    drain to L1 in order, grp cycles each; at most sq groups are held (the store waits for room). A load from a region
//    still in the queue waits until the queue has drained; a fence waits for the queue and every pending result.
//  - optional (l0_lines > 0): the L0 data cache, l0_lines lines of l0_line_bytes, fully associative, replaced in turn:
//    an L1 load from a line held is ready l0_hit later (or when the line's fill lands, if later), else lat_l1 and the
//    line is filled; a store to a line held drops it; a fence or an atomic drops them all (the document: L0 is not
//    coherent with other writers, a fence or an atomic flushes it). The values are always L1's (orrery times, it does
//    not keep stale data).
//  - optional (inflight > 0): at most this many L1 loads missing L0 outstanding; another waits for the oldest.
//  - optional (ahead > 0, Timing::rv_load_ahead): an instruction other than a load issues only once every L1 load
//    missing L0 that came `ahead` or more instructions before it has its result (loads themselves only by inflight).
//  - optional (l1p, Timing::rv_l1_port): the tile's cores share one L1 port (RvL1Port): a load missing L0 holds it
//    lp_ld cycles when it issues, a store group's write lp_st cycles when it drains (lp_st + lp_rmw for a group not
//    filled: its read, merge and write), each at the first time from its own that the port is free; a load that found
//    it taken waits lp_wait cycles more; no load issues within lp_rmw_ld cycles of a not filled group's write start.
// The L1 port the cores of one tile share (Timing::rv_l1_port; a device bench:
// BRISC and NCRISC running the same load / store loop at once take 1.1-1.8x as long as either alone). Its holds, as
// intervals [s, e) kept by start (at most kN; those ended long before the request asking are let go): a request at t
// for len cycles takes the first free interval from t on.
struct RvL1Port {
    static constexpr uint32_t kN = 32;
    uint64_t s[kN] = {}, e[kN] = {};
    uint32_t n = 0;
    uint64_t ld_block = 0;  // (lp_rmw_ld: no load before this, a group not filled being read, merged and written)
    // the first time >= t with [time, time + len) free; held from then on
    uint64_t take(uint64_t t, uint32_t len) {
        if (!len) return t;
        uint32_t k = 0, w = 0;
        for (; k < n; k++)  // (let go of holds ended 256 cycles or more before t: no request comes from that far back)
            if (e[k] + 256 > t) s[w] = s[k], e[w] = e[k], w++;
        n = w;
        uint64_t at = t;
        uint32_t i = 0;
        for (; i < n; i++) {
            if (e[i] <= at) continue;
            if (s[i] >= at + len) break;
            at = e[i];
        }
        if (n == kN) {  // (full: the oldest goes; it ended before any later one starts or is at t's far back)
            for (uint32_t j = 1; j < n; j++) s[j - 1] = s[j], e[j - 1] = e[j];
            n--, i = i ? i - 1 : 0;
        }
        for (uint32_t j = n; j > i; j--) s[j] = s[j - 1], e[j] = e[j - 1];
        s[i] = at, e[i] = at + len, n++;
        return at;
    }
};
struct RvPipe {
    // (the fields every instruction reads, first: RvPipe::hz below, the count, the issue time)
    uint64_t hz = 0;
    uint32_t n = 0;            // instructions so far
    uint64_t issue_t = 0;      // when the instruction now executing entered EX1
    uint64_t last_ret = 0;
    uint32_t lat_l1 = 8, lat_local = 2, lat_mul = 2, rq = 8, grp = 5, sq = 4;
    RvL1Port* l1p = nullptr;   // (Timing::rv_l1_port: the tile's shared L1 port; nullptr: none; here, Sim::run_hart reads it
                               // at every run)
    // (the arrays an issue that hz does not let through reads, pipe_issue_op, right after the fields every
    // instruction reads: the lines a core's run touches first; speed only)
    uint64_t ready[32] = {};   // when each register's value is ready (x0: always 0)
    uint64_t ret[16] = {};     // the retire times of the last 16 instructions (ring, by n)
    uint32_t l0_lines = 0, l0_line_bytes = 16, l0_hit = 2, inflight = 0;
    uint32_t l0_tag[16] = {};    // line number + 1 (0: empty)
    uint64_t l0_ready[16] = {};  // when the line's fill lands
    uint32_t l0_next = 0;
    uint64_t miss_done[16] = {};  // the L1 misses' completions (ring, by miss_n)
    uint32_t miss_n = 0;
    // (Timing::rv_load_ahead: each L1 miss's position n, and the oldest miss a later instruction may still wait for)
    uint32_t miss_pos[16] = {};
    uint32_t ahead = 0, ahead_k = 0;
    uint32_t lat_ret = 0, rq_bypass = 0;  // (Timing::rv_load_retire / rv_load_rq_bypass)
    // (Timing::rv_load_retire_use: each instruction's own completion (ring, by n) and, for each register, the count n + 1
    // of the L1 load whose long hold its value still carries (0: none))
    uint32_t ret_use = 0;
    // (speed only) ret_use 1 or 2: the only ones that give a register a slot (rslot); with 3 / 4 / 5 every slot stays 0,
    // so pipe_ret_use finds none and own[] is never read: those steps are skipped (the same values)
    uint32_t ret_slot = 0;
    uint64_t own[16] = {};
    uint32_t rslot[32] = {};
    uint32_t ld_last_n = ~0u, grp_first = 0;  // (ret_use 2: the last held L1 load's n, its group's first)
    uint32_t hl_addr[4] = {};  // (ret_use 4 / 5: the last held loads' addresses + 1 and their holds' ends, ring)
    uint64_t hl_end[4] = {};
    uint32_t hl_n = 0;
    uint32_t cur_lat = 8;        // the latency of the load now executing
    // the store queue: the open group's region (~0: none), the words of it stored (mask of 4) and last store's
    // address; the closed groups' regions, words and drain ends (ring, by gn); the last group's drain end. A load
    // waits for the queue only if a word it reads is in a group not drained (the device: a load of the word just
    // stored waits, another word of the same 16-byte region does not), then st_ld more cycles (sq_word 0: the region)
    uint32_t open_region = ~0u, last_addr = 0;
    uint32_t open_mask = 0;
    uint32_t g_region[16] = {};
    uint8_t g_mask[16] = {};
    uint64_t g_end[16] = {};
    uint32_t sq_word = 0, st_ld = 0;
    uint32_t sq_drain_ld = 0;  // (Timing::rv_store_drain_load: any load waits for a drain it comes during)
    uint32_t lp_ld = 1, lp_st = 1, lp_rmw = 0, lp_wait = 0, lp_rmw_ld = 0;
    uint64_t g_close[16] = {};  // (sq_drain_ld: when each closed group was closed)
    // (Timing::rv_store_group_timeout: the open group closes by itself g_to cycles after its last store, g_to_open 1:
    // after its first; open_t / open_last: when it was opened / last stored to)
    uint32_t g_to = 0, g_to_open = 0;
    uint64_t open_t = 0, open_last = 0;
    uint32_t st_n = ~0u;  // (the count n of the last store: a store tried again keeps its group)
    uint32_t ld_n = ~0u;  // (the count n of the last load the store queue saw, and the time it gave it: a load tried
    uint64_t ld_t = 0;    // again after a yield or a stall waits as its first try did, whatever its time then)
    uint8_t g_to_closed[16] = {};
    uint32_t open_cnt = 0;  // (the stores in the open group)  // (each closed group: 1 if its timeout closed it)
    uint32_t gn = 0;
    uint64_t last_end = 0;
    // the load being tried (pipe_load): with late (Timing::rv_load_commit), its miss is recorded once it is done
    // (pipe_load_commit; a load tried again after a yield or a stall records one miss, not one a try)
    uint32_t late = 0;
    uint64_t pend_t = 0;
    bool pend_miss = false;
    // (speed only; hz, at the top) at least every value in ready[], ret[] and last_ret. Times only grow, so at a time t >= hz none of
    // them can hold an instruction back any more: pipe_issue then changes nothing, and an instruction whose result is
    // ready when it ends (rv32_pipe_done's default classes, t_after >= hz) need not record its ready time, retire
    // time or last_ret (each later time it is compared with is >= t_after, as the value it would record, and the value
    // left in its place is <= hz <= t_after): only its count (n, the retire queue's position) moves. The same
    // timing as recording them, with a few instructions in place of the decode and the ring updates.
};

// The core's instruction cache (Timing::rv_icache): tt-isa-documentation's Baby RISC-V
// page has "a little L0 instruction cache" per core, one 32-bit instruction a cycle; the Blackhole page gives no size,
// line, associativity or miss cost (the Wormhole one: B / T0 / T2 2 KiB, T1 / NC 512 bytes, 16-byte lines, the
// prefetcher off until software enables it, which tt-metal's firmware does not), and the firmware invalidates every
// core's cache before each program (tt-1xx/brisc.cc, RISCV_IC_INVALIDATE). Off (Hart::ic nullptr): every fetch is
// free. On: lines of 2^line_shift bytes in sets x ways, least recently used replaced; an instruction from a line not
// held costs miss cycles before it executes (added to the core's time), then the line is held.
// The branch predictor (Timing::rv_bp; orrery's own): a conditional branch whose
// direction it guesses wrong costs `miss` cycles more. mode 1: static, backward taken and forward not taken; mode 2:
// a 2-bit saturating counter a pc (entries: mask + 1, by pc / 4), first strongly not taken (0); mode 3 (from a
// device branch bench): a direct-mapped table of the branches last taken (entries
// mask + 1 by pc / 4, each holding its branch's pc): a branch whose pc is held is guessed taken, else not taken; a
// taken branch takes its entry (evicting another's), a branch not taken leaves its own; JAL goes through it as a
// branch always taken (Sim::run_hart). The device: every RISC alike, a guessed branch 1 cycle taken or not, a wrong
// guess 4 more, 256 entries (the loop of 256 taken sites 8 bytes apart misses every one, of 128 none). Off (nullptr),
// every taken branch costs cpi.branch_taken and a branch not taken cpi.branch.
struct RvBpred {
    // (the fields every branch reads first, together; then the tables)
    uint32_t mode = 1, miss = 0, mask = 63;
    uint32_t jalr = 0;       // (mode 3: a JALR's cycles more than cpi.jump, Timing::rv_bp_jalr)
    uint32_t ways = 1;       // (mode 3: entries a set, Timing::rv_bp_ways; a power of two up to the entries)
    uint64_t branches = 0, misses = 0;
    uint32_t tag[256] = {};  // (mode 3: the pc + 1 of the branch holding each entry, 0 none)
    uint8_t ctr[256] = {};
    // a jump (Cls::Jump) at pc: mode 3's extra cycles (a JAL through the table, always taken; a JALR `jalr`), else 0
    uint32_t jump(uint32_t pc, uint32_t inst) {
        if (mode != 3) return 0;
        return (inst & 0x7F) == 0x6F ? extra(pc, true, false) : jalr;
    }
    // a conditional branch at pc, taken or not, its target backward (<= pc) or not: the extra cycles (mode 3 with one
    // way inline, as the general code does it for one way; the rest out of line)
    [[gnu::always_inline]] uint32_t extra(uint32_t pc, bool taken, bool backward) {
        if (mode == 3 && ways == 1) [[likely]] {
            branches++;
            uint32_t& e = tag[(pc >> 2) & mask];
            const bool guess = e == pc + 1;
            if (taken) e = pc + 1;
            else if (guess) e = 0;
            if (guess == taken) return 0;
            misses++;
            return miss;
        }
        return extra_any(pc, taken, backward);
    }
    [[gnu::noinline]] uint32_t extra_any(uint32_t pc, bool taken, bool backward) {
        branches++;
        bool guess;
        if (mode == 3) {  // (ways entries a set, the most recently used first: mask + 1 entries in all)
            uint32_t* set = tag + (((pc >> 2) * ways) & mask);
            uint32_t w = 0;
            while (w < ways && set[w] != pc + 1) w++;
            guess = w < ways;
            if (taken) {  // to the front (from its place, or the last way's: the least recently used goes)
                for (uint32_t j = w < ways ? w : ways - 1; j > 0; j--) set[j] = set[j - 1];
                set[0] = pc + 1;
            } else if (guess) {
                for (uint32_t j = w; j + 1 < ways; j++) set[j] = set[j + 1];
                set[ways - 1] = 0;
            }
        } else if (mode == 2) {
            uint8_t& c = ctr[(pc >> 2) & mask];
            guess = c >= 2;
            c = taken ? uint8_t(c < 3 ? c + 1 : 3) : uint8_t(c ? c - 1 : 0);
        } else {
            guess = backward;
        }
        if (guess == taken) return 0;
        misses++;
        return miss;
    }
};

struct RvIcache {
    uint32_t sets = 32, ways = 4, line_shift = 4, miss = 0;
    // (Timing::rv_ic_fill, with rv_l1_port) a missed line's fill holds the tile's shared L1 port `fill_port` cycles, at the
    // first time from the miss that the port is free (the other cores' loads and store drains hold it too): the miss
    // costs that wait more; nullptr / 0: a miss costs `miss` whatever the port
    RvL1Port* l1p = nullptr;
    uint32_t fill_port = 0;
    // (with fill_port: the engine's ordering of the tile's L1 accesses for a missed line's fill, as for a load: gate
    // says whether an earlier event of the tile is still to come, so the core yields before the miss and takes the port
    // in time order with the other cores' loads and store drains; nullptr: no ordering)
    bool (*gate)(void* ctx, uint32_t id, uint64_t t) = nullptr;
    void* gctx = nullptr;
    uint32_t gid = 0;
    bool holds(uint32_t line) const {
        if (ways <= kDirect) {
            const uint32_t base = (set_mask ? line & set_mask : line % sets) * ways;
            for (uint32_t w = base; w < base + ways; w++)
                if (wy[w].tag == line + 1) return true;
            return false;
        }
        return find(line) != 0;
    }
    // (a missed line's fill whose turn has not come: the core yields, nothing changed)
    [[gnu::noinline]] bool fill_waits(uint32_t line, uint64_t t) const { return !holds(line) && gate(gctx, gid, t); }
    // (speed only, the same lines and victims) a set of at most kDirect ways is scanned directly: its held lines are
    // the ways with a tag (invalidate clears the tags of the sets, and the ways fill in order, so the empty ones are
    // the last), `where` and `fill` not kept. set_mask: sets - 1 when sets is a power of two (else 0: line % sets)
    static constexpr uint32_t kDirect = 8;
    uint32_t set_mask = 0;
    uint32_t last = ~0u;        // the line of the last fetch (held)
    uint32_t clock = 0;
    uint64_t misses = 0;
    // by set x ways + way: tag = line + 1 (a way at or past its set's fill: empty), age = last use (clock); side by
    // side, so a lookup of a set's ways reads one line (two arrays would be two lines a missed fetch; speed only)
    struct Way {
        uint32_t tag = 0, age = 0;
    } wy[256];
    // (speed only, the same lines and victims) the ways of each set filled since the last invalidate: a set's empty
    // ways are the last ones (they are filled in order, and only invalidate empties them), so the first empty way is
    // set x ways + fill; and the lines held by line (open addressing, slot + 1; 0: empty): a line not there is not held,
    // so a miss is found at once (no scan of the set's ways: 256 of them in a fully associative cache)
    uint16_t fill[256] = {};
    uint16_t where[512] = {};
    void invalidate() {
        if (ways <= kDirect) {
            for (uint32_t i = 0, e = std::min(sets * ways, 256u); i < e; i++) wy[i].tag = 0;
        } else {
            memset(fill, 0, sizeof(fill[0]) * std::min(sets, 256u));
            memset(where, 0, sizeof(where));
        }
        last = ~0u;
    }
    // a fetch from pc: the cycles it costs (0 or miss); the line just fetched again inline, any other out of line
    [[gnu::always_inline]] uint32_t fetch(uint32_t pc) {
        const uint32_t line = pc >> line_shift;
        return line == last ? 0 : fetch_line(line);
    }
    // the same, added to *t (a missed line's cost): the line just fetched again leaves *t alone, where *t += fetch()
    // read and wrote it at every instruction (speed only)
    [[gnu::always_inline]] void fetch_into(uint32_t pc, uint64_t* t) {
        const uint32_t line = pc >> line_shift;
        if (line != last) [[unlikely]] *t += fetch_line_at(line, *t);
    }
    // the same, false (nothing changed) when the line's fill must wait for the tile's earlier events (gate)
    [[gnu::always_inline]] bool fetch_ordered(uint32_t pc, uint64_t* t) {
        const uint32_t line = pc >> line_shift;
        if (line != last) [[unlikely]] {
            if (gate && fill_waits(line, *t)) return false;
            *t += fetch_line_at(line, *t);
        }
        return true;
    }
    // (0 .. 511; 8 lines in a row share a group of 8 slots, the groups spread by a hash: a core going through its code
    // line after line finds 8 lines' slots in one cache line of `where`, which a hash of each line spread over 16)
    static uint32_t home(uint32_t line) { return ((((line >> 3) * 0x9E3779B1u) >> 26) << 3) | (line & 7); }
    uint32_t find(uint32_t line) const {  // the line's slot + 1, 0 when not held
        for (uint32_t i = home(line);; i = (i + 1) & 511) {
            const uint32_t w = where[i];
            if (!w || wy[w - 1].tag == line + 1) return w;
        }
    }
    void forget(uint32_t slot) {  // (the line held in slot out of `where`: the entries after it moved back)
        uint32_t i = home(wy[slot].tag - 1);
        while (where[i] != slot + 1) i = (i + 1) & 511;
        for (uint32_t j = (i + 1) & 511; where[j]; j = (j + 1) & 511) {
            const uint32_t k = home(wy[where[j] - 1].tag - 1);
            if ((j > i && (k <= i || k > j)) || (j < i && k <= i && k > j)) {
                where[i] = where[j];
                i = j;
            }
        }
        where[i] = 0;
    }
    // (fetch_line, then a miss's wait for the shared L1 port: rv_ic_fill)
    [[gnu::noinline]] uint32_t fetch_line_at(uint32_t line, uint64_t t) {
        uint32_t c = fetch_line(line);
        if (c && l1p && fill_port) c += uint32_t(l1p->take(t, fill_port) - t);
        return c;
    }
    [[gnu::noinline]] uint32_t fetch_line(uint32_t line) {
        last = line;
        ++clock;
        if (ways <= kDirect) [[likely]] {  // (the set's ways directly: a hit, else the first empty way, else the LRU)
            const uint32_t base = (set_mask ? line & set_mask : line % sets) * ways;
            uint32_t v = base + ways;
            for (uint32_t w = base; w < base + ways; w++) {
                if (wy[w].tag == line + 1) {
                    wy[w].age = clock;
                    return 0;
                }
                if (!wy[w].tag && v == base + ways) v = w;
            }
            if (v == base + ways) {  // (the oldest age first, then its way: the ages are distinct)
                uint32_t m = wy[base].age;
                for (uint32_t w = base + 1; w < base + ways; w++) m = std::min(m, wy[w].age);
                v = base;
                while (wy[v].age != m) v++;
            }
            wy[v].tag = line + 1;
            wy[v].age = clock;
            misses++;
            return miss;
        }
        if (const uint32_t w = find(line)) {
            wy[w - 1].age = clock;
            return 0;
        }
        // a miss: an empty way first (the set's first), else the least recently used (the first of the oldest)
        const uint32_t set = line % sets, base = set * ways;
        uint32_t v;
        if (fill[set] < ways) {
            v = base + fill[set]++;
        } else {
            // (the oldest age first, a reduction the compiler vectorizes; then its way, the first that holds it: the
            // ages are distinct, each set at its own clock)
            uint32_t m = wy[base].age;
            for (uint32_t w = base + 1; w < base + ways; w++) m = std::min(m, wy[w].age);
            v = base;
            while (wy[v].age != m) v++;
            forget(v);
        }
        wy[v].tag = line + 1;
        wy[v].age = clock;
        uint32_t i = home(line);
        while (where[i]) i = (i + 1) & 511;
        where[i] = uint16_t(v + 1);
        misses++;
        return miss;
    }
};

// (64-byte aligned, the integer registers in the first two lines and the fields every run reads in the next three;
// the FP registers, which few kernels use, last: a core's run touches 5 lines of it, not 6 or 7; speed only)
struct alignas(64) Hart {
    uint32_t x[32] = {};
    uint32_t pc = 0;
    uint32_t cfg0 = 0;  // CSR 0x7C0, the chicken bits
    uint8_t* lmem = nullptr;  // the core's own data memory
    uint32_t lmem_base = 0xFFB00000u;
    uint32_t lmem_size = 0;
    Bus* bus = nullptr;
    uint32_t tile = 0;
    uint8_t id = 0;  // 0 BRISC, 1..3 TRISC0..2, 4 NCRISC
    uint64_t tt_tat4 = 0;  // (Timing::tt_push_q4: the push rate's theoretical arrival time, in quarter cycles)
    // filled by each step
    uint32_t inst = 0;
    Cls cls = Cls::Alu;
    uint32_t mem_addr = 0;  // address of the last load/store/amo
    uint32_t mem_value = 0;  // value loaded or stored
    uint64_t instret = 0;
    // the decode memo (nullptr: decode every instruction) and where this core last fetched
    DecodeMemo* memo = nullptr;
    FetchCache fc;
    // the pipeline timing's state (nullptr: off; the engine's, set before each run, with the core's time it moves)
    RvPipe* pipe = nullptr;
    uint64_t* tp = nullptr;
    // the instruction cache's state (nullptr: off; the engine's, set before each run); a miss adds to *tp
    RvIcache* ic = nullptr;
    // the branch predictor's state (nullptr: off; the engine's, set before each run)
    RvBpred* bp = nullptr;
    // the divider by operands (Timing::rv_div; nullptr: every divide costs cpi.div): {fast, min, base, per_bit};
    // a divide's cost then is div_cycles(), in place of cpi.div. div_a / div_b: the last divide's operands
    const uint32_t* div = nullptr;
    uint32_t div_a = 0, div_b = 0;
    // (speed only, the engine's, set before each run) a block goes on past a load past local memory the bus took
    // (Bus::loaded does the engine's bookkeeping for it in place); false: such a load is the stepped one
    bool load_cont = false;
    uint32_t f[32] = {};
};

// A divide's cycles by its operands (Hart::div = {fast, base, per4, max}), as measured on Blackhole (BRISC and
// NCRISC, 32 chips): by zero or one, and the signed -2^31 / -1, `fast` (2); otherwise
// base + per4 x floor((bits(|dividend|) - 1) / 4), at most `max` (6 + 4 a further 4 bits of the dividend, 33 from
// 29 bits: the documentation's "between six and 33 cycles ... dependent upon the magnitude of the dividend"). The
// divisor's size does not count (a 32-bit dividend by 2, by an 8 / 16 / 24 / 31-bit divisor: 33 each). div / rem
// alike; the signed ones by |dividend|.
inline uint32_t div_cycles(const uint32_t* d, uint32_t funct3, uint32_t a, uint32_t b) {
    const bool sgn = !(funct3 & 1);  // div (4), rem (6) signed; divu (5), remu (7) not
    if (b == 0 || b == 1 || (sgn && a == 0x80000000u && b == 0xFFFFFFFFu)) return d[0];
    const uint32_t m = sgn && int32_t(a) < 0 ? 0u - a : a;
    const uint32_t bits = m ? 32u - uint32_t(__builtin_clz(m)) : 1u;
    return std::min(d[3], d[1] + d[2] * ((bits - 1) / 4));
}

// With h.pipe: after an instruction has executed and its cost (cpi) was added to the core's time t_after, its
// result's ready time and its retirement (RvPipe). (Inline: an instruction of a default class ending at or past
// RvPipe::hz only counts, see there; anything else out of line.)
void rv32_pipe_done_any(Hart& h, uint64_t t_after);
[[gnu::always_inline]] inline void rv32_pipe_done(Hart& h, uint64_t t_after) {
    RvPipe& p = *h.pipe;
    switch (h.cls) {
        case Cls::Load: case Cls::Amo: case Cls::LoadLocal: case Cls::Mul: case Cls::Fence: break;
        default:
            if (t_after >= p.hz) [[likely]] {
                p.n++;
                return;
            }
            break;
    }
    rv32_pipe_done_any(h, t_after);
}

enum class Step : uint8_t { Ok = 0, Stall = 1, Yield = 2 };

// Executes one instruction at h.pc. On Stall or Yield nothing has changed (pc included).
Step rv32_step(Hart& h);

// Runs from h.pc, with the decode memo, the instructions that need nothing from the timing engine but their cost
// (at most `max` of them; *n gets how many), then one instruction as rv32_step does (*pc gets its pc) and returns its
// outcome. Per instruction of the first kind it does what rv32_step does, then adds cpi[its class] to *t, 1 to *count
// and, for a store to local memory, 1 to *effects (the engine's bookkeeping for them). That kind ends before the
// first instruction that may touch anything outside the core (a load or store not to local memory or misaligned,
// AMO, FP, CSR, fence, any word the memo hands to the plain path), a taken branch to an earlier pc or a JAL to
// an earlier pc with rd = x0 (the engine's wait detection looks at those), or a pc it cannot fetch from L1 directly.
// A TTI runs in the block when the bus takes it (as stepped: its cost, the pipeline, *count, *effects); when the bus
// holds it (yield, stall), the block ends with it as the stepped instruction.
// Without a memo it is rv32_step (*n = 0).
Step rv32_run_step(Hart& h, uint32_t max, const uint32_t* cpi, uint64_t* t, uint64_t* effects, uint64_t* count,
                   uint32_t* n, uint32_t* pc);

// A short disassembly, for traces and decoder tests.
std::string rv32_disasm(uint32_t inst, uint32_t pc);

// The FMA every F instruction uses on the BH baby RISCs (the SFPU's, not IEEE): ported from
// ttsim's sfpu_mad (BH branch).
uint32_t sfpu_mad(uint32_t a, uint32_t b, uint32_t c);

}  // namespace orrery
