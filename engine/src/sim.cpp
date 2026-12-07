// SPDX-License-Identifier: Apache-2.0
// orrery: the timing engine for one chip (see sim.h).
//
// The Tensix control semantics in tt_execute (when an UNPACR, a Matrix Unit instruction, STALLWAIT,
// SEMWAIT, ATGETM wait; what SEM*, CLEARDVALID, UNPACR(_NOP) and the Matrix Unit's clear_dvalid do to
// the Src valid bits, semaphores and mutexes; WRCFG / RDCFG / SETC16 / RMWCIB / CFGSHIFTMASK on the
// config) are ported from ttsim src/tensix.cpp (Apache-2.0, see NOTICE). What ttsim does at once, orrery
// does when the unit finishes (setting / clearing a Src bank's valid bit), and orrery adds what ttsim
// does not need: a unit busy for the instruction's cost, and STALLWAIT waiting for units to be idle.
#include "sim.h"

#include <pthread.h>
#include <unistd.h>  // (pread / pwrite: the DRISC log's spill file)
#if defined(__linux__)
#include <sched.h>
#endif
#include <chrono>

#include <typeinfo>

#include <cmath>

#include <algorithm>
#include <optional>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>

#include "orrery.h"
#include "tile_regs.h"

namespace orrery {

#if ORRERY_PAR
#if defined(__APPLE__) && defined(__aarch64__)
unsigned long g_hot_key = [] {
    pthread_key_t k;
    ORRERY_CHECK(pthread_key_create(&k, nullptr) == 0, "pthread_key_create");
    return (unsigned long)k;
}();
void Sim::tl_put(Hot* h) { pthread_setspecific(pthread_key_t(g_hot_key), h); }
#else
thread_local Sim::Hot* g_tl_hot = nullptr;
void Sim::tl_put(Hot* h) { g_tl_hot = h; }
#endif
#endif


struct CfgField {
    const char* name;
    uint16_t reg;
    uint8_t shift, size;
    bool thread;
};
#include "cfg_fields.inc"

namespace {
const CfgField* find_cfg_field(const char* name) {
    for (const CfgField& f : k_cfg_fields)
        if (!strcmp(f.name, name)) return &f;
    fail("Tensix config field %s is not in tensix_regs.json", name);
}

// Which unit an instruction occupies (the groups of ttsim's block_mask_holds).
TtUnit unit_of(uint32_t op, uint32_t inst) {
    if (op >= 0x08 && op <= 0x3F) return U_MATH;
    if (op == TT_OP_XMOV) return U_XMOV;
    if (op == TT_OP_PACR || op == TT_OP_PACR_SETREG || op == TT_OP_TBUFCMD) return U_PACK;
    if (op == TT_OP_UNPACR || op == TT_OP_UNPACR_NOP) return U_UNPACK0;  // tt_execute picks the unpacker from the fields
    if (op >= TT_OP_SFPLOAD && op <= 0x9F) return U_SFPU;
    if (op >= 0xA0 && op <= 0xA7) return U_SYNC;
    if (op >= 0xB0 && op <= 0xB9) return U_CFG;
    return U_THCON;
}
}  // namespace

// (dram_write_net_rdhold: this thread is issuing the reads a write's tail released, WqRelease: they are not held again)
static thread_local bool wq_releasing = false;

Timing::Timing() {
    for (auto& c : cpi) c = 1;
    cpi[size_t(Cls::Mul)] = 2;
    cpi[size_t(Cls::Div)] = 34;
    cpi[size_t(Cls::BranchTaken)] = 2;
    cpi[size_t(Cls::Jump)] = 2;
    cpi[size_t(Cls::Load)] = 7;
    cpi[size_t(Cls::LoadMmio)] = 6;
    cpi[size_t(Cls::Amo)] = 8;
    cpi[size_t(Cls::Pause)] = 8;
    for (uint32_t op = 0; op < 256; op++) {
        switch (unit_of(op, 0)) {
            case U_MATH: tt_cost[op] = 4; break;
            case U_SFPU: tt_cost[op] = 2; break;
            case U_UNPACK0: case U_UNPACK1: tt_cost[op] = 32; break;
            case U_PACK: tt_cost[op] = 32; break;
            default: tt_cost[op] = 1; break;
        }
    }
}

Sim::TtState::TtState() {
    std::fill(std::begin(sem_max), std::end(sem_max), 15);
    for (auto& v : thread_cfg) v.assign(256, 0);
}

Sim::Sim(Chip& c, const Timing& t) : chip(c), tm(t) {
    if (const char* e = getenv("ORRERY_TT_TRACE")) trace_tile_ = atoi(e);
    if (const char* e = getenv("ORRERY_TT_TRACE_SIM")) {  // (debug: only the n-th engine made in this process)
        static std::atomic<int> made{0};
        if (made++ != atoi(e)) trace_tile_ = -1;
    }
    if (const char* e = getenv("ORRERY_TT_AHEAD")) run_ahead_ = atoi(e) != 0;  // on unless ORRERY_TT_AHEAD=0
    if (const char* e = getenv("ORRERY_TT_CONT")) tt_cont_ = atoi(e) != 0;  // on unless ORRERY_TT_CONT=0
    if (const char* e = getenv("ORRERY_NOP_EVERY")) nop_every_ = strtoull(e, nullptr, 10);
    if (const char* e = getenv("ORRERY_SPLIT_RUN")) split_run_ = strtoull(e, nullptr, 10);
    if (const char* e = getenv("ORRERY_WS_DBG")) ws_dbg_ = atoi(e) != 0;  // (noc_write_sent_hold: each word on stderr)
    if (const char* e = getenv("ORRERY_LOOKAHEAD")) lookahead_ = atoi(e) != 0;  // on unless ORRERY_LOOKAHEAD=0
    tb_ = !(tm.rv_lsu && !tm.rv_load_commit);
    // (a load tried again counts its miss twice: the yields count, and a run's end makes one)
    if (tm.rv_lsu && !tm.rv_load_commit) order_broken = true;
    g0_global_ = tm.l1_write_net >= 2;  // (every G0 event holds every tile: g0_after)
    if (const char* e = getenv("ORRERY_TILE_BATCH")) tb_ = tb_ && atoi(e) != 0;  // on unless ORRERY_TILE_BATCH=0
#if ORRERY_PAR
    if (const char* e = getenv("ORRERY_TILE_GROUPS")) groups_ = std::max(1, atoi(e));
#endif
    if (const char* e = getenv("ORRERY_PUSH_AHEAD")) push_ahead_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_LOAD_CONT")) load_cont_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_MOPCFG_FREE")) mopcfg_free_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_TT_WAKE")) tt_wake_ = atoi(e);
    if (const char* e = getenv("ORRERY_PACK_RUN")) pack_run_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_DEST_PERIOD")) dest_period_ = atoi(e) != 0;
    size_t n = chip.tiles.size();
    dq_.resize(n + 2);
    g0t_.resize(n);
    teq_.resize(n);
    teq_t_.assign(n, ~0ull);
    live_t_.assign(n, ~0ull);
    live_k_.assign(n, ~0ull);
    q_.init(uint32_t(n * 5), uint32_t(n * kTtThreads));
    dom_g0_ = uint32_t(n);
    dom_g1_ = uint32_t(n + 1);
    look_ = lookahead_ ? uint64_t(tm.noc_issue) + tm.noc_hop : 0;
    unit_dl_[U_MATH] = tm.tt_done_math, unit_dl_[U_SFPU] = tm.tt_done_sfpu, unit_dl_[U_PACK] = tm.tt_done_pack;
    unit_dl_[U_UNPACK0] = unit_dl_[U_UNPACK1] = tm.tt_done_unpack;
    std::copy(tm.cpi, tm.cpi + size_t(Cls::Count), cpi_pipe_);
    cpi_pipe_[size_t(Cls::Load)] = cpi_pipe_[size_t(Cls::LoadLocal)] = cpi_pipe_[size_t(Cls::Mul)] = 1;
    push_ahead_t_.assign(n * kTtThreads, 0);
    mmio_seq_.resize(n);
    mmio_ld_.assign(n, {});
    ecount_.assign(n + 2, 0);  // (scope 0 global, 1 + tile, n + 1 the host's launches)
    harts_.resize(n * 5);
    rpc_.assign(n * 5, 0);
    if (tm.rv_icache) {  // (hart_config's geometry; only a power-of-two set count)
        static const uint32_t Timing::*const ic_bytes[5] = {&Timing::rv_ic_bytes_brisc, &Timing::rv_ic_bytes_trisc0,
                                                            &Timing::rv_ic_bytes_trisc1, &Timing::rv_ic_bytes_trisc2,
                                                            &Timing::rv_ic_bytes_ncrisc};
        const uint32_t lb = std::max(tm.rv_ic_line_bytes, 4u);
        for (uint32_t rv = 0; rv < 5; rv++) {
            const uint32_t lines = std::clamp(tm.*ic_bytes[rv] / lb, 1u, 256u);
            const uint32_t ways = tm.rv_ic_ways ? std::min(tm.rv_ic_ways, lines) : lines;
            const uint32_t sets = std::max(lines / ways, 1u);
            if (ways <= RvIcache::kDirect && std::has_single_bit(sets))
                pf_ic_[rv] = {uint32_t(std::countr_zero(std::bit_floor(lb))), sets - 1, ways};
        }
    }
    if (tm.rv_bp == 3 && std::bit_floor(std::clamp(tm.rv_bp_ways, 1u, 256u)) == 1)
        pf_bp_mask_ = std::bit_floor(std::clamp(tm.rv_bp_entries, 1u, 256u)) - 1;
    for (const PfIc& g : pf_ic_) pf_rpc_ = pf_rpc_ || g.mask;
    pf_rpc_ = pf_rpc_ || pf_bp_mask_;
    if (tm.rv_l1_port) l1port_.assign(n, RvL1Port{});
    pend_.assign(n, Pend{});
    pmin_.assign(n, 0);
    if (const char* e = getenv("ORRERY_PMIN_CHECK")) pmin_check_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_TURN_CHECK")) turn_check_ = atoi(e) != 0;
    tts_.resize(n);
    ports_.resize(n * chip.spec.nocs);
    dram_free_.assign(chip.dram.size(), 0);
    chan_wait_.assign(chip.dram.size(), {});
    wchan_.assign(chip.dram.size(), {});
    chan_sched_.assign(chip.dram.size(), 0);
    dma_live_.assign(chip.dram.size(), 0);
    wq_.assign(chip.dram.size(), {});
    dram_port_free_.assign(64 * 64, 0);
    link_free_.assign(size_t(chip.spec.nocs) * 2 * chip.spec.grid_x * chip.spec.grid_y, 0);
    link_run_s_.assign(link_free_.size(), 0), link_prun_s_.assign(link_free_.size(), 0), link_prun_e_.assign(link_free_.size(), 0);
    watch_.resize(n);
    watch_spare_.resize(n);
    watch_bits_.assign(n, WatchSum{});
    payload_.resize(n);
    diag_cbs_.resize(n);
    diag_running_.assign(n, 0);
    if (const char* e = getenv("ORRERY_DIAG_CB")) diag_cb_on_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_DIAG_MC")) diag_mc_mode_ = uint32_t(atoi(e));
    mc_open_.assign(size_t(n) * chip.spec.nocs, -1);
    diag_mcdr_init();
    if (const char* e = getenv("ORRERY_DIAG_PSEM")) diag_psem_on_ = atoi(e) != 0;
    psem_.resize(n);
    psem_own_.resize(n);
    psem_cur_.resize(n);
    pc_counts.resize(n * 5);
    pc_cycles.resize(n * 5);
    wait_loops.resize(n * 5);
    wait_pcs.resize(n * 5);
    recent_pcs.resize(n * 5);
    recent_n.assign(n * 5, 0);
    clock_pcs.resize(n * 5);
    wait_cycles.resize(n * 5);
    eth_tx_.resize(n);
    dma_free_.assign(n, 0);
    dma_active_.assign(n, 0);
    dma_next_.assign(n, {});
    chan_last_sp_.assign(chip.dram.size(), 0);
    for (auto& tp : chip.tiles) {
        tp->sim = this;
        for (uint32_t th = 0; th < kTtThreads; th++) tp->tt.th_[th].mop_buffer = tm.tt_mop_buffer;
        tp->tt.gate_fifo = tm.tt_gate_fifo;
    }
}

std::unique_ptr<Sim> Sim::clone_onto(Chip& c) const {
    auto s = std::make_unique<Sim>(c, tm);
    s->tb_ = tb_;  // (its queues as they are: the same form)
    s->stats = stats;
    s->log_noc = log_noc;
    if (log_noc & 2) s->drisc_log_.assign(c.tiles.size(), {});  // (a clone keeps its own DRISC log from here)
    s->count_pcs = count_pcs;
    s->pc_counts = pc_counts;
    s->pc_cycles = pc_cycles;
    s->wait_loops = wait_loops;
    s->wait_pcs = wait_pcs;
    s->recent_pcs = recent_pcs;
    s->recent_n = recent_n;
    s->clock_pcs = clock_pcs;
    s->wait_cycles = wait_cycles;
    s->trace = trace;
    s->trace_tx = trace_tx;
    s->q_ = q_;
    s->dq_ = dq_;
    s->g0t_ = g0t_;
    s->g0w_ = g0w_;
    s->teq_ = teq_;
    s->teq_t_ = teq_t_;
    s->live_t_ = live_t_;
    s->live_k_ = live_k_;
    s->ghosts_ = ghosts_;
    s->push_ahead_t_ = push_ahead_t_;
    s->H().seq = H().seq;
    s->eth_tx_ = eth_tx_;
    s->dma_free_ = dma_free_;
    s->dma_active_ = dma_active_;
    s->dma_next_ = dma_next_;
    s->chan_last_sp_ = chan_last_sp_;
    s->eth_out = eth_out;
    s->eth_seq = eth_seq;
    s->window_end = window_end;
    s->order_broken = order_broken;
    s->ecount_ = ecount_;
    s->mmio_seq_ = mmio_seq_;
    s->mmio_ld_ = mmio_ld_;
    s->nop_seed_ = s->nop_every_ != 0;
    s->H().now = H().now;
    s->H().cur_time = H().cur_time;
    s->harts_ = harts_;
    s->pend_ = pend_;
    s->pmin_ = pmin_;
    s->pmin_check_ = pmin_check_;
    s->turn_check_ = turn_check_;
    s->tts_ = tts_;
    s->ports_ = ports_;
    s->dram_free_ = dram_free_;
    s->dram_bank_free_ = dram_bank_free_;
    s->dram_bank_row_ = dram_bank_row_;
    s->dram_bank_act_ = dram_bank_act_;
    s->pw_tag_ = pw_tag_;
    s->pw_start_ = pw_start_;
    s->dram_slot_id_ = dram_slot_id_;
    s->dram_slot_used_ = dram_slot_used_;
    s->jit_bp_ = jit_bp_;
    s->dram_jit_carry_ = dram_jit_carry_;
    s->dram_frac_carry_ = dram_frac_carry_;
    s->dram_port_free_ = dram_port_free_;
    s->share_seen_ = share_seen_;
    s->share_free_ = share_free_;
    s->share_flows_ = share_flows_;
    s->dram_servers_ = dram_servers_;
    s->rflits_ = rflits_;
    s->rflits_free_ = rflits_free_;
    s->rnet_[0] = rnet_[0];
    s->rnet_[1] = rnet_[1];
    s->rend_q_ = rend_q_;
    s->rend_n_ = rend_n_;
    s->rend_np_ = rend_np_;
    s->l1net_[0] = l1net_[0];
    s->l1net_[1] = l1net_[1];
    s->l1pk_ = l1pk_;
    s->l1hot_ = l1hot_;
    s->l1pk_free_ = l1pk_free_;
    s->rend_busy_ = rend_busy_;
    s->rend_sched_ = rend_sched_;
    s->chan_wait_ = chan_wait_;
    s->chan_sched_ = chan_sched_;
    s->dma_live_ = dma_live_;
    s->wq_ = wq_;
    s->wqk_ = wqk_;
    s->wbuf_ = wbuf_;
    s->wchan_ = wchan_;
    s->rwrite_ = rwrite_;
    s->rtok_ = rtok_;
    s->wq_pending_ = wq_pending_;
    s->wq_nic_ = wq_nic_;
    s->wq_rdheld_ = wq_rdheld_;
    s->link_free_ = link_free_;
    s->link_free_resp_ = link_free_resp_;
    s->link_last_ser_ = link_last_ser_;
    s->link_last_ser_resp_ = link_last_ser_resp_;
    s->link_bs_ = link_bs_;
    s->link_bs_resp_ = link_bs_resp_;
    s->link_ser_free_ = link_ser_free_;
    s->link_run_s_ = link_run_s_;
    s->link_prun_s_ = link_prun_s_;
    s->link_prun_e_ = link_prun_e_;
    s->link_win_used_ = link_win_used_;
    s->link_win_idx_ = link_win_idx_;
    s->link_port_free_ = link_port_free_;
    s->effects_ = effects_;
    s->free_effects_ = free_effects_;
    s->watch_ = watch_;
    s->watch_bits_ = watch_bits_;
    s->payload_ = payload_;
    s->readonly_ = readonly_;
    s->diag_cbs_ = diag_cbs_;
    s->diag_running_ = diag_running_;
    s->diag_cb_on_ = diag_cb_on_;
    s->diag_mc_mode_ = diag_mc_mode_;
    s->diag_mcdr_on_ = diag_mcdr_on_;  // (its own counts from here: a clone runs on from a snapshot)
    s->diag_psem_on_ = diag_psem_on_;
    s->go_words = go_words;
    s->psem_ = psem_;
    s->psem_own_ = psem_own_;
    s->psem_cur_ = psem_cur_;
    s->psem_marked_ = psem_marked_;
    return s;
}

Sim::~Sim() {
    if (drisc_fd_ >= 0) close(drisc_fd_);
    if (!link_bytes_.empty()) {  // (ORRERY_LINK_BYTES: noc dim y x bytes, a line a link that carried any; diagnostics)
        if (FILE* f = fopen(getenv("ORRERY_LINK_BYTES"), "a")) {
            const size_t gx = chip.spec.grid_x, gy = chip.spec.grid_y;
            for (size_t li = 0; li < link_bytes_.size(); li++)
                if (link_bytes_[li]) fprintf(f, "%zu %zu %zu %zu %llu\n", li / (2 * gy * gx), li / (gy * gx) % 2, li / gx % gy, li % gx, (unsigned long long)link_bytes_[li]);
            fprintf(f, "end\n");
            fclose(f);
        }
    }
#if ORRERY_PAR
    if (par_windows_)
        fprintf(stderr, "ORRERY_PAR_STATS: windows %llu (cycles a window %.1f), parallel %.3f s %llu events (the busiest group's summed %llu), serial %.3f s %llu events; worker 0 ran %.3f s %llu events, waited %.3f s; serial by kind core %llu thread %llu effect %llu\n",
                (unsigned long long)par_windows_, double(par_win_cycles_) / par_windows_, par_par_ns_ / 1e9,
                (unsigned long long)par_par_ev_, (unsigned long long)par_max_ev_, par_ser_ns_ / 1e9, (unsigned long long)par_ser_ev_, par_own_ns_ / 1e9,
                (unsigned long long)par_own_ev_, par_wait_ns_ / 1e9, (unsigned long long)par_ser_kind_[0],
                (unsigned long long)par_ser_kind_[1], (unsigned long long)par_ser_kind_[2]);
    wquit_ = true;
    wgen_++;
    wgen_.notify_all();
    for (auto& t : wthreads_) t.join();
#endif
    for (auto& tp : chip.tiles) tp->sim = nullptr;
}

void Sim::add_payload_range(uint32_t tile, uint32_t lo, uint32_t hi) {
    if (hi == 0xFFFFFFFFu) [[unlikely]] return psem_own_add_(tile, lo);  // (a marker: an argument word, not a range)
    payload_[tile].push_back({lo, hi});
}

void Sim::psem_own_add_(uint32_t tile, uint32_t word) {
    psem_marked_ = true;
    auto& o = psem_own_[tile];
    if (std::find(o.begin(), o.end(), word) == o.end()) o.push_back(word);
}
void Sim::add_readonly_range(uint32_t lo, uint32_t hi) { readonly_.push_back({lo, hi}); }

uint64_t Sim::l1_cal(size_t tile, uint64_t from, uint64_t bytes, uint64_t R) {
    // (a core's L1 calendar: 16-cycle slots of 16 R bytes each, the bytes into the room left from `from` on; the end
    // where the last byte goes)
    const uint64_t cap = 16 * R;
    if (l1_slot_id_.empty()) {
        l1_slot_id_.assign(size_t(chip.tiles.size()) * L1_SLOTS, ~0ull);
        l1_slot_used_.assign(size_t(chip.tiles.size()) * L1_SLOTS, 0);
    }
    uint64_t left = bytes, b = from / 16, end = from;
    for (bool first = true; left; ++b, first = false) {
        const size_t k = tile * L1_SLOTS + size_t(b % L1_SLOTS);
        if (l1_slot_id_[k] != b) l1_slot_id_[k] = b, l1_slot_used_[k] = 0;  // (a slot not booked yet: empty)
        const uint64_t used = l1_slot_used_[k];
        const uint64_t span = first ? (b + 1) * 16 - from : 16;  // (the first slot from `from` on only)
        const uint64_t room = std::min(span * R, cap > used ? cap - used : 0);
        const uint64_t take = std::min(left, room);
        if (!take) continue;
        l1_slot_used_[k] = uint32_t(used + take);
        left -= take;
        // (the slot's bytes, the others' first, done at its start + their time; at least this booking's own time)
        end = std::max(b * 16 + (used + take + R - 1) / R, (first ? from : b * 16) + (take + R - 1) / R);
    }
    return end;
}

uint64_t Sim::l1_book(NocPort& p, uint64_t from, uint64_t n, uint32_t len, bool in) {
    const size_t i = size_t(&p - ports_.data()), base = i - i % chip.spec.nocs, tile = base / chip.spec.nocs;
    if (tm.noc_l1_shared == 1) {  // (one side a core: the NoC 0 port holds it)
        uint64_t& lf = ports_[base].l1_free;
        lf = std::max(from, lf) + n;
        return lf;
    }
    if (tm.noc_l1_shared == 2 && n) return l1_cal(tile, from, n * tm.noc_port_l1_bytes, tm.noc_port_l1_bytes);
    const uint64_t s = std::max(from, p.l1_free);
    p.l1_free = s + n;
    if (tm.noc_l1_shared == 3 && in && len && tm.noc_l1_write_bytes)  // (and the core's write side, both NoCs)
        return std::max(p.l1_free, l1_cal(tile, from, len, tm.noc_l1_write_bytes));
    return p.l1_free;
}

bool Sim::payload(uint32_t tile, uint64_t addr, uint32_t n) const {
    // a transfer of at most 16 bytes (one L1 granule) always carries its data: those are control words (a count, a
    // flag, a semaphore value set by a plain write rather than an atomic, often into a word of a CB: fc_ksplit's fk_x
    // waits on the slice cores' counts written into its CB_XF words), never a tensor's bytes (a NoC write under 16
    // bytes needs matching offsets; tiles and rows move in larger pieces). Without it a timing run (keep_payload off)
    // dropped them and the waiting kernel never moved (in a captured 32-chip decode step: fc_ksplit, 99 cores not DONE)
    if (chip.keep_payload || n <= 16) return false;
    for (auto [lo, hi] : payload_[tile])
        if (addr >= lo && addr + n <= hi) return true;
    return false;
}

// ---------------------------------------------------------------- the event queue

uint32_t Sim::domain_of(uint32_t kind, uint32_t id) const {
    switch (kind) {
        case EV_HART: return id / 5;
        case EV_THREAD: return id / kTtThreads;
        case EV_TILE: return id / 4;
        default: return effects_[id].dom;
    }
}

// (every event in q_, as without the tile batches: when the timing's results may depend on the events pending, tb_)
void Sim::push(uint64_t t, uint32_t kind, uint32_t id) {
    if (tb_) [[likely]] {
        // A core's or a thread's event of the tile whose batch runs (a yield, a thread's next turn: most pushes): what
        // push_tb does for it, here (its time is in pend_ already; q_ gets the tile's entry at the batch's end)
        if (kind == EV_HART || kind == EV_THREAD) {
            const uint32_t dom = kind == EV_HART ? id / 5 : id / kTtThreads;
            if (dom == H().cur_tile && !(id >> 30)) [[likely]] {
                H().seq++;
                const uint64_t k = (kind == EV_HART ? kClassHart : kClassThread) | id;
                if (t < H().hz_t || (t == H().hz_t && k < H().hz_k)) H().hz_t = t, H().hz_k = k;
                ORRERY_CHECK(!look_ || dom == H().cur_dom || dom == dom_g1_ || H().cur_dom == ~0u ||
                               t >= H().cur_time + (H().cur_dom == dom_g0_ ? 0 : look_),
                           "lookahead: an event in domain %u at %llu from domain %u at %llu", dom,
                           (unsigned long long)t, H().cur_dom, (unsigned long long)H().cur_time);
                return;
            }
        }
        return push_tb(t, kind, id);
    }
    ORRERY_CHECK(!(id >> 30), "event id %u out of range", id);
    H().seq++;
    const uint64_t k = kind == EV_EFFECT ? (effects_[id].key != ~0ull ? effects_[id].key
                                            : (uint64_t(H().escope) << 40) | ecount_[H().escope]++)
                       : kind == EV_TILE ? kClassTile | id : kind == EV_THREAD ? kClassThread | id : kClassHart | id;
    q_.push(t, k, (kind << 30) | id);
    // (the earliest pending event as a core's ordered step sees it, kept up to date: a core's pushes and stores run
    // inside its blocks (rv32_run_step), and an ordered step may follow them in the same block; nothing is taken
    // from the queue during a step, so the earliest is the one before or this one)
    if (t < H().hz_t || (t == H().hz_t && k < H().hz_k)) H().hz_t = t, H().hz_k = k;
    if (!look_) return;  // (the domains are only for lookahead)
    const uint32_t dom = domain_of(kind, id);
    // (lookahead: what a step makes outside its own domain may not land sooner than the steps there may have run)
    ORRERY_CHECK(dom == H().cur_dom || dom == dom_g1_ || H().cur_dom == ~0u ||
                   t >= H().cur_time + (H().cur_dom == dom_g0_ ? 0 : look_),
               "lookahead: an event in domain %u at %llu from domain %u at %llu", dom, (unsigned long long)t, H().cur_dom,
               (unsigned long long)H().cur_time);
    if (kind == EV_EFFECT && dom != dom_g1_) {
        if (dom < dom_g0_) teq_push(dom, {t, k, id});  // (a tile's: as with tile batches, must_wait_local reads them)
        else dq_[dom].push({t, k}), g0_push(t, k, id);
    }
}

[[gnu::noinline]] void Sim::push_tb(uint64_t t, uint32_t kind, uint32_t id) {
    ORRERY_CHECK(!(id >> 30), "event id %u out of range", id);
#if ORRERY_PAR
    Hot* wp = tl_get();
    if (wp && wp->owner != this) wp = nullptr;
    // (a worker's effect key counted in scope 0 would depend on the order of all the scope's steps)
    ORRERY_CHECK(!wp || kind != EV_EFFECT || effects_[id].key != ~0ull || H().escope != 0,
               "tile groups: a tile-local step made an effect counted in the global scope");
#endif
    H().seq++;
    const uint64_t k = kind == EV_EFFECT ? (effects_[id].key != ~0ull ? effects_[id].key
                                            : (uint64_t(H().escope) << 40) | ecount_[H().escope]++)
                       : kind == EV_TILE ? kClassTile | id : kind == EV_THREAD ? kClassThread | id : kClassHart | id;
    // (the earliest pending event as a core's ordered step sees it, kept up to date: a core's pushes and stores run
    // inside its blocks (rv32_run_step), and an ordered step may follow them in the same block; nothing is taken
    // from the queue during a step, so the earliest is the one before or this one)
    if (t < H().hz_t || (t == H().hz_t && k < H().hz_k)) H().hz_t = t, H().hz_k = k;
    const uint32_t dom = domain_of(kind, id);
    // (lookahead: what a step makes outside its own domain may not land sooner than the steps there may have run)
    ORRERY_CHECK(!look_ || dom == H().cur_dom || dom == dom_g1_ || H().cur_dom == ~0u ||
                   t >= H().cur_time + (H().cur_dom == dom_g0_ ? 0 : look_),
               "lookahead: an event in domain %u at %llu from domain %u at %llu", dom, (unsigned long long)t, H().cur_dom,
               (unsigned long long)H().cur_time);
#if ORRERY_PAR
    if (wp && dom != H().cur_tile) return wp->out.push_back({t, k, kind, id});  // (another tile's or G0 / G1)
#endif
    if (dom < dom_g0_) {  // a tile's: kept with the tile (a core's or a thread's time is in pend_ already)
        if (kind == EV_EFFECT) teq_push(dom, {t, k, id});
        // (q_ gets an entry only when this is now the tile's earliest; the running batch's tile gets one at its end)
        if (dom != H().cur_tile && (t < live_t_[dom] || (t == live_t_[dom] && k < live_k_[dom]))) {
            live_t_[dom] = t, live_k_[dom] = k;
            q_.push(t, k, kind == EV_EFFECT ? (uint32_t(EV_TILE) << 30) | dom : (kind << 30) | id);
        }
        return;
    }
    q_.push(t, k, (kind << 30) | id);
#if ORRERY_PAR
    if (groups_ > 1 && kind == EV_EFFECT && dom == dom_g1_ && dram_write_eff(id)) dramw_.insert(t);
#endif
    if (look_ && dom == dom_g0_) {
        dq_[dom].push({t, k});
        g0_push(t, k, id);
#if ORRERY_PAR
        if (groups_ > 1 && kind == EV_EFFECT) g0set_.insert({t, id});
#endif
    }
}

bool Sim::g0_two(uint32_t id, uint32_t* a, uint32_t* b) const {
    const Effect& ef = effects_[id];
    if (ef.kind != Effect::NocData || (ef.x.kind != NocTxn::Read && ef.x.kind != NocTxn::Atomic)) return false;
    const Tile* ft = chip.tile_at(ef.a);
    if (!ft) return false;
    *a = ef.tile, *b = ft->id;
    return true;
}

void Sim::g0_push(uint64_t t, uint64_t k, uint32_t id) {
    uint32_t a, b;
    if (g0_two(id, &a, &b)) g0t_[a].push({t, k}), g0t_[b].push({t, k});
    else g0w_.push({t, k});
}

void Sim::g0_pop(uint64_t t, uint64_t k, uint32_t id) {
    // (the event taken, key (t, k), is the earliest of all: the earliest of each heap it is in)
    uint32_t a, b;
    const std::pair<uint64_t, uint64_t> key{t, k};
    if (g0_two(id, &a, &b)) {
        ORRERY_CHECK(!g0t_[a].empty() && g0t_[a].top() == key && !g0t_[b].empty() && g0t_[b].top() == key,
                   "G0 by tile: effect %u at %llu not first at tiles %u / %u", id, (unsigned long long)t, a, b);
        g0t_[a].pop(), g0t_[b].pop();
    } else {
        ORRERY_CHECK(!g0w_.empty() && g0w_.top() == key, "G0: effect %u at %llu not first", id, (unsigned long long)t);
        g0w_.pop();
    }
}

void Sim::tile_min(uint32_t tile, uint64_t* t, uint64_t* k, uint32_t* ki) const {
    // (at one time an effect's key (class 0) comes first, then the cores (class 2), then the threads (class 3), each
    // class in index order: the earliest slot of pend_ kept (pend_min), then the tile's effects)
    uint64_t bt;
    const uint32_t br = pend_min(tile, &bt);
    if (const uint64_t et = teq_t_[tile]; et <= bt && et != ~0ull) {
        const TEnt& e = teq_[tile].top();
        *t = e.t, *k = e.k, *ki = (uint32_t(EV_EFFECT) << 30) | e.id;
        return;
    }
    if (bt == ~0ull) {
        *t = ~0ull, *k = ~0ull, *ki = 0;
        return;
    }
    if (br < 5) {
        const uint32_t h = tile * 5 + br;
        *t = bt, *k = kClassHart | h, *ki = (uint32_t(EV_HART) << 30) | h;
    } else {
        const uint32_t j = tile * kTtThreads + (br - 5);
        *t = bt, *k = kClassThread | j, *ki = (uint32_t(EV_THREAD) << 30) | j;
    }
}

void Sim::tile_enqueue(uint32_t tile) {
    uint64_t t, k;
    uint32_t ki;
    tile_min(tile, &t, &k, &ki);
    live_t_[tile] = t, live_k_[tile] = k;
    if (t == ~0ull) return;
    const uint32_t kind = ki >> 30;
    q_.push(t, k, kind == EV_EFFECT ? (uint32_t(EV_TILE) << 30) | tile : ki);
}

void Sim::tile_batch_off() {
    order_broken = true;
    if (!tb_) return;
    ORRERY_CHECK(H().cur_tile == ~0u, "tile_batch_off during a run");
    // q_ less its tiles' entries (the global effects stay; their keys are kept, effects_[e].key is not needed)
    std::vector<std::array<uint64_t, 3>> keep;
    uint64_t t, k;
    uint32_t ki;
    while (q_.pop_next(~0ull, &t, &k, &ki))
        if ((ki >> 30) == EV_EFFECT) keep.push_back({t, k, ki});
    q_ = EvQueue();
    q_.init(uint32_t(chip.tiles.size() * 5), uint32_t(chip.tiles.size() * kTtThreads));
    tb_ = false;
    for (const auto& e : keep) q_.push(e[0], e[1], uint32_t(e[2]));
    // each tile's events, as push holds them without the batches
    for (uint32_t tile = 0; tile < chip.tiles.size(); tile++) {
        for (uint32_t r = 0; r < 5; r++)
            if (hq(tile * 5 + r) != ~0ull) q_.push(hq(tile * 5 + r), kClassHart | (tile * 5 + r), (uint32_t(EV_HART) << 30) | (tile * 5 + r));
        for (uint32_t th = 0; th < kTtThreads; th++) {
            const uint32_t j = tile * kTtThreads + th;
            if (tq(tile, th) != ~0ull) q_.push(tq(tile, th), kClassThread | j, (uint32_t(EV_THREAD) << 30) | j);
        }
        // (its effects stay in teq_ too: must_wait_local reads them there in both forms)
        std::vector<TEnt> es;
        for (auto h = teq_[tile]; !h.empty(); h.pop()) es.push_back(h.top());
        for (const TEnt& e : es) q_.push(e.t, e.k, (uint32_t(EV_EFFECT) << 30) | e.id);
        live_t_[tile] = live_k_[tile] = ~0ull;
    }
    // the stale events key order would still hold (they do nothing; they count in the engine's time): as a core's
    // event that is stale when taken (or the same as that core's own, if it is due then)
    while (!ghosts_.empty()) {
        q_.push(ghosts_.top(), kClassHart | 0, uint32_t(EV_HART) << 30);
        ghosts_.pop();
    }
}

// (a tile's effect may go ahead of the earlier events elsewhere only when it touches nothing but the tile: not when it
// reads or writes DRAM's contents, which a write in G1 (or through another endpoint of the channel) also touches)
bool Sim::effect_strict(uint32_t e) const {
    const Effect& ef = effects_[e];
    // a DMA landing; (dram_write_net_rdhold) a write's tail went in, and the reads held behind it go now: noc_issue, the
    // global step a NoC command is (the request network, the DRAM channels, the ports' and the global scope's effects),
    // so in key order as that command's. Ahead of its turn its issue came before or after the global steps elsewhere as
    // the tile's batch ran ahead: where a run ended changed the values (a run split in two passes).
    // (WqRelease as strict as a DMA landing, in one compare: effect_strict's control flow as its PGO profile has it)
    if (strict_as_dma(ef.kind) == Effect::DmaDone) return true;
    // (a write into a done word: the done words' writes in their order, as a core's store to one, Sim::order)
    if (ef.kind == Effect::EthLand) return touches_done(ef.a, ef.b ? 4 : uint32_t(ef.data.size()));
    if (ef.kind != Effect::NocData) return false;
    if (ef.x.kind != NocTxn::Read && touches_done(ef.x.far_addr, ef.x.kind == NocTxn::InlineWrite || ef.x.kind == NocTxn::Atomic ? 4 : ef.x.len))
        return true;
    if (ef.x.kind == NocTxn::Read && touches_done(ef.x.local_addr, ef.x.len)) return true;
    if (ef.x.kind == NocTxn::Read && chip.tile_at(ef.a) && chip.tile_at(ef.a)->id == ef.tile) return false;  // own L1
    if (chip.coord_kind_q(ef.a).first != 'D') return false;
    uint64_t off;
    return !const_cast<Chip&>(chip).drisc_l1(ef.a, ef.x.far_addr, &off);
}

#if ORRERY_PAR
// (tile groups: a NoC write's data into DRAM's contents (G1), and a NoC read from DRAM's contents into the issuer)
bool Sim::dram_write_eff(uint32_t e) const {
    const Effect& ef = effects_[e];
    return ef.kind == Effect::NocData && ef.x.kind != NocTxn::Read && chip.coord_kind_q(ef.a).first == 'D';
}
bool Sim::dram_read_eff(uint32_t e) const {
    const Effect& ef = effects_[e];
    return ef.kind == Effect::NocData && ef.x.kind == NocTxn::Read && !chip.n_drisc &&
           chip.coord_kind_q(ef.a).first == 'D' && !touches_done(ef.x.local_addr, ef.x.len);
}
#endif

uint32_t Sim::new_effect() {
#if ORRERY_PAR
    if (Hot* p = tl_get(); p && p->owner == this) {  // (a worker: its own slots, else one more under the lock)
        uint32_t e;
        if (!p->eff_free.empty()) {
            e = p->eff_free.back();
            p->eff_free.pop_back();
        } else {
            std::lock_guard<std::mutex> lock(eff_mu_);
            // (room reserved before the phase: effects_ never moves while workers read it)
            ORRERY_CHECK(effects_.size() < effects_.capacity(), "tile groups: the effects' room reserved ran out");
            effects_.emplace_back();
            e = uint32_t(effects_.size() - 1);
        }
        effects_[e].key = ~0ull;
        return e;
    }
#endif
    if (!free_effects_.empty()) {
        uint32_t e = free_effects_.back();
        free_effects_.pop_back();
        effects_[e].key = ~0ull;
        if (trace_tx) [[unlikely]] effects_[e].tx = H().cur_tx;
        return e;
    }
    effects_.emplace_back();
    if (trace_tx) [[unlikely]] effects_.back().tx = H().cur_tx;
    return uint32_t(effects_.size() - 1);
}

void Sim::schedule_effect(uint64_t t, uint32_t e) {
    Effect& ef = effects_[e];
    switch (ef.kind) {
        case Effect::NocCounter: case Effect::Valid: case Effect::CmdFree: case Effect::WqRelease: ef.dom = ef.tile; break;
        case Effect::NocData: {
            const Tile* ft = chip.tile_at(ef.a);
            switch (ef.x.kind) {
                case NocTxn::Write: case NocTxn::InlineWrite: case NocTxn::Multicast:
                    ef.dom = ft ? ft->id : dom_g1_;
                    break;
                case NocTxn::Read: ef.dom = !ft || ft->id == ef.tile ? ef.tile : dom_g0_; break;
                case NocTxn::Atomic: ef.dom = ft && (ef.x.posted || ft->id == ef.tile) ? ft->id : dom_g0_; break;
                default: ef.dom = dom_g0_; break;
            }
            break;
        }
        case Effect::EthLand: case Effect::EthTxDone: ef.dom = ef.tile; break;  // (its Ethernet tile)
        case Effect::DmaDone: ef.dom = ef.tile; break;                          // (its DRAM tile)
        case Effect::Nop: case Effect::HostWrite: ef.dom = dom_g0_; break;     // (the host writes many tiles)
        default: ef.dom = dom_g1_; break;  // DramServe, ReqTick, CapRelease
    }
    push(t, EV_EFFECT, e);
}

void Sim::wake_hart(uint32_t tile, uint32_t rv, uint64_t t) {
    uint32_t i = tile * 5 + rv;
    HartInfo& hi = harts_[i];
    hi = HartInfo();
    hi.t = t;
    hi.state = HartInfo::Ready;
    if (hq(i) != t) ghost(hq(i));
    hq_set(i, t);
    push(t, EV_HART, i);
}

uint64_t Sim::run(uint64_t until, const std::function<bool()>& stop, uint64_t max_events) {
    // tt_scale_*: each tile's percent, from the timing (fixed once the engine runs)
    // (made again only when the timing's tt_scale_* or the tiles changed: a system runs every chip once a window, and
    // this walk read every tile)
    const uint64_t key[4] = {tm.tt_scale_xmask, tm.tt_scale_pct, tm.tt_scale2_xmask, tm.tt_scale2_pct};
    if (tt_pct_.size() != chip.tiles.size() || memcmp(key, tt_pct_key_, sizeof(key))) {
        memcpy(tt_pct_key_, key, sizeof(key));
        tt_pct_.resize(chip.tiles.size());
        for (size_t i = 0; i < chip.tiles.size(); i++) tt_pct_[i] = tt_scale_of(chip.tiles[i]->phys_coord());
    }
    H().barrier = until;
    running_ = true;
    struct Off {
        bool& b;
        ~Off() { b = false; }
    } running_off{running_};  // (also when the run throws)
    if (nop_seed_) {  // (the order rule's test: ORRERY_NOP_EVERY)
        nop_seed_ = false;
        H().escope = 0;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::Nop;
        schedule_effect(H().now + nop_every_, e);
    }
#if ORRERY_PAR
    // (tile groups: not with the traces, the read tracking, an event count or tt_scale / chip_jitter's carries)
    if (groups_ > 1 && tb_ && look_ && max_events == ~0ull && !trace && !(log_noc & 1) && !count_pcs && !trace_tx &&
        !chip.tracking && tm.tt_scale_pct == 100 && tm.tt_scale2_pct == 100 && !tm.chip_jitter && !tm.chip_jitter_static)
        return run_par(until, stop);
#endif
    if (split_run_ && max_events == ~0ull) [[unlikely]] {  // (ORRERY_SPLIT_RUN: the order rule's check)
        // (stop() asked after the run's first event and after each event that wrote a done word, as one run asks it:
        // a piece's own first event does not ask again)
        uint64_t seen = ~0ull;
        const std::function<bool()> st = [&] {
            if (done_writes == seen) return false;
            seen = done_writes;
            return stop();
        };
        uint64_t from = H().now;
        for (;;) {
            const uint64_t ne = next_event();
            if (ne == ~0ull || ne >= until) break;
            const uint64_t u = std::min(until - 1, std::max(from, ne) + split_run_ - 1);
            H().barrier = u;
            const uint64_t r = tb_ ? run_tb(u, stop ? st : nullptr, max_events) : run_q(u, stop ? st : nullptr, max_events);
            if (stopped_) return r;
            from = u + 1;
        }
        H().barrier = until;
        if (stop) {
            const uint64_t r = tb_ ? run_tb(until, st, max_events) : run_q(until, st, max_events);
            return r;
        }
    }
    return tb_ ? run_tb(until, stop, max_events) : run_q(until, stop, max_events);
}

// (every event in q_, in key order, as without the tile batches: !tb_)
uint64_t Sim::run_q(uint64_t until, const std::function<bool()>& stop, uint64_t max_events) {
    uint64_t et, ek;
    uint32_t ki;
    uint64_t stop_seen = ~0ull;
    stopped_ = false;
    while (q_.pop_next(until, &et, &ek, &ki)) {
        const uint32_t kind = ki >> 30, id = ki & ((1u << 30) - 1);
        // the earliest pending event once this one is out (an ordered step's view, H().hz_t / H().hz_k): nothing else is
        // taken from the queue until the next event, and push keeps it as events come in
        q_.min_key(&H().hz_t, &H().hz_k);
        if (look_) {
            const uint32_t dom = domain_of(kind, id);
            if (kind == EV_EFFECT && dom != dom_g1_) {  // (the earliest of all is its domain's earliest)
                if (dom < dom_g0_) teq_pop(dom);
                else dq_[dom].pop(), g0_pop(et, ek, id);
            }
            H().cur_dom = dom;
        }
        H().now = std::max(H().now, et);
        H().turn_t = et;  // (key order: ORRERY_TURN_CHECK)
        cnow_set(H().now);
        ST().events++;
        ST().by_kind[kind]++;
        if (trace) {
            H().cause = kind == EV_EFFECT ? (3u << 28) | (uint32_t(effects_[id].kind) << 16) | effects_[id].tile
                                       : ((uint32_t(kind) + 1) << 28) | id;
            if (trace_tx) [[unlikely]] {  // (a transaction's own effects: its data, its counters, its command buffer)
                const auto ek = kind == EV_EFFECT ? effects_[id].kind : Effect::Nop;
                H().cause_tx = ek == Effect::NocData || ek == Effect::NocCounter || ek == Effect::CmdFree ? effects_[id].tx : ~0u;
            }
        }
        try {
        switch (kind) {
            case EV_HART: {
                HartInfo& hi = harts_[id];
                if (hq(id) != et || hi.state != HartInfo::Ready) break;  // stale
                hq_set(id, ~0ull);
                run_hart(id);
                break;
            }
            case EV_THREAD: {
                if (tq(id / kTtThreads, id % kTtThreads) != et) break;
                tq_set(id / kTtThreads, id % kTtThreads, ~0ull);
                run_thread(id / kTtThreads, id % kTtThreads);
                break;
            }
            case EV_EFFECT: apply_effect(id); break;
            case EV_TILE: break;  // (none are made)
        }
        } catch (const std::exception& e) {  // say where
            const uint32_t tile = kind == EV_HART ? id / 5 : kind == EV_THREAD ? id / kTtThreads : ~0u;
            const uint32_t pc = kind == EV_HART ? chip.tiles[tile]->hart[id % 5].pc : 0;
            fail("%s (%s) at t=%llu, event kind %u id %u (tile %d, pc 0x%x)", e.what(), typeid(e).name(),
                 (unsigned long long)et, kind, id, int(tile), pc);
        }
        H().barrier = until;  // (a done word's write lowered it for the rest of that event)
        // stop() is asked after the first event and after each event that wrote a done word (done_writes moved)
        if (stop && done_writes != stop_seen) {
            stop_seen = done_writes;
            if (stop()) {
                stopped_ = true;
                break;
            }
        }
        if (ST().events >= max_events) break;  // (orrery_run_events: stop() is not asked after every event)
    }
    H().cur_dom = ~0u;
    return H().now;
    return H().now;
}

// (tile batches: tb_)
uint64_t Sim::run_tb(uint64_t until, const std::function<bool()>& stop, uint64_t max_events) {
    uint64_t et, ek;
    uint32_t ki;
    uint64_t stop_seen = ~0ull;
    uint64_t t_max = H().now;  // (the latest event run: the engine's time at the end, as in key order)
    // one event, its key (et, ek) and kind << 30 | id: false when the run is to stop (always inline: the profile
    // made clang call it out of line after small changes elsewhere, +2 % host instructions on 32 chips)
    auto one = [&](uint64_t et, uint32_t kind, uint32_t id) __attribute__((always_inline)) -> bool {
        H().now = et;
        t_max = std::max(t_max, et);
        cnow_set(H().now);
        ST().events++;
        ST().by_kind[kind]++;
        if (trace) {
            H().cause = kind == EV_EFFECT ? (3u << 28) | (uint32_t(effects_[id].kind) << 16) | effects_[id].tile
                                       : ((uint32_t(kind) + 1) << 28) | id;
            if (trace_tx) [[unlikely]] {  // (a transaction's own effects: its data, its counters, its command buffer)
                const auto ek = kind == EV_EFFECT ? effects_[id].kind : Effect::Nop;
                H().cause_tx = ek == Effect::NocData || ek == Effect::NocCounter || ek == Effect::CmdFree ? effects_[id].tx : ~0u;
            }
        }
        try {
            switch (kind) {
                case EV_HART:
                    ORRERY_CHECK(harts_[id].state == HartInfo::Ready, "core %u has an event but is not ready", id);
                    run_hart(id);
                    note_pc(id);  // (prefetch_next: where its next run starts)
                    break;
                case EV_THREAD: run_thread(id / kTtThreads, id % kTtThreads); break;
                case EV_EFFECT: apply_effect(id); break;
            }
        } catch (const std::exception& e) {  // say where
            const uint32_t tile = kind == EV_HART ? id / 5 : kind == EV_THREAD ? id / kTtThreads : ~0u;
            const uint32_t pc = kind == EV_HART ? chip.tiles[tile]->hart[id % 5].pc : 0;
            fail("%s (%s) at t=%llu, event kind %u id %u (tile %d, pc 0x%x)", e.what(), typeid(e).name(),
                 (unsigned long long)et, kind, id, int(tile), pc);
        }
        H().barrier = until;  // (a done word's write lowered it for the rest of that event)
        // stop() is asked after the first event and after each event that wrote a done word (done_writes moved)
        if (stop && done_writes != stop_seen) {
            stop_seen = done_writes;
            if (stop()) return stopped_ = true, false;
        }
        return ST().events < max_events;  // (orrery_run_events: stop() is not asked after every event)
    };
    bool go = true;
    stopped_ = false;
    // (a thread's run going on past a push-ahead boundary stands for the event it would have made: not with an event
    // count to stop at, the traces or the read tracking, which see each event)
    H().tcont = tt_cont_ && look_ && max_events == ~0ull && !trace && trace_tile_ == -1 && !trace_tx && !count_pcs &&
                !chip.tracking;
    H().tcont_tmax = 0;
    struct TcontOff {
        Hot& h;
        ~TcontOff() { h.tcont = false; }
    } tcont_off{H()};
    while (go && q_.pop_next(until, &et, &ek, &ki)) {
        const uint32_t kind = ki >> 30, id = ki & ((1u << 30) - 1);
        if (kind == EV_EFFECT) {  // G0 or G1: in key order
            // the earliest pending event once this one is out (an ordered step's view, H().hz_t / H().hz_k): nothing else is
            // taken from the queue until the next event, and push keeps it as events come in
            q_.min_key(&H().hz_t, &H().hz_k);
            const uint32_t dom = effects_[id].dom;
            if (look_ && dom == dom_g0_) {
                dq_[dom].pop();  // (the earliest of all is its domain's earliest)
                g0_pop(et, ek, id);
#if ORRERY_PAR
                if (groups_ > 1) g0set_.erase({et, id});
#endif
            }
#if ORRERY_PAR
            if (groups_ > 1 && dom == dom_g1_ && dram_write_eff(id)) {
                auto it = dramw_.find(et);
                if (it != dramw_.end()) dramw_.erase(it);
            }
#endif
            H().cur_dom = dom;
            H().turn_t = et;  // (key order: ORRERY_TURN_CHECK)
            go = one(et, kind, id);
            continue;
        }
        // a tile's entry: its batch, if the entry is still its live one
        const uint32_t tile = kind == EV_TILE ? id : kind == EV_HART ? id / 5 : id / kTtThreads;
        if (et != live_t_[tile] || ek != live_k_[tile]) continue;  // stale
        live_t_[tile] = live_k_[tile] = ~0ull;
        H().cur_tile = tile;
        // (an agent that gave its event back at the same time (a yield) waits for something elsewhere: it goes again
        // only at its turn, unless another event of the tile ran in between)
        uint64_t stuck_t = ~0ull, stuck_k = ~0ull;
        for (;;) {
            uint64_t tx, kx;
            uint32_t kix;
            tile_min(tile, &tx, &kx, &kix);
            if (tx == ~0ull || tx > until) break;
            uint64_t qt, qk;
            q_.min_key(&qt, &qk);
            const uint32_t kd = kix >> 30, ix = kix & ((1u << 30) - 1);
            // its turn: the earliest of all (an equal key in q_ is this tile's own older entry); or ahead of the earlier
            // events elsewhere as a tile-local step may go
            const bool turn = tx < qt || (tx == qt && kx <= qk);
            if (!turn && (tx == stuck_t && kx == stuck_k)) break;
            if (!turn && !(look_ && tx < qt + look_ && tx <= H().barrier && g0_after(tile, tx) &&
                           !(kd == EV_EFFECT && effect_strict(ix))))
                break;
            if (kd == EV_HART) pend_pop(tile, ix % 5);
            else if (kd == EV_THREAD) pend_pop(tile, 5 + ix % kTtThreads);
            else teq_pop(tile);
            // (the earliest pending: q_'s, or this tile's next)
            uint64_t nt, nk;
            uint32_t nki;
            tile_min(tile, &nt, &nk, &nki);
            prefetch_next(nt, nki);
            if (nt < qt || (nt == qt && nk < qk)) qt = nt, qk = nk;
            H().hz_t = qt, H().hz_k = qk;
            H().cur_dom = tile;
            H().admit_seq = H().seq;  // (its admission: agent_admitted)
            H().turn_t = turn_or_ahead(turn, tx);  // (ORRERY_TURN_CHECK)
            if (!(go = one(tx, kd, ix))) break;
            const bool again = kd == EV_HART ? hq(ix) == tx : kd == EV_THREAD && tq(tile, ix % kTtThreads) == tx;
            if (again) stuck_t = tx, stuck_k = kx;
            else stuck_t = stuck_k = ~0ull;
        }
        H().cur_tile = ~0u;
        tile_enqueue(tile);
    }
    // (the engine's time at the end as in key order: the latest event taken, a stale one too)
    t_max = std::max(t_max, H().tcont_tmax);
    if (go) {
        while (!ghosts_.empty() && ghosts_.top() <= until) t_max = std::max(t_max, ghosts_.top()), ghosts_.pop();
        H().now = std::max(H().now, t_max);
    } else {  // (stopped after the event at H().now: every event before it was taken)
        while (!ghosts_.empty() && ghosts_.top() <= H().now) ghosts_.pop();
    }
    H().cur_dom = ~0u;  // (between runs: the host's writes come from no domain)
    return H().now;
}

#if ORRERY_PAR
// ---------------------------------------------------------------- tile groups (liborrery_par)

struct Sim::Worker {
    Hot hot;
    Stats st;
    std::vector<TtDec> ttd = std::vector<TtDec>(kTtDecSlots);
    std::vector<uint32_t> ran;  // the tiles it ran events of in this phase
    std::string err;            // a failure in this phase (rethrown by the run)
};

namespace {
inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}
}  // namespace

#if defined(__linux__)
namespace {
// the CPUs of a list as /sys writes it ("4-7,36-39")
std::vector<int> cpu_list(const char* path) {
    std::vector<int> out;
    FILE* f = fopen(path, "r");
    if (!f) return out;
    char buf[1024] = {};
    if (fgets(buf, sizeof(buf), f)) {
        for (char* p = buf; *p;) {
            char* e;
            const long a = strtol(p, &e, 10);
            if (e == p) break;
            long b = a;
            if (*e == '-') b = strtol(e + 1, &e, 10);
            for (long c = a; c <= b; c++) out.push_back(int(c));
            p = *e == ',' ? e + 1 : e;
            if (*p == '\n') break;
        }
    }
    fclose(f);
    return out;
}
// One core a worker: the cores (first hardware thread each) of the L3 domain the caller runs on, then the domains
// after it. A worker on another L3 (EPYC: another CCD) gets the tiles' state through the IO die at every window:
// the 256-token MoE experts capture with 4 groups: 1.60 s spread by the OS, 0.89 s on one CCD's cores.
std::vector<int> par_cpus(uint32_t n) {
    std::vector<int> out;
    const int ncpu = int(sysconf(_SC_NPROCESSORS_ONLN));
    const int here = sched_getcpu();
    std::vector<bool> seen(size_t(std::max(ncpu, 1)), false);
    for (int k = 0; k < ncpu && out.size() < n; k++) {
        const int c0 = (here + k) % ncpu;
        if (seen[c0]) continue;
        char path[160];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", c0);
        std::vector<int> dom = cpu_list(path);
        if (dom.empty()) dom = {c0};
        for (int c : dom) {
            if (c < 0 || c >= ncpu || seen[c]) continue;
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            const std::vector<int> sib = cpu_list(path);
            for (int s : sib)
                if (s >= 0 && s < ncpu) seen[s] = true;
            seen[c] = true;
            if (sib.empty() || sib[0] == c) out.push_back(c);
            if (out.size() >= n) break;
        }
    }
    return out;
}
void pin_to(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
}  // namespace
#endif

void Sim::par_setup() {
    if (!workers_.empty()) return;
    std::vector<uint32_t> tens;
    for (auto& t : chip.tiles)
        if (t->kind == 'T') tens.push_back(t->id);
    groups_ = std::min<uint32_t>(groups_, std::max<size_t>(1, tens.size()));
    if (groups_ > 1) chip.code_share.on = false;  // (the groups' workers fetch on several threads: CodeShare)
    gtiles_.assign(groups_, {});
    // (interleaved: an op's busy tiles are often a block of the grid, which then spreads over the groups)
    for (size_t i = 0; i < tens.size(); i++) gtiles_[i % groups_].push_back(tens[i]);
    for (uint32_t g = 1; g < groups_; g++)
        gmemo_.push_back(chip.memo ? std::make_unique<DecodeMemo>(chip.spec.l1_bytes) : nullptr);
    tile_ev_.assign(chip.tiles.size(), 0);
    g0lim_.assign(chip.tiles.size(), ~0ull);
    for (uint32_t w = 0; w < groups_; w++) workers_.push_back(std::make_unique<Worker>());
#if defined(__linux__)
    // (each worker on its own core of one L3 domain, the caller too; ORRERY_PAR_PIN=0: as the OS places them)
    std::vector<int> cpus;
    if (!getenv("ORRERY_PAR_PIN") || atoi(getenv("ORRERY_PAR_PIN"))) cpus = par_cpus(groups_);
    if (cpus.size() == groups_) pin_to(cpus[0]);
    for (uint32_t w = 1; w < groups_; w++) {
        const int c = cpus.size() == groups_ ? cpus[w] : -1;
        wthreads_.emplace_back([this, w, c] {
            if (c >= 0) pin_to(c);
            par_worker(w);
        });
    }
#else
    for (uint32_t w = 1; w < groups_; w++) wthreads_.emplace_back([this, w] { par_worker(w); });
#endif
}

void Sim::par_worker(uint32_t w) {
    uint64_t seen = 0;
    for (;;) {
        uint64_t g;
        static const uint32_t spin = getenv("ORRERY_PAR_SPIN") ? uint32_t(atoi(getenv("ORRERY_PAR_SPIN"))) : 20000;
        for (uint32_t i = 0; (g = wgen_.load(std::memory_order_acquire)) == seen; i++) {
            if (i < spin) {
                cpu_relax();
            } else {  // (asleep: the run wakes it; a notify is a system call, made only when one sleeps)
                wsleep_.fetch_add(1, std::memory_order_seq_cst);
                if (wgen_.load(std::memory_order_seq_cst) == seen) wgen_.wait(seen, std::memory_order_seq_cst);
                wsleep_.fetch_sub(1, std::memory_order_acq_rel);
                i = 0;
            }
        }
        seen = g;
        if (wquit_) return;
        par_phase(w);
        wleft_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

// One group's part of a window: each of its tiles' events before wW_, in the tile's key order (Sim::run_par).
void Sim::par_phase(uint32_t w) {
    Worker& wk = *workers_[w];
    Hot& h = wk.hot;
    h.owner = this, h.st = &wk.st, h.ttd = wk.ttd.data();
    h.hz_t = wT_, h.hz_k = 0, h.barrier = wW_ - 1;  // (anything at the window's start is earlier: a NoC command waits)
    h.cur_dom = h.cur_tile = ~0u, h.escope = 0, h.t_max = 0;
    tl_put(&h);
    tl_cnow = &h.cnow;
    try {
        for (uint32_t X : gtiles_[w]) {
            uint64_t tx, kx;
            uint32_t kix;
            tile_min(X, &tx, &kx, &kix);
            const uint64_t lim = std::min(wW_, g0lim_[X]);  // (a G0 event touching it: it stops there)
            if (tx >= lim) continue;
            wk.ran.push_back(X);
            h.cur_tile = X;
            h.barrier = lim - 1, h.g0_lim = lim;
            uint64_t stuck_t = ~0ull, stuck_k = ~0ull;
            while (tx < lim) {
                const uint32_t kd = kix >> 30, ix = kix & ((1u << 30) - 1);
                if (kd == EV_EFFECT && effect_strict(ix) && !(tx < wDramW_ && dram_read_eff(ix))) break;  // (at its turn)
                if (tx == stuck_t && kx == stuck_k) break;        // (it gave its event back: it waits for the turn)
                if (kd == EV_HART) hq_set(ix, ~0ull);
                else if (kd == EV_THREAD) tq_set(X, ix % kTtThreads, ~0ull);
                else teq_pop(X);
                h.cur_dom = X, h.now = tx, h.cnow = tx;
                h.t_max = std::max(h.t_max, tx);
                tile_ev_[X]++;
                wk.st.events++;
                wk.st.by_kind[kd]++;
                switch (kd) {
                    case EV_HART:
                        ORRERY_CHECK(harts_[ix].state == HartInfo::Ready, "core %u has an event but is not ready", ix);
                        run_hart(ix);
                        break;
                    case EV_THREAD: run_thread(X, ix % kTtThreads); break;
                    case EV_EFFECT: apply_effect(ix); break;
                }
                const bool again = kd == EV_HART ? hq(ix) == tx : kd == EV_THREAD && tq(X, ix % kTtThreads) == tx;
                if (again) stuck_t = tx, stuck_k = kx;
                else stuck_t = stuck_k = ~0ull;
                tile_min(X, &tx, &kx, &kix);
            }
            h.cur_tile = ~0u;
        }
        h.g0_lim = 0;
    } catch (const std::exception& e) {
        h.g0_lim = 0;
        wk.err = std::string(e.what()) + " (tile group " + std::to_string(w) + ")";
    }
    h.cur_dom = ~0u;
    tl_put(nullptr);
    tl_cnow = nullptr;
}

uint64_t Sim::run_par(uint64_t until, const std::function<bool()>& stop) {
    par_setup();
    // each group's tiles' cores on the group's decode memo (a chip clone takes the chip's: Tile::copy_state_from)
    auto memos = [&] {
        for (uint32_t g = 0; g < groups_; g++) {
            DecodeMemo* m = g ? gmemo_[g - 1].get() : chip.memo.get();
            if (!m) continue;
            for (uint32_t X : gtiles_[g])
                for (Hart& hh : chip.tiles[X]->hart)
                    if (hh.memo && hh.memo != m) hh.memo = m, hh.fc = FetchCache();
        }
    };
    memos();
    // the groups made again from the tiles' recent events (longest first to the least loaded group), every 2,048
    // windows: an op's busy tiles are not spread evenly over a fixed split
    auto rebalance = [&] {
        std::vector<std::pair<uint64_t, uint32_t>> load;
        for (auto& g : gtiles_)
            for (uint32_t X : g) load.push_back({tile_ev_[X], X});
        std::sort(load.begin(), load.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        std::vector<uint64_t> sum(groups_, 0);
        for (auto& g : gtiles_) g.clear();
        for (auto [n, X] : load) {
            const uint32_t g = uint32_t(std::min_element(sum.begin(), sum.end()) - sum.begin());
            gtiles_[g].push_back(X);
            sum[g] += n + 1;
        }
        for (auto& g : gtiles_) std::sort(g.begin(), g.end());
        std::fill(tile_ev_.begin(), tile_ev_.end(), 0);
        memos();
    };
    uint64_t t_max = H().now;
    bool first = true;
    for (;;) {
        const uint64_t T = q_.min_time();
        if (T == ~0ull || T > until) break;
        static const bool pst0 = getenv("ORRERY_PAR_STATS") != nullptr;
        const uint64_t ev_par0 = stats.events;
        auto p0 = pst0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        uint64_t W = std::min(T + look_, until + 1);
        // the G0 events before W: a NoC read or atomic stops its two tiles at it, anything else the whole window
        std::vector<uint32_t> marked;
        for (auto it = g0set_.begin(); it != g0set_.end() && it->first < W; ++it) {
            const Effect& ef = effects_[it->second];
            const bool two = ef.kind == Effect::NocData && (ef.x.kind == NocTxn::Read || ef.x.kind == NocTxn::Atomic);
            const Tile* ft = two ? chip.tile_at(ef.a) : nullptr;
            if (!two || !ft) {
                W = std::min(W, it->first);
                break;
            }
            for (uint32_t X : {ef.tile, ft->id})
                if (it->first < g0lim_[X]) {
                    if (g0lim_[X] == ~0ull) marked.push_back(X);
                    g0lim_[X] = it->first;
                }
        }
        // (stop() is asked after the first event, by the serial part: the first window's start is run in it)
        if (W > T + 1 && !first) {
            if (++win_n_ % 2048 == 0) rebalance();
            // room for the effects the workers make (effects_ must not move while they read it), slots to start with
            if (effects_.capacity() < effects_.size() + size_t(groups_) * 4096)
                effects_.reserve(effects_.size() + size_t(groups_) * 8192);
            for (auto& wk : workers_)
                if (wk->hot.eff_free.size() < 16)
                    for (uint32_t i = 0; i < 64 && !free_effects_.empty(); i++)
                        wk->hot.eff_free.push_back(free_effects_.back()), free_effects_.pop_back();
            wT_ = T, wW_ = W;
            // (a NoC read from DRAM's contents goes in the window if no write into DRAM is pending before it: a write
            // made in the window lands look_ later, past W; with the held-write models off)
            static const bool dread = !getenv("ORRERY_PAR_DRAMREAD") || atoi(getenv("ORRERY_PAR_DRAMREAD"));
            if (!dread) wDramW_ = 0;
            else wDramW_ = dramw_.empty() || tm.dram_wq_reads_first || tm.dram_write_reqnet ? (dramw_.empty() && !tm.dram_wq_reads_first && !tm.dram_write_reqnet ? ~0ull : 0)
                                                                                        : *dramw_.begin();
            wleft_.store(groups_ - 1, std::memory_order_release);
            wgen_.fetch_add(1, std::memory_order_seq_cst);
            if (wsleep_.load(std::memory_order_seq_cst)) wgen_.notify_all();
            auto q0 = pst0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
            par_phase(0);
            auto q1 = pst0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
            for (uint32_t i = 0; wleft_.load(std::memory_order_acquire) != 0; i++)
                if (i > 1000) std::this_thread::yield();
                else cpu_relax();
            if (pst0) {
                auto q2 = std::chrono::steady_clock::now();
                par_own_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(q1 - q0).count());
                par_wait_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(q2 - q1).count());
                par_own_ev_ += workers_[0]->st.events;
            }
            // the phase's results into the engine, in the worker order (the keys order the events: any order does)
            for (auto& wkp : workers_) {
                Worker& wk = *wkp;
                ORRERY_CHECK(wk.err.empty(), "%s", wk.err.c_str());
                Hot& h = wk.hot;
                for (const Hot::Out& o : h.out) {
                    const uint32_t dom = domain_of(o.kind, o.id);
                    if (dom < dom_g0_) {
                        ORRERY_CHECK(o.kind == EV_EFFECT, "tile groups: a core or thread of tile %u woken from another", dom);
                        teq_push(dom, {o.t, o.k, o.id});
                        if (o.t < live_t_[dom] || (o.t == live_t_[dom] && o.k < live_k_[dom])) {
                            live_t_[dom] = o.t, live_k_[dom] = o.k;
                            q_.push(o.t, o.k, (uint32_t(EV_TILE) << 30) | dom);
                        }
                    } else {
                        q_.push(o.t, o.k, (o.kind << 30) | o.id);
                        if (o.kind == EV_EFFECT && dom == dom_g1_ && dram_write_eff(o.id)) dramw_.insert(o.t);
                        if (look_ && dom == dom_g0_) {
                            dq_[dom].push({o.t, o.k});
                            g0_push(o.t, o.k, o.id);
                            if (o.kind == EV_EFFECT) g0set_.insert({o.t, o.id});
                        }
                    }
                }
                h.out.clear();
                for (uint64_t g : h.ghosts) ghosts_.push(g);
                h.ghosts.clear();
                // (the slots it let go: its own to take again next time)
                h.eff_free.insert(h.eff_free.end(), h.eff_freed.begin(), h.eff_freed.end());
                h.eff_freed.clear();
                Stats& a = stats;
                const Stats& b = wk.st;
                wmax_ev_ = std::max(wmax_ev_, b.events);
                a.events += b.events, a.hart_runs += b.hart_runs, a.yields += b.yields, a.parks += b.parks;
                a.wakes += b.wakes, a.tt_insts += b.tt_insts, a.noc_txns += b.noc_txns;
                for (int i = 0; i < 5; i++) a.instret[i] += b.instret[i];
                for (int i = 0; i < 4; i++) a.by_kind[i] += b.by_kind[i];
                wk.st = Stats();
                t_max = std::max(t_max, h.t_max);
                // its tiles' live entries: their earliest now
                for (uint32_t X : wk.ran) {
                    uint64_t t, k;
                    uint32_t ki;
                    tile_min(X, &t, &k, &ki);
                    if (t == live_t_[X] && k == live_k_[X]) continue;
                    live_t_[X] = t, live_k_[X] = k;
                    if (t != ~0ull) q_.push(t, k, (ki >> 30) == EV_EFFECT ? (uint32_t(EV_TILE) << 30) | X : ki);
                }
                wk.ran.clear();
            }
            if (pst0) {
                par_par_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - p0).count());
                par_par_ev_ += stats.events - ev_par0;
                par_max_ev_ += wmax_ev_;
                wmax_ev_ = 0;
            }
        }
        for (uint32_t X : marked) g0lim_[X] = ~0ull;
        first = false;
        // every event left before W, in key order (the window's start alone when W is not past it)
        const uint64_t until_w = std::max(W - 1, T);
        static const bool pst = getenv("ORRERY_PAR_STATS") != nullptr;  // (diagnostics: ORRERY_PAR_STATS=1)
        uint64_t ev0 = stats.events;
        uint64_t bk0[4] = {stats.by_kind[0], stats.by_kind[1], stats.by_kind[2], stats.by_kind[3]};
        auto c0 = pst ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        run_tb(until_w, stop, ~0ull);
        if (pst) {
            par_ser_ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - c0).count());
            par_ser_ev_ += stats.events - ev0;
            for (int i = 0; i < 4; i++) par_ser_kind_[i] += stats.by_kind[i] - bk0[i];
            par_windows_++;
            par_win_cycles_ += until_w + 1 - T;
        }
        t_max = std::max(t_max, H().now);
        if (stopped_) break;
    }
    // (the engine's time at the end as in key order: the latest event taken, a stale one too; stopped: run_tb's)
    if (!stopped_) {
        while (!ghosts_.empty() && ghosts_.top() <= until) t_max = std::max(t_max, ghosts_.top()), ghosts_.pop();
        H().now = std::max(H().now, t_max);
    }
    H().cur_dom = ~0u;
    for (auto& wk : workers_) {  // (the workers' effect slots back for the serial engine)
        free_effects_.insert(free_effects_.end(), wk->hot.eff_free.begin(), wk->hot.eff_free.end());
        wk->hot.eff_free.clear();
    }
    return H().now;
}
#endif

// ---------------------------------------------------------------- RV32 cores

uint64_t Sim::t_cur_time_eth() const { return H().cur_time; }

Acc Sim::order(Hart& h, uint32_t addr, bool write) {
    HartInfo& hi = *H().cur_hart;
    if (!write && addr < chip.spec.l1_bytes)
        for (auto [lo, hi2] : readonly_)
            if (addr >= lo && addr < hi2) return Acc::Done;
    // Reading the wall clock gives the core's own time: no ordering. (Tensix config register writes are ordered: a
    // thread's RDCFG / WRCFG read and write the same registers.)
    if (!write && (addr == 0xFFB121F0u || addr == 0xFFB121F4u || addr == 0xFFB121F8u)) {
        cnow_set(hi.t);
        if (count_pcs && !write) {
            auto& c = clock_pcs[h.tile * 5 + h.id];
            if (std::find(c.begin(), c.end(), h.pc) == c.end()) c.push_back(h.pc);
        }
        return Acc::Done;
    }
    // A TRISC's MOP config is read only by its own pushes (a MOP takes a copy): no ordering.
    if (write && addr >= 0xFFB80000u && addr < 0xFFB80024u && look_ && mopcfg_free_) return Acc::Done;
    // A core setting up its own NoC command buffer (every register but CMD_CTRL) touches nothing another agent reads.
    if (write && addr >= 0xFFB20000u && addr <= 0xFFB3FFFFu) {
        uint32_t off = addr & 0xFFFF;
        if (off < chip.spec.cmd_bufs * chip.spec.cmd_buf_stride && off % chip.spec.cmd_buf_stride < 0x40) return Acc::Done;
    }
    // a NoC command (CMD_CTRL) is a global step; any other access touches only this tile
    const uint32_t off = addr & 0xFFFF;
    // (with tile batches a store to a done word goes at its turn too: a dispatcher's hook acts on the order of the
    // done words' writes, Sim::on_done_write, and runs at the step of the one that completes a program)
    // A DRAM core's write of a DMA stream's TRANSFER_ATTRIBUTES (it may start a read, Tile::dram_mmio_wr32 ->
    // dma_read) is a global step too: dma_read books the DRAM channel the NoC's reads share (dram_serve) and counts its
    // effects in the global scope, so it must come in key order with them (as a NoC command), not ahead of the earlier
    // events elsewhere: else the channel's bookings and the effects' order at one time follow how far the DRAM
    // tile's batch ran ahead (the values of W1's runs changed with ORRERY_TILE_BATCH=0 and with the G0 rule by tile)
    const uint32_t dsb = chip.spec.drisc_dma_stream_base, dst = chip.spec.drisc_dma_stream_stride;
    const bool global = (write && addr >= 0xFFB20000u && addr <= 0xFFB3FFFFu &&
                         off < chip.spec.cmd_bufs * chip.spec.cmd_buf_stride && off % chip.spec.cmd_buf_stride == 0x40) ||
                        (tb_ && write && touches_done(addr, 4)) ||
                        (write && dst && addr >= dsb && addr < dsb + dst * chip.spec.drisc_dma_streams &&
                         (addr - dsb) % dst == 0x50 && chip.tiles[h.tile]->kind == 'D');
    const uint64_t my_k = kClassHart | (h.tile * 5 + h.id);
    if (global ? must_wait(hi.t, my_k) : must_wait_admitted(hi.t, my_k, h.tile)) {
        if (trace_tile_ == int(h.tile)) fprintf(stderr, "yield %u.%u %x %c pc=%x\n", h.tile, h.id, addr, write ? 'w' : 'r', h.pc);
        return Acc::Yield;
    }
    turn_global(global, hi.t);  // (it passed must_wait: at its turn, ORRERY_TURN_CHECK)
    H().cur_time = hi.t;
    cnow_set(hi.t);
    return Acc::Done;
}

// (Sim::tti_fast: one instruction other than MOP, NOP, MOP_CFG and REPLAY (and op 0), no REPLAY recording, that fits
// at the core's time (can_push: the expander idle then, the MOP buffer has room): then order_push takes its
// lookahead branch (push_adds 1), TensixFront::push only appends the word and its run (frontend_step moves nothing:
// can_push's idle expander has no MOP or REPLAY playback), and tensix_pushed wakes the thread as before. Each line
// below is the general path's for that case, in its order. A captured 32-chip decode step: 0.35 such pushes an event.)
int Sim::tti_fast(Hart& h, uint32_t th, uint32_t word) {
    const uint32_t op = word >> 24;
    if (op <= 0x04u || !look_ || !push_ahead_) return 1;
    HartInfo& hi = *H().cur_hart;
    const uint64_t t = hi.t;
    if (t > H().barrier) return 1;
    Tile& tile = *chip.tiles[h.tile];
    TensixFront& f = tile.tt;
    TensixFront::Thr& T = f.th_[th];
    if (T.replay_left || T.fifo.size() + 1 > kTtFifoSize - 1) return 1;
    // order_push: the push goes ahead of its turn when it fits at t (can_push: no expander busy then, the MOP buffer);
    // else order_push goes on to the ordered push (order) with f.now at t, as here
    f.now = t;
    if (!f.can_push(th, false)) return 2;
    uint64_t& a = push_ahead_t_[h.tile * kTtThreads + th];
    a = std::max(a, t);
    H().cur_time = t;
    cnow_set(t);
    // Tile::tti
    f.now = chip.cnow();
    f.pusher = h.tile * 5 + h.id;
    // TensixFront::push (replay_expander, push_fifo)
    T.cur_raw = ++T.raw_seq & ~kRawExpands;
    T.cur_at = f.now;
    T.cur_who = f.pusher;
    T.fifo.push_back(word);
    if (!T.raw.empty() && T.raw.back().first == T.cur_raw) T.raw.back().second++;
    else T.raw.push_back({T.cur_raw, 1, T.fifo_in, T.cur_at, T.cur_who});
    T.fifo_in++;
    T.pushed++;
    tensix_pushed(h.tile, th);
    return 0;
}

// A TRISC's push into its own thread's FIFO touches only that FIFO (and the thread's wake), and nothing but the thread
// (its issues: more room), BRISC (a push into the same FIFO, past the expander) and the TRISC itself touch it. When it
// fits now it fits after any of the pending events too (the room only grows as the thread issues), and when the push
// is all in the FIFO at once (fifo room for every instruction it can add) it leaves the same state whatever the thread
// has issued meanwhile; each instruction carries its push's time, which the thread does not issue it before. So it
// goes now, ahead of its turn, with the same result (lookahead). BRISC's pushes stay ordered; one may never come after
// a TRISC push into the same FIFO done ahead with a later time (checked: it would change the FIFO's order).
Acc Sim::order_push(Hart& h, uint32_t th, uint32_t word, bool bypass) {
    HartInfo& hi = *H().cur_hart;
    TensixFront& f = chip.tiles[h.tile]->tt;
    if (bypass) {
        const Acc a = order(h, 0xFFE40000u, true);
        ORRERY_CHECK(a != Acc::Done || push_ahead_t_[h.tile * kTtThreads + th] <= hi.t,
                   "lookahead: BRISC of tile %u pushes into thread %u at %llu, after a TRISC push done ahead at %llu",
                   h.tile, th, (unsigned long long)hi.t, (unsigned long long)push_ahead_t_[h.tile * kTtThreads + th]);
        return a;
    }
    if (look_ && push_ahead_ && hi.t <= H().barrier) {
        f.now = hi.t;
        if (f.can_push(th, false) && f.th_[th].fifo.size() + f.push_adds(th, word, false) <= kTtFifoSize - 1) {
            uint64_t& a = push_ahead_t_[h.tile * kTtThreads + th];
            a = std::max(a, hi.t);
            H().cur_time = hi.t;
            cnow_set(hi.t);
            H().push_fits = true;
            return Acc::Done;
        }
    }
    return order(h, 0xFFE40000u, true);
}

namespace {
// The 32 registers against a loop edge's snapshot (Sim::run_hart at a backward branch whose edge matched): 16 words
// compared inline, where memcmp was a call into the C library (speed only, the same answer; nonzero: they differ, as
// memcmp, so that run_hart's control flow is the one its PGO profile has)
[[gnu::always_inline]] inline uint64_t regs_differ(const uint32_t* a, const uint32_t* b) {
    uint64_t acc = 0;
    for (int i = 0; i < 16; i++) {
        uint64_t x, y;
        memcpy(&x, a + 2 * i, 8);
        memcpy(&y, b + 2 * i, 8);
        acc |= x ^ y;
    }
    return acc;
}
}  // namespace

void Sim::run_hart(uint32_t i) {
    HartInfo& hi = harts_[i];
    Tile& tile = *chip.tiles[i / 5];
    Hart& h = tile.hart[i % 5];
    hi.t = std::max(hi.t, H().now);
    ST().hart_runs++;
    H().cur_hart = &hi;
    // the pipeline timing (Timing::rv_lsu): loads and multiplies cost their issue cycle, their results wait (RvPipe)
    h.tp = &hi.t;
    h.pipe = tm.rv_lsu ? &hi.pipe : nullptr;
    h.div = tm.rv_div ? tm.rv_div_cycles : nullptr;
    if (!hi.cfg) [[unlikely]] hart_config(i, tile, hi);
    if (hi.pipe.l1p) [[unlikely]] hi.pipe.l1p = &l1port_[i / 5];  // (rv_l1_port: this engine's, not the one it was copied from)
    if (hi.ic.fill_port) [[unlikely]] hi.ic.l1p = &l1port_[i / 5], hi.ic.gctx = this;  // (rv_ic_fill: the same)
    h.bp = tm.rv_bp ? &hi.bp : nullptr;
    h.ic = tm.rv_icache && tile.kind == 'T' ? &hi.ic : nullptr;
    h.load_cont = load_cont_;
    const uint32_t* cpi = h.pipe ? cpi_pipe_ : tm.cpi;
    H().escope = 1 + i / 5;
    const uint64_t my_k = kClassHart | i;
    if (hi.park_pending) {  // its turn for the park decision (the loop's branch has gone back already)
        hi.park_pending = false;
        if (park_fresh(i)) {
            park(i, h);
            return;
        }
        hi.log.clear();  // (a location the loop read was written since: it goes round again)
        hi.edges_reset();
    }
    // the instructions that need nothing here but their cost run in blocks before the one stepped (rv32_run_step),
    // at most all but one of the budget; with count_pcs every one is stepped
    const bool blocks = !count_pcs && h.memo && !hi.credit;  // (poll_phase's credit: stepped until it is used)
    for (uint32_t budget = 200000; budget; budget--) {
        uint32_t pc = h.pc;
        const uint64_t t_step = hi.t;  // (count_pcs: the cycles this pc's step takes, its waits on sources included)
        Step s;
        if (blocks) {
            uint32_t n;
            s = rv32_run_step(h, budget - 1, cpi, &hi.t, &hi.effects, &ST().instret[i % 5], &n, &pc);
            budget -= n;
        } else {
            s = rv32_step(h);
        }
        if (s == Step::Yield) {
            ST().yields++;
            hq_set(i, hi.t);
            push(hi.t, EV_HART, i);
            return;
        }
        if (s == Step::Stall) {  // the hardware holds the access: until what holds it is gone
            if (trace_tile_ == int(tile.id) || trace_tile_ == -2)
                fprintf(stderr, "stall %u.%u t=%llu pc=%x\n", tile.id, i % 5, (unsigned long long)hi.t, h.pc);
            hi.state = HartInfo::Stalled;
            const uint32_t rv = i % 5;
            const bool win = bits<6, 2>(h.inst) == 0x08 && h.mem_addr >= 0xFFE40000u && h.mem_addr <= 0xFFE6FFFFu;
            const bool tti = (h.inst & 3) != 3 || win;
            uint32_t list = 3;
            if (tti) {
                hi.stall_kind = rv == 0 ? 4 : 0;
                list = rv != 0 ? rv - 1 : win ? (h.mem_addr - 0xFFE40000u) >> 16 : 0;
            } else if (rv >= 1 && rv <= 3 && (h.mem_addr == 0xFFE80008u || h.mem_addr == 0xFFE80004u)) {
                hi.stall_kind = h.mem_addr == 0xFFE80008u ? 1 : 2;
                list = rv - 1;
            } else {
                hi.stall_kind = 3;
            }
            hi.stall_list = uint8_t(list);
            hi.park_since = hi.t;
            hi.wait_pc = h.pc;
            tts_[tile.id].stalled[list].push_back(i);
            ST().parks++;
            if (list < 3) recheck_held(tile.id, list);
            return;
        }
        hi.t += cpi[size_t(h.cls)];
        if (hi.credit) [[unlikely]] hart_credit(hi, h.cls, t_step);
        if (h.cls == Cls::Div && h.div) [[unlikely]]  // (in 64 bits: the cost may be below cpi.div)
            hi.t = hi.t + div_cycles(h.div, bits<14, 12>(h.inst), h.div_a, h.div_b) - cpi[size_t(Cls::Div)];
        if (h.bp && h.cls == Cls::Jump) [[unlikely]] hi.t += h.bp->jump(pc, h.inst);  // (mode 3: JAL / JALR)
        if (h.bp && (h.cls == Cls::Branch || h.cls == Cls::BranchTaken)) [[unlikely]] {
            // (the target: the new pc when taken, else from the word's B immediate)
            const uint32_t imm = (bits<31, 31>(h.inst) << 12) | (bits<7, 7>(h.inst) << 11) |
                                 (bits<30, 25>(h.inst) << 5) | (bits<11, 8>(h.inst) << 1);
            const uint32_t target = h.cls == Cls::BranchTaken ? h.pc : pc + (imm & 0x1000 ? imm | 0xFFFFE000u : imm);
            hi.t += h.bp->extra(pc, h.cls == Cls::BranchTaken, target <= pc);
        }
        if (h.pipe) rv32_pipe_done(h, hi.t);
        mmio_use(h, hi.t);  // (rv_mmio_use)
        ST().instret[i % 5]++;
        if (count_pcs) {
            pc_counts[i][pc]++;
            pc_cycles[i][pc] += hi.t - t_step;
            recent_pcs[i][recent_n[i]++ % recent_pcs[i].size()] = pc;
        }
        switch (h.cls) {
            case Cls::Load:  // the L1 word as it was read (park_fresh: was it written before the core parked?); a word
                // load's value is that word (and its read is already tracked)
                hi.log.push_back({h.mem_addr, bits<14, 12>(h.inst) == 2 ? h.mem_value : tile.l1.rd32(h.mem_addr & ~3u), 0,
                                  uint32_t(t_step)});
                if (h.mem_addr >= tile.l1.size) [[unlikely]] mmio_loaded(tile.id, h.mem_addr);  // (park_fresh asks its log)
                break;
            case Cls::LoadMmio:  // the tile's register write sequence then (park_fresh)
                hi.log.push_back({h.mem_addr, h.mem_value, mmio_ld_[tile.id].wseq, uint32_t(t_step)});
                mmio_loaded(tile.id, h.mem_addr);
                break;
            case Cls::Store: case Cls::StoreMmio: case Cls::StoreLocal: case Cls::Amo: case Cls::Tti:
                hi.effects++;
                break;
            case Cls::BranchTaken: case Cls::Jump: {
                bool backward = h.pc <= pc && (h.cls == Cls::BranchTaken || bits<11, 7>(h.inst) == 0);
                if (!backward || (h.cls == Cls::Jump && bits<6, 2>(h.inst) == 0x19)) break;  // not jalr
                // (the last valid edge with these keys, as the walk in order took it; the tests as selects)
                int ek = -1;
                for (int k = 0; k < 4; k++) {
                    const bool hit = ((hi.evalid >> k) & 1) & (hi.ekey.branch[k] == pc) & (hi.ekey.target[k] == h.pc);
                    ek = hit ? k : ek;
                }
                HartInfo::Edge* e = ek >= 0 ? &hi.edges[ek] : nullptr;
                if (e && e->effects == hi.effects && !regs_differ(h.x, e->snap)) {
                    hi.loads.clear();
                    hi.load_seq.clear();
                    for (size_t j = e->log_start; j < hi.log.size(); j++) {
                        hi.loads.push_back({hi.log[j].addr, hi.log[j].value});
                        hi.load_seq.push_back(hi.log[j].seq);
                    }
                    hi.loop_branch = pc;
                    hi.loop_target = h.pc;
                    hi.loop_t0 = e->t0;
                    if (tm.poll_phase) [[unlikely]] loop_load_off(hi, e->log_start);
                    // the park decision reads shared state (park_fresh): an ordered step at the core's time
                    if (must_wait_local(hi.t, my_k, i / 5)) {
                        hi.park_pending = true;
                        ST().yields++;
                        hq_set(i, hi.t);
                        push(hi.t, EV_HART, i);
                        return;
                    }
                    if (park_fresh(i)) {
                        park(i, h);
                        return;
                    }
                    hi.log.clear();  // (a location the loop read was written since: it goes round again)
                    hi.edges_reset();
                    break;
                }
                if (ek < 0) ek = int(hi.edge_next++ % 4);
                e = &hi.edges[ek];
                hi.evalid |= uint8_t(1u << ek);
                hi.ekey.branch[ek] = pc;
                hi.ekey.target[ek] = h.pc;
                memcpy(e->snap, h.x, sizeof(e->snap));
                e->log_start = uint32_t(hi.log.size());
                e->effects = hi.effects;
                e->t0 = hi.t;
                break;
            }
            default: break;
        }
        if (hi.log.size() > 512) {  // long stretches without a repeat: start the windows afresh
            hi.log.clear();
            hi.edges_reset();
        }
    }
    hq_set(i, hi.t);  // out of budget: let others run
    push(hi.t, EV_HART, i);
}

// A load past local memory that a block of rv32_run_step went on past (Hart::load_cont): the steps the loop above
// takes after such a stepped load's cost and pipeline, in its order (its instret is the block's, *count)
void Sim::hart_loaded(Hart& h) {
    HartInfo& hi = *H().cur_hart;
    Tile& tile = *chip.tiles[h.tile];
    mmio_use(h, hi.t);  // (rv_mmio_use)
    // (the load's start: its cost and pipeline already in hi.t; poll_phase reads the offset in the loop)
    const uint32_t ts = uint32_t(hi.t - (h.pipe ? cpi_pipe_ : tm.cpi)[size_t(h.cls)]);
    if (h.cls == Cls::Load) {
        hi.log.push_back({h.mem_addr, bits<14, 12>(h.inst) == 2 ? h.mem_value : tile.l1.rd32(h.mem_addr & ~3u), 0, ts});
        if (h.mem_addr >= tile.l1.size) [[unlikely]] mmio_loaded(tile.id, h.mem_addr);
    } else {  // (Cls::LoadMmio)
        hi.log.push_back({h.mem_addr, h.mem_value, mmio_ld_[tile.id].wseq, ts});
        mmio_loaded(tile.id, h.mem_addr);
    }
    if (hi.log.size() > 512) {
        hi.log.clear();
        hi.edges_reset();
    }
}

// A core's timing parameters (the branch predictor's, the instruction cache's geometry, the pipeline's) from the
// timing, at its first run (and after wake_hart's reset): the timing does not change while the engine runs, and the
// state (the lines held, the predictor's entries, the pipeline's) stays with the core.
// (RvPipe::ret_slot: rv_load_retire_use 1 or 2; the compare in a call of its own, hart_config's control flow as its PGO
// profile has it)
static uint32_t ret_slot_of(uint32_t ret_use) { return ret_use == 1 || ret_use == 2; }
void Sim::hart_config(uint32_t i, const Tile& tile, HartInfo& hi) const {
    hi.cfg = true;
    if (tm.rv_bp) {
        hi.bp.mode = tm.rv_bp, hi.bp.miss = tm.rv_bp_miss, hi.bp.jalr = tm.rv_bp_jalr;
        hi.bp.mask = std::bit_floor(std::clamp(tm.rv_bp_entries, 1u, 256u)) - 1;
        hi.bp.ways = std::bit_floor(std::clamp(tm.rv_bp_ways, 1u, hi.bp.mask + 1));
    }
    if (tm.rv_icache && tile.kind == 'T') {
        RvIcache& c = hi.ic;
        static const uint32_t Timing::*const bytes[5] = {&Timing::rv_ic_bytes_brisc, &Timing::rv_ic_bytes_trisc0,
                                                         &Timing::rv_ic_bytes_trisc1, &Timing::rv_ic_bytes_trisc2,
                                                         &Timing::rv_ic_bytes_ncrisc};
        const uint32_t lb = std::max(tm.rv_ic_line_bytes, 4u);
        const uint32_t lines = std::clamp(tm.*bytes[i % 5] / lb, 1u, 256u);
        c.line_shift = uint32_t(std::countr_zero(std::bit_floor(lb)));
        c.ways = tm.rv_ic_ways ? std::min(tm.rv_ic_ways, lines) : lines;
        c.sets = std::max(lines / c.ways, 1u);
        c.set_mask = std::has_single_bit(c.sets) ? c.sets - 1 : 0;
        c.miss = tm.rv_ic_miss;
        c.fill_port = tm.rv_l1_port ? tm.rv_ic_fill : 0;
        c.l1p = c.fill_port ? &l1port_[i / 5] : nullptr;  // (run_hart sets it again: a copy of the engine has its own ports)
        c.gate = c.fill_port ? &Sim::ic_fill_gate : nullptr, c.gctx = const_cast<Sim*>(this), c.gid = i;
    }
    if (tm.rv_lsu) {
        RvPipe& p = hi.pipe;
        p.lat_l1 = tm.rv_load_latency, p.lat_local = tm.rv_load_local_latency, p.lat_mul = tm.rv_mul_latency;
        p.rq = std::clamp(tm.rv_retire_queue, 1u, 16u), p.grp = tm.rv_store_group_cycles;
        p.ahead = std::min(tm.rv_load_ahead, 16u);
        p.lat_ret = tm.rv_load_retire, p.rq_bypass = tm.rv_load_rq_bypass;
        p.ret_use = tm.rv_load_retire ? tm.rv_load_retire_use : 0;
        p.ret_slot = ret_slot_of(p.ret_use);
        p.sq = std::clamp(tm.rv_store_queue, 1u, 16u);
        p.sq_word = tm.rv_store_load_word, p.st_ld = tm.rv_store_load_wait, p.late = tm.rv_load_commit;
        p.sq_drain_ld = tm.rv_store_drain_load;
        p.g_to = tm.rv_store_group_timeout, p.g_to_open = tm.rv_store_timeout_mode;
        p.l0_lines = std::min(tm.rv_l0_lines, 16u), p.l0_line_bytes = std::max(tm.rv_l0_line_bytes, 4u);
        p.l0_hit = tm.rv_l0_hit_latency, p.inflight = std::min(tm.rv_load_inflight, 16u);
        if (tm.rv_l1_port && tile.kind == 'T' && ((tm.rv_l1_port_harts ? tm.rv_l1_port_harts : 0x1Fu) >> (i % 5) & 1)) {
            p.l1p = &l1port_[i / 5];  // (run_hart sets it again: a copy of the engine has its own ports)
            p.lp_ld = tm.rv_l1_port_load, p.lp_st = tm.rv_l1_port_store;
            p.lp_rmw = tm.rv_l1_port_rmw, p.lp_wait = tm.rv_l1_port_wait, p.lp_rmw_ld = tm.rv_l1_port_rmw_load;
        }
    }
}

// Whether every location the parking loop read still holds what it read: L1 words compared, registers by the
// sequence number of their last write against the one when they were read (another agent may have written one
// between the read and the park decision; parking then would sleep through that change).
bool Sim::park_fresh(uint32_t i) {
    const uint32_t tile = i / 5;
    Tile& tl = *chip.tiles[tile];
    const auto& m = mmio_seq_[tile];
    const HartInfo& hi = harts_[i];
    for (size_t j = 0; j < hi.loads.size(); j++) {
        const uint32_t addr = hi.loads[j].first;
        if (addr < tl.l1.size) {  // (an Ethernet tile's L1 is smaller)
            if (tl.l1.rd32(addr & ~3u) != hi.loads[j].second) return false;
            continue;
        }
        // (a sequence of 0: never written; the sequences start at 1)
        const uint32_t q[3] = {uint32_t(m.word.get(addr & ~3u)), mmio_seq4k(tile, addr & ~0xFFFu),
                               mmio_seq64(tile, addr & ~0xFFFFu)};
        for (uint32_t v : q)
            if (v && int32_t(v - hi.load_seq[j]) > 0) return false;
    }
    return true;
}

void Sim::mmio_bump(uint32_t tile, uint32_t addr, uint32_t n) {
    // (only what a loaded register's lookups in park_fresh can see: the words, or the blocks, the write logs)
    MmioLoaded& f = mmio_ld_[tile];
    if (n <= 16) {
        bool hit = false;
        for (uint32_t a = addr & ~3u; a < addr + n; a += 4) hit |= mmio_wtest(f, a >> 2);
        if (!hit) return;
        const uint32_t q = ++f.wseq;
        auto& m = mmio_seq_[tile];
        for (uint32_t a = addr & ~3u; a < addr + n; a += 4) m.word.set(a, q);
    } else if (n <= 0x1000) {
        if (!((f.b4 >> mmio_bit(addr >> 12)) & 1) && !((f.b4 >> mmio_bit((addr + n - 1) >> 12)) & 1)) return;
        const uint32_t q = ++f.wseq;
        for (const uint32_t blk : {addr & ~0xFFFu, (addr + n - 1) & ~0xFFFu}) {
            if (blk == 0xFFE80000u) f.seq_sem = q;
            else mmio_seq_[tile].blk4k.set(blk, q);
        }
    } else {
        uint64_t hit = 0;
        for (uint32_t a = addr & ~0xFFFFu; a < addr + n; a += 0x10000) hit |= f.b64 >> mmio_bit(a >> 16);
        if (!(hit & 1)) return;
        const uint32_t q = ++f.wseq;
        for (uint32_t a = addr & ~0xFFFFu; a < addr + n; a += 0x10000) {
            if ((a >> 19) == (0xFFB00000u >> 19)) f.seq64[(a >> 16) & 7] = q;
            else mmio_seq_[tile].blk64k.set(a, q);
        }
    }
}

// The core went once more round a loop whose registers and loaded values did not change and that wrote
// nothing: it will keep doing so until one of the locations it reads changes.
void Sim::park(uint32_t i, Hart& h) {
    HartInfo& hi = harts_[i];
    uint32_t tile = i / 5;
    hi.state = HartInfo::Parked;
    hi.park_since = hi.t;
    hi.wait_pc = hi.loop_branch;
    ST().parks++;
    if (trace_tile_ == int(tile) || trace_tile_ == -2) {
        fprintf(stderr, "park %u.%u t=%llu loop %x-%x watch", tile, i % 5, (unsigned long long)hi.t, hi.loop_target,
                hi.loop_branch);
        for (auto [a, v] : hi.loads) fprintf(stderr, " %x=%x", a, v);
        fprintf(stderr, "\n");
    }
    if (count_pcs) {
        auto r = std::make_pair(hi.loop_target, hi.loop_branch);
        auto& w = wait_loops[i];
        if (std::find(w.begin(), w.end(), r) == w.end()) w.push_back(r);
        // the last iteration: the pcs after the branch's previous occurrence in the ring, up to the branch
        const auto& ring = recent_pcs[i];
        const uint32_t n = recent_n[i], cap = uint32_t(ring.size());
        auto& wp = wait_pcs[i];
        for (uint32_t k = 1; k < cap && k <= n; k++) {
            uint32_t p = ring[(n - k) % cap];
            if (k > 1 && p == hi.loop_branch) break;
            if (std::find(wp.begin(), wp.end(), p) == wp.end()) wp.push_back(p);
        }
    }
    hi.watched.clear();
    Tile& tl = *chip.tiles[tile];
    for (auto [addr, v] : hi.loads) {  // L1 words and MMIO registers alike
        uint32_t a = addr & ~3u;
        if (std::find_if(hi.watched.begin(), hi.watched.end(), [&](auto& p) { return p.first == a; }) != hi.watched.end())
            continue;
        hi.watched.push_back({a, a < chip.spec.l1_bytes ? tl.l1.rd32(a) : 0});
        auto& wl = watch_[tile];
        WatchSum& ws = watch_bits_[tile];
        ws.bits |= 1ull << ((a >> 2) & 63), ws.lo = std::min(ws.lo, a), ws.hi = std::max(ws.hi, a);
        auto it = std::find_if(wl.begin(), wl.end(), [&](const WatchEnt& e) { return e.addr == a; });
        if (it == wl.end()) {
            std::vector<std::vector<uint32_t>>& sp = watch_spare_[tile];
            if (sp.empty()) {
                wl.push_back({a, {}});
            } else {  // (an emptied entry's list, its room kept: no allocation)
                wl.push_back({a, std::move(sp.back())});
                sp.pop_back();
            }
            it = wl.end() - 1;
        }
        it->harts.push_back(i);
    }
}

// (out of line, under trace_tx only) the parked word of hart i's wait now ending (Sim::wake_word)
void Sim::wake_word_note(uint32_t i) {
    const HartInfo& hi = harts_[i];
    Tile& tl = *chip.tiles[i / 5];
    WakeWord w{~0u, 0, 0, 0, hi.effects};
    for (auto [a, v] : hi.watched) {
        if (a >= chip.spec.l1_bytes) continue;
        const uint32_t now = tl.l1.rd32(a);
        if (w.addr == ~0u || (now != v && w.v_wake == w.v_park)) w.addr = a, w.v_park = v, w.v_wake = now;
    }
    wake_word.push_back(w);
}

// (poll_phase, out of line) the offset of the loop's first load from the iteration's start,
// from the log since the edge's last visit (the loop just closed: its loads are those of one iteration)
void Sim::loop_load_off(HartInfo& hi, uint32_t from) {
    const uint64_t len = hi.t - hi.loop_t0;
    uint32_t off = ~0u;
    for (size_t j = from; j < hi.log.size(); j++) off = std::min(off, uint32_t(hi.log[j].t - uint32_t(hi.loop_t0)));
    hi.loop_load = off < len ? off : 0;
}

// (poll_phase) a parked loop goes on round with its period on the device: the first iteration whose load comes
// poll_wake or more after the change sees it; that iteration starts at the parked time plus whole periods
static uint64_t phase_resume(uint64_t parked, uint64_t len, uint64_t load, uint64_t seen) {
    const uint64_t first = parked + load;
    return parked + (seen > first ? (seen - first + len - 1) / len * len : 0);
}

// (poll_phase, out of line) an iteration begun before the change (`s` < now) whose load comes after it: the core
// resumes at now with the instructions before the loop's first load free for now - s cycles (they read and write
// nothing shared: the load then comes at s + its offset, as on the device); a memory access ends the credit
void Sim::hart_credit(HartInfo& hi, Cls cls, uint64_t t_step) {
    if (cls == Cls::Load || cls == Cls::LoadMmio || cls == Cls::LoadLocal || cls == Cls::Store ||
        cls == Cls::StoreMmio || cls == Cls::StoreLocal || cls == Cls::Amo) {
        hi.credit = 0;
        return;
    }
    const uint64_t d = std::min<uint64_t>(hi.credit, hi.t - t_step);
    hi.t -= d, hi.credit -= uint32_t(d);
}

void Sim::wake(uint32_t i, uint64_t t) {
    HartInfo& hi = harts_[i];
    if (hi.state != HartInfo::Parked && hi.state != HartInfo::Stalled) return;
    uint64_t loop = hi.state == HartInfo::Parked ? hi.t - hi.loop_t0 : 0;
    uint64_t resume = std::max(hi.t, t + tm.poll_wake + loop);
    if (tm.poll_phase && loop) [[unlikely]] {
        const uint64_t s = phase_resume(hi.t, loop, hi.loop_load, t + tm.poll_wake);
        resume = std::max(s, t);
        hi.credit = uint32_t(resume - s);
    }
    hi.parked_cycles += resume - hi.park_since;
    if (trace_on(2)) {
        trace_evs.push_back({hi.park_since, resume, i / 5, 1, uint8_t(i % 5), 0, hi.wait_pc, H().cause});
        if (trace_tx) [[unlikely]] {
            wake_tx.push_back(H().cause_tx);
            wake_word_note(i);
        }
    }
    if (count_pcs) wait_cycles[i][hi.wait_pc] += resume - hi.park_since;
    hi.t = resume;
    hi.state = HartInfo::Ready;
    hi.log.clear();  // detect afresh
    hi.edges_reset();
    ST().wakes++;
    if (hq(i) > resume) {
        ghost(hq(i));
        hq_set(i, resume);
        push(resume, EV_HART, i);
    }
}

// Wakes the cores watching a word in [addr, addr + n): L1 words whose value is still the one the core saw keep
// it parked (a write of the same value changes nothing for a wait loop); MMIO registers always wake.
void Sim::l1_written(uint32_t tile, uint32_t addr, uint32_t n) {
    // (a read-only range's loads are not ordered, Sim::order: a core reading one runs on its own time, so a write
    // there during the run would be seen late; e.g. a semaphore polled by a loop that does not park)
    if (running_ && !readonly_.empty()) [[unlikely]]
        for (auto [lo, hi2] : readonly_)
            ORRERY_CHECK(addr >= hi2 || addr + n <= lo,
                       "a write into the read-only range [0x%x, 0x%x) at 0x%x (%u bytes, tile %u) during the run: its "
                       "loads are not ordered, so a core polling it would run ahead of this write", lo, hi2, addr, n,
                       tile);
    for (uint32_t d : done_words)
        if (d + 4 > addr && d < addr + n) {
            done_writes++;
            H().barrier = std::min(H().barrier, H().cur_time);  // (the run asks stop() once this event is over)
            if (on_done_write) on_done_write(tile, d, H().cur_time);
            if (d < chip.spec.l1_bytes && std::find(go_words.begin(), go_words.end(), d) != go_words.end())
                diag_done_word(tile, d);
        }
    if (addr >= chip.spec.l1_bytes) mmio_bump(tile, addr, n);
    else {
        if (Tile& td = *chip.tiles[tile]; td.dropped_any) [[unlikely]] td.clear_dropped(addr, n);
        if (diag_running_[tile] && !diag_host_ && diag_cb_on_) diag_cb_write(tile, addr, n);
    }
    auto& w = watch_[tile];
    if (w.empty()) return;
    if (n) {  // (no watched word in [addr, addr + n): no entry to look at; the words' span and bits from watch_bits_)
        const WatchSum& ws = watch_bits_[tile];
        if (uint64_t(ws.hi) + 4 <= addr || ws.lo >= uint64_t(addr) + n) return;
        const uint64_t w0 = addr >> 2, w1 = (uint64_t(addr) + n - 1) >> 2;
        uint64_t m = ~0ull;
        if (w1 - w0 < 63) {
            const uint64_t run = (2ull << (w1 - w0)) - 1;  // (w1 - w0 + 1 bits)
            const uint32_t s = uint32_t(w0 & 63);
            m = (run << s) | (s ? run >> (64 - s) : 0);
        }
        if (!(ws.bits & m)) return;
    }
    uint64_t t = H().cur_time;
    Tile& tl = *chip.tiles[tile];
    auto visit = [&](uint32_t a, std::vector<uint32_t>& list) {
        bool l1 = a < chip.spec.l1_bytes;
        uint32_t now_v = l1 ? tl.l1.rd32(a) : 0;
        size_t keep = 0;
        for (uint32_t i : list) {
            HartInfo& hi = harts_[i];
            if (hi.state != HartInfo::Parked) continue;  // stale entry
            bool same = false;
            if (l1)
                for (auto [wa, wv] : hi.watched)
                    if (wa == a) same = wv == now_v;
            if (same) list[keep++] = i;
            else wake(i, t);
        }
        list.resize(keep);
    };
    size_t gone = 0;  // (entries left out here: the summary below changes only with them)
    for (size_t k = 0; k < w.size();) {
        WatchEnt& e = w[k];
        if (e.addr + 4 > addr && e.addr < addr + n) visit(e.addr, e.harts);
        if (e.harts.empty()) {  // (the last entry in its place: the order does not matter)
            watch_spare_[tile].push_back(std::move(e.harts));  // (its room, for park)
            if (k + 1 != w.size()) e = std::move(w.back());
            w.pop_back();
            gone++;
        } else {
            k++;
        }
    }
    // (the summary of the entries left: made again only when one was left out, else kept as it is, the same value:
    // park adds an entry's bit and span to it, and nothing else changes the entries' words. The choice in calls of
    // their own: l1_written's control flow as its PGO profile has it)
    WatchSum ws = watch_sum_start(watch_bits_[tile], gone);
    for (const WatchEnt& e : watch_sum_entries(w, gone))
        ws.bits |= 1ull << ((e.addr >> 2) & 63), ws.lo = std::min(ws.lo, e.addr), ws.hi = std::max(ws.hi, e.addr);
    watch_bits_[tile] = ws;
}

// The diagnostics at a go word's write (Chip::note_diag 3 / 4; nothing in the timing reads them): its top byte 0 is
// the core's DONE (the firmware writes it once its kernels returned), else the go of the next program on it (the
// host's write). NoC responses of the core's transactions still on their way then are counted: at DONE, a kernel
// that returned without waiting for them (tt-metal's end-of-kernel rule for atomics; for writes it asks only that
// they left); at the go, one that will land after the next kernels' firmware read the NIU's counters (4).
void Sim::diag_done_word(uint32_t tile, uint32_t d) {
    const Tile& tl = *chip.tiles[tile];
    uint32_t rw = 0, at = 0, nocs = 0;
    const NocRegs::DiagIssue *who_at = nullptr, *who_rw = nullptr;
    for (uint32_t n = 0; n < chip.spec.nocs && n < 2; n++) {
        const NocRegs& r = tl.noc[n];
        const uint32_t s = r.rw_pending;
        if (!s && !r.at_outstanding) continue;
        nocs |= 1u << n;
        rw += s, at += r.at_outstanding;
        if (r.at_outstanding && !who_at) who_at = &r.diag_at;
        if (s && !who_rw) who_rw = &r.diag_rw;
    }
    const bool done = !(tl.l1.rd32(d) >> 24);
    diag_running_[tile] = !done;  // (the CB check runs between a go and its DONE)
    if (!done && psem_marked_) [[unlikely]] psem_cur_[tile] = psem_own_[tile];  // (this program's argument words)
    if (done && diag_psem_on_ && !psem_[tile].empty()) [[unlikely]] diag_psem_done(tile);
    if (!nocs) [[likely]] return;
    const NocRegs::DiagIssue* who = who_at ? who_at : who_rw;  // (an atomic's first: the kind tt-metal's rule names)
    chip.note_diag(done ? 3 : 4, {tile, who->hart, who->pc, nocs | std::min(rw, 0xFFFu) << 8 | std::min(at, 0xFFFu) << 20,
                                  who->far, H().cur_time});
}

// A multicast for the crossings' diagnostic (Sim::McChain): its routers - the way from the sender to its rectangle's
// start corner (NoC 0: the smallest corner, x then y increasing; NoC 1: the largest, decreasing, y first when
// noc1_y_first: route_links' order) and the rectangle's - joined to the sender's open linked chain on that NoC (a
// linked packet opens or extends it, the first unlinked one closes it); then every other sender's chain on the NoC
// whose time [t0, t1] meets this one's and whose routers meet its is counted once a pair (Chip::note_diag 6: chan =
// the other tile | noc << 16, addr = the routers shared | this chain's first rectangle << 32).
void Sim::diag_mc(const Tile& t, uint32_t noc, const NocTxn& x, uint64_t t0, uint64_t t1) {
    const uint32_t key = t.id * chip.spec.nocs + noc;
    if (!x.linked && diag_mc_mode_ < 2 && mc_open_[key] < 0) return;  // (a lone unlinked multicast: not a held tree)
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    std::vector<uint64_t> nodes((size_t(gx) * gy + 63) / 64, 0);
    auto mark = [&](int xx, int yy) { const size_t b = size_t(yy) * gx + xx; nodes[b >> 6] |= 1ull << (b & 63); };
    for (uint32_t yy = x.mc_y0; yy <= x.mc_y1; yy++)
        for (uint32_t xx = x.mc_x0; xx <= x.mc_x1; xx++) mark(int(xx), int(yy));
    {
        int px = int(t.px), py = int(t.py);
        const int sx = noc ? int(x.mc_x1) : int(x.mc_x0), sy = noc ? int(x.mc_y1) : int(x.mc_y0);
        const int step = noc ? -1 : 1;
        for (int pass = 0; pass < 2; pass++) {
            const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
            for (int guard = 0; guard < 128; guard++) {
                mark(px, py);
                if (xdim ? px == sx : py == sy) break;
                if (xdim) px = ((px + step) % gx + gx) % gx;
                else py = ((py + step) % gy + gy) % gy;
            }
        }
    }
    std::lock_guard<std::mutex> lock(mc_mu_);
    if (mc_chains_.size() > 4096) {  // (closed chains long done let go; the open ones kept, their indices remapped)
        std::vector<McChain> keep;
        std::vector<int32_t> remap(mc_chains_.size(), -1);
        for (size_t i = 0; i < mc_chains_.size(); i++)
            if (mc_chains_[i].open || mc_chains_[i].t1 + 200000 > t0) remap[i] = int32_t(keep.size()), keep.push_back(std::move(mc_chains_[i]));
        for (auto& o : mc_open_)
            if (o >= 0) o = remap[size_t(o)];
        mc_chains_ = std::move(keep);
    }
    int32_t ci = mc_open_[key];
    if (ci < 0) {
        McChain c;
        c.tile = t.id, c.noc = noc, c.id = mc_next_id_++, c.t0 = t0, c.t1 = t1, c.open = x.linked;
        c.nodes = std::move(nodes);
        c.rect = x.mc_x0 | x.mc_y0 << 8 | x.mc_x1 << 16 | x.mc_y1 << 24;
        mc_chains_.push_back(std::move(c));
        ci = int32_t(mc_chains_.size() - 1);
        if (x.linked) mc_open_[key] = ci;
    } else {
        McChain& c = mc_chains_[size_t(ci)];
        for (size_t i = 0; i < nodes.size(); i++) c.nodes[i] |= nodes[i];
        c.t1 = std::max(c.t1, t1);
        if (!x.linked) c.open = false, mc_open_[key] = -1;
    }
    McChain& me = mc_chains_[size_t(ci)];
    constexpr uint64_t INF = ~0ull;
    for (McChain& o : mc_chains_) {
        if (&o == &me || o.noc != noc || o.tile == me.tile) continue;
        const uint64_t a1 = me.open ? INF : me.t1, b1 = o.open ? INF : o.t1;
        if (!(me.t0 < b1 && o.t0 < a1)) continue;  // (not in flight together)
        if (std::find(me.met.begin(), me.met.end(), o.id) != me.met.end()) continue;
        uint32_t shared = 0;
        for (size_t i = 0; i < me.nodes.size(); i++) shared += uint32_t(__builtin_popcountll(me.nodes[i] & o.nodes[i]));
        if (!shared) continue;
        me.met.push_back(o.id);
        o.met.push_back(me.id);
        const Hart* h = t.mmio_hart;
        chip.note_diag(6, {t.id, h ? h->id : 0xFFu, h ? h->pc : 0u, o.tile | noc << 16,
                           uint64_t(shared) | uint64_t(me.rect) << 32, t0});
    }
}

// The multicast-with-DRAM-reads diagnostic (Chip::note_diag 7; ChipSpec::noc_mc_dram_read_jam_readers, ORRERY_DIAG_MCDR
// overrides it): its counters, one a tile and NoC and one a NoC.
void Sim::diag_mcdr_init() {
    diag_mcdr_min_ = chip.spec.noc_mc_dram_read_jam_readers;
    if (const char* e = getenv("ORRERY_DIAG_MCDR")) diag_mcdr_min_ = uint32_t(atoi(e));
    diag_mcdr_on_ = diag_mcdr_min_ > 0;
    const size_t n = chip.tiles.size() * chip.spec.nocs, k = chip.spec.nocs;
    mcdr_rd_until_.reset(new std::atomic<uint64_t>[n]());
    mcdr_rd_async_.reset(new std::atomic<uint32_t>[n]());
    mcdr_noted_.reset(new std::atomic<uint32_t>[n]());
    mcdr_mc_until_.reset(new std::atomic<uint64_t>[k]());
    mcdr_mc_tile_.reset(new std::atomic<uint32_t>[k]());
    mcdr_mc_id_.reset(new std::atomic<uint32_t>[k]());
}

// A Tensix tile's DRAM read issued at `now` on `noc`: its data landing at `landed` (0: not known yet, the response
// scheduled later: diag_mcdr_resp). Counted (once a reading tile a multicast) when a Tensix multicast on that NoC is
// still being sent and the reading tiles on it (this one too) are enough.
void Sim::diag_mcdr_read(const Tile& t, uint32_t noc, uint64_t now, uint64_t landed) {
    if (chip.coord_kind_q(t.phys_coord()).first != 'T') return;
    const size_t key = size_t(t.id) * chip.spec.nocs + noc;
    if (landed) {
        uint64_t cur = mcdr_rd_until_[key].load(std::memory_order_relaxed);
        while (cur < landed && !mcdr_rd_until_[key].compare_exchange_weak(cur, landed, std::memory_order_relaxed)) {}
    } else {
        mcdr_rd_async_[key].fetch_add(1, std::memory_order_relaxed);
    }
    if (mcdr_mc_until_[noc].load(std::memory_order_relaxed) <= now) [[likely]] return;
    const uint32_t id = mcdr_mc_id_[noc].load(std::memory_order_relaxed);
    if (mcdr_noted_[key].load(std::memory_order_relaxed) == id || mcdr_readers(noc, now) < diag_mcdr_min_) return;
    if (mcdr_noted_[key].exchange(id, std::memory_order_relaxed) == id) return;
    const Hart* h = t.mmio_hart;
    const uint32_t sender = mcdr_mc_tile_[noc].load(std::memory_order_relaxed);
    chip.note_diag(7, {t.id, h ? h->id : 0xFFu, h ? h->pc : 0u, (sender & 0xFFFF) | noc << 16 | 1u << 24,
                       mcdr_mc_until_[noc].load(std::memory_order_relaxed) - now, now});
}

// The response of a Tensix tile's DRAM read counted as not known at its issue (diag_mcdr_read with 0), landing at
// `landed`.
void Sim::diag_mcdr_resp(uint32_t tile, uint32_t noc, uint64_t landed) {
    if (chip.coord_kind_q(chip.tiles[tile]->phys_coord()).first != 'T') return;
    const size_t key = size_t(tile) * chip.spec.nocs + noc;
    uint64_t cur = mcdr_rd_until_[key].load(std::memory_order_relaxed);
    while (cur < landed && !mcdr_rd_until_[key].compare_exchange_weak(cur, landed, std::memory_order_relaxed)) {}
    uint32_t a = mcdr_rd_async_[key].load(std::memory_order_relaxed);
    while (a && !mcdr_rd_async_[key].compare_exchange_weak(a, a - 1, std::memory_order_relaxed)) {}
}

// A Tensix multicast issued on `noc` at `now`, its port done sending it at `sent`: counted when enough Tensix tiles of
// this chip have DRAM reads on their way on that NoC (chan's low 16 bits: how many), then the NoC's window of a
// multicast being sent extended to `sent` (a new window id: each reading tile counted again in it).
uint32_t Sim::mcdr_readers(uint32_t noc, uint64_t now) const {
    uint32_t readers = 0;
    for (uint32_t u = 0; u < chip.tiles.size(); u++) {
        const size_t key = size_t(u) * chip.spec.nocs + noc;
        if (mcdr_rd_async_[key].load(std::memory_order_relaxed) || mcdr_rd_until_[key].load(std::memory_order_relaxed) > now)
            readers++;
    }
    return readers;
}

void Sim::diag_mcdr_mc(const Tile& t, uint32_t noc, uint64_t now, uint64_t sent) {
    const uint32_t readers = mcdr_readers(noc, now);
    if (readers && readers >= diag_mcdr_min_) {
        const Hart* h = t.mmio_hart;
        chip.note_diag(7, {t.id, h ? h->id : 0xFFu, h ? h->pc : 0u, std::min(readers, 0xFFFFu) | noc << 16,
                           sent - now, now});
    }
    uint64_t cur = mcdr_mc_until_[noc].load(std::memory_order_relaxed);
    while (cur < sent && !mcdr_mc_until_[noc].compare_exchange_weak(cur, sent, std::memory_order_relaxed)) {}
    mcdr_mc_tile_[noc].store(t.id, std::memory_order_relaxed);
    mcdr_mc_id_[noc].fetch_add(1, std::memory_order_relaxed);
}

// A NoC atomic landed at `addr` of the tile at `coord` (Chip::note_diag 8): a Tensix L1 word above that tile's static
// CB region is a persistent semaphore's place; it is marked raised for the tile's next DONE.
void Sim::diag_psem_atomic(uint32_t coord, uint64_t addr) {
    Tile* d = chip.tile_at(coord);
    if (!d || d->kind != 'T' || addr >= chip.spec.l1_bytes) return;
    const CbRegion& g = diag_cbs_[d->id];
    if (!g.top || addr < g.top) return;  // (no program's CBs known yet, or in or below them: the program's own state)
    std::lock_guard<std::mutex> lock(psem_mu_);
    auto& ws = psem_[d->id];
    for (PsemWord& w : ws)
        if (w.addr == addr) {
            w.touched = true;
            return;
        }
    if (ws.size() < kPsemWords) {
        PsemWord w;
        w.addr = uint32_t(addr), w.touched = true;
        ws.push_back(w);
    }
}

// A tile's DONE (Chip::note_diag 8 / 9): each of its persistent semaphore words raised since its last DONE takes its
// value now into its last three; a word not raised by this program is only looked at for a fall. A value below the
// last one is a fall (the count was set back, e.g. by the receiver that waited for it: diag_psem_fall). Three that grow
// are judged against the bound at once after a fall (9 / 8), held before one (Sim::PsemWord); each word is counted
// once as 8 and once as 9 at most.
void Sim::diag_psem_done(uint32_t tile) {
    std::lock_guard<std::mutex> lock(psem_mu_);
    const Tile& tl = *chip.tiles[tile];
    const auto& own = psem_cur_[tile];
    for (PsemWord& w : psem_[tile]) {
        // (a program that does not take the word as an argument: not its count's owner, its DONE says nothing of it)
        if (psem_marked_ && std::find(own.begin(), own.end(), w.addr) == own.end()) continue;
        const uint32_t x = tl.l1.rd32(w.addr);
        if (!w.touched) {  // (a program that did not raise it: only a fall is looked for, e.g. its receiver set it back)
            if (w.n >= 1 && x < w.v[2]) diag_psem_fall(tile, w);
            continue;
        }
        w.touched = false;
        if (w.n >= 1 && x < w.v[2]) diag_psem_fall(tile, w);
        w.v[0] = w.v[1], w.v[1] = w.v[2], w.v[2] = x;
        w.n++;
        if (w.n >= 3 && !w.noted && w.v[0] < w.v[1] && w.v[1] < w.v[2]) {
            const Chip::DiagFirst f{tile, 0xFFu, 0u, w.v[2], w.addr, H().cur_time};
            if (!w.fell) {  // (held: judged at the next fall, or counted as 8 when read)
                if (!w.pend) w.pend = true, w.pend_first = f;
                w.pend_top = std::max(w.pend_top, w.v[2]);
            } else if (w.v[2] <= w.bound) {
                if (!w.bounded) w.bounded = true, chip.note_diag(9, f);
            } else {
                w.noted = true;
                chip.note_diag(8, f);
            }
        }
    }
}

// A fall of a persistent semaphore word's value (below its last value at a DONE after a program that raised it): the
// count was set back. `bound` keeps the largest value a fall came from; a held growth is judged against it (9 within
// it, 8 past it).
void Sim::diag_psem_fall(uint32_t tile, PsemWord& w) {
    (void)tile;
    w.fell = true;
    w.bound = std::max(w.bound, w.v[2]);
    if (!w.pend) return;
    w.pend = false;
    if (w.pend_top <= w.bound) {
        if (!w.bounded) w.bounded = true, chip.note_diag(9, w.pend_first);
    } else if (!w.noted) {
        w.noted = true;
        chip.note_diag(8, w.pend_first);
    }
}

uint64_t Sim::diag_psem_pending(Chip::DiagFirst* first) {
    std::lock_guard<std::mutex> lock(psem_mu_);
    uint64_t n = 0;
    for (const auto& ws : psem_)
        for (const PsemWord& w : ws)
            if (w.pend && !w.noted) {
                if (first && (!n || w.pend_first.t < first->t)) *first = w.pend_first;
                n++;
            }
    return n;
}

// The static CBs of a tile's program from its payload ranges (Sim::diag_cbs_): sorted, the run from the lowest one up
// while the next starts within 64 bytes of the run's end (the allocator's alignment); a CB past a larger gap is on a
// buffer (a globally allocated address) and stays out, as the buffers above the run do.
void Sim::diag_cb_region(uint32_t tile) {
    CbRegion& g = diag_cbs_[tile];
    g = {};
    auto r = payload_[tile];
    if (r.empty()) return;
    std::sort(r.begin(), r.end());
    g.lo = r[0].first, g.top = r[0].second;
    for (auto [lo, hi] : r) {
        if (lo > g.top + 64) break;
        g.top = std::max(g.top, hi);
        g.cbs.push_back({lo, hi});
    }
}

// A kernel's write into L1 while its tile runs a program (a core's store, a NoC write's or read's landing, a DMA's;
// not the host's): inside the static CB region [lo, top) but in no CB (1), or starting in a CB and running past its
// end into the next or a gap (2). Chip::note_diag 5: chan = 1 / 2 | the bytes << 8 (24 bits); hart / pc the core's
// for its own store, else 0xFF / 0 (a landing). A write that lands wholly inside the next CB is not seen (that needs
// the CBs' pointers), nor one past the run (the buffers there are not known).
void Sim::diag_cb_write(uint32_t tile, uint32_t addr, uint32_t n) {
    const CbRegion& g = diag_cbs_[tile];
    if (addr >= g.top || uint64_t(addr) + n <= g.lo) [[likely]] return;
    bool starts = false;
    for (auto [lo, hi] : g.cbs) {
        if (addr >= lo && uint64_t(addr) + n <= hi) return;
        starts |= addr >= lo && addr < hi;
    }
    const Tile& tl = *chip.tiles[tile];
    const Hart* h = tl.store_hart;
    chip.note_diag(5, {tile, h ? h->id : 0xFFu, h ? h->pc : 0u, (starts ? 2u : 1u) | std::min(n, 0xFFFFFFu) << 8, addr,
                       H().cur_time});
}

void Sim::host_written(uint32_t tile, uint32_t addr, uint32_t n) {
    H().cause = 5u << 28;
    H().cause_tx = ~0u;
    H().cur_dom = ~0u;
    H().cur_time = H().now;  // not the last agent's time (another run on this thread may have left it)
    cnow_set(H().now);
    diag_host_ = true;  // (the host's write: not a kernel's, for the CB check)
    l1_written(tile, addr, n);
    diag_host_ = false;
}

void Sim::mmio_written(uint32_t tile, uint32_t addr) {
    uint64_t t = H().cur_time;
    if (addr >= 0xFFB80000u && addr < 0xFFB80024u && look_ && mopcfg_free_) return;  // MOP config: no core reads it
    if (tm.rv_icache && addr >= TENSIX_CFG_BASE && addr <= TENSIX_CFG_LIMIT) [[unlikely]] {
        // RISCV_IC_INVALIDATE: the firmware empties the named cores' instruction caches (bit i: core i, BRISC,
        // TRISC0 .. 2, NCRISC) before every program
        static const CfgField* const icf = find_cfg_field("RISCV_IC_INVALIDATE_InvalidateAll");
        if ((addr - TENSIX_CFG_BASE) / 4 == icf->reg) {
            const uint32_t mask = (chip.tiles[tile]->tcfg[icf->reg] >> icf->shift) & ((1u << icf->size) - 1);
            for (uint32_t rv = 0; rv < 5; rv++)
                if (mask & (1u << rv)) harts_[tile * 5 + rv].ic.invalidate();
        }
    }
    if (addr >= 0xFFB40000u && addr <= 0xFFB7FFFFu) return l1_written(tile, addr & ~0xFFFu, 0x1000);  // a stream's registers
    if (addr >= 0xFFB20000u && addr <= 0xFFB3FFFFu) return l1_written(tile, addr & ~0xFFFFu, 0x10000);  // a NoC's
    if (addr >= 0xFFE80000u && addr <= 0xFFEA0FFFu) {  // PC buffer: the Tensix semaphores
        l1_written(tile, 0xFFE80000u, 0x1000);
        return wake_threads(tile, t);
    }
    if (addr >= 0xFFEC0000u && addr <= 0xFFEC3FFFu) {  // mailboxes
        mmio_bump(tile, addr, 4);
        return wake_stalled(tile, t);
    }
    l1_written(tile, addr & ~3u, 4);
}

void Sim::tile_change(uint32_t tile, uint64_t t) {
    if (t == ~0ull) t = H().cur_time;
    wake_stalled(tile, t);
    wake_threads(tile, t);
}

// The cores held on a mailbox (or the PC buffer's PC): a mailbox changed at t, each tries again.
void Sim::wake_stalled(uint32_t tile, uint64_t t) {
    auto& ps = tts_[tile].stalled[3];
    if (ps.empty()) return;
    std::vector<uint32_t> go;
    go.swap(ps);
    for (uint32_t i : go) wake(i, t);
}

// The cores held on thread th (a push, MOP_SYNC, TENSIX_SYNC): each whose hold ends at a time known from what the
// thread has issued goes on then (wake: poll_wake after it). The ones still held stay in their order.
void Sim::recheck_held(uint32_t tile, uint32_t th) {
    auto& ps = tts_[tile].stalled[th];
    size_t keep = 0;
    for (size_t r = 0, n = ps.size(); r < n; r++) {
        const uint32_t i = ps[r];
        const uint64_t at = held_ready(tile, th, i);
        if (at != ~0ull) wake(i, at);
        else ps[keep++] = i;
    }
    ps.resize(keep);
}

// When the hold of core i on thread th ends, from the thread's front end as the engine has run it: the time the
// expander went idle and the issue times of the instructions that left the FIFO (each keeps its room until then).
// ~0ull while it depends on instructions the thread has not issued yet. The answer is the earliest time the core's
// access would go, whenever it is asked (the holds only loosen as the thread issues).
uint64_t Sim::held_ready(uint32_t tile, uint32_t th, uint32_t i) {
    TensixFront& f = chip.tiles[tile]->tt;
    const uint8_t kind = harts_[i].stall_kind;
    if (kind == 1) return f.th_[th].mop.busy ? ~0ull : f.th_[th].mop_idle_at;
    if (f.expanding(th)) return ~0ull;
    const auto& ah = f.th_[th].ahead;
    if (kind == 2) {
        if (!f.th_[th].fifo.empty()) return ~0ull;
        uint64_t at = std::max(f.th_[th].exp_idle_at, tts_[tile].th[th].last_done);
        return ah.empty() ? at : std::max(at, ah.back());
    }
    // a push (kind 0, or 4 past the MOP expander): the earliest of the expander's idle time and the issue times at
    // which the room is there (it only grows with time)
    const bool bypass = kind == 4;
    const uint64_t e = f.th_[th].exp_idle_at;
    const size_t n = ah.size();
    if (!bypass && f.gate_fifo) {
        // (the same probes as below with can_push's answer worked out once: at a time at it fits when the expander
        // is idle by then and enough early-issued instructions have issued, push_threshold not depending on the
        // time; the last probe's time is left in f.now as the probes below leave it)
        const bool quick = f.th_[th].raw.size() + f.th_[th].ahead_raw.size() < f.th_[th].mop_buffer;
        const int64_t thr = quick ? INT64_MIN : f.push_threshold(th);
        auto fits_at = [&](uint64_t at) {
            return f.th_[th].exp_idle_at <= at && (thr == INT64_MIN || f.ahead_issued(th, thr - int64_t(f.gate_fifo), at));
        };
        uint64_t probe = n ? std::max(e, ah[n - 1]) : e;
        if (!fits_at(probe)) {
            f.now = probe;
            return ~0ull;
        }
        if (fits_at(e)) {
            f.now = e;
            return e;
        }
        size_t lo = 0, hi = n - 1;
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            probe = std::max(e, ah[mid]);
            if (fits_at(probe)) hi = mid;
            else lo = mid + 1;
        }
        f.now = probe;
        return std::max(e, ah[lo]);
    }
    auto fits = [&](uint64_t at) {
        f.now = at;
        return f.can_push(th, bypass);
    };
    if (!fits(n ? std::max(e, ah[n - 1]) : e)) return ~0ull;
    if (fits(e)) return e;
    size_t lo = 0, hi = n - 1;  // the first ahead[j] at which it fits
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (fits(std::max(e, ah[mid]))) hi = mid;
        else lo = mid + 1;
    }
    return std::max(e, ah[lo]);
}

void Sim::wake_threads(uint32_t tile, uint64_t t) {
    TtState& s = tts_[tile];
    for (uint32_t th = 0; th < kTtThreads; th++) {
        Thread& T = s.th[th];
        if (!wake_ok(tile, th, T)) continue;  // (blocked, and not a SEMWAIT that stalls again)
        T.blocked = false;
        uint64_t at = std::max(T.t, t);
        T.t = at;
        if (tq(tile, th) > at) {
            ghost(tq(tile, th));
            tq_set(tile, th, at);
            push(at, EV_THREAD, tile * kTtThreads + th);
        }
    }
}

// ---------------------------------------------------------------- NoC

uint32_t Sim::hops(uint32_t noc, uint32_t from, uint32_t to) const {
    int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    int fx = int(from & 63), fy = int(from >> 6), tx = int(to & 63), ty = int(to >> 6);
    int dx = noc ? fx - tx : tx - fx, dy = noc ? fy - ty : ty - fy;  // NoC0 runs +x/+y, NoC1 -x/-y, both wrapping
    dx = (dx % gx + gx) % gx;
    dy = (dy % gy + gy) % gy;
    return uint32_t(dx + dy);
}

uint64_t Sim::route_links(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len, bool response) {
    // (noc_link_vc_split: a response books the links' response timeline, swapped in for this call)
    struct Swap {
        Sim* s = nullptr;
        void go() {
            s->link_free_.swap(s->link_free_resp_), s->link_last_ser_.swap(s->link_last_ser_resp_), s->link_bs_.swap(s->link_bs_resp_);
            s->link_cal_.swap(s->link_cal_resp_);  // (noc_link_gaps; empty when off)
        }
        ~Swap() { if (s) go(); }
    } sw;
    if (tm.noc_link_vc_split && link_free_resp_.size() != link_free_.size()) {
        link_free_resp_.assign(link_free_.size(), 0);
        link_last_ser_.assign(link_free_.size(), 0);
        link_last_ser_resp_.assign(link_free_.size(), 0);
        link_bs_.assign(link_free_.size(), 0);
        link_bs_resp_.assign(link_free_.size(), 0);
    }
    if (response && tm.noc_link_vc_split) {
        sw.s = this;
        sw.go();
    }
    // (now link_free_ is this packet's class and, with the split, link_free_resp_ the other's)
    if (tm.noc_link_vc_split == 3) return route_links_ps(noc, from, to, t, len, response);
    const uint64_t r = route_links_raw(noc, from, to, t, len, response);
    if (tm.noc_link_vc_split != 2) return r;
    // 2: the other class's booked time on each link of the path shares the rate with this packet: the overlap counts
    // twice for this one and pushes the other's booking by as much
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    int x = int(from & 63), y = int(from >> 6);
    const int tx = int(to & 63), ty = int(to >> 6);
    const int step = noc ? -1 : 1;
    const uint32_t lbpc = response && tm.noc_link_resp_bytes_per_cycle ? tm.noc_link_resp_bytes_per_cycle : tm.noc_link_bytes_per_cycle;
    const uint64_t ser = (len + lbpc - 1) / lbpc;
    uint64_t at = t, extra = 0;
    for (int pass = 0; pass < 2; pass++) {
        const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
        while (xdim ? x != tx : y != ty) {
            const size_t li = ((size_t(noc) * 2 + (xdim ? 0 : 1)) * gy + y) * gx + x;
            // (the overlap of [at, at + ser] with the other class's last packet here, [free - its length, free])
            uint64_t& other = link_free_resp_[li];
            const uint64_t o_lo = other - std::min(other, link_last_ser_resp_[li]);
            const uint64_t lo = std::max(at, o_lo), hi = std::min(at + ser, other);
            // (sharing the rate over an overlap of o costs the pair o: each about half of it)
            const uint64_t o = hi > lo ? (hi - lo + 1) / 2 : 0;
            if (o) {
                other += o;
                link_free_[li] += o;
                extra = std::max(extra, o);
            }
            link_last_ser_[li] = ser + o;
            at += tm.noc_hop;
            if (xdim) x = ((x + step) % gx + gx) % gx; else y = ((y + step) % gy + gy) % gy;
        }
    }
    return r + extra;
}

uint64_t Sim::route_links_ps(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len, bool response) {
    // noc_link_vc_split 3 (link_free_ this packet's class, link_free_resp_ the other's): the path's links, this
    // packet's start on each after its own class's queue, then processor sharing with the other class's remaining
    // work there
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    int x = int(from & 63), y = int(from >> 6);
    const int tx = int(to & 63), ty = int(to >> 6);
    const int step = noc ? -1 : 1;
    size_t lis[128];
    uint64_t old[128];
    int n = 0;
    for (int pass = 0; pass < 2; pass++) {
        const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
        while ((xdim ? x != tx : y != ty) && n < 128) {
            lis[n] = ((size_t(noc) * 2 + (xdim ? 0 : 1)) * gy + y) * gx + x;
            old[n] = link_free_[lis[n]];
            n++;
            if (xdim) x = ((x + step) % gx + gx) % gx; else y = ((y + step) % gy + gy) % gy;
        }
    }
    const uint64_t r = route_links_raw(noc, from, to, t, len, response);
    const uint32_t lbpc = response && tm.noc_link_resp_bytes_per_cycle ? tm.noc_link_resp_bytes_per_cycle : tm.noc_link_bytes_per_cycle;
    if (!lbpc) return r;
    const uint64_t ser = (len + lbpc - 1) / lbpc;
    const uint64_t vw = tm.noc_link_vc_weight;
    uint64_t extra = 0;
    for (int i = 0; i < n; i++) {
        const size_t li = lis[i];
        const uint64_t s = std::max(t + uint64_t(i) * tm.noc_hop, old[i]);
        // (this class's busy period: a new one after an idle gap)
        if (s > old[i] || !link_last_ser_[li]) link_bs_[li] = s, link_last_ser_[li] = 0;
        link_last_ser_[li] += ser;
        // (the other class's remaining work at s: its period's work spread over the period's time)
        const uint64_t fo = link_free_resp_[li], bo = link_bs_resp_[li], wo = link_last_ser_resp_[li];
        uint64_t o = 0;
        if (wo && fo > s) {
            if (bo >= s) {
                if (bo < s + ser) o = std::min(s + ser - bo, wo);
            } else {
                const uint64_t rem = (fo - s) * wo / (fo - bo);
                o = std::min(ser, rem);
            }
            // (noc_link_vc_weight W > 1: the response class has W times the write class's share of the link: a response
            // pays 1 / W of the overlap, a write up to W times its own time, never more than the responses' work there)
            if (o && vw > 1) o = response ? o / vw : std::min<uint64_t>(Timing::rem_of(fo, bo, wo, s), uint64_t(ser) * vw);
        }
        if (o) {
            link_free_[li] += o;
            link_free_resp_[li] += o;
            extra = std::max(extra, o);
        }
    }
    return r + extra;
}

uint64_t Sim::in_share_(NocPort& p, uint64_t s, uint64_t ser, bool resp) {
    // noc_in_vc: the NIU's intake shared by its two classes (the read responses; the writes) as noc_link_vc_split 3
    // shares a link: this transfer starts after its own class's queue, then takes as long again as the other class's
    // remaining work there (at most its own time), and pushes the other class's queue by as much
    uint64_t& own_free = resp ? p.in_free_r : p.in_free;
    uint64_t& own_bs = resp ? p.in_bs_r : p.in_bs_w;
    uint64_t& own_w = resp ? p.in_w_r : p.in_w_w;
    uint64_t& oth_free = resp ? p.in_free : p.in_free_r;
    const uint64_t oth_bs = resp ? p.in_bs_w : p.in_bs_r, oth_w = resp ? p.in_w_w : p.in_w_r;
    if (s > own_free || !own_w) own_bs = s, own_w = 0;  // (a new busy period after an idle gap)
    own_w += ser;
    uint64_t o = 0;
    if (oth_w && oth_free > s) {
        if (oth_bs >= s) {
            if (oth_bs < s + ser) o = std::min(s + ser - oth_bs, oth_w);
        } else {
            o = std::min(ser, (oth_free - s) * oth_w / (oth_free - oth_bs));
        }
    }
    if (tm.noc_in_vc == 3) return 0;  // (3: two queues, no sharing: the links before it share already, vc split 3)
    if (tm.noc_in_vc == 2) {  // (2: the responses first: a response does not wait, the writes take its overlap)
        if (resp) oth_free += o;
        return resp ? 0 : o;
    }
    oth_free += o;
    return o;
}

void Sim::link_gaps_refit_(const size_t* li, int n, uint64_t ser, uint64_t* hs) {
    // noc_link_gaps_hold 1: a wormhole holds each link of its path from its head's entry until its tail has passed
    // (noc_link_hold of the wait downstream), so the gap its head takes must fit that whole hold, not only its own
    // bytes: a head whose hold meets a later booking moves past it, and the heads after it follow. The holds grow as a
    // head downstream moves, so the check runs again from the first link until no head moves
    for (int it = 0; it < 64; it++) {
        const uint64_t hl = hs[n - 1];
        int moved = -1;
        for (int i = 0; i < n; i++) {
            const uint64_t own = hs[i] + ser;
            const uint64_t stream = hl - uint64_t(n - 1 - i) * tm.noc_hop + ser;
            const uint64_t end = own + (stream > own ? (stream - own) * tm.noc_link_hold / 100 : 0);
            const uint64_t s = link_gap_fit(li[i], hs[i], end - hs[i]);
            if (s != hs[i]) {
                hs[i] = s;
                moved = i;
                break;
            }
        }
        if (moved < 0) return;
        for (int j = moved + 1; j < n; j++) hs[j] = link_gap_fit(li[j], std::max(hs[j], hs[j - 1] + tm.noc_hop), ser);
    }
    // (not settled in 64 rounds: every head after its link's last booking, which always fits)
    uint64_t hd = hs[0];
    for (int i = 0; i < n; i++) {
        if (i) hd = std::max(hd + tm.noc_hop, hs[i]);
        const auto& c = link_cal_[li[i]];
        hd = std::max(hd, c.empty() ? 0 : c.back().second);
        hs[i] = hd;
    }
}

void Sim::link_wbp_set(const uint64_t* hs, int n, uint32_t len, uint64_t ser) {
    // (noc_link_wbp: the routers' buffers, noc_link_buffer each, take the packet's first ceil(len / buffer) - 1
    // links' worth; its tail leaves the sender once its head has entered the link after those: a head held
    // further on stops the sender only once those buffers are full)
    // (noc_link_wbp 1: noc_link_buffer a router; >= 2: that many bytes a router)
    const uint64_t buf = tm.noc_link_wbp >= 2 ? tm.noc_link_wbp : tm.noc_link_buffer;
    const int m = std::min<int>(n - 1, int((len + buf - 1) / buf) - 1);
    link_tail_out_ = hs[m] - uint64_t(m) * tm.noc_hop + ser;
}

uint64_t Sim::write_tail_held(NocPort& out, uint64_t sent) {
    // noc_link_wbp: the sender's port (and the write's sent counters) held until its tail entered the first link
    if (link_tail_out_ <= sent) return sent;
    out.out_free = std::max(out.out_free, link_tail_out_);
    return link_tail_out_;
}

void Sim::link_run_note_(size_t li, uint64_t s, uint64_t f_old) {
    // dram_write_net_links 2: a booking from s on a link free at f_old: past f_old a new busy run (the old one kept as
    // the run before), else the current run goes on
    if (s > f_old) {
        link_prun_s_[li] = link_run_s_[li], link_prun_e_[li] = f_old;
        link_run_s_[li] = s;
    }
}


uint64_t Sim::link_gap_fit(size_t li, uint64_t at, uint64_t len) {
    // noc_link_gaps: the earliest s >= at with [s, s + len) clear of the link's booked intervals (by start)
    if (link_cal_.size() != link_free_.size()) link_cal_.assign(link_free_.size(), {});
    auto& c = link_cal_[li];
    uint64_t s = at;
    for (const auto& [a, b] : c) {
        if (b <= s) continue;
        if (a >= s + len) break;
        s = b;
    }
    return s;
}

void Sim::link_gap_book(size_t li, uint64_t s, uint64_t e) {
    if (link_cal_.size() != link_free_.size()) link_cal_.assign(link_free_.size(), {});
    auto& c = link_cal_[li];
    // (intervals long past cannot meet a booking any more: a link's bookings start at or after their packet's issue)
    while (!c.empty() && c.front().second + 200000 <= s) c.erase(c.begin());
    auto it = c.insert(std::upper_bound(c.begin(), c.end(), std::make_pair(s, e)), {s, e});
    // (touching or overlapping neighbours become one interval: back-to-back packets keep the list short)
    if (it != c.begin() && std::prev(it)->second >= it->first) {
        auto p = std::prev(it);
        p->second = std::max(p->second, it->second);
        it = std::prev(c.erase(it));
    }
    while (std::next(it) != c.end() && std::next(it)->first <= it->second) {
        it->second = std::max(it->second, std::next(it)->second);
        c.erase(std::next(it));
    }
    if (c.size() > tm.noc_link_gaps) {  // (over K: the two nearest intervals merged, giving up the smallest gap)
        size_t k = 0;
        for (size_t i = 1; i + 1 < c.size(); i++)
            if (c[i + 1].first - c[i].second < c[k + 1].first - c[k].second) k = i;
        c[k].second = std::max(c[k].second, c[k + 1].second);
        c.erase(c.begin() + long(k) + 1);
    }
}

uint64_t Sim::route_links_raw(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len, bool response) {
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    int x = int(from & 63), y = int(from >> 6);
    const int tx = int(to & 63), ty = int(to >> 6);
    const int step = noc ? -1 : 1;
    const uint32_t lbpc = response && tm.noc_link_resp_bytes_per_cycle ? tm.noc_link_resp_bytes_per_cycle : tm.noc_link_bytes_per_cycle;
    const uint64_t ser = (len + lbpc - 1) / lbpc;
    const bool hold = len > tm.noc_link_buffer && (!response || tm.noc_link_hold_reads);
    const uint32_t mode = tm.noc_link_mode == 7 ? (hold ? 6 : 2) : tm.noc_link_mode;
    static const bool lb_on = getenv("ORRERY_LINK_BYTES") != nullptr;
    if (lb_on) [[unlikely]] {  // (ORRERY_LINK_BYTES, diagnostics: the path's links, the same dimension order as below)
        if (link_bytes_.empty()) link_bytes_.assign(link_free_.size(), 0);
        int x2 = x, y2 = y;
        for (int pass = 0; pass < 2; pass++) {
            const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
            if (xdim) while (x2 != tx) { link_bytes_[((size_t(noc) * 2 + 0) * gy + y2) * gx + x2] += len; x2 = ((x2 + step) % gx + gx) % gx; }
            else while (y2 != ty) { link_bytes_[((size_t(noc) * 2 + 1) * gy + y2) * gx + x2] += len; y2 = ((y2 + step) % gy + gy) % gy; }
        }
    }
    if (mode == 6) {
        // wormhole: the path's links in order (the same dimension order as below), the head entering each once it is
        // free, every link held until the tail passes it (noc_link_hold of the wait for the links downstream)
        size_t li[128];
        int n = 0;
        for (int pass = 0; pass < 2; pass++) {
            const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
            if (xdim)
                while (x != tx && n < 128) { li[n++] = ((size_t(noc) * 2 + 0) * gy + y) * gx + x; x = ((x + step) % gx + gx) % gx; }
            else
                while (y != ty && n < 128) { li[n++] = ((size_t(noc) * 2 + 1) * gy + y) * gx + x; y = ((y + step) % gy + gy) % gy; }
        }
        if (n == 0) {
            link_tail_out_ = 0;  // (noc_link_wbp: no link held)
            return t + ser;
        }
        uint64_t hs[128];
        uint64_t hd = t;
        for (int i = 0; i < n; i++) {
            if (i) hd += tm.noc_hop;
            hd = link_head_at(li[i], hd, ser);
            hs[i] = hd;
        }
        link_gaps_refit(li, n, ser, hs);  // (noc_link_gaps_hold: every link's whole hold in a gap)
        const uint64_t hl = hs[n - 1];
        for (int i = 0; i < n; i++) {
            const uint64_t own = hs[i] + ser;  // its tail through this link with nothing blocking downstream
            const uint64_t stream = hl - uint64_t(n - 1 - i) * tm.noc_hop + ser;  // with the head held downstream
            const uint64_t end = own + (stream > own ? (stream - own) * tm.noc_link_hold / 100 : 0);
            link_book_end(li[i], hs[i], end);
            if (tm.noc_ack_mode) {
                if (link_ser_free_.empty()) link_ser_free_.assign(link_free_.size(), 0);
                link_ser_free_[li[i]] = std::max(link_ser_free_[li[i]], own);
            }
        }
        link_wbp_tail(hs, n, len, ser);
        return hl + tm.noc_hop + ser;
    }
    uint64_t head = t;           // mode 1: when the head enters the next link
    uint64_t reach = t, last = t;  // mode 2: when the head would reach the next link unhindered; the latest finish
    uint64_t fin = t;              // mode 3: when the last of its bytes crosses the busiest link
    if (mode == 3 && link_win_used_.empty()) {
        link_win_used_.assign(link_free_.size() * kLinkWindows, 0);
        link_win_idx_.assign(link_free_.size() * kLinkWindows, ~0ull);
    }
    if (mode == 4 && link_port_free_.empty()) link_port_free_.assign(link_free_.size() * 3, 0);
    int port = 0;  // mode 4: the input port of the next link (0 injected, 1 through, 2 turned in)
    auto take = [&](int dim) {
        const size_t li = ((size_t(noc) * 2 + dim) * gy + y) * gx + x;
        uint64_t& f = link_free_[li];
        if (mode == 3) {
            const uint64_t W = tm.noc_link_window, cap = uint64_t(tm.noc_link_bytes_per_cycle) * W;
            uint64_t w = reach / W;
            uint64_t left = len;
            // the first window from the head's arrival on, then whole windows: take what each has left
            for (;;) {
                const size_t k = li * kLinkWindows + w % kLinkWindows;
                if (link_win_idx_[k] != w) link_win_idx_[k] = w, link_win_used_[k] = 0;
                const uint64_t room = cap - std::min<uint64_t>(cap, link_win_used_[k]);
                const uint64_t got = std::min(room, left);
                link_win_used_[k] += uint32_t(got);
                left -= got;
                if (left == 0) {
                    // its last byte, sent back to back from the window's start with the window's earlier bytes
                    fin = std::max(fin, std::max(w * W + link_win_used_[k] / tm.noc_link_bytes_per_cycle, reach + ser));
                    break;
                }
                w++;
            }
            reach += tm.noc_hop;
            return;
        }
        if (mode == 4) {
            // the link's rate shared by the ports with packets waiting when this one comes: each such port gets its
            // turn, so this packet's bytes take `active` times as long, after this port's earlier packets
            uint64_t* pf = &link_port_free_[li * 3];
            uint32_t active = 1;
            for (int q = 0; q < 3; q++) active += q != port && pf[q] > reach;
            const uint64_t s = std::max(reach, pf[port]);
            pf[port] = s + ser * active;
            f = std::max(f, pf[port]);
            last = std::max(last, pf[port] - ser);
            reach += tm.noc_hop;
            port = 1;
            return;
        }
        if (mode == 1) {
            uint64_t s = std::max(head, f);
            f = s + ser;
            head = s + tm.noc_hop;
        } else {
            // every link carries the packet's bytes once it is free, independently of the others (the flits of
            // different packets take turns, so a packet is held by its busiest link, not by the sum of the waits)
            const uint64_t s = link_flit_at(li, f, reach, ser);
            if (tm.noc_ack_mode) {
                if (link_ser_free_.empty()) link_ser_free_.assign(link_free_.size(), 0);
                link_ser_free_[li] = std::max(link_ser_free_[li], f);
            }
            last = std::max(last, s);
            reach += tm.noc_hop;
        }
    };
    for (int pass = 0; pass < 2; pass++) {
        const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);  // NoC 0: x first; NoC 1: y first
        if (pass == 1 && port == 1) port = 2;  // (the second dimension's first link: turned in)
        if (xdim)
            while (x != tx) { take(0); x = ((x + step) % gx + gx) % gx; }
        else
            while (y != ty) { take(1); y = ((y + step) % gy + gy) % gy; }
    }
    if (mode == 3) return std::max(reach + ser, fin + tm.noc_hop);
    if (mode != 1) head = std::max(reach, last + tm.noc_hop);  // (reach: t + hops x hop)
    return head + ser;  // the tail's arrival
}

void Sim::req_net_init(uint32_t noc) {
    ReqNet& net = rnet_[noc];
    const uint32_t gx = chip.spec.grid_x, gy = chip.spec.grid_y, nr = gx * gy;
    const size_t nq = size_t(nr) * 6 * (tm.noc_req_voq ? 3 : 1);  // (noc_req_voq: a queue per (port, VC, output))
    net.q.resize(nq);
    net.qn.assign(size_t(nr) * 6, 0), net.hto.assign(nq, 0);
    net.rr.assign(size_t(nr) * 4, 0);
    net.occ.assign(nr, 0);
    net.occ_bits.assign((nr + 63) / 64, 0);
    net.cand_bits.assign((nr + 63) / 64, 0);
    net.held_bits.assign((nr + 63) / 64, 0);
    net.wants.assign(size_t(nr) * 4, 0);
    net.niu.assign(nr, 0);
    // (the queue (router n, port p, VC v) = n * 6 + p * 2 + v is fed through port 1 by the router a step back in x,
    // through port 2 by the one a step back in y (req_route's step: +1 on NoC 0, -1 on NoC 1, wrapped))
    ORRERY_CHECK(nr < 0xFFFF, "request network: %u routers", nr);
    net.up.assign(size_t(nr) * 6, 0xFFFF);
    const uint32_t bx = noc ? 1 : gx - 1, by = noc ? 1 : gy - 1;  // (a step back: -step, wrapped)
    for (uint32_t n = 0; n < nr; n++) {
        const uint32_t x = n % gx, y = n / gx;
        for (uint32_t v = 0; v < 2; v++) {
            net.up[size_t(n) * 6 + 2 + v] = uint16_t(y * gx + (x + bx) % gx);
            net.up[size_t(n) * 6 + 4 + v] = uint16_t(((y + by) % gy) * gx + x);
        }
    }
}

void Sim::req_route(uint32_t noc, uint32_t r, int p, int v, ReqFlit& f) const {
    // where the flit at router r, port p, VC v goes next: (next router, its port, its vc) or eject at its endpoint
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    const bool yfirst = noc != 0 && tm.noc1_y_first;
    const int step = noc ? -1 : 1;
    const int x = int(r % gx), y = int(r / gx), tx = int(f.far & 63), ty = int(f.far >> 6);
    for (int pass = 0; pass < 2; pass++) {
        const bool xdim = (pass == 0) != yfirst;
        if (xdim && x != tx) {
            const int nx = ((x + step) % gx + gx) % gx;
            const bool cross = tm.noc_req_dateline ? x == (step > 0 ? 0 : gx - 1) : nx == (step > 0 ? 0 : gx - 1);
            const int nv = (p == 1 && v == 1) || cross ? 1 : 0;
            f.to = uint32_t((y * gx + nx) * 6 + 1 * 2 + nv), f.want = 0;
            return;
        }
        if (!xdim && y != ty) {
            const int ny = ((y + step) % gy + gy) % gy;
            const bool cross = tm.noc_req_dateline ? y == (step > 0 ? 0 : gy - 1) : ny == (step > 0 ? 0 : gy - 1);
            const int nv = (p == 2 && v == 1) || cross ? 1 : 0;
            f.to = uint32_t((ny * gx + x) * 6 + 2 * 2 + nv), f.want = 1;
            return;
        }
    }
    f.to = (noc << 12) | (f.far & 0xFFF), f.want = 2;
}

void Sim::req_l1_issue(Tile& t, NocPort& out, uint32_t noc, uint32_t cb, uint32_t me, const NocTxn& x, uint32_t h,
                       uint64_t ready) {
    // noc_req_l1: a read served by another Tensix core's L1: its packet as l1net_issue makes it (a request, 1 flit), kept
    // aside while its flit crosses the request network of the DRAM reads from this core's router (its local port, VC 0)
    uint32_t pid;
    if (!l1pk_free_.empty()) pid = l1pk_free_.back(), l1pk_free_.pop_back();
    else pid = uint32_t(l1pk_.size()), l1pk_.emplace_back();
    L1Pkt& p = l1pk_[pid];
    p = L1Pkt{};
    p.tile = t.id, p.src = me, p.dst = x.far_coord, p.nflits = 1, p.kind = 0, p.ready = ready, p.x = x, p.noc = noc;
    p.tx = H().cur_tx;
    const int gx = int(chip.spec.grid_x);
    ReqNet& net = rnet_[noc];
    if (net.q.empty()) req_net_init(noc);
    uint32_t fid;
    if (!rflits_free_.empty()) fid = rflits_free_.back(), rflits_free_.pop_back();
    else fid = uint32_t(rflits_.size()), rflits_.emplace_back();
    rflits_[fid] = {t.id, noc, h, ~0u, x.far_coord, x, H().cur_tx};
    rflits_[fid].l1 = pid;
    const uint32_t r = (me >> 6) * gx + (me & 63);
    req_route(noc, r, 0, 0, rflits_[fid]);
    req_push(net, uint32_t(r * 6 + 0), fid);
    net.occ_inc(r);
    net.mark(r);
    net.dirty = true;
    net.flits++;
    if (tm.noc_req_inject) req_inj_in(t.id, noc, out, cb);
    if (!net.ticking) {
        // (noc_l1_net_early: the network from noc_issue cycles before `ready`, as l1net_issue's request: the lookahead
        // l1net_land adds to the response)
        net.ticking = true;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 0;
        schedule_effect(tm.noc_l1_net_early && ready >= H().cur_time + tm.noc_issue ? ready - tm.noc_issue : ready, e);
    }
}

void Sim::req_l1_land(uint32_t id) {
    // noc_req_l1: an L1 read's request flit out of the request network at its far core's router: its packet into that
    // router's NIU queue (l1net_push puts a packet in at the router of its src: the far core's for the moment), whence it
    // ejects at once into the far NIU (noc_l1_net_slave as before) and l1net_tick turns it into the response
    const uint32_t pid = rflits_[id].l1, noc = rflits_[id].noc;
    rflits_[id].l1 = ~0u;
    L1Pkt& p = l1pk_[pid];
    if (tm.noc_req_l1 == 2) {  // (2: out of its reader's local port: into the flit-level network at its reader's NIU now)
        p.ready = H().now;
        l1net_[noc].live++;
        l1net_push(noc, pid);
        rflits_free_.push_back(id);
        return;
    }
    const uint32_t src = p.src;
    p.src = p.dst;
    // (its hops' latency beyond the request network's step, as a DRAM read's response gets it (req_endpoint))
    uint64_t at = H().now;
    if (tm.noc_req_tick && tm.noc_req_tick < tm.noc_hop) at += uint64_t(rflits_[id].h) * (tm.noc_hop - tm.noc_req_tick);
    p.ready = at;
    l1net_[noc].live++;
    l1net_push(noc, pid);
    l1pk_[pid].src = src;
    rflits_free_.push_back(id);
}

void Sim::req_inj_in(uint32_t tile, uint32_t noc, NocPort& out, uint32_t cb) {
    // noc_req_inject Q: one more request of this core in its local port; beyond Q the command buffer stays busy until
    // one leaves (req_inj_out)
    const size_t k = size_t(tile) * 2 + noc;
    if (rinj_n_.size() <= k) rinj_n_.resize(chip.tiles.size() * 2, 0), rinj_cb_.resize(chip.tiles.size() * 2, 0xFF);
    if (rinj_n_[k] >= tm.noc_req_inject) out.cmd_busy[cb] = ~0ull >> 2, rinj_cb_[k] = uint8_t(cb);
    rinj_n_[k]++;
}

void Sim::req_inj_out(uint32_t tile, uint32_t noc) {
    // noc_req_inject: a request of this core out of its local port; a command buffer held for the one beyond Q is free
    // (an effect on the tile from the network's domain: the lookahead on, as l1net_whead's)
    const size_t k = size_t(tile) * 2 + noc;
    if (rinj_n_.size() <= k || !rinj_n_[k]) return;
    rinj_n_[k]--;
    if (rinj_cb_[k] != 0xFF && rinj_n_[k] <= tm.noc_req_inject) {
        uint32_t e = new_effect();
        effects_[e].kind = Effect::CmdFree, effects_[e].tile = tile, effects_[e].a = noc, effects_[e].b = rinj_cb_[k];
        effects_[e].c = 1;
        schedule_effect(H().now + uint64_t(tm.noc_issue) + tm.noc_hop, e);
        rinj_cb_[k] = 0xFF;
    }
}

uint32_t Sim::rfifo_fqi(uint32_t qi) const {
    // the flit network's input queue of request-network queue qi (router * 6 + port * 2 + VC): the same router, input
    // (0 the local port, 1 from x, 2 from y) and VC (the request class's dateline pair)
    const uint32_t cls = std::max<uint32_t>(1, tm.noc_l1_net_classes) > 1 ? 2 : 1;
    const uint32_t NV = 2 + (cls - 1) * 2 * (cls > 1 ? std::max<uint32_t>(1, tm.noc_l1_net_resp_vcs) : 1);
    const uint32_t r = qi / 6, slot = qi % 6;
    return (r * 3 + slot / 2) * NV + (slot & 1u);
}

void Sim::rfifo_note(uint32_t qi, uint32_t id) {
    // noc_req_wr_share 2: request id comes into its queue qi: it goes after the flit network's packets whose heads
    // came into the same input and VC before it (their count so far)
    ReqFlit& f = rflits_[id];
    const L1Net& n = l1net_[f.noc];
    const uint32_t fqi = rfifo_fqi(qi);
    f.need = fqi < n.hin.size() ? n.hin[fqi] : 0;
}

bool Sim::rfifo_wait(uint32_t noc, uint32_t qi, uint32_t id) const {
    // noc_req_wr_share 2: true while a packet whose head came into this input and VC before request id has flits left
    // in it (its tail not yet out: the FIFO's head of line, whatever output each wants)
    const L1Net& n = l1net_[noc];
    const uint32_t fqi = rfifo_fqi(qi);
    return fqi < n.tout.size() && int32_t(n.tout[fqi] - rflits_[id].need) < 0;
}

void Sim::req_tick(uint32_t noc) {
    // one hop for every flit that can move: each router output takes one flit, round robin over its (port, VC)
    // heads that want it and have room downstream (decided first, then applied: one hop a tick)
    ReqNet& net = rnet_[noc];
    const uint32_t next_at = std::max<uint32_t>(1, tm.noc_req_tick ? tm.noc_req_tick : tm.noc_hop);
    if (net.last_zero && !net.dirty) {  // (nothing changed since a tick that moved nothing: it moves nothing again)
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 0;
        schedule_effect(H().now + next_at, e);
        return;
    }
    struct Move { uint32_t from, to; int eject_key; uint32_t r, o, slot; };
    static thread_local std::vector<Move> moves;
    moves.clear();
    // (noc_req_wr_share: the flit-level network's outputs held, by VC: a request does not cross one held in its VC)
    const L1Net& wn = l1net_[noc];
    const bool wshare = tm.noc_req_wr_share && !wn.oal.empty() && wn.live;
    // (noc_req_wr_share 2: the FIFO of each input and VC shared with the flit network's packets, rfifo_wait)
    const bool rfifo = tm.noc_req_wr_share >= 2 && !wn.tout.empty() && !tm.noc_req_voq;
    bool wblocked = false;  // (a flit held back by the flit net: tick again, its VC frees without touching this net)
    bool rheld = false;     // (this router's look met a hold: held_bits)
    const uint32_t wcls = std::max<uint32_t>(1, tm.noc_l1_net_classes) > 1 ? 2 : 1;
    const uint32_t wNV = 2 + (wcls - 1) * 2 * (wcls > 1 ? std::max<uint32_t>(1, tm.noc_l1_net_resp_vcs) : 1);
    auto wheld = [&](uint32_t r, uint32_t o, uint32_t slot, uint32_t to) -> bool {
        // (the request net's outputs 0 x, 1 y, 2 the eject; the flit net's 1 x, 2 y, 0 the eject; the VC: the one it
        // goes on in, the head's next queue `to`, or for the eject the one it is in)
        const uint32_t lo = o == 2 ? 0 : o + 1, v = o == 2 ? (slot & 1u) : (to & 1u);
        const int32_t qh = wn.oal[(size_t(r) * 3 + lo) * wNV + v];
        if (qh < 0) return false;
        wblocked = rheld = true;
        return true;
    };
    // (only the routers marked since they last moved nothing: ReqNet::cand_bits; every router holding a flit with
    // noc_req_wr_share on, whose holds change in the flit-level network's tick without a mark here: its timing switch,
    // not wshare, which is off while that network is empty and would leave a router it held unmarked)
    // (with noc_req_wr_share: also the routers whose last look met a hold, held_bits, kept by req_look_held)
    const bool hs = tm.noc_req_wr_share;
    const uint32_t niu_k = tm.noc_req_niu;
    const size_t vq3 = tm.noc_req_voq ? 3 : 1;
    const uint32_t endq_p = tm.noc_req_endq_port;
    if (endq_p && rend_np_.empty()) rend_np_.assign(size_t(2 << 12) * 3, 0);
    for (uint32_t w = 0; w < net.occ_bits.size(); w++)
    for (uint64_t bm = net.occ_bits[w] & (net.cand_bits[w] | (hs ? net.held_bits[w] : 0)); bm; bm &= bm - 1) {
        const uint32_t r = w * 64 + uint32_t(__builtin_ctzll(bm));
        rheld = false;
        const struct HeldNote {  // (at the end of this router's look, whichever way it leaves)
            bool& h;
            uint64_t& word;
            uint64_t bit;
            ~HeldNote() { word = h ? word | bit : word & ~bit; }
        } held_note{rheld, net.held_bits[w], 1ull << (r & 63)};
        const uint8_t* wa = &net.wants[size_t(r) * 4];
        for (int o = 0; o < 3; o++) {
            const uint32_t m = wa[o];
            if (!m) continue;
            // the slots wanting o, from the round robin's next one on: (k + j) % 6 for j = 0, 1, ..
            const uint32_t k = net.rr[r * 4 + o];
            const uint32_t rot = ((m >> k) | (m << (6 - k))) & 63u;
            if (tm.noc_req_vcfirst || tm.noc_req_vcprio) {
                // (the VC whose turn it is first, then the other; in a VC, its slots in the round robin's order;
                // noc_req_vcprio: VC 1 first always)
                const uint32_t vp = tm.noc_req_vcprio ? 1u : (net.rr[r * 4 + 3] >> o) & 1u;
                int chosen = -1;
                for (uint32_t vi = 0; vi < 2 && chosen < 0; vi++) {
                    const uint32_t vc = (vp + vi) & 1u;
                    // (each VC its own round robin over the slots: the nibble vc of the output's pointer)
                    const uint32_t kv = (k >> (4 * vc)) & 15u;
                    const uint32_t rotv = ((m >> kv) | (m << (6 - kv))) & 63u;
                    for (uint32_t bits = rotv; bits; bits &= bits - 1) {
                        const uint32_t slot = (kv + uint32_t(__builtin_ctz(bits))) % 6;
                        if ((slot & 1u) != vc) continue;
                        if (slot < 2 && niu_k && net.niu[r] >= niu_k) continue;  // (noc_req_niu: the NIU waits)
                        const uint32_t to = net.hto[(size_t(r) * 6 + slot) * vq3 + (vq3 > 1 ? o : 0)];  // (the head's next)
                        if (o != 2 ? net.qn[to] >= tm.noc_req_buf : rend_n_[to] >= tm.noc_req_endq) continue;
                        if (o == 2 && endq_p && rend_np_[size_t(to) * 3 + slot / 2] >= endq_p) continue;
                        if (wshare && wheld(r, uint32_t(o), slot, to)) continue;
                        if (rfifo && rfifo_wait(noc, uint32_t(size_t(r) * 6 + slot), net.q[size_t(r) * 6 + slot].front())) {
                            wblocked = rheld = true;
                            continue;
                        }
                        chosen = int(slot);
                        break;
                    }
                }
                if (chosen >= 0) {
                    const uint32_t to = net.hto[(size_t(r) * 6 + chosen) * vq3 + (vq3 > 1 ? o : 0)];
                    if (o != 2) moves.push_back({uint32_t(size_t(r) * 6 + chosen), to, -1, r, uint32_t(o), uint32_t(chosen)});
                    else moves.push_back({uint32_t(size_t(r) * 6 + chosen), 0, int(to), r, uint32_t(o), uint32_t(chosen)});
                }
                continue;
            }
            for (uint32_t bits = rot; bits; bits &= bits - 1) {
                const uint32_t slot = (k + uint32_t(__builtin_ctz(bits))) % 6;
                if (slot < 2 && niu_k && net.niu[r] >= niu_k) continue;  // (noc_req_niu: the NIU waits)
                const uint32_t to = net.hto[(size_t(r) * 6 + slot) * vq3 + (vq3 > 1 ? o : 0)];  // (the head's next)
                if (wshare && wheld(r, uint32_t(o), slot, to)) continue;
                if (rfifo && rfifo_wait(noc, uint32_t(size_t(r) * 6 + slot), net.q[size_t(r) * 6 + slot].front())) {
                    wblocked = rheld = true;
                    continue;
                }
                if (o != 2) {
                    if (net.qn[to] >= tm.noc_req_buf) continue;
                    moves.push_back({uint32_t(size_t(r) * 6 + slot), to, -1, r, uint32_t(o), slot});
                } else {
                    if (rend_n_[to] >= tm.noc_req_endq) continue;  // (rend_q_[to].size())
                    if (endq_p && rend_np_[size_t(to) * 3 + slot / 2] >= endq_p) continue;
                    moves.push_back({uint32_t(size_t(r) * 6 + slot), 0, int(to), r, uint32_t(o), slot});
                }
                break;
            }
        }
    }
    // (the next tick looks at the routers marked from here on: what the moves change, and what comes in between)
    std::fill(net.cand_bits.begin(), net.cand_bits.end(), 0);
    for (const Move& m : moves) {
        uint32_t id;
        if (vq3 > 1) {  // (noc_req_voq: the head of the slot's queue for this output)
            Fifo32& fq = net.q[size_t(m.from) * 3 + m.o];
            id = fq.front();
            fq.pop_front(), net.qn[m.from]--;
            req_vhead(net, m.from, m.o);
        } else {
            id = net.q[m.from].front();
            net.q[m.from].pop_front(), net.qn[m.from]--;
            req_head(net, m.from);
        }
        net.occ_dec(m.r);
        net.mark(m.r);
        if (const uint32_t u = net.up[m.from]; u != 0xFFFF) net.mark(u);  // (room in a queue it feeds)
        if (tm.noc_req_vcfirst || tm.noc_req_vcprio) {  // (the moved slot's VC's pointer on; the other VC's turn next at this output)
            uint8_t& p = net.rr[m.r * 4 + m.o];
            const uint32_t sh = 4 * (m.slot & 1u);
            p = uint8_t((p & ~(15u << sh)) | (((m.slot + 1) % 6) << sh));
            uint8_t& b = net.rr[m.r * 4 + 3];
            b = uint8_t((b & ~(1u << m.o)) | (((m.slot & 1u) ^ 1u) << m.o));
        } else {
            net.rr[m.r * 4 + m.o] = uint8_t((m.slot + 1) % 6);
        }
        if (niu_k) [[unlikely]] {  // (noc_req_niu: a request out of its local port counts until an endpoint takes it in)
            ReqFlit& f = rflits_[id];
            if (m.from % 6 < 2 && m.eject_key < 0) net.niu[m.r]++, f.src = uint16_t(m.r);
            else if (m.eject_key >= 0 && f.src != 0xFFFF) net.niu[f.src]--, net.mark(f.src), f.src = 0xFFFF;
        }
        if (tm.noc_req_inject && m.from % 6 < 2) [[unlikely]] req_inj_out(rflits_[id].tile, noc);  // (out of its local port)
        if (tm.noc_req_l1 == 2 && rflits_[id].l1 != ~0u) [[unlikely]] {  // (noc_req_l1 2: out of its local port, on its own)
            net.flits--;
            req_l1_land(id);
            continue;
        }
        if (m.eject_key < 0) {
            req_route(noc, m.to / 6, int((m.to % 6) / 2), int(m.to % 2), rflits_[id]);
            req_push(net, m.to, id);
            net.occ_inc(m.to / 6);
            net.mark(m.to / 6);
        } else if (rflits_[id].l1 != ~0u) [[unlikely]] {  // (noc_req_l1: an L1 read's request at its far router)
            net.flits--;
            req_l1_land(id);
        } else {
            const uint32_t key = uint32_t(m.eject_key);
            rend_q_[key].push_back(id), rend_n_[key]++;
            if (endq_p) rflits_[id].inp = uint8_t(m.slot / 2), rend_np_[size_t(key) * 3 + m.slot / 2]++;
            net.flits--;
            if (!rend_sched_[key]) {
                rend_sched_[key] = 1;
                uint32_t e = new_effect();
                effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = key, effects_[e].c = 1;
                schedule_effect(std::max(H().now, rend_busy_[key]), e);
            }
        }
    }
    net.last_zero = moves.empty() && !wblocked;
    net.dirty = false;
    if (net.flits) {
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 0;
        schedule_effect(H().now + next_at, e);
    } else {
        net.ticking = false;
    }
}

// (dram_frfcfs) a request at the head of endpoint key's queue that misses its bank's open row lets a row hit among
// the next dram_frfcfs go first (at most dram_frfcfs_cap times in a row, default 4)
void Sim::dram_frfcfs_pick(uint32_t key, uint64_t now) {
    auto& dq = rend_q_[key];
    if (tm.dram_frfcfs && tm.dram_bank_n && dq.size() > 1) [[unlikely]] {
        const ReqFlit& hf = rflits_[dq.front()];
        if (!dram_row_hit(hf.ch, hf.x.far_addr, now) && rend_bypass_[key] < (tm.dram_frfcfs_cap ? tm.dram_frfcfs_cap : 4)) {
            const uint32_t lim = std::min<uint32_t>(uint32_t(dq.size()), tm.dram_frfcfs);
            for (uint32_t i = 1; i < lim; i++) {
                const ReqFlit& f = rflits_[dq.at(i)];
                if (!rwrite_.count(dq.at(i)) && dram_row_hit(f.ch, f.x.far_addr, now)) {
                    dq.to_front(i);
                    rend_bypass_[key]++;
                    break;
                }
            }
        } else {
            rend_bypass_[key] = 0;
        }
    }
}

void Sim::req_endpoint(uint32_t key) {
    // the endpoint is free: serve the request at the head of its queue (FIFO), at its port's rate and its channel's
    rend_sched_[key] = 0;
    auto& dq = rend_q_[key];
    if (wtok_empty(key)) return;  // (dq.empty(); noc_wr_req_share: the write tokens at its head taken first)
    const uint64_t now = H().now;
    uint64_t& busy = rend_busy_[key];
    if (busy > now) {
        rend_sched_[key] = 1;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = key >> 12, effects_[e].b = key, effects_[e].c = 1;
        schedule_effect(busy, e);
        return;
    }
    if (tm.dram_read_net && (tm.dram_read_net_q || tm.dram_read_net_qflits) && l1net_[key >> 12].nic.size()) {
        // (dram_read_net_q: the endpoint's NIU holds that many responses not yet all in: wait)
        const L1Net& n = l1net_[key >> 12];
        const uint32_t gx = chip.spec.grid_x, c = key & 0xFFF;
        const uint32_t ncls = std::max<uint32_t>(1, tm.noc_l1_net_classes) > 1 ? 2 : 1;
        const size_t r = size_t((c >> 6) * gx + (c & 63));
        if (resp_nic_full(n, r * ncls + (ncls > 1 ? 1 : 0))) {
            rend_sched_[key] = 1;
            uint32_t e = new_effect();
            effects_[e].kind = Effect::ReqTick, effects_[e].a = key >> 12, effects_[e].b = key, effects_[e].c = 1;
            schedule_effect(now + (tm.dram_read_net_poll ? tm.dram_read_net_poll : 8), e);
            return;
        }
    }
    dram_frfcfs_pick(key, now);  // (dram_frfcfs: a row hit among the next W ahead of a head that misses)
    if (tm.dram_chan_queue) {  // the channel's backlog too long: wait for its turn (chan_tick)
        const uint32_t ch = rflits_[dq.front()].ch;
        // (dram_chan_fair: others waiting for the channel: behind them, as a channel busy for ever; chan_free's
        // test in a call: req_endpoint's control flow as its PGO profile has it)
        if (chan_free(ch) > now + chq(ch)) {
            chan_park(ch, key);
            return;
        }
    }
    const uint32_t id = dq.front();
    dq.pop_front(), rend_n_[key]--;
    if (tm.noc_req_endq_port && !rend_np_.empty()) rend_np_[size_t(key) * 3 + rflits_[id].inp]--;
    rnet_[key >> 12].dirty = true;  // (its room for an eject: req_tick looks again)
    if (ReqNet& rn = rnet_[key >> 12]; !rn.cand_bits.empty())  // (the router that ejects into it: its coordinate's)
        rn.mark(((key & 0xFFF) >> 6) * chip.spec.grid_x + (key & 63));
    if (tm.dram_wq_reads_first >= 2 && dq.empty()) {  // (no read queued here any more: the held writes go)
        auto bt = wbuf_.find(key);
        if (bt != wbuf_.end()) {  // (3: the buffer is written into its channels first)
            for (auto [ch, len] : bt->second) dram_serve(ch, now, len, tm.dram_write_min_cycles, true);
            bt->second.clear();
        }
        auto it = wqk_.find(key);
        if (it != wqk_.end()) {
            while (!it->second.empty()) {
                HeldWrite hw = it->second.front();
                it->second.pop_front();
                wq_complete(hw.ch, hw);
            }
        }
    }
    ReqFlit f = rflits_[id];
    rflits_free_.push_back(id);
    const uint64_t sp = dram_port_cycles(f.x.len);
    busy = now + sp;
    if (tm.dram_write_reqnet) {
        auto wit = rwrite_.find(id);
        if (wit != rwrite_.end()) {  // (dram_write_reqnet: a write's turn: into the channel now, acked when done)
            // (the endpoint passes a write at its port's rate, without a read request's fixed costs: on the device 32
            // writers posting 64 B each to one bank, 1.7 cycles a write)
            busy = now + (uint64_t(f.x.len) + tm.dram_port_bytes_per_cycle - 1) / tm.dram_port_bytes_per_cycle;
            // (dram_write_np_cycles: a non-posted write holds the endpoint at least that long)
            if (tm.dram_write_np_cycles && !f.x.posted) busy = std::max<uint64_t>(busy, now + tm.dram_write_np_cycles);
            const HeldWrite hw = wit->second;
            rwrite_.erase(wit);
            wq_complete(f.ch, hw);
            if (!dq.empty()) {
                rend_sched_[key] = 1;
                uint32_t e = new_effect();
                effects_[e].kind = Effect::ReqTick, effects_[e].a = key >> 12, effects_[e].b = key, effects_[e].c = 1;
                schedule_effect(busy, e);
            }
            return;
        }
    }
    if (tm.dram_dma_turns == 1 || tm.dram_dma_turns == 2) chan_last_sp_[f.ch] = tm.dram_dma_turns == 1 ? uint32_t(sp) : f.x.len;
    port_tag_ = key;  // (dram_port_vc: this endpoint port's read)
    uint64_t ready = std::max(dram_serve(f.ch, now, f.x.len, read_min_cycles(f.x.len), false, false, f.x.far_addr), now + sp) + tm.dram_latency;
    port_tag_ = ~0u;
    if (tm.noc_req_tick && tm.noc_req_tick < tm.noc_hop) ready += uint64_t(f.h) * (tm.noc_hop - tm.noc_req_tick);
    const uint64_t head = dram_head(ready, now, f.x.len);
    if (tm.dram_read_net) {
        // (dram_read_net: its response into the flit-level network at the endpoint's router, the lookahead early;
        // l1net_land lands it that much after its tail is out)
        const uint64_t look = uint64_t(tm.noc_issue) + tm.noc_hop;
        uint32_t pid;
        if (!l1pk_free_.empty()) pid = l1pk_free_.back(), l1pk_free_.pop_back();
        else pid = uint32_t(l1pk_.size()), l1pk_.emplace_back();
        L1Pkt& p = l1pk_[pid];
        p = L1Pkt{};
        p.tile = f.tile, p.src = key & 0xFFF, p.dst = chip.tiles[f.tile]->phys_coord(), p.kind = 1, p.noc = f.noc;
        p.nflits = l1_nflits(f.x.len, f.x.far_addr), p.x = f.x, p.tx = f.tx, p.dram_rd = 1;
        p.ready = std::max(now, ready - std::min(ready, look));
        l1net_[f.noc].live++;
        l1net_push(f.noc, pid);
        if (!dq.empty()) {
            rend_sched_[key] = 1;
            uint32_t e = new_effect();
            effects_[e].kind = Effect::ReqTick, effects_[e].a = key >> 12, effects_[e].b = key, effects_[e].c = 1;
            schedule_effect(busy, e);
        }
        return;
    }
    const uint32_t prev_tx = H().cur_tx;
    if (trace_tx) [[unlikely]] H().cur_tx = f.tx;
    const uint64_t ex = read_response(f.tile, f.noc, f.x, f.h, ready, head);
    H().cur_tx = prev_tx;
    if (tm.noc_resp_hold && ex > tm.noc_resp_hold) busy = std::max(busy, now + (ex - tm.noc_resp_hold));
    resp_hold_chan(f.ch, now, ex);  // (dram_resp_hold_chan: the channel's in-order data path held)
    if (!dq.empty()) {
        rend_sched_[key] = 1;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = key >> 12, effects_[e].b = key, effects_[e].c = 1;
        schedule_effect(busy, e);
    }
}

void Sim::chan_park(uint32_t ch, uint32_t key) {
    // endpoint `key` waits for channel ch (its serve not scheduled meanwhile: arrivals do not schedule it either)
    rend_sched_[key] = 1;
    chan_wait_[ch].push_back(key);
    if (!chan_sched_[ch]) {
        chan_sched_[ch] = 1;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = 0, effects_[e].b = ch, effects_[e].c = 2;
        schedule_effect(std::max(H().now + 1, dram_free_[ch] - std::min<uint64_t>(dram_free_[ch], chq(ch))), e);
    }
}

uint64_t Sim::l1net_svc_gap(L1Net& n, uint32_t r, uint64_t ready, uint32_t nflits) {
    // (noc_l1_net_svc_gap: the far core's NIU takes the next read request G cycles after this one, or after its flits)
    const uint64_t t = std::max(ready, n.sfree[r]);
    n.sfree[r] = t + std::max<uint64_t>(nflits, tm.noc_l1_net_svc_gap);
    return t;
}

void Sim::chan_tick(uint32_t ch) {
    // channel ch's backlog has drained to dram_chan_queue: its waiting endpoints take turns, one read each, while it
    // stays there (an endpoint served goes on at its own port rate and waits at the back again if the channel is full)
    chan_sched_[ch] = 0;
    auto& w = chan_wait_[ch];
    while (!w.empty() && dram_free_[ch] <= H().now + chq(ch)) {
        const uint32_t key = w.front();
        w.pop_front();
        if ((key & 0x80000000u) && tm.dram_dma_fair >= 2 && dma_defer(ch, key)) continue;  // (behind the NoC's)
        if (key & 0x80000000u) dma_piece(key & 0x7FFFFFFFu, true);  // (dram_dma_turns: a DMA read's next piece)
        else if (key & 0x40000000u) {  // (dram_port_vc: a write's head at its endpoint: the channel's time now)
            L1Pkt& wp = l1pk_[key & 0x3FFFFFFFu];
            wp.turn = 2;
            if (!wr_rq(wp.x)) port_tag_ = (wp.noc << 12) | (wp.dst & 0xFFF);  // (dram_port_vc: its port's)
            wp.booked = dram_serve(ch, H().now, wp.x.len, tm.dram_write_min_cycles, true, false, wp.x.far_addr);
            port_tag_ = ~0u;
        } else if (key == 0x20000000u) {  // (dram_wq_chan: a buffered write's turn)
            const auto wb = wchan_[ch].front();
            wchan_[ch].pop_front();
            dram_serve(ch, H().now, wb.first, tm.dram_write_min_cycles, true, false, wb.second);
            if (tm.dram_wq_chan >= 2 && !wchan_[ch].empty()) w.push_back(0x20000000u);  // (its next turn at the back)
        } else {
            chan_turn_ = true;
            req_endpoint(key);
            chan_turn_ = false;
        }
    }
    if (!w.empty() && !chan_sched_[ch]) {
        chan_sched_[ch] = 1;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = 0, effects_[e].b = ch, effects_[e].c = 2;
        schedule_effect(std::max(H().now + 1, dram_free_[ch] - std::min<uint64_t>(dram_free_[ch], chq(ch))), e);
    }
    if (w.empty() && !wq_[ch].empty()) wq_drain(ch);
}

// dram_dma_fair 2: the DMA's piece at the head of channel ch's queue goes to its back while anything else (the NoC's
// endpoints, writes) waits there, so the channel serves the NoC first (true: requeued)
bool Sim::dma_defer(uint32_t ch, uint32_t key) {
    auto& w = chan_wait_[ch];
    for (uint32_t i = 0; i < uint32_t(w.size()); i++)
        if (!(w.at(i) & 0x80000000u)) {
            w.push_back(key);
            return true;
        }
    return false;
}

// dram_wq_reads_first: no read waits for channel ch any more: its held writes take it in order, each completing as a
// write booked now would (its data, its ack)
void Sim::wq_drain(uint32_t ch) {
    auto& q = wq_[ch];
    while (!q.empty()) {
        HeldWrite hw = q.front();
        q.pop_front();
        wq_complete(ch, hw);
    }
}

void Sim::wq_complete(uint32_t ch, const HeldWrite& hw) {
    {
        Tile& t = *chip.tiles[hw.tile];
        const uint32_t me = t.phys_coord();
        // (no sooner than the lookahead: this step may run in another domain than the write's and the DRAM's)
        uint64_t done = std::max({dram_serve(ch, H().now, hw.x.len, tm.dram_write_min_cycles, true, false, hw.x.far_addr), hw.arrive, H().now + look_});
        if (tm.dram_write_reqnet == 2 && tm.noc_link_bytes_per_cycle)  // (its data streamed in after its turn)
            done = std::max(done, H().now + (uint64_t(hw.x.len) + tm.noc_link_bytes_per_cycle - 1) / tm.noc_link_bytes_per_cycle);
        schedule_effect(done, hw.data_e);
        if (!hw.x.posted) {
            uint64_t ack = done + uint64_t(tm.noc_return_wrap ? hops(hw.noc, hw.x.far_coord, me) : hw.h) * tm.noc_hop;
            if (tm.noc_link_bytes_per_cycle && tm.noc_ack_bytes)
                ack = std::max(ack, tm.noc_ack_mode ? route_ack(hw.noc, hw.x.far_coord, me, done, tm.noc_ack_bytes)
                                                    : route_links(hw.noc, hw.x.far_coord, me, done, tm.noc_ack_bytes, true));
            for (uint32_t which : {0u, 6u}) {  // C_WR_ACK + 1, C_OUTSTANDING - 1 (its +1 at issue)
                uint32_t c = new_effect();
                Effect& ef = effects_[c];
                ef.kind = Effect::NocCounter, ef.tile = hw.tile, ef.a = hw.noc, ef.b = which;
                ef.c = (uint32_t(which == 0 ? 1 : -1) & 0xFFFF) | (uint32_t(hw.x.txn_id) << 16);
                schedule_effect(ack, c);
            }
        }
    }
}

uint64_t Sim::route_ack(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len) {
    // an ack on the links it shares with the data: each link once the packets' own bytes before it have passed
    if (link_ser_free_.empty()) link_ser_free_.assign(link_free_.size(), 0);
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    int x = int(from & 63), y = int(from >> 6);
    const int tx = int(to & 63), ty = int(to >> 6);
    const int step = noc ? -1 : 1;
    const uint64_t ser = (len + tm.noc_link_bytes_per_cycle - 1) / tm.noc_link_bytes_per_cycle;
    uint64_t reach = t, last = t;
    for (int pass = 0; pass < 2; pass++) {
        const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
        while (xdim ? x != tx : y != ty) {
            const size_t li = ((size_t(noc) * 2 + (xdim ? 0 : 1)) * gy + y) * gx + x;
            const uint64_t s = std::max(reach, link_ser_free_[li]);
            last = std::max(last, s);
            reach += tm.noc_hop;
            if (xdim) x = ((x + step) % gx + gx) % gx; else y = ((y + step) % gy + gy) % gy;
        }
    }
    return std::max(reach, last + tm.noc_hop) + ser;
}

uint64_t Sim::dram_share_ready(uint32_t noc, uint32_t me, uint32_t far, uint32_t tile, uint64_t at_far, uint32_t len) {
    const double w = dram_share_weight(noc, me, far, tile, at_far);
    const uint64_t now = std::max<uint64_t>(at_far, 1);
    // its share: its weight over the weights of the readers seen at this endpoint lately
    auto& flows = share_flows_[(noc << 12) | (far & 0xFFF)];
    flows[tile] = {w, now};
    double sum = 0;
    for (auto& [f, fl] : flows)
        if (fl.seen + tm.dram_share_window >= now) sum += fl.w;
    const double share = sum > 0 ? w / sum : 1.0;
    const uint64_t sp = (uint64_t(len) + tm.dram_port_bytes_per_cycle - 1) / tm.dram_port_bytes_per_cycle;
    uint64_t& ff = share_free_[(uint64_t(noc) << 40) | (uint64_t(far & 0xFFF) << 20) | tile];
    const uint64_t start = std::max(at_far, ff);
    ff = start + uint64_t(double(sp) / share + 0.5);
    return ff;
}

double Sim::dram_share_weight(uint32_t noc, uint32_t me, uint32_t far, uint32_t tile, uint64_t at_far) {
    (void)tile;
    // the request's routers in order (dimension order as route_links), each with the input port it comes in by
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    int x = int(me & 63), y = int(me >> 6);
    const int tx = int(far & 63), ty = int(far >> 6);
    const int step = noc ? -1 : 1;
    int rt[128], pt[128];
    int n = 0;
    rt[n] = y * gx + x, pt[n++] = 0;
    for (int pass = 0; pass < 2; pass++) {
        const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
        if (xdim)
            while (x != tx && n < 128) { x = ((x + step) % gx + gx) % gx; rt[n] = y * gx + x, pt[n++] = 1; }
        else
            while (y != ty && n < 128) { y = ((y + step) % gy + gy) % gy; rt[n] = y * gx + x, pt[n++] = 2; }
    }
    std::vector<uint64_t>& seen = share_seen_[(noc << 12) | (far & 0xFFF)];
    if (seen.empty()) seen.assign(size_t(gx) * gy * 3, 0);
    const uint64_t now = std::max<uint64_t>(at_far, 1);
    for (int i = 0; i < n; i++) seen[size_t(rt[i]) * 3 + pt[i]] = now;
    // its weight: at every router, (1 / the input ports with requests to this endpoint seen lately) ^ alpha
    double w = 1.0;
    const double a = tm.dram_share_alpha / 100.0;
    const int last_dim = pt[n - 1];  // (1: x, 2: y; 0 when the reader is the endpoint's own router)
    for (int i = 0; i < n; i++) {
        if (tm.dram_share_last && i + 1 < n && pt[i + 1] != last_dim) continue;  // merges before the turn
        uint32_t k = 0;
        for (int q = 0; q < 3; q++) k += seen[size_t(rt[i]) * 3 + q] + tm.dram_share_window >= now;
        if (k > 1) w *= std::pow(1.0 / k, a);
    }
    if (tm.dram_share_resp) {
        // the data's way back: far -> me in the NoC's dimension order, its routers' input ports, shared by all reads
        x = int(far & 63), y = int(far >> 6);
        const int bx = int(me & 63), by = int(me >> 6);
        n = 0;
        rt[n] = y * gx + x, pt[n++] = 0;
        for (int pass = 0; pass < 2; pass++) {
            const bool xdim = (pass == 0) == (noc == 0 || !tm.noc1_y_first);
            if (xdim)
                while (x != bx && n < 128) { x = ((x + step) % gx + gx) % gx; rt[n] = y * gx + x, pt[n++] = 1; }
            else
                while (y != by && n < 128) { y = ((y + step) % gy + gy) % gy; rt[n] = y * gx + x, pt[n++] = 2; }
        }
        std::vector<uint64_t>& rs = share_seen_[(1u << 20) | (noc << 12)];
        if (rs.empty()) rs.assign(size_t(gx) * gy * 3, 0);
        for (int i = 0; i < n; i++) rs[size_t(rt[i]) * 3 + pt[i]] = now;
        for (int i = 1; i < n; i++) {  // (the first: the endpoint's own injection)
            uint32_t k = 0;
            for (int q = 0; q < 3; q++) k += rs[size_t(rt[i]) * 3 + q] + tm.dram_share_window >= now;
            if (k > 1) w *= std::pow(1.0 / k, a);
        }
    }
    return w;
}

// (noc_l1_net_coarse K > 1, the approximate mode's only) a data packet of
// F fine flits (1 + ceil(len / noc_l1_net_flit)) at far address a takes floor((j + 1) F / K) - floor(j F / K) coarse
// flits, j = a / len (its index in a run of equal packets), so that a stream of equal packets takes the fine network's
// link bytes on average whatever F is (576-byte BFP4 tiles: F 10, K 3: 3 / 3 / 4 coarse flits, not 4 each; rounding
// up put a 1-chip MoE decode step +3.8 % off); F a multiple of K (BFP8 1,088 B: 18, bf16 2,048 B: 33) gives
// F / K each as before; a packet of fewer than K fine flits takes one
uint32_t Sim::l1_nflits_coarse(uint32_t len, uint64_t addr) const {
    const uint32_t f1 = std::max<uint32_t>(1, tm.noc_l1_net_flit), K = tm.noc_l1_net_coarse;
    const uint64_t F = 1 + (uint64_t(len) + f1 - 1) / f1;
    if (F <= K) return 1;
    const uint64_t j = addr / std::max<uint32_t>(1, len);
    return uint32_t((j + 1) * F / K - j * F / K);
}

void Sim::l1net_issue(uint32_t tile, uint32_t noc, uint32_t me, const NocTxn& x, uint64_t ready) {
    // a read served by another Tensix core's L1: its request (1 flit) queued at this core's NIU from `ready` on
    uint32_t pid;
    if (!l1pk_free_.empty()) pid = l1pk_free_.back(), l1pk_free_.pop_back();
    else pid = uint32_t(l1pk_.size()), l1pk_.emplace_back();
    L1Pkt& p = l1pk_[pid];
    p.tile = tile, p.src = me, p.dst = x.far_coord, p.nflits = 1, p.kind = 0, p.ready = ready, p.x = x, p.noc = noc;
    p.dram_rd = 0;
    if (tm.noc_l1_net_early && ready >= H().cur_time + tm.noc_issue) p.ready = ready - tm.noc_issue;  // (that early)
    p.tx = H().cur_tx;
    l1net_[noc].live++;
    l1net_push(noc, pid);
}

__attribute__((noinline)) void Sim::l1hot_set(uint32_t pid) {
    // the packet's fields l1net_tick reads (L1Hot), as it enters the network
    const L1Pkt& p = l1pk_[pid];
    if (l1hot_.size() < l1pk_.size()) l1hot_.resize(l1pk_.size());
    if (p.nflits > 0xFFFF) [[unlikely]] throw std::runtime_error("l1net: a packet of over 65,535 flits");
    l1hot_[pid] = L1Hot{p.ready, p.dst, uint16_t(p.nflits), uint8_t(p.kind), p.cmdq};
}

void Sim::l1net_push(uint32_t noc, uint32_t pid) {
    // a packet into its source router's NIU queue (its class's), the network ticking from its ready time on
    L1Net& n = l1net_[noc];
    const uint32_t gx = chip.spec.grid_x, gy = chip.spec.grid_y;
    const uint32_t ncls = std::max<uint32_t>(1, tm.noc_l1_net_classes) > 1 ? 2 : 1;
    const uint32_t RB = ncls > 1 ? std::max<uint32_t>(1, tm.noc_l1_net_resp_vcs) : 1, NV = 2 + (ncls - 1) * 2 * RB;
    if (n.qhn.empty()) {
        const size_t nr = size_t(gx) * gy;
        // (the queues' slots: a power of two at least every VC buffer, l1net_tick's cap, before noc_l1_net_coarse's
        // rounding down; the count's 8 bits hold up to 255)
        const uint32_t qcap = std::max<uint32_t>({1u, tm.noc_l1_net_buf, tm.noc_l1_net_req_buf});
        if (qcap > 128) throw std::runtime_error("noc_l1_net_buf / noc_l1_net_req_buf over 128 flits");
        n.qs = uint32_t(std::bit_width(qcap - 1));
        n.qb.assign((nr * 3 * NV) << n.qs, 0), n.qhn.assign(nr * 3 * NV, 0), n.cnt.assign(nr * 3 * NV, 0), n.oal.assign(nr * 3 * NV, -1), n.ial.assign(nr * 3 * NV, -1);
        n.nic.resize(nr * ncls), n.nic_idx.assign(nr * ncls, 0);
        n.nic_vc.assign(nr * ncls, 0), n.slave.assign(nr, 0);
        if (tm.noc_l1_net_svc_gap) n.sfree.assign(nr, 0);
        if (3 * NV > 64) throw std::runtime_error("noc_l1_net_resp_vcs over 9 (more than 64 input VCs a router)");
        n.rt.assign(nr, L1Net::Rt{}), n.ups.assign(nr * 2, 0);
        const uint32_t up = noc ? gx - 1 : 1, vp = noc ? gy - 1 : 1;  // (step -1 or +1, wrapped)
        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t x = r % gx, y = r / gx;
            n.rt[r].rx = uint16_t(x), n.rt[r].ry = uint16_t(y);
            n.rt[r].nbr[0] = y * gx + (x + up) % gx, n.rt[r].nbr[1] = ((y + vp) % gy) * gx + x;
        }
        for (uint32_t r = 0; r < nr; r++)
            for (uint32_t o = 0; o < 2; o++) n.ups[size_t(n.rt[r].nbr[o]) * 2 + o] = r;
        for (uint32_t li = 0; li < 3 * NV; li++) n.lport[li] = uint8_t(li / NV), n.lvc[li] = uint8_t(li % NV);
        for (uint32_t v = 0; v < NV; v++) n.vdl[v] = uint8_t(v < 2 ? (v & 1) : ((v - 2) / RB) & 1);
    }
    const L1Pkt& p = l1pk_[pid];
    l1hot_set(pid);  // (a call, no test here: l1net_push keeps its control flow, as its PGO profile has it)
    const uint32_t r = (p.src >> 6) * gx + (p.src & 63);
    const uint32_t cls = ncls > 1 && p.kind == 1 ? 1 : 0;  // (a DRAM write: a request)
    n.nic[size_t(r) * ncls + cls].push_back(pid);
    L1Net::Rt& R = n.rt[r];
    R.nm |= uint8_t(1u << cls);
    R.frz = 0;
    if (!R.act) R.act = 1, n.alist.push_back(r);
    if (!n.ticking) {
        n.ticking = true;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 3;
        schedule_effect(std::max(H().now, p.ready), e);
    }
}

void Sim::l1net_land(uint32_t pid, uint64_t now) {
    // a response's tail at the reader: its data and counters (as read_response's). The network runs in the global
    // domain G1, whose effects on a tile may land no sooner than the lookahead (look_ = noc_issue + noc_hop cycles):
    // the landing is that much after the tail (noc_l1_net_svc is counted inside it, l1net_tick)
    const L1Pkt& p = l1pk_[pid];
    now += uint64_t(tm.noc_issue) + tm.noc_hop;  // (= look_ with the lookahead on, the default; the same with it off)
    // (noc_ans_read: an L1 read's response formed at the far core's NIU, here as its landing that much later; a DRAM
    // read's answer is in dram_latency. Arithmetic, not a test: l1net_land keeps its profile's control flow)
    now += uint64_t(tm.noc_ans_read) * uint64_t(1u - p.dram_rd);
    NocPort& out = ports_[p.tile * chip.spec.nocs + p.noc];
    out.in_free = std::max(out.in_free, now);
    const uint32_t prev_tx = H().cur_tx;
    if (trace_tx) [[unlikely]] H().cur_tx = p.tx;
    if (trace || (log_noc & 1)) [[unlikely]]
        read_resps.push_back({p.ready, now, p.tile, p.x.far_coord, p.x.len, uint8_t(p.noc), uint16_t(p.x.txn_id)});
    uint32_t e = new_effect();
    effects_[e].kind = Effect::NocData, effects_[e].tile = p.tile, effects_[e].x = p.x, effects_[e].a = p.x.far_coord;
    effects_[e].data.clear();
    schedule_effect(now, e);
    for (uint32_t which : {1u, 6u}) {  // C_RD_RESP + 1, C_OUTSTANDING - 1
        uint32_t c = new_effect();
        Effect& ef = effects_[c];
        ef.kind = Effect::NocCounter, ef.tile = p.tile, ef.a = p.noc, ef.b = which;
        ef.c = (uint32_t(which == 1 ? 1 : -1) & 0xFFFF) | (p.x.txn_id << 16);
        schedule_effect(now, c);
    }
    if (niu_on()) [[unlikely]] niu_release(p.tile, p.noc, p.x.len, now);
    land_dram_rd(p, now);  // (out of line: l1net_land keeps the control flow of its PGO profile)
    H().cur_tx = prev_tx;
}

// dram_read_net: a DRAM read's response landed through the flit-level network (l1net_land): the multicast-with-DRAM-reads
// diagnostic (Chip::note_diag 7) counts the read as no longer on its way, as read_response does for a response by the
// links' bookings (without it the reading tile's count of reads whose landing was not known at the issue never went
// down with dram_read_net on, and every later multicast on that NoC was counted: 1.2 M false notes in a 128-user
// step). Diagnostics only: no time reads it.
// Also (noc_xnoc_pct / noc_port_l1_bytes, default 0): the response's landing in the reader's port as read_response
// books it for the responses by the links' bookings: the port's last response end (resp_end: the other NoC's
// writes and multicasts landing in or leaving this core within noc_xnoc_window pay noc_xnoc_pct) and its L1 side
// (noc_port_l1_bytes: shared with the port's outgoing data). Without these the read responses of the flit-level
// network (dram_read_net / noc_l1_net, the default) were invisible to both switches.
[[gnu::noinline]] void Sim::land_dram_rd(const L1Pkt& p, uint64_t now) {
    if (diag_mcdr_on_ && p.dram_rd) diag_mcdr_resp(p.tile, p.noc, now);
    if (tm.noc_xnoc_pct | tm.noc_port_l1_bytes) [[unlikely]] {
        NocPort& out = ports_[p.tile * chip.spec.nocs + p.noc];
        if (tm.noc_xnoc_pct) out.resp_end = std::max(out.resp_end, now);
        if (tm.noc_port_l1_bytes) {
            const uint64_t n = (uint64_t(p.x.len) + tm.noc_port_l1_bytes - 1) / tm.noc_port_l1_bytes;
            const uint64_t ser = (uint64_t(p.x.len) + 63) / 64;  // (the landing's start: its flits before the tail)
            l1_book(out, now > ser ? now - ser : 0, n, p.x.len, true);
        }
    }
}

uint32_t Sim::isa_dl(uint32_t op) const {
    // tt_done_isa: the Matrix Unit's latency table (sim.h), D = tm.tt_done_isa for the 5-cycle instructions
    const uint32_t d = tm.tt_done_isa;
    switch (op) {
        case TT_OP_MVMUL: case TT_OP_DOTPV: case TT_OP_GAPOOL: case TT_OP_ELWMUL: case TT_OP_GMPOOL: case TT_OP_ELWADD:
        case TT_OP_ELWSUB: return d;
        case TT_OP_MOVA2D: case TT_OP_MOVB2D: case TT_OP_MOVB2A: case TT_OP_MOVDBGA2D: return d >= 1 ? d - 1 : 0;
        case TT_OP_MOVD2A: return d >= 3 ? d - 3 : 0;
        case TT_OP_SETRWC: case TT_OP_INCRWC: case TT_OP_CLEARDVALID: case TT_OP_CLREXPHIST: case TT_OP_GATESRCRST:
        case TT_OP_SHIFTXA: case TT_OP_SHIFTXB: case TT_OP_ZEROSRC: case TT_OP_TRNSPSRCB: return 0;
        default: return unit_dl_[U_MATH];
    }
}

void Sim::l1net_wissue(uint32_t tile, uint32_t noc, uint32_t me, const NocTxn& x, uint64_t ready, uint32_t de,
                       uint32_t ch, uint32_t cb, bool cmdq, bool ws_issue, uint32_t ws_seq) {
    // dram_write_net: a DRAM write's packet (1 + len / flit flits) queued at this core's NIU from `ready` on (tok: not
    // its ack waits for its token's turn at its endpoint, wtok_issue / wtok_take / wtok_land)
    uint32_t pid;
    if (!l1pk_free_.empty()) pid = l1pk_free_.back(), l1pk_free_.pop_back();
    else pid = uint32_t(l1pk_.size()), l1pk_.emplace_back();
    L1Pkt& p = l1pk_[pid];
    p.tile = tile, p.src = me, p.dst = x.far_coord, p.nflits = l1_nflits(x.len, x.far_addr), p.kind = 2, p.ready = ready;
    p.x = x, p.noc = noc, p.de = de, p.ch = ch, p.cb = cb, p.turn = 0, p.booked = 0, p.cmdq = cmdq, p.early = 0;
    p.ws_issue = ws_issue, p.ws_seq = ws_seq, p.dram_rd = 0;
    if (ch == ~1u) p.nflits = 1;  // (an atomic: its operand in the header)
    if (ch >= ~1u && tm.l1_write_net_early && ready >= H().cur_time + tm.noc_issue)  // (into the network that early)
        p.early = tm.noc_issue, p.ready = ready - tm.noc_issue;
    p.tx = H().cur_tx;
    if (tm.dram_write_net_rdhold) {  // (one more write of this core's NoC to put in)
        if (wq_nic_.size() < size_t(chip.tiles.size()) * 2) wq_nic_.assign(size_t(chip.tiles.size()) * 2, 0),
            wq_rdheld_.resize(size_t(chip.tiles.size()) * 2);
        wq_nic_[size_t(tile) * 2 + noc]++;
    }
    p.tokfid = ~0u;  // (noc_wr_req_share: a DRAM write's token, wtok_issue)
    if (tm.noc_wr_req_share && ch < ~1u && tm.noc_req_net) [[unlikely]]
        wtok_issue(tile, noc, me, hops(noc, me, x.far_coord), ch, x, ready, pid);
    l1net_[noc].live++;
    l1net_push(noc, pid);
}

void Sim::wtok_issue(uint32_t tile, uint32_t noc, uint32_t me, uint32_t h, uint32_t ch, const NocTxn& x, uint64_t start,
                     uint32_t pid) {
    // noc_wr_req_share: write pid's token (a read request's flit: its way, port, VC) into the request network at this
    // core's router from `start` on (as a read: the network's tick, if it is not running, from start + noc_header)
    const int gx = int(chip.spec.grid_x);
    ReqNet& net = rnet_[noc];
    if (net.q.empty()) req_net_init(noc);
    uint32_t fid;
    if (!rflits_free_.empty()) fid = rflits_free_.back(), rflits_free_.pop_back();
    else fid = uint32_t(rflits_.size()), rflits_.emplace_back();
    rflits_[fid] = {tile, noc, h, ch, x.far_coord, x, H().cur_tx};
    WTok& w = rtok_[fid];
    w = WTok{};
    w.tile = tile, w.noc = noc, w.txn = x.txn_id, w.hops = tm.noc_return_wrap ? hops(noc, x.far_coord, me) : h, w.pid = pid;
    l1pk_[pid].tokfid = fid;
    const uint32_t r = (me >> 6) * gx + (me & 63);
    req_route(noc, r, 0, 0, rflits_[fid]);
    req_push(net, uint32_t(r * 6 + 0), fid);
    net.occ_inc(r);
    net.mark(r);
    net.dirty = true;
    net.flits++;
    if (!net.ticking) {
        net.ticking = true;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 0;
        schedule_effect(start + tm.noc_header, e);
    }
}

bool Sim::wtok_take(uint32_t key) {
    // noc_wr_req_share: the endpoint's queue starts with write tokens: take them (no port or channel time); a write
    // already landed gets its ack now (its hops back), one not yet landed acks as it lands (wtok_land); true when the
    // queue is then empty
    auto& dq = rend_q_[key];
    while (!dq.empty()) {
        const uint32_t fid = dq.front();
        auto it = rtok_.find(fid);
        if (it == rtok_.end()) return false;
        dq.pop_front(), rend_n_[key]--;
        if (tm.noc_req_endq_port && !rend_np_.empty()) rend_np_[size_t(key) * 3 + rflits_[fid].inp]--;
        rflits_free_.push_back(fid);
        ReqNet& rn = rnet_[key >> 12];
        rn.dirty = true;  // (room for an eject)
        if (!rn.cand_bits.empty()) rn.mark(((key & 0xFFF) >> 6) * chip.spec.grid_x + (key & 63));
        WTok& w = it->second;
        if (w.niu) wtok_release(w);  // (2: the writer's NIU lets it go now)
        if (!w.landed) {  // (its write acks as it lands, wtok_land; the flit id may be reused from now on)
            l1pk_[w.pid].tokfid = ~1u;
            rtok_.erase(it);
            continue;
        }
        if (w.ack != ~0ull)  // (the hops back from now, an effect on a tile from the network's domain: the lookahead)
            wtok_ack(w, std::max<uint64_t>(w.ack, H().now + std::max<uint64_t>(uint64_t(w.hops) * tm.noc_hop,
                                                                              uint64_t(tm.noc_issue) + tm.noc_hop)));
        rtok_.erase(it);
    }
    if (tm.dram_wq_reads_first >= 2) {  // (no read queued here any more: the held writes go, as req_endpoint's)
        const uint64_t now = H().now;
        auto bt = wbuf_.find(key);
        if (bt != wbuf_.end()) {
            for (auto [ch, len] : bt->second) dram_serve(ch, now, len, tm.dram_write_min_cycles, true);
            bt->second.clear();
        }
        auto it = wqk_.find(key);
        if (it != wqk_.end()) {
            while (!it->second.empty()) {
                HeldWrite hw = it->second.front();
                it->second.pop_front();
                wq_complete(hw.ch, hw);
            }
        }
    }
    return true;
}

bool Sim::wtok_niu(const L1Pkt& p, uint32_t what) {
    // noc_wr_req_share 2: write p's head (what 1) or tail (2) is in its router while the endpoint has not taken its
    // token and holds reads queued: the writer's NIU keeps counting it (dram_write_net_cmdq's command,
    // dram_write_net_rdhold's reads) until wtok_take; true when held so (an endpoint with no read queued: as 1)
    auto it = rtok_.find(p.tokfid);
    if (it == rtok_.end()) return false;
    const auto& dq = rend_q_[(p.noc << 12) | (p.dst & 0xFFF)];
    bool reads = false;
    for (uint32_t i = 0; i < dq.size() && !reads; i++) reads = !rtok_.count(dq.at(i));
    if (!reads) return false;
    WTok& w = it->second;
    w.niu |= uint8_t(what), w.cb = p.cb, w.early = p.early;
    return true;
}

void Sim::wtok_release(const WTok& w) {
    // noc_wr_req_share 2: its token taken: what l1net_whead / l1net_wsent held back, now (effects on the writer's
    // tile from the network's domain: the lookahead on)
    const uint64_t at = H().now + std::max<uint64_t>(w.early, uint64_t(tm.noc_issue) + tm.noc_hop);
    if (w.niu & 1) {
        if (wq_pending_.size() > w.tile && wq_pending_[w.tile]) wq_pending_[w.tile]--;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::CmdFree, effects_[e].tile = w.tile, effects_[e].a = w.noc, effects_[e].b = w.cb;
        effects_[e].c = 1;
        schedule_effect(at, e);
    }
    if ((w.niu & 2) && tm.dram_write_net_rdhold && wq_nic_.size() > size_t(w.tile) * 2 + w.noc) {
        const size_t k = size_t(w.tile) * 2 + w.noc;
        if (wq_nic_[k]) wq_nic_[k]--;
        if (!wq_rdheld_[k].empty()) {
            uint32_t e = new_effect();
            effects_[e].kind = Effect::WqRelease, effects_[e].tile = w.tile, effects_[e].a = w.noc;
            schedule_effect(at, e);
        }
    }
}

void Sim::wtok_ack(const WTok& w, uint64_t at) {
    // noc_wr_req_share: a non-posted write's ack counters at `at` (C_WR_ACK + 1, C_OUTSTANDING - 1), as l1net_wland's
    for (uint32_t which : {0u, 6u}) {
        uint32_t c = new_effect();
        Effect& ef = effects_[c];
        ef.kind = Effect::NocCounter, ef.tile = w.tile, ef.a = w.noc, ef.b = which;
        ef.c = (uint32_t(which == 0 ? 1 : -1) & 0xFFFF) | (w.txn << 16);
        schedule_effect(at, c);
    }
}

bool Sim::wtok_empty(uint32_t key) {
    // req_endpoint's "nothing queued" (noc_wr_req_share: the write tokens at the head taken first, wtok_take; out of
    // line so that req_endpoint's control flow stays as its PGO profile has it)
    if (tm.noc_wr_req_share && !rend_q_[key].empty()) [[unlikely]] return wtok_take(key);
    return rend_q_[key].empty();
}

bool Sim::wtok_land(const L1Pkt& p, uint64_t ack) {
    // noc_wr_req_share: write p's tail at its endpoint, its ack due at `ack` (~0: posted): true when the endpoint has
    // not taken its token yet (the ack waits for wtok_take), false when it has (the ack as before)
    if (p.tokfid == ~1u) return false;  // (its token taken already)
    auto it = rtok_.find(p.tokfid);
    if (it == rtok_.end()) return false;
    WTok& w = it->second;
    w.landed = 1, w.ack = ack;
    return true;
}

void Sim::ws_word(const L1Pkt& p, uint64_t now, uint64_t at) {
    // noc_write_sent_hold: its tail in at `now`, held when later than H past its ready time + its flits (one a cycle
    // with nothing in its way); the word lands on the writer's port the lookahead later (CmdFree c 2 / 3, its number)
    const bool held = now > p.ready + p.nflits + tm.noc_write_sent_hold;
    if (ws_dbg_) [[unlikely]] fprintf(stderr, "ws tile %u noc %u seq %u len %u flits %u ready %llu in %llu late %lld\n", p.tile,
                                     p.noc, p.ws_seq, p.x.len, p.nflits, (unsigned long long)p.ready,
                                     (unsigned long long)now, (long long)(now - p.ready) - (long long)p.nflits);
    uint32_t e = new_effect();
    effects_[e].kind = Effect::CmdFree, effects_[e].tile = p.tile, effects_[e].a = p.noc, effects_[e].b = 0;
    effects_[e].c = held ? 3 : 2, effects_[e].t2 = p.ws_seq;
    schedule_effect(at, e);
}

void Sim::l1net_wsent(uint32_t pid, uint64_t now) {
    // its tail in its router: the writer's sent counters (as the issue's at `sent` without the network); the network's
    // effects on a tile land no sooner than the lookahead (l1net_land)
    const L1Pkt& p = l1pk_[pid];
    const uint64_t at = now + std::max<uint64_t>(p.early, uint64_t(tm.noc_issue) + tm.noc_hop);
    if (p.ws_seq) [[unlikely]] ws_word(p, now, at);  // (noc_write_sent_hold: the port's word on its entry)
    if (p.ch != ~1u && !p.ws_issue)  // (an atomic: no write counters; noc_write_sent: counted at the issue)
    for (uint32_t which : {p.x.posted ? 5u : 4u, 7u}) {  // C_P_SENT / C_NP_SENT + 1, C_OUTGOING - 1
        uint32_t c = new_effect();
        Effect& ef = effects_[c];
        ef.kind = Effect::NocCounter, ef.tile = p.tile, ef.a = p.noc, ef.b = which;
        ef.c = (uint32_t(which == 7 ? -1 : 1) & 0xFFFF) | (p.x.txn_id << 16);
        ef.tx = p.tx;  // (trace_tx: the packet's transaction; read only under trace_tx, so no test here)
        schedule_effect(at, c);
    }
    if (p.tokfid < ~1u && tm.noc_wr_req_share == 2 && wtok_niu(p, 2)) [[unlikely]] return;  // (held: wtok_take)
    if (tm.dram_write_net_rdhold && wq_nic_.size() > size_t(p.tile) * 2 + p.noc) {
        // (its tail in: one write fewer to put in; the reads held behind it go now, before the next write's packet)
        const size_t k = size_t(p.tile) * 2 + p.noc;
        if (wq_nic_[k]) wq_nic_[k]--;
        if (!wq_rdheld_[k].empty()) {  // (an effect on the tile: the lookahead on, l1net_land)
            uint32_t e = new_effect();
            effects_[e].kind = Effect::WqRelease, effects_[e].tile = p.tile, effects_[e].a = p.noc;
            schedule_effect(at, e);
        }
    }
}

void Sim::l1net_whead(uint32_t pid, uint64_t now) {
    // dram_write_net_cmdq: its head in its router: one fewer write waiting at the NIU; a command buffer held for it
    // (the write after the Q-th) is free (an effect on the tile, the lookahead on)
    const L1Pkt& p = l1pk_[pid];
    if (p.tokfid < ~1u && tm.noc_wr_req_share == 2 && wtok_niu(p, 1)) [[unlikely]] return;  // (held: wtok_take)
    if (wq_pending_.size() > p.tile && wq_pending_[p.tile]) wq_pending_[p.tile]--;
    uint32_t e = new_effect();
    effects_[e].kind = Effect::CmdFree, effects_[e].tile = p.tile, effects_[e].a = p.noc, effects_[e].b = p.cb;
    effects_[e].c = 1;
    schedule_effect(now + std::max<uint64_t>(p.early, uint64_t(tm.noc_issue) + tm.noc_hop), e);
}

[[gnu::noinline]] uint64_t Sim::write_ans(const L1Pkt& p) const {  // (out of line: l1net_wland keeps its profile's flow)
    return p.ch != ~0u ? 0 : p.x.kind == NocTxn::InlineWrite ? tm.noc_ans_inline : tm.noc_ans_write;
}

void Sim::l1net_wland(uint32_t pid, uint64_t now) {
    // its tail at the DRAM endpoint: into the channel now; its bytes there once written; the ack back over its hops (an
    // L1 write, l1_write_net: its bytes there now)
    const L1Pkt& p = l1pk_[pid];
    const uint64_t look = uint64_t(tm.noc_issue) + tm.noc_hop;
    const uint64_t net = now;  // (the network's time; l1_write_net_early: the true time p.early later)
    now += p.early;
    uint64_t done = now;
    const uint32_t ekey = (p.noc << 12) | (p.dst & 0xFFF);
    if (p.ch == ~1u) {  // (l1_write_net 2: an atomic at the far core: the read-modify-write, then its response)
        uint64_t at = now + tm.l1_atomic;
        if (tm.noc_atomic_serial)
            if (Tile* ft = chip.tile_at(p.dst)) {
                NocPort& in = ports_[ft->id * chip.spec.nocs + p.noc];
                at = std::max(now, in.at_free) + tm.noc_atomic_serial, in.at_free = at;
            }
        const uint32_t prev_tx = H().cur_tx;
        if (trace_tx) [[unlikely]] H().cur_tx = p.tx;
        schedule_effect(std::max(at, net + look), p.de);
        if (!p.x.posted) {
            const uint64_t r = std::max(at + tm.noc_ans_atomic +
                                            uint64_t(tm.noc_return_wrap ? hops(p.noc, p.dst, p.src)
                                                                        : hops(p.noc, p.src, p.dst)) * tm.noc_hop,
                                        net + look);
            uint32_t c = new_effect();
            Effect& ef = effects_[c];
            ef.kind = Effect::NocCounter, ef.tile = p.tile, ef.a = p.noc, ef.b = 2;  // C_AT_RESP + 1
            ef.c = 1u | (p.x.txn_id << 16);
            schedule_effect(r, c);
        }
        H().cur_tx = prev_tx;
        return;
    }
    if (p.ch == ~0u) {  // (l1_write_net: a write to a core's L1: its bytes there now)
        done = now;
    } else if (p.turn == 2) {  // (dram_port_vc: its channel time booked at its turn)
        done = std::max(p.booked, now);
    } else if (tm.dram_wq_reads_first == 3 && wr_rq(p.x) && !(rend_q_[ekey].empty() && wbuf_[ekey].empty())) {
        // (dram_wq_reads_first 3: reads queued at the endpoint: into its write buffer, acked as taken; the buffer is
        // written into the channel once no read is queued, req_endpoint; l1net_tick held the head while it was full)
        wbuf_[ekey].push_back({p.ch, p.x.len});
    } else if (tm.dram_wq_chan && tm.dram_chan_queue && wr_rq(p.x) &&
               (!chan_wait_[p.ch].empty() || !wchan_[p.ch].empty())) {
        // (dram_wq_chan: into the channel's write buffer, acked as taken; written in its turn, chan_tick)
        // (2: the buffer holds one place in the channel's queue: a read of each waiting endpoint, then one write)
        if (tm.dram_wq_chan == 1 || wchan_[p.ch].empty()) chan_wait_[p.ch].push_back(0x20000000u);
        wchan_[p.ch].push_back({p.x.len, p.x.far_addr});
        if (!chan_sched_[p.ch]) {
            chan_sched_[p.ch] = 1;
            uint32_t e = new_effect();
            effects_[e].kind = Effect::ReqTick, effects_[e].a = 0, effects_[e].b = p.ch, effects_[e].c = 2;
            schedule_effect(std::max(net + 1, dram_free_[p.ch] - std::min<uint64_t>(dram_free_[p.ch], chq(p.ch))), e);
        }
    } else {
        done = std::max(dram_serve(p.ch, now, p.x.len, tm.dram_write_min_cycles, true, false, p.x.far_addr), now);
    }
    const uint32_t prev_tx = H().cur_tx;
    if (trace_tx) [[unlikely]] H().cur_tx = p.tx;
    schedule_effect(std::max(done, net + look), p.de);
    if (p.tokfid != ~0u && p.x.posted) [[unlikely]] wtok_land(p, ~0ull);  // (noc_wr_req_share: no ack to hold)
    if (!p.x.posted) {
        // (noc_ans_write / _inline: a core's NIU forming the ack of a write into its L1; a DRAM write's ack as before)
        const uint64_t ans = (tm.noc_ans_write | tm.noc_ans_inline) ? write_ans(p) : 0;
        const uint64_t ack = std::max(done + ans + uint64_t(tm.noc_return_wrap ? hops(p.noc, p.dst, p.src)
                                                                                : hops(p.noc, p.src, p.dst)) * tm.noc_hop,
                                      net + look);
        // (noc_wr_req_share: the ack waits for its token's turn at the endpoint, wtok_take)
        if (p.tokfid != ~0u && wtok_land(p, ack)) [[unlikely]] {
            H().cur_tx = prev_tx;
            return;
        }
        for (uint32_t which : {0u, 6u}) {  // C_WR_ACK + 1, C_OUTSTANDING - 1
            uint32_t c = new_effect();
            Effect& ef = effects_[c];
            ef.kind = Effect::NocCounter, ef.tile = p.tile, ef.a = p.noc, ef.b = which;
            ef.c = (uint32_t(which == 0 ? 1 : -1) & 0xFFFF) | (p.x.txn_id << 16);
            schedule_effect(ack, c);
        }
    }
    H().cur_tx = prev_tx;
}

template <bool XB> void Sim::l1net_tick(uint32_t noc) {
    // one cycle of the L1 reads' network: arrivals, each active router's NIU injection, allocation, one flit an output
    L1Net& n = l1net_[noc];
    const uint64_t now = H().now;
    const int gx = int(chip.spec.grid_x), gy = int(chip.spec.grid_y);
    // (VCs an input: classes 1 the dateline's two; classes 2 the requests' two, then the responses' 2 x RB: response
    // VC 2 + dateline x RB + buddy; RB 1 is the layout before noc_l1_net_resp_vcs)
    const uint32_t ncls = std::max<uint32_t>(1, tm.noc_l1_net_classes) > 1 ? 2 : 1;
    const uint32_t RB = ncls > 1 ? std::max<uint32_t>(1, tm.noc_l1_net_resp_vcs) : 1, NV = 2 + (ncls - 1) * 2 * RB;
    // (noc_l1_net_coarse CK > 1: buffers and pools in CK-times-larger flits, rounded up; no division when off)
    const uint32_t CK = tm.noc_l1_net_coarse > 1 ? tm.noc_l1_net_coarse : 1;
    auto cdiv = [CK](uint32_t v) -> uint32_t { return CK > 1 ? (v + CK - 1) / CK : v; };
    const uint32_t B = std::max<uint32_t>(1, cdiv(tm.noc_l1_net_buf));
    const uint32_t Breq = ncls > 1 && tm.noc_l1_net_req_buf ? cdiv(tm.noc_l1_net_req_buf) : B;
    const uint32_t P = cdiv(tm.noc_l1_net_pool), S = tm.noc_l1_net_slave;
    const uint32_t WB = cdiv(tm.dram_write_net_buf);
    // (a hop: noc_hop cycles; coarse, the nearest multiple of CK, at least CK)
    const uint64_t HOP = CK > 1 ? std::max<uint64_t>(CK, (tm.noc_hop + CK / 2) / CK * CK) : tm.noc_hop;
    auto cap = [&](uint32_t v) -> uint32_t { return ncls > 1 && v < 2 ? Breq : B; };
    auto dl_of = [&](uint32_t v) -> uint32_t { return n.vdl[v]; };  // (v < 2 ? v & 1 : ((v - 2) / RB) & 1)
    // (room for one more flit in input queue qi: its VC's buffer and, with the pool, the input's shared one; a VC
    // holding no flit always has room for one, its own slot, so no VC is shut out for good)
    // (v: qi's VC, qi % NV; ip: its input, router * 3 + port = qi / NV)
    // (ir: the input's router, ip its port)
    // (the lambdas here always inlined: the PGO build inlined them by itself, and a few more lines in the loop left
    // the links' rr_bits call out of line, a call per output a cycle: a window ~6 % slower on macOS)
    auto room = [&](uint32_t qi, uint32_t v, uint32_t ir, uint32_t ip, bool wr = false) __attribute__((always_inline)) -> bool {
        if (n.cnt[qi] >= (wr && WB ? std::min(cap(v), WB) : cap(v))) return false;
        if (P && n.cnt[qi] && n.rt[ir].itot[ip] >= P) return false;  // (itot: the sum of the input's VCs' cnt)
        return true;
    };
    const uint32_t NI = 3 * NV;  // (a router's input queues; bit li of its qm / im)
    // (each set bit of m, in the order li = s0, s0 + 1, .., NI - 1, 0, .., s0 - 1: a round robin from s0 over the
    // queues it marks, as a loop over all of them that passes the others; f returns true to stop)
    auto rr_bits = [](uint64_t m, uint32_t s0, auto&& f) __attribute__((always_inline)) {
        uint64_t w = m & (~0ull << s0);
        for (int pass = 0; pass < 2; pass++, w = m & ~(~0ull << s0))
            while (w) {
                const uint32_t b = uint32_t(std::countr_zero(w));
                w &= w - 1;
                if (f(b)) return;
            }
    };
    const bool yfirst = noc != 0 && tm.noc1_y_first;
    const int step = noc ? -1 : 1;
    // (noc_req_wr_share 2: each input queue's packet heads in and tails out, for the read requests' FIFO places)
    const bool fifo_cnt = tm.noc_req_wr_share >= 2;
    if (fifo_cnt && n.hin.size() != n.qhn.size()) [[unlikely]] n.hin.assign(n.qhn.size(), 0), n.tout.assign(n.qhn.size(), 0);
    while (!n.transit.empty() && n.transit.front().t <= now) {
        const L1Transit tr = n.transit.front();
        n.transit.pop_front();
        n.qpush(tr.qi, tr.f);
        if (fifo_cnt && (tr.f & 0xFFFF) == 0) n.hin[tr.qi]++;  // (noc_req_wr_share 2: a packet's head in)
        const uint32_t r = tr.r;
        L1Net::Rt& R = n.rt[r];
        R.frz = 0;
        R.qm |= 1ull << (tr.qi - r * NI);
        if (!R.act) R.act = 1, n.alist.push_back(r);
    }
    // (the next output and downstream VC of packet pid's head at router r, from input `port` VC v: 0 eject)
    auto want = [&](uint32_t r, uint32_t pid, uint32_t port, uint32_t v, uint32_t& nv) __attribute__((always_inline)) -> uint32_t {
        const L1Hot& p = l1hot_[pid];
        const int x = n.rt[r].rx, y = n.rt[r].ry, dx = int(p.dst & 63), dy = int(p.dst >> 6);
        for (int pass = 0; pass < 2; pass++) {
            const bool xdim = (pass == 0) != yfirst;
            if (xdim ? x == dx : y == dy) continue;
            const int c = xdim ? x : y, g = xdim ? gx : gy;
            const bool cross = step > 0 ? c == g - 1 : c == 0;  // (the wrap link: the dateline)
            const uint32_t o = xdim ? 1 : 2;
            const uint32_t dl = (cross || (port == o && dl_of(v))) ? 1 : 0;
            nv = ncls > 1 && p.kind == 1 ? 2 + dl * RB : dl;  // (a response: its buddies from there, the allocation picks)
            return o;
        }
        nv = v;
        return 0;
    };
    bool moved = false;
    std::vector<uint32_t>& keep = n.keep;
    keep.clear();
    for (uint32_t r : n.alist) {
        L1Net::Rt& R = n.rt[r];
        if (R.frz) {  // (it would do nothing: Rt::frz; it still holds flits or packets)
            keep.push_back(r);
            continue;
        }
        bool acts = false, ext = false;  // (this visit moved or allocated; met a test of time or of state outside)
        // the NIU: one flit a cycle from its queue(s) into the local input (its class's dateline-0 VC)
        for (uint32_t k = 0; k < ncls && R.nm; k++) {  // (nm: its NIU holds a packet)
            const uint32_t c = R.nrr + k < ncls ? R.nrr + k : R.nrr + k - ncls;  // ((nrr + k) % ncls)
            Ring<uint32_t>& nq = n.nic[size_t(r) * ncls + c];
            if (nq.empty()) continue;
            const uint32_t pid = nq.front();
            const L1Hot& p = l1hot_[pid];
            if (p.ready > now) {
                ext = true;
                continue;
            }
            uint16_t& idx = n.nic_idx[size_t(r) * ncls + c];
            uint8_t& nvc = n.nic_vc[size_t(r) * ncls + c];
            if (idx == 0) {  // (a packet's head: its local input VC, a response the buddy with the most room)
                nvc = uint8_t(ncls > 1 && p.kind == 1 ? 2 : 0);
                if (ncls > 1 && p.kind == 1 && RB > 1)
                    for (uint32_t b = 1; b < RB; b++)
                        if (n.cnt[(r * 3) * NV + 2 + b] < n.cnt[(r * 3) * NV + nvc]) nvc = uint8_t(2 + b);
            }
            const uint32_t qi = (r * 3 + 0) * NV + nvc;
            if (!room(qi, nvc, r, 0, p.kind == 2)) continue;
            // (a flit: its packet << 16 | its index, and bit 48 a DRAM / L1 write's (kind 2), bit 49 its tail, so that
            // the links need not look at its packet; uint32_t(f >> 16) is the packet still)
            n.qpush(qi, (uint64_t(pid) << 16) | idx | (uint64_t(p.kind == 2) << 48) |
                            (uint64_t(idx + 1u == p.nflits) << 49)),
                n.cnt[qi]++, R.itot[0]++;
            if (fifo_cnt && idx == 0) n.hin[qi]++;
            R.qm |= 1ull << (qi - r * NI);
            if (idx == 0 && p.kind == 2 && p.cmdq) l1net_whead(pid, now);
            if (++idx == p.nflits) {
                nq.pop_front(), idx = 0;
                if (nq.empty()) R.nm &= uint8_t(~(1u << c));
                if (S && p.kind == 1 && n.slave[r]) n.slave[r]--;  // (its response all in: the NIU takes another request)
                if (p.kind == 2) l1net_wsent(pid, now);
            }
            R.nrr = uint8_t(c + 1 < ncls ? c + 1 : 0);
            moved = acts = true;
            break;
        }
        // allocation: each input whose head is a packet's head, not yet holding an output, takes its output's VC if free
        // (the inputs with a flit and no output, in turn from arr: im and qm say which; nothing in the loop changes
        // another input's)
        rr_bits(R.qm & ~R.im, R.arr, [&](uint32_t li) __attribute__((always_inline)) -> bool {
            const uint32_t qi = r * NI + li;
            const uint64_t f = n.qfront(qi);
            if ((f & 0xFFFF) != 0) return false;
            uint32_t nv = 0;
            const uint32_t pid = uint32_t(f >> 16);
            const uint32_t o = want(r, pid, n.lport[li], n.lvc[li], nv);
            if (o == 0 && S && l1hot_[pid].kind == 0 && n.slave[r] >= S) return false;  // (the NIU holds S requests)
            // (dram_port_vc: a DRAM endpoint takes another class's write's head in its turn at the channel)
            if (o == 0 && l1hot_[pid].kind == 2 && l1pk_[pid].ch < ~1u && !wr_rq(l1pk_[pid].x) && tm.dram_chan_queue &&
                l1pk_[pid].turn != 2) {
                ext = true;  // (the channel's time and turns: outside the network)
                L1Pkt& wp = l1pk_[pid];
                if (wp.turn == 1) return false;  // (in the channel's queue)
                if (dram_free_[wp.ch] > now + chq(wp.ch) || !chan_wait_[wp.ch].empty()) {
                    wp.turn = 1;  // (wait for it, chan_tick)
                    chan_wait_[wp.ch].push_back(0x40000000u | pid);
                    if (!chan_sched_[wp.ch]) {
                        chan_sched_[wp.ch] = 1;
                        uint32_t e = new_effect();
                        effects_[e].kind = Effect::ReqTick, effects_[e].a = 0, effects_[e].b = wp.ch, effects_[e].c = 2;
                        schedule_effect(std::max(now + 1, dram_free_[wp.ch] - std::min<uint64_t>(dram_free_[wp.ch], chq(wp.ch))), e);
                    }
                    return false;
                }
                wp.turn = 2;  // (the channel takes it now)
                if (!wr_rq(wp.x)) port_tag_ = (wp.noc << 12) | (wp.dst & 0xFFF);  // (dram_port_vc: its port's)
                wp.booked = dram_serve(wp.ch, now, wp.x.len, tm.dram_write_min_cycles, true, false, wp.x.far_addr);
                port_tag_ = ~0u;
            }
            if (o == 0 && l1hot_[pid].kind == 2 && l1pk_[pid].ch < ~1u && tm.dram_wq_chan &&
                wr_rq(l1pk_[pid].x) &&
                wchan_[l1pk_[pid].ch].size() >= (tm.dram_wq_chan_entries ? tm.dram_wq_chan_entries : tm.dram_wq_entries)) {
                ext = true;
                return false;  // (dram_wq_chan: the channel's write buffer full: the write waits here)
            }
            if (o == 0 && l1hot_[pid].kind == 2 && l1pk_[pid].ch != ~0u && tm.dram_wq_reads_first == 3 &&
                wr_rq(l1pk_[pid].x)) {  // (dram_port_vc: another class's write is not held by this buffer)
                // (dram_wq_reads_first 3: reads queued and the endpoint's write buffer full: the write waits here)
                const uint32_t ekey = (noc << 12) | (l1pk_[pid].dst & 0xFFF);
                if (!rend_q_[ekey].empty() && wbuf_[ekey].size() >= tm.dram_wq_entries) {
                    ext = true;
                    return false;
                }
            }
            if (o != 0 && ncls > 1 && l1hot_[pid].kind == 1 && RB > 1) {
                // (a response: the free buddy with the most room downstream)
                const uint32_t base = nv, nq0 = (R.nbr[o - 1] * 3 + o) * NV;
                int best = -1, best_room = -1;
                for (uint32_t b = 0; b < RB; b++) {
                    if (n.oal[(size_t(r) * 3 + o) * NV + base + b] >= 0) continue;
                    const int rm = int(cap(base + b)) - int(n.cnt[nq0 + base + b]);
                    if (rm > best_room) best_room = rm, best = int(base + b);
                }
                if (best < 0) return false;
                nv = uint32_t(best);
            }
            const size_t slot = (size_t(r) * 3 + o) * NV + nv;
            if (n.oal[slot] >= 0) return false;
            n.oal[slot] = int32_t(qi), n.ial[qi] = int32_t(o * NV + nv);
            R.om[o] |= 1u << nv, R.im |= 1ull << li, R.oh |= uint8_t(1u << o);
            R.arr = uint8_t(li + 1 < NI ? li + 1 : 0);
            acts = true;
            return false;
        });
        // the links (and the ejection): one flit an output a cycle
        const int x = R.rx, y = R.ry;
        // (an output no VC holds moves nothing, oh: its link's bytes are counted when it next does, the same as
        // counted every cycle: min(cap, min(cap, a + e1 L) + e2 L) = min(cap, a + (e1 + e2) L); a move at one output
        // changes no other output's)
        uint32_t ohm = R.oh;
        [[maybe_unused]] uint32_t inu = 0, s0 = 0;  // (XB: the input ports that gave a flit this cycle; the first output)
        if constexpr (XB) {
            // (noc_l1_net_xbar_in: the outputs in turn from orr, as the bits of oh rotated by it)
            s0 = R.orr;
            ohm = ((ohm >> s0) | (ohm << (3 - s0))) & 7u;
            if (R.oh) R.orr = uint8_t(s0 + 1 < 3 ? s0 + 1 : 0);
        }
        for (; ohm; ohm &= ohm - 1) {
            uint32_t o = uint32_t(std::countr_zero(ohm));
            if constexpr (XB) o = o + s0 < 3 ? o + s0 : o + s0 - 3;
            const uint32_t held = R.om[o];
            uint32_t* lb = nullptr;  // (noc_l1_net_link_bytes: this link's bytes in hand, a flit's worth to move one)
            const uint32_t LB = tm.noc_l1_net_link_bytes, FB = std::max<uint32_t>(1, tm.noc_l1_net_flit) * CK;
            if (LB && o != 0) {
                if (n.lacc.empty()) n.lacc.assign(size_t(gx) * gy * 3, 0), n.lat_.assign(size_t(gx) * gy * 3, 0);
                const size_t li = size_t(r) * 3 + o;
                const uint64_t el = now - std::min(now, n.lat_[li]);
                n.lacc[li] = uint32_t(std::min<uint64_t>(uint64_t(FB) + uint64_t(LB) * CK, n.lacc[li] + el * LB));
                n.lat_[li] = now;
                if (n.lacc[li] < FB) {
                    ext = true;  // (bytes in hand grow with time)
                    continue;
                }
                lb = &n.lacc[li];
            }
            rr_bits(held, R.lrr[o], [&](uint32_t nv) __attribute__((always_inline)) -> bool {  // (the held VCs, in turn from lrr)
                const size_t slot = (size_t(r) * 3 + o) * NV + nv;
                const int32_t qi = n.oal[slot];
                if (n.qempty(uint32_t(qi))) return false;
                if constexpr (XB)
                    if ((inu >> n.lport[uint32_t(qi) - r * NI]) & 1) return false;  // (its input port gave one)
                const uint64_t f = n.qfront(uint32_t(qi));
                if (o != 0) {
                    const uint32_t nr = R.nbr[o - 1];  // (the next router: x or y +- 1, wrapped)
                    const uint32_t nqi = (nr * 3 + o) * NV + nv;
                    if (!room(nqi, nv, nr, o, (f >> 48) & 1)) return false;
                    if (tm.dram_write_net_links && ((f >> 48) & 1)) {
                        // (dram_write_net_links: the link's bookings; booked now, by turns with them)
                        const size_t lfi = ((size_t(noc) * 2 + (o - 1)) * gy + y) * gx + x;
                        uint64_t& lf = link_free_[lfi];
                        if (lf > now) {
                            const uint64_t on = net_link_held_now(lfi, now);  // (2: a booking holds it now)
                            if ((now / CK + uint64_t(x) + uint64_t(y)) & on & 1) {
                                ext = true;  // (the turns with the links' bookings: time)
                                return false;
                            }
                            lf += on * CK;
                        } else {
                            lf = now + CK;
                        }
                    }
                    n.cnt[nqi]++, n.rt[nr].itot[o]++;
                    n.transit.push_back({now + HOP, nqi, nr, f});
                }
                const uint32_t li = uint32_t(qi) - r * NI;  // (the input queue holding this output, of router r)
                n.qpop(uint32_t(qi)), n.cnt[qi]--, R.itot[n.lport[li]]--;
                if constexpr (XB) inu |= 1u << n.lport[li];
                if (fifo_cnt && ((f >> 49) & 1)) n.tout[qi]++;  // (noc_req_wr_share 2: its tail out)
                // (room in it: the router feeding it may move again, its NIU being this router's own)
                if (const uint32_t lp = n.lport[li]; lp) n.rt[n.ups[size_t(r) * 2 + lp - 1]].frz = 0;
                if (n.qempty(uint32_t(qi))) R.qm &= ~(1ull << li);
                if (lb) *lb -= FB;
                R.lrr[o] = uint8_t(nv + 1 < NV ? nv + 1 : 0);
                moved = acts = true;
                const uint32_t pid = uint32_t(f >> 16);
                if ((f >> 49) & 1) {  // (its tail: (f & 0xFFFF) + 1 == nflits)
                    n.oal[slot] = -1, n.ial[qi] = -1;
                    R.om[o] &= ~(1u << nv), R.im &= ~(1ull << li);
                    if (!R.om[o]) R.oh &= uint8_t(~(1u << o));
                    if (o == 0) {
                        if (l1hot_[pid].kind == 2) {  // (a DRAM / L1 write's tail at its endpoint)
                            l1net_wland(pid, now);
                            l1pk_free_.push_back(pid);
                            n.live--;
                        } else if (l1hot_[pid].kind == 0) {
                            // a request at its far core: the response, ready noc_l1_net_svc cycles on
                            if (S) n.slave[r]++;
                            const L1Pkt req = l1pk_[pid];
                            l1pk_[pid].kind = 1, l1pk_[pid].src = req.dst, l1pk_[pid].dst = req.src;
                            l1pk_[pid].nflits = l1_nflits(req.x.len, req.x.far_addr);
                            // (the landing's lookahead, l1net_land, stands for as much of the service time)
                            const uint32_t land = tm.noc_issue + tm.noc_hop;
                            l1pk_[pid].ready = now + (tm.noc_l1_net_svc > land ? tm.noc_l1_net_svc - land : 0);
                            if (tm.noc_l1_net_svc_gap) [[unlikely]]
                                l1pk_[pid].ready = l1net_svc_gap(n, r, l1pk_[pid].ready, l1pk_[pid].nflits);
                            l1net_push(noc, pid);
                        } else {
                            l1net_land(pid, now);
                            l1pk_free_.push_back(pid);
                            n.live--;
                        }
                    }
                }
                return true;
            });
        }
        const bool busy = R.qm != 0 || R.nm != 0;
        if (busy) keep.push_back(r);
        else R.act = 0;
        if (busy && !acts && !ext) R.frz = 1;
    }
    // (nothing adds to n.alist during the loop: a response is pushed at the router the loop is at, already active)
    n.alist.swap(keep);
    if (n.live == 0) {
        n.ticking = false;
        return;
    }
    uint64_t next = now + CK;
    if (!moved && n.transit.empty()) {  // (only NIU packets not ready yet: the next tick at the earliest one's time)
        uint64_t lo = ~0ull;
        for (uint32_t r : n.alist)
            for (uint32_t c = 0; c < ncls; c++)
                if (!n.nic[size_t(r) * ncls + c].empty()) lo = std::min(lo, l1hot_[n.nic[size_t(r) * ncls + c].front()].ready);
        if (lo != ~0ull && lo > next) next = lo;
    }
    uint32_t e = new_effect();
    effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 3;
    schedule_effect(next, e);
}

__attribute__((noinline)) void Sim::l1net_tick_plain(uint32_t noc) {
    // noc_l1_net_xbar_in 0 (a timing set with it off; out of line: apply_effect inlines only the default set's
    // l1net_tick<true>)
    l1net_tick<false>(noc);
}

uint64_t Sim::dram_head(uint64_t ready, uint64_t at, uint32_t len) const {
    // noc_l1_read_cut_through 2: when a DRAM read's head leaves the endpoint: the channel streams it at
    // dram_bytes_per_cycle, so its first bytes are out dram_latency after the channel started it (ready = the end +
    // dram_latency), never before the request was there + dram_latency. 0 (no head: the response leaves at ready)
    // otherwise. (Out of line, the switch's test here: the hot callers keep their control flow, PGO.)
    if (tm.noc_l1_read_cut_through < 2) return 0;
    const uint32_t bpc = std::max<uint32_t>(1, tm.dram_bytes_per_cycle);
    const uint64_t ser = (uint64_t(len) + bpc - 1) / bpc;
    return std::max(at + tm.dram_latency, ready > ser ? ready - ser : 0);
}

uint64_t Sim::read_response(uint32_t tile, uint32_t noc, const NocTxn& x, uint32_t h, uint64_t ready, uint64_t head) {
    // the read's data from its far end back to the reader once the far end has it ready (noc_issue's read path);
    // head (noc_l1_read_cut_through 2, 0: none): the data goes onto the links from then, the tail no sooner than ready
    Tile& t = *chip.tiles[tile];
    NocPort& out = ports_[tile * chip.spec.nocs + noc];
    const uint32_t me = t.phys_coord();
    const uint64_t ser = (x.len + tm.noc_bytes_per_cycle - 1) / tm.noc_bytes_per_cycle;
    if (tm.noc_return_wrap) h = hops(noc, x.far_coord, me);  // (the data comes back the NoC's way round)
    uint64_t arrive = ready + uint64_t(h) * tm.noc_hop;
    uint64_t excess = 0;
    if (tm.noc_link_bytes_per_cycle) {
        const uint64_t al = route_links(noc, x.far_coord, me, head ? head : ready, x.len, true);
        if (tm.noc_resp_hold) {  // (the unloaded arrival: hops x hop + the link's serialization)
            const uint32_t lbpc = tm.noc_link_resp_bytes_per_cycle ? tm.noc_link_resp_bytes_per_cycle : tm.noc_link_bytes_per_cycle;
            const uint64_t hh = uint64_t(hops(noc, x.far_coord, me)) * tm.noc_hop;
            const uint64_t un = head ? std::max(ready + hh, head + hh + (x.len + lbpc - 1) / lbpc)
                                     : ready + hh + (x.len + lbpc - 1) / lbpc;
            excess = al > un ? al - un : 0;
        }
        arrive = std::max(arrive, al);
    }
    const uint64_t s3 = std::max(arrive - ser, in_free_of(out, true));
    uint64_t done = s3 + ser + in_share(out, s3, ser, true);  // (noc_in_vc: the writes' share of the intake)
    if (tm.noc_port_l1_bytes) {  // (the port's L1 side, shared with its outgoing data: noc_issue_'s l1_side)
        done = std::max(done, l1_book(out, s3, (x.len + tm.noc_port_l1_bytes - 1) / tm.noc_port_l1_bytes, x.len, true));
    }
    if (tm.noc_xnoc_pct) out.resp_end = std::max(out.resp_end, done);
    in_resp_done(out, done);
    if (diag_mcdr_on_) [[unlikely]] diag_mcdr_resp(tile, noc, done);
    if (trace || (log_noc & 1)) [[unlikely]]
        read_resps.push_back({ready, done, tile, x.far_coord, x.len, uint8_t(noc), uint16_t(x.txn_id)});
    if (rd_cap(me)) cap_release_at(tile, done);
    if (niu_on()) [[unlikely]] niu_release(tile, noc, x.len, done);
    uint32_t e = new_effect();
    effects_[e].kind = Effect::NocData, effects_[e].tile = tile, effects_[e].x = x, effects_[e].a = x.far_coord;
    effects_[e].data.clear();
    schedule_effect(done, e);
    for (uint32_t which : {1u, 6u}) {  // C_RD_RESP + 1, C_OUTSTANDING - 1
        uint32_t c = new_effect();
        Effect& ef = effects_[c];
        ef.kind = Effect::NocCounter, ef.tile = tile, ef.a = noc, ef.b = which;
        ef.c = (uint32_t(which == 1 ? 1 : -1) & 0xFFFF) | (x.txn_id << 16);
        schedule_effect(done, c);
    }
    return excess;
}

void Sim::dram_server_step(uint32_t key) {
    // the endpoint is free at H().now (or its next request has come): serve the arrived request with the smallest tag
    DramServer& sv = dram_servers_[key];
    sv.scheduled = false;
    if (sv.q.empty()) return;
    const uint64_t now = H().now;
    if (sv.busy_until > now) {
        sv.scheduled = true;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::DramServe, effects_[e].a = key;
        schedule_effect(sv.busy_until, e);
        return;
    }
    size_t best = SIZE_MAX;
    uint64_t first = ~0ull;
    for (size_t i = 0; i < sv.q.size(); i++) {
        const DramReq& r = sv.q[i];
        if (r.arrive <= now) {
            if (best == SIZE_MAX || r.tag < sv.q[best].tag || (r.tag == sv.q[best].tag && r.arrive < sv.q[best].arrive))
                best = i;
        } else {
            first = std::min(first, r.arrive);
        }
    }
    if (best == SIZE_MAX) {  // nothing has come yet
        sv.scheduled = true;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::DramServe, effects_[e].a = key;
        schedule_effect(first, e);
        return;
    }
    DramReq r = sv.q[best];
    sv.q[best] = sv.q.back();
    sv.q.pop_back();
    sv.v = r.tag;
    const uint64_t sp = dram_port_cycles(r.x.len);
    sv.busy_until = now + sp;
    if (tm.dram_dma_turns == 1 || tm.dram_dma_turns == 2) chan_last_sp_[r.ch] = tm.dram_dma_turns == 1 ? uint32_t(sp) : r.x.len;
    uint64_t ready = std::max(dram_serve(r.ch, now, r.x.len, 0, false, false, r.x.far_addr), now + sp) + tm.dram_latency;
    const uint32_t prev_tx = H().cur_tx;
    if (trace_tx) [[unlikely]] H().cur_tx = r.tx;
    const uint64_t ex = read_response(r.tile, r.noc, r.x, r.h, ready, dram_head(ready, now, r.x.len));
    H().cur_tx = prev_tx;
    if (tm.noc_resp_hold && ex > tm.noc_resp_hold) sv.busy_until = std::max(sv.busy_until, now + (ex - tm.noc_resp_hold));
    if (!sv.q.empty()) {
        sv.scheduled = true;
        uint32_t e = new_effect();
        effects_[e].kind = Effect::DramServe, effects_[e].a = key;
        schedule_effect(sv.busy_until, e);
    }
}

void Sim::cap_release_at(uint32_t tile, uint64_t at) {
    uint32_t e = new_effect();
    effects_[e].kind = Effect::CapRelease, effects_[e].tile = tile, effects_[e].b = 0;
    schedule_effect(at, e);
}

bool Sim::niu_hold(uint32_t tile, uint32_t noc, uint32_t cb, const NocTxn& x, NocPort& out, bool block) {
    // noc_niu_rd / _bytes: a read the NIU has room for is counted in flight (false); else it waits, and its command
    // buffer stays busy until niu_released lets it go (true)
    const size_t k = size_t(tile) * 2 + noc;
    if (niu_n_.size() <= k) {
        niu_n_.resize(chip.tiles.size() * 2, 0), niu_b_.resize(chip.tiles.size() * 2, 0);
        niu_held_.resize(chip.tiles.size() * 2);
    }
    const bool full = (tm.noc_niu_rd && niu_n_[k] >= tm.noc_niu_rd) ||
                      (tm.noc_niu_rd_bytes && niu_n_[k] && niu_b_[k] + x.len > tm.noc_niu_rd_bytes);
    if (!full && niu_held_[k].empty()) {
        niu_n_[k]++, niu_b_[k] += x.len;
        return false;
    }
    niu_held_[k].push_back({noc, block ? cb : 0xFFu, x});
    if (block) out.cmd_busy[cb] = ~0ull >> 2;
    return true;
}

void Sim::niu_release(uint32_t tile, uint32_t noc, uint32_t len, uint64_t at) {
    uint32_t e = new_effect();
    effects_[e].kind = Effect::CapRelease, effects_[e].tile = tile, effects_[e].a = noc, effects_[e].b = 1;
    effects_[e].c = len;
    schedule_effect(at, e);
}

void Sim::niu_released(uint32_t tile, uint32_t noc, uint32_t len) {
    // a read of the tile's NIU on this NoC has fully come back: the oldest waiting reads that now fit go, and their
    // command buffers are free (an effect on the tile from the global domain: the lookahead on, as req_inj_out's)
    const size_t k = size_t(tile) * 2 + noc;
    niu_n_[k]--, niu_b_[k] -= len;
    while (!niu_held_[k].empty()) {
        const HeldRead r = niu_held_[k].front();
        if ((tm.noc_niu_rd && niu_n_[k] >= tm.noc_niu_rd) ||
            (tm.noc_niu_rd_bytes && niu_n_[k] && niu_b_[k] + r.x.len > tm.noc_niu_rd_bytes))
            break;
        niu_held_[k].pop_front();
        niu_n_[k]++, niu_b_[k] += r.x.len;
        Tile& tt = *chip.tiles[tile];
        tt.noc[noc].reqs_outstanding[r.x.txn_id]--;  // (noc_issue counts it again)
        const bool was = cap_releasing_;
        niu_releasing_ = cap_releasing_ = true;  // (its command buffer is not written by noc_issue: freed below)
        noc_issue(tt, noc, r.cb == 0xFFu ? 0 : r.cb, r.x);
        niu_releasing_ = false, cap_releasing_ = was;
        if (r.cb != 0xFFu) {
            uint32_t f = new_effect();
            effects_[f].kind = Effect::CmdFree, effects_[f].tile = tile, effects_[f].a = noc, effects_[f].b = r.cb;
            effects_[f].c = 1;
            schedule_effect(H().now + uint64_t(tm.noc_issue) + tm.noc_hop, f);
        }
    }
}

uint64_t Sim::dram_frac_busy(uint32_t ch, uint64_t start, uint32_t len, uint32_t bpc, uint32_t min_cycles) {
    // (dram_chan_frac: the access's bytes plus the bytes carried from the channel's last access, in whole cycles, the
    // rest carried; an idle channel carries nothing)
    if (dram_frac_carry_.size() <= ch) dram_frac_carry_.resize(ch + 1, 0);
    const uint64_t num = uint64_t(len) + (start > dram_free_[ch] ? 0 : dram_frac_carry_[ch]);
    const uint64_t b = num / bpc;
    dram_frac_carry_[ch] = uint32_t(num % bpc);
    return std::max<uint64_t>({uint64_t(min_cycles), b, 1});
}

int Sim::dram_row_hit(uint32_t ch, uint64_t addr, uint64_t t) const {
    // (dram_frfcfs: the request's bank holds its row open: the bank and row as dram_serve finds them)
    if (!tm.dram_bank_n || addr == ~0ull) return 0;
    const uint32_t N = tm.dram_bank_n;
    const uint64_t row = addr >> tm.dram_row_lsb;
    uint64_t bsel = (addr >> tm.dram_bank_lsb) ^ (tm.dram_bank_xor ? row : 0);
    if (tm.dram_bank_fold) {
        const uint32_t w = uint32_t(std::countr_zero(N));
        uint64_t f = 0, v = (addr >> tm.dram_bank_lsb) & ((1ull << tm.dram_bank_fold) - 1);
        for (; v; v >>= (w ? w : 1)) f ^= v & (N - 1);
        bsel = f ^ (tm.dram_bank_xor ? row : 0);
    }
    const size_t k = size_t(ch) * N + size_t(bsel % N);
    if (k >= dram_bank_row_.size() || dram_bank_row_[k] != row) return 0;
    if (tm.dram_row_close && t >= dram_bank_free_[k] + tm.dram_row_close) return 0;
    return 1;
}

uint32_t Sim::read_min_cycles(uint32_t len) const {
    // (dram_read_min_cycles R, dram_read_min_bytes_per_cycle B: a NoC read's floor on its channel, R + len / B)
    if (!tm.dram_read_min_cycles) return 0;
    return tm.dram_read_min_cycles + (tm.dram_read_min_bytes_per_cycle ? len / tm.dram_read_min_bytes_per_cycle : 0);
}

uint64_t Sim::dram_serve(uint32_t ch, uint64_t t, uint32_t len, uint32_t min_cycles, bool write, bool dma, uint64_t addr) {
    uint64_t start = std::max(t, dram_free_[ch]);
    if (tm.dram_rw_turn && tm.dram_port_vc) {
        // (dram_port_vc: the turn is an endpoint port's: a read and another class's write at the same NoC port in a
        // row; the other accesses carry no tag and break the run)
        if (dram_last_port_.size() <= ch) dram_last_port_.resize(ch + 1, ~0u);
        const uint32_t tag = port_tag_ == ~0u ? ~0u : (port_tag_ << 1) | (write ? 1u : 0u), last = dram_last_port_[ch];
        if (tag != ~0u && last != ~0u && (last >> 1) == (tag >> 1) && last != tag && start < dram_free_[ch] + tm.dram_rw_turn)
            start = dram_free_[ch] + tm.dram_rw_turn;
        dram_last_port_[ch] = tag;
    } else if (tm.dram_rw_turn) {  // (dram_rw_turn: the bus turns round when the channel's last access was the other kind)
        if (dram_last_w_.size() <= ch) dram_last_w_.resize(ch + 1, 0);
        if (dram_last_w_[ch] != uint8_t(write ? 2 : 1)) {
            if (dram_last_w_[ch] && start < dram_free_[ch] + tm.dram_rw_turn) start = dram_free_[ch] + tm.dram_rw_turn;
            dram_last_w_[ch] = write ? 2 : 1;
        }
    }
    const uint32_t bpc = (write && tm.dram_write_bytes_per_cycle) ? tm.dram_write_bytes_per_cycle : tm.dram_bytes_per_cycle;
    uint64_t busy = std::max<uint64_t>(min_cycles, (len + bpc - 1) / bpc);
    if (tm.dram_chan_frac) [[unlikely]] busy = dram_frac_busy(ch, start, len, bpc, min_cycles);
    uint64_t lo = 0;  // (dram_pw_same: the channel no sooner than this)
    size_t pwk = ~size_t(0);  // (dram_pw_same / dram_pw_recent: the atom's slot, recorded once the start is known)
    if (write && (tm.dram_write_partial_cycles || tm.dram_pw_same) && ((len & 63) || (addr != ~0ull && (addr & 63)))) {
        bool recent = false;  // (a part of an atom)
        if ((tm.dram_pw_same || tm.dram_pw_recent) && addr != ~0ull) {
            const uint64_t atom = addr >> 6;
            pwk = size_t(ch) * PW_N + size_t((atom * 0x9E3779B97F4A7C15ull) >> 56) % PW_N;
            if (pw_tag_.size() <= pwk) pw_tag_.resize(size_t(ch + 1) * PW_N, 0), pw_start_.resize(size_t(ch + 1) * PW_N, 0);
            if (pw_tag_[pwk] == atom + 1) {
                const uint64_t s0 = pw_start_[pwk];
                if (tm.dram_pw_same) lo = s0 + tm.dram_pw_same, start = std::max(start, lo);
                recent = tm.dram_pw_recent && start < s0 + tm.dram_pw_recent;
            }
            pw_tag_[pwk] = atom + 1;
        }
        if (!recent) busy = std::max<uint64_t>(busy, tm.dram_write_partial_cycles);
    }
    if (jit_bp_ != 10000 && tm.chip_jitter_dram) {  // (chip_jitter: the program's factor on the channel's time)
        if (dram_jit_carry_.size() <= ch) dram_jit_carry_.resize(ch + 1, 0);
        const uint64_t num = busy * jit_bp_ + dram_jit_carry_[ch];
        busy = std::max<uint64_t>(1, num / 10000);
        dram_jit_carry_[ch] = uint32_t(num % 10000);
    }
    if (tm.dram_bank_n && addr != ~0ull) {  // (dram_bank_n: the request's bank and row)
        const uint32_t N = tm.dram_bank_n;
        const uint64_t row = addr >> tm.dram_row_lsb;
        uint64_t bsel = (addr >> tm.dram_bank_lsb) ^ (tm.dram_bank_xor ? row : 0);
        if (tm.dram_bank_fold) {  // (dram_bank_fold: the F bits XOR-folded into log2 N bits)
            const uint32_t w = uint32_t(std::countr_zero(N));
            uint64_t f = 0, v = (addr >> tm.dram_bank_lsb) & ((1ull << tm.dram_bank_fold) - 1);
            for (; v; v >>= (w ? w : 1)) f ^= v & (N - 1);
            bsel = f ^ (tm.dram_bank_xor ? row : 0);
        }
        const size_t k = size_t(ch) * N + size_t(bsel % N);
        if (dram_bank_free_.size() <= k) dram_bank_free_.resize(size_t(ch + 1) * N, 0), dram_bank_row_.resize(size_t(ch + 1) * N, ~0ull);
        uint64_t ready = std::max({t, lo, dram_bank_free_[k]});
        if (tm.dram_row_close || tm.dram_act_rc) [[unlikely]] {
            // (dram_row_close: an idle bank has closed its row; dram_act_rc: openings of a bank T cycles apart)
            if (dram_bank_act_.size() <= k) dram_bank_act_.resize(size_t(ch + 1) * N, 0);
            const bool closed = tm.dram_row_close && t >= dram_bank_free_[k] + tm.dram_row_close;
            const bool open = closed || dram_bank_row_[k] != row;
            if (dram_bank_row_[k] != row && !closed) ready += write && tm.dram_row_miss_w ? tm.dram_row_miss_w : tm.dram_row_miss;
            if (open) {
                if (tm.dram_act_rc && dram_bank_act_[k]) ready = std::max(ready, dram_bank_act_[k] + tm.dram_act_rc);
                dram_bank_act_[k] = ready ? ready : 1;
            }
            dram_bank_row_[k] = row;
        } else if (dram_bank_row_[k] != row) {
            ready += write && tm.dram_row_miss_w ? tm.dram_row_miss_w : tm.dram_row_miss, dram_bank_row_[k] = row;
        }
        uint64_t end;
        if (tm.dram_row_cal) {
            end = std::max(ready + busy, dram_cal(ch, ready, busy * bpc, bpc));
            start = end - busy;
            dram_free_[ch] = std::max(dram_free_[ch], end);
        } else {
            start = std::max(start, ready);
            end = start + busy;
            dram_free_[ch] = end;
        }
        const uint32_t occ = write && tm.dram_bank_occ_w ? tm.dram_bank_occ_w : tm.dram_bank_occ;
        dram_bank_free_[k] = occ ? start + (busy * occ + 99) / 100 : end;
        if (chan_bin_) [[unlikely]] chan_note(ch, t, start, busy, write ? 1 : dma ? 2 : 0);
        if (pwk != ~size_t(0)) pw_start_[pwk] = start;
        return end;
    }
    if (pwk != ~size_t(0)) pw_start_[pwk] = start;
    dram_free_[ch] = start + busy;
    if (chan_bin_) [[unlikely]] chan_note(ch, t, start, busy, write ? 1 : dma ? 2 : 0);
    return start + busy;
}

uint64_t Sim::dram_cal(uint32_t ch, uint64_t from, uint64_t bytes, uint64_t R) {
    // (dram_row_cal: a channel's bus as 16-cycle slots of 16 R bytes, the bytes into the room left from `from` on; the
    // end where the last byte goes; as l1_cal)
    const uint64_t cap = 16 * R;
    if (dram_slot_id_.size() < size_t(ch + 1) * DRAM_SLOTS) {
        dram_slot_id_.resize(size_t(ch + 1) * DRAM_SLOTS, ~0ull);
        dram_slot_used_.resize(size_t(ch + 1) * DRAM_SLOTS, 0);
    }
    uint64_t left = bytes, b = from / 16, end = from;
    for (bool first = true; left; ++b, first = false) {
        const size_t k = size_t(ch) * DRAM_SLOTS + size_t(b % DRAM_SLOTS);
        if (dram_slot_id_[k] != b) dram_slot_id_[k] = b, dram_slot_used_[k] = 0;
        const uint64_t used = dram_slot_used_[k];
        const uint64_t span = first ? (b + 1) * 16 - from : 16;
        const uint64_t room = std::min(span * R, cap > used ? cap - used : 0);
        const uint64_t take = std::min(left, room);
        if (!take) continue;
        dram_slot_used_[k] = uint32_t(used + take);
        left -= take;
        end = std::max(b * 16 + (used + take + R - 1) / R, (first ? from : b * 16) + (take + R - 1) / R);
    }
    return end;
}

void Sim::chan_note(uint32_t ch, uint64_t asked, uint64_t start, uint64_t busy, uint32_t kind) {
    if (chan_hist_.size() <= ch) chan_hist_.resize(ch + 1);
    auto& h = chan_hist_[ch];
    const size_t at = size_t(start / chan_bin_) * 9 + kind * 3;
    if (h.size() < at + 3) h.resize((at / 9 + 1) * 9, 0);
    h[at] += busy;
    h[at + 1] += start - std::min(start, asked);
    h[at + 2] += 1;
}

const std::vector<uint64_t>& Sim::chan_stats(uint32_t ch) const {
    static const std::vector<uint64_t> none;
    return ch < chan_hist_.size() ? chan_hist_[ch] : none;
}

void Sim::dma_piece(uint32_t e, bool turn) {
    // the engine has reached the next piece of DMA read e (dram_dma_piece / dram_dma_turns): it takes the channel now,
    // or (dram_dma_turns, the channel's backlog over dram_chan_queue, not its turn yet) waits in the channel's queue
    // with the endpoints (chan_tick gives it its turn: turn = true)
    Effect& ef = effects_[e];
    Tile& dt = *chip.tiles[ef.tile];
    const uint32_t ch = dt.dram_chan;
    const uint64_t now = std::max(H().cur_time, H().now);
    if (tm.dram_dma_turns && tm.dram_chan_queue && !turn && dma_must_wait(ch, now)) {
        chan_wait_[ch].push_back(0x80000000u | e);
        if (!chan_sched_[ch]) {
            chan_sched_[ch] = 1;
            uint32_t e2 = new_effect();
            effects_[e2].kind = Effect::ReqTick, effects_[e2].a = 0, effects_[e2].b = ch, effects_[e2].c = 2;
            schedule_effect(std::max(H().now + 1, dram_free_[ch] - std::min<uint64_t>(dram_free_[ch], chq(ch))), e2);
        }
        return;
    }
    Effect& f = effects_[e];  // (new_effect may have moved effects_)
    uint32_t unit = tm.dram_dma_turns ? tm.dram_dma_turns : tm.dram_dma_piece;
    if (tm.dram_dma_turns == 1)  // (the endpoint's last read's port time in channel bytes; 2 KB before any read)
        unit = chan_last_sp_[ch] ? std::max<uint32_t>(tm.dram_dma_turn_min ? tm.dram_dma_turn_min : 64, chan_last_sp_[ch] * tm.dram_bytes_per_cycle) : 2048;
    else if (tm.dram_dma_turns == 2)  // (the endpoint's last read's bytes, scaled)
        unit = chan_last_sp_[ch] ? std::max<uint32_t>(tm.dram_dma_turn_min ? tm.dram_dma_turn_min : 64, uint32_t(uint64_t(chan_last_sp_[ch]) * tm.dram_dma_turn_pct / 100)) : 2048;
    const uint32_t len = f.x.len, off = f.b, piece = std::min<uint32_t>(unit, len - off);
    f.t2 = std::max(f.t2, dram_serve(ch, now, piece, 0, false, true));
    const uint64_t eng = tm.dram_dma_bytes_per_cycle
                             ? f.t3 + (uint64_t(off + piece) + tm.dram_dma_bytes_per_cycle - 1) / tm.dram_dma_bytes_per_cycle
                             : now;
    if (off + piece < len) {
        f.b = off + piece;
        schedule_effect(std::max(eng, now), e);  // (the same effect, its next piece)
        return;
    }
    f.kind = Effect::DmaDone;  // (the last piece: it lands once the engine and the channel are done)
    const uint32_t tile = f.tile;
    if (tm.dram_dma_queue && dma_live_[ch] && --dma_live_[ch] == 0 && !chan_wait_[ch].empty()) {
        // (the channel's queue back to dram_chan_queue: the waiting ones may go sooner than the turn scheduled)
        uint32_t e3 = new_effect();
        effects_[e3].kind = Effect::ReqTick, effects_[e3].a = 0, effects_[e3].b = ch, effects_[e3].c = 2;
        schedule_effect(H().now + 1, e3);
    }
    schedule_effect(std::max(eng, f.t2) + (tm.dram_dma_latency ? tm.dram_dma_latency : tm.dram_latency), e);
    if (tm.dram_dma_turns) {  // (the engine goes on to the next read issued behind this one)
        if (dma_next_[tile].empty()) {
            dma_active_[tile] = 0;
        } else {
            const uint32_t e2 = dma_next_[tile].front();
            dma_next_[tile].pop_front();
            const uint64_t at = std::max<uint64_t>(std::max(eng, now), effects_[e2].t3);
            effects_[e2].t3 = at;
            schedule_effect(at, e2);
        }
    }
}

void Sim::dma_read(Tile& t, uint32_t s, uint64_t src, uint32_t dst, uint32_t len) {
    // taken after the engine's earlier reads; its bytes leave the engine at its rate while the channel serves them in
    // turn with the NoC's reads; they land once both are done, after the latency
    turn_assert(t.id, "a DRAM tile starts a DMA read");
    drisc_dma_note(t.id, 0, H().cur_time, src, len);
    const uint32_t escope_was = H().escope;
    H().escope = 0;  // (a global step, as a NoC issue)
    const uint64_t start = std::max(H().cur_time + tm.dram_dma_issue, dma_free_[t.id]);
    if ((tm.dram_dma_turns && tm.dram_chan_queue && (tm.dram_dma_turns <= 2 || len > tm.dram_dma_turns)) ||
        (!tm.dram_dma_turns && tm.dram_dma_piece && tm.dram_dma_bytes_per_cycle && len > tm.dram_dma_piece)) {
        // (dram_dma_piece: the pieces take the channel as the engine reaches them, DmaPiece; the engine is busy until
        // its last byte has left it)
        dma_free_[t.id] = tm.dram_dma_bytes_per_cycle
                              ? start + (uint64_t(len) + tm.dram_dma_bytes_per_cycle - 1) / tm.dram_dma_bytes_per_cycle
                              : start;
        if (tm.dram_dma_queue) dma_live_[t.dram_chan]++;  // (under way from its issue)
        uint32_t e = new_effect();
        Effect& ef = effects_[e];
        ef.kind = Effect::DmaPiece;
        ef.tile = t.id;
        ef.a = s;
        ef.b = 0;
        ef.t2 = 0;
        ef.t3 = start;
        ef.x = NocTxn{};
        ef.x.far_addr = src;
        ef.x.local_addr = dst;
        ef.x.len = len;
        if (tm.dram_dma_turns && dma_active_[t.id]) {
            dma_next_[t.id].push_back(e);  // (behind the read the engine is moving: started at its last piece)
        } else {
            if (tm.dram_dma_turns) dma_active_[t.id] = 1;
            schedule_effect(start, e);
        }
        H().escope = escope_was;
        return;
    }
    const uint64_t eng = tm.dram_dma_bytes_per_cycle
                             ? start + (uint64_t(len) + tm.dram_dma_bytes_per_cycle - 1) / tm.dram_dma_bytes_per_cycle
                             : start;
    const uint64_t chan = dram_serve(t.dram_chan, start, len, 0, false, true);
    dma_free_[t.id] = std::max(eng, tm.dram_dma_bytes_per_cycle ? eng : chan);
    const uint64_t done = std::max(eng, chan) + (tm.dram_dma_latency ? tm.dram_dma_latency : tm.dram_latency);
    uint32_t e = new_effect();
    Effect& ef = effects_[e];
    ef.kind = Effect::DmaDone;
    ef.tile = t.id;
    ef.a = s;
    ef.x = NocTxn{};
    ef.x.far_addr = src;
    ef.x.local_addr = dst;
    ef.x.len = len;
    schedule_effect(done, e);
    H().escope = escope_was;
}

bool Sim::cmd_buf_busy(uint32_t tile, uint32_t noc, uint32_t cb) const {
    return ports_[tile * chip.spec.nocs + noc].cmd_busy[cb] > cnow_get();
}

void Sim::noc_issue(Tile& t, uint32_t noc, uint32_t cb, const NocTxn& x) {
    turn_assert(t.id, "a tile issues a NoC command");
    const uint32_t scope_was = H().escope;
    H().escope = 0;  // (a NoC issue is a global step: its effects count in the global scope)
    noc_issue_(t, noc, cb, x);
    H().escope = scope_was;
}

void Sim::noc_issue_(Tile& t, uint32_t noc, uint32_t cb, const NocTxn& x) {
    const uint32_t prev_tx = H().cur_tx;  // (trace_tx: the effects made here belong to this transaction)
    if (trace_tx) [[unlikely]] H().cur_tx = trace ? uint32_t(noc_trace_n_) : ~0u;
    uint64_t t0 = H().cur_time + tm.noc_issue;
    // (noc_issue_hold: the command buffer is free that much of noc_issue before the packet goes; lat the rest)
    const uint64_t lat = tm.noc_issue_hold && tm.noc_issue_hold < tm.noc_issue ? tm.noc_issue - tm.noc_issue_hold : 0;
    NocPort& out = ports_[t.id * chip.spec.nocs + noc];
    uint32_t me = t.phys_coord();
    uint64_t ser = niu_ser(t, x.len);
    ST().noc_txns++;
    // (noc_port_l1_bytes: the bytes through the port's L1 side from `from` on; -> when they are through)
    // (a multicast's path setup, `hold` cycles, holds the L1 side too: the device's unlinked multicasts with reads)
    auto l1_side = [&](uint64_t from, uint64_t hold = 0) -> uint64_t {
        if (!tm.noc_port_l1_bytes) return 0;
        return l1_book(out, from, hold + (x.len + tm.noc_port_l1_bytes - 1) / tm.noc_port_l1_bytes);
    };
    auto port_of = [&](uint32_t coord) -> NocPort* {
        Tile* ft = chip.tile_at(coord);
        return ft ? &ports_[ft->id * chip.spec.nocs + noc] : nullptr;
    };
    // (noc_xnoc_pct: the extra cycles a transfer of `c` cycles pays at port p's core at time t when the core's other NoC
    // port has had responses landing within noc_xnoc_window)
    auto xnoc = [&](NocPort* p, uint64_t t, uint64_t c) -> uint64_t {
        if (!tm.noc_xnoc_pct || chip.spec.nocs < 2 || !p) return 0;
        const size_t i = size_t(p - ports_.data()), o = (i - i % chip.spec.nocs) + (i % chip.spec.nocs == 0 ? 1 : 0);
        if (ports_[o].resp_end + tm.noc_xnoc_window < t) return 0;
        return c * (100 - std::min<uint32_t>(tm.noc_xnoc_pct, 100)) / std::max<uint32_t>(tm.noc_xnoc_pct, 1);
    };
    uint32_t diag_resps = 0;  // (the diagnostics: write acks and read responses this issue schedules)
    auto counter = [&](uint64_t at, uint32_t which, int32_t delta, uint32_t txn) {
        if (which <= 1 && delta == 1) diag_resps++;
        uint32_t e = new_effect();
        Effect& ef = effects_[e];
        ef.kind = Effect::NocCounter;
        ef.tile = t.id;
        ef.a = noc;
        ef.b = which;
        ef.c = uint32_t(delta) & 0xFFFF;
        ef.c |= txn << 16;
        schedule_effect(at, e);
    };
    std::shared_ptr<const std::vector<uint8_t>> mc_pay;  // (a multicast's bytes, read once for its destinations)
    auto fill_data = [&](uint32_t e, const NocTxn& xx, uint32_t far) {
        Effect& ef = effects_[e];
        ef.kind = Effect::NocData;
        ef.tile = t.id;
        ef.x = xx;
        ef.a = far;
        // a write carries the source bytes as they are at issue
        ef.pay.reset();
        ef.zeros = false;
        // a write carries data when its destination keeps it: L1 outside the destination's payload ranges (a
        // multicast's destinations run the same program, so the issuing tile's ranges stand for theirs); DRAM is
        // not kept. Where the source is does not matter (a kernel may stage a semaphore value in a CB).
        bool to_dram = xx.kind == NocTxn::Write && chip.coord_kind_q(far).first == 'D' &&
                       !(chip.n_drisc && xx.far_addr >= chip.spec.drisc_l1_noc_offset);
        Tile* dt = xx.kind == NocTxn::Write ? chip.tile_at(far) : &t;
        bool keep = chip.keep_payload || (!to_dram && !(dt && payload(dt->id, xx.far_addr, xx.len)));
        if ((xx.kind == NocTxn::Write || xx.kind == NocTxn::Multicast) && keep) {
            if (xx.kind == NocTxn::Multicast && mc_pay) {
                ef.pay = mc_pay;
            } else if (t.l1.is_zero(xx.local_addr, xx.len)) {
                ef.zeros = true;  // (most bytes moved: nothing computes their values)
            } else {
                auto buf = std::make_shared<std::vector<uint8_t>>(xx.len);
                t.l1.read(xx.local_addr, buf->data(), xx.len);
                ef.pay = buf;
                if (xx.kind == NocTxn::Multicast) mc_pay = ef.pay;
            }
        }
    };
    auto data_at = [&](uint64_t at, const NocTxn& xx, uint32_t far) {
        const uint32_t e = new_effect();
        fill_data(e, xx, far);
        schedule_effect(at, e);
    };
    enum { C_WR_ACK, C_RD_RESP, C_AT_RESP, C_POSTED_AT, C_NP_SENT, C_P_SENT, C_OUTSTANDING, C_OUTGOING };
    // Per transaction id: requests awaiting a response (reads, non-posted writes; +1 now, -1 at the response) and
    // writes not yet sent (+1 now, -1 when the last flit leaves). ttsim keeps both at 0 (everything is instant).
    NocRegs& regs = t.noc[noc];
    auto outstanding_until = [&](uint64_t at) {
        regs.reqs_outstanding[x.txn_id]++;
        counter(at, C_OUTSTANDING, uint32_t(-1), x.txn_id);
    };
    auto outgoing_until = [&](uint64_t at) {
        regs.write_reqs_outgoing[x.txn_id]++;
        counter(at, C_OUTGOING, uint32_t(-1), x.txn_id);
    };
    uint64_t done = 0;
    bool held = false;  // noc_rd_cap_*: a DRAM read held back (logged when it goes)
    switch (x.kind) {
        case NocTxn::Write: case NocTxn::InlineWrite: {
            out.mc_link = 0;  // (noc_mc_linked: a unicast between them ends the held path)
            uint64_t start = std::max(t0, out.out_free);
            uint64_t sent = std::max(start + ser + (tm.noc_xnoc_mode & 1 ? xnoc(&out, start, ser) : 0), l1_side(start));
            out.out_free = sent;
            // (noc_write_cmd_early: the command buffer takes the next command once this one's header has gone; its
            // data still leaves the port in turn, out_free)
            out.cmd_busy[cb] = (tm.noc_write_cmd_early ? start + tm.noc_header : sent) - lat;
            uint32_t h = hops(noc, me, x.far_coord);
            uint64_t arrive = sent + uint64_t(h) * tm.noc_hop;
            auto [kind, id] = chip.coord_kind_q(x.far_coord);
            if (kind == 'D' && chip.n_drisc && x.far_addr >= chip.spec.drisc_l1_noc_offset) kind = 'd';  // (its L1)
            // (dram_write_reqnet 2: a DRAM write's data follows its request's turn at the endpoint, wq_complete; its
            // links not booked at issue)
            const bool wr_follow = kind == 'D' && tm.dram_write_reqnet == 2 && tm.noc_req_net && tm.dram_port_bytes_per_cycle;
            // (dram_write_net / l1_write_net: the write crosses the flit-level network instead)
            // (l1_write_net 3: also a write to an Ethernet core's L1, the fabric routers' channel buffers: every write
            // packet then shares the routers and links with the read requests of its NoC, whatever it writes)
            const bool on_net = (kind == 'D' && tm.dram_write_net) || (kind == 'T' && tm.l1_write_net) ||
                                (kind == 'E' && tm.l1_write_net >= 3);
            if (tm.noc_link_bytes_per_cycle && !wr_follow && !on_net) {
                arrive = std::max(arrive, route_links(noc, me, x.far_coord, start, x.len));
                sent = write_tail_sent(out, sent, x.len);  // (noc_link_wbp: the tail held at the sender)
            }
            const uint32_t ekey = (noc << 12) | (x.far_coord & 0xFFF);
            if (on_net) {
                // (dram_write_net / l1_write_net: its packet into the flit-level network at this core's NIU from
                // `start` on; the sent counters when its tail is in its router (l1net_wsent), the channel (a DRAM
                // write), data and ack when its tail is at the endpoint (l1net_wland; an L1 write: channel ~0u))
                const uint32_t de = new_effect();
                fill_data(de, x, x.far_coord);
                if (tm.dram_write_net_cmdq) {
                    if (wq_pending_.size() < chip.tiles.size()) wq_pending_.assign(chip.tiles.size(), 0);
                    // (beyond Q writes not yet in: the command buffer stays busy until one goes in, l1net_whead)
                    if (wq_pending_[t.id] >= tm.dram_write_net_cmdq) out.cmd_busy[cb] = ~0ull >> 2;
                    wq_pending_[t.id]++;
                }
                const bool wse = write_sent_early(out, x.len);
                l1net_wissue(t.id, noc, me, x, start, de, kind == 'D' ? id : ~0u, cb, tm.dram_write_net_cmdq != 0, wse,
                             tm.noc_write_sent_hold ? ++out.ws_seq : 0);
                if (wse) {  // (the sent counters at the writer, write_sent_at; l1net_wsent leaves them)
                    const uint64_t sc = write_sent_at(out, start, ser, x.len);
                    counter(sc, x.posted ? C_P_SENT : C_NP_SENT, 1, x.txn_id);
                    outgoing_until(sc);
                } else {
                    regs.write_reqs_outgoing[x.txn_id]++;  // (-1 with the tail in, l1net_wsent)
                }
                if (!x.posted) regs.reqs_outstanding[x.txn_id]++;  // (-1 at the ack, l1net_wland)
                done = start + tm.noc_header;
                break;
            }
            if (kind == 'D' && tm.dram_write_reqnet && tm.noc_req_net && tm.dram_port_bytes_per_cycle) {
                // (dram_write_reqnet: its request into the request network at this core's router, as a read's; the
                // endpoint writes and acks it in its turn, req_endpoint -> wq_complete)
                const int gx = int(chip.spec.grid_x);
                ReqNet& net = rnet_[noc];
                if (net.q.empty()) req_net_init(noc);
                const uint32_t de = new_effect();
                fill_data(de, x, x.far_coord);  // (the bytes as they are at issue; scheduled when written)
                uint32_t fid;
                if (!rflits_free_.empty()) fid = rflits_free_.back(), rflits_free_.pop_back();
                else fid = uint32_t(rflits_.size()), rflits_.emplace_back();
                rflits_[fid] = {t.id, noc, h, id, x.far_coord, x, H().cur_tx};
                rwrite_[fid] = {t.id, noc, h, de, arrive, x, id};
                const uint32_t r = (me >> 6) * gx + (me & 63);
                req_route(noc, r, 0, 0, rflits_[fid]);
                req_push(net, uint32_t(r * 6 + 0), fid);
                net.occ_inc(r);
                net.mark(r);
                net.dirty = true;
                net.flits++;
                if (!net.ticking) {
                    net.ticking = true;
                    uint32_t e = new_effect();
                    effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 0;
                    schedule_effect(start + tm.noc_header, e);
                }
                const uint64_t sc = write_sent_at(out, sent, ser, x.len);
                counter(sc, x.posted ? C_P_SENT : C_NP_SENT, 1, x.txn_id);
                outgoing_until(sc);
                if (!x.posted) regs.reqs_outstanding[x.txn_id]++;
                break;
            }
            bool buffered = false;  // (dram_wq_reads_first 3: taken into the endpoint's buffer, written later)
            if (kind == 'D' && tm.dram_wq_reads_first == 3 && wqk_[ekey].empty()) {
                if (rend_q_[ekey].empty() && wbuf_[ekey].empty()) {  // (no read queued: written now, acked as taken)
                    dram_serve(id, tm.dram_write_issue ? std::min<uint64_t>(arrive - ser, std::max<uint64_t>(H().cur_time, H().now)) : arrive - ser, x.len,
                               tm.dram_write_min_cycles, true, false, x.far_addr);
                    buffered = true;
                } else if (wbuf_[ekey].size() < tm.dram_wq_entries) {
                    wbuf_[ekey].push_back({id, x.len});
                    buffered = true;
                }
            }
            if (kind == 'D' && tm.dram_wq_reads_first && !buffered &&
                (tm.dram_wq_reads_first >= 2 ? !rend_q_[ekey].empty() || !wqk_[ekey].empty() || !wbuf_[ekey].empty()
                                             : !chan_wait_[id].empty() || !wq_[id].empty())) {
                // (dram_wq_reads_first: reads wait for this channel / endpoint: the write waits for them, wq_drain or
                // req_endpoint completes it)
                const uint32_t de = new_effect();
                fill_data(de, x, x.far_coord);  // (the bytes as they are at issue; scheduled when served)
                if (tm.dram_wq_reads_first >= 2) wqk_[ekey].push_back({t.id, noc, h, de, arrive, x, id});
                else wq_[id].push_back({t.id, noc, h, de, arrive, x, id});
                const uint64_t sc = write_sent_at(out, sent, ser, x.len);
                counter(sc, x.posted ? C_P_SENT : C_NP_SENT, 1, x.txn_id);
                outgoing_until(sc);
                if (!x.posted) regs.reqs_outstanding[x.txn_id]++;
                break;
            }
            if (kind == 'D' && buffered) {
                done = arrive;  // (acked as taken; the channel is booked when the buffer is written)
            } else if (kind == 'D') {
                done = dram_serve(id, tm.dram_write_issue ? std::min<uint64_t>(arrive - ser, std::max<uint64_t>(H().cur_time, H().now)) : arrive - ser, x.len,
                                  tm.dram_write_min_cycles, true, false, x.far_addr);
                done = std::max(done, arrive);
            } else if (NocPort* in = port_of(x.far_coord)) {
                // (the destination's NIU takes the data at its own rate: rser >= ser at an Ethernet tile, niu_ser_dst)
                const uint64_t rser = niu_ser_dst(x.far_coord, x.len, ser);
                uint64_t s2 = std::max(arrive - ser, in->in_free);
                // (noc_xnoc_pct: the other NoC's responses there; noc_in_vc: this NoC's responses' share of the intake)
                const uint64_t xs = (tm.noc_xnoc_mode & 1 ? xnoc(in, s2, rser) : 0) + in_share(*in, s2, rser, false);
                in->in_free = s2 + rser + xs;
                done = s2 + rser + xs;
                if (tm.noc_port_l1_in && tm.noc_port_l1_bytes) {  // (the destination's L1 side, shared with its reads' data)
                    done = std::max(done, l1_book(*in, s2, (x.len + tm.noc_port_l1_bytes - 1) / tm.noc_port_l1_bytes, x.len, true));
                }
                if (tm.noc_backpressure & 2)  // (2: the sender's port held until the destination has taken the data)
                    out.out_free = std::max(out.out_free, done - uint64_t(h) * tm.noc_hop);
            } else {
                done = arrive;
            }
            data_at(done, x, x.far_coord);
            {
                const uint64_t sc = write_sent_at(out, sent, ser, x.len);
                counter(sc, x.posted ? C_P_SENT : C_NP_SENT, 1, x.txn_id);
                outgoing_until(sc);
            }
            if (!x.posted) {
                uint64_t ack = done + uint64_t(tm.noc_return_wrap ? hops(noc, x.far_coord, me) : h) * tm.noc_hop;
                if (tm.noc_link_bytes_per_cycle && tm.noc_ack_bytes)
                    ack = std::max(ack, tm.noc_ack_mode ? route_ack(noc, x.far_coord, me, done, tm.noc_ack_bytes)
                                                        : route_links(noc, x.far_coord, me, done, tm.noc_ack_bytes, true));
                counter(ack, C_WR_ACK, 1, x.txn_id);
                outstanding_until(ack);
            }
            break;
        }
        case NocTxn::Multicast: {
            const NocRegs& r = t.noc[noc];
            // (one core's multicasts, measured on the device: on NoC 0 a multicast's rate falls with its
            // destinations, noc_mc_dest_pct each, its data landing noc_mc_dest_cycles each later (a latency: a large
            // multicast's commands overlap it); on NoC 1 it does not go with the count but with the rectangle's shape:
            // one grid column holding the sender (2 or 8 cores alike) noc_mc_n1_col_pct slower, landing
            // noc_mc_n1_col_cycles later, one without it noc_mc_n1_colout_pct / _cycles; wider (a row, 4 x 8, 8 x 8
            // alike) noc_mc_n1_rect_pct / _cycles. 0: the link's rate whatever the rectangle)
            uint64_t mser = ser, extra = 0, fixc = 0;  // (fixc: the path's fixed cycles in mser)
            const uint64_t key = 1 + (uint64_t(x.mc_x0) | uint64_t(x.mc_y0) << 8 | uint64_t(x.mc_x1) << 16 |
                                      uint64_t(x.mc_y1) << 24);
            const bool held_path = tm.noc_mc_linked && out.mc_link == key;  // (the previous one linked, same tree)
            if (tm.noc_mc_linked) out.mc_link = x.linked ? key : 0;
            if (noc == 0 && (tm.noc_mc_dest_pct || tm.noc_mc_dest_cycles || tm.noc_mc_dest_fixed)) {
                uint32_t nd = 0;
                for (uint32_t y = x.mc_y0; y <= x.mc_y1; y++)
                    for (uint32_t xx = x.mc_x0; xx <= x.mc_x1; xx++)
                        if (!((r.router_cfg[1] >> xx) & 1 || (r.router_cfg[3] >> y) & 1) &&
                            ((xx | (y << 6)) != me || x.mc_include_src))
                            nd++;
                fixc = held_path ? uint64_t(tm.noc_mc_linked_fixed) : uint64_t(tm.noc_mc_dest_fixed) * nd;
                mser = mser * (100 + uint64_t(tm.noc_mc_dest_pct) * nd) / 100 + fixc;
                extra = uint64_t(tm.noc_mc_dest_cycles) * nd;
            } else if (noc == 1) {
                const uint32_t mx = me & 63, my = me >> 6;
                const bool col = x.mc_x0 == x.mc_x1, in = mx == x.mc_x0 && my >= x.mc_y0 && my <= x.mc_y1;
                const bool rowin = tm.noc_mc_n1_rowin && !col && x.mc_y0 == x.mc_y1 && my == x.mc_y0;
                const uint32_t pct = rowin ? tm.noc_mc_n1_rowin_pct : !col ? tm.noc_mc_n1_rect_pct : in ? tm.noc_mc_n1_col_pct : tm.noc_mc_n1_colout_pct;
                const uint32_t fixed = rowin ? tm.noc_mc_n1_rowin_fixed : !col ? tm.noc_mc_n1_rect_fixed : in ? tm.noc_mc_n1_col_fixed : tm.noc_mc_n1_colout_fixed;
                fixc = held_path ? tm.noc_mc_linked_fixed : fixed;
                mser = mser * (100 + pct) / 100 + fixc;
                extra = rowin ? tm.noc_mc_n1_rowin_cycles : !col ? tm.noc_mc_n1_rect_cycles : in ? tm.noc_mc_n1_col_cycles : tm.noc_mc_n1_colout_cycles;
            }
            if (tm.noc_mc_hop_fixed) {  // (the fixed time by the hops to the farthest destination, either NoC)
                uint32_t hmax = 0;
                for (uint32_t y = x.mc_y0; y <= x.mc_y1; y++)
                    for (uint32_t xx = x.mc_x0; xx <= x.mc_x1; xx++)
                        if (!((r.router_cfg[1] >> xx) & 1 || (r.router_cfg[3] >> y) & 1) &&
                            ((xx | (y << 6)) != me || x.mc_include_src))
                            hmax = std::max(hmax, hops(noc, me, xx | (y << 6)));
                mser -= fixc;
                fixc = held_path ? uint64_t(tm.noc_mc_linked_fixed)
                                 : tm.noc_mc_hop_base + (uint64_t(tm.noc_mc_hop_fixed) * hmax + 8) / 16;
                mser += fixc;
            }
            uint64_t start = std::max(t0, out.out_free);
            uint64_t sent = std::max(start + mser + xnoc(&out, start, mser - fixc), l1_side(start, fixc));
            out.out_free = sent;
            out.cmd_busy[cb] = (tm.noc_write_cmd_early ? start + tm.noc_header : sent) - lat;
            uint64_t last = sent;
            for (uint32_t y = x.mc_y0; y <= x.mc_y1; y++)
                for (uint32_t xx = x.mc_x0; xx <= x.mc_x1; xx++) {
                    if ((r.router_cfg[1] >> xx) & 1 || (r.router_cfg[3] >> y) & 1) continue;
                    uint32_t c = xx | (y << 6);
                    ORRERY_CHECK(chip.coord_kind(c).first == 'T', "multicast to a non-Tensix tile");
                    if (c == me && !x.mc_include_src) continue;
                    uint32_t h = hops(noc, me, c);
                    uint64_t arrive = sent + uint64_t(h) * tm.noc_hop + extra;  // (extra: a latency, not a hold)
                    NocPort* in = port_of(c);
                    uint64_t s2 = std::max(arrive - mser, in->in_free);
                    // (noc_xnoc_pct: the other NoC's responses there; noc_in_vc: this NoC's responses' share)
                    const uint64_t xs = xnoc(in, s2, mser - fixc) + in_share(*in, s2, mser, false);
                    in->in_free = s2 + mser + xs;
                    uint64_t d = s2 + mser + xs;
                    if (tm.noc_port_l1_in && tm.noc_port_l1_bytes) {  // (each destination's L1 side, as a write's)
                        d = std::max(d, l1_book(*in, s2, (x.len + tm.noc_port_l1_bytes - 1) / tm.noc_port_l1_bytes, x.len, true));
                    }
                    if (tm.noc_backpressure)  // (the tree held until its slowest destination has taken the data)
                        out.out_free = std::max(out.out_free, d - uint64_t(h) * tm.noc_hop - extra);
                    data_at(d, x, c);
                    if (!x.posted) {
                        const uint64_t ack = d + uint64_t(tm.noc_return_wrap ? hops(noc, c, me) : h) * tm.noc_hop;
                        counter(ack, C_WR_ACK, 1, x.txn_id);
                        counter(ack, C_OUTSTANDING, uint32_t(-1), x.txn_id);
                    }
                    last = std::max(last, d);
                }
            done = last;
            if (diag_mc_mode_) [[unlikely]] diag_mc(t, noc, x, H().cur_time, done);
            if (diag_mcdr_on_) [[unlikely]] diag_mcdr_mc(t, noc, start, sent);
            outgoing_until(sent);
            if (!x.posted) {
                regs.reqs_outstanding[x.txn_id]++;  // +1 for the request, -1 per destination's response (as ttsim)
                counter(sent, C_NP_SENT, 1, x.txn_id);
            } else {
                counter(sent, C_P_SENT, 1, x.txn_id);
            }
            break;
        }
        case NocTxn::Read: {
            const bool to_dl1 = chip.n_drisc && x.far_addr >= chip.spec.drisc_l1_noc_offset;  // (a DRISC's L1)
            if (tm.dram_write_net_rdhold && !wq_releasing && chip.coord_kind_q(x.far_coord).first == 'D' && !to_dl1 &&
                wq_nic_.size() > size_t(t.id) * 2 + noc && wq_nic_[size_t(t.id) * 2 + noc]) {
                // (dram_write_net_rdhold: this NoC's NIU still puts DRAM writes in: the request waits for the next tail)
                regs.reqs_outstanding[x.txn_id]++;
                wq_rdheld_[size_t(t.id) * 2 + noc].push_back({cb, x});
                out.cmd_busy[cb] = t0 + tm.noc_header - lat;
                // (noc_req_inject: a read held behind the writes is a read of the NIU not yet in its router, as one
                // waiting at the local port: beyond Q the next read's command buffer stays busy)
                if (tm.noc_req_inject) [[unlikely]] req_inj_in(t.id, noc, out, cb);
                done = t0 + tm.noc_header;
                held = true;
                break;
            }
            if (niu_on() && !niu_releasing_) [[unlikely]] {
                // (noc_niu_rd: no room in the NIU: the read waits, its command buffer busy, niu_released)
                if (niu_hold(t.id, noc, cb, x, out, !cap_releasing_ && !wq_releasing)) {
                    regs.reqs_outstanding[x.txn_id]++;
                    done = t0 + tm.noc_header;
                    held = true;
                    break;
                }
            }
            const uint32_t cap = chip.coord_kind_q(x.far_coord).first == 'D' && !to_dl1 ? rd_cap(me) : 0;
            if (cap) {
                if (cap_inflight_.empty()) cap_inflight_.assign(chip.tiles.size(), 0), cap_held_.resize(chip.tiles.size());
                if (cap_inflight_[t.id] >= cap) {
                    // held in the NIU: outstanding for its transaction id (undone when it goes), the command taken
                    regs.reqs_outstanding[x.txn_id]++;
                    cap_held_[t.id].push_back({noc, cb, x});
                    out.cmd_busy[cb] = t0 + tm.noc_header - lat;
                    done = t0 + tm.noc_header;
                    held = true;
                    break;
                }
                cap_inflight_[t.id]++;
            }
            uint64_t& rfree = tm.noc_read_bypass ? out.rd_free : out.out_free;
            uint64_t start = std::max(t0, rfree);
            rfree = start + tm.noc_header;
            if (!cap_releasing_ && !wq_releasing) out.cmd_busy[cb] = start + tm.noc_header - lat;
            uint32_t h = hops(noc, me, x.far_coord);
            uint64_t at_far = start + tm.noc_header + uint64_t(h) * tm.noc_hop;
            auto [kind, id] = chip.coord_kind_q(x.far_coord);
            if (kind == 'D' && to_dl1) kind = 'd';
            uint64_t ready;
            uint64_t head_out = 0;  // noc_l1_read_cut_through: when the response's head leaves the far end
            if (tm.noc_req_l1 && tm.noc_l1_net && tm.noc_req_net && kind == 'T' && port_of(x.far_coord)) [[unlikely]] {
                // (noc_req_l1: the request through the DRAM reads' request network to the far router, req_l1_land)
                req_l1_issue(t, out, noc, cb, me, x, h, start + tm.noc_header);
                regs.reqs_outstanding[x.txn_id]++;  // (its response's -1 comes from l1net_land)
                done = start + tm.noc_header;
                break;
            }
            if (tm.noc_l1_net && kind == 'T' && port_of(x.far_coord)) {
                // (noc_l1_net: the request into the L1 reads' network at this core's NIU; its response lands by l1net_land)
                l1net_issue(t.id, noc, me, x, start + tm.noc_header);
                regs.reqs_outstanding[x.txn_id]++;  // (its response's -1 comes from l1net_land)
                done = start + tm.noc_header;
                break;
            }
            if (kind == 'D' && tm.dram_port_bytes_per_cycle && tm.noc_req_net) {
                // into the request network at this core's router (its local port, VC 0); served by req_endpoint
                const int gx = int(chip.spec.grid_x);
                ReqNet& net = rnet_[noc];
                if (net.q.empty()) req_net_init(noc);
                uint32_t fid;
                if (!rflits_free_.empty()) fid = rflits_free_.back(), rflits_free_.pop_back();
                else fid = uint32_t(rflits_.size()), rflits_.emplace_back();
                rflits_[fid] = {t.id, noc, h, id, x.far_coord, x, H().cur_tx};
                const uint32_t r = (me >> 6) * gx + (me & 63);
                req_route(noc, r, 0, 0, rflits_[fid]);
                req_push(net, uint32_t(r * 6 + 0), fid);
                net.occ_inc(r);
                net.mark(r);
                net.dirty = true;
                net.flits++;
                if (tm.noc_req_inject) [[unlikely]] req_inj_in(t.id, noc, out, cb);
                regs.reqs_outstanding[x.txn_id]++;  // (its response's -1 comes from read_response)
                if (diag_mcdr_on_) [[unlikely]] diag_mcdr_read(t, noc, start, 0);
                if (!net.ticking) {
                    net.ticking = true;
                    uint32_t e = new_effect();
                    effects_[e].kind = Effect::ReqTick, effects_[e].a = noc, effects_[e].b = 0, effects_[e].c = 0;
                    schedule_effect(start + tm.noc_header, e);
                }
                done = start + tm.noc_header;
                break;
            }
            if (kind == 'D' && tm.dram_port_bytes_per_cycle && tm.dram_share == 2) {
                // the endpoint's server takes it when free, by weighted fair queuing (dram_server_step)
                const uint32_t key = (noc << 12) | (x.far_coord & 0xFFF);
                DramServer& sv = dram_servers_[key];
                const double w = dram_share_weight(noc, me, x.far_coord, t.id, at_far);
                const double len_w = double(x.len) / std::max(w, 1e-12);
                auto lt = sv.last_tag.find(t.id);
                const double tag = std::max(lt == sv.last_tag.end() ? 0.0 : lt->second, sv.v) + len_w;
                sv.last_tag[t.id] = tag;
                sv.q.push_back({at_far, tag, t.id, noc, h, id, x, H().cur_tx});
                regs.reqs_outstanding[x.txn_id]++;  // (its response's -1 comes from read_response)
                if (diag_mcdr_on_) [[unlikely]] diag_mcdr_read(t, noc, start, 0);
                if (!sv.scheduled) {
                    sv.scheduled = true;
                    uint32_t e = new_effect();
                    effects_[e].kind = Effect::DramServe, effects_[e].a = key;
                    schedule_effect(std::max(at_far, sv.busy_until), e);
                }
                done = at_far;
                break;
            }
            if (kind == 'D') {
                ready = dram_serve(id, at_far, x.len, 0, false, false, x.far_addr);
                if (tm.dram_port_bytes_per_cycle && tm.dram_share) {
                    ready = std::max(ready, dram_share_ready(noc, me, x.far_coord, t.id, at_far, x.len));
                } else if (tm.dram_port_bytes_per_cycle) {  // the endpoint's NoC side returns the data at its own rate
                    uint64_t& pf = dram_port_free_[x.far_coord & 0xFFF];
                    uint64_t sp = dram_port_cycles(x.len);
                    ready = std::max(ready, pf + sp);
                    pf = ready;
                }
                ready += tm.dram_latency;
                head_out = dram_head(ready, at_far, x.len);
            } else if (NocPort* fp = port_of(x.far_coord)) {
                const uint64_t sf = tm.noc_l1_read_bytes_per_cycle
                                        ? (x.len + tm.noc_l1_read_bytes_per_cycle - 1) / tm.noc_l1_read_bytes_per_cycle
                                        : ser;
                uint64_t s2 = std::max(at_far + tm.noc_l1_read_latency, fp->out_free);
                fp->out_free = s2 + sf;
                ready = s2 + sf;
                if (tm.noc_l1_read_cut_through) head_out = s2;
            } else {
                ready = at_far;
            }
            uint64_t arrive = ready + uint64_t(tm.noc_return_wrap ? hops(noc, x.far_coord, me) : h) * tm.noc_hop;
            if (tm.noc_link_bytes_per_cycle)
                arrive = std::max(arrive, route_links(noc, x.far_coord, me, head_out ? head_out : ready, x.len, true));
            uint64_t s3 = std::max(arrive - ser, in_free_of(out, true));
            // (an L1 read's response landing at the reader: incoming, as a DRAM read's in read_response)
            done = std::max(s3 + ser + in_share(out, s3, ser, true), tm.noc_port_l1_bytes ? l1_book(out, s3, (x.len + tm.noc_port_l1_bytes - 1) / tm.noc_port_l1_bytes,
                                                                     x.len, true) : 0);
            if (diag_mcdr_on_ && kind == 'D') [[unlikely]] diag_mcdr_read(t, noc, start, done);
            in_resp_done(out, done);
            if (tm.noc_xnoc_pct) out.resp_end = std::max(out.resp_end, done);
            data_at(done, x, x.far_coord);
            counter(done, C_RD_RESP, 1, x.txn_id);
            outstanding_until(done);
            if (cap) cap_release_at(t.id, done);
            if (niu_on()) [[unlikely]] niu_release(t.id, noc, x.len, done);
            break;
        }
        case NocTxn::Atomic: {
            uint64_t start = std::max(t0, out.out_free);
            out.out_free = start + tm.noc_header;
            out.cmd_busy[cb] = start + tm.noc_header - lat;
            uint32_t h = hops(noc, me, x.far_coord);
            if (tm.l1_write_net >= 2 && chip.coord_kind_q(x.far_coord).first == 'T') {
                // (l1_write_net 2: a 1-flit packet behind the core's writes in the network; the read-modify-write and
                // its response when it is out at the far router, l1net_wland)
                const uint32_t de = new_effect();
                fill_data(de, x, x.far_coord);
                l1net_wissue(t.id, noc, me, x, start, de, ~1u, cb);
                if (x.posted) counter(start, C_POSTED_AT, 1, x.txn_id);
                else regs.at_outstanding++;  // (the diagnostics: -1 when its response lands)
                done = start + tm.noc_header;
                break;
            }
            uint64_t at_far = start + tm.noc_header + uint64_t(h) * tm.noc_hop + tm.l1_atomic;
            if (tm.noc_atomic_serial) {  // (the far NIU takes its atomics one at a time: in through its port, then the RMW)
                if (NocPort* in = port_of(x.far_coord)) {
                    const uint64_t arr = std::max(at_far - tm.l1_atomic, in->in_free + tm.noc_header);
                    in->in_free = std::max(in->in_free, arr);
                    at_far = std::max(arr, in->at_free) + tm.noc_atomic_serial;
                    in->at_free = at_far;
                }
            }
            data_at(at_far, x, x.far_coord);
            done = at_far + uint64_t(tm.noc_return_wrap ? hops(noc, x.far_coord, me) : h) * tm.noc_hop;
            counter(x.posted ? start : done, x.posted ? C_POSTED_AT : C_AT_RESP, 1, x.txn_id);
            if (!x.posted) regs.at_outstanding++;  // (the diagnostics: -1 when its response lands)
            break;
        }
    }
    if (!held) {  // (the diagnostics: the responses on their way, -1 as each lands; a DRAM write's ack and a DRAM
                  // read's response are scheduled later, when the channel serves them)
        uint32_t resps = diag_resps;
        if (!resps && !x.posted && (x.kind == NocTxn::Write || x.kind == NocTxn::InlineWrite)) resps = 1;
        if (!resps && x.kind == NocTxn::Read) resps = 1;
        regs.rw_pending += resps;
    }
    if (trace_on(8) && !held) {
        trace_evs.push_back({H().cur_time, std::max(done, H().cur_time + 1), t.id, 3, uint8_t(noc), 0, x.len,
                             (x.kind == NocTxn::Multicast ? x.mc_x1 | (x.mc_y1 << 6) : x.far_coord) |
                                 (uint32_t(x.kind) << 24)});
        noc_trace_n_++;
        if (trace_tx) [[unlikely]] tx_cause.push_back(H().cause);
    }
    if (held) H().cur_tx = trace_tx ? ~0u : H().cur_tx;  // (a held read: traced when it goes)
    // the command register reads busy until the command has left; wake its pollers then
    if (!cap_releasing_ && !wq_releasing && out.cmd_busy[cb] != (~0ull >> 2)) {
        uint32_t e = new_effect();
        effects_[e].kind = Effect::CmdFree;
        effects_[e].tile = t.id;
        effects_[e].a = noc;
        effects_[e].b = cb;
        effects_[e].c = 0;
        schedule_effect(out.cmd_busy[cb], e);
    }
    // counters moved at issue (their pollers woken: an MMIO register always wakes). A held read let go by its release
    // (cap_releasing_: noc_rd_cap's or noc_niu_rd's, from the network's domain) tells them the lookahead later, as a
    // NocCounter of delta 0 (a poll loop parked on the counter but waiting for the command buffer needs this wake:
    // without it a captured prefill pair hung at enqueue 2645; told at once, it broke the lookahead, an OrreryError
    // on that capture)
    if (!cap_releasing_) [[likely]] {
        l1_written(t.id, 0xFFB20000u + 0x10000u * noc + 0x240 + 4 * x.txn_id, 4);
        l1_written(t.id, 0xFFB20000u + 0x10000u * noc + 0x280 + 4 * x.txn_id, 4);
    } else {
        const uint64_t at = H().cur_time + uint64_t(tm.noc_issue) + tm.noc_hop;
        counter(at, 6, 0, x.txn_id);
        counter(at, 7, 0, x.txn_id);
    }
    if (log_noc && !held) noc_log_add(t, x, done);
    H().cur_tx = prev_tx;
}

void Sim::noc_log_add(const Tile& t, const NocTxn& x, uint64_t done) {
    if (log_noc & 1) noc_log.push_back({H().cur_time, done, t.id, x});
    if ((log_noc & 2) && t.kind == 'D' && t.id < drisc_log_.size()) {
        DriscRec r{};
        r.t0 = H().cur_time, r.dt = uint32_t(done > H().cur_time ? done - H().cur_time : 0), r.addr = x.far_addr, r.len = x.len;
        r.far = x.kind == NocTxn::Multicast ? (x.mc_x0 | (x.mc_y0 << 6) | (x.mc_x1 << 12) | (x.mc_y1 << 18)) : x.far_coord;
        r.kind = 2, r.noc_kind = uint8_t(x.kind), r.posted = x.posted ? 1 : 0, r.noc = uint8_t(x.noc);
        drisc_push(t.id, r);
    }
}

void Sim::drisc_dma_note(uint32_t tile, uint8_t kind, uint64_t t, uint64_t addr, uint32_t len) {
    if (!(log_noc & 2) || tile >= drisc_log_.size()) return;
    DriscRec r{};
    r.t0 = t, r.addr = addr, r.len = len, r.kind = kind;
    drisc_push(tile, r);
}

void Sim::drisc_push(uint32_t tile, const DriscRec& r) {
    DriscLog& L = drisc_log_[tile];
    if (L.tail.empty()) L.tail.reserve(std::min<uint32_t>(drisc_chunk_, 4096));
    L.tail.push_back(r);
    if (L.tail.size() < drisc_chunk_) return;
    // (a full tail: to the spill file, at its end, under the Sim's lock; without a file it stays in memory)
    std::lock_guard<std::mutex> lk(drisc_mu_);
    if (drisc_fd_ < 0) {
        const char* d = getenv("TMPDIR");
        std::string tpl = std::string(d && *d ? d : "/tmp") + "/orrery-drisc-log-XXXXXX";
        drisc_fd_ = mkstemp(tpl.data());
        if (drisc_fd_ < 0) {
            drisc_chunk_ = UINT32_MAX;  // (no file: the records stay in memory)
            return;
        }
        unlink(tpl.c_str());  // (gone with the descriptor)
    }
    const size_t bytes = L.tail.size() * sizeof(DriscRec);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(L.tail.data());
    for (size_t w = 0; w < bytes;) {
        const ssize_t k = pwrite(drisc_fd_, p + w, bytes - w, off_t(drisc_off_ + w));
        ORRERY_CHECK(k > 0, "the DRISC log's spill file: write failed");
        w += size_t(k);
    }
    L.chunks.push_back(drisc_off_);
    drisc_off_ += bytes;
    L.spilled += L.tail.size();
    L.tail.clear();
}

void Sim::drisc_drop(size_t tiles) {
    std::vector<DriscLog>(tiles).swap(drisc_log_);
    if (drisc_fd_ >= 0) close(drisc_fd_);
    drisc_fd_ = -1, drisc_off_ = 0;
}

uint64_t Sim::drisc_get(uint32_t tile, uint64_t i, uint64_t n, DriscRec* out) const {
    if (tile >= drisc_log_.size()) return 0;
    const DriscLog& L = drisc_log_[tile];
    uint64_t got = 0;
    // (the spilled chunks: each L.spilled / L.chunks.size() records, the chunk size when it spilled)
    const uint64_t per = L.chunks.empty() ? 1 : L.spilled / L.chunks.size();
    while (got < n && i + got < L.spilled) {
        const uint64_t j = i + got, c = j / per, k = j % per, m = std::min(n - got, per - k);
        uint8_t* dst = reinterpret_cast<uint8_t*>(out + got);
        const size_t bytes = size_t(m) * sizeof(DriscRec);
        for (size_t w = 0; w < bytes;) {
            const ssize_t r = pread(drisc_fd_, dst + w, bytes - w, off_t(L.chunks[c] + k * sizeof(DriscRec) + w));
            ORRERY_CHECK(r > 0, "the DRISC log's spill file: read failed");
            w += size_t(r);
        }
        got += m;
    }
    while (got < n && i + got < L.size()) {
        out[got] = L.tail[i + got - L.spilled];
        got++;
    }
    return got;
}

// A scratch buffer of at least n bytes for a copy between two memories (a NoC read, a DMA landing), kept by the
// thread: a read fills every byte before it is used (SparseMem::read, Chip::rd_bytes), so it needs no zeroing, and
// nothing in between runs another such copy (speed only: in place of a std::vector made, zeroed and freed per copy)
static uint8_t* scratch_bytes(uint32_t n) {
    static thread_local std::vector<uint8_t> buf;
    if (buf.size() < n) buf.resize(std::max<size_t>(n, 2 * buf.size()));
    return buf.data();
}

// A NoC read's bytes into the reader's L1: a source never written (every byte 0: a DRAM channel or an L1 page not
// held) is the write of that many zeros, with no copy through a buffer (write_zeros is write() of zeros; speed only)
void Sim::noc_read_copy(Tile& t, uint32_t far, uint64_t far_addr, uint64_t local_addr, uint32_t len) {
    uint8_t* buf = scratch_bytes(len);
    if (chip.rd_bytes_or_unheld(far, far_addr, buf, len)) t.l1.write_zeros(local_addr, len);
    else t.l1.write(local_addr, buf, len);
}

void Sim::apply_effect(uint32_t e) {
    Effect& ef = effects_[e];
    H().cur_time = H().now;
    H().escope = 0;
    Tile& t = *chip.tiles[ef.tile];
    switch (ef.kind) {
        case Effect::NocData: {
            const NocTxn& x = ef.x;
            switch (x.kind) {
                case NocTxn::Write: case NocTxn::Multicast: {
                    Tile* ft = chip.tile_at(ef.a);
                    bool drop = (!ef.pay && !ef.zeros) || (ft && payload(ft->id, x.far_addr, x.len));
                    if (!drop && t.kind == 'E' && on_remote_write)
                        on_remote_write(ef.a, x.far_addr, x.len, ef.zeros ? nullptr : ef.pay->data());
                    if (!drop && ef.zeros) {
                        chip.wr_zeros(ef.a, x.far_addr, x.len);
                    } else if (!drop) {
                        chip.wr_bytes(ef.a, x.far_addr, ef.pay->data(), x.len);
                    }
                    else if (ft && x.far_addr < chip.spec.l1_bytes) {
                        l1_written(ft->id, uint32_t(x.far_addr), x.len);
                        ft->mark_dropped(uint32_t(x.far_addr), x.len);  // (after l1_written, which clears)
                    }
                    break;
                }
                case NocTxn::InlineWrite:
                    if (t.kind == 'E' && on_remote_write)
                        on_remote_write(ef.a, x.far_addr, 4, reinterpret_cast<const uint8_t*>(&x.data));
                    chip.wr_bytes(ef.a, x.far_addr, &x.data, 4);
                    break;
                case NocTxn::Read: {
                    const bool dropped = payload(t.id, x.local_addr, x.len);
                    if (!dropped) {
                        noc_read_copy(t, ef.a, x.far_addr, x.local_addr, x.len);
                    } else if (chip.coord_kind_q(ef.a).first == 'D') {
                        chip.note_dram_beyond(chip.coord_kind_q(ef.a).second, x.far_addr, x.len);  // (not read: counted)
                    }
                    l1_written(t.id, uint32_t(x.local_addr), x.len);
                    if (dropped) t.mark_dropped(uint32_t(x.local_addr), x.len);  // (after l1_written, which clears)
                    break;
                }
                case NocTxn::Atomic: {
                    uint32_t old;
                    chip.rd_bytes(ef.a, x.far_addr, &old, 4);
                    uint32_t v = old + x.data;
                    if (t.kind == 'E' && on_remote_write)
                        on_remote_write(ef.a, x.far_addr, 4, reinterpret_cast<const uint8_t*>(&v));
                    chip.wr_bytes(ef.a, x.far_addr, &v, 4);
                    if (diag_psem_on_) [[unlikely]] diag_psem_atomic(ef.a, x.far_addr);
                    if (!x.posted) {
                        t.l1.wr32(x.local_addr, old);  // the response: visible with the counter
                        l1_written(t.id, uint32_t(x.local_addr), 4);
                    }
                    break;
                }
            }
            break;
        }
        case Effect::NocCounter: {
            NocRegs& r = t.noc[ef.a];
            int32_t d = int16_t(ef.c & 0xFFFF);
            uint32_t txn = ef.c >> 16;
            switch (ef.b) {
                case 0: case 1:
                    (ef.b ? r.rd_resp_received : r.wr_ack_received) += d;
                    if (d > 0) r.rw_pending -= std::min<uint32_t>(r.rw_pending, uint32_t(d));  // (diagnostics)
                    break;
                case 2:
                    r.atomic_resp_received += d;
                    if (d > 0) r.at_outstanding -= std::min<uint32_t>(r.at_outstanding, uint32_t(d));  // (diagnostics)
                    break;
                case 3: r.posted_atomic_sent += d; break;
                case 4: r.nonposted_wr_req_sent += d; break;
                case 5: r.posted_wr_req_sent += d; break;
                case 6: r.reqs_outstanding[txn] += d; break;
                case 7: r.write_reqs_outgoing[txn] += d; break;
            }
            static const uint32_t reg[] = {0x204, 0x208, 0x200, 0x21C, 0x228, 0x22C, 0x240, 0x280};
            uint32_t off = reg[ef.b] + (ef.b >= 6 ? 4 * txn : 0);
            l1_written(t.id, 0xFFB20000u + 0x10000u * ef.a + off, 4);
            break;
        }
        case Effect::Valid: {
            TtState& s = tts_[ef.tile];
            uint32_t ab = ef.a, bit = ef.b;
            if (trace_tile_ == int(ef.tile))
                fprintf(stderr, "valid %u %llu ab=%u bit=%u %s (before %u/%u)\n", ef.tile, (unsigned long long)H().now, ab, bit,
                        ef.c ? "set" : "clear", s.src_valid[ab], s.pending_valid[ab]);
            if (ef.c) {
                s.src_valid[ab] |= bit;
                s.pending_valid[ab] &= ~bit;
            } else {
                s.src_valid[ab] &= ~bit;
                s.clearing[ab] &= ~bit;
            }
            wake_threads(ef.tile, H().now);
            break;
        }
        case Effect::WqRelease: {  // (dram_write_net_rdhold: a write's tail went in: the reads held behind it go)
            const uint32_t noc = ef.a;
            std::deque<std::pair<uint32_t, NocTxn>> go;
            go.swap(wq_rdheld_[size_t(t.id) * 2 + noc]);
            for (auto& [cb, x] : go) {
                t.noc[noc].reqs_outstanding[x.txn_id]--;  // (noc_issue counts it again)
                if (tm.noc_req_inject) [[unlikely]] req_inj_out(t.id, noc);  // (and the NIU's count, req_inj_in)
                wq_releasing = true;
                noc_issue(t, noc, cb, x);
                wq_releasing = false;
            }
            break;
        }
        case Effect::CmdFree:
            if (ef.c >= 2) {  // (noc_write_sent_hold: the network's word on a write's entry; the newest one counts)
                NocPort& wp = ports_[ef.tile * chip.spec.nocs + ef.a];
                if (uint32_t(ef.t2) - wp.ws_seen < 0x80000000u) wp.ws_seen = uint32_t(ef.t2), wp.ws_held = ef.c == 3;
                break;
            }
            if (ef.c == 1) {  // (dram_write_net_cmdq: a held write's head went in: the command buffer is free now)
                uint64_t& cbz = ports_[ef.tile * chip.spec.nocs + ef.a].cmd_busy[ef.b];
                if (cbz > H().now) cbz = H().now;
            }
            l1_written(ef.tile, 0xFFB20000u + 0x10000u * ef.a + chip.spec.cmd_buf_stride * ef.b + 0x40, 4);
            break;
        case Effect::ReqTick: {
            const uint32_t noc = ef.a;
            const uint32_t key = ef.b;
            const uint32_t which = ef.c;
            ef.pay.reset();
            free_effect(e);
            if (which == 3) {
                if (tm.noc_l1_net_xbar_in) [[likely]] l1net_tick<true>(noc);
                else l1net_tick_plain(noc);
            }
            else if (which == 2) chan_tick(key);
            else if (which != 0) req_endpoint(key);
            else req_tick(noc);
            return;
        }
        case Effect::DramServe: {
            const uint32_t key = ef.a;
            ef.pay.reset();
            free_effect(e);
            dram_server_step(key);
            return;
        }
        case Effect::Nop: {  // (ORRERY_NOP_EVERY: nothing; the next one while anything else is pending)
            ef.data.clear();
            free_effect(e);
            if (!q_.empty()) {
                uint32_t e2 = new_effect();
                effects_[e2].kind = Effect::Nop;
                schedule_effect(H().now + nop_every_, e2);
            }
            return;
        }
        case Effect::CapRelease: {
            // one of the tile's DRAM reads has come back: its oldest held read goes now
            const uint32_t tile = ef.tile;
            if (ef.b == 1) {  // (noc_niu_rd: a read of the tile's NIU on NoC a, c bytes)
                const uint32_t noc = ef.a, len = ef.c;
                ef.pay.reset();
                free_effect(e);
                niu_released(tile, noc, len);
                return;
            }
            ef.pay.reset();
            free_effect(e);
            cap_inflight_[tile]--;
            if (!cap_held_[tile].empty()) {
                const HeldRead r = cap_held_[tile].front();
                cap_held_[tile].pop_front();
                Tile& tt = *chip.tiles[tile];
                tt.noc[r.noc].reqs_outstanding[r.x.txn_id]--;  // (noc_issue counts it again)
                cap_releasing_ = true;
                noc_issue(tt, r.noc, r.cb, r.x);
                cap_releasing_ = false;
            }
            return;
        }
        case Effect::EthLand: case Effect::EthTxDone: eth_apply(e); return;
        case Effect::DmaPiece: dma_piece(e, false); return;  // a DRAM tile's DMA read: the engine reaches its next piece
        case Effect::DmaDone: {  // a DRAM tile's DMA read has landed in its L1
            const uint32_t s = ef.a, dst = uint32_t(ef.x.local_addr), len = ef.x.len;
            const bool dma_drop = !chip.keep_payload && payload(t.id, dst, len);
            chip.note_dram_beyond(t.dram_chan, ef.x.far_addr, len);
            drisc_dma_note(t.id, 1, H().now, ef.x.far_addr, len);
            if (!dma_drop) {
                uint8_t* buf = scratch_bytes(len);
                chip.dram[t.dram_chan].read(ef.x.far_addr, buf, len);
                t.l1.write(dst, buf, len);
            }
            ORRERY_CHECK(t.dma[s].reads > 0, "DRAM tile %u: a DMA landing with no read in flight", t.id);
            t.dma[s].reads--;
            l1_written(t.id, dst, len);
            if (dma_drop) t.mark_dropped(dst, len);  // (after l1_written, which clears)
            mmio_written(t.id, chip.spec.drisc_dma_stream_base + s * chip.spec.drisc_dma_stream_stride);
            mmio_written(t.id, chip.spec.drisc_dma_ctrl_base + 0x10);
            break;
        }
        case Effect::HostWrite: host_apply(e); return;
    }
    ef.pay.reset();
    free_effect(e);
}

// ---------------------------------------------------------------- Tensix back end

void Sim::sem_changed(uint32_t tile, uint64_t t) {
    H().cur_time = t;
    l1_written(tile, 0xFFE80000u, 0x1000);  // cores reading the semaphores through the PC buffer
    wake_threads(tile, t);
}

Sim::TtView Sim::tensix_view(uint32_t tile) const {
    TtView v{};
    const Tile& t = *chip.tiles[tile];
    const TtState& s = tts_[tile];
    for (uint32_t th = 0; th < 3; th++) {
        v.fifo[th] = uint32_t(t.tt.th_[th].fifo.size());
        v.front[th] = t.tt.th_[th].fifo.empty() ? 0 : t.tt.th_[th].fifo.front();
        v.blocked[th] = s.th[th].blocked;
        v.thread_t[th] = s.th[th].t;
    }
    for (int u = 0; u < U_COUNT; u++) v.unit_free[u] = s.unit_free[u];
    for (int ab = 0; ab < 2; ab++) {
        v.src_valid[ab] = s.src_valid[ab];
        v.pending_valid[ab] = s.pending_valid[ab];
        v.unpack_bank[ab] = s.unpack_bank[ab];
        v.matrix_bank[ab] = s.matrix_bank[ab];
    }
    for (int k = 0; k < 8; k++) {
        v.sem[k] = t.sem[k];
        v.sem_max[k] = s.sem_max[k];
    }
    return v;
}

void Sim::tensix_pushed(uint32_t tile, uint32_t th) {
    Thread& T = tts_[tile].th[th];
    uint64_t at = std::max(T.t, H().cur_time);
    if (T.blocked) return;  // a state change will wake it
    if (tq(tile, th) > at) {
        ghost(tq(tile, th));
        T.t = at;
        tq_set(tile, th, at);
        push(at, EV_THREAD, tile * kTtThreads + th);
    }
}

bool Sim::tensix_thread_idle(uint32_t tile, uint32_t th) {
    // (tt.now is the core's time: idle once every instruction has issued and is done; held_ready says when)
    return chip.tiles[tile]->tt.thread_empty(th) && tts_[tile].th[th].last_done <= cnow_get();
}

uint32_t Sim::tcfg_field(Tile& tile, TtState& s, uint32_t th, const char* name) {
    return tcfg_field(tile, s, th, find_cfg_field(name));
}

uint32_t Sim::tcfg_field(Tile& tile, TtState& s, uint32_t th, const CfgField* f) {
    uint32_t w = f->thread ? s.thread_cfg[th][f->reg] : tile.tcfg[f->reg];
    return (w >> f->shift) & ((f->size >= 32) ? ~0u : ((1u << f->size) - 1));
}

// Whether an instruction may issue ahead of the other agents' time: it only reserves a unit this thread alone uses
// (the Matrix Unit, an unpacker, the packer) and its effects on shared state are events at its completion (Src
// valid), so issuing it early changes nothing another agent could observe before then.
static bool tt_private(uint32_t op, TtUnit u) {
    if (u != U_MATH && u != U_UNPACK0 && u != U_UNPACK1 && u != U_PACK) return false;
    return op != TT_OP_CLEARDVALID;
}

void* Sim::tt_table_new() { return new TtDec[kTtDecSlots]; }
void Sim::tt_table_free(void* t) { delete[] static_cast<TtDec*>(t); }
void Sim::tt_table_use(void* t) { tt_dec_p_ = t ? static_cast<TtDec*>(t) : tt_dec_.data(); }

const Sim::TtDec& Sim::tt_decode_slot(TtDec& d, uint32_t inst) {
    d = TtDec();
    d.word = inst;
    const uint32_t op = inst >> 24;
    const TtUnit ur = unit_of(op, inst);
    d.unit_raw = d.unit = uint8_t(ur);
    d.priv = tt_private(op, ur);
    TtInst in;
    d.ok = tt_decode(inst, &in);
    d.op = in.op;
    if (!d.ok || in.op->unsupported) return d;  // (tt_execute stops on it)
    d.run = 1;
    auto f = [&](std::initializer_list<const char*> names) {
        int k = 0;
        for (const char* n : names) d.f[k++] = in.get(n);
    };
    switch (op) {
        case TT_OP_MVMUL: case TT_OP_ELWADD: case TT_OP_ELWSUB: case TT_OP_ELWMUL: case TT_OP_GMPOOL: case TT_OP_GAPOOL:
            f({"clear_dvalid"});
            break;
        case TT_OP_SETRWC: f({"clear_ab_vld"}); break;
        case TT_OP_UNPACR:
            f({"unpack_block_selection", "ovrd_thread_id", "set_dat_valid"});
            d.unit = d.f[0] ? U_UNPACK1 : U_UNPACK0;
            break;
        case TT_OP_UNPACR_NOP:
            f({"unpacker_select", "unpack_pop", "stall_clr_cntrl", "set_dvalid"});
            d.unit = d.f[0] ? U_UNPACK1 : U_UNPACK0;
            break;
        case TT_OP_STALLWAIT: f({"wait_res", "stall_res"}); break;
        case TT_OP_SEMWAIT: f({"sem_sel", "wait_sem_cond"}); break;
        case TT_OP_SEMPOST: case TT_OP_SEMGET: f({"sem_sel"}); break;
        case TT_OP_CLEARDVALID: f({"reset", "cleardvalid"}); break;
        // (the config and GPR instructions' fields too: tt_execute reads them at every issue)
        case TT_OP_SETC16: f({"setc16_reg", "setc16_value"}); break;
        case TT_OP_WRCFG: f({"cfg_reg", "gpr_address", "wr128b"}); break;
        case TT_OP_RDCFG: f({"cfg_reg", "gpr_address"}); break;
        case TT_OP_SETGPR: f({"set_signals_mode", "reg_index_16b", "payload_sig_sel", "payload_sig_sel_size"}); break;
        case TT_OP_ADDGPR: case TT_OP_MULGPR: f({"op_b_is_const", "op_a_reg_index", "op_b_reg_index", "result_reg_index"}); break;
        default:
            break;
    }
    switch (op) {  // (tt_dest_raw's fields)
        case TT_OP_MVMUL: case TT_OP_ELWADD: case TT_OP_ELWSUB: case TT_OP_ELWMUL:
            d.dk = 1, d.am = uint8_t(in.get("addr_mode") & 7), d.dst = uint16_t(in.get("dst"));
            break;
        case TT_OP_GMPOOL: case TT_OP_GAPOOL:
            d.dk = 2, d.am = uint8_t(in.get("pool_addr_mode") & 7), d.dst = uint16_t(in.get("dst"));
            break;
        case TT_OP_MOVA2D: case TT_OP_MOVB2D: case TT_OP_MOVD2A: case TT_OP_MOVD2B: case TT_OP_MOVB2A:
        case TT_OP_ZEROACC:
            d.dk = 3, d.am = uint8_t(in.get("addr_mode") & 7);
            break;
        case TT_OP_SFPLOAD: case TT_OP_SFPSTORE: case TT_OP_SFPLOADMACRO:
            d.dk = 3, d.am = uint8_t(in.get("sfpu_addr_mode") & 7);
            break;
        case TT_OP_SETRWC:
            d.dk = 4, d.rd = uint16_t(in.get("rwc_d")), d.rcr = uint8_t(in.get("rwc_cr")), d.bm = uint8_t(in.get("bit_mask"));
            break;
        case TT_OP_INCRWC:
            d.dk = 5, d.rd = uint16_t(in.get("rwc_d")), d.rcr = uint8_t(in.get("rwc_cr"));
            break;
        default:
            break;
    }
    return d;
}

void Sim::run_thread(uint32_t tile, uint32_t th) {
    Tile& t = *chip.tiles[tile];
    TtState& s = tts_[tile];
    Thread& T = s.th[th];
    T.t = std::max(T.t, H().now);
    H().escope = 1 + tile;
    // drop the issued instructions whose issue time has come (no question is asked for an earlier time any more)
    t.tt.drop_ahead(th, H().now);
    const uint64_t my_k = kClassThread | (tile * kTtThreads + th);
    uint64_t run_t = H().now;  // this run's key: (run_t, my_k)
    // A core held on this thread goes on at the time its hold ends, known once an instruction has issued. Its wake is
    // made before the thread's next ordered step (which must not pass it) and before the run ends; the private steps
    // in between look at nothing that wake changes.
    bool recheck = false;
    // (per run: no tt_scale / chip_jitter step for this tile, no trace of it)
    const bool plain = tt_pct_[tile] == 100 && jit_bp_ == 10000 && trace_tile_ != int(tile) && !trace;
    // the time at which must_wait_local last said go with nothing changed since (the push-ahead boundary's check is
    // the next ordered step's: nothing between them changes its answer)
    uint64_t go_t = admitted_go(T.t);  // (the batch's admission of this event: agent_admitted)
    while (!t.tt.th_[th].fifo.empty()) {
        // An instruction pushed ahead of its turn (order_push) with a key past this run's is not there yet for it: the
        // push's own key wakes the thread then (as the push would have, at its turn)
        const PushRun& pr = t.tt.th_[th].raw.front();
        if (pr.at > run_t || (pr.at == run_t && (kClassHart | pr.who) > my_k)) {
            T.t = std::max(T.t, pr.at);
            // Go on here as the event made below would, when nothing can come in between: its key (T.t, my_k) is the
            // tile's earliest and it may run now (must_wait_local: no event of the tile with a smaller key, none of G0
            // at or before it, every other event later than T.t - look_, not past the run's barrier), so the batch
            // would take it next in the tile and nothing elsewhere can touch the tile before T.t. Held cores first,
            // as the run's end would (their wakes may come before T.t). The event's own steps: its count, its time
            // (the engine's, the run's end), the clock, drop_ahead.
            if (H().tcont) {
                if (recheck) {
                    recheck_held(tile, th);
                    recheck = false;
                }
                if (!must_wait_local(T.t, my_k, tile)) {
                    go_t = T.t;
                    run_t = H().now = T.t;
                    H().tcont_tmax = std::max(H().tcont_tmax, run_t);
                    cnow_set(run_t);
                    ST().events++;
                    ST().by_kind[EV_THREAD]++;
                    t.tt.drop_ahead(th, run_t);
                    continue;
                }
            }
            tq_set(tile, th, T.t);
            push(T.t, EV_THREAD, tile * kTtThreads + th);
            break;
        }
        uint32_t inst = t.tt.th_[th].fifo.front();
        uint32_t op = inst >> 24;
        if (t.tt.th_[th].fifo.size() > 1) tt_prefetch(t.tt.th_[th].fifo[1]);  // (the next one's decode)
        const TtDec& dec = tt_decoded(inst);
        TtUnit u = TtUnit(dec.unit_raw);
        // a private instruction (tt_private) may issue ahead of its turn; the FIFO room it keeps until its issue time
        // is accounted for (TensixFront::ahead). Any other is an ordered step.
        if (!(run_ahead_ && dec.priv && (s.unit_owner[u] == 0 || s.unit_owner[u] == th + 1)) && go_t != T.t) {
            if (recheck) {
                recheck_held(tile, th);
                recheck = false;
            }
            if (must_wait_local(T.t, my_k, tile)) {
                tq_set(tile, th, T.t);
                push(T.t, EV_THREAD, tile * kTtThreads + th);
                break;
            }
        }
        // A run of MVMULs that give no Src bank back (clear_dvalid 0), private (issued ahead), from one push, with the
        // expander idle: each issues when the Matrix Unit frees (or its turn, if later) and changes nothing but the unit,
        // the thread's time and the FIFO, so they go in one block: the same as the loop below one by one. With
        // tt_dest_raw (the math thread's), each also waits for its Dest block and moves the thread's Dest counter
        // (dest_batch: tt_execute's dest_wait and dest_after's steps, one by one; the config they read is the same
        // through the run: an MVMUL writes none).
        go_t = ~0ull;  // (what runs from here may change the answer)
        if (op == TT_OP_MVMUL && dec.f[0] == 0 && run_ahead_ && dec.priv &&
            (s.unit_owner[u] == 0 || s.unit_owner[u] == th + 1) && !mvmul_front_busy(t.tt, th) && plain &&
            (s.src_valid[0] & ~s.clearing[0] & (1u << s.matrix_bank[0])) &&
            (s.src_valid[1] & ~s.clearing[1] & (1u << s.matrix_bank[1]))) {
            TensixFront& F = t.tt;
            const uint32_t limit = std::min<uint32_t>(pr.second, uint32_t(F.th_[th].fifo.size()));
            uint32_t k = mvmul_scan(F.th_[th].fifo, limit);
            for (uint32_t w0 = inst, w1 = inst; k < limit; k++) {
                const uint32_t w = F.th_[th].fifo[k];
                if (w == w0 || w == w1) continue;
                if ((w >> 24) != TT_OP_MVMUL || mvmul_clear(w) != 0) break;
                w1 = w0, w0 = w;
            }
            const uint64_t cost = tm.tt_cost[op];
            uint64_t tt = T.t, uf = s.unit_free[u], ld = T.last_done, start = 0, pre = tt;
            ORRERY_CHECK(F.th_[th].ahead.empty() || std::max(tt, uf) >= F.th_[th].ahead.back(),
                       "Tensix thread %u: issue times out of order", th);
            F.th_[th].ahead.reserve_more(k);
            // (tt_dest_raw: dest_run takes the whole run, else none of it)
            // (the loop's body takes the rest of the run at once, mvmul_run: the loop stays, so that run_thread's own
            // control flow is as the PGO profile knows it)
            for (uint32_t i = dest_run(t, s, th, u, k, cost, &tt, &uf, &ld, &start, &pre); i < k; i++) {
                mvmul_run(F.th_[th], k - i, cost, tm.tt_issue, &tt, &uf, &ld, &start, &pre);
                i = k - 1;
            }
            mvmul_done(s, u, uf);  // (the run's last end + tt_done_math, as tt_execute one by one)
            const uint32_t r0 = F.th_[th].raw.front().first;
            if (!F.th_[th].ahead_raw.empty() && F.th_[th].ahead_raw.back().first == r0) F.th_[th].ahead_raw.back().second += k;
            else F.th_[th].ahead_raw.push_back({r0, k, F.th_[th].ahead_in});
            F.th_[th].ahead_in += k;
            F.th_[th].fifo.pop_front_n(k);
            mvmul_refill(F, th, k);  // (an expander still moving: the places the pops gave)
            if ((F.th_[th].raw.front().second -= k) == 0) F.th_[th].raw.pop_front();
            F.now = start;
            s.unit_free[u] = uf;
            s.unit_owner[u] = uint8_t(th + 1);
            H().issue_start = start;
            if (!s.stalled[th].empty()) recheck = true;
            ST().tt_insts += k;
            T.last_done = ld;
            T.t = tt;
            H().cur_time = pre;
            cnow_set(pre);
            continue;
        }
        H().cur_time = T.t;
        cnow_set(T.t);
        uint64_t done = 0;
        TtRes r = tt_execute(t, s, th, inst, dec, T.t, &done);
        if (r == TtRes::Stall) {
            T.blocked = true;
            block_note(T, inst, dec);
            break;
        }
        if (r == TtRes::Wait) {  // a unit frees at a known time (done): come back then
            T.t = done;
            continue;
        }
        s.unit_owner[u] = uint8_t(th + 1);
        dest_note(t, s, th, dec, std::max(T.t, H().issue_start));  // (tt_dest_raw)
        if (!plain && trace_tile_ == int(tile)) {
            TtInst in;
            tt_decode(inst, &in);
            fprintf(stderr, "tt %u.%u %llu-%llu %s\n", tile, th, (unsigned long long)T.t, (unsigned long long)done,
                    in.op ? tt_disasm(in).c_str() : "?");
        }
        uint64_t issued = std::max(T.t, H().issue_start);
        if (!plain && trace_on(4)) {
            if (trace_unit_last_.empty()) trace_unit_last_.assign(chip.tiles.size() * U_COUNT, -1);
            int64_t& li = trace_unit_last_[size_t(tile) * U_COUNT + u];
            if (li >= 0 && trace_evs[li].n < 0xFFFF && issued <= trace_evs[li].t1 + 8) {  // (the first opcode names it)
                trace_evs[li].t1 = std::max(trace_evs[li].t1, done);
                trace_evs[li].n++;
            } else {
                li = int64_t(trace_evs.size());
                trace_evs.push_back({issued, std::max(done, issued + 1), tile, 2, uint8_t(u), 1, op, th});
            }
        }
        // an instruction leaves the FIFO when its unit takes it: it keeps its room until then
        t.tt.pop(th, issued);
        t.tt.now = issued;
        if (t.tt.expanding(th)) t.tt.frontend_step(th);  // (it only moves a MOP's or REPLAY's instructions in)
        if (!s.stalled[th].empty()) recheck = true;
        ST().tt_insts++;
        T.last_done = std::max(T.last_done, done);
        if (plain) {
            T.t = issued + tm.tt_issue;
        } else {
            uint64_t step = tm.tt_issue;
            if (const uint32_t pct = tt_pct_[tile]; pct != 100 || jit_bp_ != 10000) {  // (tt_scale_*, chip_jitter)
                if (tt_carry_issue_.empty()) tt_carry_issue_.assign(chip.tiles.size() * kTtThreads, 0);
                uint32_t& carry = tt_carry_issue_[size_t(tile) * kTtThreads + th];
                const uint64_t num = step * pct * jit_bp_ + carry;
                step = num / 1000000;
                carry = uint32_t(num % 1000000);
            }
            T.t = issued + step;
        }
    }
    if (recheck) recheck_held(tile, th);
}

void Sim::mvmul_refill_(TensixFront& F, uint32_t th, uint32_t k) {
    TensixFront::Thr& T = F.th_[th];
    const size_t n0 = T.fifo.size();
    const bool mop = T.mop.busy;
    ORRERY_CHECK(n0 + k == kTtFifoSize - 1, "MVMUL run of %u under the expander: the FIFO held %zu", k, n0 + k);
    F.frontend_step(th);  // (the k places at once: the same words, in the same order, into the same raw runs)
    if (F.expanding(th)) return;
    // It went idle in the run: one by one, a step stops right after its word, so it went idle at the step after the p
    // words it moved (p + 1), or, a REPLAY's playback alone ending with its last word (no NOP after it), at that
    // word's own (p): the issue time of that pop. (A MOP goes idle only at a step that asks it for more: past its last
    // word, the step after.)
    const uint32_t p = uint32_t(T.fifo.size() - n0);
    const bool trailing = mop || p == 0 || (T.replay_buf[T.replay_play_index - 1] >> 24) == 0x02;
    const uint32_t e = p + (trailing ? 1 : 0);
    ORRERY_CHECK(e >= 1 && e <= k, "MVMUL run of %u: the expander went idle at its %u-th pop", k, e);
    const uint64_t at = T.ahead[T.ahead.size() - k + (e - 1)];
    T.exp_idle_at = at;
    if (mop) T.mop_idle_at = at;
}

// One instruction at the wait gate at time t: Stall (a condition holds it until the tile's state changes),
// Wait (*done = when to retry), or Issued (*done = when its unit finishes it; the thread moves on).
namespace {
// The SFPU's multiply-adds (Blackhole: SFPMULI, SFPADDI, SFPMAD, SFPADD, SFPMUL, SFPMUL24)
inline bool sfpu_is_mad(uint32_t op) { return op == 0x74 || op == 0x75 || op == 0x84 || op == 0x85 || op == 0x86 || op == 0x98; }
// The LREGs an SFPU instruction reads, as a mask (tt-llk ckernel_ops.h's Blackhole encodings: lreg_src_a / b / c at
// bits 16 / 12 / 8, lreg_dest at 4). The multiply-adds read a, b, c (MULI / ADDI their dest); SFPLOAD, SFPLOADI,
// SFPSTORE (on the device an SFPSTORE right after the multiply that makes its value does not wait), the instructions on the
// condition stack, the config and NOP none; the rest read lreg_c and lreg_dest.
inline uint32_t sfpu_reads(uint32_t op, uint32_t inst) {
    const uint32_t a = (inst >> 16) & 0xF, b = (inst >> 12) & 0xF, c = (inst >> 8) & 0xF, d = (inst >> 4) & 0xF;
    switch (op) {
        case 0x84: case 0x85: case 0x86: case 0x98: return (1u << a) | (1u << b) | (1u << c);
        case 0x74: case 0x75: return 1u << d;
        case 0x70: case 0x71: case 0x72: case 0x87: case 0x88: case 0x8a: case 0x8b: case 0x8c: case 0x8f: case 0x91: case 0x93:
            return 0;
        default: return op >= 0x70 && op <= 0x99 ? (1u << c) | (1u << d) : 0;
    }
}
}  // namespace

namespace {
// (tt_dest_raw) where the config fields the Dest model reads sit, found once: the offset
// (DEST_TARGET_REG_CFG_MATH_Offset) and each address mode's DestIncr, DestCR, DestClear, DestCToCR
// (ADDR_MOD_DST_SEC<am>_*); one4[am]: its four in one register (Blackhole's: bits 0..12 of one thread register), so
// dest_am reads that register once (the same values as reading it for each field: nothing writes it in between)
struct DestF {
    bool ok = false, thr = false;
    uint16_t reg = 0;
    uint8_t sh = 0;
    uint32_t mk = 0;
};
struct DestTab {
    DestF off, am[8][4];
    bool one4[8] = {};
};
const DestTab& dest_tab() {
    static const DestTab t = [] {
        DestTab d;
        auto put = [](DestF& f, const CfgField* c) {
            if (!c) return;
            f.ok = true, f.thr = c->thread, f.reg = c->reg, f.sh = c->shift;
            f.mk = c->size >= 32 ? ~0u : ((1u << c->size) - 1);
        };
        put(d.off, find_cfg_field("DEST_TARGET_REG_CFG_MATH_Offset"));
        char nm[64];
        for (uint32_t i = 0; i < 8; i++) {
            const char* f[4] = {"DestIncr", "DestCR", "DestClear", "DestCToCR"};
            for (uint32_t j = 0; j < 4; j++) {
                snprintf(nm, sizeof nm, "ADDR_MOD_DST_SEC%u_%s", i, f[j]);
                put(d.am[i][j], find_cfg_field(nm));
            }
            d.one4[i] = true;
            for (uint32_t j = 0; j < 4; j++)
                d.one4[i] = d.one4[i] && d.am[i][j].ok && d.am[i][j].thr == d.am[i][0].thr && d.am[i][j].reg == d.am[i][0].reg;
        }
        return d;
    }();
    return t;
}
// (tt_dest_raw) a field of the table as tcfg_field reads it, from the thread's config tc or the tile's gc (0 when the
// field is not there)
inline uint32_t dest_rd(const std::vector<uint32_t>& tc, const std::vector<uint32_t>& gc, const DestF& f) {
    if (!f.ok) return 0;
    return ((f.thr ? tc[f.reg] : gc[f.reg]) >> f.sh) & f.mk;
}
}  // namespace

int32_t Sim::dest_block(Tile& tile, TtState& s, uint32_t th, const TtDec& d) {
    if (d.dk != 1 && d.dk != 2) return -1;
    const uint32_t row = (s.dst_rwc + d.dst + dest_rd(s.thread_cfg[th], tile.tcfg, dest_tab().off)) & 1023;
    return int32_t(row >> 3);
}

uint64_t Sim::dest_wait_slow(Tile& tile, TtState& s, uint32_t th, const TtDec& d, uint32_t op) {
    if (const int32_t b = dest_block(tile, s, th, d); b >= 0 && s.dst_last[b]) {
        const bool elw = op == TT_OP_ELWADD || op == TT_OP_ELWSUB || op == TT_OP_ELWMUL;
        return s.dst_last[b] + (elw && tm.tt_dest_raw_elw ? tm.tt_dest_raw_elw : tm.tt_dest_raw);
    }
    return 0;
}

// (tt_dest_raw) an address mode's Dest fields: DestIncr, DestCR, DestClear, DestCToCR (ADDR_MOD_DST_SEC<am>_*)
Sim::DestAm Sim::dest_am(Tile& tile, TtState& s, uint32_t th, uint32_t am) {
    const DestTab& T = dest_tab();
    const DestF* F = T.am[am];
    if (T.one4[am]) {  // (the register once)
        const uint32_t w = F[0].thr ? s.thread_cfg[th][F[0].reg] : tile.tcfg[F[0].reg];
        return {(w >> F[0].sh) & F[0].mk, ((w >> F[1].sh) & F[1].mk) != 0, ((w >> F[2].sh) & F[2].mk) != 0,
                ((w >> F[3].sh) & F[3].mk) != 0};
    }
    const std::vector<uint32_t>&tc = s.thread_cfg[th], &gc = tile.tcfg;
    return {dest_rd(tc, gc, F[0]), dest_rd(tc, gc, F[1]) != 0, dest_rd(tc, gc, F[2]) != 0, dest_rd(tc, gc, F[3]) != 0};
}

// (tt_dest_raw) the math thread's Dest counter after an instruction with address mode a (math_update_counters)
static inline void dest_step(uint32_t& rwc, uint32_t& rwc_cr, const Sim::DestAm& a) {
    if (a.c2cr) {
        rwc = (rwc + a.incr) & 1023;
        rwc_cr = rwc;
    } else if (a.clr) {
        rwc = rwc_cr = 0;
    } else if (a.cr) {
        rwc = rwc_cr = (rwc_cr + a.incr) & 1023;
    } else {
        rwc = (rwc + a.incr) & 1023;
    }
}

void Sim::dest_after(Tile& tile, TtState& s, uint32_t th, const TtDec& d, uint64_t start) {
    // (tt_dest_raw) the FPU instruction's block, then the math thread's Dest counter as ttsim's math_update_counters /
    // SETRWC / INCRWC (rows mod 1024)
    if (!d.dk) return;
    if (const int32_t b = dest_block(tile, s, th, d); b >= 0) s.dst_last[b] = start;
    if (d.dk <= 3) {
        dest_step(s.dst_rwc, s.dst_rwc_cr, dest_am(tile, s, th, d.am));
    } else if (d.dk == 4) {
        if (d.bm & 4) {
            uint32_t v = d.rd;
            if (d.rcr & 4) v = (s.dst_rwc_cr + v) & 1023;
            s.dst_rwc = s.dst_rwc_cr = v;
        }
    } else {
        if (d.rcr & 4) s.dst_rwc = s.dst_rwc_cr = (s.dst_rwc_cr + d.rd) & 1023;
        else s.dst_rwc = (s.dst_rwc + d.rd) & 1023;
    }
}

// (dest_batch's periodic runs: the shortest run searched for a period)
constexpr uint32_t kDestRunMin = 8;

// (tt_dest_raw) the smallest period p of the run's k words (w[i] = w[i - p] for p <= i < k), 1 <= p <= kDestPmax and
// p < k, else 0 (also when the search passes its budget of word compares: a speed bound only)
static uint32_t dest_period(const Ring<uint32_t>& f, uint32_t k) {
    const uint32_t* d = f.b.data();
    const uint32_t m = f.m, h = f.h, w0 = d[h], pmax = std::min<uint32_t>(k - 1, Sim::kDestPmax);
    int32_t budget = int32_t(4 * k);
    for (uint32_t p = 1; p <= pmax; p++) {
        if (d[(h + p) & m] != w0) continue;
        uint32_t i = p + 1;
        while (i < k && d[(h + i) & m] == d[(h + i - p) & m]) i++;
        if (i == k) return p;
        if ((budget -= int32_t(i - p)) < 0) return 0;
    }
    return 0;
}

// (tt_dest_raw) the smallest distance between two uses of one Dest block in the endless repetition of the period's
// blocks b[0..P) (P when every block is used once)
static uint32_t dest_gap(const uint8_t* b, uint32_t P) {
    uint8_t last[128];
    std::memset(last, 0xff, sizeof last);
    uint32_t g = P;
    for (uint32_t j = 0, q = 0; j < 2 * P; j++) {
        const uint32_t x = b[q];
        if (last[x] != 0xff) g = std::min<uint32_t>(g, j - last[x]);
        last[x] = uint8_t(j);
        if (++q == P) q = 0;
    }
    return g;
}

// (tt_dest_raw) dest_batch's run under the tile's plan (DestPlan): when its words, the counters at its start, the offset
// mod 8 and the address modes' fields are the plan's, its blocks and counters are the plan's (the same words from the
// same counters); when also every block's first use i in it finds the block's last start before the run 0 or at most
// (the run's first start s0) + i step - tt_dest_raw, and the plan's g step >= tt_dest_raw, each instruction starts at
// s0 + i step (step = max(tt_issue, the MVMUL's cost)): by induction, the first starts at max(the thread's time, the
// unit's free, its block's wait) = s0; each later one at max(the one before + step, its block's wait), where the wait of a
// block used before in the run, at the instruction gap' >= g before, is s0 + (i - gap') step + tt_dest_raw <= s0 + i step,
// and that of a first use is as checked. Then the run is the closed form (mvmul_run) with each block's last start that of
// its last use (one of the last P) and the counters the plan's after k mod P. Else false: the run goes as dest_batch takes
// it. (Speed only)
// (tt_dest_raw) the plan's address modes' fields are the config's now: the same register words (or the same fields)
bool Sim::dest_am_same(Tile& t, TtState& s, uint32_t th, const DestPlan& pl) {
    const std::vector<uint32_t>&tc = s.thread_cfg[th], &gc = t.tcfg;
    for (uint32_t u = pl.used; u; u &= u - 1) {
        const uint32_t a = uint32_t(__builtin_ctz(u)), r = pl.amr[a];
        if (r != ~0u) [[likely]] {
            if (((r >> 31) ? tc[r & 0x7fffffffu] : gc[r]) != pl.amw[a]) return false;
            continue;
        }
        const DestAm v = dest_am(t, s, th, a), &w = pl.am[a];
        if (v.incr != w.incr || v.cr != w.cr || v.clr != w.clr || v.c2cr != w.c2cr) return false;
    }
    return true;
}

namespace {
// (a run of FIFO words against the plan's: inline, where memcmp of a few words was a call into the C library at every
// planned run; nonzero: they differ, as memcmp, so that dest_plan_run's control flow is the one its PGO profile has;
// speed only, the same answer)
[[gnu::always_inline]] inline uint32_t words_differ(const uint32_t* a, const uint32_t* b, uint32_t n) {
    uint32_t acc = 0;
    for (uint32_t i = 0; i < n; i++) acc |= a[i] ^ b[i];
    return acc;
}
}  // namespace

bool Sim::dest_plan_run(Tile& t, TtState& s, uint32_t th, uint32_t k, uint64_t cost, uint32_t off, uint64_t* tt,
                        uint64_t* uf, uint64_t* ld, uint64_t* start, uint64_t* pre) {
    const DestPlan* pl = s.dplan.p.get();
    if (!pl || !pl->P || s.dst_rwc != pl->r0 || s.dst_rwc_cr != pl->c0 || (off & 7) != pl->o7) return false;
    const uint64_t L = tm.tt_dest_raw, step = std::max<uint64_t>(tm.tt_issue, cost);
    if (uint64_t(pl->g) * step < L) return false;
    // (the words: the ring's at most two runs against the repeated period's)
    TensixFront::Thr& T = t.tt.th_[th];
    const uint32_t* d = T.fifo.b.data();
    const uint32_t m = T.fifo.m, h = T.fifo.h, TL = pl->TL;
    for (uint32_t i = 0, ti = 0; i < k;) {
        const uint32_t ri = (h + i) & m, n = std::min({k - i, TL - ti, m + 1 - ri});
        if (words_differ(d + ri, pl->tw + ti, n)) return false;
        i += n;
        if ((ti += n) == TL) ti = 0;
    }
    if (!dest_am_same(t, s, th, *pl)) return false;
    const uint64_t s0 = std::max(*tt, *uf);
    const uint32_t ub = off >> 3;
    for (uint32_t j = 0; j < pl->nd && pl->dfp[j] < k; j++) {
        const uint64_t v = s.dst_last[(pl->db[j] + ub) & 127];
        if (v && v + L > s0 + uint64_t(pl->dfp[j]) * step) return false;
    }
    T.ahead.push_seq(s0, step, k);
    const uint32_t P = pl->P;
    for (uint32_t i = k > P ? k - P : 0, j = i % P; i < k; i++) {
        s.dst_last[(pl->rb[j] + ub) & 127] = s0 + uint64_t(i) * step;
        if (++j == P) j = 0;
    }
    const uint64_t sl = s0 + uint64_t(k - 1) * step;
    *pre = k > 1 ? sl - step + tm.tt_issue : *tt;
    *start = sl, *uf = sl + cost, *ld = std::max(*ld, sl + cost), *tt = sl + tm.tt_issue;
    const uint32_t q = k % P;
    s.dst_rwc = pl->rw[q], s.dst_rwc_cr = pl->cr[q];
    return true;
}

// (tt_dest_raw) run_thread's MVMUL run of k at the FIFO's head, each as tt_execute and dest_after take it one by one
// (plain, the Src banks valid, no clear): it starts at max(the thread's time, the Matrix Unit's free, its Dest block's
// last FPU start + tt_dest_raw); its block takes its start, the Dest counter its address mode's step. The offset and the
// address modes' fields are read once: no MVMUL writes the config. *tt, *uf, *ld, *start, *pre: as the run's loop.
// A run the tile's plan covers goes at once (dest_plan_run). Else a run whose words repeat with a period P
// (dest_period) takes its first P one by one; when the Dest counters are then back where they started, it makes the
// tile's plan, and takes the rest at once when every Dest block it uses is used again no sooner than gap >=
// tt_dest_raw / step instructions later (dest_gap; step = max(tt_issue, the MVMUL's cost)): from P on, each
// instruction's block and counters are those P before (the same words from the same counters), the block's last start
// is that of its use gap' >= gap instructions before, inside the run (the one P before is), and every start is at
// least step after the one before, so that the block's wait, last start + tt_dest_raw <= (the start before) -
// (gap' - 1) step + tt_dest_raw <= the start before + step, never holds an instruction back: each starts step after
// the one before, as the closed form (mvmul_run) takes them; the counters end as after k mod P, each block's last start
// is that of its last use (one of the last P), the run's last done time its last end. (Speed only; moe_experts_256:
// every run, k 32 / 64 with P 16, its 12 patterns differing only in the offset by multiples of 64.)
// ORRERY_DEST_PERIOD=0: one by one.
void Sim::dest_batch(Tile& t, TtState& s, uint32_t th, uint32_t k, uint64_t cost, uint64_t* tt, uint64_t* uf,
                     uint64_t* ld, uint64_t* start, uint64_t* pre) {
    const uint32_t off = dest_rd(s.thread_cfg[th], t.tcfg, dest_tab().off);
    if (dest_period_ && dest_plan_run(t, s, th, k, cost, off, tt, uf, ld, start, pre)) return;
    const uint64_t L = tm.tt_dest_raw;
    TensixFront::Thr& T = t.tt.th_[th];
    DestAm am[8];
    uint32_t have = 0;  // (bit a: am[a] read)
    uint32_t w_last = ~0u, dst = 0, a = 0;
    uint32_t rwc = s.dst_rwc, rwc_cr = s.dst_rwc_cr;
    const uint32_t r0 = rwc, c0 = rwc_cr;
    uint64_t x = *tt, f = *uf, l = *ld, st = 0, p = x;
    const uint32_t P = dest_period_ && k >= kDestRunMin ? dest_period(T.fifo, k) : 0;
    uint32_t R[kDestPmax];  // (the period's rows rwc + dst, and the counters before each)
    uint16_t RW[kDestPmax], CR[kDestPmax];
    auto one = [&](uint32_t i) __attribute__((always_inline)) {
        const uint32_t w = T.fifo[i];
        if (w != w_last) {
            const TtDec& d = tt_decoded(w);
            w_last = w, dst = d.dst, a = d.am;
            if (!(have & (1u << a))) am[a] = dest_am(t, s, th, a), have |= 1u << a;
        }
        R[i & (kDestPmax - 1)] = rwc + dst;
        const uint32_t b = ((rwc + dst + off) & 1023) >> 3;
        const uint64_t dw = s.dst_last[b] ? s.dst_last[b] + L : 0;
        p = x;
        st = std::max({x, f, dw});
        f = st + cost;
        T.ahead.push_back(st);
        l = std::max(l, f);
        x = st + tm.tt_issue;
        s.dst_last[b] = st;
        dest_step(rwc, rwc_cr, am[a]);
    };
    const uint32_t n = P ? P : k;
    for (uint32_t i = 0; i < n; i++) {
        RW[i & (kDestPmax - 1)] = uint16_t(rwc), CR[i & (kDestPmax - 1)] = uint16_t(rwc_cr);
        one(i);
    }
    if (P) {
        const uint64_t step = std::max<uint64_t>(tm.tt_issue, cost);
        if (rwc == r0 && rwc_cr == c0) {
            // (the tile's plan)
            if (!s.dplan.p) s.dplan.p = std::make_unique<DestPlan>();
            DestPlan& pl = *s.dplan.p;
            pl.P = P, pl.TL = (kDestTile / P) * P, pl.r0 = r0, pl.c0 = c0, pl.o7 = off & 7, pl.used = have;
            for (uint32_t u = have; u; u &= u - 1) {
                const uint32_t ai = uint32_t(__builtin_ctz(u));
                pl.am[ai] = am[ai];
                const DestTab& DT = dest_tab();
                if (DT.one4[ai]) {
                    const DestF& F0 = DT.am[ai][0];
                    pl.amr[ai] = F0.thr ? (F0.reg | 0x80000000u) : F0.reg;
                    pl.amw[ai] = F0.thr ? s.thread_cfg[th][F0.reg] : t.tcfg[F0.reg];
                } else {
                    pl.amr[ai] = ~0u;
                }
            }
            for (uint32_t i = 0; i < pl.TL; i++) pl.tw[i] = T.fifo[i % P];
            uint64_t seen[2] = {};
            pl.nd = 0;
            for (uint32_t i = 0; i < P; i++) {
                const uint32_t rb = ((R[i] + pl.o7) & 1023) >> 3;
                pl.rb[i] = uint8_t(rb), pl.rw[i] = RW[i], pl.cr[i] = CR[i];
                if (!(seen[rb >> 6] >> (rb & 63) & 1)) seen[rb >> 6] |= 1ull << (rb & 63), pl.db[pl.nd] = uint8_t(rb), pl.dfp[pl.nd++] = uint8_t(i);
            }
            pl.g = dest_gap(pl.rb, P);
        }
        if (rwc == r0 && rwc_cr == c0 && uint64_t(s.dplan.p->g) * step >= L) {
            const DestPlan& pl = *s.dplan.p;
            const uint64_t s1 = st, mm = k - P;
            T.ahead.push_seq(s1 + step, step, uint32_t(mm));
            for (uint32_t i = std::max(P, k - P), j = i % P; i < k; i++) {
                s.dst_last[(pl.rb[j] + (off >> 3)) & 127] = s1 + uint64_t(i - P + 1) * step;
                if (++j == P) j = 0;
            }
            st = s1 + mm * step;
            p = st - step + tm.tt_issue;
            f = st + cost;
            l = std::max(l, f);
            x = st + tm.tt_issue;
            rwc = pl.rw[k % P], rwc_cr = pl.cr[k % P];
        } else {
            for (uint32_t i = P; i < k; i++) one(i);
        }
    }
    s.dst_rwc = rwc, s.dst_rwc_cr = rwc_cr;
    *tt = x, *uf = f, *ld = l, *start = st, *pre = p;
}

// (rv_mmio_use) the MMIO load just stepped: its destination register ready rv_mmio_use cycles after t, the core's
// release; RvPipe::hz covers it, so that pipe_issue looks at the next instruction's sources
void Sim::mmio_use_(Hart& h, uint64_t t) {
    const uint32_t rd = bits<11, 7>(h.inst);
    if (!rd) return;
    // (rv_mmio_use_win 1: only the NIUs' registers and the core's debug registers with the wall clock, the two kinds
    // measured on the device; the Tensix-side registers a TRISC reads, the CBs' and the semaphores', untouched)
    if (tm.rv_mmio_use_win == 1 && !(h.mem_addr - 0xFFB20000u < 0x20000u || h.mem_addr - 0xFFB12000u < 0x1000u)) return;
    RvPipe& p = *h.pipe;
    const uint64_t c = t + tm.rv_mmio_use;
    p.ready[rd] = std::max(p.ready[rd], c);
    p.hz = std::max(p.hz, c);
}

uint32_t Sim::pack_q100(Tile& tile, TtState& s, uint32_t th) {
    // the packer's Dest read (16 / 32-bit) against its output's L1 bytes: 64 datums of the output format (the
    // register's 4-bit code: tt-metal DataFormat & 0xF) in quarter bytes, + a BFP format's 4 shared exponents
    static const CfgField* const rd32 = find_cfg_field("PCK_DEST_RD_CTRL_Read_32b_data");
    static const CfgField* const outf = find_cfg_field("THCON_SEC0_REG1_Out_data_format");
    static constexpr uint8_t kQuarterBytes[16] = {16, 8, 4, 2, 16, 8, 4, 2, 16, 8, 4, 1, 4, 4, 4, 1};
    static constexpr uint16_t kBfp = (1u << 2) | (1u << 3) | (1u << 6) | (1u << 7) | (1u << 11) | (1u << 15);
    const uint32_t f = tcfg_field(tile, s, th, outf) & 15;
    const uint32_t bytes = 16u * kQuarterBytes[f] + ((kBfp >> f) & 1u) * 4u;
    const uint32_t dq = tcfg_field(tile, s, th, rd32) ? tm.tt_pack_dest32_x100 : tm.tt_pack_dest_x100;
    const uint32_t oq = (bytes * 100u + tm.tt_pack_out_bytes_per_cycle / 2) / tm.tt_pack_out_bytes_per_cycle;
    return std::max(dq, oq);
}

uint64_t Sim::pack_run(Tile& tile, TtState& s, uint32_t th, uint64_t t, uint64_t cost_at_least, uint32_t q100) {
    if (!pack_run_ || !run_ahead_ || (tm.tt_dest_raw && th == 1)) return t;
    if (tt_pct_[tile.id] != 100 || jit_bp_ != 10000 || trace_tile_ == int(tile.id) || trace) return t;  // (plain)
    TensixFront& F = tile.tt;
    TensixFront::Thr& R = F.th_[th];
    // (the head is this PACR; the run: the PACRs behind it in its push's run, each decoded and supported)
    const uint32_t limit = std::min<uint32_t>(R.raw.front().second, uint32_t(R.fifo.size()));
    uint32_t k = 1;
    while (k < limit && (R.fifo[k] >> 24) == TT_OP_PACR && tt_decoded(R.fifo[k]).run) k++;
    if (k == 1) return t;
    uint64_t cost = std::max<uint64_t>(tm.tt_cost[TT_OP_PACR], cost_at_least);
    const uint32_t dl = unit_dl_[U_PACK];
    Thread& T = s.th[th];
    for (uint32_t i = 0; i + 1 < k; i++) {
        if (q100) cost = std::max<uint64_t>(tm.tt_cost[TT_OP_PACR], pack_carry(s, q100));  // (each its own whole cycles)
        // tt_execute's issue (plain: no extra wait, no Dest wait, no scaling)
        const uint64_t start = std::max(t, s.unit_free[U_PACK]), end = start + cost;
        s.unit_free[U_PACK] = end;
        if (dl) s.unit_done[U_PACK] = std::max(s.unit_done[U_PACK], end + dl);
        H().issue_start = start;
        // run_thread's steps after it (issued = max(T.t, the issue start) = start)
        s.unit_owner[U_PACK] = uint8_t(th + 1);
        F.pop(th, start);
        F.now = start;
        if (F.expanding(th)) F.frontend_step(th);
        ST().tt_insts++;
        T.last_done = std::max(T.last_done, end);
        t = T.t = start + tm.tt_issue;
        H().cur_time = t;  // (the next one's, as run_thread sets it before tt_execute)
        cnow_set(t);
    }
    return t;
}

// (ORRERY_LOOP_BODY, rv32.h: on arm64 inlined into its one caller, run_thread's loop)
ORRERY_LOOP_BODY Sim::TtRes Sim::tt_execute(Tile& tile, TtState& s, uint32_t th, uint32_t inst, const TtDec& d,
                                          uint64_t t, uint64_t* done) {
    uint32_t op = inst >> 24;
    if (!d.run) [[unlikely]] {  // (d.run: it decodes and is supported)
        ORRERY_CHECK(d.ok, "tile %u thread %u: Tensix inst 0x%08x does not decode", tile.id, th, inst);
        ORRERY_CHECK(!d.op->unsupported, "tile %u thread %u: Tensix %s is not supported", tile.id, th, d.op->name);
    }
    const uint32_t f0 = d.f[0], f1 = d.f[1], f2 = d.f[2], f3 = d.f[3];  // (tt_decoded's fields, by opcode)
    const TtUnit u = TtUnit(d.unit);
    // the other instructions' fields, decoded where they are read (they are rare)
    std::optional<TtInst> inbuf;  // (made only by the instructions that read fields tt_decoded did not keep)
    auto full = [&]() __attribute__((always_inline)) -> const TtInst& {
        tt_decode(inst, &inbuf.emplace());
        return *inbuf;
    };
    uint64_t cost_at_least = 0;  // (an instruction whose time depends on its data: UNPACR)
    const uint32_t mad_lat = u == U_SFPU ? tm.tt_sfpu_mad_latency : 0;
    // (tt_dest_raw: the FPU instruction that wrote its Dest rows before started L cycles ago)
    const uint64_t dest_wait = dest_wait_of(tile, s, th, d, op);
    auto issue = [&](uint64_t extra_wait = 0) __attribute__((always_inline)) {
        if (mad_lat) {  // (an SFPU instruction waits for the multiply-add results it reads)
            for (uint32_t m = sfpu_reads(op, inst); m; m &= m - 1)
                extra_wait = std::max(extra_wait, s.lreg_ready[std::countr_zero(m)]);
        }
        uint64_t start = std::max({t, s.unit_free[u], extra_wait, dest_wait});
        uint64_t cost = std::max<uint64_t>(tm.tt_cost[op], cost_at_least);
        if (const uint32_t pct = tt_pct_[tile.id]; pct != 100 || jit_bp_ != 10000) {
            if (tt_carry_.empty()) tt_carry_.assign(chip.tiles.size() * U_COUNT, 0);
            uint32_t& carry = tt_carry_[tile.id * U_COUNT + u];
            const uint64_t num = cost * pct * jit_bp_ + carry;
            cost = num / 1000000;
            carry = uint32_t(num % 1000000);
        }
        uint64_t end = start + cost;
        s.unit_free[u] = end;
        if (const uint32_t dl = op_dl(u, op)) s.unit_done[u] = std::max(s.unit_done[u], end + dl);
        if (mad_lat && sfpu_is_mad(op)) s.lreg_ready[(inst >> 4) & 0xF] = start + mad_lat;
        *done = end;
        H().issue_start = start;  // the thread moves on from here (in-order issue)
        return start;
    };
    auto valid_effect = [&](uint64_t at, uint32_t ab, uint32_t bit, bool set) __attribute__((always_inline)) {
        uint32_t e = new_effect();
        Effect& ef = effects_[e];
        ef.kind = Effect::Valid;
        ef.tile = tile.id;
        ef.a = ab;
        ef.b = bit;
        ef.c = set;
        schedule_effect(at, e);
    };
    auto sem_index = [&](uint32_t sel) __attribute__((always_inline)) {
        ORRERY_CHECK(std::popcount(sel) == 1, "sem_sel=0x%x is not one-hot", sel);
        return uint32_t(std::countr_zero(sel));
    };
    // the Matrix Unit's use of Src: wait for the banks it reads, then (clear_dvalid) give them back when done
    // (a bank this unit gave back and whose clear has not landed yet is not valid to it: two flips later, the same
    // bank must wait for the unpacker's next fill)
    auto math_valid = [&](uint32_t ab) __attribute__((always_inline)) { return (s.src_valid[ab] & ~s.clearing[ab] & (1u << s.matrix_bank[ab])) != 0; };
    // (a bank it gives back must be its own first: clearing a bank the unpacker has not handed over yet is outside
    // the contract (ttsim's math_clear_src_valid), so the clear waits, e.g. a SETRWC's clear_ab_vld of SrcB after a
    // MOVA2D when the unpacker's SrcB publication lands after its SrcA)
    auto math_src = [&](bool need_a, bool need_b, uint32_t clear) __attribute__((always_inline)) -> TtRes {
        if (need_a && !math_valid(0)) return TtRes::Stall;
        if (need_b && !math_valid(1)) return TtRes::Stall;
        static const CfgField* const dis_field[2] = {find_cfg_field("CLR_DVALID_SrcA_Disable"),
                                                     find_cfg_field("CLR_DVALID_SrcB_Disable")};
        bool dis[2] = {false, false};
        for (uint32_t ab = 0; ab < 2; ab++) {
            if (!(clear & (1u << ab))) continue;
            dis[ab] = tcfg_field(tile, s, th, dis_field[ab]);
            if (!dis[ab] && !math_valid(ab)) return TtRes::Stall;
        }
        issue();
        for (uint32_t ab = 0; ab < 2; ab++) {
            if (!(clear & (1u << ab))) continue;
            bool disabled = dis[ab];
            if (!disabled) {
                valid_effect(*done, ab, 1u << s.matrix_bank[ab], false);
                s.clearing[ab] |= 1u << s.matrix_bank[ab];
            }
            s.matrix_bank[ab] ^= 1;
        }
        return TtRes::Issued;
    };
    switch (op) {
        case TT_OP_STALLWAIT: {
            uint32_t wait = f0, stall = f1;
            ORRERY_CHECK(wait && stall, "STALLWAIT wait_res=0x%x stall_res=0x%x", wait, stall);
            ORRERY_CHECK(!(wait & ~0x1DBFu), "STALLWAIT wait_res=0x%x has conditions not modelled", wait);
            if ((wait & 0x20) && ((s.src_valid[0] | s.pending_valid[0]) & (1u << s.unpack_bank[0]))) return TtRes::Stall;
            if ((wait & 0x80) && !math_valid(0)) return TtRes::Stall;
            if ((wait & 0x100) && !math_valid(1)) return TtRes::Stall;
            // the units it waits for must be idle
            static const std::pair<uint32_t, TtUnit> idle[] = {{0x1, U_THCON}, {0x2, U_UNPACK0}, {0x4, U_UNPACK1},
                                                               {0x8, U_PACK}, {0x10, U_MATH}, {0x400, U_XMOV},
                                                               {0x800, U_SFPU}, {0x1000, U_CFG}};
            uint64_t until = t;
            for (auto [bit, unit] : idle)
                if (wait & bit) until = std::max({until, s.unit_free[unit], s.unit_done[unit]});
            if (until > t) {
                *done = until;
                return TtRes::Wait;
            }
            issue();
            return TtRes::Issued;
        }
        case TT_OP_SEMWAIT: {
            uint32_t sel = f0, cond = f1;
            ORRERY_CHECK(cond == 1 || cond == 2, "SEMWAIT wait_sem_cond=%u", cond);
            for (uint32_t m = sel; m; m &= m - 1) {
                uint32_t k = uint32_t(std::countr_zero(m));
                if (cond == 2 ? tile.sem[k] >= s.sem_max[k] : !tile.sem[k]) return TtRes::Stall;
            }
            issue();
            return TtRes::Issued;
        }
        case TT_OP_SEMINIT: {
            const TtInst& in = full();
            uint32_t k = sem_index(in.get("sem_sel"));
            ORRERY_CHECK(in.get("init_value") <= in.get("max_value"), "SEMINIT init > max");
            issue();
            tile.sem[k] = uint8_t(in.get("init_value"));
            s.sem_max[k] = uint8_t(in.get("max_value"));
            sem_changed(tile.id, t);
            return TtRes::Issued;
        }
        case TT_OP_SEMPOST: {
            uint32_t k = sem_index(f0);
            ORRERY_CHECK(tile.sem[k] < s.sem_max[k], "tile %u: SEMPOST over the max of sem %u", tile.id, k);
            issue();
            tile.sem[k]++;
            sem_changed(tile.id, t);
            return TtRes::Issued;
        }
        case TT_OP_SEMGET: {
            uint32_t k = sem_index(f0);
            ORRERY_CHECK(tile.sem[k], "tile %u: SEMGET of sem %u at 0", tile.id, k);
            issue();
            tile.sem[k]--;
            sem_changed(tile.id, t);
            return TtRes::Issued;
        }
        case TT_OP_ATGETM: {
            uint32_t m = full().get("mutex_index");
            ORRERY_CHECK(m < 8 && m != 1, "mutex_index=%u", m);
            ORRERY_CHECK(s.mutex[m] != th + 1, "mutex %u already held by this thread", m);
            if (s.mutex[m]) return TtRes::Stall;
            issue();
            s.mutex[m] = uint8_t(th + 1);
            return TtRes::Issued;
        }
        case TT_OP_ATRELM: {
            uint32_t m = full().get("mutex_index");
            ORRERY_CHECK(m < 8 && s.mutex[m] == th + 1, "mutex %u not held by this thread", m);
            issue();
            s.mutex[m] = 0;
            wake_threads(tile.id, t);
            return TtRes::Issued;
        }
        case TT_OP_UNPACR: {
            uint32_t ab = f0;
            ORRERY_CHECK(f1, "UNPACR without ovrd_thread_id");
            uint32_t bit = 1u << s.unpack_bank[ab];
            if ((s.src_valid[ab] | s.pending_valid[ab]) & bit) return TtRes::Stall;
            if (tm.tt_unpack_dest_bytes_per_cycle) {
                // 32-bit data straight into Dest (the unpacker's output format Float32 / Int32: unpack-to-dest) is
                // written at tt_unpack_dest_bytes_per_cycle; an UNPACR into SrcA / SrcB keeps tt_cost.UNPACR
                static const CfgField* const xdim = find_cfg_field("THCON_SEC0_REG5_Tile_x_dim_cntx0");
                static const CfgField* const outf[2] = {find_cfg_field("THCON_SEC0_REG2_Out_data_format"),
                                                        find_cfg_field("THCON_SEC1_REG2_Out_data_format")};
                const uint32_t out = tcfg_field(tile, s, th, outf[ab]);
                if (out == 0 || out == 8) {
                    const uint64_t bytes = uint64_t(tcfg_field(tile, s, th, xdim)) * 4;
                    cost_at_least = (bytes + tm.tt_unpack_dest_bytes_per_cycle - 1) / tm.tt_unpack_dest_bytes_per_cycle;
                }
            }
            issue();
            if (f2) {
                s.pending_valid[ab] |= bit;
                s.unpack_bank[ab] ^= 1;
                valid_effect(*done, ab, bit, true);
            }
            return TtRes::Issued;
        }
        case TT_OP_PACR: {
            // (pack_at_least / pack_head: helpers, so that this function's flow, which PGO's profile keys on, stays
            // as it was; tt_pack_out_bytes_per_cycle's model in them)
            uint32_t q = 0;
            if (tm.tt_pack_dest_bytes_per_cycle) {
                // the packer reads Dest at tt_pack_dest_bytes_per_cycle: 64 datums a PACR (a tile in 16), 32-bit ones
                // when the packer reads Dest as 32-bit data (an fp32 Dest), else 16-bit (on the device the pack of a
                // tile ~27 cycles from a 16-bit Dest, ~46 from an fp32 one, whatever the output format)
                static const CfgField* const rd32 = find_cfg_field("PCK_DEST_RD_CTRL_Read_32b_data");
                const uint64_t bytes = 64u * (tcfg_field(tile, s, th, rd32) ? 4u : 2u);
                cost_at_least = (bytes + tm.tt_pack_dest_bytes_per_cycle - 1) / tm.tt_pack_dest_bytes_per_cycle;
            }
            // (tt_pack_out_bytes_per_cycle's model in place of that: q, hundredths of a cycle carried PACR to PACR)
            cost_at_least = pack_model(tile, s, th, cost_at_least, q);
            t = pack_run(tile, s, th, t, cost_at_least, q);  // (the PACRs of a run before the last one)
            cost_at_least = pack_head(s, q, cost_at_least);
            issue();
            return TtRes::Issued;
        }
        case TT_OP_UNPACR_NOP: {
            uint32_t ab = f0;
            ORRERY_CHECK(f1 == 1, "UNPACR_NOP unpack_pop=%u", f1);
            uint32_t wait_bank = f2 ? s.unpack_bank[ab] : s.matrix_bank[ab];
            if ((s.src_valid[ab] | s.pending_valid[ab]) & (1u << wait_bank)) return TtRes::Stall;
            issue();
            if (f3) {
                uint32_t bit = 1u << s.unpack_bank[ab];
                s.pending_valid[ab] |= bit;
                s.unpack_bank[ab] ^= 1;
                valid_effect(*done, ab, bit, true);
            }
            return TtRes::Issued;
        }
        case TT_OP_MVMUL: case TT_OP_ELWADD: case TT_OP_ELWSUB: case TT_OP_ELWMUL:
        case TT_OP_GMPOOL: case TT_OP_GAPOOL:
            return math_src(true, true, f0);
        case TT_OP_SETRWC: return math_src(false, false, f0);  // its clear_ab_vld frees Src banks
        case TT_OP_MOVA2D: return math_src(true, false, 0);
        case TT_OP_MOVB2D: case TT_OP_TRNSPSRCB: return math_src(false, true, 0);
        case TT_OP_MOVB2A: return math_src(false, true, 0);
        case TT_OP_CLEARDVALID: {
            uint32_t reset = f0, clr = f1;
            ORRERY_CHECK(!(reset & 1) && clr, "CLEARDVALID reset=%u cleardvalid=%u", reset, clr);
            issue();
            for (uint32_t ab = 0; ab < 2; ab++) {
                if (!(clr & (1u << ab))) continue;
                s.src_valid[ab] &= ~(1u << s.matrix_bank[ab]);
                if (!(reset & 2)) s.matrix_bank[ab] ^= 1;
            }
            wake_threads(tile.id, t);
            return TtRes::Issued;
        }
        case TT_OP_SETDVALID: {
            // "Sets A/B data valid for current write ID" (the ISA): for each Src named, the unpacker's current bank
            // goes to the Matrix Unit and the unpacker's bank pointer flips, with no wait of its own (as an
            // UNPACR_NOP's set_dvalid without the wait; tt-llk's srcreg-bank-sync notes). The LLK's 32-bit
            // unpack-to-dest broadcast issues it from the math thread: SETDVALID(SrcB), MOVD2B / MOVB2D,
            // CLEARDVALID(SrcB). (ttsim does not take it on Blackhole.)
            // tt_setdvalid (a study: tt-llk's llk-audit calls a raw SETDVALID ISA-unsupported on Blackhole):
            // 0 as above; 1 nothing (the instruction only issues); 2 as 0, but a Src whose current write bank is
            // already valid or pending is left as it is (no flip: the unpacker published it, the math's SETDVALID
            // then stands for that publication)
            const uint32_t mask = full().get("setvalid");
            issue();
            if (tm.tt_setdvalid == 1) return TtRes::Issued;
            for (uint32_t ab = 0; ab < 2; ab++) {
                if (!(mask & (1u << ab))) continue;
                const uint32_t bit = 1u << s.unpack_bank[ab];
                if (!((s.src_valid[ab] | s.pending_valid[ab]) & bit)) {
                    s.pending_valid[ab] |= bit;
                    valid_effect(*done, ab, bit, true);
                } else if (tm.tt_setdvalid == 2) {
                    continue;
                }
                s.unpack_bank[ab] ^= 1;
            }
            return TtRes::Issued;
        }
        case TT_OP_WRCFG: {  // (tt_decoded: f0 cfg_reg, f1 gpr_address, f2 wr128b)
            uint32_t reg = f0, g = f1;
            issue();
            uint32_t n = f2 ? 4 : 1;
            for (uint32_t i = 0; i < n; i++) tile.tcfg.at(reg + i) = tile.gpr[th][(g + i) % 64];
            return TtRes::Issued;
        }
        case TT_OP_RDCFG: {  // (f0 cfg_reg, f1 gpr_address)
            issue();
            tile.gpr[th][f1 % 64] = tile.tcfg.at(f0);
            return TtRes::Issued;
        }
        case TT_OP_SETC16: {  // (f0 setc16_reg, f1 setc16_value)
            issue();
            s.thread_cfg[th].at(f0) = f1;
            static const CfgField* const state_id = find_cfg_field("CFG_STATE_ID_StateID");
            ORRERY_CHECK(!tcfg_field(tile, s, th, state_id), "CFG_STATE_ID_StateID != 0 not modelled");
            return TtRes::Issued;
        }
        case TT_OP_RMWCIB0: case TT_OP_RMWCIB1: case TT_OP_RMWCIB2: case TT_OP_RMWCIB3: {
            const TtInst& in = full();
            uint32_t sh = 8 * (op - TT_OP_RMWCIB0);
            uint32_t data = in.get("data") << sh, mask = in.get("mask") << sh;
            issue();
            uint32_t& w = tile.tcfg.at(in.get("cfg_reg_addr"));
            w = (w & ~mask) | (data & mask);
            return TtRes::Issued;
        }
        case TT_OP_CFGSHIFTMASK: {
            const TtInst& in = full();
            ORRERY_CHECK(!in.get("right_cshift_amt") && in.get("mask_width") == 31 && in.get("operation") == 3 &&
                           in.get("disable_mask_on_old_val") == 1,
                       "CFGSHIFTMASK form not modelled");
            uint32_t sel = in.get("scratch_sel");
            uint32_t idx = sel == 3 ? th : sel;
            static const CfgField* const scratch[] = {find_cfg_field("SCRATCH_SEC0_val"), find_cfg_field("SCRATCH_SEC1_val"),
                                                      find_cfg_field("SCRATCH_SEC2_val")};
            uint32_t v = tcfg_field(tile, s, th, scratch[idx]);
            issue();
            tile.tcfg.at(in.get("cfg_reg")) += v;
            return TtRes::Issued;
        }
        // GPRs (RISC reads them, WRCFG writes them to config) and STOREREG (the overlay's CB counters)
        case TT_OP_SETGPR: {  // (f0 set_signals_mode, f1 reg_index_16b, f2 payload_sig_sel, f3 payload_sig_sel_size)
            ORRERY_CHECK(!f0, "SETGPR set_signals_mode");
            uint32_t idx = f1, reg = idx >> 1;
            uint32_t data = f2 | (f3 << 14);
            uint32_t& g = tile.gpr[th][reg % 64];
            g = (idx & 1) ? (g & 0xFFFF) | (data << 16) : (g & 0xFFFF0000u) | data;
            issue();
            return TtRes::Issued;
        }
        case TT_OP_ADDGPR: case TT_OP_MULGPR: {  // (f0 op_b_is_const, f1 op_a / f2 op_b / f3 result_reg_index)
            ORRERY_CHECK(!f0, "%s op_b_is_const", d.op->name);
            uint32_t a = tile.gpr[th][f1 % 64], b = tile.gpr[th][f2 % 64];
            tile.gpr[th][f3 % 64] = op == TT_OP_ADDGPR ? a + b : (a & 0xFFFF) * (b & 0xFFFF);
            issue();
            return TtRes::Issued;
        }
        case TT_OP_STOREREG: {
            const TtInst& in = full();
            uint32_t addr = 0xFFB00000u | (in.get("reg_addr") << 2);
            ORRERY_CHECK(addr >= 0xFFB40000u && addr <= 0xFFB7FFFFu, "STOREREG to 0x%x (only the overlay, as in ttsim)", addr);
            issue();
            ORRERY_CHECK(tile.mmio_wr32(0xFF, addr, tile.gpr[th][in.get("tdma_data_reg_index") % 64]) == Acc::Done,
                       "STOREREG stalled");
            return TtRes::Issued;
        }
        default:
            issue();  // data path only (unpack / pack addressing, Dst, SFPU): its time, nothing else
            return TtRes::Issued;
    }
}

void Sim::mem_stats(uint64_t* out) const {
    for (int i = 0; i < 10; i++) out[i] = 0;
    out[0] = effects_.size() * sizeof(Effect);
    for (const Effect& e : effects_) out[1] += e.data.capacity() + (e.pay ? e.pay->capacity() : 0);
    out[2] = q_.n * 16;
    for (const auto& v : q_.eff) out[3] += v.capacity() * sizeof(v[0]);
    out[3] += (q_.hbits.capacity() + q_.tbits.capacity() + q_.hsum.capacity() + q_.tsum.capacity()) * 8;
    for (const HartInfo& h : harts_)
        out[4] += (h.log.capacity() + h.loads.capacity() + h.watched.capacity()) * 8;
    for (const auto& m : mmio_seq_) out[5] += (m.word.capacity() + m.blk4k.capacity() + m.blk64k.capacity()) * sizeof(WordMap::Ent);
    for (const auto& w : watch_)
        for (const auto& e : w) out[6] += 32 + e.harts.capacity() * 4;
    for (const auto& p : payload_) out[7] += p.capacity() * 8;
    out[8] = rflits_.capacity() * sizeof(ReqFlit);
    for (const auto& q : cap_held_) out[9] += q.size() * sizeof(HeldRead);
}

}  // namespace orrery
