// SPDX-License-Identifier: Apache-2.0
// orrery: several chips joined by Ethernet links (see system.h).
#include "system.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <mutex>

#include "orrery.h"

namespace orrery {

System::System(std::vector<Sim*> s, std::vector<std::vector<Link>> l, uint64_t w, uint32_t threads)
    : sims(std::move(s)), links(std::move(l)), window(w), threads_(std::max(1u, threads)) {
    ORRERY_CHECK(window >= 1, "the window must be at least one cycle");
    ORRERY_CHECK(links.size() == sims.size(), "links for %zu chips, %zu chips", links.size(), sims.size());
    for (Sim* sim : sims) {
        const uint32_t lat = sim->tm.eth_reg_latency ? std::min(sim->tm.eth_latency, sim->tm.eth_reg_latency)
                                                     : sim->tm.eth_latency;
        ORRERY_CHECK(window <= lat, "window %llu longer than a link's latency %u", (unsigned long long)window, lat);
    }
    prof.chip_ns.assign(sims.size(), 0);
    prof.tag_ns.resize(sims.size());
    win_ns_.assign(sims.size(), 0);
    blocks_ = std::vector<Block>(threads_);
    for (uint32_t i = 0; i < threads_; i++) ttab_.push_back(Sim::tt_table_new());
    tchip_.assign(threads_, -1);
    if (const char* e = getenv("ORRERY_SYS_OWNER"); e && *e) a_owner_ = atoi(e);
    if (const char* e = getenv("ORRERY_SYS_COUNT"); e && *e) c_on_ = atoi(e) != 0;
    for (uint32_t i = 1; i < threads_; i++) pool_.emplace_back([this, i] { worker(i); });
    if (const char* f = getenv("ORRERY_ETH_LOG"); f && *f) eth_log_ = fopen(f, "w");
    if (const char* a = getenv("ORRERY_SYS_ASYNC"); a && *a) async_on = atoi(a) != 0;
    const uint32_t n = uint32_t(sims.size());
    end_of_.assign(n, 0);
    clk_.assign(n, 0);
    s_.assign(n, 0);
    nx_.assign(n, 0);
    // the chips with a link into each chip (a message on chip a's channel c goes to links[a][c].chip; a chip looped
    // to itself too: then its runs are a window at most)
    in_.assign(n, {});
    for (uint32_t a = 0; a < n; a++)
        for (const Link& l : links[a])
            if (l.chip >= 0 && uint32_t(l.chip) < n &&
                std::find(in_[l.chip].begin(), in_[l.chip].end(), a) == in_[l.chip].end())
                in_[l.chip].push_back(a);
    // colours: two if the links allow (a breadth-first walk), else the first free colour in chip order
    colour_.assign(n, ~0u);
    bool two = true;
    for (uint32_t st = 0; st < n && two; st++) {
        if (colour_[st] != ~0u) continue;
        colour_[st] = 0;
        std::vector<uint32_t> q{st};
        for (size_t k = 0; k < q.size() && two; k++) {
            const uint32_t u = q[k];
            auto visit = [&](uint32_t v) {
                if (colour_[v] == ~0u) colour_[v] = 1 - colour_[u], q.push_back(v);
                else if (colour_[v] == colour_[u]) two = false;
            };
            for (uint32_t v : in_[u]) visit(v);
            for (uint32_t v = 0; v < n; v++)  // (the chips u has a link into)
                if (std::find(in_[v].begin(), in_[v].end(), u) != in_[v].end()) visit(v);
        }
    }
    // the diameter: breadth-first walks along the links (a -> links[a][c].chip) from every chip
    for (uint32_t st = 0; st < n; st++) {
        std::vector<uint32_t> dist(n, ~0u), q{st};
        dist[st] = 0;
        for (size_t k = 0; k < q.size(); k++)
            for (uint32_t v = 0; v < n; v++)
                if (dist[v] == ~0u && std::find(in_[v].begin(), in_[v].end(), q[k]) != in_[v].end())
                    dist[v] = dist[q[k]] + 1, diameter_ = std::max(diameter_, dist[v]), q.push_back(v);
    }
    if (two) {
        n_colours_ = n > 1 ? 2 : 1;
    } else {
        n_colours_ = 1;
        for (uint32_t i = 0; i < n; i++) {
            std::vector<bool> used(n + 1, false);
            for (uint32_t j = 0; j < i; j++) {
                const bool linked = std::find(in_[i].begin(), in_[i].end(), j) != in_[i].end() ||
                                    std::find(in_[j].begin(), in_[j].end(), i) != in_[j].end();
                if (linked) used[colour_[j]] = true;
            }
            uint32_t c = 0;
            while (used[c]) c++;
            colour_[i] = c;
            n_colours_ = std::max(n_colours_, c + 1);
        }
    }
}

namespace {
inline uint64_t now_ns() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count());
}
}  // namespace

// One chip's part of a window, timed (its tag's entry: the last one if the same tag, else a new one).
void System::run_chip(uint32_t i, uint64_t end, uint32_t tid) {
    const uint64_t t0 = now_ns();
    sims[i]->window_end = end - 1;
    sims[i]->tt_table_use(ttab_[tid]);
    struct Own {  // (back to the chip's own table however the run ends: the chip may run outside the system after)
        Sim* s;
        ~Own() { s->tt_table_use(nullptr); }
    } own{sims[i]};
    sims[i]->run(end - 1, nullptr);
    const uint64_t d = now_ns() - t0;
    win_ns_[i] = d;
    auto& tags = prof.tag_ns[i];
    if (tags.empty() || tags.back().first != sims[i]->prof_tag) tags.push_back({sims[i]->prof_tag, 0});
    tags.back().second += d;
}

System::~System() {
    if (c_on_)
        fprintf(stderr,
                "orrery system: calls %llu fallback %llu threads %u chip_runs %llu moves %llu picks %llu pick_ms %.1f "
                "waits %llu wait_s %.2f owner %d fill %llu\n",
                (unsigned long long)c_calls_, (unsigned long long)c_fallback_, threads_, (unsigned long long)chip_runs,
                (unsigned long long)c_moves_, (unsigned long long)c_picks_, c_pick_ns_ / 1e6, (unsigned long long)c_waits_,
                c_wait_ns_ / 1e9, a_owner_now_, (unsigned long long)c_fill_);
    if (eth_log_) fclose(eth_log_);
    quit_ = true;
    gen_++;
    gen_.notify_all();
    for (auto& t : pool_) t.join();
    for (void* t : ttab_) Sim::tt_table_free(t);
}

// The chips of a window, taken one at a time by the threads (the main one too) until none is left.
void System::take_chips(uint32_t tid) {
    const uint32_t nb = uint32_t(blocks_.size());
    for (uint32_t k = 0; k < nb; k++) {
        Block& b = blocks_[(tid + k) % nb];
        for (uint32_t p; (p = b.next++) < b.end;) {
            const uint32_t i = todo_[p];
            try {
                run_chip(i, end_of_[i], tid);
            } catch (const std::exception& e) {
                bool f = false;
                if (failed_.compare_exchange_strong(f, true)) err_ = "chip " + std::to_string(i) + ": " + e.what();
            }
        }
    }
}

void System::worker(uint32_t tid) {
    uint64_t seen = 0;
    for (;;) {
        gen_.wait(seen);
        seen = gen_.load();
        if (quit_) return;
        if (a_mode_) async_loop(tid);
        else take_chips(tid);
        if (--busy_ == 0) busy_.notify_all();
    }
}

void System::run_window(uint64_t end) {
    end_ = end;
    todo_.resize(sims.size());
    for (uint32_t i = 0; i < sims.size(); i++) todo_[i] = i, end_of_[i] = end;
    run_set();
    for (uint32_t i = 0; i < sims.size(); i++) clk_[i] = end;
    handover();
}

void System::run_set() {
    const uint64_t w0 = now_ns();
    if (pool_.empty()) {
        for (uint32_t i : todo_) {
            try {
                run_chip(i, end_of_[i], 0);
            } catch (const std::exception& e) {
                throw Error("chip " + std::to_string(i) + ": " + e.what());
            }
        }
    } else {
        const uint32_t n = uint32_t(todo_.size()), nb = uint32_t(blocks_.size());
        for (uint32_t k = 0; k < nb; k++) {
            blocks_[k].next = uint32_t(uint64_t(k) * n / nb);
            blocks_[k].end = uint32_t(uint64_t(k + 1) * n / nb);
        }
        busy_ = uint32_t(pool_.size());
        gen_++;
        gen_.notify_all();
        take_chips(0);
        for (uint32_t b; (b = busy_.load()) != 0;) busy_.wait(b);
        if (failed_) {
            failed_ = false;
            throw Error(err_);
        }
    }
    const uint64_t w1 = now_ns();
    prof.window_ns += w1 - w0;
    uint64_t mx = 0;
    for (uint32_t i : todo_) {
        prof.chips_ns += win_ns_[i];
        prof.chip_ns[i] += win_ns_[i];
        mx = std::max(mx, win_ns_[i]);
        win_ns_[i] = 0;
    }
    prof.chip_max_ns += mx;
}

// Hands over what the chips of todo_ sent: in (landing time, sending chip, its tile, the tile's order), whatever the
// threads did. Each lands no earlier than its receiver's clock (the windows' end, or run_async's horizon rule).
void System::handover() {
    const uint64_t w1 = now_ns();
    struct Out {
        uint64_t t;
        uint32_t chip;
        Sim::EthMsg* m;
    };
    std::vector<Out> out;
    for (uint32_t i : todo_)
        for (auto& m : sims[i]->eth_out) out.push_back({m.t, i, &m});
    std::sort(out.begin(), out.end(), [](const Out& a, const Out& b) {
        return a.t != b.t ? a.t < b.t : a.chip != b.chip ? a.chip < b.chip : a.m->tile != b.m->tile ? a.m->tile < b.m->tile
                                                                                                     : a.m->seq < b.m->seq;
    });
    for (const Out& o : out) {
        Sim& from = *sims[o.chip];
        const uint32_t chan = o.m->tile - from.chip.n_tensix;
        if (drop_unlinked && (chan >= links[o.chip].size() || links[o.chip][chan].chip < 0)) {
            dropped++;  // (a part of a system: the cable's other end is not simulated)
            continue;
        }
        ORRERY_CHECK(chan < links[o.chip].size() && links[o.chip][chan].chip >= 0,
                   "chip %u sends on Ethernet channel %u, which has no link", o.chip, chan);
        const Link& l = links[o.chip][chan];
        ORRERY_CHECK(o.t >= clk_[l.chip], "a message from chip %u lands at %llu on chip %d, which has run to %llu", o.chip,
                   (unsigned long long)o.t, l.chip, (unsigned long long)clk_[l.chip]);
        Sim& to = *sims[l.chip];
        Tile* dst = to.chip.eth_tile(uint32_t(l.chan));
        ORRERY_CHECK(dst != nullptr, "chip %d has no Ethernet channel %d", l.chip, l.chan);
        to.eth_inject(dst->id, *o.m, o.chip);
        messages++;
        if (msg_log_on) {
            const size_t n = sims.size();
            if (msg_log_last.size() != n * n) msg_log_last.assign(n * n, 0);
            uint64_t& last = msg_log_last[size_t(o.chip) * n + uint32_t(l.chip)];
            if (!last || o.t >= last - 1 + msg_log_gap) {
                last = o.t + 1;
                if (msg_log.size() < msg_log_cap) msg_log.push_back({o.t, o.chip, uint32_t(l.chip)});
                else msg_log_lost++;
            }
        }
        if (eth_log_) {  // (land, from chip, its tile, its seq, sent, to chip, to chan, reg, addr, value, bytes, sum)
            uint64_t sum = 0;
            for (uint8_t b : o.m->data) sum = sum * 131 + b;
            fprintf(eth_log_, "%llu %u %u %llu %llu %d %d %u %x %x %zu %llx\n", (unsigned long long)o.t, o.chip,
                    o.m->tile, (unsigned long long)o.m->seq, (unsigned long long)o.m->sent, l.chip, l.chan,
                    unsigned(o.m->reg), o.m->addr, o.m->value, o.m->data.size(), (unsigned long long)sum);
        }
    }
    for (uint32_t i : todo_) sims[i]->eth_out.clear();
    prof.handover_ns += now_ns() - w1;
}

uint64_t System::run(uint64_t until, const std::function<bool()>& stop) {
    level();
    while (now < until) {
        const uint64_t s0 = now_ns();
        uint64_t next = ~0ull;
        for (Sim* s : sims) next = std::min(next, s->next_event());
        prof.scan_ns += now_ns() - s0;
        if (next == ~0ull) break;  // nothing left anywhere (every message has landed: they are events)
        if (next > now) {  // nothing happens before `next` on any chip: skip to it
            now = next;
            skips++;
        }
        if (now >= until) break;
        const uint64_t end = std::min(now + window, until);
        run_window(end);
        now = end;
        windows++;
        if (stop) {
            const uint64_t t0 = now_ns();
            const bool st = stop();
            prof.stop_ns += now_ns() - t0;
            if (st) break;
        }
    }
    for (Sim* s : sims) s->window_end = ~0ull;
    return now;
}

void System::set_now(uint64_t t) {
    level();
    now = std::max(now, t);
    for (Sim* sim : sims) {
        ORRERY_CHECK(sim->next_event() >= now, "set_now: a chip has an event before %llu", (unsigned long long)now);
        sim->advance_to(now);
    }
}

void System::level() {
    if (!uneven_) return;
    const uint64_t to = *std::max_element(clk_.begin(), clk_.end());
    run_async_(to, nullptr, false);
    ORRERY_CHECK(!uneven_ && now == to, "level: the chips did not come together at %llu", (unsigned long long)to);
}

void System::level_to(uint64_t t) {
    const uint64_t hi = uneven_ ? *std::max_element(clk_.begin(), clk_.end()) : now;
    if (t <= hi) return level();
    run_async_(t, nullptr, false);
    ORRERY_CHECK(!uneven_ && now == t, "level_to: the chips did not come together at %llu", (unsigned long long)t);
}

bool System::async_path() const {
    return async_on && !msg_log_on && !eth_log_ && sims.size() >= 2 &&
           std::none_of(sims.begin(), sims.end(), [](Sim* s) { return s->order_broken; });
}

uint64_t System::run_async(uint64_t until, const std::function<bool(uint32_t)>& chip_stop) {
    if (!async_path()) {
        std::function<bool()> stop = nullptr;
        if (chip_stop) stop = [&] {
            bool st = false;
            for (uint32_t i = 0; i < sims.size(); i++) st |= chip_stop(i);
            return st;
        };
        return run(until, stop);
    }
    return run_async_(until, chip_stop, true);
}

namespace {
inline uint64_t sat_add(uint64_t a, uint64_t b) { return a > ~0ull - b ? ~0ull : a + b; }
}  // namespace

// The ready chip with the longest stretch. Each chip j's earliest send S_j: a running chip's clock (it may send from
// its run's start on: what it sends reaches the in-boxes when it ends); else max(clock_j, min(its next event or
// in-box message, min over the chips k with a link into j of S_k + window)), from above to the fixed point (the earliest
// time anything can happen on j: a message reaches it no sooner than a link's latency after its sender could send).
// Chip i's horizon: min(until, min over the chips j with a link into it of S_j + window). A message chip j sends at
// s >= S_j lands at s + latency >= the horizon of every chip it can reach: all that lands before a horizon is in the
// receiver's in-box when it starts.
int32_t System::async_pick(uint64_t want, uint32_t tid) {
    const uint32_t n = uint32_t(sims.size());
    std::vector<uint64_t>& nx = nx_;
    for (uint32_t j = 0; j < n; j++) {
        if (running_[j]) {
            s_[j] = clk_[j];
            continue;
        }
        uint64_t e = sims[j]->next_event();
        for (const Inbox& b : inbox_[j]) e = std::min(e, b.m.t);
        nx[j] = e;
        s_[j] = std::max(clk_[j], e);
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (uint32_t j = 0; j < n; j++) {
            if (running_[j]) continue;
            uint64_t m = nx[j];
            for (uint32_t k : in_[j]) m = std::min(m, sat_add(s_[k], window));
            const uint64_t v = std::max(clk_[j], m);
            if (v < s_[j]) s_[j] = v, changed = true;
        }
    }
    // (no chip runs past the earliest send + lead(): see lead())
    const uint64_t cap = sat_add(*std::min_element(s_.begin(), s_.end()), lead());
    int32_t best = -1, any = -1, own = -1, fil = -1, ofil = -1;
    uint64_t best_h = 0, any_h = 0, own_h = 0, fil_h = 0, ofil_h = 0;
    // (thread tid's block of chips, as take_chips's blocks: [tid * n / threads, (tid + 1) * n / threads))
    const uint32_t lo_own = uint32_t(uint64_t(tid) * n / threads_), hi_own = uint32_t(uint64_t(tid + 1) * n / threads_);
    const bool step = a_step_;
    const int owner_rule = a_owner_now_;
    auto better = [&](uint32_t i, uint64_t h, int32_t cur, uint64_t cur_h) {
        if (cur < 0) return true;
        const uint64_t st = h - clk_[i], cst = cur_h - clk_[cur];
        if (step && clk_[i] != clk_[cur]) return clk_[i] < clk_[cur];  // (the step form: the earliest chip first)
        if (st != cst) return st > cst;
        if (clk_[i] != clk_[cur]) return clk_[i] < clk_[cur];
        if (colour_[i] != colour_[cur]) return colour_[i] < colour_[cur];
        return false;  // (the lower index: chips are looked at in order)
    };
    for (uint32_t i = 0; i < n; i++) {
        if (running_[i] || clk_[i] >= a_until_) continue;
        // (a run covers at most two windows past the chip's next event: a dispatcher's chip takes no more programs
        // between two stops than in the windows' few, and its caller tops its queue up in time)
        uint64_t h = std::min({a_until_, sat_add(std::max(clk_[i], nx[i]), (step ? 1 : 2) * window), cap});
        for (uint32_t j : in_[i]) h = std::min(h, sat_add(s_[j], window));
        if (h <= clk_[i]) continue;
        if (better(i, h, any, any_h)) any = int32_t(i), any_h = h;
        // (the owner rule: another thread's chip only while that thread runs one; the fallback below stays global)
        if (owner_rule && owner_[i] >= 0 && owner_[i] != int32_t(tid) && (owner_rule == 2 || tchip_[owner_[i]] < 0))
            continue;  // (2: never another's, but for the fallback)
        const bool home = a_home_ && i >= lo_own && i < hi_own;
        if (a_fill_) {  // (the fill rule's choice: the longest stretch however short, the owner rule kept, own first)
            if (better(i, h, fil, fil_h)) fil = int32_t(i), fil_h = h;
            if (home && better(i, h, ofil, ofil_h)) ofil = int32_t(i), ofil_h = h;
        }
        if ((h - clk_[i] >= want || h == a_until_) && better(i, h, best, best_h)) best = int32_t(i), best_h = h;
        if (home && (h - clk_[i] >= want || h == a_until_) && better(i, h, own, own_h)) own = int32_t(i), own_h = h;
    }
    if (own >= 0) best = own, best_h = own_h;  // (one of the thread's own chips first)
    if (best < 0 && n_running_ == 0) best = any, best_h = any_h, c_fallback_++;  // (nothing running: the longest there is)
    // (a_fill_: a thread that would wait takes the longest stretch there is too, under the owner rule, its own block's
    // first: a stretch of want_x4 is a preference, not a condition)
    else if (best < 0 && a_fill_ && (ofil >= 0 || fil >= 0))
        best = ofil >= 0 ? ofil : fil, best_h = ofil >= 0 ? ofil_h : fil_h, c_fill_++;
    if (best >= 0) end_of_[best] = best_h;
    return best;
}

// A thread's part of run_async_: take a ready chip, give it its in-box, run it to its horizon, hand what it sent to
// its receivers' in-boxes; until every chip is at `until`, a stop, nothing left anywhere, or an error.
void System::async_loop(uint32_t tid) {
    const uint32_t n = uint32_t(sims.size());
    std::unique_lock<std::mutex> lk(amu_);
    for (;;) {
        if (a_quit_) return;
        bool finished = !a_stop_ && !failed_;
        if (finished)
            for (uint32_t i = 0; i < n && finished; i++) finished = clk_[i] >= a_until_;
        if (!finished && a_idle_stops_ && n_running_ == 0 && !a_stop_ && !failed_) {
            bool any = false;  // (nothing left anywhere: no events, no messages on the way; as run())
            for (uint32_t i = 0; i < n && !any; i++) any = sims[i]->next_event() != ~0ull || !inbox_[i].empty();
            finished = !any;
        }
        if (finished || ((a_stop_ || failed_) && n_running_ == 0)) {
            a_quit_ = true;
            acv_.notify_all();
            return;
        }
        int32_t pick = -1;
        if (!a_stop_ && !failed_) {
            const uint64_t p0 = c_on_ ? now_ns() : 0;
            pick = async_pick(a_want_, tid);
            if (c_on_) c_pick_ns_ += now_ns() - p0;
            c_picks_++;
        }
        if (pick < 0) {
            const uint64_t w0 = c_on_ ? now_ns() : 0;
            acv_.wait(lk);
            if (c_on_) c_wait_ns_ += now_ns() - w0;
            c_waits_++;
            continue;
        }
        const uint32_t i = uint32_t(pick);
        const uint64_t end = end_of_[i];
        running_[i] = 1;
        n_running_++;
        tchip_[tid] = int32_t(i);
        if (last_tid_[i] >= 0 && last_tid_[i] != int32_t(tid)) c_moves_++;
        last_tid_[i] = int32_t(tid);
        uint64_t base = cp_ns_[i];
        for (uint32_t j : in_[i])
            if (!running_[j]) base = std::max(base, cp_ns_[j]);
        std::vector<Inbox> box;
        box.swap(inbox_[i]);
        chip_runs++;
        lk.unlock();
        bool ok = true;
        try {
            // (in (landing time, sending chip, its tile, the tile's order), as the windows hand them over)
            std::sort(box.begin(), box.end(), [](const Inbox& a, const Inbox& b) {
                return a.m.t != b.m.t ? a.m.t < b.m.t : a.from != b.from ? a.from < b.from
                       : a.m.tile != b.m.tile ? a.m.tile < b.m.tile : a.m.seq < b.m.seq;
            });
            for (const Inbox& b : box) {
                ORRERY_CHECK(b.m.t >= clk_[i], "a message from chip %u lands at %llu on chip %u, which has run to %llu",
                           b.from, (unsigned long long)b.m.t, i, (unsigned long long)clk_[i]);
                Tile* dst = sims[i]->chip.eth_tile(uint32_t(links[b.from][b.m.tile - sims[b.from]->chip.n_tensix].chan));
                sims[i]->eth_inject(dst->id, b.m, b.from);
            }
            run_chip(i, end, tid);
        } catch (const std::exception& e) {
            ok = false;
            lk.lock();
            if (!failed_) err_ = "chip " + std::to_string(i) + ": " + e.what();
            failed_ = true;
        }
        if (ok) lk.lock();
        const uint64_t d = win_ns_[i];
        prof.chips_ns += d;
        prof.chip_ns[i] += d;
        win_ns_[i] = 0;
        cp_ns_[i] = base + d;
        clk_[i] = end;
        running_[i] = 0;
        n_running_--;
        tchip_[tid] = -1;
        if (ok) {
            Sim& from = *sims[i];
            for (Sim::EthMsg& m : from.eth_out) {
                const uint32_t chan = m.tile - from.chip.n_tensix;
                if (drop_unlinked && (chan >= links[i].size() || links[i][chan].chip < 0)) {
                    dropped++;
                    continue;
                }
                if (chan >= links[i].size() || links[i][chan].chip < 0) {
                    if (!failed_) err_ = "chip " + std::to_string(i) + " sends on Ethernet channel " +
                                         std::to_string(chan) + ", which has no link";
                    failed_ = true;
                    break;
                }
                const Link& l = links[i][chan];
                if (!sims[l.chip]->chip.eth_tile(uint32_t(l.chan))) {
                    if (!failed_) err_ = "chip " + std::to_string(l.chip) + " has no Ethernet channel " +
                                         std::to_string(l.chan);
                    failed_ = true;
                    break;
                }
                messages++;
                inbox_[l.chip].push_back({i, std::move(m)});
            }
            from.eth_out.clear();
            if (*a_chip_stop_ && (*a_chip_stop_)(i)) a_stop_ = true;
        }
        acv_.notify_all();
    }
}

uint64_t System::run_async_(uint64_t until, const std::function<bool(uint32_t)>& chip_stop, bool idle_stops) {
    const uint32_t n = uint32_t(sims.size());
    if (!uneven_) std::fill(clk_.begin(), clk_.end(), now);
    if (inbox_.size() != n) inbox_.assign(n, {});
    running_.assign(n, 0);
    cp_ns_.assign(n, 0);
    owner_.assign(n, -1);
    for (uint32_t t = 0; t < threads_; t++)
        for (uint32_t i = uint32_t(uint64_t(t) * n / threads_); i < uint32_t(uint64_t(t + 1) * n / threads_); i++)
            owner_[i] = int32_t(t);
    if (last_tid_.size() != n) last_tid_.assign(n, -1);
    std::fill(tchip_.begin(), tchip_.end(), -1);
    n_running_ = 0;
    a_stop_ = false;
    a_quit_ = false;
    a_idle_stops_ = idle_stops;
    a_until_ = until;
    a_chip_stop_ = &chip_stop;
    int sm = step_mode;
    if (sm < 0)
        if (const char* e = getenv("ORRERY_SYS_STEP"); e && *e) sm = atoi(e);
    a_step_ = sm < 0 ? uint64_t(threads_) * 8 >= uint64_t(n) * 3 : sm != 0;
    // (auto: with a chip a block, i.e. as many threads as chips; with two chips a block the rule moved few runs and
    // cost +0.9 % CPU at 16 threads on 32 chips)
    a_owner_now_ = a_owner_ < 0 ? (a_step_ && threads_ >= n ? 1 : 0) : a_owner_;
    uint32_t want = want_x4;
    if (!want) {
        if (const char* w = getenv("ORRERY_SYS_WANT"); w && *w) want = uint32_t(atoi(w));
        if (!want) want = a_step_ ? 2 : threads_ * n_colours_ <= n ? 8 : 4;
    }
    a_want_ = window * want / 4;
    if (const char* e = getenv("ORRERY_SYS_HOME"); e && *e) a_home_ = atoi(e) != 0;
    if (const char* e = getenv("ORRERY_SYS_FILL"); e && *e) a_fill_ = atoi(e) != 0;
    c_calls_++;
    const uint64_t w0 = now_ns();
    if (!pool_.empty()) {
        a_mode_ = true;
        busy_ = uint32_t(pool_.size());
        gen_++;
        gen_.notify_all();
    }
    async_loop(0);
    if (!pool_.empty()) {
        for (uint32_t b; (b = busy_.load()) != 0;) busy_.wait(b);
        a_mode_ = false;
    }
    prof.window_ns += now_ns() - w0;
    prof.chip_max_ns += *std::max_element(cp_ns_.begin(), cp_ns_.end());
    if (failed_) {
        failed_ = false;
        throw Error(err_);
    }
    const uint64_t lo = *std::min_element(clk_.begin(), clk_.end());
    const uint64_t hi = *std::max_element(clk_.begin(), clk_.end());
    // (windows: the cycles the system's now moved, in windows; the stops in between depend on the threads, the sum
    // to a leveled end does not: chip_runs counts the runs)
    async_cycles_ += lo - now;
    windows += async_cycles_ / window - async_windows_;
    async_windows_ = async_cycles_ / window;
    now = lo;
    uneven_ = lo != hi;
    for (Sim* s : sims) s->window_end = ~0ull;
    return now;
}

}  // namespace orrery
