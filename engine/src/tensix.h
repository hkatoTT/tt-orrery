// SPDX-License-Identifier: Apache-2.0
// orrery: the Tensix coprocessor of one tile, as far as control goes.
//
// Front end (ported from ttsim src/tensix.cpp, see NOTICE): the per-thread instruction FIFOs, the
// MOP expander and the REPLAY buffer, which turn what the TRISCs push into the instruction stream
// each thread executes. The back end (which instructions wait on which, and how long each takes)
// is orrery's own and lives in the timing engine (Sim::tt_execute); no tile data is computed.
//
// When a push stalls is orrery's own too (ttsim stalls a push while its expanders are busy or 29
// expanded instructions wait, which holds a packer TRISC for the whole matmul where the device's
// TRISC2 returns from its kernel in ~500 cycles): what a TRISC pushes waits in its thread's MOP
// buffer (mop_buffer entries, a MOP or REPLAY one entry) until the expander moves it into the
// gate FIFO (gate_fifo expanded instructions) in front of the Wait Gate; a push stalls while the
// MOP buffer is full. orrery expands at once into one FIFO and works out from it which raw entry
// sits where (each instruction carries the number of the push it came from).
#pragma once
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <iterator>
#include <vector>

namespace orrery {

// A FIFO in one array (a power-of-two ring that doubles when full): a std::deque without its blocks (front / back /
// [i] and the binary searches over it are one masked index).
template <class T>
struct Ring {
    std::vector<T> b = std::vector<T>(64);
    uint32_t h = 0, n = 0, m = 63;  // m: b.size() - 1 (kept, so an index is one mask without the vector's size)
    size_t size() const { return n; }
    bool empty() const { return n == 0; }
    T& operator[](size_t i) { return b.data()[(h + i) & m]; }
    const T& operator[](size_t i) const { return b.data()[(h + i) & m]; }
    T& front() { return b.data()[h]; }
    const T& front() const { return b.data()[h]; }
    T& back() { return (*this)[n - 1]; }
    const T& back() const { return (*this)[n - 1]; }
    void push_back(const T& v) {
        if (n == m + 1) [[unlikely]] grow(b.size() * 2);
        b.data()[(h + n) & m] = v;
        n++;
    }
    void pop_front() {
        h = (h + 1) & m;
        n--;
    }
    // k at once (k <= size()): the same as k pop_front()
    void pop_front_n(uint32_t k) {
        h = (h + k) & m;
        n -= k;
    }
    // k at once, first + i * step (i < k), with room for them (reserve_more): the same as k push_back. In at most two
    // runs of the array (its end, then its start), so that the stores need no mask
    void push_seq(T first, T step, uint32_t k) {
        T* d = b.data();
        const uint32_t p = (h + n) & m, k1 = std::min<uint32_t>(k, m + 1 - p);
        for (uint32_t i = 0; i < k1; i++) d[p + i] = first + T(i) * step;
        for (uint32_t i = k1; i < k; i++) d[i - k1] = first + T(i) * step;
        n += k;
    }
    // k at once from src, with room for them (reserve_more): the same as k push_back, in at most two runs of the array
    void push_n(const T* src, uint32_t k) {
        T* d = b.data();
        const uint32_t p = (h + n) & m, k1 = std::min<uint32_t>(k, m + 1 - p);
        std::copy(src, src + k1, d + p);
        std::copy(src + k1, src + k, d);
        n += k;
    }
    // room for k more without growing on the way (the same contents as growing at the push that needs it)
    void reserve_more(uint32_t k) {
        if (n + k <= m + 1) return;
        size_t cap = b.size();
        while (cap < size_t(n) + k) cap *= 2;
        grow(cap);
    }
    void grow(size_t cap) {
        std::vector<T> nb(cap);
        for (uint32_t i = 0; i < n; i++) nb[i] = (*this)[i];
        b.swap(nb);
        h = 0;
        m = uint32_t(cap - 1);
    }
    void clear() { h = n = 0; }
    struct It {
        using iterator_category = std::random_access_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = const T*;
        using reference = const T&;
        const Ring* r;
        std::ptrdiff_t i;
        const T& operator*() const { return (*r)[size_t(i)]; }
        const T* operator->() const { return &(*r)[size_t(i)]; }
        const T& operator[](std::ptrdiff_t k) const { return (*r)[size_t(i + k)]; }
        It& operator++() { ++i; return *this; }
        It operator++(int) { It o = *this; ++i; return o; }
        It& operator--() { --i; return *this; }
        It operator--(int) { It o = *this; --i; return o; }
        It& operator+=(std::ptrdiff_t k) { i += k; return *this; }
        It& operator-=(std::ptrdiff_t k) { i -= k; return *this; }
        It operator+(std::ptrdiff_t k) const { return {r, i + k}; }
        It operator-(std::ptrdiff_t k) const { return {r, i - k}; }
        std::ptrdiff_t operator-(const It& o) const { return i - o.i; }
        bool operator==(const It& o) const { return i == o.i; }
        bool operator!=(const It& o) const { return i != o.i; }
        bool operator<(const It& o) const { return i < o.i; }
        bool operator>(const It& o) const { return i > o.i; }
        bool operator<=(const It& o) const { return i <= o.i; }
        bool operator>=(const It& o) const { return i >= o.i; }
    };
    It begin() const { return {this, 0}; }
    It end() const { return {this, std::ptrdiff_t(n)}; }
};

constexpr uint32_t kTtThreads = 3;
constexpr uint32_t kTtFifoSize = 512;  // ttsim's TENSIX_INST_FIFO_SIZE; one entry stays empty
constexpr uint32_t kReplayEntries = 32;

constexpr uint32_t kRawExpands = 0x80000000u;  // a raw entry's number: the push expands to several (MOP, REPLAY)

struct MopState {
    bool busy = false;
    uint32_t inst = 0, zmask = 0, iter = 0, step = 0, raw = 0;
    uint64_t at = 0;  // the push's time and core
    uint32_t who = 0;
    uint32_t cfg[9] = {};
};

// A run of the FIFO's (or the early-issued instructions') push numbers: the push number, how many instructions in a
// row came from it, and where its first instruction is in its stream (fifo_in / ahead_in count every instruction that
// ever entered the FIFO / ahead, mod 2^32: a run's position is that less the front's, which needs no update as the
// front leaves). Consecutive runs of one list have different push numbers (a run is extended while the number stays).
struct PushRun {
    uint32_t first, second, start;
    uint64_t at = 0;    // raw: the push's time and core (tile * 5 + core), its key in the order rule
    uint32_t who = 0;
};

struct TensixFront {
    // One thread's front end, its fields together (a push or an issue reads a dozen of them: one place, not a dozen
    // arrays by thread)
    struct Thr {
        // the thread's instruction FIFO (after MOP and REPLAY expansion, NOPs dropped), and for each instruction the
        // number of the push it came from (| kRawExpands for a MOP or REPLAY)
        Ring<uint32_t> fifo;
        // the push numbers run-length coded, (number, instructions), in FIFO order (a MOP's expansion is one run)
        Ring<PushRun> raw;
        // Instructions the timing engine took out of the FIFO ahead of the cores' time (their issue time is later):
        // until then they still take FIFO room. `now` is the time the occupancy is asked at.
        Ring<uint64_t> ahead;
        Ring<PushRun> ahead_raw;  // run-length coded as `raw`
        uint32_t raw_seq = 0, cur_raw = 0, replay_play_raw = 0;
        uint32_t fifo_in = 0, ahead_in = 0;  // instructions that ever entered fifo / ahead
        uint32_t replay_left = 0, replay_play_left = 0, replay_play_index = 0, replay_index = 0;
        uint32_t mop_buffer = 16;  // timing: Timing::tt_mop_buffer
        uint32_t cur_who = 0, replay_play_who = 0;
        uint64_t cur_at = 0, replay_play_at = 0;  // their pushes' times and cores
        // When the expander (MOP and REPLAY) last went idle, and the MOP expander alone: the time `now` held then (a
        // push's time, or the issue time of the instruction whose leaving made room for the last expanded one). A
        // question asked for an earlier time sees it still expanding (the order rule: an answer is for the asker's
        // time, not for how far the engine has run the thread).
        uint64_t exp_idle_at = 0, mop_idle_at = 0;
        uint64_t pushed = 0;  // instructions that reached the FIFO, for traces and checks
        uint16_t mop_zmask_hi16 = 0;
        bool replay_exec_while_loading = false;
        MopState mop;
        uint32_t mop_cfg[9] = {};
        uint32_t replay_buf[kReplayEntries] = {};
    };
    Thr th_[kTtThreads];
    uint32_t pusher = 0;  // the core pushing now (tile * 5 + core: the caller sets it with now)
    uint32_t gate_fifo = 13;  // timing: Timing::tt_gate_fifo
    uint64_t now = 0;
    // (the ahead times rise: a thread issues in order, each instruction no earlier than the one before, pop checks it;
    // those still waiting at `now` are a suffix)
    size_t ahead_waiting(uint32_t t) const {
        return th_[t].ahead.size() - ahead_le(t, now);
    }
    size_t occupancy(uint32_t t) const { return th_[t].fifo.size() + ahead_waiting(t); }
    // the raw entries waiting in the thread's MOP buffer at `now`
    size_t buffered(uint32_t t) const;
    // The same question as buffered(t) < th_[t].mop_buffer without walking: with the instructions counted from the front of
    // `ahead` (all of it, then the FIFO) and a push starting where the push number changes (or at the front), let q
    // be where the mop_buffer-th push from the back starts: fewer than mop_buffer pushes wait past position x exactly
    // when x > q, or x == q and that push expands (it is the one in the expander). push_threshold is that least x
    // (INT64_MIN: fewer pushes than mop_buffer in all). Every run starts a push but the first raw run when it continues
    // the last early-issued one, so q is one run's position (PushRun::start).
    // buffered(t) < th_[t].mop_buffer  <=>  ahead_le(t, now) + gate_fifo >= push_threshold(t)   (gate_fifo >= 1)
    //                              <=>  ahead_issued(t, push_threshold(t) - gate_fifo, now)
    int64_t push_threshold(uint32_t t) const;
    // whether at least k early-issued instructions have issued by time `at` (their issue times rise: the k-th has)
    bool ahead_issued(uint32_t t, int64_t k, uint64_t at) const {
        return k <= 0 || (k <= int64_t(th_[t].ahead.size()) && th_[t].ahead[size_t(k - 1)] <= at);
    }
    // the early-issued instructions issued by time `at` (a prefix: their issue times rise)
    size_t ahead_le(uint32_t t, uint64_t at) const {
        const auto& a = th_[t].ahead;
        if (a.empty() || a.front() > at) return 0;
        return size_t(std::upper_bound(a.begin(), a.end(), at) - a.begin());
    }
    // For asking buffered() at several times without walking the buffer each time: the waiting pushes with every
    // early-issued instruction still in (all of `ahead`), as the positions where a new push starts (instructions
    // from the front) and whether that push expands (MOP / REPLAY), into `starts` (cleared first).
    void push_starts(uint32_t t, std::vector<std::pair<uint32_t, bool>>& starts) const;
    // buffered() once the first d early-issued instructions have issued, from push_starts' list (the same count)
    static size_t buffered_after(const std::vector<std::pair<uint32_t, bool>>& starts, size_t d, uint32_t gate_fifo);
    // the front instruction leaves the FIFO, issued at `issued`: it keeps its room until then (every instruction, so the
    // room at a time does not depend on what else was pending when the engine issued it; drop_ahead forgets the ones
    // issued by a time no question is asked before any more)
    void pop(uint32_t t, uint64_t issued);
    void drop_ahead(uint32_t t, uint64_t upto) {
        Ring<uint64_t>& a = th_[t].ahead;
        if (a.size() > 8 && a[8] <= upto) {  // (many: the issue times rise, so how many is a binary search)
            uint32_t k = uint32_t(ahead_le(t, upto));
            a.pop_front_n(k);
            Ring<PushRun>& r = th_[t].ahead_raw;
            while (k) {
                PushRun& f = r.front();
                if (f.second <= k) {
                    k -= f.second;
                    r.pop_front();
                } else {
                    f.second -= k;
                    k = 0;
                }
            }
            return;
        }
        while (!a.empty() && a.front() <= upto) {
            a.pop_front();
            if (--th_[t].ahead_raw.front().second == 0) th_[t].ahead_raw.pop_front();
        }
    }

    // whether the expander has instructions left to move (the engine's state: they move as room frees)
    bool expanding(uint32_t t) const { return th_[t].mop.busy || th_[t].replay_play_left; }
    // the same at `now`: still expanding, or it went idle later than `now`
    bool expanding_now(uint32_t t) const { return expanding(t) || th_[t].exp_idle_at > now; }
    bool can_push(uint32_t t, bool bypass_mop) const;
    // at most how many instructions a push of `inst` adds to the FIFO (a MOP's expansion, a REPLAY's playback)
    uint32_t push_adds(uint32_t t, uint32_t inst, bool bypass_mop) const;
    void push(uint32_t t, uint32_t inst, bool bypass_mop);
    // moves expanded instructions into the FIFO while it has room (call after the back end pops)
    void frontend_step(uint32_t t);
    bool thread_empty(uint32_t t) const { return !expanding_now(t) && occupancy(t) == 0; }
    bool mop_idle(uint32_t t) const { return !th_[t].mop.busy && th_[t].mop_idle_at <= now; }

private:
    void frontend_fill(uint32_t t);
    void push_fifo(uint32_t t, uint32_t inst);
    void replay_expander(uint32_t t, uint32_t inst);
    void mop_ingest(uint32_t t, uint32_t inst);
    bool mop_next(uint32_t t, uint32_t* inst);
};

}  // namespace orrery
