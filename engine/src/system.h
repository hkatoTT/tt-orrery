// SPDX-License-Identifier: Apache-2.0
// orrery: several chips joined by Ethernet links (orrery's own).
//
// Each chip keeps its own timing engine (Sim). Chips touch each other only through their Ethernet links, and what
// one sends lands on the other no sooner than the link's latency. So the system runs in windows no longer than the
// shortest latency: within a window every chip runs on its own (on threads, if asked), no core of any chip makes a
// shared access past the window's end, and at the end the messages sent are handed to their receivers in (landing
// time, sending chip, sending order). The result does not depend on the threads or their scheduling.
// The links are data: [chip][channel] -> the chip and channel at the other end (the system file, or the capture's
// system.json); nothing here knows a mesh's shape.
//
// Per-chip horizons (run_async, ORRERY_SYS_ASYNC=0: off): a dispatcher's run need not keep the chips together. Each
// chip has its own clock (the time it has run to), and runs on to its horizon: the earliest time a message from any
// chip linked to it could land, S_j + window over the chips j with a link into it, where S_j is the earliest time j
// could send (no earlier than its clock, nor than its next event or a message that could reach it first). Every
// message landing before the horizon has then been sent and handed over, so each chip runs exactly as in the windows
// (its run depends only on the messages it is given, each before its clock passes the landing time, and their keys
// order them). The chips run by colours (no two linked chips share one): a colour's chips run while the others wait,
// so on a mesh of two colours (a torus of even sides) each run covers two link latencies instead of one window: half
// the switches between chips, whose caches have gone cold meanwhile. No barrier: a chip runs as soon as the chips
// linked to it allow its horizon (each thread takes the ready chip with the longest stretch to run, one of its own
// block of chips first: see a_home_), and what it sent waits in its receivers' in-boxes until they next run. With
// many threads per chip the colours' turns bound the run from below (half the chips at a time); the step form
// (step_mode) then runs every chip a window at a time, the earliest first.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "sim.h"

namespace orrery {

struct System {
    struct Link {
        int32_t chip = -1, chan = -1;
    };
    System(std::vector<Sim*> sims, std::vector<std::vector<Link>> links, uint64_t window, uint32_t threads);
    ~System();
    // Runs every chip until `until` (cycles), nothing is left to do, or stop() returns true after a window.
    uint64_t run(uint64_t until, const std::function<bool()>& stop);
    // The same by per-chip horizons (see above). chip_stop(i) is asked right after each run of chip i (no other chip's
    // state may be read there: they may be running; calls are serialized): true stops the system once the runs under
    // way end. The chips may end at different times (now: the earliest), as a dispatcher's run allows (the caller only
    // queues programs between two calls). level() first, for anything the host does at one time. With the message or
    // Ethernet log on, one chip, or a chip whose result depends on its runs' ends (Sim::order_broken: a dispatcher
    // without dispatch_late_defer): run() (chip_stop asked for every chip after each window).
    uint64_t run_async(uint64_t until, const std::function<bool(uint32_t)>& chip_stop);
    // Every chip on to the latest chip's clock (nothing if they are together): run(), set_now and the host's waits do
    // it first.
    void level();
    // Every chip on to t, no earlier than the latest chip's clock (as level() when t is not past it). A run's end the
    // caller decides from simulated times only (a dispatcher's last DONE + lead()): where the chips are when a run of
    // run_async stops depends on the threads, so leveling to the latest clock would not.
    void level_to(uint64_t t);
    // run_async keeps every chip's clock within lead() of the earliest time any chip could send (a cap on each run's
    // horizon): (the link graph's diameter + 2) windows, never less than the horizons give on a connected system, and
    // a bound for chips with no links between them. So when the run stops after the last chip's last event at T (its
    // DONE, say), no chip has run past T + lead(), whatever the threads did.
    uint64_t lead() const { return (uint64_t(diameter_) + 2) * window; }
    // run_async takes the windows' path (run()) for this system now (see run_async)
    bool async_path() const;
    bool uneven() const { return uneven_; }
    uint64_t clock(uint32_t i) const { return uneven_ ? clk_[i] : now; }  // the time chip i has run to
    // The system's clock to t for a host action (every chip together there; t no earlier than now)
    void set_now(uint64_t t);
    bool async_on = true;    // ORRERY_SYS_ASYNC (default 1)
    uint64_t chip_runs = 0;  // run_async's runs of a chip
    // run_async takes a chip once its stretch (horizon - clock) is at least want_x4 / 4 windows (or reaches `until`),
    // or else the longest there is (a_fill_, ORRERY_SYS_FILL=1: off by default; else only when no chip ran)
    // (ORRERY_SYS_WANT, quarters of a window; default 8: two windows with at most half the chips' worth of threads, else 4)
    uint32_t want_x4 = 0;
    // run_async's step form (ORRERY_SYS_STEP: 0 off, 1 on, unset auto = on when threads_ * 8 >= chips * 3): with many
    // threads per chip, each run covers at most one window past the chip's next event and the earliest chip goes
    // first, so every chip steps a window once its neighbours have (barriers between neighbours only, not the whole
    // system's: no thread waits for the slowest chip of a window it does not touch). Otherwise two windows and the
    // longest stretch first (the colours take turns: fewer, longer runs, at most half the chips at a time, which
    // bounds the run from below once threads are many). Which chip runs when changes no value (the horizon rule).
    int step_mode = -1;
    uint32_t colours() const { return n_colours_; }

    std::vector<Sim*> sims;
    std::vector<std::vector<Link>> links;
    uint64_t window;
    uint64_t now = 0;
    uint64_t windows = 0, skips = 0, messages = 0;
    bool drop_unlinked = false;  // messages on a channel with no link are dropped (a part of a system), not an error
    uint64_t dropped = 0;
    // The message log (off unless asked; nothing simulated depends on it): which chip sent to which and when (the
    // landing time), thinned to one entry a (sender, receiver) pair per msg_log_gap cycles, at most msg_log_cap
    // entries kept (the rest counted in msg_log_lost). orrery/approx.py reads it to find which chips an op ties.
    struct MsgRec {
        uint64_t t;
        uint32_t from, to;
    };
    bool msg_log_on = false;
    uint64_t msg_log_gap = 1000;
    size_t msg_log_cap = 1u << 20;
    uint64_t msg_log_lost = 0;
    std::vector<MsgRec> msg_log;
    std::vector<uint64_t> msg_log_last;  // [from * n + to]: the last logged time + 1 (0: none)
    // Where the wall time goes (steady clock, ns; always kept, nothing simulated depends on it): the windows (from
    // their start to the last chip's end), the chips' runs summed, each window's slowest chip summed (the critical
    // path at unlimited threads), the hand-over of the messages, the scan for the next event, the stop() calls; per
    // chip its runs; per chip and launch tag (Sim::prof_tag, the dispatcher's program; -1 none) its runs.
    struct Prof {
        uint64_t window_ns = 0, chips_ns = 0, chip_max_ns = 0, handover_ns = 0, scan_ns = 0, stop_ns = 0;
        std::vector<uint64_t> chip_ns;
        std::vector<std::vector<std::pair<int64_t, uint64_t>>> tag_ns;  // per chip: (tag, ns), the last tag last
    } prof;

private:
    void run_window(uint64_t end);
    // the chips of todo_, each to its end_of_ (exclusive), on the threads; then what they sent handed over
    void run_set();
    void handover();
    uint64_t run_async_(uint64_t until, const std::function<bool(uint32_t)>& chip_stop, bool idle_stops);
    void async_loop(uint32_t tid);
    int32_t async_pick(uint64_t want, uint32_t tid);  // (under amu_) the ready chip for thread tid to run next, or -1
    void worker(uint32_t tid);
    // the chips of a window: thread k first takes the chips of its own block (k * n / T .. (k + 1) * n / T - 1, the
    // same ones every window: their state stays in its core's caches), then helps the other blocks. A chip's run in a
    // window does not depend on the thread that runs it.
    void take_chips(uint32_t tid);
    uint32_t threads_;
    std::vector<std::thread> pool_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<uint32_t> busy_{0};
    struct alignas(64) Block {
        std::atomic<uint32_t> next{0};
        uint32_t end = 0;
    };
    std::vector<Block> blocks_;
    std::atomic<bool> quit_{false};
    uint64_t end_ = 0;
    std::string err_;
    std::atomic<bool> failed_{false};
    std::vector<uint64_t> win_ns_;  // this window's run of each chip
    std::vector<uint32_t> todo_;     // the chips of this window / colour's run
    std::vector<uint64_t> end_of_;   // per chip the end (exclusive) of its run in it
    std::vector<uint64_t> clk_;      // per chip its clock (run_async; when !uneven_ every chip is at now)
    std::vector<uint64_t> s_, nx_;   // per chip the earliest time it could send, its next event (async_pick's scratch)
    // run_async's shared state (amu_): per chip running or not, its in-box (what finished chips sent it: (sending
    // chip, message)), its critical path (ns: the runs it waited for and its own); the runs under way; the stop
    struct Inbox {
        uint32_t from;
        Sim::EthMsg m;
    };
    std::vector<std::vector<Inbox>> inbox_;
    std::vector<char> running_;
    std::vector<uint64_t> cp_ns_;
    uint32_t n_running_ = 0;
    bool a_stop_ = false, a_idle_stops_ = false, a_quit_ = false;
    uint64_t a_until_ = 0, a_want_ = 0;
    bool a_step_ = false;  // (this run_async_'s step form: step_mode, or auto)
    // run_async's home threads (ORRERY_SYS_HOME, default 1): a thread takes a ready chip of its own block of chips (as
    // the windows' take_chips) before another's, so that a chip's state stays in the caches of one core; which thread
    // runs a chip changes no value
    bool a_home_ = true;
    // run_async's fill rule (ORRERY_SYS_FILL=1; default 0: off): a thread that finds no chip with the stretch it wants
    // (want_x4) takes the longest stretch there is, under the owner rule and its own block's first, as the fallback
    // does only when no chip ran (the wanted stretch is then a preference, not a condition). Without it, a stretch of
    // the run whose chips all stand short of the wanted two windows runs one chip at a time (a step with a 1M-token
    // context, run as a split context on 3 threads: 364 -> 120 s wall with the rule, the same CPU). Off by default: on,
    // a two-pass approximate-mode step (tools/orrery_approx_step.py --threads 4) gave one of two results run to run
    // (21 of 27,680 programs: one program's end 17 cycles apart at enqueue 849, the later ones after it), so some value
    // there depends on where the chips' runs end, which the threads decide; off, the runs gave one. Which value is not
    // found yet: a captured 32-chip decode step's 32 x 100 stays the same with short runs everywhere
    // (ORRERY_SYS_WANT=1), with or without.
    bool a_fill_ = false;
    // run_async's owner rule (ORRERY_SYS_OWNER: 0 off, 1 on, 2 never another's but for the fallback; unset: on with the
    // step form when there are as many threads as chips, a chip a block): a thread takes a ready chip of another
    // thread's block only while that thread is running a chip (an idle owner, woken by the same notify, takes it
    // itself). With as many threads as chips (a chip a block) a chip then stays on its thread: 32 threads, 32 chips x
    // 100 enqueues of a captured decode step, chips moved 259,358 of 292,672 runs -> 37, engine 50.9 -> 44.1 s. With
    // few threads (the two-window form) the moves are mostly from busy owners, which
    // it allows, and it only delays a take: 4 threads, moves 9,617 -> 13,012, so it is off there; with two chips a
    // block (16 threads on 32 chips) the moves went 219,081 -> 211,038 only and user CPU +0.9 %, so it is off there
    // too. The fallback when nothing runs (the longest stretch there is) stays any thread's. Which thread runs a chip
    // changes no value.
    int a_owner_ = -1;
    int a_owner_now_ = 0;  // (this run_async_'s: a_owner_, or auto)
    std::vector<int32_t> owner_;  // per chip the thread whose block holds it (-1: none)
    std::vector<int32_t> tchip_;  // per thread the chip it runs (-1: none; under amu_)
    std::vector<int32_t> last_tid_;  // per chip the thread of its last run (counters only)
    // counters (ORRERY_SYS_COUNT=1 prints them to stderr when the system ends; nothing simulated depends on them): the
    // run_async calls, the fallback picks, the chip runs on another thread than the chip's last (moves), the picks and
    // their time under the lock, the waits and their time
    bool c_on_ = false;  // (ORRERY_SYS_COUNT: the clock is read for the times only then)
    uint64_t c_fill_ = 0;
    uint64_t c_calls_ = 0, c_fallback_ = 0, c_moves_ = 0, c_picks_ = 0, c_waits_ = 0, c_wait_ns_ = 0, c_pick_ns_ = 0;
    const std::function<bool(uint32_t)>* a_chip_stop_ = nullptr;
    std::mutex amu_;
    std::condition_variable acv_;
    bool a_mode_ = false;  // the pool's threads run async_loop (else take_chips)
    std::vector<std::vector<uint32_t>> in_;  // per chip the chips with a link into it
    std::vector<uint32_t> colour_;   // per chip its colour (no two linked chips share one)
    uint32_t n_colours_ = 1;
    uint32_t diameter_ = 0;          // the longest of the shortest link paths between two chips that have one
    uint64_t async_cycles_ = 0, async_windows_ = 0;  // (run_async's windows: the cycles now moved, in windows)
    bool uneven_ = false;
    FILE* eth_log_ = nullptr;        // ORRERY_ETH_LOG=<file>: every message handed over (diagnostics; values unchanged)
    void run_chip(uint32_t i, uint64_t end, uint32_t tid);
    std::vector<void*> ttab_;  // per thread its table of decoded Tensix words (Sim::tt_table_use), shared by the chips it runs
};

}  // namespace orrery
