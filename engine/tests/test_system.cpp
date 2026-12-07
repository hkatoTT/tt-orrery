// SPDX-License-Identifier: Apache-2.0
// orrery many-chip tests (system.h, eth.cpp) with hand-assembled programs on the Ethernet tiles: chip 0's ERISC0 sends
// 1 KiB over its channel 0 to chip 1's channel 1 and then a remote stream register increment; chip 1's ERISC0 polls
// for both. Checks the landing times against the link model, and that the result is the same with 1 and 4 threads.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "chip.h"
#include "orrery.h"
#include "rvasm.h"
#include "sim.h"
#include "system.h"
#include "tile_regs.h"

using namespace rvasm;

static int g_fail = 0;
#define EXPECT(cond, ...)                               \
    do {                                                \
        if (!(cond)) {                                  \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                        \
            printf("\n");                               \
            g_fail++;                                   \
        }                                               \
    } while (0)

namespace {
const uint32_t WALL = 0xFFB121F0u, TXQ0 = 0xFFB90000u;
inline uint32_t AND(uint32_t rd, uint32_t rs1, uint32_t rs2) { return R(0, rs2, rs1, 7, rd, 0x33); }
void stamp(std::vector<uint32_t>& p, uint32_t addr) {
    LI(p, 11, WALL);
    p.push_back(LW(10, 11, 0));
    LI(p, 11, addr);
    p.push_back(SW(11, 10, 0));
}
void finish(std::vector<uint32_t>& p) { p.push_back(JAL(0, 0)); }
// x5 = the TXQ0 window; writes reg off = value (x6 scratch)
void txq(std::vector<uint32_t>& p, uint32_t off, uint32_t value) {
    LI(p, 6, value);
    p.push_back(SW(5, 6, int32_t(off)));
}
const uint32_t PC = 0x1000;  // where the test programs go in the Ethernet tile's L1
void start_erisc0(orrery::Chip& chip, orrery::Tile& t, const std::vector<uint32_t>& p) {
    t.l1.write(PC, p.data(), uint32_t(p.size() * 4));
    t.mmio_wr32(0xFF, chip.spec.eth_harts[0].reset_pc_reg, PC);
    t.mmio_wr32(0xFF, 0xFFB121B0u, 0x47800 & ~chip.spec.eth_harts[0].soft_reset_bit);
}

struct Result {
    uint32_t sent_done, land_seen, reg_seen;
    uint64_t end, windows, messages;
};

Result run(uint32_t threads, uint64_t window = 0, bool async = false) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Timing tm;
    orrery::Chip c0(spec, 0), c1(spec, 0);
    orrery::Sim s0(c0, tm), s1(c1, tm);
    orrery::Tile& e0 = *c0.eth_tile(0);
    orrery::Tile& e1 = *c1.eth_tile(1);
    const uint32_t stream = 5;
    const uint32_t sreg = 0xFFB40000u + stream * 0x1000u;
    // chip 0: 1 KiB of data (a marker in its first word), send it, wait for the queue, stamp, then a remote +3
    uint32_t marker = 0x1234;
    e0.l1.write(0x10000, &marker, 4);
    std::vector<uint32_t> a;
    LI(a, 5, TXQ0);
    txq(a, 0x14, 0x10000);  // source
    txq(a, 0x18, 1024);     // size
    txq(a, 0x1C, 0x20000);  // destination
    txq(a, 0x4, 2);         // send data
    LI(a, 7, 1u << 16);
    uint32_t poll = uint32_t(a.size());
    a.push_back(LW(8, 5, 0x8));  // STATUS: ongoing?
    a.push_back(AND(8, 8, 7));
    a.push_back(BNE(8, 0, -int32_t(4 * (a.size() - poll))));
    stamp(a, 0x30000);
    txq(a, 0x1C, sreg + NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE);
    txq(a, 0x44, 3u << 6);
    txq(a, 0x4, 4);  // remote register write
    finish(a);
    // chip 1: wait for the marker, stamp; wait for the stream's space available to be 3, stamp
    std::vector<uint32_t> b;
    LI(b, 1, 0x20000);
    LI(b, 3, marker);
    uint32_t w1 = uint32_t(b.size());
    b.push_back(LW(2, 1, 0));
    b.push_back(BNE(2, 3, -int32_t(4 * (b.size() - w1))));
    stamp(b, 0x30000);
    LI(b, 1, sreg + NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE);
    LI(b, 3, 3);
    uint32_t w2 = uint32_t(b.size());
    b.push_back(LW(2, 1, 0));
    b.push_back(BNE(2, 3, -int32_t(4 * (b.size() - w2))));
    stamp(b, 0x30004);
    finish(b);
    start_erisc0(c0, e0, a);
    start_erisc0(c1, e1, b);
    std::vector<std::vector<orrery::System::Link>> links(2, std::vector<orrery::System::Link>(spec.eth_channels_x.size()));
    links[0][0] = {1, 1};
    links[1][1] = {0, 0};
    orrery::System sys({&s0, &s1}, links, window ? window : tm.eth_latency, threads);
    sys.async_on = true;
    if (async) {
        sys.run_async(1000000, nullptr);
        sys.level();
    } else {
        sys.run(1000000, nullptr);
    }
    return {e0.l1.rd32(0x30000), e1.l1.rd32(0x30000), e1.l1.rd32(0x30004), sys.now, sys.windows, sys.messages};
}
}  // namespace

static void test_link() {
    orrery::Timing tm;
    Result r1 = run(1), r4 = run(4);
    printf("eth link: chip 0's queue done at %u, chip 1 sees the data at %u and the register at %u; %llu windows, "
           "%llu messages\n", r1.sent_done, r1.land_seen, r1.reg_seen, (unsigned long long)r1.windows,
           (unsigned long long)r1.messages);
    // 1 KiB + one frame's overhead at 18.519 B / cycle, then the latency
    const uint64_t ser = (uint64_t(1024 + tm.eth_frame_overhead) * 1000 + tm.eth_bytes_per_kcycle - 1) / tm.eth_bytes_per_kcycle;
    EXPECT(r1.land_seen > r1.sent_done && r1.land_seen - r1.sent_done >= tm.eth_latency &&
               r1.land_seen - r1.sent_done <= tm.eth_latency + 40,
           "data seen %u, %u after the queue was done (latency %u, serialization %llu)", r1.land_seen,
           r1.land_seen - r1.sent_done, tm.eth_latency, (unsigned long long)ser);
    EXPECT(r1.reg_seen > r1.land_seen, "the register write lands after the data (%u, %u)", r1.reg_seen, r1.land_seen);
    EXPECT(r1.messages == 2, "%llu messages", (unsigned long long)r1.messages);
    // the windows' length must not change the result (the order rule's promise across chips)
    for (uint64_t w : {301ull, 97ull, 13ull, 1ull}) {
        Result rw = run(1, w);
        printf("eth link, window %llu: %u / %u / %u, end %llu (window %u: %u / %u / %u, end %llu)\n", (unsigned long long)w,
               rw.sent_done, rw.land_seen, rw.reg_seen, (unsigned long long)rw.end, tm.eth_latency, r1.sent_done,
               r1.land_seen, r1.reg_seen, (unsigned long long)r1.end);
        EXPECT(rw.sent_done == r1.sent_done && rw.land_seen == r1.land_seen && rw.reg_seen == r1.reg_seen,
               "window %llu differs from %u", (unsigned long long)w, tm.eth_latency);
    }
    EXPECT(r1.sent_done == r4.sent_done && r1.land_seen == r4.land_seen && r1.reg_seen == r4.reg_seen &&
               r1.end == r4.end && r1.windows == r4.windows,
           "4 threads differ from 1: %u %u %u %llu vs %u %u %u %llu", r1.sent_done, r1.land_seen, r1.reg_seen,
           (unsigned long long)r1.end, r4.sent_done, r4.land_seen, r4.reg_seen, (unsigned long long)r4.end);
    // per-chip horizons (System::run_async): the same values, by colours (two here), with 1 and 4 threads
    for (uint64_t w : {0ull, 97ull, 1ull})
        for (uint32_t th : {1u, 4u}) {
            Result ra = run(th, w, true);
            printf("eth link, per-chip horizons, window %llu, %u threads: %u / %u / %u, end %llu, %llu windows' worth of chip runs\n",
                   (unsigned long long)w, th, ra.sent_done, ra.land_seen, ra.reg_seen, (unsigned long long)ra.end,
                   (unsigned long long)ra.windows);
            EXPECT(ra.sent_done == r1.sent_done && ra.land_seen == r1.land_seen && ra.reg_seen == r1.reg_seen && ra.messages == 2,
                   "per-chip horizons (window %llu, %u threads) differ: %u %u %u %llu", (unsigned long long)w, th,
                   ra.sent_done, ra.land_seen, ra.reg_seen, (unsigned long long)ra.end);
        }
}

// The C API (capi.cpp)'s dispatcher: three launches of one core whose "firmware" waits for its go word, works 1,000
// cycles, writes DONE; each launch's go `gap` after the previous one's DONE.
extern "C" {
int orrery_new(uint32_t harvest_mask, void** out);
int orrery_start(void* h);
int orrery_l1_write(void* h, uint32_t tile, uint32_t addr, const void* data, uint32_t n);
int orrery_soft_reset(void* h, uint32_t tile, uint32_t value);
int orrery_system_new(void** runs, uint32_t n, const int32_t* links, uint32_t n_chan, uint64_t window, uint32_t threads,
                    void** out);
int orrery_dispatch_add(void* h, const void* blob, uint32_t n, const uint32_t* cores, uint32_t n_cores, uint32_t go,
                      uint64_t gap, int64_t tag);
int orrery_system_dispatch(void* h, uint64_t until, uint64_t* out_t, int* out_done);
int orrery_system_dispatch_low(void* h, uint64_t until, uint32_t low, uint64_t* out_t, int* out_done);
uint32_t orrery_dispatch_queued(void* h);
void orrery_dispatch_more(void* h, int more);
int orrery_mmio_write(void* h, uint32_t tile, uint32_t addr, uint32_t value);
int orrery_l1_read(void* h, uint32_t tile, uint32_t addr, void* data, uint32_t n);
uint32_t orrery_dispatch_done_count(void* h);
int orrery_dispatch_done(void* h, int64_t* tags, uint64_t* go, uint64_t* end, uint32_t n);
int orrery_system_stats(void* h, uint64_t* out4);
uint32_t orrery_dispatch_starved(void* h);
const char* orrery_last_error();
void orrery_system_free(void* h);
void orrery_free(void* h);
}

static void test_dispatch() {
    const uint32_t GO = 0x30000, WORK = 1000, GAP = 100;
    void* run = nullptr;
    EXPECT(orrery_new(0, &run) == 0, "%s", orrery_last_error());
    std::vector<uint32_t> p;
    LI(p, 1, GO);
    LI(p, 4, 0x80);
    LI(p, 6, WALL);
    uint32_t loop = uint32_t(p.size());
    p.push_back(LW(2, 1, 0));                          // the go word
    p.push_back(I(0x13, 3, 5, 2, 24));                 // srli x3, x2, 24
    p.push_back(BNE(3, 4, -8));                        // until its signal is GO
    p.push_back(LW(5, 6, 0));                          // work: until the wall clock passes start + WORK
    p.push_back(ADDI(5, 5, int32_t(WORK)));
    uint32_t w = uint32_t(p.size());
    p.push_back(LW(7, 6, 0));
    p.push_back(B(6, 7, 5, -int32_t(4 * (p.size() - w))));  // bltu x7, x5
    p.push_back(SW(1, 0, 0));                          // DONE
    p.push_back(JAL(0, -int32_t(4 * (p.size() - loop))));
    EXPECT(orrery_l1_write(run, 0, 0, p.data(), uint32_t(p.size() * 4)) == 0, "%s", orrery_last_error());
    EXPECT(orrery_start(run) == 0, "%s", orrery_last_error());
    EXPECT(orrery_soft_reset(run, 0, 0x47800 & ~0x800u) == 0, "%s", orrery_last_error());
    void* sys = nullptr;
    std::vector<int32_t> links(2 * 14, -1);
    EXPECT(orrery_system_new(&run, 1, links.data(), 14, 600, 1, &sys) == 0, "%s", orrery_last_error());
    for (int k = 0; k < 3; k++) {
        std::vector<uint8_t> blob(4, 0);  // no payload ranges
        uint32_t hdr[3] = {0, GO, 4};
        blob.insert(blob.end(), (uint8_t*)hdr, (uint8_t*)hdr + 12);
        uint8_t go[4] = {0, 0, 0, 0x80};
        blob.insert(blob.end(), go, go + 4);
        uint32_t core = 0;
        EXPECT(orrery_dispatch_add(run, blob.data(), uint32_t(blob.size()), &core, 1, GO, GAP, k) == 0, "%s",
               orrery_last_error());
    }
    uint64_t t = 0;
    int done = 0;
    EXPECT(orrery_system_dispatch(sys, 1000000, &t, &done) == 0, "%s", orrery_last_error());
    uint32_t n = orrery_dispatch_done_count(run);
    int64_t tags[3];
    uint64_t gos[3], ends[3];
    orrery_dispatch_done(run, tags, gos, ends, 3);
    printf("dispatch: done %d, %u launches:", done, n);
    for (uint32_t i = 0; i < n; i++) printf(" [%lld go %llu end %llu]", (long long)tags[i], (unsigned long long)gos[i],
                                            (unsigned long long)ends[i]);
    printf("\n");
    EXPECT(done && n == 3, "done %d, %u launches", done, n);
    for (uint32_t i = 0; i < n; i++) {
        EXPECT(ends[i] - gos[i] >= WORK && ends[i] - gos[i] <= WORK + 40, "launch %u took %llu", i,
               (unsigned long long)(ends[i] - gos[i]));
        if (i) EXPECT(gos[i] == ends[i - 1] + GAP, "launch %u's go %llu, previous end %llu", i,
                      (unsigned long long)gos[i], (unsigned long long)ends[i - 1]);
    }
    orrery_system_free(sys);
    orrery_free(run);
}

// Snapshots against remote writes (capi.cpp, Run::remote_write): a NoC write
// from an Ethernet tile into a word that the next program's snapshot record holds stays at that program's go; a later
// program's record is written as it is. The answer must not depend on how the caller tops the queue up: all four
// launches queued at the start against one at a time under orrery_system_dispatch_low (low 2) give the same words and
// times. The worker (tile 0) logs the word at X right after each go; the ERISC writes P there at T_W (in launch 0).
// ORRERY_SNAP_EARLY=0: every record written as it is.
namespace {
struct SnapRun {
    uint32_t seen[4];
    uint64_t go[4], end[4];
    uint32_t n;
};
void noc_cmd(std::vector<uint32_t>& p, uint32_t targ_lo, uint32_t targ_hi, uint32_t ret_lo, uint32_t ret_hi,
             uint32_t ctrl, uint32_t len) {  // (x5 = NoC0 base, x6 scratch; as test_sim's)
    LI(p, 6, targ_lo); p.push_back(SW(5, 6, 0x0));
    p.push_back(SW(5, 0, 0x4));
    LI(p, 6, targ_hi); p.push_back(SW(5, 6, 0x8));
    LI(p, 6, ret_lo); p.push_back(SW(5, 6, 0xC));
    p.push_back(SW(5, 0, 0x10));
    LI(p, 6, ret_hi); p.push_back(SW(5, 6, 0x14));
    LI(p, 6, ctrl); p.push_back(SW(5, 6, 0x1C));
    LI(p, 6, len); p.push_back(SW(5, 6, 0x20));
    p.push_back(SW(5, 0, 0x28));
    p.push_back(ADDI(7, 0, 1));
    p.push_back(SW(5, 7, 0x40));
}
SnapRun snap_run(bool one_at_a_time) {
    const uint32_t GO = 0x30000, X = 0x40000, LOG = 0x50000, SRC = 0x20000, WORK = 1000, GAP = 100, T_W = 600;
    const uint32_t P = 0xABCD0000u;
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip probe(spec, 0);  // (the tiles' indices and NoC coordinates of the run's chip: the same spec and harvest)
    const uint32_t et = probe.eth_tile(0)->id, ecoord = probe.eth_tile(0)->noc[0].id_logical;
    const uint32_t wcoord = probe.tiles[0]->noc[0].id_logical;
    void* run = nullptr;
    EXPECT(orrery_new(0, &run) == 0, "%s", orrery_last_error());
    // the worker: wait for the go, log the word at X, work WORK cycles, DONE, again
    std::vector<uint32_t> p;
    LI(p, 1, GO);
    LI(p, 4, 0x80);
    LI(p, 6, WALL);
    LI(p, 8, X);
    LI(p, 9, LOG);
    uint32_t loop = uint32_t(p.size());
    p.push_back(LW(2, 1, 0));
    p.push_back(I(0x13, 3, 5, 2, 24));  // srli x3, x2, 24
    p.push_back(BNE(3, 4, -8));
    p.push_back(LW(10, 8, 0));
    p.push_back(SW(9, 10, 0));
    p.push_back(ADDI(9, 9, 4));
    p.push_back(LW(5, 6, 0));
    p.push_back(ADDI(5, 5, int32_t(WORK)));
    uint32_t w = uint32_t(p.size());
    p.push_back(LW(7, 6, 0));
    p.push_back(B(6, 7, 5, -int32_t(4 * (p.size() - w))));  // bltu x7, x5
    p.push_back(SW(1, 0, 0));                               // DONE
    p.push_back(JAL(0, -int32_t(4 * (p.size() - loop))));
    EXPECT(orrery_l1_write(run, 0, 0, p.data(), uint32_t(p.size() * 4)) == 0, "%s", orrery_last_error());
    // the ERISC: at T_W, P (16 bytes) from its L1 into the worker's X over NoC 0
    uint32_t pat[4] = {P, P + 1, P + 2, P + 3};
    EXPECT(orrery_l1_write(run, et, SRC, pat, 16) == 0, "%s", orrery_last_error());
    std::vector<uint32_t> e;
    LI(e, 6, WALL);
    LI(e, 7, T_W);
    uint32_t we = uint32_t(e.size());
    e.push_back(LW(8, 6, 0));
    e.push_back(B(6, 8, 7, -int32_t(4 * (e.size() - we))));  // bltu x8, x7
    LI(e, 5, 0xFFB20000u);
    noc_cmd(e, SRC, ecoord, X, wcoord, 0x02, 16);
    finish(e);
    EXPECT(orrery_l1_write(run, et, PC, e.data(), uint32_t(e.size() * 4)) == 0, "%s", orrery_last_error());
    EXPECT(orrery_start(run) == 0, "%s", orrery_last_error());
    EXPECT(orrery_mmio_write(run, et, spec.eth_harts[0].reset_pc_reg, PC) == 0, "%s", orrery_last_error());
    EXPECT(orrery_soft_reset(run, 0, 0x47800 & ~0x800u) == 0, "%s", orrery_last_error());
    EXPECT(orrery_soft_reset(run, et, 0x47800 & ~spec.eth_harts[0].soft_reset_bit) == 0, "%s", orrery_last_error());
    void* sys = nullptr;
    std::vector<int32_t> links(2 * 14, -1);
    EXPECT(orrery_system_new(&run, 1, links.data(), 14, 600, 1, &sys) == 0, "%s", orrery_last_error());
    auto add = [&](int k) {  // launch k: a snapshot record at X (V_k), then the go word
        std::vector<uint8_t> blob(4, 0);
        uint32_t rec[3] = {0, X, 16}, v[4] = {0x1000u * (k + 1), 1, 2, 3};
        blob.insert(blob.end(), (uint8_t*)rec, (uint8_t*)rec + 12);
        blob.insert(blob.end(), (uint8_t*)v, (uint8_t*)v + 16);
        uint32_t hdr[3] = {0, GO, 4};
        blob.insert(blob.end(), (uint8_t*)hdr, (uint8_t*)hdr + 12);
        uint8_t go[4] = {0, 0, 0, 0x80};
        blob.insert(blob.end(), go, go + 4);
        uint32_t core = 0;
        EXPECT(orrery_dispatch_add(run, blob.data(), uint32_t(blob.size()), &core, 1, GO, GAP, k) == 0, "%s",
               orrery_last_error());
    };
    uint64_t t = 0;
    int done = 0;
    if (!one_at_a_time) {
        for (int k = 0; k < 4; k++) add(k);
        EXPECT(orrery_system_dispatch(sys, 1000000, &t, &done) == 0, "%s", orrery_last_error());
    } else {  // (as orrery's run_sequence: batch 1 a top-up, more whenever fewer than low = 2 are queued)
        int next = 0;
        add(next++);
        orrery_dispatch_more(run, 1);
        for (int guard = 0; guard < 100 && !done; guard++) {
            while (next < 4 && orrery_dispatch_queued(run) < 2) add(next++);
            orrery_dispatch_more(run, next < 4);
            EXPECT(orrery_system_dispatch_low(sys, 1000000, 2, &t, &done) == 0, "%s", orrery_last_error());
            if (done && next < 4) done = 0;
        }
    }
    SnapRun r{};
    r.n = orrery_dispatch_done_count(run);
    int64_t tags[4];
    if (r.n <= 4) orrery_dispatch_done(run, tags, r.go, r.end, r.n);
    EXPECT(orrery_l1_read(run, 0, LOG, r.seen, 16) == 0, "%s", orrery_last_error());
    orrery_system_free(sys);
    orrery_free(run);
    return r;
}
}  // namespace

static void test_snap_remote() {
    const uint32_t P = 0xABCD0000u;
    SnapRun a = snap_run(false), b = snap_run(true);
    printf("snapshots against remote writes: seen at the gos %#x %#x %#x %#x (all queued), %#x %#x %#x %#x (one at a "
           "time); gos %llu %llu %llu %llu\n", a.seen[0], a.seen[1], a.seen[2], a.seen[3], b.seen[0], b.seen[1],
           b.seen[2], b.seen[3], (unsigned long long)a.go[0], (unsigned long long)a.go[1], (unsigned long long)a.go[2],
           (unsigned long long)a.go[3]);
    EXPECT(a.n == 4 && b.n == 4, "%u / %u launches", a.n, b.n);
    EXPECT(a.seen[0] == 0x1000 && a.seen[1] == P && a.seen[2] == 0x3000 && a.seen[3] == 0x4000,
           "the next launch keeps the remote write, the later ones get their records: %#x %#x %#x %#x", a.seen[0],
           a.seen[1], a.seen[2], a.seen[3]);
    bool same = true;
    for (int k = 0; k < 4; k++) same &= a.seen[k] == b.seen[k] && a.go[k] == b.go[k] && a.end[k] == b.end[k];
    EXPECT(same, "the queue's top-ups changed the answer");
    setenv("ORRERY_SNAP_EARLY", "0", 1);
    SnapRun c = snap_run(false);
    unsetenv("ORRERY_SNAP_EARLY");
    EXPECT(c.seen[1] == 0x2000, "ORRERY_SNAP_EARLY=0: launch 1 gets its record (%#x)", c.seen[1]);
}

// The end of a dispatcher's run on per-chip horizons (System::run_async): four chips in a
// ring, each core 0 working its own length (1,000 .. 19,000 cycles) five times, tile 1 polling the wall clock; the run ends at the last DONE +
// System::lead(), whatever the threads and the runs' lengths (ORRERY_SYS_WANT) did on the way, and the second sequence
// starts from there (its gos and DONEs the same too). (Leveling the chips to the latest chip's clock when the run
// stopped would end it where the threads had let them run to.)
namespace {
struct HorizonRun {
    uint64_t t = 0, now = 0, windows = 0, messages = 0, starved = 0;
    std::vector<uint64_t> ends, events;
};
struct OrreryStatsT {
    uint64_t events, hart_runs, yields, parks, wakes, tt_insts, noc_txns;
    uint64_t instret[5];
    uint64_t by_kind[4];
};
}  // namespace
extern "C" int orrery_stats(void* h, OrreryStatsT* s);
namespace {
HorizonRun horizon_run(uint32_t threads, const char* want, bool topups, bool fill = false) {
    if (want) setenv("ORRERY_SYS_WANT", want, 1);
    else unsetenv("ORRERY_SYS_WANT");
    setenv("ORRERY_SYS_FILL", fill ? "1" : "0", 1);  // (the fill rule on or off: the default is off)
    const uint32_t N = 4, L = 5, GO = 0x30000, GAP = 100, NCH = 14;
    const uint32_t WORK[N] = {1000, 7000, 2500, 19000};
    std::vector<void*> runs(N, nullptr);
    for (uint32_t c = 0; c < N; c++) {
        EXPECT(orrery_new(0, &runs[c]) == 0, "%s", orrery_last_error());
        std::vector<uint32_t> p;
        LI(p, 1, GO);
        LI(p, 4, 0x80);
        LI(p, 6, WALL);
        uint32_t loop = uint32_t(p.size());
        p.push_back(LW(2, 1, 0));
        p.push_back(I(0x13, 3, 5, 2, 24));
        p.push_back(BNE(3, 4, -8));
        p.push_back(LW(5, 6, 0));
        LI(p, 8, WORK[c]);
        p.push_back(R(0, 8, 5, 0, 5, 0x33));  // add x5, x5, x8
        uint32_t w = uint32_t(p.size());
        p.push_back(LW(7, 6, 0));
        p.push_back(B(6, 7, 5, -int32_t(4 * (p.size() - w))));
        p.push_back(SW(1, 0, 0));
        p.push_back(JAL(0, -int32_t(4 * (p.size() - loop))));
        EXPECT(orrery_l1_write(runs[c], 0, 0, p.data(), uint32_t(p.size() * 4)) == 0, "%s", orrery_last_error());
        // tile 1's BRISC polls the wall clock for ever (as an Ethernet core's firmware does): every chip has events
        // to the end, so where each chip stands when the run stops is up to the threads
        std::vector<uint32_t> q;
        LI(q, 6, WALL);
        LI(q, 9, 0x2000);
        q.push_back(LW(7, 6, 0));
        q.push_back(SW(9, 7, 0));  // (a store each time round: never parked as a wait loop)
        q.push_back(JAL(0, -8));
        EXPECT(orrery_l1_write(runs[c], 1, 0, q.data(), uint32_t(q.size() * 4)) == 0, "%s", orrery_last_error());
        EXPECT(orrery_start(runs[c]) == 0, "%s", orrery_last_error());
        EXPECT(orrery_soft_reset(runs[c], 0, 0x47800 & ~0x800u) == 0, "%s", orrery_last_error());
        EXPECT(orrery_soft_reset(runs[c], 1, 0x47800 & ~0x800u) == 0, "%s", orrery_last_error());
    }
    std::vector<int32_t> links(2 * N * NCH, -1);  // a ring: chip c's channel 0 to chip c + 1's channel 1
    for (uint32_t c = 0; c < N; c++) {
        const uint32_t d = (c + 1) % N;
        links[2 * (c * NCH + 0)] = int32_t(d), links[2 * (c * NCH + 0) + 1] = 1;
        links[2 * (d * NCH + 1)] = int32_t(c), links[2 * (d * NCH + 1) + 1] = 0;
    }
    void* sys = nullptr;
    EXPECT(orrery_system_new(runs.data(), N, links.data(), NCH, 600, threads, &sys) == 0, "%s", orrery_last_error());
    auto add = [&](uint32_t c, int k) {
        std::vector<uint8_t> blob(4, 0);
        uint32_t hdr[3] = {0, GO, 4};
        blob.insert(blob.end(), (uint8_t*)hdr, (uint8_t*)hdr + 12);
        uint8_t go[4] = {0, 0, 0, 0x80};
        blob.insert(blob.end(), go, go + 4);
        uint32_t core = 0;
        EXPECT(orrery_dispatch_add(runs[c], blob.data(), uint32_t(blob.size()), &core, 1, GO, GAP, k) == 0, "%s",
               orrery_last_error());
    };
    std::vector<uint32_t> next(N, 0);
    HorizonRun r;
    int done = 0;
    for (int seq = 0; seq < 2; seq++) {  // (two sequences: the second starts where the first's end left the chips)
        std::fill(next.begin(), next.end(), 0);
        done = 0;
        for (int guard = 0; guard < 400 && !done; guard++) {
            bool more = false;
            for (uint32_t c = 0; c < N; c++) {
                while (next[c] < L && (!topups || orrery_dispatch_queued(runs[c]) < 2)) add(c, int(seq * L + next[c]++));
                orrery_dispatch_more(runs[c], next[c] < L);
                more |= next[c] < L;
            }
            EXPECT(orrery_system_dispatch_low(sys, 100000000, 2, &r.t, &done) == 0, "%s", orrery_last_error());
            if (more) done = 0;
        }
        EXPECT(done, "sequence %d not done", seq);
    }
    uint64_t st[4];
    orrery_system_stats(sys, st);
    r.windows = st[0], r.messages = st[2], r.now = st[3];
    for (uint32_t c = 0; c < N; c++) {
        const uint32_t n = orrery_dispatch_done_count(runs[c]);
        std::vector<int64_t> tags(n);
        std::vector<uint64_t> gos(n), ends(n);
        orrery_dispatch_done(runs[c], tags.data(), gos.data(), ends.data(), n);
        for (uint32_t k = 0; k < n; k++) r.ends.push_back(gos[k]), r.ends.push_back(ends[k]);
        OrreryStatsT ks{};
        orrery_stats(runs[c], &ks);
        r.events.push_back(ks.events);
        r.starved += orrery_dispatch_starved(runs[c]);
    }
    orrery_system_free(sys);
    for (void* h : runs) orrery_free(h);
    unsetenv("ORRERY_SYS_WANT");
    unsetenv("ORRERY_SYS_FILL");
    return r;
}
}  // namespace

static void test_dispatch_horizons() {
    const HorizonRun a = horizon_run(1, nullptr, false);
    printf("dispatch on per-chip horizons: end %llu, %zu records, events %llu %llu %llu %llu, %llu windows\n",
           (unsigned long long)a.t, a.ends.size() / 2, (unsigned long long)a.events[0], (unsigned long long)a.events[1],
           (unsigned long long)a.events[2], (unsigned long long)a.events[3], (unsigned long long)a.windows);
    EXPECT(a.ends.size() == 2 * 4 * 10, "%zu records", a.ends.size() / 2);
    struct Form {
        uint32_t threads;
        const char* want;
        bool topups;
        bool fill = false;  // (ORRERY_SYS_FILL: the fill rule; the forms without it run with it off)
    };
    for (const Form& f : {Form{4, nullptr, false}, Form{1, "1", false}, Form{4, "1", true}, Form{1, "40", true},
                          Form{4, "40", false}, Form{2, "6", true}, Form{4, nullptr, false, true},
                          Form{4, "40", true, true}, Form{2, "40", false, true}}) {
        const HorizonRun b = horizon_run(f.threads, f.want, f.topups, f.fill);
        // (the events, like the cores' runs and yields, count the engine's work: a core's run is cut where a chip's
        // run ends, so they follow how the runs were cut, as they follow the windows' length in run(); not compared)
        const bool same = b.t == a.t && b.now == a.now && b.ends == a.ends && b.windows == a.windows &&
                          b.messages == a.messages;
        EXPECT(b.starved == 0, "%u threads, ORRERY_SYS_WANT %s, top-ups %d, fill %d: %llu launches not exact (starved)",
               f.threads, f.want ? f.want : "-", f.topups, f.fill, (unsigned long long)b.starved);
        EXPECT(same, "%u threads, ORRERY_SYS_WANT %s, top-ups %d, fill %d: end %llu (%llu), events %llu %llu %llu %llu, "
               "windows %llu (%llu), records %s", f.threads, f.want ? f.want : "-", f.topups, f.fill, (unsigned long long)b.t,
               (unsigned long long)a.t, (unsigned long long)b.events[0], (unsigned long long)b.events[1],
               (unsigned long long)b.events[2], (unsigned long long)b.events[3], (unsigned long long)b.windows,
               (unsigned long long)a.windows, b.ends == a.ends ? "same" : "differ");
    }
}

int main() {
    try {
        test_link();
        test_dispatch();
        test_snap_remote();
        test_dispatch_horizons();
    } catch (const std::exception& e) {
        printf("FAIL: %s\n", e.what());
        return 1;
    }
    printf(g_fail ? "FAIL (%d failures)\n" : "PASS (0 failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
