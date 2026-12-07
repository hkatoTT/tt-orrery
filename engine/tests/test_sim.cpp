// SPDX-License-Identifier: Apache-2.0
// orrery timing-engine tests with hand-assembled programs: a cross-tile handshake (NoC write + atomic, a
// polled semaphore), a stream of DRAM reads, the Tensix Src valid hand-over between two threads.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "chip.h"
#include "orrery.h"
#include "rvasm.h"
#include "sim.h"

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
const uint32_t N0 = 0xFFB20000u, WALL = 0xFFB121F0u;

// writes NoC0 command buffer 0 and issues it (x5 = NoC0 base, x6 scratch)
void cmd(std::vector<uint32_t>& p, uint32_t targ_lo, uint32_t targ_hi, uint32_t ret_lo, uint32_t ret_hi, uint32_t ctrl,
         uint32_t len, uint32_t at_data) {
    LI(p, 6, targ_lo); p.push_back(SW(5, 6, 0x0));
    p.push_back(SW(5, 0, 0x4));
    LI(p, 6, targ_hi); p.push_back(SW(5, 6, 0x8));
    LI(p, 6, ret_lo); p.push_back(SW(5, 6, 0xC));
    p.push_back(SW(5, 0, 0x10));
    LI(p, 6, ret_hi); p.push_back(SW(5, 6, 0x14));
    LI(p, 6, ctrl); p.push_back(SW(5, 6, 0x1C));
    LI(p, 6, len); p.push_back(SW(5, 6, 0x20));
    LI(p, 6, at_data); p.push_back(SW(5, 6, 0x28));
    p.push_back(ADDI(7, 0, 1));
    p.push_back(SW(5, 7, 0x40));
}
// x10 = wall clock; store it at addr
void stamp(std::vector<uint32_t>& p, uint32_t addr) {
    LI(p, 11, WALL);
    p.push_back(LW(10, 11, 0));
    LI(p, 11, addr);
    p.push_back(SW(11, 10, 0));
}
void finish(std::vector<uint32_t>& p) { p.push_back(JAL(0, 0)); }

uint32_t coord(const orrery::ChipSpec& s, uint32_t tile) {
    uint32_t n = uint32_t(s.tensix_columns.size());
    return s.tensix_columns[tile % n] | (s.tensix_rows[tile / n] << 6);
}

void start(orrery::Chip& chip, uint32_t tile, uint32_t rv, const std::vector<uint32_t>& p) {
    orrery::Tile& t = *chip.tiles[tile];
    t.l1.write(chip.spec.harts[rv].reset_pc, p.data(), uint32_t(p.size() * 4));
    t.mmio_wr32(0xFF, 0xFFB121B0u, t.soft_reset_0 & ~chip.spec.harts[rv].soft_reset_bit);
}
}  // namespace

static void test_handshake() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    uint32_t a = 15, b = 15 + 14 * 3;  // three rows down
    uint32_t ca = coord(spec, a), cb = coord(spec, b);
    // B: poll its semaphore at 0x20000 until it is 1, then stamp the time at 0x30000
    std::vector<uint32_t> pb;
    LI(pb, 1, 0x20000);
    pb.push_back(LW(2, 1, 0));
    pb.push_back(BNE(2, 0, 8));
    pb.push_back(JAL(0, -8));
    stamp(pb, 0x30000);
    finish(pb);
    // A: wait 2000 cycles (a loop on the wall clock), stamp, write 4 KiB to B, then a posted atomic +1 on B's sem
    std::vector<uint32_t> pa;
    LI(pa, 5, N0);
    stamp(pa, 0x30000);
    cmd(pa, 0x40000, ca, 0x50000, cb, 0x02, 4096, 0);
    cmd(pa, 0x20000, cb, 0x20100, ca, 0x01, 0x107C, 1);
    stamp(pa, 0x30004);
    finish(pa);
    start(chip, b, 0, pb);
    start(chip, a, 0, pa);
    auto t0 = std::chrono::steady_clock::now();
    uint64_t end = sim.run(1000000);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint32_t a_start = chip.tiles[a]->l1.rd32(0x30000), b_seen = chip.tiles[b]->l1.rd32(0x30000);
    uint32_t sem = chip.tiles[b]->l1.rd32(0x20000);
    printf("handshake: A started at %u, B saw the semaphore at %u (+%u cycles), sem %u, sim end %llu, "
           "%llu events, %llu parks, %llu wakes, BRISC instructions %llu, %.3f ms\n",
           a_start, b_seen, b_seen - a_start, sem, (unsigned long long)end, (unsigned long long)sim.stats.events,
           (unsigned long long)sim.stats.parks, (unsigned long long)sim.stats.wakes,
           (unsigned long long)sim.stats.instret[0], ms);
    EXPECT(sem == 1, "semaphore %u", sem);
    // 4 KiB at 64 B/cycle = 64 cycles behind the issue, plus hops; the atomic follows
    EXPECT(b_seen > a_start + 64 && b_seen < a_start + 400, "B saw it after %u cycles", b_seen - a_start);
    EXPECT(sim.stats.instret[0] < 400, "B spun: %llu instructions", (unsigned long long)sim.stats.instret[0]);
}

// A timing run (keep_payload off) drops a NoC write's data in the destination's payload ranges (its CBs), but not a
// transfer of at most 16 bytes: a count or flag set by a plain write into a word of a CB (fc_ksplit's fk_x waits on
// such counts) lands; a 32-byte piece there is dropped.
static void test_small_payload() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    chip.keep_payload = false;
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    uint32_t a = 15, b = 15 + 14 * 2;
    uint32_t ca = coord(spec, a), cb = coord(spec, b);
    sim.add_payload_range(b, 0x40000, 0x80000);
    const uint32_t word = 0xCAFE1234u;
    std::vector<uint8_t> piece(32, 0x5A);
    chip.tiles[a]->l1.write(0x40000, &word, 4);
    chip.tiles[a]->l1.write(0x40100, piece.data(), 32);
    std::vector<uint32_t> pa;
    LI(pa, 5, N0);
    cmd(pa, 0x40000, ca, 0x50000, cb, 0x02, 4, 0);
    cmd(pa, 0x40100, ca, 0x50100, cb, 0x02, 32, 0);
    finish(pa);
    start(chip, a, 0, pa);
    sim.run(100000);
    uint32_t got = chip.tiles[b]->l1.rd32(0x50000), big = chip.tiles[b]->l1.rd32(0x50100);
    printf("small payload: a 4-byte write into a payload range landed 0x%08x, a 32-byte one 0x%08x\n", got, big);
    EXPECT(got == word, "the 4-byte write's data: 0x%08x", got);
    EXPECT(big == 0, "the 32-byte write's data was kept: 0x%08x", big);
}

static void test_dram_reads() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    chip.keep_payload = false;
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    uint32_t a = 16, ca = coord(spec, a);  // column 2 (columns 6 and 7 are fused off here)
    sim.add_payload_range(a, 0x40000, 0x80000);
    // 32 reads of 8 KiB from DRAM channel 0 (virtual 17,12), then wait for all responses (counter poll)
    std::vector<uint32_t> p;
    LI(p, 5, N0);
    stamp(p, 0x30000);
    const uint32_t n = 32, len = 8192;
    for (uint32_t i = 0; i < n; i++) cmd(p, 0x1000000u + i * len, 17 | (12 << 6), 0x40000 + (i % 8) * len, ca, 0x10, len, 0);
    LI(p, 8, n);
    p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
    p.push_back(BNE(2, 8, -4));
    stamp(p, 0x30004);
    finish(p);
    start(chip, a, 0, p);
    auto t0 = std::chrono::steady_clock::now();
    sim.run(10000000);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint32_t s0 = chip.tiles[a]->l1.rd32(0x30000), s1 = chip.tiles[a]->l1.rd32(0x30004);
    double expect = double(n) * len / tm.dram_bytes_per_cycle + tm.dram_latency;
    printf("dram: %u x %u B in %u cycles (bandwidth bound %.0f + latency), %llu events, %llu instructions, "
           "L1 held %zu KiB, %.3f ms\n",
           n, len, s1 - s0, double(n) * len / tm.dram_bytes_per_cycle, (unsigned long long)sim.stats.events,
           (unsigned long long)sim.stats.instret[0], chip.tiles[a]->l1.bytes_held() / 1024, ms);
    EXPECT(s1 - s0 > expect * 0.95 && s1 - s0 < expect * 1.2, "%u cycles, expected about %.0f", s1 - s0, expect);
    EXPECT(chip.tiles[a]->l1.bytes_held() < 64 * 1024, "payload was stored");
}

// Reads from another Tensix core's L1 (noc_l1_net, the flit-level network for them): R reader tiles each read 8 x 2 KB
// from one target tile's L1; the bytes land as with the bookings (off), and the network's time is at least the
// target's injection (one 64-byte flit a cycle: R x 8 x 33 flits) and not far above it.
static uint32_t l1net_run(uint32_t net, uint32_t readers, uint32_t& bad, uint32_t slave = 0, uint32_t n = 8,
                          uint32_t len = 2048, uint32_t gap = 0) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    tm.noc_link_bytes_per_cycle = 60, tm.noc_l1_net = net;
    if (slave) {  // (the rules: the NIU's requests, the shared input buffer, buddies)
        tm.noc_l1_net_classes = 2, tm.noc_l1_net_resp_vcs = 2, tm.noc_l1_net_buf = 12, tm.noc_l1_net_req_buf = 32;
        tm.noc_l1_net_pool = 40, tm.noc_l1_net_slave = slave;
    }
    tm.noc_l1_net_svc_gap = gap;
    orrery::Sim sim(chip, tm);
    const uint32_t b = 44, cb = coord(spec, b);  // (column 2 as tile 16, two rows down)
    std::vector<uint8_t> src(n * len);
    for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 7 + 3);
    chip.tiles[b]->l1.write(0x50000, src.data(), uint32_t(src.size()));
    for (uint32_t r = 0; r < readers; r++) {
        const uint32_t a = 16 + r, ca = coord(spec, a);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) cmd(p, 0x50000 + i * len, cb, 0x40000 + i * len, ca, 0x10, len, 0);
        LI(p, 8, n);
        p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
        p.push_back(BNE(2, 8, -4));
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
    }
    sim.run(10000000);
    uint32_t worst = 0;
    bad = 0;
    for (uint32_t r = 0; r < readers; r++) {
        const uint32_t a = 16 + r;
        worst = std::max(worst, chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000));
        std::vector<uint8_t> got(n * len);
        chip.tiles[a]->l1.read(0x40000, got.data(), uint32_t(got.size()));
        bad += got != src;
    }
    return worst;
}

static void test_l1_net() {
    for (uint32_t readers : {1u, 4u}) {
        uint32_t bad_off = 0, bad_on = 0;
        const uint32_t off = l1net_run(0, readers, bad_off), on = l1net_run(1, readers, bad_on);
        const uint32_t floor = readers * 8 * 33;
        if (getenv("ORRERY_TEST_VERBOSE")) printf("  l1_net %u readers: off %u on %u cycles (floor %u)\n", readers, off, on, floor);
        EXPECT(bad_off == 0 && bad_on == 0, "l1_net %u readers: wrong bytes off %u on %u", readers, bad_off, bad_on);
        EXPECT(on >= floor && on < floor + 1500, "l1_net %u readers: %u cycles, the target's injection %u", readers, on, floor);
        // with the NIU holding at most 6 / 1 requests and the shared input buffers: the same bytes, the same floor
        for (uint32_t slave : {6u, 1u}) {
            uint32_t bad_s = 0;
            const uint32_t t = l1net_run(1, readers, bad_s, slave);
            if (getenv("ORRERY_TEST_VERBOSE")) printf("  l1_net %u readers, slave %u: %u cycles\n", readers, slave, t);
            EXPECT(bad_s == 0, "l1_net %u readers, slave %u: wrong bytes %u", readers, slave, bad_s);
            EXPECT(t >= floor && t < floor + 2500, "l1_net %u readers, slave %u: %u cycles (floor %u)", readers, slave, t, floor);
        }
    }
}

// noc_l1_net_svc_gap: 4 readers x 32 reads of 64 B from one target tile's L1: off, the
// target's injection (2 flits a read) is far below the readers' issue; with G 11 the target takes a request every 11
// cycles at most, so the last response is at least 4 x 32 x 11 cycles after the first request; the bytes the same.
static void test_l1_net_svc_gap() {
    uint32_t bad0 = 0, bad1 = 0;
    const uint32_t off = l1net_run(1, 4, bad0, 6, 32, 64, 0), on = l1net_run(1, 4, bad1, 6, 32, 64, 11);
    const uint32_t floor = 4 * 32 * 11;
    if (getenv("ORRERY_TEST_VERBOSE")) printf("  l1_net svc_gap: off %u, G 11 %u cycles (floor %u)\n", off, on, floor);
    EXPECT(bad0 == 0 && bad1 == 0, "l1_net svc_gap: wrong bytes off %u on %u", bad0, bad1);
    EXPECT(off < floor, "l1_net svc_gap: off %u cycles, not under the gap's floor %u", off, floor);
    EXPECT(on >= floor && on < floor + 1500, "l1_net svc_gap: G 11 %u cycles (floor %u)", on, floor);
}

// The pipeline timing (Timing::rv_lsu, rv32.h RvPipe) on straight-line code (no loop: no wait detection): 64 dependent
// L1 loads (lw; xor on its result; add to the address), 512 independent ones (8 registers in turn), 512 stores to 512
// regions of 16 bytes, 512 stores to consecutive words (4 a region), each stretch between two wall-clock stamps.
static void test_pipe() {
    auto run = [](uint32_t lsu, uint32_t out[4], uint32_t l0 = 0) {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = lsu;
        tm.rv_l0_lines = l0;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16, RA = 0x20000, X = 21, D = 22, Q = 23;  // (x21: the address, x22: zero, x23: the stores')
        std::vector<uint32_t> p;
        LI(p, X, RA);
        LI(p, Q, 0x24000);
        stamp(p, 0x30000);
        for (int i = 0; i < 64; i++) {
            p.push_back(LW(12, X, 0));
            p.push_back(rvasm::R(0, 12, 12, 4, D, 0x33));  // xor x22, x12, x12
            p.push_back(rvasm::R(0, D, X, 0, X, 0x33));   // add x21, x21, x22
        }
        stamp(p, 0x30004);
        for (int i = 0; i < 512; i++) p.push_back(LW(12 + i % 8, X, 4 * (i % 8)));
        stamp(p, 0x30008);
        for (int i = 0; i < 512; i++) p.push_back(SW(Q, 0, 16 * (i % 64)));
        stamp(p, 0x3000C);
        for (int i = 0; i < 512; i++) p.push_back(SW(Q, 0, 4 * (i % 64)));
        stamp(p, 0x30010);
        finish(p);
        start(chip, a, 0, p);
        sim.run(10000000);
        uint32_t s[5];
        for (int i = 0; i < 5; i++) s[i] = chip.tiles[a]->l1.rd32(0x30000 + 4 * i);
        for (int i = 0; i < 4; i++) out[i] = s[i + 1] - s[i];
    };
    uint32_t off[4], on[4], l0[4];
    run(0, off);
    run(1, on);
    run(1, l0, 4);  // with an L0 of 4 lines of 16 bytes: the dependent loads hit (2 cycles)
    printf("pipe: dependent loads 64 / independent 512 / stores to 512 regions / to 128 regions: off %u / %u / %u / %u, "
           "on %u / %u / %u / %u cycles\n", off[0], off[1], off[2], off[3], on[0], on[1], on[2], on[3]);
    // off: a load holds the core 7, a store 1
    EXPECT(off[0] >= 64 * 9 && off[0] < 64 * 9 + 40, "off dependent %u", off[0]);
    EXPECT(off[1] >= 512 * 7 && off[1] < 512 * 7 + 40, "off independent %u", off[1]);
    EXPECT(off[2] >= 512 && off[2] < 512 + 40, "off stores %u", off[2]);
    // on: a dependent load costs its latency 8 + the xor and the add; independent ones one a cycle (8 in flight, 8
    // cycles each); stores to separate regions one every 5 cycles; 4 to a region one a cycle (a group every 5)
    EXPECT(on[0] >= 64 * 10 && on[0] < 64 * 10 + 40, "on dependent %u", on[0]);
    EXPECT(on[1] >= 512 && on[1] < 512 + 40, "on independent %u", on[1]);
    EXPECT(on[2] >= 511 * 5 && on[2] < 512 * 5 + 40, "on stores to separate regions %u", on[2]);
    EXPECT(on[3] >= 127 * 5 && on[3] < 128 * 5 + 40, "on stores 4 a region %u", on[3]);
    printf("pipe with L0: dependent loads %u, independent %u cycles\n", l0[0], l0[1]);
    EXPECT(l0[0] >= 64 * 4 && l0[0] < 64 * 4 + 40, "L0 dependent %u", l0[0]);
    EXPECT(l0[1] >= 512 && l0[1] < 512 + 40, "L0 independent %u", l0[1]);
}

// rv_store_drain_load 2: word stores to 5 regions of 16 bytes back to back (the queue's
// groups drain one after another, each behind the one before), 2 no-ops, then a load from another region and its use. Mode 1
// holds a load only during a drain that had no backlog (these are all queued behind one another: the load goes on, as
// with the switch off); mode 2 holds it during any drain it comes in, to that drain's end.
static void test_pipe_drain_any() {
    auto run = [](uint32_t mode) -> uint32_t {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = 1;
        tm.rv_store_drain_load = mode;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16, X = 21, D = 22, Q = 23;
        std::vector<uint32_t> p;
        LI(p, X, 0x20000);
        LI(p, Q, 0x24000);
        stamp(p, 0x30000);
        for (int i = 0; i < 5; i++) p.push_back(SW(Q, 0, 16 * i));
        for (int i = 0; i < 2; i++) p.push_back(rvasm::R(0, 0, 0, 0, 0, 0x33));  // (add x0, x0, x0: into the drain)
        p.push_back(LW(12, X, 0));
        p.push_back(rvasm::R(0, 12, 12, 4, D, 0x33));  // xor x22, x12, x12
        p.push_back(rvasm::R(0, D, X, 0, X, 0x33));   // add x21, x21, x22
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t off = run(0), one = run(1), any = run(2);
    if (getenv("ORRERY_TEST_VERBOSE")) printf("  drain any: off %u, mode 1 %u, mode 2 %u cycles\n", off, one, any);
    EXPECT(one == off, "rv_store_drain_load 1: a load during a queued drain is not held (%u vs %u)", one, off);
    EXPECT(any > off, "rv_store_drain_load 2: the load waits for the drain it comes in (%u vs %u)", any, off);
}

// rv_retire_queue and rv_load_ahead (as in device benches): 64 units of an
// L1 load to its own register then 4 independent addis (a chain on x5), L1 latency 8. With the retire-order queue of 8
// the addis run under the load: 5 cycles a unit; a queue of 4 holds the 4th addi until the load is back (9 a
// unit, the device 8.5); rv_load_ahead 4 the same for the addis only (the loads not held by it): 9 as well here
static void test_load_ahead() {
    auto run = [](uint32_t rq, uint32_t ahead) -> uint32_t {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = 1, tm.rv_retire_queue = rq, tm.rv_load_ahead = ahead, tm.rv_load_inflight = 4;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16, X = 21;
        std::vector<uint32_t> p;
        LI(p, X, 0x20000);
        stamp(p, 0x30000);
        for (int u = 0; u < 64; u++) {
            p.push_back(LW(10 + (u % 8), X, 0));
            for (int k = 0; k < 4; k++) p.push_back(ADDI(5, 5, 1));
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t q8 = run(8, 0), q4 = run(4, 0), la4 = run(8, 4), q8b = run(8, 0);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  load ahead: 64 x (lw + 4 addi): queue 8 %u, queue 4 %u, ahead 4 %u cycles\n", q8, q4, la4);
    EXPECT(q8 == q8b, "rv_load_ahead: the same run twice differs (%u vs %u)", q8, q8b);
    EXPECT(q8 >= 64 * 5 && q8 < 64 * 5 + 40, "queue 8: about 5 cycles a unit (%u)", q8);
    EXPECT(q4 >= 64 * 9 && q4 < 64 * 9 + 40, "queue 4: about 9 cycles a unit (%u)", q4);
    EXPECT(la4 >= 64 * 9 && la4 < 64 * 9 + 40, "rv_load_ahead 4: about 9 cycles a unit (%u)", la4);
}

// rv_load_retire / rv_load_rq_bypass (as in device benches): 64 units of an
// L1 load then K independent addis (a chain on x5), the queue of 8. Off, the addis run under the load (K + 1 cycles a
// unit); an L1 load holding its queue entry 15 cycles: K = 4 about 8 cycles a unit (the 8th instruction after a load
// waits for it), K = 8 about 16 (the next load waits), and with the bypass a load is not held by the queue (K = 8: 16
// as well, the addis of the next unit wait); the same run twice, the same
static void test_load_retire() {
    auto run = [](uint32_t K, uint32_t ret, uint32_t byp) -> uint32_t {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = 1, tm.rv_retire_queue = 8, tm.rv_load_inflight = 4, tm.rv_load_retire = ret, tm.rv_load_rq_bypass = byp;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16, X = 21;
        std::vector<uint32_t> p;
        LI(p, X, 0x20000);
        stamp(p, 0x30000);
        for (int u = 0; u < 64; u++) {
            p.push_back(LW(10 + (u % 8), X, 0));
            for (uint32_t k = 0; k < K; k++) p.push_back(ADDI(5, 5, 1));
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t off4 = run(4, 0, 0), on4 = run(4, 15, 0), on8 = run(8, 15, 0), b8 = run(8, 15, 1), b8b = run(8, 15, 1);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  load retire: 64 x (lw + K addi): K 4 off %u, retire 15 %u; K 8 retire 15 %u, + bypass %u cycles\n", off4,
               on4, on8, b8);
    EXPECT(b8 == b8b, "rv_load_retire: the same run twice differs (%u vs %u)", b8, b8b);
    EXPECT(off4 >= 64 * 5 && off4 < 64 * 5 + 40, "off: about 5 cycles a unit (%u)", off4);
    EXPECT(on4 > off4 + 64 && on4 < 64 * 9 + 40, "retire 15, K 4: longer than off, at most ~9 a unit (%u)", on4);
    EXPECT(on8 >= 64 * 15 && on8 < 64 * 16 + 40, "retire 15, K 8: about 15-16 a unit (%u)", on8);
    EXPECT(b8 >= 64 * 15 && b8 < 64 * 16 + 40, "retire 15 + bypass, K 8: about 15-16 a unit (%u)", b8);
}

// rv_load_retire_use (a study switch; a device bench refuted its mode 1: a
// read ends no hold): 64 x (lw; K = 4 addis; add reading the load; 3 addis), and 64 x 8 back-to-back loads + 9 addis.
// Mode 1 frees the read load (faster than retire 15 alone), mode 3 the loads after a group's first (faster on the
// burst), mode 4 not more (in order, the burst's other words retire behind its first anyway), off as retire 15
static void test_load_retire_use() {
    auto run = [](uint32_t use, bool burst) -> uint32_t {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = 1, tm.rv_retire_queue = 8, tm.rv_load_inflight = 4, tm.rv_load_retire = 15, tm.rv_load_rq_bypass = 1;
        tm.rv_load_retire_use = use;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16, X = 21;
        std::vector<uint32_t> p;
        LI(p, X, 0x20000);
        stamp(p, 0x30000);
        for (int u = 0; u < 64; u++) {
            if (burst) {
                for (int k = 0; k < 8; k++) p.push_back(LW(10 + k, X, 4 * k));
                for (int k = 0; k < 9; k++) p.push_back(ADDI(5, 5, 1));
            } else {
                p.push_back(LW(10 + (u % 8), X, 0));
                for (int k = 0; k < 4; k++) p.push_back(ADDI(5, 5, 1));
                p.push_back(R(0, 10 + (u % 8), 5, 0, 5, 0x33));  // add x5, x5, the load
                for (int k = 0; k < 3; k++) p.push_back(ADDI(5, 5, 1));
            }
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t r0 = run(0, false), r1 = run(1, false), r3 = run(3, false), b0 = run(0, true), b3 = run(3, true),
                   b4 = run(4, true), b4b = run(4, true);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  load retire use: read at 5: off %u, use 1 %u, use 3 %u; 8-load burst: off %u, use 3 %u, use 4 %u\n", r0,
               r1, r3, b0, b3, b4);
    EXPECT(b4 == b4b, "rv_load_retire_use: the same run twice differs (%u vs %u)", b4, b4b);
    EXPECT(r1 + 64 * 2 <= r0, "use 1: a read load frees its entry (%u vs off %u)", r1, r0);
    EXPECT(r3 == r0, "use 3: one load a unit is as off (%u vs %u)", r3, r0);
    EXPECT(b3 < b0 && b4 <= b0, "use 3: a burst holds less, 4 not more (%u / %u vs off %u)", b3, b4, b0);
}

// rv_l1_port (as in a device bench): BRISC and NCRISC of one tile, each 64 turns of
// 8 loads and 8 stores (a row moved, its L8 S8) to their own regions. With the port off the two together take as
// long as one alone; with it on (a load holds it 2 cycles, a group's write 2), longer; the same run twice, the same
static void test_l1_port() {
    auto run = [](uint32_t port, bool both) -> uint32_t {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = 1;
        tm.rv_l1_port = port, tm.rv_l1_port_harts = 0x11, tm.rv_l1_port_load = 2, tm.rv_l1_port_store = 2;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16;
        auto prog = [](uint32_t from, uint32_t to, uint32_t at) {
            std::vector<uint32_t> p;
            LI(p, 20, from);
            LI(p, 21, to);
            LI(p, 22, 64);
            stamp(p, at);
            for (int k = 0; k < 8; k++) p.push_back(LW(12 + k, 20, 4 * k));
            for (int k = 0; k < 8; k++) p.push_back(SW(21, 12 + k, 4 * k));
            p.push_back(ADDI(22, 22, -1));
            p.push_back(BNE(22, 0, -17 * 4));
            stamp(p, at + 4);
            finish(p);
            return p;
        };
        start(chip, a, 0, prog(0x20000, 0x20100, 0x30000));
        if (both) start(chip, a, 4, prog(0x21000, 0x21100, 0x30010));
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t off1 = run(0, false), off2 = run(0, true), on1 = run(1, false), on2 = run(1, true), on2b = run(1, true);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  l1 port: off alone %u, together %u; on alone %u, together %u cycles\n", off1, off2, on1, on2);
    EXPECT(off2 == off1, "rv_l1_port 0: BRISC's loop does not depend on NCRISC's (%u vs %u)", off2, off1);
    EXPECT(on1 >= off1, "rv_l1_port 1 alone: no faster than without the port (%u vs %u)", on1, off1);
    EXPECT(on2 > on1, "rv_l1_port 1: the two cores' loads and stores take turns at the port (%u vs %u)", on2, on1);
    EXPECT(on2b == on2, "rv_l1_port 1: the same run, the same cycles (%u vs %u)", on2b, on2);
}

// A load tried again (a yield: here an effect that does nothing every 3 cycles, ORRERY_NOP_EVERY, makes the core's
// L1 loads wait for their turn) must cost what it costs tried once: with rv_load_commit its miss is recorded once the
// load is done. 512 independent L1 loads, at most 4 in flight (rv_load_inflight), on a clone of the engine (where the
// no-op effects run).
static void test_pipe_retry() {
    auto run = [](uint32_t commit, const char* nop) -> uint32_t {
        if (nop) setenv("ORRERY_NOP_EVERY", nop, 1);
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_lsu = 1;
        tm.rv_load_inflight = 4;
        tm.rv_load_commit = commit;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16, X = 21;
        std::vector<uint32_t> p;
        LI(p, X, 0x20000);
        stamp(p, 0x30000);
        for (int i = 0; i < 512; i++) p.push_back(LW(12 + i % 8, X, 4 * (i % 8)));
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
        auto c2 = chip.clone();
        auto s2 = sim.clone_onto(*c2);  // (the clone's engine reads ORRERY_NOP_EVERY)
        unsetenv("ORRERY_NOP_EVERY");
        s2->run(10000000);
        return c2->tiles[a]->l1.rd32(0x30004) - c2->tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t on = run(1, nullptr), on_nop = run(1, "3"), off = run(0, nullptr), off_nop = run(0, "3");
    printf("pipe retry: 512 loads, 4 in flight: rv_load_commit 1 %u / with no-op effects %u cycles; 0 %u / %u\n", on,
           on_nop, off, off_nop);
    EXPECT(on == on_nop, "rv_load_commit 1: the loads take %u cycles, %u with the no-op effects", on, on_nop);
    EXPECT(on == off, "without yields the switch changes nothing: %u vs %u", on, off);
}

// The instruction cache (Timing::rv_icache): a loop of 16 passes over a body of n addi (4 n bytes), on BRISC, with the
// cache off, on (2 KiB, 16-byte lines, a miss 10 cycles), and on with the body's cache emptied once mid-way by a write
// to RISCV_IC_INVALIDATE (what the firmware does before each program).
static void test_icache() {
    auto run = [](uint32_t ic, uint32_t n, bool inval) {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_icache = ic;
        tm.rv_ic_miss = 10;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16;
        std::vector<uint32_t> p;
        LI(p, 20, 16);            // x20: passes left
        LI(p, 21, 0xFFEF02E4u);   // x21: TENSIX_CFG_BASE + 4 x 185, RISCV_IC_INVALIDATE (Blackhole)
        LI(p, 22, inval ? 8 : 0);  // x22: the pass before which the caches are emptied (0: never)
        LI(p, 23, 0x1F);
        stamp(p, 0x30000);
        const size_t top = p.size();
        p.push_back(BNE(20, 22, 8));  // (not the chosen pass: skip the write)
        p.push_back(SW(21, 23, 0));
        for (uint32_t i = 0; i < n; i++) p.push_back(ADDI(5, 5, 1));
        p.push_back(ADDI(20, 20, -1));
        p.push_back(B(0, 20, 0, 8));  // beq x20, x0: out (a JAL back: the body is past a branch's reach)
        p.push_back(JAL(0, -int32_t(4 * (p.size() - top))));
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
        sim.run(10000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t small_off = run(0, 64, false), small_on = run(1, 64, false), big_off = run(0, 1024, false);
    const uint32_t big_on = run(1, 1024, false), small_inval = run(1, 64, true);
    printf("icache: 64 addi x 16: off %u, on %u, emptied once %u; 1,024 addi x 16: off %u, on %u cycles\n", small_off,
           small_on, small_inval, big_off, big_on);
    // 64 + 4 instructions (17 or 18 lines, and the stamp's after the loop): missed once each; emptied once: the loop's
    // lines once more; 1,028 (257 or 258 lines, the cache 128): every line every pass
    EXPECT(small_on - small_off >= 17 * 10 && small_on - small_off <= 20 * 10, "small %u -> %u", small_off, small_on);
    EXPECT(small_inval - small_on >= 17 * 10 && small_inval - small_on <= 19 * 10, "emptied %u -> %u", small_on,
           small_inval);
    EXPECT(big_on - big_off >= 16 * 257 * 10 && big_on - big_off <= (16 * 258 + 3) * 10, "big %u -> %u", big_off,
           big_on);
}

// The divider by operands (Timing::rv_div, the device's values): 64 divu each of 0x7 / 0, 0x7 / 1, 0x7 / 3 (3 bits: 6),
// 0xFFFFFFFF / 3 (32 bits: 33), 0x1A5A / 3 (13 bits: 18), and 64 signed div of -2^31 / -1 (2), on BRISC; off: cpi.div
// each.
static void test_div() {
    auto run = [](uint32_t on, uint32_t out[6]) {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.rv_div = on;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 16;
        const uint32_t cases[6][3] = {{7, 0, 5}, {7, 1, 5}, {7, 3, 5}, {0xFFFFFFFFu, 3, 5}, {0x80000000u, 0xFFFFFFFFu, 4},
                                      {0x1A5A, 3, 5}};
        std::vector<uint32_t> p;
        stamp(p, 0x30000);
        for (int c = 0; c < 6; c++) {
            LI(p, 12, cases[c][0]);
            LI(p, 13, cases[c][1]);
            stamp(p, 0x30010 + 8 * c);
            for (int i = 0; i < 64; i++) p.push_back(rvasm::R(1, 13, 12, cases[c][2], 14, 0x33));  // div(u) x14, x12, x13
            stamp(p, 0x30014 + 8 * c);
        }
        finish(p);
        start(chip, a, 0, p);
        sim.run(10000000);
        for (int c = 0; c < 6; c++)
            out[c] = chip.tiles[a]->l1.rd32(0x30014 + 8 * c) - chip.tiles[a]->l1.rd32(0x30010 + 8 * c);
        // (the stamps are the clock's low word: the core's own time too, so that a cost below cpi.div cannot wrap)
        EXPECT(sim.hart_info(a, 0).t < 100000, "the core's time %llu", (unsigned long long)sim.hart_info(a, 0).t);
    };
    uint32_t off[6], on[6];
    run(0, off);
    run(1, on);
    printf("div: by 0 / by 1 / 3 bits / 32 bits / -2^31 by -1 / 13 bits: off %u / %u / %u / %u / %u / %u, on %u / %u / %u "
           "/ %u / %u / %u\n", off[0], off[1], off[2], off[3], off[4], off[5], on[0], on[1], on[2], on[3], on[4], on[5]);
    const uint32_t want[6] = {2, 2, 6, 33, 2, 18}, cpi_div = orrery::Timing().cpi[size_t(orrery::Cls::Div)];
    for (int c = 0; c < 6; c++) {
        EXPECT(off[c] >= 64 * cpi_div && off[c] < 64 * cpi_div + 20, "off case %d %u", c, off[c]);
        EXPECT(on[c] >= 64 * want[c] && on[c] < 64 * want[c] + 20, "on case %d %u", c, on[c]);
    }
}

static void test_tensix_handover() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    tm.tt_cost[TT_OP_UNPACR] = 40;
    tm.tt_cost[TT_OP_MVMUL] = 16;
    orrery::Sim sim(chip, tm);
    uint32_t a = 3;
    const uint32_t k = 64;
    // TRISC0 (unpack): k x (UNPACR SrcA set_dat_valid, UNPACR SrcB set_dat_valid)
    // TRISC1 (math): k x MVMUL clear_dvalid=3, then STALLWAIT for the FPU and stamp
    uint32_t unpa = (TT_OP_UNPACR << 24) | (1u << 15) | (1u << 7);   // ovrd_thread_id (bit 7)? set below from the table
    (void)unpa;
    auto field = [](const char* op, const char* f) {
        const orrery::TtOpInfo* o = nullptr;
        for (int c = 0; c < 256 && !o; c++)
            if (orrery::tt_op(uint8_t(c)) && !strcmp(orrery::tt_op(uint8_t(c))->name, op)) o = orrery::tt_op(uint8_t(c));
        int i = orrery::tt_field_index(o, f);
        return std::pair<uint32_t, uint32_t>{o->args[i].hi, o->args[i].lo};
    };
    auto set = [&](uint32_t w, const char* op, const char* f, uint32_t v) {
        auto [hi, lo] = field(op, f);
        return w | (v << lo);
    };
    uint32_t ua = set(set((TT_OP_UNPACR << 24), "UNPACR", "ovrd_thread_id", 1), "UNPACR", "set_dat_valid", 1);
    ua = set(ua, "UNPACR", "last", 1);
    uint32_t ub = set(ua, "UNPACR", "unpack_block_selection", 1);
    uint32_t mm = set(TT_OP_MVMUL << 24, "MVMUL", "clear_dvalid", 3);
    uint32_t sw = set(set(TT_OP_STALLWAIT << 24, "STALLWAIT", "wait_res", 0x10), "STALLWAIT", "stall_res", 0x40);
    std::vector<uint32_t> p0, p1;
    for (uint32_t i = 0; i < k; i++) {
        p0.push_back(TTI(ua));
        p0.push_back(TTI(ub));
    }
    finish(p0);
    stamp(p1, 0x30000);
    for (uint32_t i = 0; i < k; i++) p1.push_back(TTI(mm));
    p1.push_back(TTI(sw));
    // wait until thread 1 is idle (PC_BUF TENSIX_SYNC read), then stamp
    LI(p1, 12, 0xFFE80004u);
    p1.push_back(LW(13, 12, 0));
    stamp(p1, 0x30004);
    finish(p1);
    start(chip, a, 1, p0);
    start(chip, a, 2, p1);
    sim.run(1000000);
    uint32_t s0 = chip.tiles[a]->l1.rd32(0x30000), s1 = chip.tiles[a]->l1.rd32(0x30004);
    // unpacking bounds it: 2k UNPACRs, two unpackers in parallel, 40 cycles each -> about k * 40
    printf("tensix: %u MVMULs fed by %u UNPACRs in %u cycles (unpack bound %u), %llu Tensix instructions, %llu events\n",
           k, 2 * k, s1 - s0, k * 40, (unsigned long long)sim.stats.tt_insts, (unsigned long long)sim.stats.events);
    EXPECT(sim.stats.tt_insts == 3 * k + 1, "Tensix instructions %llu", (unsigned long long)sim.stats.tt_insts);
    EXPECT(s1 - s0 >= k * 40 && s1 - s0 < k * 40 + 200, "%u cycles", s1 - s0);
}

// tt_dest_raw: the math thread's MVMULs (clear_dvalid 0: Src stays valid) write Dest rows by the
// thread's Dest counter (ADDR_MOD all zero increments after reset): k MVMULs on the same block go at L each; with
// SETRWC moving the counter between two blocks (rwc_d 0 / 8) each block is written every second MVMUL, so a pair goes
// at L; off, the MVMULs go at their cost.
static void test_tensix_dest_raw() {
    auto run = [](uint32_t L, bool two) {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.tt_cost[TT_OP_UNPACR] = 4;
        tm.tt_cost[TT_OP_MVMUL] = 1;
        tm.tt_cost[TT_OP_SETRWC] = 1;
        tm.tt_dest_raw = L;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 3, k = 64;
        auto field = [](const char* op, const char* f) {
            const orrery::TtOpInfo* o = nullptr;
            for (int c = 0; c < 256 && !o; c++)
                if (orrery::tt_op(uint8_t(c)) && !strcmp(orrery::tt_op(uint8_t(c))->name, op)) o = orrery::tt_op(uint8_t(c));
            int i = orrery::tt_field_index(o, f);
            return std::pair<uint32_t, uint32_t>{o->args[i].hi, o->args[i].lo};
        };
        auto set = [&](uint32_t w, const char* op, const char* f, uint32_t v) {
            auto [hi, lo] = field(op, f);
            return w | (v << lo);
        };
        uint32_t ua = set(set((TT_OP_UNPACR << 24), "UNPACR", "ovrd_thread_id", 1), "UNPACR", "set_dat_valid", 1);
        ua = set(ua, "UNPACR", "last", 1);
        const uint32_t ub = set(ua, "UNPACR", "unpack_block_selection", 1);
        const uint32_t mm = TT_OP_MVMUL << 24;  // (clear_dvalid 0, addr_mode 0, dst 0)
        const uint32_t r0 = set(TT_OP_SETRWC << 24, "SETRWC", "bit_mask", 4);
        const uint32_t r8 = set(r0, "SETRWC", "rwc_d", 8);
        const uint32_t sw = set(set(TT_OP_STALLWAIT << 24, "STALLWAIT", "wait_res", 0x10), "STALLWAIT", "stall_res", 0x40);
        std::vector<uint32_t> p0, p1;
        p0.push_back(TTI(ua));
        p0.push_back(TTI(ub));
        finish(p0);
        // wait for both Src banks (STALLWAIT on SrcA / SrcB valid), then stamp, the MVMULs, wait for the FPU, stamp
        p1.push_back(TTI(set(set(TT_OP_STALLWAIT << 24, "STALLWAIT", "wait_res", 0x180), "STALLWAIT", "stall_res", 0x40)));
        LI(p1, 12, 0xFFE80004u);
        p1.push_back(LW(13, 12, 0));
        stamp(p1, 0x30000);
        for (uint32_t i = 0; i < k; i++) {
            if (two) p1.push_back(TTI(i % 2 ? r8 : r0));
            p1.push_back(TTI(mm));
        }
        p1.push_back(TTI(sw));
        LI(p1, 12, 0xFFE80004u);
        p1.push_back(LW(13, 12, 0));
        stamp(p1, 0x30004);
        finish(p1);
        start(chip, a, 1, p0);
        start(chip, a, 2, p1);
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t off = run(0, false), on = run(6, false), off2 = run(0, true), on2 = run(6, true);
    printf("tt_dest_raw: 64 MVMULs on one block off %u / L 6 %u cycles; on two blocks by SETRWC off %u / L 6 %u\n", off,
           on, off2, on2);
    EXPECT(off < 64 + 60, "off %u", off);
    EXPECT(on >= 63 * 6 && on < 64 * 6 + 60, "one block %u", on);
    EXPECT(on2 >= 31 * 6 && on2 < 32 * 6 + 128 + 60 && on2 < on, "two blocks %u", on2);
    EXPECT(off2 < 2 * 64 + 60, "off two blocks %u", off2);
}

// Timing::tt_push_q4: TRISC1 pushes n SFPNOPs word by word between two stamps of the wall clock. Off,
// one a cycle; at 5 / 4 cycles a push with a burst of 8 (GCRA: tau 7 x 5 quarters), the first 36 go back to back and
// the rest at 1.25 cycles each; a run of 8 pushes with two RISC instructions between (a device bench's units) does
// not wait.
static void test_tt_push_rate() {
    auto run = [](uint32_t q4, uint32_t n, uint32_t gap) {
        orrery::ChipSpec spec = orrery::chip_spec_default();
        orrery::Chip chip(spec, 0xC0);
        orrery::Timing tm;
        tm.tt_cost[TT_OP_SFPNOP] = 1;
        tm.tt_push_q4 = q4;
        tm.tt_push_burst = 8;
        orrery::Sim sim(chip, tm);
        const uint32_t a = 3;
        std::vector<uint32_t> p;
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) {
            p.push_back(TTI(TT_OP_SFPNOP << 24));
            if (gap && i % 8 == 7)
                for (uint32_t g = 0; g < gap; g++) p.push_back(ADDI(0, 0, 0));
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 2, p);
        sim.run(1000000);
        return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
    };
    const uint32_t off = run(0, 160, 0), on = run(5, 160, 0), offg = run(0, 160, 2), ong = run(5, 160, 2);
    printf("tt_push_q4: 160 pushes off %u / 5 quarters, burst 8 %u cycles; in runs of 8 with 2 RISC instructions "
           "between off %u / on %u\n", off, on, offg, ong);
    EXPECT(on >= off + 28 && on <= off + 34, "160 pushes off %u on %u (expected about +31)", off, on);
    EXPECT(ong <= offg + 2, "runs of 8 off %u on %u", offg, ong);
}

// A matmul-like pipeline on every working tile: BRISC reads 2 KiB tiles from DRAM into a 2-slot buffer (waiting
// for room, then for the response counter), TRISC0 waits for each tile, unpacks it (two UNPACRs) and frees the
// slot once the thread is idle, TRISC1 runs one MVMUL per tile. Checks it completes; prints the engine's speed.
static void test_scale(uint32_t n_iter) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    chip.keep_payload = false;
    orrery::Timing tm;
    tm.tt_cost[TT_OP_UNPACR] = 40;
    tm.tt_cost[TT_OP_MVMUL] = 16;
    orrery::Sim sim(chip, tm);
    const uint32_t ACK = 0x20000, RECV = 0x20010, CB = 0x40000, PCSYNC = 0xFFE80004u;
    auto field = [](const char* op, const char* f) {
        for (int c = 0; c < 256; c++) {
            const orrery::TtOpInfo* o = orrery::tt_op(uint8_t(c));
            if (o && !strcmp(o->name, op)) return uint32_t(o->args[orrery::tt_field_index(o, f)].lo);
        }
        return 0u;
    };
    uint32_t ua = (TT_OP_UNPACR << 24) | (1u << field("UNPACR", "ovrd_thread_id")) | (1u << field("UNPACR", "set_dat_valid")) |
                  (1u << field("UNPACR", "last"));
    uint32_t ub = ua | (1u << field("UNPACR", "unpack_block_selection"));
    uint32_t mm = (TT_OP_MVMUL << 24) | (3u << field("MVMUL", "clear_dvalid"));
    std::vector<uint32_t> tiles;
    for (auto& t : chip.tiles)
        if (!t->clock_off && t->kind == 'T') tiles.push_back(t->id);  // the Tensix tiles
    for (uint32_t tid : tiles) {
        uint32_t me = chip.tiles[tid]->noc[0].id_logical;  // the tile as its own NoC 0 names it (translated)
        uint32_t dram = (17 + (tid & 1)) | ((12 + tid % 12) << 6);
        std::vector<uint32_t> b;
        LI(b, 5, N0);
        LI(b, 21, n_iter);
        LI(b, 22, ACK);
        LI(b, 23, RECV);
        b.push_back(ADDI(20, 0, 0));
        // constant command fields
        LI(b, 6, dram); b.push_back(SW(5, 6, 0x8));
        b.push_back(SW(5, 0, 0x4));
        LI(b, 6, me); b.push_back(SW(5, 6, 0x14));
        b.push_back(SW(5, 0, 0x10));
        LI(b, 6, 0x10); b.push_back(SW(5, 6, 0x1C));
        LI(b, 6, 2048); b.push_back(SW(5, 6, 0x20));
        LI(b, 24, CB);
        // loop:
        uint32_t loop = uint32_t(b.size());
        b.push_back(LW(2, 22, 0));                 // wait for a free slot: i < ack + 2
        b.push_back(ADDI(2, 2, 2));
        b.push_back(B(6, 20, 2, 8));               // bltu i, ack+2 -> skip the jump
        b.push_back(JAL(0, -12));
        b.push_back(I(0x13, 6, 1, 20, 11));        // slli x6, i, 11 (i * 2048: the DRAM offset)
        b.push_back(SW(5, 6, 0x0));                // TARG_LO
        b.push_back(I(0x13, 7, 7, 20, 1));         // andi x7, i, 1
        b.push_back(I(0x13, 7, 1, 7, 11));         // slli x7, x7, 11
        b.push_back(R(0, 24, 7, 0, 7, 0x33));      // add x7, x7, CB
        b.push_back(SW(5, 7, 0xC));                // RET_LO
        b.push_back(ADDI(7, 0, 1));
        b.push_back(SW(5, 7, 0x40));               // issue
        b.push_back(ADDI(7, 20, 1));
        b.push_back(LW(2, 5, 0x208));              // wait for the response counter
        b.push_back(BNE(2, 7, -4));
        b.push_back(SW(23, 7, 0));                 // RECV = i + 1
        b.push_back(ADDI(20, 20, 1));
        b.push_back(BNE(20, 21, -int32_t(4 * (b.size() - loop))));
        finish(b);
        std::vector<uint32_t> u;
        LI(u, 21, n_iter);
        LI(u, 22, ACK);
        LI(u, 23, RECV);
        LI(u, 12, PCSYNC);
        u.push_back(ADDI(20, 0, 0));
        uint32_t uloop = uint32_t(u.size());
        u.push_back(LW(2, 23, 0));                 // wait for tile i: i < recv
        u.push_back(B(6, 20, 2, 8));
        u.push_back(JAL(0, -8));
        u.push_back(TTI(ua));
        u.push_back(TTI(ub));
        u.push_back(LW(13, 12, 0));                // until the thread is idle
        u.push_back(ADDI(20, 20, 1));
        u.push_back(SW(22, 20, 0));                // ACK = i + 1
        u.push_back(BNE(20, 21, -int32_t(4 * (u.size() - uloop))));
        finish(u);
        std::vector<uint32_t> m;
        LI(m, 21, n_iter);
        m.push_back(ADDI(20, 0, 0));
        m.push_back(TTI(mm));
        m.push_back(ADDI(20, 20, 1));
        m.push_back(BNE(20, 21, -8));
        LI(m, 12, 0xFFE80004u);
        m.push_back(LW(13, 12, 0));
        stamp(m, 0x30004);
        finish(m);
        sim.add_payload_range(tid, CB, CB + 4096);
        start(chip, tid, 0, b);
        start(chip, tid, 1, u);
        start(chip, tid, 2, m);
    }
    auto t0 = std::chrono::steady_clock::now();
    sim.run(100000000);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    uint32_t last = 0, ok = 0;
    for (uint32_t tid : tiles) {
        uint32_t s = chip.tiles[tid]->l1.rd32(0x30004);
        last = std::max(last, s);
        ok += s != 0;
    }
    uint64_t instr = 0;
    for (auto v : sim.stats.instret) instr += v;
    size_t held = 0;
    for (auto& t : chip.tiles) held += t->l1.bytes_held();
    printf("scale: %zu tiles x %u tiles of 2 KiB: done %u / %zu, end %u cycles, %llu events, %llu RISC instructions, "
           "%llu Tensix, %llu NoC, %llu parks, %llu yields; %.1f ms wall, L1 held %zu KiB\n",
           tiles.size(), n_iter, ok, tiles.size(), last, (unsigned long long)sim.stats.events,
           (unsigned long long)instr, (unsigned long long)sim.stats.tt_insts, (unsigned long long)sim.stats.noc_txns,
           (unsigned long long)sim.stats.parks, (unsigned long long)sim.stats.yields, ms, held / 1024);
    EXPECT(ok == tiles.size(), "%u of %zu tiles finished", ok, tiles.size());
}

// dram_write_issue: a far core's DRAM write (issued first, reaching the channel late) and a near core's 8 KiB read of
// the same channel issued just after it. Off, the write books the channel from its arrival and the read (arriving
// earlier at an idle channel) is served after it; on, the write takes the channel from its issue and the read goes at
// once. dram_write_min_cycles: 16 writes of 32 B to one channel hold it at least 16 x the minimum.
static uint32_t dram_pair(orrery::Timing tm, uint32_t far, uint32_t near, uint32_t* wr16) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    chip.keep_payload = false;
    orrery::Sim sim(chip, tm);
    const uint32_t cf = coord(spec, far), cn = coord(spec, near), dch = 17 | (12 << 6);
    sim.add_payload_range(near, 0x40000, 0x50000);
    std::vector<uint32_t> pf, pn;
    LI(pf, 5, N0);
    for (uint32_t i = 0; i < (wr16 ? 16u : 1u); i++) cmd(pf, 0x40000, cf, 0x2000000u + i * 64, dch, 0x02 | 0x10, 32, 0);
    LI(pf, 8, wr16 ? 16 : 1);
    pf.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
    pf.push_back(BNE(2, 8, -4));
    stamp(pf, 0x30004);
    finish(pf);
    LI(pn, 5, N0);
    for (int i = 0; i < 12; i++) pn.push_back(ADDI(0, 0, 0));  // (after the far core's issue)
    stamp(pn, 0x30000);
    cmd(pn, 0x1000000u, dch, 0x40000, cn, 0x10, 8192, 0);
    LI(pn, 8, 1);
    pn.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
    pn.push_back(BNE(2, 8, -4));
    stamp(pn, 0x30004);
    finish(pn);
    if (!wr16) start(chip, near, 0, pn);  // (the 16 writes alone)
    start(chip, far, 0, pf);
    sim.run(1000000);
    if (wr16) {
        *wr16 = chip.tiles[far]->l1.rd32(0x30004);
        return 0;
    }
    return chip.tiles[near]->l1.rd32(0x30004) - chip.tiles[near]->l1.rd32(0x30000);
}

static void test_dram_writes() {
    orrery::Timing off;  // (reads by the request network, served at the endpoint when they get there: timing.json's)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.dram_port_bytes_per_cycle = 45;
    off.dram_port_request_cycles = 6, off.noc_hop = 9, off.noc_return_wrap = 1, off.dram_latency = 135;
    orrery::Timing on = off;
    on.dram_write_issue = 1;
    uint32_t best = 0, best_far = 0, best_near = 0;
    for (uint32_t far : {3u, 5u, 33u, 61u, 89u, 117u, 131u}) {
        for (uint32_t near : {0u, 14u, 112u}) {
            const uint32_t a = dram_pair(off, far, near, nullptr), b = dram_pair(on, far, near, nullptr);
            if (a > b && a - b > best) best = a - b, best_far = far, best_near = near;
            if (getenv("ORRERY_TEST_VERBOSE")) printf("  far %u near %u: off %u on %u\n", far, near, a, b);
            EXPECT(b <= a, "write issue on: the read took %u cycles, off %u (far %u, near %u)", b, a, far, near);
        }
    }
    printf("dram writes: the read behind a far write, off - on up to %u cycles (far tile %u, near %u)\n", best,
           best_far, best_near);
    EXPECT(best > 20, "no case where the write's late booking delayed the read (%u)", best);
    uint32_t w8 = 0, w0 = 0;
    orrery::Timing m8 = on;
    m8.dram_write_min_cycles = 8;
    dram_pair(on, 3, 0, &w0);
    dram_pair(m8, 3, 0, &w8);
    // (the 16 writes leave the core about 40 cycles apart: the minimum shows only past that; at 64 cycles each the
    // channel holds them about 16 x 64 cycles)
    uint32_t w64 = 0;
    orrery::Timing m64 = on;
    m64.dram_write_min_cycles = 64;
    dram_pair(m64, 3, 0, &w64);
    printf("dram writes: 16 x 32 B acked at %u cycles; dram_write_min_cycles 8: %u, 64: %u\n", w0, w8, w64);
    EXPECT(w8 >= w0 && w64 > w0 + 15 * 64 - 16 * 45, "min cycles: %u, 8: %u, 64: %u", w0, w8, w64);
}

// The partial DRAM writes (as in a device bench): one core posts 16 writes of 32 B into one channel (acked at the end),
// every write to the same address (stride 0) or each to its own 64 B atom (stride 64). dram_pw_same R: the writes to
// one atom take the channel at least R cycles apart, the writes to atoms of their own do not wait; dram_pw_recent W:
// with dram_write_partial_cycles P, only the first write to the atom pays P, the rest find it written less than W
// cycles before.
static uint32_t dram_pw16(const orrery::Timing& tm, uint32_t stride) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    chip.keep_payload = false;
    orrery::Sim sim(chip, tm);
    const uint32_t far = 3, cf = coord(spec, far), dch = 17 | (12 << 6);
    std::vector<uint32_t> pf;
    LI(pf, 5, N0);
    for (uint32_t i = 0; i < 16; i++) cmd(pf, 0x40000, cf, 0x2000000u + i * stride, dch, 0x02 | 0x10, 32, 0);
    LI(pf, 8, 16);
    pf.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
    pf.push_back(BNE(2, 8, -4));
    stamp(pf, 0x30004);
    finish(pf);
    start(chip, far, 0, pf);
    sim.run(1000000);
    return chip.tiles[far]->l1.rd32(0x30004);
}

// rv_mmio_use: 16 loads of the wall clock, each followed by an add that uses it (dep)
// or by an independent add then the use (indep); with the pipeline timing on, the switch adds its cycles to each load
// whose use comes right behind it only
static void mmio_use16(orrery::Timing tm, bool dep, uint32_t* cycles) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    tm.rv_lsu = 1;
    orrery::Sim sim(chip, tm);
    std::vector<uint32_t> p;
    LI(p, 12, WALL);
    stamp(p, 0x30000);
    for (int i = 0; i < 16; i++) {
        p.push_back(LW(13, 12, 0));
        if (dep) {
            p.push_back(R(0, 13, 14, 0, 14, 0x33));  // add x14, x14, x13
            p.push_back(ADDI(15, 15, 1));
        } else {
            p.push_back(ADDI(15, 15, 1));
            p.push_back(R(0, 13, 14, 0, 14, 0x33));  // add x14, x14, x13
        }
    }
    stamp(p, 0x30004);
    finish(p);
    start(chip, 15, 0, p);
    sim.run(1000000);
    const orrery::Tile& t = *chip.tiles[15];
    *cycles = t.l1.rd32(0x30004) - t.l1.rd32(0x30000);
}

static void test_rv_mmio_use() {
    orrery::Timing off;
    uint32_t d0, i0, d2, i2;
    mmio_use16(off, true, &d0), mmio_use16(off, false, &i0);
    orrery::Timing on = off;
    on.rv_mmio_use = 2;
    mmio_use16(on, true, &d2), mmio_use16(on, false, &i2);
    printf("rv_mmio_use: 16 MMIO loads, the use right behind / one instruction between: off %u / %u cycles, 2: %u / %u\n",
           d0, i0, d2, i2);
    EXPECT(d0 == i0, "off: the order changed the time (%u / %u)", d0, i0);
    EXPECT(d2 == d0 + 16 * 2, "the uses right behind: %u -> %u", d0, d2);
    EXPECT(i2 == i0 + 16 * 1, "one instruction between: %u -> %u (1 a load hidden)", i0, i2);
}

static void test_dram_partial_writes() {
    orrery::Timing off;
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.dram_port_bytes_per_cycle = 45;
    off.dram_port_request_cycles = 6, off.noc_hop = 9, off.noc_return_wrap = 1, off.dram_latency = 135;
    off.dram_write_issue = 1;
    const uint32_t same0 = dram_pw16(off, 0), own0 = dram_pw16(off, 64);
    orrery::Timing r = off;
    r.dram_pw_same = 100;
    const uint32_t same_r = dram_pw16(r, 0), own_r = dram_pw16(r, 64);
    orrery::Timing p = off;
    p.dram_write_partial_cycles = 100;
    const uint32_t same_p = dram_pw16(p, 0);
    orrery::Timing pw = p;
    pw.dram_pw_recent = 1000;
    const uint32_t same_pw = dram_pw16(pw, 0), own_pw = dram_pw16(pw, 64);
    printf("dram partial writes: 16 x 32 B acked at %u (one address) / %u (own atoms) cycles; dram_pw_same 100: %u / %u; "
           "dram_write_partial_cycles 100: %u, + dram_pw_recent 1000: %u / %u\n", same0, own0, same_r, own_r, same_p,
           same_pw, own_pw);
    EXPECT(same0 == own0, "off: the address changed the time (%u / %u)", same0, own0);
    EXPECT(same_r >= same0 + 15 * 100 - 16 * 45 && own_r == own0, "dram_pw_same: %u / %u (off %u)", same_r, own_r, own0);
    EXPECT(same_p >= same0 + 15 * 100 - 16 * 45, "dram_write_partial_cycles: %u (off %u)", same_p, same0);
    EXPECT(same_pw < same0 + 2 * 100 && own_pw == same_p, "dram_pw_recent: %u / %u (partial alone %u, off %u)", same_pw,
           own_pw, same_p, same0);
}

// DRAM writes through the flit-level network (dram_write_net): W writer tiles each write 8 x 2 KB (acked) to one DRAM
// endpoint, then reads 2 KB of DRAM; the bytes land in the channel as with the bookings (off), and the network's time is
// at least the channel's (W x 8 x 2 KB / dram_bytes_per_cycle) and not far above it; with the NIU holding at most 2 writes
// (dram_write_net_cmdq), and with the set of DRAM-write switches (the links' bookings by turns, the reads held
// behind the NIU's writes, the endpoint's write buffer, the links' rate) the same bytes.
static uint32_t wnet_run(const orrery::Timing& tm, uint32_t writers, uint32_t& bad) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t dch = 17 | (12 << 6), n = 8, len = 2048;
    std::vector<uint32_t> ws;  // (writer tiles: the left half's columns 1-6, where a physical coordinate is its own)
    for (uint32_t a = 15; ws.size() < writers && a < chip.tiles.size(); a += 2)
        if (a % 14 >= 1 && a % 14 <= 6) ws.push_back(a);
    for (uint32_t w = 0; w < writers; w++) {
        const uint32_t a = ws[w], ca = coord(spec, a);
        std::vector<uint8_t> src(n * len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 5 + w * 11 + 1);
        chip.tiles[a]->l1.write(0x50000, src.data(), uint32_t(src.size()));
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) cmd(p, 0x50000 + i * len, ca, 0x2000000u + (w * n + i) * len, dch, 0x02 | 0x10, len, 0);
        // a read of DRAM right behind the writes (dram_write_net_rdhold: held in the NIU until a write's tail is in)
        cmd(p, 0x1000000u, dch, 0x60000, ca, 0x10, len, 0);
        LI(p, 8, 1);
        p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
        p.push_back(BNE(2, 8, -4));
        LI(p, 8, n);
        p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
        p.push_back(BNE(2, 8, -4));
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
    }
    sim.run(10000000);
    const uint32_t ch = chip.coord_kind(dch).second;  // (its DRAM channel)
    uint32_t worst = 0;
    bad = 0;
    for (uint32_t w = 0; w < writers; w++) {
        const uint32_t a = ws[w];
        worst = std::max(worst, chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000));
        std::vector<uint8_t> src(n * len), got(n * len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 5 + w * 11 + 1);
        chip.dram[ch].read(0x2000000u + w * n * len, got.data(), uint32_t(got.size()));
        bad += got != src;
    }
    return worst;
}

// Writes to a core's L1 through the flit-level network (l1_write_net): W writers above B in its column each write 4 KiB
// to B, then a posted atomic +1 on B's semaphore; B waits for W, then copies each writer's last data word. The bytes all
// land; with l1_write_net 2 (atomics in the network behind the writes) B never sees a semaphore before the data; with
// l1_write_net_early a lone write lands within a few cycles of the bookings' time (lone: 1 writer, 2 KiB).
static uint32_t l1net_run(const orrery::Timing& tm, uint32_t W, uint32_t len, uint32_t& bad, uint32_t& stale) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t b = 15 + 14 * 7, cb = coord(spec, b);
    std::vector<uint32_t> pb;
    LI(pb, 1, 0x20000);
    LI(pb, 3, W);
    pb.push_back(LW(2, 1, 0));
    pb.push_back(BNE(2, 3, -4));
    stamp(pb, 0x30000);
    for (uint32_t w = 0; w < W; w++) {
        LI(pb, 6, 0x50000 + w * len + len - 4);
        pb.push_back(LW(4, 6, 0));
        LI(pb, 6, 0x31000 + 4 * w);
        pb.push_back(SW(6, 4, 0));
    }
    finish(pb);
    start(chip, b, 0, pb);
    for (uint32_t w = 0; w < W; w++) {
        const uint32_t a = 15 + 14 * w, ca = coord(spec, a);
        std::vector<uint8_t> src(len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 7 + w * 13 + 3);
        chip.tiles[a]->l1.write(0x40000, src.data(), len);
        std::vector<uint32_t> pa;
        LI(pa, 5, N0);
        stamp(pa, 0x30000);
        cmd(pa, 0x40000, ca, 0x50000 + w * len, cb, 0x02, len, 0);
        cmd(pa, 0x20000, cb, 0x20100, ca, 0x01, 0x107C, 1);
        finish(pa);
        start(chip, a, 0, pa);
    }
    sim.run(1000000);
    bad = stale = 0;
    for (uint32_t w = 0; w < W; w++) {
        std::vector<uint8_t> src(len), got(len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 7 + w * 13 + 3);
        chip.tiles[b]->l1.read(0x50000 + w * len, got.data(), len);
        bad += got != src;
        uint32_t last;
        memcpy(&last, src.data() + len - 4, 4);
        stale += chip.tiles[b]->l1.rd32(0x31000 + 4 * w) != last;
    }
    bad += chip.tiles[b]->l1.rd32(0x20000) != W;
    return chip.tiles[b]->l1.rd32(0x30000) - chip.tiles[15]->l1.rd32(0x30000);
}

static void test_l1_write_net() {
    orrery::Timing off;  // (timing.json's links and request network)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.noc_hop = 9, off.noc_return_wrap = 1;
    off.noc_link_bytes_per_cycle = 60, off.noc_link_mode = 7;
    orrery::Timing on = off;
    on.l1_write_net = 1, on.noc_l1_net_classes = 2, on.noc_l1_net_resp_vcs = 2, on.noc_l1_net_buf = 12;
    on.noc_l1_net_req_buf = 32, on.noc_l1_net_pool = 40, on.noc_l1_net_slave = 6, on.noc_l1_net_link_bytes = 60;
    orrery::Timing two = on, two_e = on;
    two.l1_write_net = 2, two_e.l1_write_net = 2, two_e.l1_write_net_early = 1;
    uint32_t bad, stale;
    const uint32_t lone_off = l1net_run(off, 1, 2048, bad, stale);
    EXPECT(bad == 0 && stale == 0, "l1_write_net off, a lone write: wrong bytes %u, stale %u", bad, stale);
    const uint32_t lone_on = l1net_run(on, 1, 2048, bad, stale);
    EXPECT(bad == 0, "l1_write_net 1, a lone write: wrong bytes %u", bad);
    const uint32_t lone_e = l1net_run(two_e, 1, 2048, bad, stale);
    EXPECT(bad == 0 && stale == 0, "l1_write_net 2 early, a lone write: wrong bytes %u, stale %u", bad, stale);
    uint32_t st[4] = {}, tt[4] = {};
    const orrery::Timing* sets[4] = {&off, &on, &two, &two_e};
    for (int k = 0; k < 4; k++) {
        tt[k] = l1net_run(*sets[k], 6, 4096, bad, st[k]);
        EXPECT(bad == 0, "l1_write_net set %d, 6 writers: wrong bytes / semaphore %u", k, bad);
    }
    orrery::Timing ser = off;  // (the bookings with the far NIU's atomics behind its port's writes)
    ser.noc_atomic_serial = 1;
    uint32_t st_ser = 0;
    const uint32_t t_ser = l1net_run(ser, 6, 4096, bad, st_ser);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  l1_write_net: a lone 2 KiB write seen at off %u / 1 %u / 2 early %u cycles; 6 writers x 4 KiB: off %u "
               "(stale %u), off + noc_atomic_serial 1 %u (stale %u), 1 %u (stale %u), 2 %u (stale %u), 2 early %u "
               "(stale %u)\n", lone_off, lone_on, lone_e, tt[0], st[0], t_ser, st_ser, tt[1], st[1], tt[2], st[2], tt[3],
               st[3]);
    EXPECT(st[2] == 0 && st[3] == 0, "l1_write_net 2: a semaphore before its data (stale %u / %u)", st[2], st[3]);
    EXPECT(lone_e + 16 >= lone_off && lone_e <= lone_off + 16, "l1_write_net 2 early, a lone write %u cycles (off %u)",
           lone_e, lone_off);
}

static void test_dram_write_net() {
    orrery::Timing off;  // (timing.json's links and request network)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.dram_port_bytes_per_cycle = 45;
    off.dram_port_request_cycles = 6, off.noc_hop = 9, off.noc_return_wrap = 1, off.dram_latency = 135;
    off.noc_link_bytes_per_cycle = 60, off.noc_link_mode = 7, off.dram_bytes_per_cycle = 47, off.dram_write_issue = 1;
    orrery::Timing on = off;
    on.dram_write_net = 1, on.noc_l1_net_classes = 2, on.noc_l1_net_resp_vcs = 2, on.noc_l1_net_buf = 12;
    on.noc_l1_net_req_buf = 32, on.noc_l1_net_pool = 40, on.noc_l1_net_slave = 6;
    for (uint32_t writers : {1u, 8u}) {
        uint32_t b_off = 0, b_on = 0, b_q = 0, b_l = 0;
        const uint32_t t_off = wnet_run(off, writers, b_off), t_on = wnet_run(on, writers, b_on);
        orrery::Timing q = on, l = on;
        q.dram_write_net_cmdq = 2, l.dram_write_net_links = 1, l.dram_wq_reads_first = 3, l.dram_write_net_rdhold = 1;
        l.noc_l1_net_link_bytes = 60, l.dram_write_net_cmdq = 2;
        const uint32_t t_q = wnet_run(q, writers, b_q), t_l = wnet_run(l, writers, b_l);
        const uint32_t floor = writers * 8 * 2048 / 47;
        if (getenv("ORRERY_TEST_VERBOSE"))
            printf("  dram_write_net %u writers: off %u on %u cmdq 2 %u the set %u cycles (floor %u)\n", writers,
                   t_off, t_on, t_q, t_l, floor);
        EXPECT(b_off == 0 && b_on == 0 && b_q == 0 && b_l == 0, "dram_write_net %u writers: wrong bytes %u %u %u %u",
               writers, b_off, b_on, b_q, b_l);
        for (uint32_t t : {t_on, t_q, t_l})
            EXPECT(t >= floor && t < floor + 2500, "dram_write_net %u writers: %u cycles (the channel's %u)", writers, t, floor);
    }
}

// noc_write_sent / noc_write_sent_max: one core writes `len` bytes to DRAM through the
// flit-level network and polls its NIU's NONPOSTED_WR_REQ_SENT until the write counts as sent (what
// noc_async_writes_flushed polls). With noc_write_sent the count lands at the issue + S + the data's cycles; with
// noc_write_sent_max M a write over M bytes keeps the network's count (its tail in its router + the lookahead).
static uint32_t wsent_run(const orrery::Timing& tm, uint32_t len) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t dch = 17 | (12 << 6), a = 15, ca = coord(spec, a);
    std::vector<uint32_t> p;
    LI(p, 5, N0);
    stamp(p, 0x30000);
    cmd(p, 0x50000, ca, 0x2000000u, dch, 0x02 | 0x10, len, 0);
    LI(p, 8, 1);
    p.push_back(LW(2, 5, 0x228));  // NIU_MST_NONPOSTED_WR_REQ_SENT
    p.push_back(BNE(2, 8, -4));
    stamp(p, 0x30004);
    LI(p, 8, 1);
    p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED (the write done before the core ends)
    p.push_back(BNE(2, 8, -4));
    finish(p);
    start(chip, a, 0, p);
    sim.run(1000000);
    return chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000);
}

// noc_write_sent_hold: W writers each write n times len bytes to one DRAM endpoint, each write followed by its sent
// counter (as noc_async_writes_flushed); the slowest writer's span
static uint32_t wsent_many_run(const orrery::Timing& tm, uint32_t writers, uint32_t len, uint32_t n) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t dch = 17 | (12 << 6);
    std::vector<uint32_t> wr;
    for (uint32_t a = 15; wr.size() < writers && a < chip.tiles.size(); a++)
        if (a % 14 >= 1 && a % 14 <= 5) wr.push_back(a);
    for (uint32_t w = 0; w < wr.size(); w++) {
        const uint32_t a = wr[w], ca = coord(spec, a);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) {
            cmd(p, 0x50000, ca, 0x2000000u + (w * n + i) * len, dch, 0x02 | 0x10, len, 0);
            LI(p, 8, i + 1);
            p.push_back(LW(2, 5, 0x228));  // NIU_MST_NONPOSTED_WR_REQ_SENT
            p.push_back(BNE(2, 8, -4));
        }
        stamp(p, 0x30004);
        LI(p, 8, n);
        p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
        p.push_back(BNE(2, 8, -4));
        finish(p);
        start(chip, a, 0, p);
    }
    sim.run(20000000);
    uint32_t t = 0;
    for (uint32_t a : wr) t = std::max(t, chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000));
    return t;
}

static void test_noc_write_sent() {
    orrery::Timing off;  // (as test_dram_write_net's: the links, the request network and the flit-level network)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.dram_port_bytes_per_cycle = 45;
    off.dram_port_request_cycles = 6, off.noc_hop = 9, off.noc_return_wrap = 1, off.dram_latency = 135;
    off.noc_link_bytes_per_cycle = 60, off.noc_link_mode = 7, off.dram_bytes_per_cycle = 47, off.dram_write_issue = 1;
    off.dram_write_net = 1, off.noc_l1_net_classes = 2, off.noc_l1_net_resp_vcs = 2, off.noc_l1_net_buf = 12;
    off.noc_l1_net_req_buf = 32, off.noc_l1_net_pool = 40, off.noc_l1_net_slave = 6, off.dram_write_net_cmdq = 2;
    orrery::Timing s4 = off, m = off;
    s4.noc_write_sent = 4, m.noc_write_sent = 4, m.noc_write_sent_max = 1024;
    for (uint32_t len : {64u, 2048u}) {
        const uint32_t t_off = wsent_run(off, len), t_s4 = wsent_run(s4, len), t_m = wsent_run(m, len);
        if (getenv("ORRERY_TEST_VERBOSE"))
            printf("  noc_write_sent %u B: off %u, S 4 %u, S 4 max 1024 %u cycles\n", len, t_off, t_s4, t_m);
        EXPECT(t_s4 < t_off, "noc_write_sent %u B: S 4 %u not sooner than off %u", len, t_s4, t_off);
        if (len <= 1024)
            EXPECT(t_m == t_s4, "noc_write_sent_max: a %u B write %u, as S 4's %u", len, t_m, t_s4);
        else
            EXPECT(t_m == t_off, "noc_write_sent_max: a %u B write %u, as off's %u", len, t_m, t_off);
    }
    // noc_write_sent_hold 8: a lone writer's entry is free (the issue's count, as S 4); 24 writers' 2 KB writes into
    // one endpoint are held at their entry, the port's next writes count when their tail goes in (later than S 4's)
    orrery::Timing h = s4;
    h.noc_write_sent_hold = 8;
    for (uint32_t len : {64u, 2048u}) {
        const uint32_t t_s4 = wsent_run(s4, len), t_h = wsent_run(h, len);
        EXPECT(t_h == t_s4, "noc_write_sent_hold: a lone %u B write %u, as S 4's %u", len, t_h, t_s4);
    }
    const uint32_t m_off = wsent_many_run(off, 24, 2048, 8), m_s4 = wsent_many_run(s4, 24, 2048, 8);
    const uint32_t m_h = wsent_many_run(h, 24, 2048, 8);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  noc_write_sent_hold: 24 writers x 8 x 2 KB: off %u, S 4 %u, S 4 hold 8 %u cycles\n", m_off, m_s4, m_h);
    EXPECT(m_h > m_s4 && m_h <= m_off, "noc_write_sent_hold: 24 writers %u not between S 4's %u and off's %u", m_h, m_s4,
           m_off);
}

// dram_wq_chan (as a device bench's mix): R readers read a DRAM channel through one of its endpoints on NoC 0 while W
// writers write the same channel through another of its endpoints on NoC 1 (both through the flit-level network).
// Off, the writes take the channel as they land, ahead of the parked reads; with dram_wq_chan 2 a write
// lands in the channel's buffer and takes its turn with the reads: the writers finish later, the readers no later;
// the bytes land either way.
static void wq_chan_run(const orrery::Timing& tm, uint32_t& t_read, uint32_t& t_write, uint32_t& bad) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    // (two endpoints of channel 0, in translated coordinates as the kernels give them: physical rows 0 and 1 of column 0)
    const uint32_t cr = 17 | (12 << 6), cw = 17 | (13 << 6), ch = 0;
    const uint32_t N1 = 0xFFB30000u, n = 16, len = 2048;
    std::vector<uint32_t> rd, wr;
    for (uint32_t a = 15; (rd.size() < 8 || wr.size() < 8) && a < chip.tiles.size(); a++)
        if (a % 14 >= 1 && a % 14 <= 5) (rd.size() < 8 ? rd : wr).push_back(a);  // (a physical coordinate its own)
    for (uint32_t r : rd) {
        const uint32_t ca = coord(spec, r);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) cmd(p, 0x1000000u + i * len, cr, 0x60000 + i * len, ca, 0x10, len, 0);
        LI(p, 8, n);
        p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
        p.push_back(BNE(2, 8, -4));
        stamp(p, 0x30004);
        finish(p);
        start(chip, r, 0, p);
    }
    for (uint32_t w = 0; w < wr.size(); w++) {
        const uint32_t a = wr[w], ca = coord(spec, a);
        std::vector<uint8_t> src(n * len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 7 + w * 13 + 3);
        chip.tiles[a]->l1.write(0x50000, src.data(), uint32_t(src.size()));
        std::vector<uint32_t> p;
        LI(p, 5, N1);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) cmd(p, 0x50000 + i * len, ca, 0x2000000u + (w * n + i) * len, cw, 0x02 | 0x10, len, 0);
        LI(p, 8, n);
        p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
        p.push_back(BNE(2, 8, -4));
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
    }
    sim.run(20000000);
    t_read = t_write = 0, bad = 0;
    for (uint32_t r : rd) t_read = std::max(t_read, chip.tiles[r]->l1.rd32(0x30004) - chip.tiles[r]->l1.rd32(0x30000));
    for (uint32_t w = 0; w < wr.size(); w++) {
        const uint32_t a = wr[w];
        t_write = std::max(t_write, chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000));
        std::vector<uint8_t> src(n * len), got(n * len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 7 + w * 13 + 3);
        chip.dram[ch].read(0x2000000u + w * n * len, got.data(), uint32_t(got.size()));
        bad += got != src;
    }
}

// dram_port_flow_bytes_per_cycle: a DRAM read's endpoint time max(min, request + bytes / port rate, bytes / F): the
// fixed cost overlapping the data's flow (device benches: many readers' 32 / 576 / 1,088 B reads of one bank 16.4 /
// 21.3 / 24.8 cycles each, the decode matmuls' multi-tile reads ~45 B/c). Off (0): 6 + bytes / 45 with 16 at least.
// dram_read_net_qflits: with the responses through the flit-level network, the endpoint waits while its NIU holds
// that many response flits (in place of dram_read_net_q responses). R readers each read 16 x 1,088 B pages of one
// bank, one in flight at a time: the bytes land in every arm; Q 2 holds the endpoint at 2 responses, a flit hold of
// 2 x 18 flits about the same, a deep one (1,000 flits) no sooner than Q 2 ends and as no hold at all.
static uint32_t portflow_run(const orrery::Timing& tm, uint32_t readers, uint32_t& bad) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t n = 16, len = 1088, cr = 17 | (12 << 6);
    std::vector<uint32_t> rd;
    for (uint32_t a = 15; rd.size() < readers && a < chip.tiles.size(); a++)
        if (a % 14 >= 1 && a % 14 <= 5) rd.push_back(a);
    std::vector<uint8_t> src(n * 1152);
    for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 5 + 1);
    chip.dram[0].write(0x1000000u, src.data(), uint32_t(src.size()));
    for (uint32_t r : rd) {
        const uint32_t ca = coord(spec, r);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) {
            cmd(p, 0x1000000u + i * 1152, cr, 0x60000 + i * 1152, ca, 0x10, len, 0);
            LI(p, 8, i + 1);
            p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
            p.push_back(BNE(2, 8, -4));
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, r, 0, p);
    }
    sim.run(20000000);
    uint32_t t = 0;
    bad = 0;
    for (uint32_t r : rd) {
        t = std::max(t, chip.tiles[r]->l1.rd32(0x30004) - chip.tiles[r]->l1.rd32(0x30000));
        for (uint32_t i = 0; i < n; i++) {
            std::vector<uint8_t> got(len);
            chip.tiles[r]->l1.read(0x60000 + i * 1152, got.data(), len);
            bad += !std::equal(got.begin(), got.end(), src.begin() + i * 1152);
        }
    }
    return t;
}

// dram_chan_frac: a DRAM channel's time for an access is its bytes / its rate with the fraction carried to the next
// one, in place of the bytes rounded up to whole cycles each (a device bench:
// both endpoints of one bank, 1,088 B reads take 23.2 cycles each, 47 B/c; orrery's rounding 24). R readers each read 16
// x 1,088 B of one bank, one at a time, the endpoints fast: the channel at 47 B/c is the bound. Off: 24 cycles a
// read; on: 23.15; the bytes land in both.
static void test_dram_chan_frac() {
    orrery::Timing off;
    off.dram_bytes_per_cycle = 47, off.dram_latency = 100, off.dram_port_bytes_per_cycle = 1000;
    orrery::Timing on = off;
    on.dram_chan_frac = 1;
    uint32_t bad0 = 0, bad1 = 0;
    const uint32_t t0 = portflow_run(off, 40, bad0), t1 = portflow_run(on, 40, bad1);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  dram_chan_frac: 40 readers x 16 x 1,088 B, one bank: off %u, on %u cycles (%.4f)\n", t0, t1, double(t1) / t0);
    EXPECT(bad0 == 0 && bad1 == 0, "dram_chan_frac: %u / %u pages wrong", bad0, bad1);
    // (the channel's share of the run: 640 reads x 24 vs x 23.15 cycles; the run's ends a little past them)
    EXPECT(t0 >= 640 * 24 && t1 < t0 && double(t1) / t0 > 0.955 && double(t1) / t0 < 0.975,
           "dram_chan_frac: off %u, on %u cycles", t0, t1);
    // the same run twice: the same time
    uint32_t bad2 = 0;
    EXPECT(portflow_run(on, 40, bad2) == t1, "dram_chan_frac: a second run differs");
}

// The request network's study switches: R readers each read 16 x 2 KB of DRAM channel 0
// (endpoint at physical (0, 0)) or 1 ((0, 2)), alternately by reader, both down the same DRAM column on NoC 0, `deep`
// reads at a time (one on each of `deep` command buffers, then the wait for them all), the endpoints taking 2 requests
// each (noc_req_endq 2) so the requests back up in the routers. Returns the slowest reader's time; bad counts pages
// with wrong bytes.
static uint32_t reqsw_run(const orrery::Timing& tm, uint32_t readers, uint32_t deep, uint32_t& bad) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t cr[2] = {17 | (12 << 6), 17 | (15 << 6)};  // (translated: channels 0 and 1)
    const uint32_t n = 16, len = 2048;
    std::vector<uint8_t> src(n * len);
    for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 7 + 3);
    chip.dram[0].write(0x1000000u, src.data(), uint32_t(src.size()));
    chip.dram[1].write(0x1000000u, src.data(), uint32_t(src.size()));
    std::vector<uint32_t> rd;
    for (uint32_t a = 15; rd.size() < readers && a < chip.tiles.size(); a++)
        if (a % 14 >= 1 && a % 14 <= 5) rd.push_back(a);
    for (uint32_t k = 0; k < rd.size(); k++) {
        const uint32_t r = rd[k], ca = coord(spec, r);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i += deep) {
            for (uint32_t j = 0; j < deep && i + j < n; j++) {
                LI(p, 5, N0 + 0x800 * j);  // (command buffer j)
                cmd(p, 0x1000000u + (i + j) * len, cr[k % 2], 0x60000 + (i + j) * len, ca, 0x10, len, 0);
            }
            LI(p, 5, N0);
            LI(p, 8, std::min(n, i + deep));
            p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
            p.push_back(BNE(2, 8, -4));
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, r, 0, p);
    }
    sim.run(20000000);
    uint32_t t = 0;
    bad = 0;
    for (uint32_t r : rd) {
        t = std::max(t, chip.tiles[r]->l1.rd32(0x30004) - chip.tiles[r]->l1.rd32(0x30000));
        std::vector<uint8_t> got(n * len);
        chip.tiles[r]->l1.read(0x60000, got.data(), uint32_t(got.size()));
        bad += got != src;
    }
    return t;
}

// noc_req_voq / noc_req_niu / noc_req_endq_port / noc_req_vcprio: each on its own against off, 40 readers 4 at a time
// (noc_req_niu 1 also 1 at a time, where it changes nothing): the bytes land, the same run twice the same time; VOQ
// takes the head-of-line blocks away (no slower), the NIU's limit holds the readers back (no faster at 4 at a time, the
// same at 1 at a time)
static void test_req_switches() {
    orrery::Timing off;
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.noc_req_endq = 2, off.noc_hop = 9;
    off.noc_return_wrap = 1, off.dram_port_bytes_per_cycle = 45, off.dram_port_request_cycles = 6;
    off.dram_port_min_cycles = 16, off.dram_latency = 135, off.dram_bytes_per_cycle = 47, off.noc_link_bytes_per_cycle = 60;
    off.noc_link_mode = 7, off.dram_chan_queue = 400, off.noc_read_bypass = 1;
    orrery::Timing voq = off, niu = off, ep = off, vp = off;
    voq.noc_req_voq = 1, niu.noc_req_niu = 1, ep.noc_req_endq_port = 1, ep.noc_req_endq = 16, vp.noc_req_vcprio = 1;
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7, b8;
    const uint32_t t0 = reqsw_run(off, 40, 4, b0), t1 = reqsw_run(voq, 40, 4, b1), t2 = reqsw_run(niu, 40, 4, b2),
                   t3 = reqsw_run(ep, 40, 4, b3), t4 = reqsw_run(vp, 40, 4, b4);
    const uint32_t u0 = reqsw_run(off, 40, 1, b5), u2 = reqsw_run(niu, 40, 1, b6);
    const uint32_t t1b = reqsw_run(voq, 40, 4, b7), t2b = reqsw_run(niu, 40, 4, b8);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  req switches, 40 readers 4 at a time: off %u, voq %u, niu 1 %u, endq_port 1 %u, vcprio %u; "
               "1 at a time: off %u, niu 1 %u cycles\n", t0, t1, t2, t3, t4, u0, u2);
    EXPECT(b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 == 0, "req switches: wrong pages %u %u %u %u %u %u %u %u %u", b0,
           b1, b2, b3, b4, b5, b6, b7, b8);
    EXPECT(t0 > 0 && t1 > 0 && t2 > 0 && t3 > 0 && t4 > 0, "req switches: a run did not finish");
    EXPECT(t1 <= t0 && t2 >= t0 && u2 == u0, "req switches: off %u, voq %u, niu %u; 1 at a time off %u niu %u", t0, t1,
           t2, u0, u2);
    EXPECT(t1b == t1 && t2b == t2, "req switches: a second run differs (%u %u, %u %u)", t1, t1b, t2, t2b);
}

static void test_dram_port_flow() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing off;
    off.dram_port_bytes_per_cycle = 45, off.dram_port_request_cycles = 6, off.dram_port_min_cycles = 16;
    orrery::Timing on = off;
    on.dram_port_request_cycles = 16, on.dram_port_bytes_per_cycle = 123, on.dram_port_flow_bytes_per_cycle = 45;
    orrery::Sim s0(chip, off), s1(chip, on);
    const uint64_t a0 = s0.dram_port_cycles(32), b0 = s0.dram_port_cycles(1088), c0 = s0.dram_port_cycles(8704);
    const uint64_t a1 = s1.dram_port_cycles(32), b1 = s1.dram_port_cycles(1088), c1 = s1.dram_port_cycles(8704);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  dram_port_flow: 32 / 1,088 / 8,704 B: off %llu / %llu / %llu, on %llu / %llu / %llu cycles\n",
               (unsigned long long)a0, (unsigned long long)b0, (unsigned long long)c0, (unsigned long long)a1,
               (unsigned long long)b1, (unsigned long long)c1);
    EXPECT(a0 == 16 && b0 == 31 && c0 == 200, "dram_port_flow off: %llu / %llu / %llu", (unsigned long long)a0,
           (unsigned long long)b0, (unsigned long long)c0);
    EXPECT(a1 == 17 && b1 == 25 && c1 == 194, "dram_port_flow on: %llu / %llu / %llu", (unsigned long long)a1,
           (unsigned long long)b1, (unsigned long long)c1);
    // the read network's hold
    orrery::Timing net = on;
    net.noc_req_net = 1, net.noc_req_tick = 1, net.noc_req_buf = 8, net.noc_hop = 9, net.noc_return_wrap = 1;
    net.dram_latency = 135, net.noc_link_bytes_per_cycle = 60, net.noc_link_mode = 7, net.dram_bytes_per_cycle = 47;
    net.dram_chan_queue = 400, net.noc_read_bypass = 1, net.noc_l1_net_classes = 2, net.noc_l1_net_resp_vcs = 2;
    net.noc_l1_net_buf = 12, net.noc_l1_net_req_buf = 32, net.noc_l1_net_pool = 40, net.noc_l1_net_slave = 6;
    net.noc_l1_net_link_bytes = 60, net.dram_read_net = 1;
    orrery::Timing q2 = net, f36 = net, f1000 = net;
    q2.dram_read_net_q = 2;
    f36.dram_read_net_q = 2, f36.dram_read_net_qflits = 36;
    f1000.dram_read_net_q = 2, f1000.dram_read_net_qflits = 1000;
    uint32_t bn, bq, bf, bF;
    const uint32_t tn = portflow_run(net, 24, bn), tq = portflow_run(q2, 24, bq), tf = portflow_run(f36, 24, bf),
                   tF = portflow_run(f1000, 24, bF);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  dram_read_net_qflits: 24 readers' 16 x 1,088 B: no hold %u, Q 2 %u, 36 flits %u, 1,000 flits %u\n", tn,
               tq, tf, tF);
    EXPECT(bn == 0 && bq == 0 && bf == 0 && bF == 0, "dram_read_net_qflits: wrong bytes %u %u %u %u", bn, bq, bf, bF);
    EXPECT(tn > 0 && tq >= tn && tF == tn && tf + tf / 10 >= tq && tf <= tq + tq / 10,
           "dram_read_net_qflits: no hold %u, Q 2 %u, 36 flits %u, 1,000 flits %u", tn, tq, tf, tF);
}

static void test_dram_wq_chan() {
    orrery::Timing off;  // (an older timing set's NoC and DRAM values that matter here)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.dram_port_bytes_per_cycle = 45;
    off.dram_port_request_cycles = 6, off.dram_port_min_cycles = 16, off.noc_hop = 9, off.noc_return_wrap = 1;
    off.dram_latency = 135, off.noc_link_bytes_per_cycle = 60, off.noc_link_mode = 7, off.dram_bytes_per_cycle = 47;
    off.dram_write_issue = 1, off.dram_chan_queue = 400, off.noc_read_bypass = 1;
    off.dram_write_net = 1, off.noc_l1_net_classes = 2, off.noc_l1_net_resp_vcs = 2, off.noc_l1_net_buf = 12;
    off.noc_l1_net_req_buf = 32, off.noc_l1_net_pool = 40, off.noc_l1_net_slave = 6, off.noc_l1_net_link_bytes = 60;
    off.dram_write_net_cmdq = 2, off.dram_write_net_links = 1, off.dram_wq_reads_first = 3, off.dram_write_net_rdhold = 1;
    orrery::Timing on = off;
    on.dram_wq_chan = 2, on.dram_wq_chan_entries = 32;
    uint32_t r0, w0, b0, r1, w1, b1;
    wq_chan_run(off, r0, w0, b0);
    wq_chan_run(on, r1, w1, b1);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  dram_wq_chan: off reads %u writes %u, on reads %u writes %u cycles\n", r0, w0, r1, w1);
    EXPECT(b0 == 0 && b1 == 0, "dram_wq_chan: wrong bytes %u / %u", b0, b1);
    EXPECT(r0 > 0 && w0 > 0 && r1 > 0 && w1 > 0, "dram_wq_chan: a side did not finish (%u %u %u %u)", r0, w0, r1, w1);
    EXPECT(w1 > w0 && r1 <= r0, "dram_wq_chan: the writes %u -> %u, the reads %u -> %u cycles", w0, w1, r0, r1);
}

// noc_req_wr_share: 2 readers read DRAM channel 0 through its endpoint at physical (0, 0) on NoC 0, one read in flight,
// while W writers write
// channel 1 through its endpoint at (0, 2), also on NoC 0, from cores whose writes go down the same DRAM column as the
// read requests (both in the static VC 1 on the device). Off, the request network and the writes' network never meet;
// on, a request waits while a write's packet holds its link's VC: the reads end no sooner, the bytes land either way,
// and with no writers on and off are the same run.
static void wshare_run(const orrery::Timing& tm, uint32_t writers, uint32_t& t_read, uint32_t& t_write, uint32_t& bad) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    // (translated: channel 0's endpoint at physical (0, 0), channel 1's at (0, 2): gddr_rows 0, 1, 11, 2, ..)
    const uint32_t cr = 17 | (12 << 6), cw = 17 | (15 << 6), chw = 1;
    const uint32_t n = 16, len = 2048;
    std::vector<uint32_t> rd, wr;
    for (uint32_t a = 15; (rd.size() < 2 || wr.size() < writers) && a < chip.tiles.size(); a++)
        if (a % 14 >= 1 && a % 14 <= 5) (rd.size() < 2 ? rd : wr).push_back(a);
    for (uint32_t r : rd) {  // (one read in flight: each one's way through the column is its time)
        const uint32_t ca = coord(spec, r);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) {
            cmd(p, 0x1000000u + i * len, cr, 0x60000 + i * len, ca, 0x10, len, 0);
            LI(p, 8, i + 1);
            p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
            p.push_back(BNE(2, 8, -4));
        }
        stamp(p, 0x30004);
        finish(p);
        start(chip, r, 0, p);
    }
    for (uint32_t w = 0; w < wr.size(); w++) {
        const uint32_t a = wr[w], ca = coord(spec, a);
        std::vector<uint8_t> src(n * len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 5 + w * 11 + 1);
        chip.tiles[a]->l1.write(0x50000, src.data(), uint32_t(src.size()));
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < n; i++) cmd(p, 0x50000 + i * len, ca, 0x2000000u + (w * n + i) * len, cw, 0x02 | 0x10, len, 0);
        LI(p, 8, n);
        p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
        p.push_back(BNE(2, 8, -4));
        stamp(p, 0x30004);
        finish(p);
        start(chip, a, 0, p);
    }
    sim.run(20000000);
    t_read = t_write = 0, bad = 0;
    for (uint32_t r : rd) t_read = std::max(t_read, chip.tiles[r]->l1.rd32(0x30004) - chip.tiles[r]->l1.rd32(0x30000));
    for (uint32_t w = 0; w < wr.size(); w++) {
        const uint32_t a = wr[w];
        t_write = std::max(t_write, chip.tiles[a]->l1.rd32(0x30004) - chip.tiles[a]->l1.rd32(0x30000));
        std::vector<uint8_t> src(n * len), got(n * len);
        for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 5 + w * 11 + 1);
        chip.dram[chw].read(0x2000000u + w * n * len, got.data(), uint32_t(got.size()));
        bad += got != src;
    }
}

static void test_noc_req_wr_share() {
    orrery::Timing off;  // (an older timing set's NoC and DRAM values that matter here)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 8, off.dram_port_bytes_per_cycle = 45;
    off.dram_port_request_cycles = 6, off.dram_port_min_cycles = 16, off.noc_hop = 9, off.noc_return_wrap = 1;
    off.dram_latency = 135, off.noc_link_bytes_per_cycle = 60, off.noc_link_mode = 7, off.dram_bytes_per_cycle = 47;
    off.dram_write_issue = 1, off.dram_chan_queue = 400, off.noc_read_bypass = 1;
    off.dram_write_net = 1, off.noc_l1_net_classes = 2, off.noc_l1_net_resp_vcs = 2, off.noc_l1_net_buf = 12;
    off.noc_l1_net_req_buf = 32, off.noc_l1_net_pool = 40, off.noc_l1_net_slave = 6, off.noc_l1_net_link_bytes = 60;
    off.dram_write_net_cmdq = 2, off.dram_write_net_links = 1, off.dram_wq_reads_first = 3, off.dram_write_net_rdhold = 1;
    orrery::Timing on = off;
    on.noc_req_wr_share = 1;
    uint32_t r0, w0, b0, r1, w1, b1, rz0, wz0, bz0, rz1, wz1, bz1;
    wshare_run(off, 8, r0, w0, b0);
    wshare_run(on, 8, r1, w1, b1);
    wshare_run(off, 0, rz0, wz0, bz0);
    wshare_run(on, 0, rz1, wz1, bz1);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  noc_req_wr_share: 8 writers: off reads %u writes %u, on reads %u writes %u; no writers: off %u on %u cycles\n",
               r0, w0, r1, w1, rz0, rz1);
    EXPECT(b0 == 0 && b1 == 0, "noc_req_wr_share: wrong bytes %u / %u", b0, b1);
    EXPECT(r0 > 0 && w0 > 0 && r1 > 0 && w1 > 0, "noc_req_wr_share: a side did not finish (%u %u %u %u)", r0, w0, r1, w1);
    EXPECT(r1 >= r0, "noc_req_wr_share: the reads %u -> %u cycles", r0, r1);
    EXPECT(rz0 > 0 && rz0 == rz1, "noc_req_wr_share: no writers, off %u on %u cycles", rz0, rz1);
}

// noc_wr_req_share: R reader tiles each put 16 reads of 2 KB to one DRAM endpoint in
// flight at once; one writer, farther along the same NoC, writes 8 x 2 KB to that endpoint one at a time (each acked).
// With the switch the writer's tokens take their turns with the queued reads: it waits for them (device: a write to a
// bank read by 64 cores ~21,000 cycles); without readers it is as fast as off; the bytes land either way.
static void wturn_run(const orrery::Timing& tm, uint32_t readers, uint32_t& t_write, uint32_t& t_read, uint32_t& bad,
                      bool stream = false) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    const uint32_t ep = 17 | (12 << 6), n = 8, nr = 16, len = 2048;
    const uint32_t ch = chip.coord_kind(ep).second;
    std::vector<uint32_t> rd;
    for (uint32_t a = 15; rd.size() < readers && a < chip.tiles.size(); a++)  // (columns 1-5: coordinates their own)
        if (a % 14 >= 1 && a % 14 <= 5) rd.push_back(a);
    const uint32_t w = 14 * 9 + 1;  // (the writer: a row below the readers)
    for (uint32_t r : rd) {
        const uint32_t ca = coord(spec, r);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        stamp(p, 0x30000);
        for (uint32_t i = 0; i < nr; i++) cmd(p, 0x1000000u + i * len, ep, 0x60000 + i * len, ca, 0x10, len, 0);
        LI(p, 8, nr);
        p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
        p.push_back(BNE(2, 8, -4));
        stamp(p, 0x30004);
        finish(p);
        start(chip, r, 0, p);
    }
    const uint32_t cw = coord(spec, w);
    std::vector<uint8_t> src(n * len);
    for (size_t i = 0; i < src.size(); i++) src[i] = uint8_t(i * 3 + 7);
    chip.tiles[w]->l1.write(0x50000, src.data(), uint32_t(src.size()));
    std::vector<uint32_t> p;
    LI(p, 5, N0);
    stamp(p, 0x30000);
    for (uint32_t i = 0; i < n; i++) {
        cmd(p, 0x50000 + i * len, cw, 0x2000000u + i * len, ep, 0x02 | 0x10, len, 0);
        if (stream && i + 1 < n) continue;  // (stream: the writes back to back, then all their acks)
        LI(p, 8, i + 1);
        p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED
        p.push_back(BNE(2, 8, -4));
    }
    stamp(p, 0x30004);
    finish(p);
    start(chip, w, 0, p);
    sim.run(20000000);
    t_write = chip.tiles[w]->l1.rd32(0x30004) - chip.tiles[w]->l1.rd32(0x30000);
    t_read = 0;
    for (uint32_t r : rd) t_read = std::max(t_read, chip.tiles[r]->l1.rd32(0x30004) - chip.tiles[r]->l1.rd32(0x30000));
    std::vector<uint8_t> got(n * len);
    chip.dram[ch].read(0x2000000u, got.data(), uint32_t(got.size()));
    bad = got != src;
}

static void test_noc_wr_req_share() {
    orrery::Timing off;  // (an older timing set's NoC and DRAM values that matter here)
    off.noc_req_net = 1, off.noc_req_tick = 1, off.noc_req_buf = 16, off.noc_req_endq = 6;
    off.dram_port_bytes_per_cycle = 123, off.dram_port_flow_bytes_per_cycle = 46, off.dram_port_request_cycles = 16;
    off.dram_port_min_cycles = 16, off.noc_hop = 9, off.noc_return_wrap = 1, off.dram_latency = 135;
    off.noc_link_bytes_per_cycle = 60, off.noc_link_mode = 7, off.dram_bytes_per_cycle = 47;
    off.dram_write_issue = 1, off.dram_chan_queue = 400, off.noc_read_bypass = 1;
    off.dram_write_net = 1, off.noc_l1_net_classes = 2, off.noc_l1_net_resp_vcs = 2, off.noc_l1_net_buf = 12;
    off.noc_l1_net_req_buf = 32, off.noc_l1_net_pool = 40, off.noc_l1_net_slave = 6, off.noc_l1_net_link_bytes = 60;
    off.dram_write_net_cmdq = 2, off.dram_write_net_links = 1, off.dram_wq_reads_first = 3, off.dram_write_net_rdhold = 1;
    off.noc_req_wr_share = 1;
    orrery::Timing on = off;
    on.noc_wr_req_share = 1;
    uint32_t w0, r0, b0, w1, r1, b1, wz0, rz0, bz0, wz1, rz1, bz1;
    wturn_run(off, 24, w0, r0, b0);
    wturn_run(on, 24, w1, r1, b1);
    wturn_run(off, 0, wz0, rz0, bz0);
    wturn_run(on, 0, wz1, rz1, bz1);
    uint32_t ws0, rs0, bs0, ws1, rs1, bs1;
    wturn_run(off, 0, ws0, rs0, bs0, true);
    wturn_run(on, 0, ws1, rs1, bs1, true);
    if (getenv("ORRERY_TEST_VERBOSE")) printf("  noc_wr_req_share: no readers, 8 writes back to back: off %u on %u cycles\n", ws0, ws1);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  noc_wr_req_share: 24 readers: off write %u read %u, on write %u read %u; no readers: write off %u on %u "
               "cycles\n", w0, r0, w1, r1, wz0, wz1);
    EXPECT(b0 == 0 && b1 == 0 && bz0 == 0 && bz1 == 0, "noc_wr_req_share: wrong bytes %u %u %u %u", b0, b1, bz0, bz1);
    EXPECT(w0 > 0 && w1 > 0 && r0 > 0 && r1 > 0, "noc_wr_req_share: a side did not finish (%u %u %u %u)", w0, w1, r0, r1);
    EXPECT(w1 > 2 * w0, "noc_wr_req_share: the writes under the reads %u -> %u cycles (they should wait their turns)", w0, w1);
    EXPECT(wz1 >= wz0 && wz1 <= wz0 + 8 * 40, "noc_wr_req_share: no readers, writes off %u on %u cycles", wz0, wz1);
    // 2: as 1, the writer's NIU holding the write (its next commands, its reads) until its token is taken
    orrery::Timing three = off;
    three.noc_wr_req_share = 2;
    uint32_t w3, r3, b3, wz3, rz3, bz3, wt3, rt3, bt3, wn3, rn3, bn3;
    wturn_run(three, 24, w3, r3, b3);
    wturn_run(three, 0, wz3, rz3, bz3);
    wturn_run(three, 24, wt3, rt3, bt3, true);
    wturn_run(three, 0, wn3, rn3, bn3, true);
    if (getenv("ORRERY_TEST_VERBOSE"))
        printf("  noc_wr_req_share 2: 24 readers: write %u read %u, stream %u; no readers: write %u, stream %u cycles\n", w3,
               r3, wt3, wz3, wn3);
    EXPECT(b3 == 0 && bz3 == 0 && bt3 == 0 && bn3 == 0, "noc_wr_req_share 2: wrong bytes %u %u %u %u", b3, bz3, bt3, bn3);
    EXPECT(w3 > 2 * w0 && wt3 > 0, "noc_wr_req_share 2: under the reads %u (off %u), stream %u", w3, w0, wt3);
    EXPECT(wz3 == wz0 && wn3 == ws0, "noc_wr_req_share 2: no readers, writes %u / %u (off %u / %u)", wz3, wn3, wz0, ws0);
}

// A bounded poll (`for (t < N) { fence; if (*sem >= v) break; }`, a kernel's form): its counter changes every round,
// so the loop never parks; it must still see the partner's write when it lands (the core may not run ahead of the
// others' time). A waits `delay` cycles on the wall clock, then a posted atomic +1 on B's semaphore.
static uint32_t bounded_poll(const orrery::Timing& tm, uint32_t delay, uint32_t* a_sent, uint64_t* b_instr,
                             bool ro = false) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Sim sim(chip, tm);
    uint32_t a = 15, b = 15 + 14 * 3;
    uint32_t ca = coord(spec, a), cb = coord(spec, b);
    std::vector<uint32_t> pb;
    LI(pb, 1, 0x20000);
    LI(pb, 4, 1);
    LI(pb, 5, 1u << 25);
    pb.push_back(ADDI(3, 0, 0));
    pb.push_back(I(0x0F, 0, 0, 0, 0x0FF));  // loop: fence iorw, iorw (invalidate_l1_cache)
    pb.push_back(LW(2, 1, 0));
    pb.push_back(B(5, 2, 4, 12));           // bge x2, x4, done
    pb.push_back(ADDI(3, 3, 1));
    pb.push_back(B(4, 3, 5, -16));          // blt x3, x5, loop
    stamp(pb, 0x30000);                     // done
    finish(pb);
    std::vector<uint32_t> pa;
    LI(pa, 5, N0);
    LI(pa, 11, WALL);
    pa.push_back(LW(12, 11, 0));
    LI(pa, 13, delay);
    pa.push_back(R(0, 12, 13, 0, 13, 0x33));  // x13 = t0 + delay
    pa.push_back(LW(10, 11, 0));               // wait: x10 = wall
    pa.push_back(B(6, 10, 13, -4));            // bltu x10, x13, wait
    stamp(pa, 0x30000);
    cmd(pa, 0x20000, cb, 0x20100, ca, 0x01, 0x107C, 1);
    finish(pa);
    start(chip, b, 0, pb);
    start(chip, a, 0, pa);
    if (ro) sim.add_readonly_range(0x20000, 0x20010);  // (a kernel config range declared with the semaphores in it)
    sim.run(4000000);
    *a_sent = chip.tiles[a]->l1.rd32(0x30000);
    *b_instr = sim.stats.instret[0];
    return chip.tiles[b]->l1.rd32(0x30000);
}

static void test_bounded_poll() {
    for (int lsu = 0; lsu < 2; lsu++) {
        orrery::Timing tm;
        if (lsu) tm.rv_lsu = 1, tm.rv_load_commit = 1, tm.rv_l0_lines = 4, tm.rv_l0_line_bytes = 16;
        for (uint32_t delay : {2000u, 50000u}) {
            uint32_t sent = 0;
            uint64_t instr = 0;
            const uint32_t seen = bounded_poll(tm, delay, &sent, &instr);
            printf("bounded poll (rv_lsu %d, delay %u): A sent at %u, B saw it at %u (+%d), B's instructions %llu\n",
                   lsu, delay, sent, seen, int(seen - sent), (unsigned long long)instr);
            EXPECT(seen > sent && seen < sent + 600, "B saw the semaphore %d cycles after A sent it", int(seen - sent));
            // the semaphore in a range declared read-only (a kernel config region declared with its semaphores
            // included): the loop's loads would not be ordered and it would run its 200,000-instruction budget on its
            // own clock (+478K cycles); the write into that range stops the run
            bool threw = false;
            try {
                bounded_poll(tm, delay, &sent, &instr, true);
            } catch (const orrery::Error& e) {
                threw = strstr(e.what(), "read-only range") != nullptr;
            }
            EXPECT(threw, "a write into a read-only range did not stop the run");
        }
    }
}

// The mailboxes' FIFO (Timing::mailbox_depth): TRISC 0 writes 1..6 to TRISC 1's mailbox, counting its writes done at
// 0x30000. With no reader the writer is held after `depth` words (mailbox_blocked = TRISC 1 + 1, the hang report's
// cue); with TRISC 1 reading (after ~3,000 cycles) all 6 arrive in order.
static void test_mailbox_fifo() {
    for (uint32_t depth : {1u, 4u}) {
        for (int read = 0; read < 2; read++) {
            orrery::ChipSpec spec = orrery::chip_spec_default();
            orrery::Chip chip(spec, 0xC0);
            orrery::Timing tm;
            tm.mailbox_depth = depth;
            orrery::Sim sim(chip, tm);
            const uint32_t t = 15;
            std::vector<uint32_t> pw;
            LI(pw, 5, 0xFFEC2000u);  // (TRISC 1's mailbox)
            LI(pw, 7, 0x30000);
            for (uint32_t i = 1; i <= 6; i++) {
                LI(pw, 6, i);
                pw.push_back(SW(5, 6, 0));
                pw.push_back(SW(7, 6, 0));
            }
            finish(pw);
            start(chip, t, 1, pw);
            if (read) {
                std::vector<uint32_t> pr;
                LI(pr, 11, WALL);
                pr.push_back(LW(12, 11, 0));
                LI(pr, 13, 3000);
                pr.push_back(R(0, 12, 13, 0, 13, 0x33));  // x13 = t0 + 3000
                pr.push_back(LW(10, 11, 0));               // wait: x10 = wall
                pr.push_back(B(6, 10, 13, -4));            // bltu x10, x13, wait
                LI(pr, 5, 0xFFEC1000u);  // (TRISC 0's words to me)
                LI(pr, 7, 0x30100);
                for (uint32_t i = 0; i < 6; i++) {
                    pr.push_back(LW(6, 5, 0));
                    pr.push_back(SW(7, 6, int32_t(4 * i)));
                }
                finish(pr);
                start(chip, t, 2, pr);
            }
            sim.run(200000);
            const uint32_t written = chip.tiles[t]->l1.rd32(0x30000);
            const uint32_t blocked = chip.tiles[t]->mailbox_blocked[1];
            printf("mailbox depth %u, %s: writes done %u, writer held on %d\n", depth, read ? "read" : "no reader",
                   written, int(blocked) - 1);
            if (!read) {
                EXPECT(written == depth && blocked == 3, "depth %u: %u writes done, held on %u", depth, written, blocked);
            } else {
                EXPECT(written == 6 && blocked == 0, "depth %u with a reader: %u writes done", depth, written);
                for (uint32_t i = 0; i < 6; i++)
                    EXPECT(chip.tiles[t]->l1.rd32(0x30100 + 4 * i) == i + 1, "word %u read %u", i,
                           chip.tiles[t]->l1.rd32(0x30100 + 4 * i));
            }
        }
    }
}

// A DRAM tile's RISC (DRISC, Chip::add_dram_risc): a Tensix core's atomic to the DRISC's endpoint lands in its L1 (NIU
// 0 in stream mode), the DRISC then reads 34,816 bytes from its channel with its DMA engine (polling the stream's
// status), writes 2 KiB of them to another Tensix core over the NoC and bumps that core's semaphore. piece: the
// engine's read in pieces (dram_dma_piece; on an idle channel the same landing time). The DRISC log is on (its records
// change no time: the times checked below are the log-off values): the DMA read taken and landed, the write, the atomic.
// chunk: the log's spill chunk (Sim::drisc_chunk_; 3: the first three records spilled to the file and read back).
static void test_drisc(uint32_t piece = 0, uint32_t chunk = 4096) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    const uint32_t nd = chip.add_dram_risc();
    EXPECT(nd == 24, "%u DRAM tiles' RISCs", nd);
    orrery::Timing tm;
    tm.dram_dma_bytes_per_cycle = 30;
    tm.dram_dma_piece = piece;
    orrery::Sim sim(chip, tm);
    sim.log_noc = 2;  // (the DRISC log only, as orrery_drisc_log)
    sim.drisc_log_.assign(chip.tiles.size(), {});
    sim.drisc_chunk_ = chunk;
    orrery::Tile& dt = *chip.tile_at(0);  // channel 0's endpoint at (0, 0) (virtual 17, 12)
    EXPECT(dt.kind == 'D' && dt.dram_chan == 0, "tile at (0,0): kind %c channel %u", dt.kind, dt.dram_chan);
    dt.noc[0].niu_cfg_0 &= ~(1u << spec.drisc_niu_axi_bit);  // (as the DRISC firmware leaves it: stream mode)
    std::vector<uint8_t> pat(34816);
    for (size_t i = 0; i < pat.size(); i++) pat[i] = uint8_t(i * 7 + 3);
    chip.dram[0].write(0x1000, pat.data(), uint32_t(pat.size()));
    uint32_t a = 15, b = 15 + 14 * 3;
    uint32_t ca = coord(spec, a), cb = coord(spec, b);
    // the DRISC: wait for its word 0x80, DMA 34,816 bytes from 0x1000 to L1 0x4000 and wait for them, write 2 KiB of
    // them to B's 0x40000, then +1 on B's 0x20000
    std::vector<uint32_t> pd;
    LI(pd, 5, N0);
    LI(pd, 1, 0x80);
    pd.push_back(LW(2, 1, 0));
    pd.push_back(BNE(2, 0, 8));
    pd.push_back(JAL(0, -8));
    stamp(pd, 0x300);
    LI(pd, 8, spec.drisc_dma_stream_base);
    LI(pd, 6, 0x1000); pd.push_back(SW(8, 6, 0x30));
    pd.push_back(SW(8, 0, 0x34));
    LI(pd, 6, 0x4000); pd.push_back(SW(8, 6, 0x38));
    LI(pd, 6, (34816 / 16) | 0x80000000u); pd.push_back(SW(8, 6, 0x50));
    pd.push_back(LW(2, 8, 0));
    pd.push_back(BNE(2, 0, -4));
    stamp(pd, 0x304);
    cmd(pd, 0x4000, 0, 0x40000, cb, 0x02, 2048, 0);
    cmd(pd, 0x20000, cb, 0x100, 0, 0x01, 0x107C, 1);
    finish(pd);
    dt.l1.write(0x2000, pd.data(), uint32_t(pd.size() * 4));
    dt.hart[0].pc = 0x2000;
    dt.active_mask |= 1;
    sim.wake_hart(dt.id, 0, 0);
    // B: poll its 0x20000, stamp; A: wait, stamp, +1 on the DRISC's word 0x80 (an untagged address)
    std::vector<uint32_t> pb;
    LI(pb, 1, 0x20000);
    pb.push_back(LW(2, 1, 0));
    pb.push_back(BNE(2, 0, 8));
    pb.push_back(JAL(0, -8));
    stamp(pb, 0x30000);
    finish(pb);
    std::vector<uint32_t> pa;
    LI(pa, 5, N0);
    stamp(pa, 0x30000);
    cmd(pa, 0x80, 17 | (12 << 6), 0x20100, ca, 0x01, 0x107C, 1);
    finish(pa);
    start(chip, b, 0, pb);
    start(chip, a, 0, pa);
    sim.run(1000000);
    const uint32_t a0 = chip.tiles[a]->l1.rd32(0x30000), d0 = dt.l1.rd32(0x300), d1 = dt.l1.rd32(0x304);
    const uint32_t b0 = chip.tiles[b]->l1.rd32(0x30000);
    std::vector<uint8_t> got(2048);
    chip.tiles[b]->l1.read(0x40000, got.data(), 2048);
    printf("drisc (piece %u): A's atomic at %u, the DRISC saw it at %u, its DMA of 34,816 B took %u cycles (engine 1,161 + "
           "latency %u), B saw its semaphore at %u; the DRISC's word 0x80 = %u, DRAM channel 0's 0x80 = %u\n",
           piece, a0, d0, d1 - d0, tm.dram_latency, b0, dt.l1.rd32(0x80), [&] { uint32_t v = 0; chip.dram[0].read(0x80, &v, 4); return v; }());
    EXPECT(dt.l1.rd32(0x80) == 1, "the atomic did not land in the DRISC's L1");
    EXPECT(d0 > a0 && d0 < a0 + 400, "the DRISC saw the atomic %u cycles after A's stamp", d0 - a0);
    EXPECT(d1 - d0 >= 1161 + tm.dram_latency && d1 - d0 < 1161 + tm.dram_latency + 200, "DMA %u cycles", d1 - d0);
    EXPECT(b0 > d1 && memcmp(got.data(), pat.data(), 2048) == 0, "B's data / time (%u after the DMA)", b0 - d1);
    // the DRISC log: the DMA read taken (kind 0) and landed (kind 1) between the DRISC's stamps, then its 2 KiB write
    // and its atomic (kind 2), each with its own bytes and address; no other tile has a record
    std::vector<orrery::DriscRec> lg(8);
    lg.resize(sim.drisc_get(dt.id, 0, 8, lg.data()));
    EXPECT(lg.size() == 4 && sim.drisc_log_[dt.id].size() == 4, "the DRISC log has %zu records", lg.size());
    EXPECT(sim.drisc_log_[dt.id].spilled == (chunk <= 4 ? 4 / chunk * chunk : 0), "%llu records spilled (chunk %u)",
           (unsigned long long)sim.drisc_log_[dt.id].spilled, chunk);
    if (chunk <= 4) {  // (a read from the middle: the spilled chunk's last record and the tail's first)
        orrery::DriscRec two[2];
        EXPECT(sim.drisc_get(dt.id, 2, 2, two) == 2 && two[0].t0 == lg[2].t0 && two[1].t0 == lg[3].t0, "a read from 2");
    }
    if (lg.size() == 4) {
        EXPECT(lg[0].kind == 0 && lg[0].len == 34816 && lg[0].addr == 0x1000 && lg[0].t0 >= d0 && lg[0].t0 < d1,
               "DMA taken: kind %u len %u addr 0x%llx at %llu", lg[0].kind, lg[0].len, (unsigned long long)lg[0].addr,
               (unsigned long long)lg[0].t0);
        EXPECT(lg[1].kind == 1 && lg[1].len == 34816 && lg[1].t0 > lg[0].t0 && lg[1].t0 <= d1, "DMA landed at %llu",
               (unsigned long long)lg[1].t0);
        EXPECT(lg[2].kind == 2 && lg[2].noc_kind == orrery::NocTxn::Write && lg[2].len == 2048 && lg[2].addr == 0x40000 &&
                   lg[2].far == cb && lg[2].t0 >= d1 && lg[2].dt > 0,
               "write: kind %u noc kind %u len %u far 0x%x", lg[2].kind, lg[2].noc_kind, lg[2].len, lg[2].far);
        EXPECT(lg[3].kind == 2 && lg[3].noc_kind == orrery::NocTxn::Atomic && lg[3].addr == 0x20000 && lg[3].t0 > lg[2].t0,
               "atomic: kind %u noc kind %u addr 0x%llx", lg[3].kind, lg[3].noc_kind, (unsigned long long)lg[3].addr);
    }
    size_t other = 0;
    for (size_t i = 0; i < sim.drisc_log_.size(); i++)
        if (i != dt.id) other += sim.drisc_log_[i].size();
    EXPECT(other == 0 && sim.noc_log.empty(), "%zu records of other tiles, noc_log %zu", other, sim.noc_log.size());
}

// The diagnostics (Chip::note_diag; nothing in the timing reads them): NoC transfers of 0 bytes run on as the device
// runs them (their responses count, a barrier passes) and are counted (2); a core writing its go word as DONE (top byte
// 0) while a non-posted atomic's response is on its way is counted (3), and the same at a go (top byte not 0, 4).
static void test_diag() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    const uint32_t a = 16, b = 16 + 14 * 2, ca = coord(spec, a), cb = coord(spec, b), go = 0x31000;
    sim.done_words.push_back(go);
    sim.add_go_word(go);  // (a program's go / DONE word, as the dispatcher adds it)
    std::vector<uint32_t> p;
    LI(p, 5, N0);
    cmd(p, 0x1000000u, 17 | (12 << 6), 0x40000, ca, 0x10, 0, 0);  // a 0-byte DRAM read
    cmd(p, 0x40000, ca, 0x50000, cb, 0x12, 0, 0);                // a 0-byte non-posted write to B
    LI(p, 8, 1);
    p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED == 1
    p.push_back(BNE(2, 8, -4));
    p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED == 1
    p.push_back(BNE(2, 8, -4));
    stamp(p, 0x30000);
    LI(p, 11, WALL);  // the wall clock past 3000 cycles
    LI(p, 8, 3000);
    p.push_back(LW(10, 11, 0));
    p.push_back(B(6, 10, 8, -4));  // bltu x10, x8, -4
    cmd(p, 0x20000, cb, 0x20100, ca, 0x11, 0x107C, 1);  // a non-posted atomic +1 on B, then DONE at once
    LI(p, 11, go);
    p.push_back(SW(11, 0, 0));
    cmd(p, 0x20000, cb, 0x20100, ca, 0x11, 0x107C, 1);  // another, then a go word at once
    LI(p, 12, 0x80000000u);
    p.push_back(SW(11, 12, 0));
    LI(p, 8, 2);
    p.push_back(LW(2, 5, 0x200));  // NIU_MST_ATOMIC_RESP_RECEIVED == 2
    p.push_back(BNE(2, 8, -4));
    // the CB check (5), the tile running since the go: a store inside a CB (not counted), one in the gap between the
    // second and the third CB (1), a 32-byte read from B landing across the first CB's end (2)
    LI(p, 13, 0x40100);
    p.push_back(SW(13, 12, 0));
    LI(p, 13, 0x42008);
    p.push_back(SW(13, 12, 0));
    cmd(p, 0x60000, cb, 0x40FF0, ca, 0x10, 32, 0);
    LI(p, 8, 2);
    p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED == 2
    p.push_back(BNE(2, 8, -4));
    p.push_back(SW(11, 0, 0));     // DONE again, nothing on its way: not counted
    stamp(p, 0x30004);
    finish(p);
    // A's program's CBs as a launch's blob sets them: [0x40000, 0x41000), [0x41000, 0x42000), [0x42020, 0x43000) (a
    // 32-byte gap: still the static run), and one on a buffer far above (not in the run)
    std::vector<uint32_t> blob = {5, a, 0, 0, a, 0x40000, 0x41000, a, 0x41000, 0x42000, a, 0x42020, 0x43000,
                                  a, 0x100000, 0x101000};
    sim.host_blob_apply(reinterpret_cast<const uint8_t*>(blob.data()), blob.size() * 4);
    start(chip, a, 0, p);
    sim.run(1000000);
    const uint32_t s0 = chip.tiles[a]->l1.rd32(0x30000), s1 = chip.tiles[a]->l1.rd32(0x30004);
    const uint64_t z = chip.diag_more[0], dn = chip.diag_more[1], g = chip.diag_more[2], cbw = chip.diag_more[3];
    const auto& fc = chip.diag_more_first[3];
    printf("diag: CB writes %llu (first: kind %u, %u bytes at 0x%x, hart %u)\n", (unsigned long long)cbw, fc.chan & 0xFF,
           fc.chan >> 8, unsigned(fc.addr), fc.hart);
    EXPECT(cbw == 2 && (fc.chan & 0xFF) == 1 && fc.addr == 0x42008 && fc.hart == 0, "CB writes %llu", (unsigned long long)cbw);
    const auto &fz = chip.diag_more_first[0], &fd = chip.diag_more_first[1], &fg = chip.diag_more_first[2];
    printf("diag: 0-byte transfers %llu (first: tile %u hart %u pc 0x%x kind %u), at DONE %llu (atomics %u, reads / "
           "writes %u, pc 0x%x), at a go %llu (atomics %u), stamps %u / %u, B's sem %u\n",
           (unsigned long long)z, fz.tile, fz.hart, fz.pc, fz.chan & 0xFF, (unsigned long long)dn, fd.chan >> 20,
           (fd.chan >> 8) & 0xFFF, fd.pc, (unsigned long long)g, fg.chan >> 20, s0, s1, chip.tiles[b]->l1.rd32(0x20000));
    EXPECT(s0 != 0 && s1 != 0, "the program did not finish (0-byte transfers' responses)");
    EXPECT(z == 2 && fz.tile == a && fz.hart == 0 && fz.pc && (fz.chan & 0xFF) == orrery::NocTxn::Read,
           "0-byte transfers %llu", (unsigned long long)z);
    EXPECT(dn == 1 && (fd.chan >> 20) == 1 && ((fd.chan >> 8) & 0xFFF) == 0 && fd.hart == 0 && fd.pc &&
               (fd.chan & 3) == 1, "at DONE %llu chan 0x%x", (unsigned long long)dn, fd.chan);
    EXPECT(g == 1 && (fg.chan >> 20) >= 1, "at a go %llu chan 0x%x", (unsigned long long)g, fg.chan);
    EXPECT(chip.tiles[b]->l1.rd32(0x20000) == 2, "B's semaphore %u", chip.tiles[b]->l1.rd32(0x20000));
}

// The multicast crossings' diagnostic (Chip::note_diag 6, Sim::diag_mc): two senders' linked NoC 0 multicast chains in
// flight together, one's way to its rectangle's start corner running through the other's rectangle (the shape of a
// fc_ksplit layout that hung on the device), counted; the same chains on disjoint routers not; lone unlinked ones not
// (ORRERY_DIAG_MC 1).
static uint64_t mc_case(bool cross, bool linked) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    auto pc = [](uint32_t x, uint32_t y) { return x | (y << 6); };
    auto tile_of = [&](uint32_t px, uint32_t py) {
        for (uint32_t t = 0; t < chip.tiles.size(); t++)
            if (coord(spec, t) == pc(px, py)) return t;
        return ~0u;
    };
    // A at (1, 2): rectangle (3, 5)..(4, 6), its way (1, 2) -> (3, 2) -> (3, 5); B's rectangle (2, 2)..(3, 3) holds
    // (2, 2), (3, 2), (3, 3) of it.  Disjoint: A to (1, 4)..(2, 5), B at (4, 2) to (4, 3)..(5, 4)
    struct Mc { uint32_t sx, sy, x0, y0, x1, y1; };
    const Mc a = cross ? Mc{1, 2, 3, 5, 4, 6} : Mc{1, 2, 1, 4, 2, 5};
    const Mc b = cross ? Mc{2, 3, 2, 2, 3, 3} : Mc{4, 2, 4, 3, 5, 4};
    for (const Mc& m : {a, b}) {
        const uint32_t t = tile_of(m.sx, m.sy), me = pc(m.sx, m.sy), rect = pc(m.x0, m.y0) << 12 | pc(m.x1, m.y1);
        std::vector<uint32_t> p;
        LI(p, 5, N0);
        for (int k = 0; k < 3; k++)  // two linked packets, then the one that ends the chain (posted writes, 2 KiB)
            cmd(p, 0x40000, me, 0x60000, rect, linked && k < 2 ? 0x62 : 0x22, 2048, 0);
        finish(p);
        start(chip, t, 0, p);
    }
    sim.run(100000);
    return chip.diag_more[4];
}

static void test_diag_mc() {
    const uint64_t cross = mc_case(true, true), apart = mc_case(false, true), lone = mc_case(true, false);
    printf("diag mc: crossing linked chains %llu, disjoint %llu, crossing unlinked %llu\n", (unsigned long long)cross,
           (unsigned long long)apart, (unsigned long long)lone);
    EXPECT(cross == 1, "crossing linked chains counted %llu", (unsigned long long)cross);
    EXPECT(apart == 0, "disjoint chains counted %llu", (unsigned long long)apart);
    EXPECT(lone == 0, "lone unlinked multicasts counted %llu", (unsigned long long)lone);
}

// The multicast-with-DRAM-reads diagnostic (Chip::note_diag 7, ChipSpec::noc_mc_dram_read_jam_readers): the shape of
// hangs seen on the device (the MoE experts op's h multicast on NoC 1 while the gate | up cores read W1 on NoC 1 too;
// decode_matmul's x multicast on NoC 1 while its cores read their weights on NoC 1): core S multicasts 8 x 2 KiB on
// NoC 1 to a 2 x 2 rectangle while `readers` other cores each read 8 x 8 KiB from DRAM, on NoC 1 (counted at 20
// readers; not at 4, as the never-hung captures' at most 11), on NoC 0 (not: the form that never hung), or on NoC 1
// once S's multicasts are all sent (not: decode_matmul's reads after x, its default).
static uint64_t mcdr_case(uint32_t read_noc, uint32_t delay, uint32_t readers) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    chip.keep_payload = false;
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    const uint32_t N1 = 0xFFB30000u;
    auto pc = [](uint32_t x, uint32_t y) { return x | (y << 6); };
    auto tile_of = [&](uint32_t px, uint32_t py) {
        for (uint32_t t = 0; t < chip.tiles.size(); t++)
            if (coord(spec, t) == pc(px, py)) return t;
        return ~0u;
    };
    const uint32_t s = tile_of(1, 2), cs = pc(1, 2);
    std::vector<uint32_t> ps;
    LI(ps, 5, N1);
    for (int k = 0; k < 8; k++)  // (NoC 1: the rectangle from its high corner (4, 6) to its low one (3, 5))
        cmd(ps, 0x40000, cs, 0x60000, pc(4, 6) << 12 | pc(3, 5), 0x22, 2048, 0);
    stamp(ps, 0x30000);
    finish(ps);
    std::vector<uint32_t> rs;
    for (uint32_t k = 0; k < 25 && rs.size() < readers; k++) {  // (readers at x 1..5, y 7..11: away from S and the rectangle)
        const uint32_t px = 1 + k % 5, py = 7 + k / 5, t = tile_of(px, py), cr = pc(px, py);
        if (t == ~0u || t == s) continue;
        sim.add_payload_range(t, 0x40000, 0x80000);
        std::vector<uint32_t> pr;
        LI(pr, 5, read_noc ? N1 : N0);
        if (delay) {  // (the wall clock past `delay` cycles)
            LI(pr, 11, WALL);
            LI(pr, 8, delay);
            pr.push_back(LW(10, 11, 0));
            pr.push_back(B(6, 10, 8, -4));
        }
        const uint32_t n = 8, len = 8192;
        for (uint32_t i = 0; i < n; i++)
            cmd(pr, 0x1000000u + (t * n + i) * len, 17 | (12 << 6), 0x40000 + (i % 4) * len, cr, 0x10, len, 0);
        LI(pr, 8, n);
        pr.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED
        pr.push_back(BNE(2, 8, -4));
        stamp(pr, 0x30004);
        finish(pr);
        start(chip, t, 0, pr);
        rs.push_back(t);
    }
    start(chip, s, 0, ps);
    sim.run(20000000);
    bool done = chip.tiles[s]->l1.rd32(0x30000) != 0;
    for (uint32_t t : rs) done = done && chip.tiles[t]->l1.rd32(0x30004) != 0;
    EXPECT(done && rs.size() == readers, "mcdr case (noc %u, delay %u, %u readers) did not finish", read_noc, delay,
           readers);
    if (delay)
        EXPECT(chip.tiles[s]->l1.rd32(0x30000) < delay, "the multicasts still sent at %u, past the reads' %u",
               chip.tiles[s]->l1.rd32(0x30000), delay);
    return chip.diag_more[5];
}

static void test_diag_mcdr() {
    const uint64_t same = mcdr_case(1, 0, 20), few = mcdr_case(1, 0, 4), other = mcdr_case(0, 0, 20),
                   after = mcdr_case(1, 6000, 20);
    printf("diag mcdr: a NoC 1 multicast with 20 cores' DRAM reads on NoC 1 %llu, 4 cores' %llu, 20 on NoC 0 %llu, "
           "20 on NoC 1 after it %llu\n",
           (unsigned long long)same, (unsigned long long)few, (unsigned long long)other, (unsigned long long)after);
    EXPECT(same >= 1, "20 readers on the same NoC counted %llu", (unsigned long long)same);
    EXPECT(few == 0, "4 readers on the same NoC counted %llu", (unsigned long long)few);
    EXPECT(other == 0, "the other NoC counted %llu", (unsigned long long)other);
    EXPECT(after == 0, "reads after the multicasts counted %llu", (unsigned long long)after);
}

// The persistent semaphores' diagnostic (Chip::note_diag 8 / 9, Sim::diag_psem_*): tile A runs "programs" (a go, then
// a DONE, on its done word; its CBs [0x40000, 0x41000)) while tile B raises A's word 0x60000 (above the CBs: a global
// semaphore's place) by a NoC atomic 6,000 cycles apart; A's program waits until the word reaches its target and may
// set it back to 0 before its DONE. Cases: `grows` (targets 1, 2, 3, never set back: 8 once, held until read),
// `reset` (target 1 and set back in each, the one-shot receive counters' form: nothing), `at_target` (1, 2, 3, then a
// program that sets it back at 3 with no atomic in it, then 1, 2, 3 again: the next call's increments in early, as
// a row all-reduce's parity semaphore: 9 once, not 8), `past` (as at_target, then 1, 2, 3, 4: past the bound 3: 8, 9),
// `at_end` (1, 2, 3, then the program that sets it back at 3, the last: the fall seen at a DONE of a program that did
// not raise the word, 9).
// `mark` (not 0): the launch's payload ranges carry the marker (mark, 0xFFFFFFFF): the program takes that word as an
// argument (orrery.launch.psem_arg_ranges); the word's values then count only at the DONEs of programs that take
// it: `grows` with W marked counts as unmarked, with another word marked nothing.
// Returns {8 as read (Sim::diag_psem_pending added), 9}.
static std::pair<uint64_t, uint64_t> psem_case(const char* kind, uint32_t mark = 0) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    const uint32_t a = 16, b = 16 + 14 * 2, ca = coord(spec, a), cb = coord(spec, b), go = 0x31000, W = 0x60000;
    sim.done_words.push_back(go);
    sim.add_go_word(go);  // (a program's go / DONE word, as the dispatcher adds it)
    std::vector<uint32_t> blob = {2, a, 0, 0, a, 0x40000, 0x41000};
    if (mark) blob[0] = 3, blob.insert(blob.end(), {a, mark, 0xFFFFFFFFu});
    sim.host_blob_apply(reinterpret_cast<const uint8_t*>(blob.data()), blob.size() * 4);
    const std::string k(kind);
    std::vector<std::pair<uint32_t, bool>> progs;  // (target, set back before the DONE)
    if (k == "grows") progs = {{1, false}, {2, false}, {3, false}};
    if (k == "reset") progs = {{1, true}, {1, true}, {1, true}};
    if (k == "at_target" || k == "past") progs = {{1, false}, {2, false}, {3, false}, {3, true}, {1, false}, {2, false}, {3, false}};
    if (k == "past") progs.push_back({4, false});
    if (k == "at_end") progs = {{1, false}, {2, false}, {3, false}, {3, true}};  // (the fall seen only at the last DONE)
    uint32_t incs = 0;
    for (auto& [t, r] : progs) incs += (t == 3 && r) ? 0 : 1;  // (the set-back program at 3 has no atomic in it)
    std::vector<uint32_t> pa;
    LI(pa, 11, go);
    LI(pa, 13, W);
    LI(pa, 12, 0x80000000u);
    for (auto& [t, r] : progs) {
        pa.push_back(SW(11, 12, 0));  // the go
        LI(pa, 8, t);                 // (the target)
        pa.push_back(LW(2, 13, 0));
        pa.push_back(B(6, 2, 8, -4));  // bltu x2, x8, -4
        if (r) pa.push_back(SW(13, 0, 0));
        pa.push_back(SW(11, 0, 0));  // DONE
    }
    stamp(pa, 0x30000);
    finish(pa);
    std::vector<uint32_t> pb;
    LI(pb, 5, N0);
    for (uint32_t i = 1; i <= incs; i++) {
        LI(pb, 11, WALL);  // (the wall clock past 6,000 i cycles)
        LI(pb, 8, 6000 * i);
        pb.push_back(LW(10, 11, 0));
        pb.push_back(B(6, 10, 8, -4));
        cmd(pb, W, ca, 0x20100, cb, 0x01, 0x107C, 1);  // a posted atomic +1 on A's word
    }
    finish(pb);
    start(chip, a, 0, pa);
    start(chip, b, 0, pb);
    sim.run(4000000);
    EXPECT(chip.tiles[a]->l1.rd32(0x30000) != 0, "psem case (%s): A did not finish", kind);
    return {chip.diag_more[6] + sim.diag_psem_pending(nullptr), chip.diag_more[7]};
}

static void test_diag_psem() {
    const auto grows = psem_case("grows"), reset = psem_case("reset"), at = psem_case("at_target"), past = psem_case("past"),
               end = psem_case("at_end");
    printf("diag psem (8, 9): never set back (%llu, %llu), set back before each DONE (%llu, %llu), set back at its "
           "target with the next call early (%llu, %llu), then past that bound (%llu, %llu)\n",
           (unsigned long long)grows.first, (unsigned long long)grows.second, (unsigned long long)reset.first,
           (unsigned long long)reset.second, (unsigned long long)at.first, (unsigned long long)at.second,
           (unsigned long long)past.first, (unsigned long long)past.second);
    EXPECT(grows.first == 1 && grows.second == 0, "the growing word counted (%llu, %llu)",
           (unsigned long long)grows.first, (unsigned long long)grows.second);
    EXPECT(reset.first == 0 && reset.second == 0, "the word set back counted (%llu, %llu)",
           (unsigned long long)reset.first, (unsigned long long)reset.second);
    EXPECT(at.first == 0 && at.second == 1, "the word set back at its target counted (%llu, %llu)",
           (unsigned long long)at.first, (unsigned long long)at.second);
    EXPECT(past.first == 1 && past.second == 1, "the word past its bound counted (%llu, %llu)",
           (unsigned long long)past.first, (unsigned long long)past.second);
    printf("diag psem (8, 9): set back at its target by the last program, with no atomic in it (%llu, %llu)\n",
           (unsigned long long)end.first, (unsigned long long)end.second);
    EXPECT(end.first == 0 && end.second == 1, "the word set back by the last program counted (%llu, %llu)",
           (unsigned long long)end.first, (unsigned long long)end.second);
    const auto own = psem_case("grows", 0x60000), other = psem_case("grows", 0x60040);
    printf("diag psem (8, 9): growing, the programs take the word as an argument (%llu, %llu), take another word "
           "only (%llu, %llu)\n", (unsigned long long)own.first, (unsigned long long)own.second,
           (unsigned long long)other.first, (unsigned long long)other.second);
    EXPECT(own.first == 1 && own.second == 0, "the owners' growing word counted (%llu, %llu)",
           (unsigned long long)own.first, (unsigned long long)own.second);
    EXPECT(other.first == 0 && other.second == 0, "a word no program takes counted (%llu, %llu)",
           (unsigned long long)other.first, (unsigned long long)other.second);
}

// The diagnostics 3 / 4 at a done word the host only polls (orrery_system_wait: a fabric router's status) are not a
// core's go or DONE: tile A issues a non-posted atomic to B and at once writes 0xA2B2C2D2 (EDMStatus::
// LOCAL_HANDSHAKE_COMPLETE) into a done word: counted as a go (4) when the word is a program's go word, not when it is
// a polled word only (as an Ethernet router's status word in a 32-chip run).
static uint64_t poll_case(bool go_word) {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    const uint32_t a = 16, b = 16 + 14 * 2, ca = coord(spec, a), cb = coord(spec, b), w = 0x31000;
    sim.done_words.push_back(w);
    if (go_word) sim.add_go_word(w);
    std::vector<uint32_t> p;
    LI(p, 5, N0);
    cmd(p, 0x20000, cb, 0x20100, ca, 0x11, 0x107C, 1);  // a non-posted atomic +1 on B
    LI(p, 11, w);
    LI(p, 12, 0xA2B2C2D2u);
    p.push_back(SW(11, 12, 0));
    LI(p, 8, 1);
    p.push_back(LW(2, 5, 0x200));  // NIU_MST_ATOMIC_RESP_RECEIVED == 1
    p.push_back(BNE(2, 8, -4));
    finish(p);
    start(chip, a, 0, p);
    sim.run(100000);
    return chip.diag_more[2];
}

// The firmware's L1 region (Chip::note_diag 10, ChipSpec::l1_read_only_end; the watcher's "Local L1 overwrites
// mailboxes"): tile A reads 32 bytes of DRAM into its L1 at 0x2000 (below the region's end: counted) and at 0x40000
// (not), then writes 32 bytes into B's L1 at 0x100 (counted) and at 0x50000 (not).
static void test_diag_fwreg() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    EXPECT(spec.l1_read_only_end == 37632, "the Blackhole spec's l1_read_only_end %u", spec.l1_read_only_end);
    orrery::Chip chip(spec, 0xC0);
    orrery::Timing tm;
    orrery::Sim sim(chip, tm);
    const uint32_t a = 16, b = 16 + 14 * 2, ca = coord(spec, a), cb = coord(spec, b);
    std::vector<uint32_t> p;
    LI(p, 5, N0);
    cmd(p, 0x1000000u, 17 | (12 << 6), 0x2000, ca, 0x10, 32, 0);   // a DRAM read landing at 0x2000
    cmd(p, 0x1000000u, 17 | (12 << 6), 0x40000, ca, 0x10, 32, 0);  // and at 0x40000
    cmd(p, 0x40000, ca, 0x100, cb, 0x12, 32, 0);                   // a non-posted write into B at 0x100
    cmd(p, 0x40000, ca, 0x50000, cb, 0x12, 32, 0);                 // and at 0x50000
    LI(p, 8, 2);
    p.push_back(LW(2, 5, 0x208));  // NIU_MST_RD_RESP_RECEIVED == 2
    p.push_back(BNE(2, 8, -4));
    p.push_back(LW(2, 5, 0x204));  // NIU_MST_WR_ACK_RECEIVED == 2
    p.push_back(BNE(2, 8, -4));
    stamp(p, 0x30000);
    finish(p);
    start(chip, a, 0, p);
    sim.run(200000);
    EXPECT(chip.tiles[a]->l1.rd32(0x30000) != 0, "fwreg case: A did not finish");
    const auto& f = chip.diag_more_first[8];
    printf("diag fwreg: %llu (the first: chan 0x%x addr 0x%llx)\n", (unsigned long long)chip.diag_more[8].load(), f.chan,
           (unsigned long long)f.addr);
    EXPECT(chip.diag_more[8] == 2, "the firmware region's NoC transfers counted %llu", (unsigned long long)chip.diag_more[8].load());
    EXPECT((f.chan & 0xFF) == 1 && (f.addr & 0xFFFFFFFFu) == 0x2000 && (f.chan >> 12) == 32, "the first: chan 0x%x addr 0x%llx",
           f.chan, (unsigned long long)f.addr);
}

static void test_diag_pollword() {
    const uint64_t go = poll_case(true), poll = poll_case(false);
    printf("diag go words: a status written with an atomic on its way, the word a go word %llu, a polled word %llu\n",
           (unsigned long long)go, (unsigned long long)poll);
    EXPECT(go == 1, "a go word counted %llu", (unsigned long long)go);
    EXPECT(poll == 0, "a polled word counted %llu", (unsigned long long)poll);
}

int main(int argc, char** argv) {
    try {
        test_handshake();
        test_diag();
        test_diag_mc();
        test_diag_mcdr();
        test_diag_psem();
    test_diag_fwreg();
        test_diag_pollword();
        test_bounded_poll();
        test_mailbox_fifo();
        test_small_payload();
        test_dram_reads();
        test_l1_net();
        test_l1_net_svc_gap();
        test_dram_writes();
    test_dram_partial_writes();
        test_rv_mmio_use();
        test_dram_write_net();
        test_dram_wq_chan();
        test_dram_port_flow();
        test_dram_chan_frac();
        test_req_switches();
        test_noc_req_wr_share();
        test_noc_wr_req_share();
        test_noc_write_sent();
        test_l1_write_net();
        test_pipe();
        test_pipe_retry();
        test_pipe_drain_any();
        test_load_ahead();
        test_load_retire();
        test_load_retire_use();
        test_l1_port();
        test_icache();
        test_div();
        test_tensix_handover();
        test_tensix_dest_raw();
        test_tt_push_rate();
        test_drisc();
        test_drisc(2048);
        test_drisc(0, 3);
        test_scale(argc > 1 ? uint32_t(atoi(argv[1])) : 32);
    } catch (const orrery::Error& e) {
        printf("FAIL: %s\n", e.what());
        return 1;
    }
    printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
