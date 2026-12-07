// SPDX-License-Identifier: Apache-2.0
// orrery unit tests that need no oracle: the Tensix decoder (from the ISA JSON), the MOP / REPLAY front end, a
// TRISC pushing Tensix instructions through its own pipe, the boot translation tables.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "chip.h"
#include "orrery.h"
#include "rvasm.h"
#include "tensix_isa.h"

using namespace rvasm;

static int g_fail = 0;
#define EXPECT(cond, ...)                         \
    do {                                          \
        if (!(cond)) {                            \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                  \
            printf("\n");                         \
            g_fail++;                             \
        }                                         \
    } while (0)

static void test_tensix_decode() {
    // MVMUL (opcode 0x26): dst 9:0, addr_mode 16:14, instr_mod19 19:19, clear_dvalid 23:22
    uint32_t w = (0x26u << 24) | (2u << 22) | (1u << 19) | (5u << 14) | 0x123;
    orrery::TtInst in;
    EXPECT(orrery::tt_decode(w, &in), "MVMUL decodes");
    EXPECT(!strcmp(in.op->name, "MVMUL"), "name %s", in.op->name);
    EXPECT(in.get("dst") == 0x123 && in.get("addr_mode") == 5 && in.get("instr_mod19") == 1 && in.get("clear_dvalid") == 2,
           "MVMUL fields: %s", orrery::tt_disasm(in).c_str());
    // a bit outside every field is a malformed instruction
    EXPECT(!orrery::tt_decode(w | (1u << 12), &in), "MVMUL with a stray bit is refused");
    int known = 0;
    for (int op = 0; op < 256; op++) known += orrery::tt_op(uint8_t(op)) != nullptr;
    EXPECT(known == 137, "opcodes in the table: %d", known);
}

static void test_mop_replay() {
    orrery::TensixFront f;
    const uint32_t NOP = 0x02u << 24;
    const uint32_t A = (0x28u << 24) | 1, Bw = (0x28u << 24) | 2, C = (0x26u << 24) | 3;
    // MOP type 0, loop_count 3 (4 iterations), flags 0: emits cfg[3] once per iteration
    for (int i = 0; i < 9; i++) f.th_[0].mop_cfg[i] = NOP;
    f.th_[0].mop_cfg[1] = 0;
    f.th_[0].mop_cfg[3] = A;
    f.push(0, (0x01u << 24) | (3u << 16), false);
    EXPECT(f.th_[0].fifo.size() == 4 && f.th_[0].fifo[0] == A, "MOP type 0: %zu instructions", f.th_[0].fifo.size());
    f.th_[0].fifo.clear();
    // MOP type 1: outer 2 x (start, inner 3 x loop_op, end0); last inner op replaced by the loop0/loop1 last instr
    f.th_[0].mop_cfg[0] = 2;      // outer
    f.th_[0].mop_cfg[1] = 3;      // inner
    f.th_[0].mop_cfg[2] = C;      // start
    f.th_[0].mop_cfg[3] = Bw;     // end0
    f.th_[0].mop_cfg[4] = NOP;    // end1
    f.th_[0].mop_cfg[5] = A;      // loop op
    f.th_[0].mop_cfg[6] = NOP;    // loop op1
    f.th_[0].mop_cfg[7] = Bw;     // loop0 last
    f.th_[0].mop_cfg[8] = C;      // loop1 last
    f.push(0, (0x01u << 24) | (1u << 23), false);
    // per outer iteration: C, A, A, (C | Bw for the last), Bw -> 5; two iterations -> 10
    EXPECT(f.th_[0].fifo.size() == 10, "MOP type 1: %zu instructions", f.th_[0].fifo.size());
    if (f.th_[0].fifo.size() == 10) {
        EXPECT(f.th_[0].fifo[3] == C && f.th_[0].fifo[8] == Bw, "MOP type 1 last-of-loop instructions");
    }
    f.th_[0].fifo.clear();
    // REPLAY: record 3 (no exec), then play them twice
    uint32_t rec = (0x04u << 24) | (0u << 14) | (3u << 4) | 1;  // load_mode, len 3, start 0
    f.push(1, rec, false);
    f.push(1, A, false);
    f.push(1, Bw, false);
    f.push(1, C, false);
    EXPECT(f.th_[1].fifo.empty(), "recording without exec pushes nothing");
    uint32_t play = (0x04u << 24) | (3u << 4);
    f.push(1, play, false);
    f.push(1, play, false);
    EXPECT(f.th_[1].fifo.size() == 6 && f.th_[1].fifo[2] == C, "REPLAY played: %zu", f.th_[1].fifo.size());
}

static void test_trisc_push() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);
    orrery::Tile& t = *chip.tiles[0];
    // TRISC0 at its reset PC: write MOP config word 3 via MMIO, push MOP (loop 1) and a plain instruction via TTI
    std::vector<uint32_t> p;
    LI(p, 5, 0xFFB80000u);                      // TENSIX_MOP_CFG
    LI(p, 6, (0x28u << 24) | 7);                // cfg[3] = ELWADD dst 7
    p.push_back(SW(5, 6, 3 * 4));
    p.push_back(SW(5, 0, 1 * 4));               // flags 0
    p.push_back(TTI((0x01u << 24) | (1u << 16)));  // MOP type 0, 2 iterations
    p.push_back(TTI((0x26u << 24) | 9));        // MVMUL dst 9
    uint32_t end = uint32_t(p.size() * 4);
    p.push_back(JAL(0, 0));
    uint32_t pc0 = spec.harts[1].reset_pc;
    t.l1.write(pc0, p.data(), uint32_t(p.size() * 4));
    t.mmio_wr32(0xFF, 0xFFB121B0u, 0x47800 & ~0x1000u);  // TRISC0 out of reset
    orrery::Hart& h = t.hart[1];
    EXPECT(h.pc == pc0, "TRISC0 reset pc 0x%x", h.pc);
    for (int i = 0; i < 100 && h.pc != pc0 + end; i++) orrery::rv32_step(h);
    EXPECT(h.pc == pc0 + end, "TRISC0 ran to the end");
    EXPECT(t.tt.th_[0].fifo.size() == 3, "thread 0 FIFO: %zu", t.tt.th_[0].fifo.size());
    if (t.tt.th_[0].fifo.size() == 3) {
        orrery::TtInst in;
        orrery::tt_decode(t.tt.th_[0].fifo[2], &in);
        EXPECT(!strcmp(in.op->name, "MVMUL") && in.get("dst") == 9, "last is MVMUL 9: %s", orrery::tt_disasm(in).c_str());
    }
}

static void test_boot_tables() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip chip(spec, 0xC0);  // logical columns 6, 7 fused off (physical 7, 10)
    // every unharvested tile's logical x is its rank among unharvested columns; remap of it gives back the tile
    for (auto& tp : chip.tiles) {
        orrery::Tile& t = *tp;
        if (t.clock_off) continue;
        uint32_t lx = t.noc[0].id_logical & 63;
        uint32_t back = chip.remap(t.noc[0], 0, t.noc[0].id_logical);
        EXPECT(back == t.phys_coord(), "tile %u: logical x %u remaps to 0x%x, not 0x%x", t.id, lx, back, t.phys_coord());
        // NoC1 sees the mirrored grid
        uint32_t back1 = chip.remap(t.noc[1], 1, t.noc[1].id_logical);
        EXPECT(back1 == t.phys_coord(), "tile %u: NoC1 logical remaps to 0x%x", t.id, back1);
    }
    // DRAM: virtual (17, 12) is channel 0's first endpoint (x 0, gddr row 0)
    auto [kind, ch] = chip.coord_kind(chip.remap(chip.tiles[0]->noc[0], 0, 17 | (12 << 6)));
    EXPECT(kind == 'D' && ch == 0, "virtual (17,12) -> %c%u", kind, ch);
}

// The decode memo (rv32.h) against decoding every word: two chips, one with the memo and one without, run the same
// words from the same state; after every step the outcome, pc, registers, class, word, memory access, the error
// message of a refused word, and at the end L1 and local memory, must be the same. The words: random fields of every
// opcode, random words, Tensix pushes; code that stores over itself; the host writing other code over the same pcs;
// three tiles with different code at one pc stepped in turn (more than the memo's two entries a pc).
static uint32_t rnd(uint64_t& s) {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return uint32_t(s >> 11);
}

// rough: every field at random (many words refused); clean: only words the cores accept (long runs)
static uint32_t random_word(uint64_t& s, bool clean) {
    static const uint32_t ops[] = {0x73, 0x0F, 0x2F, 0x07, 0x27, 0x53, 0x0B, 0x57};
    const uint32_t w = rnd(s), rd = rnd(s) % 32, rs1 = rnd(s) % 32, rs2 = rnd(s) % 32;
    const uint32_t c = rnd(s) % 100;
    if (c < 30) {  // ALU immediate
        uint32_t f3 = rnd(s) % 8;
        int32_t imm = int32_t(rnd(s) % 4096) - 2048;
        if (clean && f3 == 1) imm = rnd(s) % 2 ? int32_t(rnd(s) % 32) : 0x600 + int32_t(rnd(s) % 3);
        if (clean && f3 == 5) imm = (rnd(s) % 2 ? 0x400 : 0) + int32_t(rnd(s) % 32);
        return rvasm::I(0x13, rd, f3, rs1, imm);
    }
    if (c < 32) return rvasm::I(0x13, rd, rnd(s) % 2 ? 1 : 5, rs1, int32_t((rnd(s) % 4 ? 0x400 : 0x600) | (rnd(s) % 40)));
    if (c < 50) {  // ALU registers: base, M, Zba / Zbb, or any funct7
        static const uint32_t f7[] = {0, 0, 0, 32, 1, 1, 5, 16, 48, 4};
        uint32_t f = rnd(s) % 8 ? f7[rnd(s) % 10] : rnd(s) % 128, f3 = rnd(s) % 8;
        if (clean) {
            static const uint32_t ok[][2] = {{0, 0}, {32, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {32, 5}, {0, 6},
                                             {0, 7}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7},
                                             {5, 4}, {5, 5}, {5, 6}, {5, 7}, {16, 2}, {16, 4}, {16, 6}, {32, 4},
                                             {32, 6}, {32, 7}, {48, 1}, {48, 5}, {4, 4}};
            const auto& o = ok[rnd(s) % (sizeof(ok) / sizeof(ok[0]))];
            f = o[0], f3 = o[1];
        }
        return rvasm::R(f, rs2, rs1, f3, rd, 0x33);
    }
    if (c < 65) {  // loads and stores off x10 (local memory) / x11 (L1), mostly aligned
        static const uint32_t lf3[] = {0, 1, 2, 4, 5};
        uint32_t base = 10 + rnd(s) % 2, f3 = clean ? lf3[rnd(s) % 5] : rnd(s) % 8;
        int32_t off = int32_t(rnd(s) % 64) - 16;
        if (clean || rnd(s) % 4) off &= ~3;
        return rnd(s) % 2 ? rvasm::I(0x03, rd, f3, base, off) : rvasm::S(clean ? f3 % 3 : f3 % 4, base, rs2, off);
    }
    const int32_t odd = !clean && rnd(s) % 16 == 0 ? 2 : 0;
    if (c < 75) {
        static const uint32_t bf3[] = {0, 1, 4, 5, 6, 7};
        return rvasm::B(clean ? bf3[rnd(s) % 6] : rnd(s) % 8, rs1 % 16, rs2 % 16, (int32_t(rnd(s) % 32) - 12) * 4 + odd);
    }
    if (c < 78) return rvasm::LUI(rd, w);
    if (c < 81) return rvasm::AUIPC(rd, w);
    if (c < 84) return rvasm::JAL(rd, (int32_t(rnd(s) % 32) - 12) * 4 + odd);
    if (c < 87) return rvasm::I(0x67, rd, clean || rnd(s) % 8 ? 0 : rnd(s) % 8, 12, int32_t(rnd(s) % 64) * 4 + odd);
    if (c < 89 || clean) return rvasm::I(0x13, rd, 0, rs1, int32_t(rnd(s) % 64));
    if (c < 92) return w & ~3u;  // a Tensix push
    if (c < 96) return w;        // anything
    return (w & ~0x7Fu) | ops[rnd(s) % 8];
}

static void test_decode_memo() {
    orrery::ChipSpec spec = orrery::chip_spec_default();
    orrery::Chip on(spec, 0xC0), off(spec, 0xC0);
    for (auto& t : off.tiles)
        for (auto& h : t->hart) h.memo = nullptr;
    EXPECT(on.memo && on.tiles[0]->hart[0].memo == on.memo.get(), "the memo is on by default");
    const uint32_t pc0 = 0x30000, nw = 96;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    uint64_t steps = 0, refused = 0, decodes0 = on.memo->decodes;
    auto init = [&](orrery::Tile& t, uint64_t rs) {
        orrery::Hart& h = t.hart[0];
        for (uint32_t r = 1; r < 32; r++) h.x[r] = rnd(rs);
        h.x[10] = h.lmem_base + 64;
        h.x[11] = 0x20000;
        h.x[12] = pc0 + 4 * (rnd(rs) % 32);
        h.pc = pc0;
        h.instret = 0;
        h.inst = h.mem_addr = h.mem_value = 0;
        h.cls = orrery::Cls::Alu;
    };
    // one step on each chip; false once a word was refused (the same way on both)
    auto step = [&](orrery::Tile& a, orrery::Tile& b) {
        orrery::Hart &ha = a.hart[0], &hb = b.hart[0];
        std::string ea, eb;
        orrery::Step sa = orrery::Step::Ok, sb = orrery::Step::Ok;
        try { sa = orrery::rv32_step(ha); } catch (const orrery::Error& e) { ea = e.what(); }
        try { sb = orrery::rv32_step(hb); } catch (const orrery::Error& e) { eb = e.what(); }
        steps++;
        EXPECT(ea == eb, "refusal differs: '%s' / '%s'", ea.c_str(), eb.c_str());
        if (!ea.empty() || !eb.empty()) {
            refused++;
            return false;
        }
        bool same = sa == sb && ha.pc == hb.pc && !memcmp(ha.x, hb.x, sizeof(ha.x)) && ha.cls == hb.cls &&
                    ha.inst == hb.inst && ha.mem_addr == hb.mem_addr && ha.mem_value == hb.mem_value &&
                    ha.instret == hb.instret;
        EXPECT(same, "state differs after inst 0x%08x at 0x%x", hb.inst, hb.pc);
        return same && sa == orrery::Step::Ok;
    };
    auto same_mem = [&](orrery::Tile& a, orrery::Tile& b, const char* what) {
        std::vector<uint8_t> ma(0x40000), mb(0x40000);
        a.l1.read(0, ma.data(), uint32_t(ma.size()));
        b.l1.read(0, mb.data(), uint32_t(mb.size()));
        EXPECT(ma == mb && !memcmp(a.hart[0].lmem, b.hart[0].lmem, a.hart[0].lmem_size), "%s: memory differs", what);
    };
    // random words, run until refused or 300 steps (a third of the trials rough words, the rest clean ones); every 4th
    // trial the host rewrites the same pcs halfway
    for (int trial = 0; trial < 3000; trial++) {
        const bool clean = trial % 3 != 0;
        std::vector<uint32_t> p(nw);
        for (auto& w : p) w = random_word(seed, clean);
        orrery::Tile &a = *on.tiles[0], &b = *off.tiles[0];
        a.l1.write(pc0, p.data(), nw * 4);
        b.l1.write(pc0, p.data(), nw * 4);
        uint64_t rs = seed;
        init(a, rs);
        init(b, rs);
        for (int i = 0; i < 300 && step(a, b); i++)
            if (trial % 4 == 0 && i == 150) {
                for (auto& w : p) w = random_word(seed, clean);
                a.l1.write(pc0, p.data(), nw * 4);
                b.l1.write(pc0, p.data(), nw * 4);
            }
        same_mem(a, b, "random words");
    }
    // code that stores over itself: T runs, the store puts another word at T, the loop runs T again
    {
        using namespace rvasm;
        std::vector<uint32_t> p;
        LI(p, 5, pc0 + 5 * 4);                    // 0, 1: x5 = &T
        LI(p, 6, ADDI(7, 7, 100));                // 2, 3: x6 = the new word
        p.push_back(ADDI(8, 0, 2));               // 4: two passes
        p.push_back(ADDI(7, 7, 5));               // 5: T
        p.push_back(SW(5, 6, 0));                 // 6: T = addi x7, x7, 100
        p.push_back(ADDI(8, 8, -1));              // 7
        p.push_back(BNE(8, 0, -12));              // 8: back to T
        p.push_back(JAL(0, 0));                   // 9
        for (orrery::Chip* c : {&on, &off}) {
            orrery::Tile& t = *c->tiles[1];
            t.l1.write(pc0, p.data(), uint32_t(p.size() * 4));
            orrery::Hart& h = t.hart[0];
            h.x[7] = 0;
            h.pc = pc0;
            for (int i = 0; i < 40 && h.pc != pc0 + 9 * 4; i++) orrery::rv32_step(h);
            EXPECT(h.pc == pc0 + 9 * 4 && h.x[7] == 105, "self-modifying code: x7 = %u (%s)", h.x[7],
                   c == &on ? "memo" : "no memo");
        }
    }
    // three tiles, different code at the same pcs, one step each in turn
    {
        std::vector<std::vector<uint32_t>> progs(3);
        for (auto& p : progs) {
            p.resize(nw);
            for (auto& w : p) w = random_word(seed, true);
        }
        uint64_t rs = seed;
        for (int k = 0; k < 3; k++) {
            on.tiles[2 + k]->l1.write(pc0, progs[k].data(), nw * 4);
            off.tiles[2 + k]->l1.write(pc0, progs[k].data(), nw * 4);
            init(*on.tiles[2 + k], rs);
            init(*off.tiles[2 + k], rs);
        }
        bool live[3] = {true, true, true};
        for (int i = 0; i < 300; i++)
            for (int k = 0; k < 3; k++)
                if (live[k]) live[k] = step(*on.tiles[2 + k], *off.tiles[2 + k]);
        for (int k = 0; k < 3; k++) same_mem(*on.tiles[2 + k], *off.tiles[2 + k], "three tiles");
    }
    // rv32_run_step against rv32_step without the memo, one at a time, with the engine's bookkeeping done here: the
    // same state after each call; the instructions it ran in the block were no loads past local memory, AMOs or
    // backward edges the wait detection looks at (stores and TTIs the bus took may run there); its *t / *effects /
    // *count those instructions' bookkeeping (a side effect for each store and TTI)
    uint64_t runs = 0, in_blocks = 0;
    uint32_t cpi[size_t(orrery::Cls::Count)];
    for (uint32_t c = 0; c < uint32_t(orrery::Cls::Count); c++) cpi[c] = 1 + c * 3;
    for (int trial = 0; trial < 2000; trial++) {
        std::vector<uint32_t> p(nw);
        for (auto& w : p) w = random_word(seed, trial % 4 != 0);
        orrery::Tile &a = *on.tiles[5], &b = *off.tiles[5];
        a.l1.write(pc0, p.data(), nw * 4);
        b.l1.write(pc0, p.data(), nw * 4);
        uint64_t rs = seed;
        init(a, rs);
        init(b, rs);
        orrery::Hart &ha = a.hart[0], &hb = b.hart[0];
        bool go = true;
        for (int call = 0; call < 100 && go; call++) {
            uint64_t ta = 0, ea = 0, ca = 0, tb = 0, eb = 0, cb = 0;
            uint32_t n = 0, spc = 0, max = rnd(seed) % 12;
            std::string xa, xb;
            orrery::Step sa = orrery::Step::Ok, sb = orrery::Step::Ok;
            try { sa = orrery::rv32_run_step(ha, max, cpi, &ta, &ea, &ca, &n, &spc); } catch (const orrery::Error& e) { xa = e.what(); }
            runs++;
            // refused in the block or the stepped one (*count is added when the block ends: not here): the other chip
            // steps until it refuses too, at most the budget and the stepped one
            if (!xa.empty()) n = max;
            in_blocks += n;
            // the same on the other chip, one step at a time: n instructions (each one a block may run), then one
            for (uint32_t k = 0; k <= n && xb.empty(); k++) {
                const uint32_t pc = hb.pc;
                try { sb = orrery::rv32_step(hb); } catch (const orrery::Error& e) { xb = e.what(); break; }
                if (k == n) {
                    EXPECT(pc == spc || !xa.empty(), "stepped pc 0x%x / 0x%x", spc, pc);
                    break;
                }
                const orrery::Cls c = hb.cls;
                const bool bus = c == orrery::Cls::Load || c == orrery::Cls::LoadMmio || c == orrery::Cls::Amo;
                const bool back = hb.pc <= pc && (c == orrery::Cls::BranchTaken ||
                                                  (c == orrery::Cls::Jump && ((hb.inst >> 7) & 31) == 0 && ((hb.inst >> 2) & 31) != 0x19));
                EXPECT(sb == orrery::Step::Ok && !bus && !back, "block ran inst 0x%08x at 0x%x (class %s)", hb.inst, pc,
                       orrery::cls_name(c));
                tb += cpi[size_t(c)];
                cb++;
                eb += c == orrery::Cls::StoreLocal || c == orrery::Cls::Store || c == orrery::Cls::StoreMmio || c == orrery::Cls::Tti;
            }
            EXPECT(xa == xb, "refusal differs: '%s' / '%s'", xa.c_str(), xb.c_str());
            if (!xa.empty() || !xb.empty()) break;
            bool same = sa == sb && ha.pc == hb.pc && !memcmp(ha.x, hb.x, sizeof(ha.x)) && ha.cls == hb.cls &&
                        ha.inst == hb.inst && ha.mem_addr == hb.mem_addr && ha.mem_value == hb.mem_value &&
                        ha.instret == hb.instret && ta == tb && ea == eb && ca == cb && n <= max;
            EXPECT(same, "run_step differs (n %u max %u, t %llu / %llu) at 0x%x", n, max, (unsigned long long)ta,
                   (unsigned long long)tb, hb.pc);
            go = same && sa == orrery::Step::Ok;
        }
        same_mem(a, b, "run_step");
    }
    printf("decode memo: %llu steps, %llu refused words, %llu decodes; run_step: %llu calls, %llu in blocks\n",
           (unsigned long long)steps,
           (unsigned long long)refused, (unsigned long long)(on.memo->decodes - decodes0), (unsigned long long)runs,
           (unsigned long long)in_blocks);
}

int main() {
    try {
        test_tensix_decode();
        test_mop_replay();
        test_trisc_push();
        test_boot_tables();
        test_decode_memo();
    } catch (const orrery::Error& e) {
        printf("FAIL: %s\n", e.what());
        return 1;
    }
    printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
