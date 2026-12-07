// SPDX-License-Identifier: Apache-2.0
// orrery differential tests against unmodified ttsim (linked from ttsim's own build as the oracle).
//
// 1. rv32: random blocks of RV32 instructions (base ISA, M, Zba/Zbb, pack/brev8, loads/stores, AMOs, the F subset,
//    branches/jumps over one instruction) on one BRISC; every block's registers and the scratch memory compared.
// 2. noc: one BRISC programs NoC0 command buffers (reads, posted / non-posted writes, atomics, a multicast into a
//    rectangle of other tiles) and stores the counters, NODE_ID, NOC_ID_LOGICAL and atomic results; the stored words
//    and the destination tiles' L1 compared.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "chip.h"
#include "orrery.h"
#include "rvasm.h"

using namespace rvasm;

// ttsim (C++ linkage, from its objects)
void tile_wr_bytes(uint32_t coord, uint64_t addr, const void* p, uint32_t size);
void tile_rd_bytes(uint32_t coord, uint64_t addr, void* p, uint32_t size);
uint32_t tensix_harvested_column_mask();
extern "C" void libttsim_init();
extern "C" void libttsim_clock(uint32_t n_clocks);

namespace {

constexpr uint32_t kTable = 0x40000, kResult = 0x60000, kScratch = 0x80000, kScratchSize = 4096;
constexpr uint32_t kMaxBlocks = 400;  // code below kTable (~0x2B0 bytes a block), tables and results 0x20000 each

struct Prog {
    std::vector<uint32_t> code;
    uint32_t end_pc = 0;  // the final self-loop
    uint64_t steps = 0;   // an upper bound on instructions executed
};

uint32_t rnd_float(std::mt19937& g) {
    static const uint32_t special[] = {0, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x00000001u, 0x807FFFFFu,
                                       0x3F800000u, 0xBF800000u, 0x4F000000u, 0xCF000000u, 0x4F800000u};
    uint32_t r = g();
    if (r % 5 == 0) return special[g() % std::size(special)];
    // normal numbers of moderate size, and occasionally any bit pattern
    if (r % 7 == 0) return g();
    uint32_t exp = 100 + g() % 60;
    return (g() & 0x80000000u) | (exp << 23) | (g() & 0x7FFFFF);
}

uint32_t rnd_value(std::mt19937& g) {
    static const uint32_t special[] = {0, 1, 0xFFFFFFFFu, 0x80000000u, 0x7FFFFFFFu, 31, 32, 0xFFFF, 0x8000};
    return (g() % 4 == 0) ? special[g() % std::size(special)] : g();
}

// One random instruction writing a register in 1..29 (x30 = table / result pointer, x31 = scratch base).
void emit_random(std::mt19937& g, std::vector<uint32_t>& p) {
    auto rd = [&] { return 1 + g() % 29; };
    auto rs = [&] { return g() % 32; };
    switch (g() % 14) {
        case 0: case 1: {  // OP
            static const uint32_t ops[][2] = {{0, 0}, {32, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {32, 5}, {0, 6},
                                              {0, 7}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7},
                                              {5, 4}, {5, 5}, {5, 6}, {5, 7}, {16, 2}, {16, 4}, {16, 6}, {32, 4},
                                              {32, 6}, {32, 7}, {48, 1}, {48, 5}, {4, 4}};
            auto& o = ops[g() % std::size(ops)];
            p.push_back(R(o[0], rs(), rs(), o[1], rd(), 0x33));
            break;
        }
        case 2: case 3: {  // OP-IMM
            uint32_t f3 = g() % 8;
            int32_t imm;
            if (f3 == 1) {
                static const int32_t u[] = {0x600, 0x601, 0x602, 0x604, 0x605};
                imm = g() % 2 ? int32_t(g() % 32) : u[g() % std::size(u)];
            } else if (f3 == 5) {
                switch (g() % 6) {
                    case 0: case 1: imm = int32_t(g() % 32); break;
                    case 2: imm = int32_t(0x400 + g() % 32); break;
                    case 3: imm = int32_t(0x600 + g() % 32); break;
                    case 4: imm = 0x287; break;
                    default: imm = g() % 2 ? 0x698 : 0x687; break;
                }
            } else {
                imm = int32_t(g() % 4096) - 2048;
            }
            p.push_back(I(0x13, rd(), f3, rs(), imm));
            break;
        }
        case 4: p.push_back(LUI(rd(), g())); break;
        case 5: p.push_back(AUIPC(rd(), g())); break;
        case 6: {  // loads off the scratch base
            static const uint32_t f3s[] = {0, 1, 2, 4, 5};
            uint32_t f3 = f3s[g() % 5], size = (f3 & 3) == 0 ? 1 : (f3 & 3) == 1 ? 2 : 4;
            p.push_back(I(0x03, rd(), f3, 31, int32_t((g() % 2048) & ~(size - 1))));
            break;
        }
        case 7: {  // stores
            uint32_t f3 = g() % 3, size = 1u << f3;
            p.push_back(S(f3, 31, rs(), int32_t((g() % 2048) & ~(size - 1))));
            break;
        }
        case 8: {  // AMOs on the scratch base word
            static const uint32_t f5[] = {0x00, 0x01, 0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C};
            p.push_back(AMO(f5[g() % std::size(f5)], rd(), 31, rs()));
            break;
        }
        case 9: {  // a branch over one instruction
            static const uint32_t f3s[] = {0, 1, 4, 5, 6, 7};
            p.push_back(B(f3s[g() % 6], rs(), rs(), 8));
            p.push_back(ADDI(rd(), rs(), int32_t(g() % 2048)));
            break;
        }
        case 10: {  // JAL / JALR over one instruction
            if (g() % 2) {
                p.push_back(JAL(rd(), 8));
            } else {
                uint32_t r = rd();
                p.push_back(AUIPC(r, 0));
                p.push_back(I(0x67, rd(), 0, r, 12));  // JALR to auipc + 12, past the next one
            }
            p.push_back(ADDI(rd(), rs(), 7));
            break;
        }
        case 11: case 12: {  // F: arithmetic (rm = dyn), sign, min/max, compares, conversions, moves
            uint32_t fd = g() % 32, fa = g() % 32, fb = g() % 32;
            switch (g() % 12) {
                case 0: p.push_back(R(0x00, fb, fa, 7, fd, 0x53)); break;  // FADD.S
                case 1: p.push_back(R(0x04, fb, fa, 7, fd, 0x53)); break;  // FSUB.S
                case 2: p.push_back(R(0x08, fb, fa, 7, fd, 0x53)); break;  // FMUL.S
                case 3: p.push_back(R(0x10, fb, fa, g() % 3, fd, 0x53)); break;  // FSGNJ*
                case 4: p.push_back(R(0x14, fb, fa, g() % 2, fd, 0x53)); break;  // FMIN/FMAX
                case 5: p.push_back(R(0x50, fb, fa, g() % 3, rd(), 0x53)); break;  // FLE/FLT/FEQ
                case 6: p.push_back(R(0x60, g() % 2, fa, g() % 2 ? 0 : 7, rd(), 0x53)); break;  // FCVT.W[U].S
                case 7: p.push_back(R(0x68, g() % 2, rs(), g() % 2 ? 0 : 7, fd, 0x53)); break;  // FCVT.S.W[U]
                case 8: p.push_back(R(0x70, 0, fa, g() % 2, rd(), 0x53)); break;  // FMV.X.W / FCLASS
                case 9: p.push_back(R(0x78, 0, rs(), 0, fd, 0x53)); break;  // FMV.W.X
                default: {  // FMADD/FMSUB/FNMSUB/FNMADD
                    static const uint32_t ops[] = {0x43, 0x47, 0x4B, 0x4F};
                    p.push_back(R(((g() % 32) << 2) | 0, fb, fa, 7, fd, ops[g() % 4]));
                }
            }
            break;
        }
        default: p.push_back(CSRRS(rd(), 0x7C0, 0)); break;  // read CFG0
    }
}

Prog rv32_prog(std::mt19937& g, uint32_t blocks, uint32_t per_block, std::vector<uint32_t>* table) {
    Prog pr;
    auto& p = pr.code;
    LI(p, 31, kScratch);
    for (uint32_t b = 0; b < blocks; b++) {
        LI(p, 30, kTable + b * 64 * 4);
        for (uint32_t r = 1; r < 30; r++) p.push_back(LW(r, 30, int32_t(r * 4)));
        for (uint32_t f = 0; f < 32; f++) p.push_back(FLW(f, 30, int32_t((32 + f) * 4)));
        for (uint32_t i = 0; i < per_block; i++) emit_random(g, p);
        LI(p, 30, kResult + b * 64 * 4);
        for (uint32_t r = 1; r < 30; r++) p.push_back(SW(30, r, int32_t(r * 4)));
        for (uint32_t f = 0; f < 32; f++) p.push_back(FSW(30, f, int32_t((32 + f) * 4)));
        for (uint32_t r = 1; r < 30; r++) (*table)[b * 64 + r] = rnd_value(g);
        for (uint32_t f = 0; f < 32; f++) (*table)[b * 64 + 32 + f] = rnd_float(g);
    }
    pr.end_pc = uint32_t(p.size() * 4);
    p.push_back(JAL(0, 0));
    pr.steps = p.size() + 16;
    return pr;
}

// The NoC program: BRISC of the tile at virtual (vx, vy) drives command buffer 0 of NoC0.
Prog noc_prog(uint32_t me_virtual) {
    Prog pr;
    auto& p = pr.code;
    const uint32_t N = 0xFFB20000u;
    uint32_t out = kResult;
    auto store_reg = [&](uint32_t off) {  // *out++ = NoC0 register at off
        p.push_back(LW(1, 5, int32_t(off)));
        LI(p, 2, out);
        p.push_back(SW(2, 1, 0));
        out += 4;
    };
    auto cmd = [&](uint32_t targ_lo, uint32_t targ_hi, uint32_t ret_lo, uint32_t ret_hi, uint32_t ctrl, uint32_t len,
                   uint32_t at_data) {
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
    };
    LI(p, 5, N);
    store_reg(0x44);   // NODE_ID
    store_reg(0x148);  // NOC_ID_LOGICAL
    store_reg(0x100);  // NIU_CFG_0
    store_reg(0x108);  // ROUTER_CFG_1
    for (uint32_t i = 0; i < 6; i++) store_reg(0x118 + 4 * i);  // X translate tables
    for (uint32_t i = 0; i < 6; i++) store_reg(0x130 + 4 * i);  // Y translate tables
    // read 256 B of our own L1 (0x90000 -> 0x91000), non-posted write 128 B to the next tile, posted write 64 B
    cmd(0x90000, me_virtual, 0x91000, me_virtual, 0x10, 256, 0);
    uint32_t next = me_virtual + 1;  // virtual x + 1, same row
    cmd(0x90000, me_virtual, 0x92000, next, 0x12, 128, 0);
    cmd(0x90040, me_virtual, 0x92100, next, 0x02, 64, 0);
    // atomics: +5 to the next tile's 0x93000 (old value back to ours at 0x93100), then a posted +7
    cmd(0x93000, next, 0x93100, me_virtual, 0x11, 0x107C, 5);
    cmd(0x93000, next, 0x93100, me_virtual, 0x01, 0x107C, 7);
    // a multicast write of 32 B into a 3 x 2 rectangle of virtual coordinates starting at the next tile
    uint32_t x0 = next & 63, y0 = next >> 6;
    uint32_t start = x0 | (y0 << 6), end = (x0 + 2) | ((y0 + 1) << 6);
    cmd(0x90080, me_virtual, 0x94000, end | (start << 12), 0x32, 32, 0);
    for (uint32_t off : {0x200u, 0x204u, 0x208u, 0x21Cu, 0x228u, 0x22Cu}) store_reg(off);  // the counters
    pr.end_pc = uint32_t(p.size() * 4);
    p.push_back(JAL(0, 0));
    pr.steps = p.size() + 16;
    return pr;
}

uint32_t phys_coord(const orrery::ChipSpec& s, uint32_t tile) {
    uint32_t n = uint32_t(s.tensix_columns.size());
    return s.tensix_columns[tile % n] | (s.tensix_rows[tile / n] << 6);
}

// ttsim's harvest for one chip is P150's (logical columns 6 and 7); orrery gets the same mask.
constexpr uint32_t kHarvest = 0xC0;

// Runs BRISC of `tile` in orrery until it reaches end_pc; returns instructions executed.
uint64_t run_orrery(orrery::Chip& chip, uint32_t tile, const Prog& pr) {
    orrery::Tile& t = *chip.tiles[tile];
    t.l1.write(0, pr.code.data(), uint32_t(pr.code.size() * 4));
    uint32_t rst = 0x47800 & ~0x800u;
    ORRERY_CHECK(t.mmio_wr32(0xFF, 0xFFB121B0u, rst) == orrery::Acc::Done, "reset");
    orrery::Hart& h = t.hart[0];
    uint64_t n = 0;
    while (h.pc != pr.end_pc && n < pr.steps * 2) {
        orrery::Step s = orrery::rv32_step(h);
        ORRERY_CHECK(s == orrery::Step::Ok, "unexpected stall at pc 0x%x", h.pc);
        n++;
    }
    ORRERY_CHECK(h.pc == pr.end_pc, "orrery did not reach the end (pc 0x%x)", h.pc);
    return n;
}

void run_ttsim(uint32_t coord, const Prog& pr) {
    tile_wr_bytes(coord, 0, pr.code.data(), uint32_t(pr.code.size() * 4));
    uint32_t rst = 0x47800 & ~0x800u;
    tile_wr_bytes(coord, 0xFFB121B0u, &rst, 4);
    uint64_t clocks = pr.steps * 2 + 1000;
    while (clocks) {
        uint32_t c = uint32_t(std::min<uint64_t>(clocks, 100000));
        libttsim_clock(c);
        clocks -= c;
    }
}

int compare_l1(orrery::Chip& chip, uint32_t tile, uint32_t coord, uint32_t addr, uint32_t n, const char* what) {
    std::vector<uint8_t> a(n), b(n);
    chip.tiles[tile]->l1.read(addr, a.data(), n);
    tile_rd_bytes(coord, addr, b.data(), n);
    int bad = 0;
    for (uint32_t i = 0; i < n; i += 4) {
        uint32_t va, vb;
        memcpy(&va, &a[i], 4);
        memcpy(&vb, &b[i], 4);
        if (va != vb && bad++ < 8)
            printf("  %s mismatch tile %u at 0x%x: orrery 0x%08x ttsim 0x%08x\n", what, tile, addr + i, va, vb);
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t seed = argc > 1 ? uint32_t(atoi(argv[1])) : 1;
    uint32_t blocks = std::min(argc > 2 ? uint32_t(atoi(argv[2])) : 300u, kMaxBlocks);
    libttsim_init();
    printf("ttsim harvested physical columns 0x%x\n", tensix_harvested_column_mask());
    orrery::ChipSpec spec = orrery::chip_spec_default();
    int fails = 0;

    // 1. rv32, on tile 0 (BRISC)
    {
        orrery::Chip chip(spec, kHarvest);
        std::mt19937 g(seed);
        std::vector<uint32_t> table(blocks * 64, 0);
        Prog pr = rv32_prog(g, blocks, 40, &table);
        std::vector<uint32_t> scratch(kScratchSize / 4);
        for (auto& w : scratch) w = rnd_value(g);
        uint32_t coord = phys_coord(spec, 0);
        tile_wr_bytes(coord, kTable, table.data(), uint32_t(table.size() * 4));
        tile_wr_bytes(coord, kScratch, scratch.data(), kScratchSize);
        chip.tiles[0]->l1.write(kTable, table.data(), uint32_t(table.size() * 4));
        chip.tiles[0]->l1.write(kScratch, scratch.data(), kScratchSize);
        auto t0 = std::chrono::steady_clock::now();
        uint64_t n = run_orrery(chip, 0, pr);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        run_ttsim(coord, pr);
        int bad = compare_l1(chip, 0, coord, kResult, blocks * 64 * 4, "rv32 registers");
        bad += compare_l1(chip, 0, coord, kScratch, kScratchSize, "rv32 scratch");
        printf("rv32: %u blocks, %zu instructions in the program, %llu executed by orrery in %.3f ms (%.0f M/s): %s\n",
               blocks, pr.code.size(), (unsigned long long)n, sec * 1e3, n / sec / 1e6, bad ? "MISMATCH" : "same");
        fails += bad != 0;
    }

    // 2. NoC, from tile 15 (virtual (2,3)) on NoC0
    {
        orrery::Chip chip(spec, kHarvest);
        uint32_t tile = 15, coord = phys_coord(spec, tile);
        // the virtual coordinate of a tile whose column is not harvested equals its physical one on this chip
        // (harvested columns are moved to the end of the translated range, and these are before them)
        Prog pr = noc_prog(coord);
        std::mt19937 g(seed + 1);
        std::vector<uint32_t> src(256);
        for (auto& w : src) w = g();
        uint32_t base = 0x90000;
        tile_wr_bytes(coord, base, src.data(), 1024);
        chip.tiles[tile]->l1.write(base, src.data(), 1024);
        uint32_t ctr = 1000;
        for (uint32_t t : {16u}) {
            tile_wr_bytes(phys_coord(spec, t), 0x93000, &ctr, 4);
            chip.tiles[t]->l1.wr32(0x93000, ctr);
        }
        run_orrery(chip, tile, pr);
        run_ttsim(coord, pr);
        int bad = compare_l1(chip, tile, coord, kResult, 0x100, "noc stored words");
        bad += compare_l1(chip, tile, coord, 0x91000, 256, "noc read");
        bad += compare_l1(chip, tile, coord, 0x93100, 4, "noc atomic old value");
        for (uint32_t t : {16u, 17u, 18u, 30u, 31u, 32u, 14u, 2u}) {
            uint32_t c = phys_coord(spec, t);
            bad += compare_l1(chip, t, c, 0x92000, 256, "noc writes");
            bad += compare_l1(chip, t, c, 0x93000, 4, "noc atomic target");
            bad += compare_l1(chip, t, c, 0x94000, 64, "noc multicast");
        }
        printf("noc: %s\n", bad ? "MISMATCH" : "same");
        fails += bad != 0;
    }
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
