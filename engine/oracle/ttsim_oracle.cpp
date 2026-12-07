// SPDX-License-Identifier: Apache-2.0
// The oracle: unmodified ttsim (https://github.com/tenstorrent/ttsim, Apache-2.0), linked from its own
// release_bh objects, with a thin C interface for orrery/oracle.py. ttsim's source is not changed; its
// libttsim.cpp is compiled with its calls to rv32_step renamed to oracle_rv32_step (Makefile), which counts the
// instruction each call executes at its pc and calls ttsim's rv32_step. orrery's histograms are compared with
// these counts. Between clocks this reads ttsim's state (NoC counters, memories).
//
// Built with ttsim's headers (sim.h) by `make oracle TTSIM=<ttsim src>`; one ttsim per process (its state
// is global).
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "sim.h"

void tile_wr_bytes(uint32_t coord, uint64_t addr, const void* p, uint32_t size);
void tile_rd_bytes(uint32_t coord, uint64_t addr, void* p, uint32_t size);
uint32_t tensix_harvested_column_mask();
extern "C" void libttsim_init();
extern "C" void libttsim_clock(uint32_t n_clocks);

namespace {
struct Watch {
    uint32_t tile;  // ttsim tile index
    uint32_t coord;
};
std::vector<Watch> g_watch;
std::vector<int> g_watch_of_tile;  // ttsim T tile index -> watch index, or -1
std::vector<std::unordered_map<uint32_t, uint64_t>> g_counts;  // per watched tile * 5 + rv
}  // namespace

// ttsim's libttsim.cpp calls this in place of tensix_decode_and_execute: the Tensix instructions executed, by opcode
// (for the speed comparison: how far a stopped run got).
namespace {
uint64_t g_tt_ops[256] = {};
}
bool oracle_tensix_decode_and_execute(TensixState* t, uint32_t pipe, uint32_t inst) {
    bool done = tensix_decode_and_execute(t, pipe, inst);
    if (done) g_tt_ops[inst >> 24]++;
    return done;
}

// ttsim's libttsim.cpp calls this in place of rv32_step. One rv32_step executes one instruction, or none (a
// stall leaves the pc where it was); an instruction that jumps to itself (j .) also leaves it there.
void oracle_rv32_step(Rv32HartState* h) {
    const uint32_t before = h->pc;
    rv32_step(h);
    if (h->tile_type != 'T' || h->tile_id >= g_watch_of_tile.size()) return;
    const int w = g_watch_of_tile[h->tile_id];
    if (w < 0) return;
    if (h->pc != before) {
        g_counts[size_t(w) * 5 + h->riscv_id][before]++;
    } else if (before + 4 <= h->sram_size) {
        uint32_t inst;
        memcpy(&inst, &h->p_sram[before], 4);
        if (inst == 0x0000006Fu) g_counts[size_t(w) * 5 + h->riscv_id][before]++;
    }
}

extern "C" {

void to_init() { libttsim_init(); }

uint32_t to_harvested_columns() { return tensix_harvested_column_mask(); }

void to_wr(uint32_t coord, uint64_t addr, const void* p, uint32_t n) { tile_wr_bytes(coord, addr, p, n); }
void to_rd(uint32_t coord, uint64_t addr, void* p, uint32_t n) { tile_rd_bytes(coord, addr, p, n); }
void to_clock(uint32_t n) { libttsim_clock(n); }

// The ttsim tile index of a physical coordinate (rows 2..11, columns 1..7, 10..16), or -1.
int to_tile_index(uint32_t coord) {
    uint32_t x = coord & 63, y = coord >> 6;
    if (y < 2 || y > 11) return -1;
    int tx = (x >= 1 && x <= 7) ? int(x - 1) : (x >= 10 && x <= 16) ? int(x - 3) : -1;
    return tx < 0 ? -1 : tx + int(y - 2) * 14;
}

void to_watch(const uint32_t* coords, uint32_t n) {
    g_watch.clear();
    g_watch_of_tile.assign(NUM_T_TILES, -1);
    for (uint32_t i = 0; i < n; i++) {
        g_watch.push_back({uint32_t(to_tile_index(coords[i])), coords[i]});
        g_watch_of_tile.at(g_watch.back().tile) = int(i);
    }
    g_counts.assign(n * 5, {});
}

// Steps up to max_clocks one clock at a time (the instructions are counted in oracle_rv32_step). Stops early once
// every watched tile's L1 word at done_addr matches (word & mask) == value. Returns the clocks run.
uint64_t to_run_counted(uint64_t max_clocks, uint32_t done_addr, uint32_t mask, uint32_t value) {
    const size_t n = g_watch.size();
    for (uint64_t c = 0; c < max_clocks; c++) {
        libttsim_clock(1);
        if (done_addr == 0) continue;
        bool all_done = true;
        for (size_t w = 0; w < n && all_done; w++) {
            uint32_t v;
            memcpy(&v, &g_t_tiles[g_watch[w].tile].sram[done_addr], 4);
            all_done = (v & mask) == value;
        }
        if (all_done) return c + 1;
    }
    return max_clocks;
}

uint32_t to_pc_counts(uint32_t watch_index, uint32_t rv, uint32_t* pcs, uint64_t* counts, uint32_t cap) {
    const auto& m = g_counts.at(watch_index * 5 + rv);
    uint32_t i = 0;
    for (auto [p, c] : m) {
        if (i < cap) {
            pcs[i] = p;
            counts[i] = c;
        }
        i++;
    }
    return i;
}

// NoC counters of a tile: 2 NoCs x {atomic_resp, wr_ack, rd_resp, posted_atomic, nonposted_wr, posted_wr}.
void to_noc_counters(uint32_t coord, uint32_t* out12) {
    const TensixTile& t = g_t_tiles[to_tile_index(coord)];
    for (int nn = 0; nn < 2; nn++) {
        out12[6 * nn + 0] = t.niu_mst_atomic_resp_received[nn];
        out12[6 * nn + 1] = t.niu_mst_wr_ack_received[nn];
        out12[6 * nn + 2] = t.niu_mst_rd_resp_received[nn];
        out12[6 * nn + 3] = t.niu_mst_posted_atomic_sent[nn];
        out12[6 * nn + 4] = t.niu_mst_nonposted_wr_req_sent[nn];
        out12[6 * nn + 5] = t.niu_mst_posted_wr_req_sent[nn];
    }
}

// The Tensix instructions executed so far, by opcode (all tiles).
void to_tt_op_counts(uint64_t* out256) { memcpy(out256, g_tt_ops, sizeof(g_tt_ops)); }

// A core's pc (for debugging the oracle run).
uint32_t to_pc(uint32_t coord, uint32_t rv) { return g_t_tiles[to_tile_index(coord)].rv32[rv].pc; }

// A core's integer registers (for debugging the oracle run).
void to_regs(uint32_t coord, uint32_t rv, uint32_t* out32) {
    memcpy(out32, g_t_tiles[to_tile_index(coord)].rv32[rv].x_regs, 32 * 4);
}

// A core's local data memory (BH: zeroed out of reset).
void to_local_mem(uint32_t coord, uint32_t rv, void* out, uint32_t n) {
    const TensixTile& t = g_t_tiles[to_tile_index(coord)];
    memcpy(out, t.rv32_local_ram[rv], n);
}

}  // extern "C"
