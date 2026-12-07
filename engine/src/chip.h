// SPDX-License-Identifier: Apache-2.0
// orrery: one chip: its Tensix tiles (each with five RV32 cores, L1, MMIO), DRAM and the NoC.
//
// The MMIO semantics (debug registers, soft reset, NoC command buffers and counters, coordinate
// translation, overlay streams, Tensix MOP config, GPRs, PC buffer, mailboxes) are ported from
// ttsim src/tile.cpp (see NOTICE). Everything is per object: no global state, so chips and ops can
// be simulated on separate threads.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "rv32.h"
#include "tensix.h"

namespace orrery {

struct HartSpec {
    uint32_t local_mem, reset_pc, soft_reset_bit;
};

// An Ethernet tile's core: its hart slot (0: ERISC0, as BRISC; 4: ERISC1, as NCRISC), local memory, its bit in
// SOFT_RESET_0, and the register that holds its reset pc
struct EthHartSpec {
    uint32_t slot, local_mem, soft_reset_bit, reset_pc_reg;
};

// The hardware as data (data/<chip>/chip.json); nothing below hard-codes a chip.
struct ChipSpec {
    std::string name;
    uint32_t grid_x = 0, grid_y = 0;
    std::vector<uint32_t> tensix_columns, tensix_rows, harvesting_order, gddr_rows, dram_columns;
    std::vector<std::vector<uint32_t>> dram_channel_rows;
    uint32_t eth_row = 0, eth_live_mask = 0;
    std::vector<uint32_t> pcie, arc;
    uint32_t nontensix_col_mask = 0, nontensix_row_mask = 0;
    uint32_t l1_bytes = 0;
    // a DRAM channel: the bytes its NoC endpoints answer (dram_channel_bytes: a read past what was written gives zeros,
    // as the device gives what the memory holds) and the bytes the runtime allocates in (dram_bank_bytes, tt-metal's
    // dram_bank_size); an access past dram_bank_bytes is counted (Chip::dram_beyond: a kernel reading or writing where
    // nothing was allocated, e.g. through a garbage page id)
    uint64_t dram_channel_bytes = 0xFF000000ull, dram_bank_bytes = 0xFF000000ull;
    // a Tensix multicast in flight on a NoC while at least this many Tensix cores have DRAM reads on their way on the
    // same NoC is a pattern the chip is known to jam on (0: none known; Blackhole: data/bh/chip.json
    // noc_mc_dram_read_jam_readers; the diagnostic Chip::note_diag 7 counts it, nothing in the timing reads it)
    uint32_t noc_mc_dram_read_jam_readers = 0;
    // the end of a Tensix core's L1 region the firmware keeps (tt-metal's MEM_MAP_READ_ONLY_END; 0: not known): the
    // watcher stops a kernel's NoC read landing in its own L1 below it and a NoC write into a Tensix L1 below it (the
    // diagnostic Chip::note_diag 10 counts them, nothing in the timing reads it)
    uint32_t l1_read_only_end = 0;
    uint32_t cfg0_reset = 0;  // the cores' CSR 0x7C0 at power-on
    std::vector<HartSpec> harts;
    uint32_t nocs = 2, cmd_bufs = 4, cmd_buf_stride = 0x800, max_packet = 0, transaction_ids = 16, overlay_streams = 64;
    // translated coordinates set up at boot
    std::vector<uint32_t> virt_dram_x, virt_pcie;
    uint32_t virt_dram_y0 = 0, virt_eth_x0 = 0, virt_eth_y = 0, boot_xlate_row_mask = 0;
    // Ethernet tiles (row eth_row): channel c at physical x eth_channels_x[c]
    std::vector<uint32_t> eth_channels_x;
    uint32_t eth_l1_bytes = 0;
    std::vector<EthHartSpec> eth_harts;
    uint32_t eth_txq_base = 0, eth_txq_stride = 0, eth_txqs = 0;
    // A DRAM tile's RISC-V core (DRISC, data/<chip>/chip.json "dram_risc"; 0 L1: none): its L1 (at NoC address
    // drisc_l1_noc_offset + a, or untagged a through an NIU in stream mode: NIU_CFG_0 bit drisc_niu_axi_bit clear), local
    // memory, and the GDDR DMA engine's registers
    uint32_t drisc_l1_bytes = 0, drisc_local_mem = 0, drisc_niu_axi_bit = 15;
    uint64_t drisc_l1_noc_offset = 0;
    uint32_t drisc_dma_stream_base = 0, drisc_dma_stream_stride = 0, drisc_dma_streams = 0, drisc_dma_ctrl_base = 0;
};
ChipSpec chip_spec_default();

// Read tracking (off unless Chip::enable_tracking): which bytes the host wrote and the simulation has not overwritten
// since, and which of those the simulation read, by host epoch (a host write after a run opens the next epoch). A run's
// outcome is a function of the host's inputs only through these reads (the rest of its inputs is the sequence of host
// calls and where each wrote), so two runs whose host writes agree on the bytes read give the same outcome
// (orrery/reuse.py).
struct ReadTrackCtl {
    uint32_t epoch = 0;
    bool in_run = false;             // reads are tracked only while the engine runs (not the host's own reads)
    bool used = false;               // a run happened in this epoch: the next host write opens the next one
    const uint64_t* events = nullptr;  // the engine's event counter (the event a read happened in)
};

struct ReadTrack {
    static constexpr uint32_t kPage = 4096, kWords = kPage / 64, kLines = kPage / 64;
    struct Page {
        uint64_t host[kWords] = {};   // bytes holding host content
        uint64_t fresh[kWords] = {};  // host bytes not read since their host write
    };
    struct Seen {                     // one epoch's first reads in a page
        uint64_t bits[kWords] = {};
        uint32_t first[kLines];       // per 64-byte line, the event of its first read (~0u: none)
        Seen() { std::fill(std::begin(first), std::end(first), ~0u); }
    };
    ReadTrackCtl* ctl = nullptr;
    bool direct = true;
    std::vector<std::unique_ptr<Page>> dir;  // by page (direct memories)
    std::unordered_map<uint64_t, std::unique_ptr<Page>> hashed;
    std::unordered_map<uint64_t, Seen> seen;  // epoch << 40 | page
    Page* page(uint64_t pg) const {
        if (direct) return pg < dir.size() ? dir[pg].get() : nullptr;
        auto it = hashed.find(pg);
        return it == hashed.end() ? nullptr : it->second.get();
    }
    void host(uint64_t addr, uint32_t n);   // the host wrote [addr, addr + n)
    void wrote(uint64_t addr, uint32_t n);  // the simulation wrote it
    void read(uint64_t addr, uint32_t n);   // the simulation read it
    // the same for a read of up to 8 bytes (the cores' loads and fetches): returns at once unless there is a byte to log
    void read_small(uint64_t addr, uint32_t n) {
        if (!ctl->in_run) return;
        const uint64_t pg = addr / kPage;
        const Page* p = direct ? (pg < dir.size() ? dir[pg].get() : nullptr) : page(pg);
        if (!p) return;
        const uint32_t off = uint32_t(addr % kPage), b = off % 64;
        if (b + n > 64) return read(addr, n);  // (across two words: the general path)
        if (p->fresh[off / 64] & (((1ull << n) - 1) << b)) read(addr, n);
    }
    void copy_from(const ReadTrack& o);
};

// A memory page, shared by every memory whose page holds these bytes (SparseMem::dedup): copied on the first write
// by a memory that shares it (copy on write). refs: the memories holding it.
struct SparseMem;
struct MemPage {
    std::atomic<uint32_t> refs{1};
    uint32_t slab = 0;  // (the pool's slab it is in)
    alignas(64) uint8_t data[4096];
    // Pages come from a pool (chip.cpp): a page let go waits there for the next one made, so the pages' memory is the
    // most ever held at once. (With new and delete, malloc could not hand a freed page out again as a new one: a
    // 64-aligned block of this size asks it for a larger free block than the freed one, and the freed pages piled up
    // as free memory in the heap, kept in the RSS.) make: refs 1, the bytes not cleared. A page made for memory m's
    // page idx is noted as fresh (dedup_fresh looks at those only), until a dedup takes it.
    static MemPage* make(SparseMem* m = nullptr, uint64_t idx = 0);
    static void unmake(MemPage* p);
    static void forget_fresh();  // the fresh pages' notes dropped (a memory goes away or moves)
    // the pages the pool has made (its most held at once), free, and (given) the bytes given back to the OS
    static void pool_stats(uint64_t* made, uint64_t* free, uint64_t* given = nullptr);
    // The pool's slabs with every page free given back to the OS (made from again when needed): returns how many.
    // (A page is made from the lowest slab with a free one, so after a burst the high slabs empty.)
    static uint64_t trim();
};

// Sparse byte memory: 4 KiB pages made on first write; unwritten bytes read as zero. Payload never
// written (orrery drops data the kernels only move) costs nothing. Small memories (an L1) index their
// pages directly; large ones (a DRAM channel) through a hash map. A page may be shared with other memories
// (dedup: the same bytes); a write gives the memory its own copy first, and then on_remap is called (the fetch caches
// of the cores of the tile, which hold page pointers, are dropped).
struct CodeShare;
struct SparseMem {
    static constexpr uint32_t kPage = 4096;
    static constexpr uint64_t kDirectLimit = 256ull << 20;
    explicit SparseMem(uint64_t size = 0) : size(size) {
        if (size <= kDirectLimit) dir.resize((size + kPage - 1) / kPage, nullptr);
    }
    ~SparseMem() {
        clear();
        MemPage::forget_fresh();
    }
    SparseMem(const SparseMem&) = delete;
    SparseMem& operator=(const SparseMem&) = delete;
    SparseMem(SparseMem&& o) noexcept
        : size(o.size), dir(std::move(o.dir)), pages(std::move(o.pages)), on_remap(o.on_remap), remap_arg(o.remap_arg),
          track(std::move(o.track)) {
        o.dir.clear();
        o.pages.clear();
        MemPage::forget_fresh();
    }
    SparseMem& operator=(SparseMem&& o) noexcept {
        if (this != &o) {
            clear();
            size = o.size, dir = std::move(o.dir), pages = std::move(o.pages), on_remap = o.on_remap;
            remap_arg = o.remap_arg, track = std::move(o.track);
            o.dir.clear();
            o.pages.clear();
            MemPage::forget_fresh();
        }
        return *this;
    }
    uint64_t size;
    std::vector<MemPage*> dir;  // direct pages (small memories)
    std::unordered_map<uint64_t, MemPage*> pages;  // hashed pages (large memories)
    void (*on_remap)(void*, uint64_t) = nullptr;  // a page pointer changed (a copy on write, dedup): that page, ~0 any
    void* remap_arg = nullptr;
    const uint8_t* page_ro(uint64_t page) const {
        if (!dir.empty()) {
            const MemPage* p = dir[page];
            return p ? p->data : nullptr;
        }
        auto it = pages.find(page);
        return it == pages.end() ? nullptr : it->second->data;
    }
    uint8_t* page_rw(uint64_t page);
    bool page_shared(uint64_t page) const {  // (held, by other memories too)
        const MemPage* p = !dir.empty() ? dir[page] : nullptr;
        if (dir.empty()) {
            auto it = pages.find(page);
            p = it == pages.end() ? nullptr : it->second;
        }
        return p && p->refs.load(std::memory_order_relaxed) != 1;
    }
    void read(uint64_t addr, void* dst, uint32_t n) const;
    // read() that leaves dst alone and returns true when no page of [addr, addr + n) is held (every byte reads 0; the
    // read tracked as read() does): a NoC read's source never written (speed only, Sim::noc_read_copy)
    bool read_or_unheld(uint64_t addr, void* dst, uint32_t n) const;
    // (zeros into a page not held: nothing to hold). A small write into a page held (not shared), without read
    // tracking, here (the cores' stores: inlined into them); the rest in write_slow.
    void write(uint64_t addr, const void* src, uint32_t n) {
        const uint32_t off = uint32_t(addr % kPage);
        if (n <= 8 && off + n <= kPage && addr + n <= size && !track && !dir.empty()) {
            MemPage* p = dir[addr / kPage];
            if (p && p->refs.load(std::memory_order_relaxed) == 1) {
                memcpy(p->data + off, src, n);
                return;
            }
        }
        write_slow(addr, src, n);
    }
    // A core's load / store of 1, 2 or 4 bytes inside one page: what read / write do, with the size a constant (a
    // variable-length memcpy is a call into the C library: 1.2 % of the step)
    uint32_t rd_core(uint64_t addr, uint32_t n) const {
        if (addr % kPage + n > kPage || addr + n > size) [[unlikely]] {
            uint32_t v = 0;
            read(addr, &v, n);
            return v;
        }
        if (track) [[unlikely]]
            track->read_small(addr, n);
        const uint8_t* p = page_ro(addr / kPage);
        if (!p) return 0;
        p += addr % kPage;
        if (n == 4) {
            uint32_t v;
            memcpy(&v, p, 4);
            return v;
        }
        if (n == 2) {
            uint16_t v;
            memcpy(&v, p, 2);
            return v;
        }
        return *p;
    }
    void wr_core(uint64_t addr, uint32_t v, uint32_t n) {
        const uint32_t off = uint32_t(addr % kPage);
        if (off + n <= kPage && addr + n <= size && !track && !dir.empty()) {
            MemPage* p = dir[addr / kPage];
            if (p && p->refs.load(std::memory_order_relaxed) == 1) {
                if (n == 4) memcpy(p->data + off, &v, 4);
                else if (n == 2) memcpy(p->data + off, &v, 2);
                else p->data[off] = uint8_t(v);
                return;
            }
        }
        write_slow(addr, &v, n);
    }
    void write_slow(uint64_t addr, const void* src, uint32_t n);
    void write_zeros(uint64_t addr, uint32_t n);  // write() of n zero bytes (a page not held stays so)
    void drop_pages(const uint64_t* idx, uint32_t k);  // these pages (held) let go: they hold only zeros
    bool is_zero(uint64_t addr, uint32_t n) const;            // every byte of [addr, addr + n) reads 0 (a read)
    std::unique_ptr<ReadTrack> track;  // read tracking (null: off)
    // A core's code page idx (Tile::code_page), not shared: shared with a page of the same bytes in cs, or put in cs
    // (see CodeShare). code_miss: per page, the times in a row it went into cs with no page to share (kCodeMiss
    // stops it: a page written again and again, each write a copy once it is in cs)
    void share_code(uint64_t idx, CodeShare& cs);
    std::vector<uint8_t> code_miss;
    static constexpr uint8_t kCodeMiss = 4;
    uint32_t rd32(uint64_t addr) const {  // aligned
        if (addr + 4 > size) read(addr, nullptr, 4);  // fails with the message
        if (track) [[unlikely]]
            track->read_small(addr, 4);
        const uint8_t* p = page_ro(addr / kPage);
        uint32_t v = 0;
        if (p) memcpy(&v, p + addr % kPage, 4);
        return v;
    }
    void wr32(uint64_t addr, uint32_t v) { write(addr, &v, 4); }
    void host_write(uint64_t addr, const void* src, uint32_t n);  // a write by the host (tracked as its content)
    size_t bytes_held() const;
    void copy_from(const SparseMem& o);  // a copy (its pages shared, each copied on its first write)
    void enable_tracking(ReadTrackCtl* ctl);
    void clear();  // every page let go
    // Every page slot (a page index and its slot), for dedup: f(index, MemPage*&).
    template <class F> void each_slot(F f) {
        if (!dir.empty()) {
            for (size_t i = 0; i < dir.size(); i++)
                if (dir[i]) f(uint64_t(i), dir[i]);
        } else {
            for (auto& [k, p] : pages) f(k, p);
        }
    }
    void remapped(uint64_t page = ~0ull) {
        if (on_remap) on_remap(remap_arg, page);
    }
    MemPage** slot_ptr(uint64_t idx) {  // page idx's slot (nullptr: none: past the end, or not held in a hashed memory)
        if (!dir.empty()) return idx < dir.size() ? &dir[idx] : nullptr;
        auto it = pages.find(idx);
        return it == pages.end() ? nullptr : &it->second;
    }
    void drop_slot(uint64_t idx) {  // (a held page let go: dedup's pages of only zeros)
        if (!dir.empty()) {
            release(dir[idx]);
            dir[idx] = nullptr;
        } else {
            auto it = pages.find(idx);
            release(it->second);
            pages.erase(it);
        }
    }
    static void release(MemPage* p) {
        if (p && p->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) MemPage::unmake(p);
    }
};
// The code pages the cores of a chip fetch from, shared while the chip runs (speed only; SparseMem::share_code from
// Tile::code_page): a launch writes the kernels' code into every core's L1, each core its own copy of the same bytes
// (4 chips x 100 enqueues of a captured decode step: the code pages at 0xb000 .. 0x15000 had 9..46 contents over
// 1,360..2,186 copies), so the cores' instruction fetches read as many copies of the code as cores, a cache line each
// (32 chips: the fetch's word read the hottest line, 3.8 %). A core's code page not shared is looked up here by its
// bytes' hash: a page with the same bytes (compared byte by byte) takes its place, as dedup does between runs (copy
// on write: the values are the same; the tile's cores' fetch caches are dropped, SparseMem::remapped); else the page
// goes into the table (a reference held here: shared from then on, so a later write into it copies it first). At
// most kCap pages, the oldest let go first. One chip's memories only, and only where one thread runs the chip at a
// time (off with tile groups, Sim::run_par; ORRERY_CODE_SHARE=0: off).
struct CodeShare {
    static constexpr size_t kCap = 512;
    bool on = true;
    std::unordered_map<uint64_t, MemPage*> tab;  // a page's bytes' hash -> a page with those bytes
    std::vector<uint64_t> ring;                  // the hashes in the order they came in (kCap: the oldest goes)
    size_t next = 0;
    CodeShare();
    ~CodeShare();
    CodeShare(const CodeShare&) = delete;
    CodeShare& operator=(const CodeShare&) = delete;
};
// Shares the pages with the same bytes among the given memories (and drops the pages of only zeros: they read as
// zeros not held). Values do not change. Returns the pages let go. Call between runs (no core is running).
uint64_t dedup_pages(const std::vector<SparseMem*>& mems);
// The same for the pages made since the last dedup only (MemPage::make's fresh notes), against an index of the pages
// a dedup has seen (kept from one dedup to the next, a hint checked byte by byte: a page let go or written since is
// skipped). Values do not change. A page written in place since it was indexed is not looked at again until the next
// dedup_pages. Returns the pages let go.
uint64_t dedup_fresh(const std::vector<SparseMem*>& mems);
static_assert(SparseMem::kPage == DecodeMemo::kPage, "Tile::code_page hands out SparseMem pages");

struct NocRegs {
    uint32_t targ_lo[4] = {}, targ_mid[4] = {}, targ_hi[4] = {}, ret_lo[4] = {}, ret_mid[4] = {}, ret_hi[4] = {};
    uint32_t packet_tag[4] = {}, ctrl[4] = {}, at_len_be[4] = {}, at_data[4] = {};
    uint32_t niu_cfg_0 = 0, router_cfg[4] = {}, xlate_x[6] = {}, xlate_y[6] = {}, id_logical = 0;
    uint32_t xlate_col_mask = 0, xlate_row_mask = 0;
    uint32_t atomic_resp_received = 0, wr_ack_received = 0, rd_resp_received = 0;
    uint32_t posted_atomic_sent = 0, nonposted_wr_req_sent = 0, posted_wr_req_sent = 0;
    uint32_t reqs_outstanding[16] = {};
    uint32_t write_reqs_outgoing[16] = {};  // only the timing engine moves it (ttsim: always 0)
    // diagnostics only (Chip::note_diag; nothing in the timing reads them): non-posted atomics awaiting their response
    // (+1 at the issue, -1 when the response lands; reqs_outstanding is not that: a multicast takes +1 and -1 a
    // destination, as ttsim), and the last issue of a non-posted atomic / of a read or
    // non-posted write (the core, its pc, the far end) to name the kernel that leaves one on its way at its end
    uint32_t at_outstanding = 0;
    uint32_t rw_pending = 0;  // (the same for reads' responses and non-posted writes' acks, one a destination)
    struct DiagIssue {
        uint32_t pc = 0, coord = 0;
        uint8_t hart = 0xFF;
        uint64_t far = 0;
    } diag_at, diag_rw;
};

// One NoC request as issued by a command buffer (decoded and checked, ttsim's noc_cmd_ctrl).
struct NocTxn {
    enum Kind : uint8_t { Read, Write, Multicast, InlineWrite, Atomic } kind;
    uint8_t noc = 0;
    uint8_t txn_id = 0;
    bool posted = false;
    uint32_t src_tile = 0;          // issuing Tensix tile
    uint32_t far_coord = 0;         // physical coordinate of the other end (unicast)
    uint32_t mc_x0 = 0, mc_y0 = 0, mc_x1 = 0, mc_y1 = 0;  // multicast rectangle (physical)
    bool mc_include_src = false;
    bool linked = false;            // NOC_CMD_VC_LINKED: the next packet keeps this one's path (a multicast's tree)
    uint64_t local_addr = 0;        // address at the issuing tile (read: where data lands; write: source)
    uint64_t far_addr = 0;          // address at the far end
    uint32_t len = 0;
    uint32_t data = 0;              // inline data / atomic increment
    uint8_t svc = 0xFF;             // the static VC of NOC_CMD_STATIC_VC (0xFF: a dynamic VC, or not decoded)
};

class Chip;
class Sim;

struct __attribute__((visibility("hidden"))) Tile final : Bus {
    Chip* chip = nullptr;
    Sim* sim = nullptr;           // the timing engine, when one runs this chip (else effects are immediate)
    uint32_t id = 0;              // tile index: the Tensix tiles row-major over tensix_columns x tensix_rows, then the
                                  // Ethernet tiles by channel
    char kind = 'T';              // 'T' Tensix, 'E' Ethernet, 'D' a DRAM endpoint's RISC (DRISC)
    uint32_t eth_chan = 0;        // 'E': its channel
    uint32_t dram_chan = 0;       // 'D': its DRAM channel (Chip::dram index)
    // 'D': the GDDR DMA engine's streams (gddr_dma_regs.h): the registers as written (a word per 4 bytes of a stream's
    // 0x100), the reads in flight (the engine counts them down as they land), the control block's registers
    struct DmaStream {
        std::array<uint32_t, 64> regs{};
        uint32_t reads = 0;
    };
    std::vector<DmaStream> dma;
    std::unordered_map<uint32_t, uint32_t> dma_ctrl;
    uint32_t px = 0, py = 0;      // physical NoC 0 coordinate
    bool clock_off = false;       // harvested
    SparseMem l1;
    // L1 whose data a timing run did not keep (Chip::keep_payload false: a NoC write or read into a payload range,
    // a DRAM core's DMA landing): a bit a 16-byte granule, made at the first drop; any later write there clears it.
    // A core's load from a set granule reads what was there before, not the data the transfer carried: counted in
    // Chip::payload_loads (a kernel steering its control by data it moved, e.g. positions, page tables, ids, routing:
    // the run needs keep_payload). Diagnostics only: nothing reads them for the timing.
    std::vector<uint64_t> dropped;
    bool dropped_any = false;
    void mark_dropped(uint32_t addr, uint32_t n) {
        if (!n || addr >= l1.size) return;
        if (dropped.empty()) dropped.assign((l1.size / 16 + 63) / 64, 0);
        const uint32_t e = std::min<uint64_t>(uint64_t(addr) + n, l1.size) - 1;
        for (uint32_t g = addr / 16; g <= e / 16; g++) dropped[g >> 6] |= 1ull << (g & 63);
        dropped_any = true;
    }
    void clear_dropped(uint32_t addr, uint32_t n) {
        if (!n || addr >= l1.size || dropped.empty()) return;
        // (only granules the write covers whole: a partial write leaves the rest of the granule as it was)
        const uint64_t end = std::min<uint64_t>(uint64_t(addr) + n, l1.size);
        for (uint64_t g = (addr + 15) / 16; (g + 1) * 16 <= end; g++) dropped[g >> 6] &= ~(1ull << (g & 63));
    }
    bool dropped_hit(uint32_t addr, uint32_t n) const {
        for (uint32_t g = addr / 16; g <= (addr + n - 1) / 16; g++)
            if (dropped[g >> 6] >> (g & 63) & 1) return true;
        return false;
    }
    Hart hart[5];
    Hart* mmio_hart = nullptr;  // the core whose MMIO store is being handled (a NoC command's issuer: the diagnostics)
    Hart* store_hart = nullptr;  // the core whose L1 store is being handled (Sim::l1_written: the diagnostics' CB check)
    // the cores' fetch caches hold pointers into L1's pages: dropped when one moves (SparseMem::on_remap): a core's
    // when its page moved (a copy on write, a code page shared: page), all of them when any may have (~0: dedup, a
    // copy, pages let go). A core whose cached page did not move keeps a pointer to the same bytes: speed only (it
    // goes on without looking its page up again)
    void watch_remap() {
        l1.remap_arg = this;
        l1.on_remap = [](void* a, uint64_t page) {
            for (Hart& h : static_cast<Tile*>(a)->hart)
                if (page == ~0ull || h.fc.base / SparseMem::kPage == page) h.fc = FetchCache();
        };
    }
    std::unique_ptr<uint8_t[]> lmem[5];
    uint32_t active_mask = 0;     // cores out of reset

    // RISCV_DEBUG_REGS
    uint32_t soft_reset_0 = 0;
    uint32_t trisc_reset_pc[3] = {}, trisc_reset_pc_override = 0, ncrisc_reset_pc = 0, ncrisc_reset_pc_override = 0;
    uint32_t dbg_bus_ctrl = 0, risc_prefetch_ctrl = 0;

    NocRegs noc[2];
    std::vector<uint32_t> ovl_remote_src, ovl_dest_buf_start, ovl_dest_buf_size, ovl_space_available;
    uint32_t ovl_perf_config = 0;

    TensixFront tt;
    std::vector<uint32_t> tcfg;  // Tensix config registers (bank 0 as the TENSIX_CFG window shows it)
    uint32_t gpr[kTtThreads][64] = {};
    uint8_t sem[8] = {};
    // The mailboxes, [writer][reader]: a FIFO of up to Timing::mailbox_depth words (1..8; 1: ttsim's single slot; 5: the
    // device: a writer completes 5 writes to a mailbox nobody reads and waits at the 6th). A writer
    // whose FIFO is full stalls; mailbox_blocked[writer] is then the reader + 1 (0: not blocked), for the hang report
    // (orrery_mailboxes: a writer held on a full FIFO whose reader is done never goes on)
    uint32_t mailbox_data[4][4][8] = {};
    uint8_t mailbox_n[4][4] = {}, mailbox_head[4][4] = {};
    uint8_t mailbox_blocked[4] = {};
    // 'E': the cores' reset pcs (by eth_harts index) and the transmit queues' registers (a word per 4 bytes of a
    // queue's window up to 0x100; the engine keeps when each queue's command is done)
    uint32_t eth_reset_pc[2] = {};
    std::vector<std::array<uint32_t, 64>> txq;
    std::unordered_map<uint32_t, uint32_t> eth_regs;  // the controller's other registers (MAC, receive queues, ...): kept

    // Bus
    uint32_t fetch(Hart& h, uint32_t pc) override;
    Acc load(Hart& h, uint32_t addr, unsigned size, uint32_t* value, bool* mmio) override;
    Acc store(Hart& h, uint32_t addr, unsigned size, uint32_t value, bool* mmio) override;
    Acc amo(Hart& h, uint32_t addr, uint32_t funct5, uint32_t src, uint32_t* old) override;
    Acc tti(Hart& h, uint32_t word) override;
    const uint8_t* code_page(Hart& h, uint32_t pc, ReadTrack** track) override;
    void loaded(Hart& h) override;

    // MMIO, as seen from core `riscv_id` (0xFF: from the NoC)
    Acc mmio_rd32(uint32_t riscv_id, uint32_t addr, uint32_t* value);
    Acc mmio_wr32(uint32_t riscv_id, uint32_t addr, uint32_t value);

    uint32_t phys_coord() const { return px | (py << 6); }
    void copy_state_from(const Tile& o);  // everything but the chip / engine links

private:
    Acc dram_mmio_rd32(uint32_t riscv_id, uint32_t addr, uint32_t* value, bool* handled);
    Acc dram_mmio_wr32(uint32_t riscv_id, uint32_t addr, uint32_t value, bool* handled);
    Acc eth_mmio_rd32(uint32_t riscv_id, uint32_t addr, uint32_t* value, bool* handled);
    Acc eth_mmio_wr32(uint32_t riscv_id, uint32_t addr, uint32_t value, bool* handled);
    uint32_t debug_rd(uint32_t off);
    void debug_wr(uint32_t off, uint32_t v);
    uint32_t noc_rd(uint32_t n, uint32_t off);
    void noc_wr(uint32_t n, uint32_t off, uint32_t v);
    uint32_t overlay_rd(uint32_t off);
    void overlay_wr(uint32_t off, uint32_t v);
    void set_core_active(uint32_t rv, bool on);
};

// A step of the functional NoC delivery; the timing model replaces when it happens, not what.
// (a tile group's worker in a parallel phase: its Sim::Hot::cnow, the wall clock its cores read; nullptr otherwise)
#if ORRERY_PAR
extern thread_local uint64_t* tl_cnow;
#endif

class Chip {
public:
    Chip(const ChipSpec& spec, uint32_t harvest_mask);  // harvest_mask: bit i = tensix_columns[i] fused off
    const ChipSpec spec;
    const uint32_t harvest_mask;
    std::vector<std::unique_ptr<Tile>> tiles;  // the Tensix tiles (n_tensix), then the Ethernet tiles by channel
    uint32_t n_tensix = 0;
    Tile* eth_tile(uint32_t chan) { return chan < spec.eth_channels_x.size() ? tiles[n_tensix + chan].get() : nullptr; }
    // DRAM tiles with a RISC (DRISC): one at every DRAM NoC endpoint, appended after the Ethernet tiles; made only
    // when asked (before a timing engine attaches: its per-tile state is sized then), so a run without them keeps
    // every tile index. Returns how many were made (0 if the chip has no DRISC or they exist).
    uint32_t add_dram_risc();
    uint32_t n_drisc = 0;
    // The DRISC whose L1 a NoC access to (coordinate, address) lands in: a tagged address (>= drisc_l1_noc_offset; the
    // L1 offset written to *off), or an untagged one through an NIU in stream mode (that NoC's). nullptr: DRAM.
    Tile* drisc_l1(uint32_t phys_coord, uint64_t addr, uint64_t* off) {
        if (!n_drisc || phys_coord >= coord_tile_.size() || coord_tile_[phys_coord] < 0) return nullptr;
        Tile* t = tiles[uint32_t(coord_tile_[phys_coord])].get();
        if (t->kind != 'D') return nullptr;
        if (addr >= spec.drisc_l1_noc_offset) {
            *off = addr - spec.drisc_l1_noc_offset;
            return t;
        }
        return nullptr;
    }
    // A NoC request's far address as the far end's NIU on NoC `noc` takes it: an untagged address to a DRISC endpoint
    // whose NIU is in stream mode is tagged (it terminates in the DRISC's L1)
    uint64_t niu_far_addr(uint32_t noc, uint32_t phys_coord, uint64_t addr) const {
        if (!n_drisc || addr >= spec.drisc_l1_noc_offset || phys_coord >= coord_tile_.size() || coord_tile_[phys_coord] < 0)
            return addr;
        const Tile* t = tiles[uint32_t(coord_tile_[phys_coord])].get();
        if (t->kind != 'D' || ((t->noc[noc].niu_cfg_0 >> spec.drisc_niu_axi_bit) & 1)) return addr;
        return addr + spec.drisc_l1_noc_offset;
    }
    std::vector<SparseMem> dram;
    uint64_t now = 0;  // the wall clock the cores read (the scheduler advances it)
    // now as the running step's thread sees it: a tile group's worker in a parallel phase has its own (tl_cnow,
    // Sim::Hot::cnow); otherwise now
#if ORRERY_PAR
    uint64_t cnow() const { return tl_cnow ? *tl_cnow : now; }
#else
    uint64_t cnow() const { return now; }
#endif
    bool keep_payload = true;  // false: drop data writes into payload ranges (timing runs)
    // diagnostics (no effect on the timing): core loads of dropped payload (Tile::dropped) and DRAM accesses past
    // spec.dram_bank_bytes, each with its count and the first one seen
    struct DiagFirst {
        uint32_t tile = 0, hart = 0, pc = 0, chan = 0;
        uint64_t addr = 0, t = 0;
    };
    std::atomic<uint64_t> payload_loads{0}, dram_beyond{0};
    std::atomic<bool> payload_first_set{false}, dram_first_set{false};
    DiagFirst payload_first, dram_first;
    void note_dram_beyond(uint32_t chan, uint64_t addr, uint32_t n) {
        if (addr + n <= spec.dram_bank_bytes) return;
        dram_beyond++;
        if (!dram_first_set.exchange(true)) dram_first = {0, 0, 0, chan, addr, cnow()};
    }
    // more diagnostics of the same form (orrery_diag which 2..): 2 = NoC reads / writes / multicasts of 0 bytes (the
    // device runs them as header-only packets, the barriers count them: a size taken from the wrong place, e.g. the
    // page size of a CB the core does not have); 3 = a core writing DONE (its kernels returned) while NoC responses
    // of its transactions are still on their way (non-posted atomics; reads and non-posted writes); 4 = the same at
    // the core's next go: such a response lands after the next kernels' firmware copied the NIU's counters into its
    // own (noc_local_state_init), so their barriers count one off (pass early or never). 3 and 4: chan = the NoCs
    // (bit n) | reads and non-posted writes outstanding << 8 (12 bits) | atomics outstanding << 20; hart / pc / addr
    // the last issue of an outstanding kind (an atomic's first), coord in chan's low bits not kept
    // 5 = a kernel's write into L1 inside its program's static CB region but in no CB, or running past a CB's end
    // (Sim::diag_cb_write); 6 = two senders' linked multicast chains on one NoC in flight together whose routers meet
    // (Sim::diag_mc); 7 = a Tensix multicast being sent on a NoC while Tensix DRAM reads of enough cores go on the same
    // NoC, on a chip whose spec says it jams so (ChipSpec::noc_mc_dram_read_jam_readers; Sim::diag_mcdr_*); 8 = an L1
    // word outside a Tensix core's static CB region (a global semaphore's place) that NoC atomics raise, whose value at
    // the core's DONEs grows over three programs in a row that raised it (a count never set back between calls, or
    // one whose growth went past the largest value it was set back from; Sim::diag_psem_*); 9 = such a growth that
    // stayed within the largest value the word was set back from (a count set back at its wait target, the next
    // call's increments in early: not an alarm, kept apart from 8); 10 = a Tensix core's NoC read landing in its own L1
    // below ChipSpec::l1_read_only_end, or a NoC write / multicast into a Tensix core's L1 below it (the watcher's
    // "Local L1 overwrites mailboxes": an address taken from the wrong place, e.g. a CB the program does not have;
    // chan = 1 the read's landing / 2 a write's target | NoC << 8 | the bytes << 12 (20 bits), addr = the L1 address |
    // the other end's coordinate << 32)
    static constexpr uint32_t kDiagMore = 9;
    std::atomic<uint64_t> diag_more[kDiagMore]{};
    std::atomic<bool> diag_more_set[kDiagMore]{};
    DiagFirst diag_more_first[kDiagMore];
    void note_diag(uint32_t which, const DiagFirst& f) {
        diag_more[which - 2]++;
        if (!diag_more_set[which - 2].exchange(true)) diag_more_first[which - 2] = f;
        if (diag_log()) [[unlikely]] log_diag(which, f);
    }
    // ORRERY_DIAG_LOG=<path>: every one of the diagnostics 2.. as a line "<diag_id> <which> <tile> <hart> <pc> <chan>
    // <addr> <t>" (hex for pc / chan / addr; at most ORRERY_DIAG_LOG_MAX lines, default 1,000,000, for the whole
    // process), to tell them apart by program (capture.run_diag). diag_id: this chip's number in the order the
    // process made chips (orrery_diag_id)
    uint32_t diag_id = 0;
    static FILE* diag_log();
    void log_diag(uint32_t which, const DiagFirst& f) const;
    // the cores' decode memo (rv32.h; ORRERY_DECODE_MEMO=0: none, every instruction decoded as fetched)
    std::unique_ptr<DecodeMemo> memo;
    ReadTrackCtl track_ctl;    // read tracking (SparseMem::track), when enabled
    bool tracking = false;
    void enable_tracking();    // every L1 and DRAM channel, from now on
    CodeShare code_share;      // (Tile::code_page)

    // A copy of the whole chip state (to boot once and run many programs from there); no engine attached.
    std::unique_ptr<Chip> clone() const;

    Tile* tile_at(uint32_t phys_coord);  // nullptr if not a Tensix tile
    // physical coordinate -> ('T', tile) / ('D', channel) / ('E'|'P'|'A', 0) / (0, 0)
    std::pair<char, uint32_t> coord_kind(uint32_t phys_coord) const;
    // coord_kind from a table of every coordinate of the 64 x 64 grid (made when the tiles are: coord_kind's own
    // answer, which scans the DRAM columns' rows first), coord_kind past it: speed only, the same answers
    [[gnu::always_inline]] std::pair<char, uint32_t> coord_kind_q(uint32_t phys_coord) const {
        return phys_coord < ck_tab_.size() ? ck_tab_[phys_coord] : coord_kind(phys_coord);
    }
    uint32_t remap(const NocRegs& r, uint32_t noc, uint32_t coord) const;
    uint32_t node_id(uint32_t noc, uint32_t phys_coord) const;

    NocTxn decode_cmd(Tile& t, uint32_t noc, uint32_t cmd_buf);  // ttsim noc_cmd_ctrl, the checks and decode
    void diag_fwreg(const Tile& t, const NocTxn& x, uint32_t noc, const Hart* h, bool mcast, uint32_t dst_c);  // (note_diag 10)
    void deliver(Tile& t, const NocTxn& x);                       // the effects, at once (functional)

    void rd_bytes(uint32_t phys_coord, uint64_t addr, void* p, uint32_t n);
    // rd_bytes that leaves p alone and returns true when the bytes are an L1's or a DRAM channel's never written (all
    // zeros; the same notes and read tracking as rd_bytes)
    bool rd_bytes_or_unheld(uint32_t phys_coord, uint64_t addr, void* p, uint32_t n);
    void wr_bytes(uint32_t phys_coord, uint64_t addr, const void* p, uint32_t n);
    void wr_zeros(uint32_t phys_coord, uint64_t addr, uint32_t n);  // wr_bytes of n zero bytes

    std::vector<uint32_t> translation_x_init[2], translation_y_init[2];  // boot values, per NoC

private:
    std::vector<int32_t> coord_tile_;
    std::vector<std::pair<char, uint32_t>> ck_tab_;  // (coord_kind_q)
    void ck_fill() {
        ck_tab_.resize(64 * 64);
        for (uint32_t c = 0; c < 64 * 64; c++) ck_tab_[c] = coord_kind(c);
    }
    void boot_tile(Tile& t);
};

}  // namespace orrery
