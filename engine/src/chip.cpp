// SPDX-License-Identifier: Apache-2.0
// orrery: tile MMIO, coordinates and NoC command decode of one chip.
//
// Ported from ttsim (https://github.com/tenstorrent/ttsim, Apache-2.0, Copyright 2025-2026
// Tenstorrent USA, Inc.), src/tile.cpp: base_tile_init (the translation tables the boot
// leaves), remap_virtual_coordinate, noc_node_id, coord_to_tile / tile_to_coord,
// riscv_debug_regs_rd32/wr32, noc_regs_rd32/wr32, noc_cmd_ctrl, noc_overlay_rd32/wr32,
// tensix_mop_cfg_wr32, tensix_regfile_rd32/wr32, tensix_pc_buf_rd32/wr32,
// tensix_mailbox_rd32/wr32, t_tile_mmio_rd32/wr32, tile_rd_bytes/tile_wr_bytes (the
// TT_ARCH_VERSION == 1 paths). Changes: the layout comes from ChipSpec (data/<chip>/chip.json)
// instead of constants; a NoC command is decoded into a NocTxn and delivered separately, so a
// timing model can decide when; the Tensix back end is left to the timing engine (Sim::tt_execute).
#include "chip.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <sys/mman.h>
#include <set>
#include <new>
#include <unordered_map>
#include <unordered_set>

#include "orrery.h"
#include "sim.h"
#include "tile_regs.h"

namespace orrery {

#if ORRERY_PAR
thread_local uint64_t* tl_cnow = nullptr;
#endif


#include "chip_spec.inc"

// ---------------------------------------------------------------- read tracking

namespace {
// calls f(page, word, mask) for the bits of [addr, addr + n) in each page's byte bitmap
template <class F>
void each_word(uint64_t addr, uint32_t n, F&& f) {
    while (n) {
        const uint64_t pg = addr / ReadTrack::kPage;
        const uint32_t off = uint32_t(addr % ReadTrack::kPage), m = std::min(n, ReadTrack::kPage - off);
        for (uint32_t b = off; b < off + m;) {
            const uint32_t w = b / 64, lo = b % 64, k = std::min<uint32_t>(64 - lo, off + m - b);
            f(pg, w, (k == 64 ? ~0ull : ((1ull << k) - 1)) << lo);
            b += k;
        }
        addr += m, n -= m;
    }
}
}  // namespace

void ReadTrack::host(uint64_t addr, uint32_t n) {
    if (ctl->used) ctl->epoch++, ctl->used = false;
    each_word(addr, n, [&](uint64_t pg, uint32_t w, uint64_t m) {
        Page* p = page(pg);
        if (!p) {
            std::unique_ptr<Page>& q = direct ? dir.at(pg) : hashed[pg];
            q.reset(new Page());
            p = q.get();
        }
        p->host[w] |= m;
        p->fresh[w] |= m;
    });
}

void ReadTrack::wrote(uint64_t addr, uint32_t n) {
    each_word(addr, n, [&](uint64_t pg, uint32_t w, uint64_t m) {
        if (Page* p = page(pg)) p->host[w] &= ~m, p->fresh[w] &= ~m;
    });
}

void ReadTrack::read(uint64_t addr, uint32_t n) {
    if (!ctl->in_run) return;
    each_word(addr, n, [&](uint64_t pg, uint32_t w, uint64_t m) {
        Page* p = page(pg);
        if (!p) return;
        const uint64_t hit = p->fresh[w] & m;
        if (!hit) return;
        p->fresh[w] &= ~hit;
        Seen& sn = seen[(uint64_t(ctl->epoch) << 40) | pg];
        sn.bits[w] |= hit;
        const uint32_t ev = ctl->events ? uint32_t(std::min<uint64_t>(*ctl->events, ~0u - 1)) : 0;
        sn.first[w] = std::min(sn.first[w], ev);  // (a line is one word of the bitmap: 64 bytes)
    });
}

void ReadTrack::copy_from(const ReadTrack& o) {
    direct = o.direct;
    dir.clear();
    dir.resize(o.dir.size());
    for (size_t i = 0; i < o.dir.size(); i++)
        if (o.dir[i]) dir[i].reset(new Page(*o.dir[i]));
    hashed.clear();
    for (const auto& [k, q] : o.hashed) hashed[k].reset(new Page(*q));
    seen = o.seen;
}

void SparseMem::enable_tracking(ReadTrackCtl* ctl) {
    ORRERY_CHECK(bytes_held() == 0, "read tracking must start before anything is written");
    track.reset(new ReadTrack());
    track->ctl = ctl;
    track->direct = !dir.empty();
    if (track->direct) track->dir.resize(dir.size());
}

void SparseMem::host_write(uint64_t addr, const void* src, uint32_t n) {
    write(addr, src, n);
    if (track) track->host(addr, n);
}

void Chip::enable_tracking() {
    if (tracking) return;
    for (auto& t : tiles) {
        t->l1.enable_tracking(&track_ctl);
        for (auto& h : t->hart) h.fc = FetchCache();  // the decode memo's fetch picks the tracking up afresh
    }
    for (auto& d : dram) d.enable_tracking(&track_ctl);
    tracking = true;
}

// ---------------------------------------------------------------- SparseMem

namespace {
// The pages let go, for the next ones made (MemPage::make). Pages are made in slabs; the pool lives as long as the
// process (a page may be let go by a memory destroyed after the statics).
struct PagePool {
    static constexpr size_t kSlab = 256;  // pages a slab (4160 x 256 B: 65 pages of 16 KiB, 260 of 4 KiB)
    static constexpr size_t kSlabBytes = sizeof(MemPage) * kSlab;
    static constexpr size_t kAlign = 16384;  // (the OS's page on Apple silicon; a multiple of Linux's 4 KiB)
    static constexpr size_t kFreshMax = size_t(1) << 22;  // fresh notes kept at most (64 MiB): past it, none
    struct Slab {
        MemPage* base = nullptr;
        std::vector<MemPage*> free;  // its pages let go (the vector, not the pages' memory: kept when it is given back)
        bool given_back = false;     // its memory returned to the OS (trim), taken back when a page is made from it
    };
    std::mutex mu;
    std::vector<Slab> slabs;
    std::set<uint32_t> open;  // the slabs with a free page: a page is made from the lowest, so the high ones empty
    uint64_t n_free = 0;
    // the pages made since the last dedup, by (memory, page index): dedup_fresh's candidates. lost: notes were
    // dropped (too many, or a memory went away), so the next dedup_fresh does a whole dedup_pages instead
    std::vector<std::pair<SparseMem*, uint64_t>> fresh;
    bool lost = false;
};
PagePool& page_pool() {
    static PagePool* pool = new PagePool();
    return *pool;
}
// (a slab's memory to the OS and back: macOS counts reusable pages out of the process's footprint; Linux drops them)
void slab_give_back(void* p, size_t n) {
#if defined(__APPLE__)
    madvise(p, n, MADV_FREE_REUSABLE);
#else
    madvise(p, n, MADV_DONTNEED);
#endif
}
void slab_take_back(void* p, size_t n) {
#if defined(__APPLE__)
    madvise(p, n, MADV_FREE_REUSE);
#else
    (void)p, (void)n;
#endif
}
}  // namespace

MemPage* MemPage::make(SparseMem* m, uint64_t idx) {
    PagePool& pp = page_pool();
    MemPage* p;
    {
        std::lock_guard<std::mutex> lock(pp.mu);
        if (m) {
            if (pp.fresh.size() < PagePool::kFreshMax) {
                pp.fresh.emplace_back(m, idx);
            } else if (!pp.lost) {
                pp.lost = true;
                std::vector<std::pair<SparseMem*, uint64_t>>().swap(pp.fresh);
            }
        }
        if (pp.open.empty()) {
            auto* base = static_cast<MemPage*>(::operator new(PagePool::kSlabBytes, std::align_val_t(PagePool::kAlign)));
            const uint32_t si = uint32_t(pp.slabs.size());
            PagePool::Slab sl;
            sl.base = base;
            sl.free.reserve(PagePool::kSlab);
            for (size_t i = PagePool::kSlab; i-- > 0;) {
                MemPage* q = new (base + i) MemPage();
                q->slab = si;
                sl.free.push_back(q);
            }
            pp.slabs.push_back(std::move(sl));
            pp.open.insert(si);
            pp.n_free += PagePool::kSlab;
        }
        const uint32_t si = *pp.open.begin();
        PagePool::Slab& sl = pp.slabs[si];
        if (sl.given_back) {  // (its memory back from the OS: the pages' heads written again)
            slab_take_back(sl.base, PagePool::kSlabBytes);
            for (size_t i = 0; i < PagePool::kSlab; i++) sl.base[i].slab = si;
            sl.given_back = false;
        }
        p = sl.free.back();
        sl.free.pop_back();
        if (sl.free.empty()) pp.open.erase(si);
        pp.n_free--;
    }
    p->refs.store(1, std::memory_order_relaxed);
    return p;
}

void MemPage::forget_fresh() {
    PagePool& pp = page_pool();
    std::lock_guard<std::mutex> lock(pp.mu);
    if (pp.fresh.empty() && pp.lost) return;
    std::vector<std::pair<SparseMem*, uint64_t>>().swap(pp.fresh);
    pp.lost = true;
}

void MemPage::pool_stats(uint64_t* made, uint64_t* free, uint64_t* given) {
    PagePool& pp = page_pool();
    std::lock_guard<std::mutex> lock(pp.mu);
    *made = pp.slabs.size() * PagePool::kSlab;
    *free = pp.n_free;
    if (given) {
        *given = 0;
        for (const auto& sl : pp.slabs) *given += sl.given_back ? PagePool::kSlabBytes : 0;
    }
}

uint64_t MemPage::trim() {
    PagePool& pp = page_pool();
    std::lock_guard<std::mutex> lock(pp.mu);
    uint64_t n = 0;
    for (auto& sl : pp.slabs)
        if (!sl.given_back && sl.free.size() == PagePool::kSlab) {
            slab_give_back(sl.base, PagePool::kSlabBytes);
            sl.given_back = true;
            n++;
        }
    return n;
}

void MemPage::unmake(MemPage* p) {
    PagePool& pp = page_pool();
    std::lock_guard<std::mutex> lock(pp.mu);
    PagePool::Slab& sl = pp.slabs[p->slab];
    if (sl.free.empty()) pp.open.insert(p->slab);
    sl.free.push_back(p);
    pp.n_free++;
}

uint8_t* SparseMem::page_rw(uint64_t page) {
    MemPage*& p = dir.empty() ? pages[page] : dir[page];
    if (!p) {
        p = MemPage::make(this, page);
        memset(p->data, 0, kPage);
    } else if (p->refs.load(std::memory_order_acquire) != 1) {  // shared: this memory's own copy first
        MemPage* q = MemPage::make(this, page);
        memcpy(q->data, p->data, kPage);
        release(p);
        p = q;
        remapped(page);
    }
    return p->data;
}

size_t SparseMem::bytes_held() const {
    size_t n = pages.size();
    for (const MemPage* p : dir) n += p != nullptr;
    return n * kPage;
}

void SparseMem::clear() {
    for (MemPage*& p : dir) {
        release(p);
        p = nullptr;
    }
    for (auto& [k, p] : pages) release(p);
    pages.clear();
}

namespace {
// (a 64-bit hash of a page's bytes picks the candidates; equal bytes are checked before sharing, so any hash gives
// the same sharing: equal bytes, equal hash. Four lanes over the words in turn, folded at the end: each lane's chain
// of multiplies a quarter as long as one chain over the page, which bound it (Tile::code_page re-hashes a code page
// each time it is shared again after a write copied it: 4 x 80 of a captured decode step, 1.0e5 hashes, 0.7 % of the
// step on macOS; speed only)
uint64_t page_hash(const uint8_t* d) {
    // (one loop and no other test: its control flow as its PGO profile has it)
    constexpr uint64_t kMul = 0x100000001B3ull;
    uint64_t h0 = 0x9E3779B97F4A7C15ull, h1 = 0xC2B2AE3D27D4EB4Full, h2 = 0x165667B19E3779F9ull, h3 = 0x27D4EB2F165667C5ull;
    for (uint32_t i = 0; i < SparseMem::kPage; i += 32) {
        uint64_t w[4];
        memcpy(w, d + i, 32);
        h0 = (h0 ^ w[0]) * kMul, h0 ^= h0 >> 29;
        h1 = (h1 ^ w[1]) * kMul, h1 ^= h1 >> 29;
        h2 = (h2 ^ w[2]) * kMul, h2 ^= h2 >> 29;
        h3 = (h3 ^ w[3]) * kMul, h3 ^= h3 >> 29;
    }
    uint64_t r = (h0 ^ h1) * kMul;
    r ^= r >> 29;
    r = (r ^ h2) * kMul;
    r ^= r >> 29;
    r = (r ^ h3) * kMul;
    return r ^ (r >> 29);
}
}  // namespace

CodeShare::CodeShare() {
    if (const char* e = getenv("ORRERY_CODE_SHARE"); e && *e) on = atoi(e) != 0;
}
CodeShare::~CodeShare() {
    for (auto& [h, p] : tab) SparseMem::release(p);
}

void SparseMem::share_code(uint64_t idx, CodeShare& cs) {
    if (idx >= dir.size()) return;  // (a hashed memory, a DRAM channel: not a core's code)
    MemPage* p = dir[idx];
    if (!p || p->refs.load(std::memory_order_acquire) != 1) return;  // (none, or shared already: as it is)
    if (code_miss.size() != dir.size()) code_miss.assign(dir.size(), 0);
    if (code_miss[idx] >= kCodeMiss) return;
    const uint64_t h = page_hash(p->data);
    auto it = cs.tab.find(h);
    if (it != cs.tab.end() && !memcmp(it->second->data, p->data, kPage)) {
        it->second->refs.fetch_add(1, std::memory_order_relaxed);
        release(p);
        dir[idx] = it->second;
        code_miss[idx] = 0;
        remapped(idx);
        return;
    }
    code_miss[idx]++;
    p->refs.fetch_add(1, std::memory_order_relaxed);  // (the table's)
    if (it != cs.tab.end()) {  // (another page with that hash: this one in its place)
        release(it->second);
        it->second = p;
        return;
    }
    if (cs.ring.size() < CodeShare::kCap) {
        cs.ring.push_back(h);
    } else {
        const uint64_t old = cs.ring[cs.next];
        if (auto o = cs.tab.find(old); o != cs.tab.end()) {
            release(o->second);
            cs.tab.erase(o);
        }
        cs.ring[cs.next] = h;
        cs.next = (cs.next + 1) % CodeShare::kCap;
    }
    cs.tab.emplace(h, p);
}

namespace {
bool page_all_zero(const uint8_t* d) {
    uint64_t acc = 0;
    for (uint32_t i = 0; i < SparseMem::kPage && !acc; i += 8) {
        uint64_t w;
        memcpy(&w, d + i, 8);
        acc |= w;
    }
    return !acc;
}
// The pages the last dedups saw, by hash: dedup_fresh's index. An entry is a hint: the page may have been let go
// (refs 0, in the pool) or written in place since (another hash), so it is shared only if live and byte for byte
// the same. dedup_pages builds it anew (and drops the entries gone stale).
std::unordered_multimap<uint64_t, MemPage*>& dedup_index() {
    static auto* idx = new std::unordered_multimap<uint64_t, MemPage*>();
    return *idx;
}
}  // namespace

namespace {
// The pages' (all zeros, hash) worked out on several threads (ORRERY_DEDUP_THREADS, default up to 8, half the cores;
// 1: here): the bulk of a dedup is reading every page once; what is shared with what is then decided in the same
// order as on one thread, from these, so the result is the same.
struct DedupEnt {
    SparseMem* m;
    uint64_t idx;
    MemPage* p;
    uint64_t h;
    bool zero;
};
void dedup_hash_all(std::vector<DedupEnt>& ents) {
    static const uint32_t nt = [] {
        if (const char* e = getenv("ORRERY_DEDUP_THREADS")) return std::max(1, atoi(e));
        return int(std::min(8u, std::max(1u, std::thread::hardware_concurrency() / 2)));
    }();
    auto work = [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i++) {
            DedupEnt& e = ents[i];
            e.zero = page_all_zero(e.p->data);
            e.h = e.zero ? 0 : page_hash(e.p->data);
        }
    };
    const size_t n = ents.size();
    const uint32_t t = n < 8192 ? 1 : nt;
    if (t <= 1) {
        work(0, n);
        return;
    }
    std::vector<std::thread> th;
    for (uint32_t k = 1; k < t; k++) th.emplace_back(work, n * k / t, n * (k + 1) / t);
    work(0, n / t);
    for (auto& x : th) x.join();
}
}  // namespace

uint64_t dedup_pages(const std::vector<SparseMem*>& mems) {
    std::unordered_map<uint64_t, std::vector<MemPage*>> seen;
    uint64_t let_go = 0;
    {  // (every page is looked at: the fresh notes are taken)
        PagePool& pp = page_pool();
        std::lock_guard<std::mutex> lock(pp.mu);
        std::vector<std::pair<SparseMem*, uint64_t>>().swap(pp.fresh);
        pp.lost = false;
    }
    std::vector<DedupEnt> ents;
    for (SparseMem* m : mems) {
        if (m->track) continue;  // (read tracking: left as it is)
        m->each_slot([&](uint64_t idx, MemPage*& p) { ents.push_back({m, idx, p, 0, false}); });
    }
    dedup_hash_all(ents);
    for (size_t i = 0; i < ents.size();) {
        SparseMem* m = ents[i].m;
        bool moved = false;
        std::vector<uint64_t> zero_slots;
        for (; i < ents.size() && ents[i].m == m; i++) {
            const DedupEnt& e = ents[i];
            if (e.zero) {  // only zeros: not held (it reads as zeros)
                zero_slots.push_back(e.idx);
                continue;
            }
            MemPage* p = e.p;
            auto& cands = seen[e.h];
            bool done = false;
            for (MemPage* q : cands) {
                if (q == p) {
                    done = true;
                    break;
                }
                if (!memcmp(q->data, p->data, SparseMem::kPage)) {
                    q->refs.fetch_add(1, std::memory_order_relaxed);
                    SparseMem::release(p);
                    *m->slot_ptr(e.idx) = q;
                    moved = true;
                    let_go++;
                    done = true;
                    break;
                }
            }
            if (!done) cands.push_back(p);
        }
        for (uint64_t idx : zero_slots) {
            m->drop_slot(idx);
            moved = true;
            let_go++;
        }
        if (moved) m->remapped();
    }
    auto& index = dedup_index();
    index.clear();
    index.reserve(seen.size() + seen.size() / 4);
    for (const auto& [h, v] : seen)
        for (MemPage* q : v) index.emplace(h, q);
    MemPage::trim();  // (the slabs this left empty back to the OS)
    return let_go;
}

uint64_t dedup_fresh(const std::vector<SparseMem*>& mems) {
    std::unordered_set<SparseMem*> ours(mems.begin(), mems.end());
    std::vector<std::pair<SparseMem*, uint64_t>> fresh;
    {
        PagePool& pp = page_pool();
        std::lock_guard<std::mutex> lock(pp.mu);
        if (pp.lost) {
            fresh.clear();
        } else {  // (the notes of these memories taken; the others' kept for their own dedup)
            std::vector<std::pair<SparseMem*, uint64_t>> keep;
            for (const auto& e : pp.fresh) (ours.count(e.first) ? fresh : keep).push_back(e);
            pp.fresh.swap(keep);
        }
        if (pp.lost) goto whole;
    }
    {
        // (the candidates' (zeros, hash) first, on several threads: dedup_hash_all; the pass below re-reads a slot
        // and works one out here if its page is not the one hashed)
        std::vector<DedupEnt> ents;
        ents.reserve(fresh.size());
        for (const auto& [m, idx] : fresh) {
            if (m->track) continue;
            MemPage** slot = m->slot_ptr(idx);
            if (!slot || !*slot) continue;
            if ((*slot)->refs.load(std::memory_order_relaxed) != 1) continue;  // (shared already)
            ents.push_back({m, idx, *slot, 0, false});
        }
        dedup_hash_all(ents);
        auto& index = dedup_index();
        uint64_t let_go = 0;
        std::unordered_set<SparseMem*> moved;
        for (const DedupEnt& e : ents) {
            SparseMem* m = e.m;
            const uint64_t idx = e.idx;
            MemPage** slot = m->slot_ptr(idx);
            if (!slot || !*slot) continue;
            MemPage* p = *slot;
            if (p->refs.load(std::memory_order_relaxed) != 1) continue;  // (shared already)
            const bool zero = p == e.p ? e.zero : page_all_zero(p->data);
            if (zero) {
                m->drop_slot(idx);
                moved.insert(m);
                let_go++;
                continue;
            }
            const uint64_t h = p == e.p ? e.h : page_hash(p->data);
            MemPage* q = nullptr;
            auto range = index.equal_range(h);
            for (auto it = range.first; it != range.second; ++it) {
                MemPage* c = it->second;
                if (c == p) {
                    q = p;
                    break;
                }
                if (c->refs.load(std::memory_order_relaxed) == 0) continue;  // (let go: in the pool)
                if (!memcmp(c->data, p->data, SparseMem::kPage)) {
                    q = c;
                    break;
                }
            }
            if (q == p) continue;  // (in the index already)
            if (q) {
                q->refs.fetch_add(1, std::memory_order_relaxed);
                SparseMem::release(p);
                *slot = q;
                moved.insert(m);
                let_go++;
            } else {
                index.emplace(h, p);
            }
        }
        for (SparseMem* m : moved) m->remapped();
        MemPage::trim();
        return let_go;
    }
whole:
    return dedup_pages(mems);
}

void SparseMem::read(uint64_t addr, void* dst, uint32_t n) const {
    ORRERY_CHECK(addr + n <= size, "read past the end: addr=0x%llx n=%u size=0x%llx", (unsigned long long)addr, n,
               (unsigned long long)size);
    if (track) [[unlikely]] {
        if (n <= 8) track->read_small(addr, n);
        else track->read(addr, n);
    }
    uint8_t* d = (uint8_t*)dst;
    while (n) {
        uint64_t page = addr / kPage;
        uint32_t off = uint32_t(addr % kPage), m = std::min(n, kPage - off);
        const uint8_t* p = page_ro(page);
        if (!p) memset(d, 0, m);
        else memcpy(d, p + off, m);
        d += m, addr += m, n -= m;
    }
}

bool SparseMem::read_or_unheld(uint64_t addr, void* dst, uint32_t n) const {
    ORRERY_CHECK(addr + n <= size, "read past the end: addr=0x%llx n=%u size=0x%llx", (unsigned long long)addr, n,
               (unsigned long long)size);
    bool held = false;
    for (uint64_t pg = addr / kPage, last = (addr + n - 1) / kPage; n && pg <= last && !held; pg++) held = page_ro(pg);
    if (held || !n) {
        read(addr, dst, n);
        return false;
    }
    if (track) [[unlikely]] {  // (the read() it stands for)
        if (n <= 8) track->read_small(addr, n);
        else track->read(addr, n);
    }
    return true;
}

static bool all_zero(const uint8_t* p, uint32_t n) {
    uint32_t i = 0;
    for (; i + 64 <= n; i += 64) {  // (64 bytes at a time: the compiler vectorizes it; a byte loop runs ~1 B a cycle)
        uint64_t acc = 0;
        for (uint32_t k = 0; k < 64; k += 8) {
            uint64_t w;
            memcpy(&w, p + i + k, 8);
            acc |= w;
        }
        if (acc) return false;
    }
    for (; i < n; i++)
        if (p[i]) return false;
    return true;
}

void SparseMem::drop_pages(const uint64_t* idx, uint32_t k) {
    for (uint32_t i = 0; i < k; i++) {
        if (!dir.empty()) {
            release(dir[idx[i]]);
            dir[idx[i]] = nullptr;
        } else {
            auto it = pages.find(idx[i]);
            release(it->second);
            pages.erase(it);
        }
    }
    remapped();
}

// A write of zeros of at least this many bytes into a page held checks whether the page now holds only zeros, and lets
// it go if so (it reads as zeros not held: the values stay). Payload the kernels move is mostly zeros (the weights are
// not loaded), and a page a CB shares with a few bytes once written kept every later write of zeros in memory; the
// dedup between runs let them go only every few thousand launches. (Smaller writes are not checked: the scan of the
// page would cost more than the write.)
static constexpr uint32_t kZeroCheckBytes = 256;

void SparseMem::write_zeros(uint64_t addr, uint32_t n) {
    ORRERY_CHECK(addr + n <= size, "write past the end: addr=0x%llx n=%u size=0x%llx", (unsigned long long)addr, n,
               (unsigned long long)size);
    if (track) [[unlikely]]
        track->wrote(addr, n);
    uint64_t drop[4];
    uint32_t nd = 0;
    while (n) {
        uint64_t page = addr / kPage;
        uint32_t off = uint32_t(addr % kPage), m = std::min(n, kPage - off);
        if (const uint8_t* q = page_ro(page)) {
            if (!track && page_shared(page) && all_zero(q + off, m)) {  // (zeros already: no copy of a shared page)
                addr += m, n -= m;
                continue;
            }
            uint8_t* p = page_rw(page);
            memset(p + off, 0, m);
            if (m >= kZeroCheckBytes && !track && all_zero(p, kPage)) {
                if (nd == 4) drop_pages(drop, nd), nd = 0;
                drop[nd++] = page;
            }
        }
        addr += m, n -= m;
    }
    if (nd) drop_pages(drop, nd);
}

void SparseMem::write_slow(uint64_t addr, const void* src, uint32_t n) {
    ORRERY_CHECK(addr + n <= size, "write past the end: addr=0x%llx n=%u size=0x%llx", (unsigned long long)addr, n,
               (unsigned long long)size);
    if (track) [[unlikely]]
        track->wrote(addr, n);
    const uint8_t* s = (const uint8_t*)src;
    // (pages left with only zeros are let go after the write, four at a time: the callers' src is their own copy)
    uint64_t drop[4];
    uint32_t nd = 0;
    while (n) {
        uint64_t page = addr / kPage;
        uint32_t off = uint32_t(addr % kPage), m = std::min(n, kPage - off);
        // (zeros into a page not held already read as zeros: holding it would only cost memory)
        if (const uint8_t* q = page_ro(page)) {
            // (the same bytes into a page shared with other memories: nothing changes, so no copy of it is made. A
            // launch writes each core's kernel config and the like again, the same bytes on many cores and chips,
            // and every such write had un-shared a page that dedup had shared)
            if (!track && page_shared(page) && !memcmp(q + off, s, m)) {
                s += m, addr += m, n -= m;
                continue;
            }
            uint8_t* p = page_rw(page);
            memmove(p + off, s, m);
            if (m >= kZeroCheckBytes && !track && all_zero(p + off, m) && all_zero(p, kPage)) {
                if (nd == 4) drop_pages(drop, nd), nd = 0;
                drop[nd++] = page;
            }
        } else if (!all_zero(s, m)) {
            memmove(page_rw(page) + off, s, m);
        }
        s += m, addr += m, n -= m;
    }
    if (nd) drop_pages(drop, nd);
}

bool SparseMem::is_zero(uint64_t addr, uint32_t n) const {
    ORRERY_CHECK(addr + n <= size, "read past the end: addr=0x%llx n=%u size=0x%llx", (unsigned long long)addr, n,
               (unsigned long long)size);
    if (track) [[unlikely]] {  // (a read of these bytes, as read() would be)
        if (n <= 8) track->read_small(addr, n);
        else track->read(addr, n);
    }
    while (n) {
        uint64_t page = addr / kPage;
        uint32_t off = uint32_t(addr % kPage), m = std::min(n, kPage - off);
        const uint8_t* p = page_ro(page);
        if (p && !all_zero(p + off, m)) return false;
        addr += m, n -= m;
    }
    return true;
}

void SparseMem::copy_from(const SparseMem& o) {
    clear();
    size = o.size;
    dir.assign(o.dir.size(), nullptr);
    for (size_t i = 0; i < o.dir.size(); i++)
        if (o.dir[i]) {
            dir[i] = MemPage::make(this, i);
            memcpy(dir[i]->data, o.dir[i]->data, kPage);
        }
    for (const auto& [k, p] : o.pages) {
        MemPage* q = MemPage::make(this, k);
        memcpy(q->data, p->data, kPage);
        pages[k] = q;
    }
    remapped();
    track.reset();
    if (o.track) {
        track.reset(new ReadTrack());
        track->copy_from(*o.track);
        track->ctl = o.track->ctl;  // (Chip::clone points it at the clone's)
    }
}

void Tile::copy_state_from(const Tile& o) {
    l1.copy_from(o.l1);
    for (int i = 0; i < 5; i++) {
        memcpy(lmem[i].get(), o.lmem[i].get(), o.hart[i].lmem_size);
        uint8_t* keep_lmem = hart[i].lmem;
        Bus* keep_bus = hart[i].bus;
        DecodeMemo* keep_memo = hart[i].memo;
        hart[i] = o.hart[i];
        hart[i].lmem = keep_lmem;
        hart[i].bus = keep_bus;
        hart[i].memo = keep_memo;  // this chip's memo; and where it last fetched is the other tile's L1: forget it
        hart[i].fc = FetchCache();
    }
    active_mask = o.active_mask;
    soft_reset_0 = o.soft_reset_0;
    memcpy(trisc_reset_pc, o.trisc_reset_pc, sizeof(trisc_reset_pc));
    trisc_reset_pc_override = o.trisc_reset_pc_override;
    ncrisc_reset_pc = o.ncrisc_reset_pc;
    ncrisc_reset_pc_override = o.ncrisc_reset_pc_override;
    dbg_bus_ctrl = o.dbg_bus_ctrl;
    risc_prefetch_ctrl = o.risc_prefetch_ctrl;
    noc[0] = o.noc[0];
    noc[1] = o.noc[1];
    ovl_remote_src = o.ovl_remote_src;
    ovl_dest_buf_start = o.ovl_dest_buf_start;
    ovl_dest_buf_size = o.ovl_dest_buf_size;
    ovl_space_available = o.ovl_space_available;
    ovl_perf_config = o.ovl_perf_config;
    tt = o.tt;
    tcfg = o.tcfg;
    memcpy(gpr, o.gpr, sizeof(gpr));
    memcpy(sem, o.sem, sizeof(sem));
    memcpy(mailbox_data, o.mailbox_data, sizeof(mailbox_data));
    memcpy(mailbox_n, o.mailbox_n, sizeof(mailbox_n));
    memcpy(mailbox_head, o.mailbox_head, sizeof(mailbox_head));
    memcpy(mailbox_blocked, o.mailbox_blocked, sizeof(mailbox_blocked));
    memcpy(eth_reset_pc, o.eth_reset_pc, sizeof(eth_reset_pc));
    txq = o.txq;
    eth_regs = o.eth_regs;
    dram_chan = o.dram_chan;
    dma = o.dma;
    dma_ctrl = o.dma_ctrl;
}

FILE* Chip::diag_log() {
    static FILE* f = [] {
        const char* p = getenv("ORRERY_DIAG_LOG");
        FILE* f = p && *p ? fopen(p, "w") : nullptr;
        if (f) setvbuf(f, nullptr, _IOLBF, 0);  // (whole lines: read while the process runs on)
        return f;
    }();
    return f;
}

void Chip::log_diag(uint32_t which, const DiagFirst& f) const {
    static const uint64_t cap = [] {
        const char* e = getenv("ORRERY_DIAG_LOG_MAX");
        return e ? strtoull(e, nullptr, 10) : 1000000ull;
    }();
    static std::atomic<uint64_t> lines{0};
    if (lines++ >= cap) return;
    fprintf(diag_log(), "%u %u %u %u %x %x %llx %llu\n", diag_id, which, f.tile, f.hart, f.pc, f.chan,
            (unsigned long long)f.addr, (unsigned long long)f.t);
}

std::unique_ptr<Chip> Chip::clone() const {
    auto c = std::make_unique<Chip>(spec, harvest_mask);
    if (n_drisc) c->add_dram_risc();
    c->now = now;
    c->keep_payload = keep_payload;
    for (size_t i = 0; i < tiles.size(); i++) c->tiles[i]->copy_state_from(*tiles[i]);
    for (size_t i = 0; i < dram.size(); i++) c->dram[i].copy_from(dram[i]);
    c->tracking = tracking;
    c->track_ctl = track_ctl;
    c->track_ctl.events = nullptr;
    c->track_ctl.in_run = false;
    for (auto& t : c->tiles)
        if (t->l1.track) t->l1.track->ctl = &c->track_ctl;
    for (auto& d : c->dram)
        if (d.track) d.track->ctl = &c->track_ctl;
    return c;
}

// ---------------------------------------------------------------- translation tables

namespace {
uint32_t xlate_get(const uint32_t* table, uint32_t index) { return (table[index / 6] >> (5 * (index % 6))) & 0x1F; }
void xlate_set(uint32_t* table, uint32_t index, uint32_t value) {
    uint32_t shift = 5 * (index % 6);
    table[index / 6] = (table[index / 6] & ~(0x1Fu << shift)) | (value << shift);
}
}  // namespace

Chip::Chip(const ChipSpec& s, uint32_t harvest) : spec(s), harvest_mask(harvest) {
    static std::atomic<uint32_t> made{0};
    diag_id = made++;  // (ORRERY_DIAG_LOG's chip number)
    ORRERY_CHECK(s.grid_x <= 64 && s.grid_y <= 64, "grid too large");
    coord_tile_.assign(64 * 64, -1);
    uint32_t ncols = uint32_t(s.tensix_columns.size()), nrows = uint32_t(s.tensix_rows.size());
    tiles.resize(ncols * nrows);
    for (uint32_t r = 0; r < nrows; r++) {
        for (uint32_t c = 0; c < ncols; c++) {
            uint32_t id = c + r * ncols;
            auto t = std::make_unique<Tile>();
            t->chip = this;
            t->id = id;
            t->px = s.tensix_columns[c];
            t->py = s.tensix_rows[r];
            t->clock_off = (harvest >> c) & 1;
            t->l1 = SparseMem(s.l1_bytes);
            t->watch_remap();
            coord_tile_[t->px | (t->py << 6)] = int32_t(id);
            tiles[id] = std::move(t);
        }
    }
    n_tensix = uint32_t(tiles.size());
    // the Ethernet tiles, by channel
    for (uint32_t ch = 0; ch < uint32_t(s.eth_channels_x.size()); ch++) {
        auto t = std::make_unique<Tile>();
        t->chip = this;
        t->id = n_tensix + ch;
        t->kind = 'E';
        t->eth_chan = ch;
        t->px = s.eth_channels_x[ch];
        t->py = s.eth_row;
        t->l1 = SparseMem(s.eth_l1_bytes);
        t->watch_remap();
        t->txq.assign(s.eth_txqs, {});
        coord_tile_[t->px | (t->py << 6)] = int32_t(t->id);
        tiles.push_back(std::move(t));
    }
    const char* m = getenv("ORRERY_DECODE_MEMO");
    if (!m || atoi(m) != 0) memo = std::make_unique<DecodeMemo>(s.l1_bytes);
    dram.reserve(s.dram_columns.size() * s.dram_channel_rows.size());
    for (size_t i = 0; i < s.dram_columns.size() * s.dram_channel_rows.size(); i++) dram.emplace_back(s.dram_channel_bytes);
    for (auto& t : tiles) boot_tile(*t);
    ck_fill();
}

uint32_t Chip::add_dram_risc() {
    if (n_drisc || !spec.drisc_l1_bytes) return 0;
    for (size_t i = 0; i < spec.dram_columns.size(); i++)
        for (size_t ch = 0; ch < spec.dram_channel_rows.size(); ch++)
            for (uint32_t row : spec.dram_channel_rows[ch]) {
                auto t = std::make_unique<Tile>();
                t->chip = this;
                t->id = uint32_t(tiles.size());
                t->kind = 'D';
                t->dram_chan = uint32_t(i * spec.dram_channel_rows.size() + ch);
                t->px = spec.dram_columns[i];
                t->py = row;
                t->l1 = SparseMem(spec.drisc_l1_bytes);
                t->watch_remap();
                t->dma.assign(spec.drisc_dma_streams, {});
                coord_tile_[t->px | (t->py << 6)] = int32_t(t->id);
                tiles.push_back(std::move(t));
                boot_tile(*tiles.back());
                n_drisc++;
            }
    ck_fill();  // (the same answers: coord_kind finds the DRAM columns' rows before the tiles)
    return n_drisc;
}

// What the boot (ARC firmware) leaves in each tile's NoC registers: ttsim base_tile_init for 'T'.
void Chip::boot_tile(Tile& t) {
    const ChipSpec& s = spec;
    uint32_t harvested_phys = 0;
    for (size_t c = 0; c < s.tensix_columns.size(); c++)
        if ((harvest_mask >> c) & 1) harvested_phys |= 1u << s.tensix_columns[c];
    uint32_t mx = s.grid_x - 1, my = s.grid_y - 1;
    for (uint32_t n = 0; n < s.nocs; n++) {
        NocRegs& r = t.noc[n];
        auto mirror_x = [&](uint32_t x) { return n ? mx - x : x; };
        auto mirror_y = [&](uint32_t y) { return n ? my - y : y; };
        r.router_cfg[1] = s.nontensix_col_mask | harvested_phys;
        r.router_cfg[3] = s.nontensix_row_mask;
        r.niu_cfg_0 = NOC_REGS_NIU_CFG_0_RESET_VALUE | (1u << 14);
        if (t.kind == 'T' && ((harvested_phys >> t.px) & 1)) r.niu_cfg_0 |= 1u << 12;  // ARC turns fused-off tiles' clocks off
        r.xlate_col_mask = 0;
        r.xlate_row_mask = s.boot_xlate_row_mask;
        for (uint32_t coord = 0; coord < 32; coord++) {
            uint32_t phx = coord < s.grid_x ? coord : 0, phy = coord < s.grid_y ? coord : 0;
            xlate_set(r.xlate_x, coord, mirror_x(phx));
            xlate_set(r.xlate_y, coord, mirror_y(phy));
        }
        const auto& tc = s.tensix_columns;
        uint32_t translated = 0;
        for (size_t c = 0; c < tc.size(); c++)
            if (!((harvest_mask >> c) & 1)) xlate_set(r.xlate_x, tc[translated++], mirror_x(tc[c]));
        translated = uint32_t(tc.size());
        for (uint32_t phx : s.harvesting_order)
            for (size_t c = 0; c < tc.size(); c++)
                if (tc[c] == phx && ((harvest_mask >> c) & 1)) xlate_set(r.xlate_x, tc[--translated], mirror_x(phx));
        for (uint32_t phy : s.tensix_rows) xlate_set(r.xlate_y, phy, mirror_y(phy));
        for (size_t i = 0; i < s.virt_dram_x.size(); i++) xlate_set(r.xlate_x, s.virt_dram_x[i], mirror_x(s.dram_columns[i]));
        for (size_t row = 0; row < s.gddr_rows.size(); row++)
            xlate_set(r.xlate_y, s.virt_dram_y0 + uint32_t(row), mirror_y(s.gddr_rows[row]));
        xlate_set(r.xlate_x, s.virt_pcie[0], mirror_x(s.pcie[0]));
        xlate_set(r.xlate_y, s.virt_pcie[1], mirror_y(s.pcie[1]));
        for (uint32_t e = 0; e < uint32_t(std::popcount(s.eth_live_mask)); e++)
            xlate_set(r.xlate_x, s.virt_eth_x0 + e, mirror_x(s.harvesting_order[e]));
        xlate_set(r.xlate_y, s.virt_eth_y, mirror_y(s.eth_row));
        if (t.kind == 'D') {  // a DRAM tile: NOC2AXI at cold boot (drisc_mode.h); its translated coordinate (virtual
                              // DRAM x by column, y from virt_dram_y0 by its row's place in gddr_rows)
            r.niu_cfg_0 |= 1u << s.drisc_niu_axi_bit;
            uint32_t col = 0, rowi = 0;
            for (size_t i = 0; i < s.dram_columns.size(); i++)
                if (s.dram_columns[i] == t.px) col = uint32_t(i);
            for (size_t i = 0; i < s.gddr_rows.size(); i++)
                if (s.gddr_rows[i] == t.py) rowi = uint32_t(i);
            r.id_logical = s.virt_dram_x[col] | ((s.virt_dram_y0 + rowi) << 6);
            continue;
        }
        if (t.kind == 'E') {  // an Ethernet tile's translated coordinate: (eth_x0 + its rank among the live channels,
                              // eth_y); a channel not live keeps its physical coordinate
            uint32_t rank = uint32_t(std::popcount(s.eth_live_mask & ((1u << t.eth_chan) - 1)));
            r.id_logical = ((s.eth_live_mask >> t.eth_chan) & 1) ? (s.virt_eth_x0 + rank) | (s.virt_eth_y << 6)
                                                                   : mirror_x(t.px) | (t.py << 6);
            continue;
        }
        // the tile's logical id: the translated column that maps to its physical column
        uint32_t lx = 0;
        bool found = false;
        for (uint32_t v = tc.front(); v <= tc.back(); v++)
            if (xlate_get(r.xlate_x, v) == mirror_x(t.px)) {
                lx = v;
                found = true;
                break;
            }
        ORRERY_CHECK(found, "tile (%u,%u): no logical column", t.px, t.py);
        r.id_logical = lx | (t.py << 6);
    }
    for (uint32_t i = 0; i < 5; i++) {
        uint32_t sz = s.harts[i].local_mem;
        if (t.kind == 'D') sz = i == 0 ? s.drisc_local_mem : 4;  // a DRAM tile: its one core in slot 0
        if (t.kind == 'E') {  // an Ethernet tile: its cores' local memories in their slots, the other slots unused
            sz = 4;
            for (const EthHartSpec& e : s.eth_harts)
                if (e.slot == i) sz = e.local_mem;
        }
        t.lmem[i].reset(new uint8_t[sz]);
        memset(t.lmem[i].get(), 0, sz);
        Hart& h = t.hart[i];
        h.lmem = t.lmem[i].get();
        h.lmem_size = sz;
        h.bus = &t;
        h.memo = memo.get();
        h.tile = t.id;
        h.id = uint8_t(i);
        h.cfg0 = s.cfg0_reset;
    }
    t.soft_reset_0 = RISCV_DEBUG_REGS_SOFT_RESET_0_RESET_VALUE;
    t.ovl_remote_src.assign(s.overlay_streams, 0);
    t.ovl_dest_buf_start.assign(s.overlay_streams, 0);
    t.ovl_dest_buf_size.assign(s.overlay_streams, 0);
    t.ovl_space_available.assign(s.overlay_streams, 0);
    t.tcfg.assign((TENSIX_CFG_LIMIT - TENSIX_CFG_BASE + 1) / 4, 0);
}

uint32_t Chip::remap(const NocRegs& r, uint32_t n, uint32_t coord) const {
    uint32_t x = coord & 63, y = coord >> 6;
    ORRERY_CHECK(coord <= 0xFFF && x < 32 && y < 32, "NoC coordinate 0x%x out of range", coord);
    if (r.niu_cfg_0 & (1u << 14)) {
        uint32_t vx = x, vy = y;
        if (!(r.xlate_row_mask & (1u << vy))) x = xlate_get(r.xlate_x, vx);
        if (!(r.xlate_col_mask & (1u << vx))) y = xlate_get(r.xlate_y, vy);
    }
    ORRERY_CHECK(x < spec.grid_x && y < spec.grid_y, "coordinate after translation (%u,%u) is outside the grid", x, y);
    if (n) {
        x = spec.grid_x - 1 - x;
        y = spec.grid_y - 1 - y;
    }
    return x | (y << 6);
}

uint32_t Chip::node_id(uint32_t n, uint32_t coord) const {
    if (n) coord = ((spec.grid_x - 1) | ((spec.grid_y - 1) << 6)) - coord;
    uint32_t routing_dir = !n;
    return coord | (spec.grid_x << 12) | (spec.grid_y << 19) | (routing_dir << 28);
}

Tile* Chip::tile_at(uint32_t c) {
    int32_t id = c < coord_tile_.size() ? coord_tile_[c] : -1;
    return id < 0 ? nullptr : tiles[id].get();
}

std::pair<char, uint32_t> Chip::coord_kind(uint32_t c) const {
    uint32_t x = c & 63, y = c >> 6;
    for (size_t i = 0; i < spec.dram_columns.size(); i++)
        if (x == spec.dram_columns[i])
            for (size_t ch = 0; ch < spec.dram_channel_rows.size(); ch++)
                for (uint32_t row : spec.dram_channel_rows[ch])
                    if (row == y) return {'D', uint32_t(i * spec.dram_channel_rows.size() + ch)};
    if (x == spec.pcie[0] && y == spec.pcie[1]) return {'P', 0};
    if (x == spec.arc[0] && y == spec.arc[1]) return {'A', 0};
    if (c < coord_tile_.size() && coord_tile_[c] >= 0) {
        uint32_t id = uint32_t(coord_tile_[c]);
        return {tiles[id]->kind, id};
    }
    if (y == spec.eth_row) return {'e', x};  // an Ethernet column with no tile modelled
    return {0, 0};
}

// ---------------------------------------------------------------- bytes to and from a tile

void Chip::rd_bytes(uint32_t c, uint64_t addr, void* p, uint32_t n) {
    uint64_t off;
    if (Tile* d = drisc_l1(c, addr, &off)) return d->l1.read(off, p, n);
    auto [kind, id] = coord_kind_q(c);
    if (kind == 'D') {
        note_dram_beyond(id, addr, n);
        return dram[id].read(addr, p, n);
    }
    ORRERY_CHECK(kind == 'T' || kind == 'E', "NoC read from tile kind '%c' at (%u,%u) not modelled", kind ? kind : '?', c & 63, c >> 6);
    Tile& t = *tiles[id];
    ORRERY_CHECK(!t.clock_off || (addr >= NOC0_REGS_BASE && addr <= NOC1_REGS_LIMIT), "tile (%u,%u) is fused off", t.px, t.py);
    if (addr < t.l1.size) return t.l1.read(addr, p, n);
    ORRERY_CHECK(n == 4, "NoC MMIO read of %u bytes at 0x%llx", n, (unsigned long long)addr);
    uint32_t v;
    ORRERY_CHECK(t.mmio_rd32(0xFF, uint32_t(addr), &v) == Acc::Done, "NoC MMIO read stalled at 0x%llx", (unsigned long long)addr);
    memcpy(p, &v, 4);
}

bool Chip::rd_bytes_or_unheld(uint32_t c, uint64_t addr, void* p, uint32_t n) {
    uint64_t off;
    if (Tile* d = drisc_l1(c, addr, &off)) return d->l1.read_or_unheld(off, p, n);
    auto [kind, id] = coord_kind_q(c);
    if (kind == 'D') {
        note_dram_beyond(id, addr, n);
        return dram[id].read_or_unheld(addr, p, n);
    }
    if ((kind == 'T' || kind == 'E') && addr < tiles[id]->l1.size && !tiles[id]->clock_off)
        return tiles[id]->l1.read_or_unheld(addr, p, n);
    rd_bytes(c, addr, p, n);  // (its checks, an MMIO read)
    return false;
}

void Chip::wr_zeros(uint32_t c, uint64_t addr, uint32_t n) {
    uint64_t off;
    if (Tile* d = drisc_l1(c, addr, &off)) {
        d->l1.write_zeros(off, n);
        if (d->sim) d->sim->l1_written(d->id, uint32_t(off), n);
        return;
    }
    auto [kind, id] = coord_kind_q(c);
    if (kind == 'D') {
        note_dram_beyond(id, addr, n);
        return dram[id].write_zeros(addr, n);
    }
    Tile* t = kind == 'T' || kind == 'E' ? tiles[id].get() : nullptr;
    if (!t || addr >= t->l1.size) {
        static const std::vector<uint8_t> z(1u << 16, 0);
        ORRERY_CHECK(n <= z.size(), "a write of %u bytes", n);
        return wr_bytes(c, addr, z.data(), n);
    }
    ORRERY_CHECK(!t->clock_off, "tile (%u,%u) is fused off", t->px, t->py);
    t->l1.write_zeros(addr, n);
    if (t->sim) t->sim->l1_written(t->id, uint32_t(addr), n);
}

void Chip::wr_bytes(uint32_t c, uint64_t addr, const void* p, uint32_t n) {
    uint64_t off;
    if (Tile* d = drisc_l1(c, addr, &off)) {
        d->l1.write(off, p, n);
        if (d->sim) d->sim->l1_written(d->id, uint32_t(off), n);
        return;
    }
    auto [kind, id] = coord_kind_q(c);
    if (kind == 'D') {
        note_dram_beyond(id, addr, n);
        return dram[id].write(addr, p, n);
    }
    ORRERY_CHECK(kind == 'T' || kind == 'E', "NoC write to tile kind '%c' at (%u,%u) not modelled", kind ? kind : '?', c & 63, c >> 6);
    Tile& t = *tiles[id];
    ORRERY_CHECK(!t.clock_off || (addr >= NOC0_REGS_BASE && addr <= NOC1_REGS_LIMIT), "tile (%u,%u) is fused off", t.px, t.py);
    if (addr < t.l1.size) {
        t.l1.write(addr, p, n);
        if (t.sim) t.sim->l1_written(t.id, uint32_t(addr), n);
        return;
    }
    ORRERY_CHECK(n == 4, "NoC MMIO write of %u bytes at 0x%llx", n, (unsigned long long)addr);
    uint32_t v;
    memcpy(&v, p, 4);
    ORRERY_CHECK(t.mmio_wr32(0xFF, uint32_t(addr), v) == Acc::Done, "NoC MMIO write stalled at 0x%llx", (unsigned long long)addr);
}

// ---------------------------------------------------------------- NoC command decode (noc_cmd_ctrl)

// The watcher's check of the firmware's L1 region (Chip::note_diag 10): a NoC read landing below
// ChipSpec::l1_read_only_end in the issuing Tensix core's L1, a write or multicast into a Tensix core's L1 below it. A
// call of its own, so that decode_cmd keeps the control flow its PGO profile has (engine/pgo/stale.sh).
[[gnu::always_inline]] inline void Chip::diag_fwreg(const Tile& t, const NocTxn& x, uint32_t n, const Hart* h, bool mcast,
                                                    uint32_t dst_c) {
    if (!spec.l1_read_only_end || !x.len) [[likely]] return;
    const bool rd = x.kind == NocTxn::Read && t.kind == 'T' && x.local_addr < spec.l1_read_only_end;
    const bool wr = (x.kind == NocTxn::Multicast ||
                     (x.kind == NocTxn::Write && !(x.far_addr >> 32) && coord_kind_q(x.far_coord).first == 'T')) &&
                    x.far_addr < spec.l1_read_only_end;
    if (rd || wr) [[unlikely]]
        note_diag(10, {t.id, h ? h->id : 0xFFu, h ? h->pc : 0u, (rd ? 1u : 2u) | (n << 8) | (x.len & 0xFFFFF) << 12,
                       (rd ? x.local_addr : x.far_addr) | uint64_t((mcast ? dst_c : x.far_coord) & 0xFFF) << 32, cnow()});
}

NocTxn Chip::decode_cmd(Tile& t, uint32_t n, uint32_t cb) {
    NocRegs& r = t.noc[n];
    uint32_t len = r.at_len_be[cb];
    uint32_t ctrl = r.ctrl[cb];
    NocTxn x{};
    x.noc = uint8_t(n);
    x.src_tile = t.id;
    x.txn_id = uint8_t(bits<13, 10>(r.packet_tag[cb]));
    ORRERY_CHECK((!bits<2, 2>(ctrl)), "NoC byte-enable writes not modelled");
    ORRERY_CHECK((!bits<9, 9>(ctrl)), "NoC mem rd drop ack not modelled");
    ORRERY_CHECK((!bits<12, 10>(ctrl)), "noc_ctrl=0x%x", ctrl);
    if (bits<7, 7>(ctrl)) {
        uint32_t vc_class = bits<15, 14>(ctrl);
        ORRERY_CHECK((bits<5, 5>(ctrl) ? vc_class == 2 : vc_class <= 1), "static_vc_class=%u with noc_ctrl=0x%x", vc_class, ctrl);
        x.svc = uint8_t(bits<15, 13>(ctrl));
    }
    ORRERY_CHECK((!bits<16, 16>(ctrl) && !bits<26, 18>(ctrl) && !bits<30, 27>(ctrl) && !bits<31, 31>(ctrl)), "noc_ctrl=0x%x", ctrl);
    bool mcast = bits<5, 5>(ctrl);
    if (mcast) {
        ORRERY_CHECK((!bits<0, 0>(ctrl)), "multicast atomics not modelled");
        ORRERY_CHECK((bits<1, 1>(ctrl)), "multicast reads are not supported");
        ORRERY_CHECK((!bits<3, 3>(ctrl)), "multicast inline writes not modelled");
    } else {
        ORRERY_CHECK((!bits<8, 8>(ctrl)), "unicast with path reserve");
        ORRERY_CHECK((!bits<17, 17>(ctrl)), "unicast with broadcast src_include");
        if (bits<0, 0>(ctrl)) {
            ORRERY_CHECK((!bits<1, 1>(ctrl)), "atomic should be a read");
        } else if (!bits<1, 1>(ctrl)) {
            ORRERY_CHECK((!bits<3, 3>(ctrl)), "read with inline set");
            ORRERY_CHECK((bits<4, 4>(ctrl)), "read with resp_marked clear");
        }
    }
    uint64_t src_addr = uint64_t(r.targ_lo[cb]) | (uint64_t(r.targ_mid[cb]) << 32);
    uint64_t dst_addr = uint64_t(r.ret_lo[cb]) | (uint64_t(r.ret_mid[cb]) << 32);
    uint32_t src_c = r.targ_hi[cb], dst_c = r.ret_hi[cb], dst_c0 = dst_c;
    if (mcast) {
        dst_c0 = dst_c >> 12;
        dst_c &= 0xFFF;
    }
    ORRERY_CHECK(src_c <= 0xFFF && dst_c <= 0xFFF && dst_c0 <= 0xFFF, "NoC coordinates out of range");
    src_c = remap(r, n, src_c);
    dst_c = remap(r, n, dst_c);
    dst_c0 = remap(r, n, dst_c0);
    uint32_t me = t.phys_coord();
    x.posted = !bits<4, 4>(ctrl);
    if (mcast) {
        ORRERY_CHECK(len <= spec.max_packet, "multicast len=%u", len);  // (0: counted, Chip::note_diag 2)
        ORRERY_CHECK(src_c == me, "multicast must be from the issuing tile");
        ORRERY_CHECK(src_addr + len <= t.l1.size, "multicast src_addr=0x%llx", (unsigned long long)src_addr);
        if (dst_addr < spec.l1_bytes) ORRERY_CHECK(dst_addr + len <= spec.l1_bytes, "multicast dst_addr");
        else ORRERY_CHECK(len == 4 && !(dst_addr & 3), "multicast register write len=%u", len);
        ORRERY_CHECK((src_addr & 15) == (dst_addr & 15), "multicast: src/dst alignment differs");
        uint32_t x0 = dst_c0 & 63, y0 = dst_c0 >> 6, x1 = dst_c & 63, y1 = dst_c >> 6;
        if (n) {
            ORRERY_CHECK(x0 >= x1 && y0 >= y1, "NOC1 multicast rectangle order");
            std::swap(x0, x1);
            std::swap(y0, y1);
        } else {
            ORRERY_CHECK(x0 <= x1 && y0 <= y1, "NOC0 multicast rectangle order");
        }
        x.kind = NocTxn::Multicast;
        x.mc_x0 = x0, x.mc_y0 = y0, x.mc_x1 = x1, x.mc_y1 = y1;
        x.mc_include_src = bits<17, 17>(ctrl);
        x.linked = bits<6, 6>(ctrl);
        x.local_addr = src_addr;
        x.far_addr = dst_addr;
        x.len = len;
    } else if (bits<0, 0>(ctrl)) {  // atomic: src is the remote tile, dst the issuing one
        ORRERY_CHECK((len & ~3u) == 0x107C, "atomic: noc_at_len_be=0x%x", len);
        ORRERY_CHECK((!(src_addr & 3) && bits<3, 2>(uint32_t(src_addr)) == bits<1, 0>(len)), "atomic src_addr=0x%llx",
                   (unsigned long long)src_addr);
        ORRERY_CHECK(!(dst_addr & 3) && dst_c == me && dst_addr + 4 <= t.l1.size, "atomic dst");
        x.kind = NocTxn::Atomic;
        x.far_coord = src_c;
        x.far_addr = src_addr;
        x.local_addr = dst_addr;
        x.len = 4;
        x.data = r.at_data[cb];
    } else if (bits<3, 3>(ctrl)) {  // inline write: src is the remote tile
        ORRERY_CHECK(dst_c == me, "inline write must be from the issuing tile");
        ORRERY_CHECK(src_addr >= 0xFFB00000ull && !(src_addr & 3), "inline write to an L1 address is unsafe on Blackhole");
        x.kind = NocTxn::InlineWrite;
        x.far_coord = src_c;
        x.far_addr = src_addr;
        x.len = 4;
        x.data = r.at_data[cb];
    } else if (bits<1, 1>(ctrl)) {  // write
        ORRERY_CHECK(len <= spec.max_packet, "write len=%u", len);  // (0: counted, Chip::note_diag 2)
        ORRERY_CHECK(src_c == me, "write must be from the issuing tile");
        ORRERY_CHECK(src_addr + len <= t.l1.size, "write src_addr=0x%llx", (unsigned long long)src_addr);
        ORRERY_CHECK((src_addr & 15) == (dst_addr & 15), "write: src/dst alignment differs");
        x.kind = NocTxn::Write;
        x.far_coord = dst_c;
        x.far_addr = dst_addr;
        x.local_addr = src_addr;
        x.len = len;
    } else {  // read
        ORRERY_CHECK(len <= spec.max_packet, "read len=%u", len);  // (0: counted, Chip::note_diag 2)
        ORRERY_CHECK(dst_c == me && dst_addr + len <= t.l1.size,
                   "read must land in the issuing tile's L1 (dst coord 0x%x, me 0x%x, dst 0x%llx, len %u, src coord 0x%x "
                   "0x%llx)", dst_c, me, (unsigned long long)dst_addr, len, src_c, (unsigned long long)src_addr);
        auto [kind, id] = coord_kind_q(src_c);
        if (kind == 'D' && niu_far_addr(n, src_c, src_addr) >= spec.drisc_l1_noc_offset && n_drisc) kind = 'd';
        if (kind == 'D') ORRERY_CHECK((src_addr & 63) == (dst_addr & 63), "DRAM read: src/dst alignment differs (mod 64)");
        else if (src_addr >= 0xFFB00000ull) ORRERY_CHECK(len <= 4 - (dst_addr & 3) && (src_addr & 3) == (dst_addr & 3), "MMIO read alignment");
        else ORRERY_CHECK((src_addr & 15) == (dst_addr & 15), "read: src/dst alignment differs (mod 16)");
        x.kind = NocTxn::Read;
        x.far_coord = src_c;
        x.far_addr = src_addr;
        x.local_addr = dst_addr;
        x.len = len;
    }
    // a unicast to a DRISC endpoint whose NIU on this NoC is in stream mode lands in the DRISC's L1 (tagged here)
    if (!mcast) x.far_addr = niu_far_addr(n, x.far_coord, x.far_addr);
    // diagnostics (nothing in the timing reads them): a transfer of 0 bytes, and the issuer of a transaction that
    // waits for a response (to name the kernel if one is still on its way at its end, Sim::diag_done_word)
    const Hart* h = t.mmio_hart;
    if (!x.len && x.kind != NocTxn::Atomic && x.kind != NocTxn::InlineWrite) [[unlikely]]
        note_diag(2, {t.id, h ? h->id : 0xFFu, h ? h->pc : 0u,
                      uint32_t(x.kind) | (n << 8) | ((mcast ? dst_c : x.far_coord) & 0xFFF) << 16, x.far_addr, cnow()});
    diag_fwreg(t, x, n, h, mcast, dst_c);
    if (!x.posted && x.kind != NocTxn::InlineWrite) {
        NocRegs::DiagIssue& d = x.kind == NocTxn::Atomic ? r.diag_at : r.diag_rw;
        d = {h ? h->pc : 0u, mcast ? dst_c : x.far_coord, uint8_t(h ? h->id : 0xFF), x.far_addr};
    }
    return x;
}

// The effects of a request, at once: what ttsim does at issue.
void Chip::deliver(Tile& t, const NocTxn& x) {
    NocRegs& r = t.noc[x.noc];
    switch (x.kind) {
        case NocTxn::Multicast: {
            std::vector<uint8_t> buf(x.len);
            t.l1.read(x.local_addr, buf.data(), x.len);
            for (uint32_t y = x.mc_y0; y <= x.mc_y1; y++)
                for (uint32_t xx = x.mc_x0; xx <= x.mc_x1; xx++) {
                    if ((r.router_cfg[1] >> xx) & 1 || (r.router_cfg[3] >> y) & 1) continue;
                    uint32_t c = xx | (y << 6);
                    ORRERY_CHECK(coord_kind(c).first == 'T', "multicast to a non-Tensix tile");
                    if (c == t.phys_coord() && !x.mc_include_src) continue;
                    wr_bytes(c, x.far_addr, buf.data(), x.len);
                    if (!x.posted) {
                        r.wr_ack_received++;
                        r.reqs_outstanding[x.txn_id]--;
                    }
                }
            if (!x.posted) {
                r.nonposted_wr_req_sent++;
                r.reqs_outstanding[x.txn_id]++;
            } else {
                r.posted_wr_req_sent++;
            }
            break;
        }
        case NocTxn::Atomic: {
            uint32_t old;
            rd_bytes(x.far_coord, x.far_addr, &old, 4);
            uint32_t v = old + x.data;
            wr_bytes(x.far_coord, x.far_addr, &v, 4);
            if (!x.posted) {
                t.l1.wr32(x.local_addr, old);
                r.atomic_resp_received++;
            } else {
                r.posted_atomic_sent++;
            }
            break;
        }
        case NocTxn::InlineWrite:
            wr_bytes(x.far_coord, x.far_addr, &x.data, 4);
            if (!x.posted) {
                r.wr_ack_received++;
                r.nonposted_wr_req_sent++;
            } else {
                r.posted_wr_req_sent++;
            }
            break;
        case NocTxn::Write: {
            std::vector<uint8_t> buf(x.len);
            t.l1.read(x.local_addr, buf.data(), x.len);
            wr_bytes(x.far_coord, x.far_addr, buf.data(), x.len);
            if (!x.posted) {
                r.wr_ack_received++;
                r.nonposted_wr_req_sent++;
            } else {
                r.posted_wr_req_sent++;
            }
            break;
        }
        case NocTxn::Read: {
            std::vector<uint8_t> buf(x.len);
            rd_bytes(x.far_coord, x.far_addr, buf.data(), x.len);
            t.l1.write(x.local_addr, buf.data(), x.len);
            r.rd_resp_received++;
            break;
        }
    }
}

// ---------------------------------------------------------------- Tile: the cores' bus

uint32_t Tile::fetch(Hart& h, uint32_t pc) {
    ORRERY_CHECK(pc < l1.size && !(pc & 3), "tile %u core %u: invalid pc=0x%x", id, h.id, pc);
    return l1.rd32(pc);
}

const uint8_t* Tile::code_page(Hart& h, uint32_t pc, ReadTrack** track) {
    if (pc >= l1.size) return nullptr;  // fetch() refuses it (an Ethernet tile's L1 is smaller)
    *track = l1.track.get();  // set before anything is written (enable_tracking), so before any page is handed out
    if (!*track && chip && chip->code_share.on) l1.share_code(pc / SparseMem::kPage, chip->code_share);
    return l1.page_ro(pc / SparseMem::kPage);        // stays while the tile lives (copy_from: a fresh tile only)
}

void Tile::loaded(Hart& h) {
    if (sim) sim->hart_loaded(h);
}

Acc Tile::load(Hart& h, uint32_t addr, unsigned size, uint32_t* value, bool* mmio) {
    if (sim) {
        Acc a = sim->order(h, addr, false);
        if (a != Acc::Done) return a;
    }
    if (addr < l1.size) {
        if (dropped_any && dropped_hit(addr, size)) [[unlikely]] {
            chip->payload_loads++;
            if (!chip->payload_first_set.exchange(true)) chip->payload_first = {id, h.id, h.pc, 0, addr, chip->cnow()};
        }
        *value = l1.rd_core(addr, size);
        return Acc::Done;
    }
    *mmio = true;
    ORRERY_CHECK(size != 1, "tile %u core %u: 8-bit MMIO load at 0x%x", id, h.id, addr);
    uint32_t v;
    Acc a = mmio_rd32(h.id, addr & ~3u, &v);
    if (a != Acc::Done) return a;
    *value = size == 2 ? (v >> (8 * (addr & 3))) & 0xFFFF : v;
    return Acc::Done;
}

Acc Tile::store(Hart& h, uint32_t addr, unsigned size, uint32_t value, bool* mmio) {
    if (sim) {
        Acc a;
        if (addr >= TENSIX_INST_BASE && addr <= TENSIX_INST2_LIMIT && !(addr & 0xFFFF) && size == 4) {
            // a push through the instruction window (mmio_wr32 checks the rest)
            const uint32_t ap = (addr - uint32_t(TENSIX_INST_BASE)) / 0x10000;
            a = h.id == 0 ? sim->order_push(h, ap, value, true)
                : h.id <= 3 && !ap ? sim->order_push(h, h.id - 1, value, false) : sim->order(h, addr, true);
        } else {
            a = sim->order(h, addr, true);
        }
        if (a != Acc::Done) return a;
    }
    if (addr < l1.size) {
        l1.wr_core(addr, value, size);
        if (sim) {
            store_hart = &h;  // (the diagnostics' CB check: a core's own store)
            sim->l1_written(id, addr, size);
            store_hart = nullptr;
        }
        return Acc::Done;
    }
    *mmio = true;
    ORRERY_CHECK(size == 4, "tile %u core %u: %u-bit MMIO store at 0x%x", id, h.id, size * 8, addr);
    mmio_hart = &h;  // (a NoC command's issuer, for the diagnostics)
    return mmio_wr32(h.id, addr, value);
}

Acc Tile::amo(Hart& h, uint32_t addr, uint32_t funct5, uint32_t src, uint32_t* old) {
    ORRERY_CHECK(addr < l1.size, "tile %u core %u: amo outside L1 at 0x%x", id, h.id, addr);
    if (sim) {
        Acc a = sim->order(h, addr, true);
        if (a != Acc::Done) return a;
    }
    uint32_t o = l1.rd32(addr), v;
    switch (funct5) {
        case 0x00: v = o + src; break;
        case 0x01: v = src; break;
        case 0x04: v = o ^ src; break;
        case 0x08: v = o | src; break;
        case 0x0C: v = o & src; break;
        case 0x10: v = uint32_t(std::min(int32_t(o), int32_t(src))); break;
        case 0x14: v = uint32_t(std::max(int32_t(o), int32_t(src))); break;
        case 0x18: v = std::min(o, src); break;
        case 0x1C: v = std::max(o, src); break;
        default: fail("amo funct5=%u", funct5);
    }
    l1.wr32(addr, v);
    if (sim) {
        store_hart = &h;  // (the diagnostics' CB check: a core's own store)
        sim->l1_written(id, addr, 4);
        store_hart = nullptr;
    }
    *old = o;
    return Acc::Done;
}

namespace {
// Timing::tt_push_q4 in Tile::tti, as calls with their tests inside: tti's own control flow stays as the PGO profile
// knows it (a function whose control flow changed loses its profile). push_q4: the rate
// for this push (0: none); push_wait: the core waits here until the push conforms to the rate; push_note: the push
// taken (the bucket's next theoretical arrival time)
[[gnu::always_inline]] inline uint32_t push_q4(const Sim* sim, bool bypass) {
    return sim && !bypass ? sim->tm.tt_push_q4 : 0;
}
[[gnu::always_inline]] inline void push_wait(Hart& h, const Sim* sim, uint32_t q4) {
    if (q4) [[unlikely]] {
        const uint64_t tau = uint64_t(std::max(1u, sim->tm.tt_push_burst) - 1) * q4;
        if (h.tt_tat4 > tau && *h.tp * 4 < h.tt_tat4 - tau) *h.tp = (h.tt_tat4 - tau + 3) / 4;
    }
}
[[gnu::always_inline]] inline void push_note(Hart& h, uint32_t q4) {
    if (q4) [[unlikely]] h.tt_tat4 = std::max(h.tt_tat4, *h.tp * 4) + q4;
}
}  // namespace

Acc Tile::tti(Hart& h, uint32_t word) {
    ORRERY_CHECK(h.id <= 3 && kind == 'T', "tile %u core %u: TTI from NCRISC or an Ethernet core", id, h.id);
    bool bypass = h.id == 0;  // BRISC pushes to thread 0 past the MOP expander
    uint32_t t = bypass ? 0 : h.id - 1;
    const uint32_t q4 = push_q4(sim, bypass);  // (Timing::tt_push_q4)
    push_wait(h, sim, q4);
    if (sim) {
        const int fast = bypass ? 1 : sim->tti_fast(h, t, word);
        if (fast == 0) return push_note(h, q4), Acc::Done;
        Acc a = fast == 2 ? sim->order(h, 0xFFE40000u, true) : sim->order_push(h, t, word, bypass);
        if (a != Acc::Done) return a;
    }
    tt.now = chip->cnow();
    if (sim && sim->H().push_fits) sim->H().push_fits = false;  // (order_push found it fits)
    else if (!tt.can_push(t, bypass)) return Acc::Stall;
    tt.pusher = id * 5 + h.id;
    tt.push(t, word, bypass);
    push_note(h, q4);
    if (sim) sim->tensix_pushed(id, t);
    return Acc::Done;
}

// ---------------------------------------------------------------- Tile: MMIO

void Tile::set_core_active(uint32_t rv, bool on) {
    if (on) active_mask |= 1u << rv;
    else active_mask &= ~(1u << rv);
}

uint32_t Tile::debug_rd(uint32_t off) {
    switch (off) {
        case RISCV_DEBUG_REGS_DBG_FEATURE_DISABLE: return 0;
        case RISCV_DEBUG_REGS_SOFT_RESET_0: return soft_reset_0;
        case RISCV_DEBUG_REGS_WALL_CLOCK_0: return uint32_t(chip->cnow());
        case RISCV_DEBUG_REGS_WALL_CLOCK_1: return uint32_t(chip->cnow() >> 32);
        case RISCV_DEBUG_REGS_WALL_CLOCK_1_AT: return uint32_t(chip->cnow() >> 32);
        case RISCV_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE: return trisc_reset_pc_override;
        case RISCV_DEBUG_REGS_TRISC0_RESET_PC: return trisc_reset_pc[0];
        case RISCV_DEBUG_REGS_TRISC1_RESET_PC: return trisc_reset_pc[1];
        case RISCV_DEBUG_REGS_TRISC2_RESET_PC: return trisc_reset_pc[2];
        default: fail("tile %u: read of debug register 0x%x not modelled", id, off);
    }
}

void Tile::debug_wr(uint32_t off, uint32_t v) {
    switch (off) {
        case RISCV_DEBUG_REGS_CG_CTRL_HYST0:
        case RISCV_DEBUG_REGS_CG_CTRL_HYST1:
        case RISCV_DEBUG_REGS_CG_CTRL_HYST2:
            ORRERY_CHECK(!(v & 0x80808080u), "cg_ctrl_hyst=0x%x", v);
            break;
        case RISCV_DEBUG_REGS_DBG_BUS_CTRL: dbg_bus_ctrl = v; break;
        case RISCV_DEBUG_REGS_DBG_FEATURE_DISABLE: ORRERY_CHECK(!v, "DBG_FEATURE_DISABLE=0x%x", v); break;
        case RISCV_DEBUG_REGS_SOFT_RESET_0: {
            v &= 0x7FFFFFFFu;
            if (kind == 'E') {  // an Ethernet tile: its two cores (the Tensix bits are accepted and mean nothing)
                uint32_t all = 0;
                for (const HartSpec& hs : chip->spec.harts) all |= hs.soft_reset_bit;
                ORRERY_CHECK(!(v & ~all), "SOFT_RESET_0=0x%x", v);
                for (uint32_t k = 0; k < chip->spec.eth_harts.size(); k++) {
                    const EthHartSpec& es = chip->spec.eth_harts[k];
                    if (v & es.soft_reset_bit) {
                        if ((active_mask >> es.slot) & 1) {
                            set_core_active(es.slot, false);
                            if (sim) sim->stop_hart(id, es.slot);
                        }
                    } else if (!((active_mask >> es.slot) & 1)) {
                        hart[es.slot].pc = eth_reset_pc[k];
                        memset(lmem[es.slot].get(), 0, hart[es.slot].lmem_size);  // local memory is cleared on reset
                        set_core_active(es.slot, true);
                        if (sim) sim->wake_hart(id, es.slot, chip->cnow());
                    }
                }
                soft_reset_0 = v;
                break;
            }
            ORRERY_CHECK(!(v & 0x400), "SOFT_RESET_0=0x%x pulses the Matrix Unit reset", v);
            uint32_t all = 0;
            for (const HartSpec& hs : chip->spec.harts) all |= hs.soft_reset_bit;
            ORRERY_CHECK(!(v & ~all), "SOFT_RESET_0=0x%x", v);
            for (uint32_t rv = 0; rv < 5; rv++) {
                const HartSpec& hs = chip->spec.harts[rv];
                if (v & hs.soft_reset_bit) {
                    set_core_active(rv, false);
                } else if (!((active_mask >> rv) & 1)) {
                    uint32_t pc = hs.reset_pc;
                    if (rv >= 1 && rv <= 3 && ((trisc_reset_pc_override >> (rv - 1)) & 1)) pc = trisc_reset_pc[rv - 1];
                    if (rv == 4 && (ncrisc_reset_pc_override & 1)) pc = ncrisc_reset_pc;
                    hart[rv].pc = pc;
                    memset(lmem[rv].get(), 0, hart[rv].lmem_size);  // BH zeroes local memory out of reset
                    set_core_active(rv, true);
                    if (sim) sim->wake_hart(id, rv, chip->cnow());
                }
            }
            soft_reset_0 = v;
            break;
        }
        case RISCV_DEBUG_REGS_TRISC0_RESET_PC: trisc_reset_pc[0] = v; break;
        case RISCV_DEBUG_REGS_TRISC1_RESET_PC: trisc_reset_pc[1] = v; break;
        case RISCV_DEBUG_REGS_TRISC2_RESET_PC: trisc_reset_pc[2] = v; break;
        case RISCV_DEBUG_REGS_TRISC_RESET_PC_OVERRIDE: trisc_reset_pc_override = v; break;
        case RISCV_DEBUG_REGS_NCRISC_RESET_PC: ncrisc_reset_pc = v; break;
        case RISCV_DEBUG_REGS_NCRISC_RESET_PC_OVERRIDE: ncrisc_reset_pc_override = v; break;
        case RISCV_DEBUG_REGS_DEST_CG_CTRL: break;
        case RISCV_DEBUG_REGS_CG_CTRL_EN: ORRERY_CHECK(!(v & ~0x1FFFFu), "cg_ctrl_en=0x%x", v); break;
        default: fail("tile %u: write of debug register 0x%x not modelled", id, off);
    }
}

uint32_t Tile::noc_rd(uint32_t n, uint32_t off) {
    const NocRegs& r = noc[n];
    uint32_t stride = chip->spec.cmd_buf_stride, cb = off / stride, o = off % stride;
    if (cb < chip->spec.cmd_bufs && o < 0x44) {
        switch (o) {
            case NOC_REGS_NOC_TARG_ADDR_LO(0): return r.targ_lo[cb];
            case NOC_REGS_NOC_TARG_ADDR_MID(0): return r.targ_mid[cb];
            case NOC_REGS_NOC_TARG_ADDR_HI(0): return r.targ_hi[cb];
            case NOC_REGS_NOC_RET_ADDR_LO(0): return r.ret_lo[cb];
            case NOC_REGS_NOC_RET_ADDR_MID(0): return r.ret_mid[cb];
            case NOC_REGS_NOC_RET_ADDR_HI(0): return r.ret_hi[cb];
            case NOC_REGS_NOC_PACKET_TAG(0): return r.packet_tag[cb];
            case NOC_REGS_NOC_CTRL(0): return r.ctrl[cb];
            case NOC_REGS_NOC_AT_LEN_BE(0): return r.at_len_be[cb];
            case NOC_REGS_NOC_AT_DATA(0): return r.at_data[cb];
            case NOC_REGS_NOC_CMD_CTRL(0): return sim && sim->cmd_buf_busy(id, n, cb) ? 1 : 0;
        }
    }
    if (cb < chip->spec.cmd_bufs && o == NOC_REGS_NOC_CMD_BUF_AVAIL(0)) return bits<16, 16>(r.niu_cfg_0) ? 0x10101010u : 0;
    if (cb < chip->spec.cmd_bufs && o == NOC_REGS_NOC_CMD_BUF_OVFL(0)) return 0;
    if (off >= NOC_REGS_NIU_MST_REQS_OUTSTANDING_ID(0) && off < NOC_REGS_NIU_MST_REQS_OUTSTANDING_ID(16))
        return r.reqs_outstanding[(off - NOC_REGS_NIU_MST_REQS_OUTSTANDING_ID(0)) / 4];
    if (off >= NOC_REGS_NIU_MST_WRITE_REQS_OUTGOING_ID(0) && off < NOC_REGS_NIU_MST_WRITE_REQS_OUTGOING_ID(16))
        return r.write_reqs_outgoing[(off - NOC_REGS_NIU_MST_WRITE_REQS_OUTGOING_ID(0)) / 4];
    if (off >= NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0 && off <= NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_5)
        return r.xlate_x[(off - NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0) / 4];
    if (off >= NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0 && off <= NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_5)
        return r.xlate_y[(off - NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0) / 4];
    switch (off) {
        case NOC_REGS_NOC_NODE_ID: return chip->node_id(n, phys_coord());
        case NOC_REGS_NIU_CFG_0: return r.niu_cfg_0;
        case NOC_REGS_ROUTER_CFG_0: return r.router_cfg[0];
        case NOC_REGS_ROUTER_CFG_1: return r.router_cfg[1];
        case NOC_REGS_ROUTER_CFG_2: return r.router_cfg[2];
        case NOC_REGS_ROUTER_CFG_3: return r.router_cfg[3];
        case NOC_REGS_NOC_ID_LOGICAL: return r.id_logical;
        case NOC_REGS_NOC_ID_TRANSLATE_COL_MASK: return r.xlate_col_mask;
        case NOC_REGS_NOC_ID_TRANSLATE_ROW_MASK: return r.xlate_row_mask;
        case NOC_REGS_NIU_MST_ATOMIC_RESP_RECEIVED: return r.atomic_resp_received;
        case NOC_REGS_NIU_MST_WR_ACK_RECEIVED: return r.wr_ack_received;
        case NOC_REGS_NIU_MST_RD_RESP_RECEIVED: return r.rd_resp_received;
        case NOC_REGS_NIU_MST_POSTED_ATOMIC_SENT: return r.posted_atomic_sent;
        case NOC_REGS_NIU_MST_NONPOSTED_WR_REQ_SENT: return r.nonposted_wr_req_sent;
        case NOC_REGS_NIU_MST_POSTED_WR_REQ_SENT: return r.posted_wr_req_sent;
        default: fail("tile %u: read of NoC%u register 0x%x not modelled", id, n, off);
    }
}

void Tile::noc_wr(uint32_t n, uint32_t off, uint32_t v) {
    NocRegs& r = noc[n];
    uint32_t stride = chip->spec.cmd_buf_stride, cb = off / stride, o = off % stride;
    if (cb < chip->spec.cmd_bufs && o <= NOC_REGS_NOC_CMD_CTRL(0)) {
        switch (o) {
            case NOC_REGS_NOC_TARG_ADDR_LO(0): r.targ_lo[cb] = v; return;
            case NOC_REGS_NOC_TARG_ADDR_MID(0): r.targ_mid[cb] = v; return;
            case NOC_REGS_NOC_TARG_ADDR_HI(0): r.targ_hi[cb] = v; return;
            case NOC_REGS_NOC_RET_ADDR_LO(0): r.ret_lo[cb] = v; return;
            case NOC_REGS_NOC_RET_ADDR_MID(0): r.ret_mid[cb] = v; return;
            case NOC_REGS_NOC_RET_ADDR_HI(0): r.ret_hi[cb] = v; return;
            case NOC_REGS_NOC_PACKET_TAG(0):
                ORRERY_CHECK(!(v & ~(0xFu << 10)), "noc_packet_tag=0x%x", v);
                r.packet_tag[cb] = v;
                return;
            case NOC_REGS_NOC_CTRL(0): r.ctrl[cb] = v; return;
            case NOC_REGS_NOC_AT_LEN_BE(0): r.at_len_be[cb] = v; return;
            case NOC_REGS_NOC_AT_DATA(0): r.at_data[cb] = v; return;
            case NOC_REGS_NOC_BRCST_EXCLUDE(0): ORRERY_CHECK(!v, "noc_brcst_exclude=0x%x", v); return;
            case NOC_REGS_NOC_CMD_CTRL(0): {
                ORRERY_CHECK(v == 1, "noc_cmd_ctrl[%u]=0x%x", cb, v);
                NocTxn x = chip->decode_cmd(*this, n, cb);
                if (sim) sim->noc_issue(*this, n, cb, x);
                else chip->deliver(*this, x);
                return;
            }
        }
    }
    if (off >= NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0 && off <= NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_5) {
        r.xlate_x[(off - NOC_REGS_NOC_X_ID_TRANSLATE_TABLE_0) / 4] = v;
        return;
    }
    if (off >= NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0 && off <= NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_5) {
        r.xlate_y[(off - NOC_REGS_NOC_Y_ID_TRANSLATE_TABLE_0) / 4] = v;
        return;
    }
    switch (off) {
        case NOC_REGS_NOC_CLEAR_OUTSTANDING_REQ_CNT:
            // ttsim takes only all ids at once; the kernels also clear all but id 0 (0xFFFE): clear the selected ones
            ORRERY_CHECK(v && !(v >> chip->spec.transaction_ids), "noc_clear_outstanding_req_cnt=0x%x", v);
            for (uint32_t i = 0; i < chip->spec.transaction_ids; i++)
                if ((v >> i) & 1) r.reqs_outstanding[i] = 0;
            return;
        case NOC_REGS_NIU_CFG_0: r.niu_cfg_0 = v; return;
        case NOC_REGS_NOC_ID_LOGICAL: r.id_logical = v; return;
        case NOC_REGS_NOC_ID_TRANSLATE_COL_MASK: r.xlate_col_mask = v; return;
        case NOC_REGS_NOC_ID_TRANSLATE_ROW_MASK: r.xlate_row_mask = v; return;
        case NOC_REGS_ROUTER_CFG_0: r.router_cfg[0] = v; return;
        case NOC_REGS_ROUTER_CFG_1:
            ORRERY_CHECK((v & chip->spec.nontensix_col_mask) == chip->spec.nontensix_col_mask, "router_cfg_1=0x%x", v);
            r.router_cfg[1] = v;
            return;
        case NOC_REGS_ROUTER_CFG_2: r.router_cfg[2] = v; return;
        case NOC_REGS_ROUTER_CFG_3:
            ORRERY_CHECK((v & chip->spec.nontensix_row_mask) == chip->spec.nontensix_row_mask, "router_cfg_3=0x%x", v);
            r.router_cfg[3] = v;
            return;
        default: fail("tile %u: write of NoC%u register 0x%x not modelled", id, n, off);
    }
}

uint32_t Tile::overlay_rd(uint32_t off) {
    uint32_t s = off / 0x1000;
    ORRERY_CHECK(s < ovl_remote_src.size(), "overlay stream %u", s);
    switch (off & 0xFFF) {
        case NOC_OVERLAY_STREAM_REMOTE_SRC: return ovl_remote_src[s];
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_START: return ovl_dest_buf_start[s];
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SIZE: return ovl_dest_buf_size[s];
        case NOC_OVERLAY_STREAM_PERF_CONFIG: ORRERY_CHECK(!s, "perf_config stream %u", s); return ovl_perf_config;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE: return ovl_space_available[s];
        default: fail("tile %u: overlay read 0x%x not modelled", id, off);
    }
}

void Tile::overlay_wr(uint32_t off, uint32_t v) {
    uint32_t s = off / 0x1000;
    ORRERY_CHECK(s < ovl_remote_src.size(), "overlay stream %u", s);
    switch (off & 0xFFF) {
        case NOC_OVERLAY_STREAM_REMOTE_SRC: ORRERY_CHECK(v <= 0xFFFFFF, "remote_src=0x%x", v); ovl_remote_src[s] = v; break;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_START: ovl_dest_buf_start[s] = v & 0x1FFFF; break;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SIZE:
            ovl_dest_buf_size[s] = v & 0x1FFFF;
            ovl_space_available[s] = v & 0x1FFFF;
            break;
        case NOC_OVERLAY_STREAM_REMOTE_DEST_BUF_SPACE_AVAILABLE_UPDATE:
            ORRERY_CHECK(!(v & 0x3F), "space_available_update=0x%x", v);
            ovl_space_available[s] = (ovl_space_available[s] + (v >> 6)) & 0x1FFFF;
            break;
        case NOC_OVERLAY_STREAM_PERF_CONFIG:
            ORRERY_CHECK(!s && !(v & ~1u), "perf_config stream %u = 0x%x", s, v);
            ovl_perf_config = v;
            break;
        default: fail("tile %u: overlay write 0x%x not modelled", id, off);
    }
}

namespace {
inline uint32_t trisc_thread(uint32_t rv, uint32_t tile, const char* what) {
    ORRERY_CHECK(rv >= 1 && rv <= 3, "tile %u: %s is only mapped for the TRISCs (core %u)", tile, what, rv);
    return rv - 1;
}
}  // namespace

// A DRAM tile's core (DRISC): the GDDR DMA engine's registers (gddr_dma_regs.h); the debug and NoC registers as a
// Tensix tile's (below). A stream's STATUS: has_outstanding_read (bit 4), num_reads_outstanding (bits 8-15); the
// control block's READ_STATUS: read_ready (bit 0, the queue below 255), total_read_outstanding (bits 8-15),
// WRITE_STATUS: write_ready. TRANSFER_ATTRIBUTES with transfer_start_read (bit 31) starts a read of
// transfer_size_words (bits 0-13) x 16 bytes from READ_TRANSFER_SOURCE (GDDR, the tile's channel) to
// READ_TRANSFER_DEST (L1). Writes (the other start bits) are not modelled.
Acc Tile::dram_mmio_rd32(uint32_t rv, uint32_t a, uint32_t* out, bool* handled) {
    const ChipSpec& s = chip->spec;
    const uint32_t sb = s.drisc_dma_stream_base, st = s.drisc_dma_stream_stride;
    if (st && a >= sb && a < sb + st * s.drisc_dma_streams) {
        *handled = true;
        const uint32_t k = (a - sb) / st, off = (a - sb) % st;
        if (off == 0) {
            const uint32_t n = std::min<uint32_t>(dma[k].reads, 255);
            *out = (n ? 1u << 4 : 0) | (n << 8);
        } else {
            *out = dma[k].regs[off / 4];
        }
        return Acc::Done;
    }
    if (a >= s.drisc_dma_ctrl_base && a < s.drisc_dma_ctrl_base + 0x1000) {
        *handled = true;
        const uint32_t off = a - s.drisc_dma_ctrl_base;
        uint32_t total = 0;
        for (const DmaStream& d : dma) total += d.reads;
        if (off == 0x10) *out = (total < 255 ? 1u : 0u) | (std::min<uint32_t>(total, 255) << 8);
        else if (off == 0x14) *out = 1;
        else {
            auto it = dma_ctrl.find(off);
            *out = it == dma_ctrl.end() ? 0 : it->second;
        }
        return Acc::Done;
    }
    return Acc::Done;
}

Acc Tile::dram_mmio_wr32(uint32_t rv, uint32_t a, uint32_t v, bool* handled) {
    const ChipSpec& s = chip->spec;
    const uint32_t sb = s.drisc_dma_stream_base, st = s.drisc_dma_stream_stride;
    if (st && a >= sb && a < sb + st * s.drisc_dma_streams) {
        *handled = true;
        const uint32_t k = (a - sb) / st, off = (a - sb) % st;
        dma[k].regs[off / 4] = v;
        if (off == 0x50) {  // TRANSFER_ATTRIBUTES
            ORRERY_CHECK(!(v & 0x70000000u), "DRAM tile %u: a DMA write / data / register transfer (0x%x) not modelled", id, v);
            if (v & 0x80000000u) {
                const uint32_t len = (v & 0x3FFFu) * 16;
                const uint64_t src = uint64_t(dma[k].regs[0x30 / 4]) | (uint64_t(dma[k].regs[0x34 / 4]) << 32);
                const uint32_t dst = dma[k].regs[0x38 / 4];
                ORRERY_CHECK(dst + len <= l1.size, "DRAM tile %u: a DMA read into L1 0x%x + %u", id, dst, len);
                dma[k].reads++;
                if (sim) {
                    sim->dma_read(*this, k, src, dst, len);
                } else {  // (no engine: at once)
                    std::vector<uint8_t> buf(len);
                    chip->dram[dram_chan].read(src, buf.data(), len);
                    l1.write(dst, buf.data(), len);
                    dma[k].reads--;
                }
            }
        }
        return Acc::Done;
    }
    if (a >= s.drisc_dma_ctrl_base && a < s.drisc_dma_ctrl_base + 0x1000) {
        *handled = true;
        dma_ctrl[a - s.drisc_dma_ctrl_base] = v;
        return Acc::Done;
    }
    return Acc::Done;
}

Acc Tile::mmio_rd32(uint32_t rv, uint32_t a, uint32_t* out) {
    uint64_t addr = a;
    if (kind == 'D') {
        bool handled = false;
        Acc r = dram_mmio_rd32(rv, a, out, &handled);
        if (handled) return r;
        ORRERY_CHECK((addr >= RISCV_DEBUG_REGS_BASE && addr <= RISCV_DEBUG_REGS_LIMIT) ||
                       (addr >= NOC0_REGS_BASE && addr <= NOC1_REGS_LIMIT),
                   "DRAM tile %u core %u: MMIO read at 0x%x not modelled", id, rv, a);
    }
    if (kind == 'E') {
        bool handled = false;
        Acc r = eth_mmio_rd32(rv, a, out, &handled);
        if (handled) return r;
        ORRERY_CHECK((addr >= RISCV_DEBUG_REGS_BASE && addr <= RISCV_DEBUG_REGS_LIMIT) ||
                       (addr >= NOC0_REGS_BASE && addr <= NOC1_REGS_LIMIT) ||
                       (addr >= NOC_OVERLAY_BASE && addr <= NOC_OVERLAY_LIMIT),
                   "Ethernet tile %u core %u: MMIO read at 0x%x not modelled", id, rv, a);
    }
    if (addr >= RISCV_DEBUG_REGS_BASE && addr <= RISCV_DEBUG_REGS_LIMIT) {
        *out = debug_rd(a - RISCV_DEBUG_REGS_BASE);
    } else if (addr >= NOC0_REGS_BASE && addr <= NOC0_REGS_LIMIT) {
        *out = noc_rd(0, a - NOC0_REGS_BASE);
    } else if (addr >= NOC1_REGS_BASE && addr <= NOC1_REGS_LIMIT) {
        *out = noc_rd(1, a - NOC1_REGS_BASE);
    } else if (addr >= NOC_OVERLAY_BASE && addr <= NOC_OVERLAY_LIMIT) {
        *out = overlay_rd(a - NOC_OVERLAY_BASE);
    } else if (addr >= TENSIX_REGFILE_BASE && addr <= TENSIX_REGFILE_LIMIT) {
        uint32_t off = a - TENSIX_REGFILE_BASE, t;
        if (rv == 0) {  // BRISC's window holds all three threads' GPRs
            ORRERY_CHECK(off < 0x300, "GPR offset 0x%x", off);
            t = off >> 8;
            off &= 0xFF;
        } else {
            t = trisc_thread(rv, id, "the GPR window");
        }
        ORRERY_CHECK(!(off & 3) && off < 0x100, "GPR offset 0x%x", off);
        *out = gpr[t][off / 4];
    } else if (addr >= TENSIX_PC_BUF_BASE && addr <= TENSIX_PC_BUF_LIMIT) {
        uint32_t off = a - TENSIX_PC_BUF_BASE, t = trisc_thread(rv, id, "the PC buffer");
        switch (off) {
            case TENSIX_PC_BUF_PC: return Acc::Stall;  // waits for a PC push, which nothing makes
            case TENSIX_PC_BUF_TENSIX_SYNC:  // until the thread's instructions are done
                tt.now = chip->cnow();
                if (sim ? !sim->tensix_thread_idle(id, t) : !tt.thread_empty(t)) return Acc::Stall;
                *out = 0;
                break;
            case TENSIX_PC_BUF_MOP_SYNC:
                tt.now = chip->cnow();
                if (!tt.mop_idle(t)) return Acc::Stall;
                *out = 0;
                break;
            default:
                ORRERY_CHECK(off >= TENSIX_PC_BUF_SEMAPHORE(0) && off < TENSIX_PC_BUF_SEMAPHORE(8), "PC buffer read 0x%x", off);
                *out = sem[(off - TENSIX_PC_BUF_SEMAPHORE(0)) / 4];
        }
    } else if (addr >= TENSIX_MAILBOX0_BASE && addr <= TENSIX_MAILBOX3_LIMIT) {
        uint32_t inst = (a - TENSIX_MAILBOX0_BASE) / 0x1000;
        ORRERY_CHECK(!(a & 0xFFF) || (a & 0xFFF) == 4, "mailbox offset 0x%x", a & 0xFFF);
        ORRERY_CHECK(rv < 4, "NCRISC cannot use the mailboxes");
        if (a & 0xFFF) {  // (+4: mailbox_not_empty's register, 1 if any word waits (device: 1 with 5 waiting); no pop)
            *out = mailbox_n[inst][rv] ? 1 : 0;
            return Acc::Done;
        }
        if (!mailbox_n[inst][rv]) return Acc::Stall;
        *out = mailbox_data[inst][rv][mailbox_head[inst][rv]];
        mailbox_head[inst][rv] = (mailbox_head[inst][rv] + 1) & 7;
        mailbox_n[inst][rv]--;
        if (sim) sim->mmio_written(id, a);  // the writer may be waiting for room
    } else if (addr >= TENSIX_CFG_BASE && addr <= TENSIX_CFG_LIMIT) {
        ORRERY_CHECK(rv < 4, "TENSIX_CFG is unmapped for NCRISC and the NoC");
        *out = tcfg[(a - TENSIX_CFG_BASE) / 4];
    } else {
        fail("tile %u core %u: MMIO read at 0x%x not modelled", id, rv, a);
    }
    return Acc::Done;
}

Acc Tile::mmio_wr32(uint32_t rv, uint32_t a, uint32_t v) {
    uint64_t addr = a;
    if (kind == 'D') {
        bool handled = false;
        Acc r = dram_mmio_wr32(rv, a, v, &handled);
        if (handled) {
            if (r == Acc::Done && sim) sim->mmio_written(id, a);
            return r;
        }
        ORRERY_CHECK((addr >= RISCV_DEBUG_REGS_BASE && addr <= RISCV_DEBUG_REGS_LIMIT) ||
                       (addr >= NOC0_REGS_BASE && addr <= NOC1_REGS_LIMIT),
                   "DRAM tile %u core %u: MMIO write at 0x%x = 0x%x not modelled", id, rv, a, v);
    }
    if (kind == 'E') {
        bool handled = false;
        Acc r = eth_mmio_wr32(rv, a, v, &handled);
        if (handled) {
            if (r == Acc::Done && sim) sim->mmio_written(id, a);
            return r;
        }
        ORRERY_CHECK((addr >= RISCV_DEBUG_REGS_BASE && addr <= RISCV_DEBUG_REGS_LIMIT) ||
                       (addr >= NOC0_REGS_BASE && addr <= NOC1_REGS_LIMIT) ||
                       (addr >= NOC_OVERLAY_BASE && addr <= NOC_OVERLAY_LIMIT),
                   "Ethernet tile %u core %u: MMIO write at 0x%x = 0x%x not modelled", id, rv, a, v);
    }
    if (addr >= RISCV_TDMA_REGS_BASE && addr <= RISCV_TDMA_REGS_LIMIT) {
        ORRERY_CHECK(a - RISCV_TDMA_REGS_BASE == RISCV_TDMA_REGS_CLK_GATE_EN, "TDMA register write 0x%x", a);
    } else if (addr >= RISCV_DEBUG_REGS_BASE && addr <= RISCV_DEBUG_REGS_LIMIT) {
        debug_wr(a - RISCV_DEBUG_REGS_BASE, v);
    } else if (addr >= NOC0_REGS_BASE && addr <= NOC0_REGS_LIMIT) {
        noc_wr(0, a - NOC0_REGS_BASE, v);
    } else if (addr >= NOC1_REGS_BASE && addr <= NOC1_REGS_LIMIT) {
        noc_wr(1, a - NOC1_REGS_BASE, v);
    } else if (addr >= NOC_OVERLAY_BASE && addr <= NOC_OVERLAY_LIMIT) {
        overlay_wr(a - NOC_OVERLAY_BASE, v);
    } else if (addr >= TENSIX_MOP_CFG_BASE && addr <= TENSIX_MOP_CFG_LIMIT) {
        uint32_t t = trisc_thread(rv, id, "MOP config"), off = a - TENSIX_MOP_CFG_BASE;
        ORRERY_CHECK(!(off & 3) && off / 4 < 9, "MOP config offset 0x%x", off);
        tt.th_[t].mop_cfg[off / 4] = v;
    } else if (addr >= TENSIX_REGFILE_BASE && addr <= TENSIX_REGFILE_LIMIT) {
        uint32_t off = a - TENSIX_REGFILE_BASE;
        ORRERY_CHECK(rv != 0 || off < 0x100, "BRISC write to thread %u GPRs not modelled", off >> 8);
        uint32_t t = rv == 0 ? 0 : trisc_thread(rv, id, "the GPR window");
        ORRERY_CHECK(!(off & 3) && off < 0x100, "GPR offset 0x%x", off);
        gpr[t][off / 4] = v;
    } else if (addr >= TENSIX_INST_BASE && addr <= TENSIX_INST2_LIMIT) {
        uint32_t aperture = (a - TENSIX_INST_BASE) / 0x10000;
        ORRERY_CHECK(!(a & 0xFFFF) && aperture < 3, "Tensix instruction window 0x%x", a);
        bool bypass = rv == 0;
        uint32_t t = bypass ? aperture : trisc_thread(rv, id, "the instruction window");
        ORRERY_CHECK(bypass || !aperture, "TENSIX_INST%u is only mapped for BRISC", aperture);
        tt.now = chip->cnow();
        if (sim && sim->H().push_fits) sim->H().push_fits = false;  // (order_push found it fits)
        else if (!tt.can_push(t, bypass)) return Acc::Stall;
        tt.pusher = id * 5 + rv;
        tt.push(t, v, bypass);
        if (sim) sim->tensix_pushed(id, t);
    } else if (addr >= TENSIX_PC_BUF_BASE && addr <= TENSIX_PC_BUF_LIMIT) {
        uint32_t off = a - TENSIX_PC_BUF_BASE;
        trisc_thread(rv, id, "the PC buffer");
        if (off == TENSIX_PC_BUF_TENSIX_SYNC || off == TENSIX_PC_BUF_MOP_SYNC) return Acc::Done;
        ORRERY_CHECK(off >= TENSIX_PC_BUF_SEMAPHORE(0) && off < TENSIX_PC_BUF_SEMAPHORE(8), "PC buffer write 0x%x", off);
        uint8_t& s = sem[(off - TENSIX_PC_BUF_SEMAPHORE(0)) / 4];
        if (v == 1) {
            ORRERY_CHECK(s, "Tensix semaphore underflow");
            s--;
        } else {
            ORRERY_CHECK(!v, "Tensix semaphore write 0x%x", v);
            ORRERY_CHECK(s < 15, "Tensix semaphore overflow");
            s++;
        }
    } else if (addr >= TENSIX_MAILBOX0_BASE && addr <= TENSIX_MAILBOX3_LIMIT) {
        uint32_t inst = (a - TENSIX_MAILBOX0_BASE) / 0x1000;
        ORRERY_CHECK(!(a & 0xFFF), "mailbox offset 0x%x", a & 0xFFF);
        ORRERY_CHECK(rv < 4, "NCRISC cannot use the mailboxes");
        const uint32_t depth = sim ? std::clamp<uint32_t>(sim->tm.mailbox_depth, 1, 8) : 1;
        if (mailbox_n[rv][inst] >= depth) {
            mailbox_blocked[rv] = uint8_t(inst + 1);
            return Acc::Stall;
        }
        mailbox_blocked[rv] = 0;
        mailbox_data[rv][inst][(mailbox_head[rv][inst] + mailbox_n[rv][inst]) & 7] = v;
        mailbox_n[rv][inst]++;
    } else if (addr >= TENSIX_CFG_BASE && addr <= TENSIX_CFG_LIMIT) {
        ORRERY_CHECK(rv < 4, "TENSIX_CFG is unmapped for NCRISC and the NoC");
        tcfg[(a - TENSIX_CFG_BASE) / 4] = v;
    } else {
        fail("tile %u core %u: MMIO write at 0x%x not modelled", id, rv, a);
    }
    if (sim) sim->mmio_written(id, a);
    return Acc::Done;
}

}  // namespace orrery
