// SPDX-License-Identifier: Apache-2.0
// orrery: the host's writes at a given time, as one event (orrery's own): a dispatcher's launch of
// the next program (its kernel config, launch message, go) when the previous one is done, the data that steers a
// program's control (the capture's snapshots), and the payload ranges of the program's circular buffers.
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "chip.h"
#include "orrery.h"
#include "sim.h"

namespace orrery {

// Images shared by every chip of the process (a program's kernel binaries): a host write blob names one by its id in
// place of the bytes, so the many launches of a sequence do not each carry (and hold) their own copy.
namespace {
std::mutex g_images_mu;
std::vector<std::shared_ptr<const std::vector<uint8_t>>> g_images;
}  // namespace

uint32_t host_image_add(const uint8_t* p, uint32_t n) {
    auto img = std::make_shared<const std::vector<uint8_t>>(p, p + n);
    std::lock_guard<std::mutex> lock(g_images_mu);
    g_images.push_back(std::move(img));
    return uint32_t(g_images.size() - 1);
}

size_t host_image_size(uint32_t id) {
    std::lock_guard<std::mutex> lock(g_images_mu);
    ORRERY_CHECK(id < g_images.size() && g_images[id], "host write blob: image %u", id);
    return g_images[id]->size();
}

void host_images_clear() {
    std::lock_guard<std::mutex> lock(g_images_mu);
    g_images.clear();
}

static std::shared_ptr<const std::vector<uint8_t>> host_image(uint32_t id) {
    std::lock_guard<std::mutex> lock(g_images_mu);
    ORRERY_CHECK(id < g_images.size() && g_images[id], "host write blob: image %u", id);
    return g_images[id];
}

void Sim::host_at(uint64_t t, std::vector<uint8_t> blob) {
    uint32_t e = new_effect();
    Effect& ef = effects_[e];
    ef.kind = Effect::HostWrite;
    ef.tile = 0;
    ef.data = std::move(blob);
    // (its key: the host's own scope and count, the same whatever runs around it)
    const uint32_t scope = uint32_t(chip.tiles.size()) + 1;
    ef.key = (uint64_t(scope) << 40) | ecount_[scope]++;
    schedule_effect(t, e);
}

void Sim::host_apply(uint32_t e) {
    Effect& ef = effects_[e];
    H().cause = 5u << 28;  // (apply_effect has set the time of the effect)
    cnow_set(H().now);
    if (on_host_blob) on_host_blob(ef.data.data(), ef.data.size());
    host_blob_apply(ef.data.data(), ef.data.size());
    std::vector<uint8_t>().swap(ef.data);  // (a launch's blob: not kept in the effect's slot when it is reused)
    free_effect(e);
}

void Sim::host_blob_apply(const uint8_t* p, size_t size) {
    const uint8_t* end = p + size;
    auto u32 = [&]() {
        ORRERY_CHECK(p + 4 <= end, "host write blob: truncated");
        uint32_t v;
        memcpy(&v, p, 4);
        p += 4;
        return v;
    };
    // payload ranges: the tiles listed get exactly these
    const uint32_t n_ranges = u32();
    std::vector<uint32_t> cleared;
    for (uint32_t i = 0; i < n_ranges; i++) {
        const uint32_t tile = u32(), lo = u32(), hi = u32();
        ORRERY_CHECK(tile < chip.tiles.size(), "host write blob: tile %u", tile);
        if (std::find(cleared.begin(), cleared.end(), tile) == cleared.end()) {
            payload_[tile].clear();
            psem_own_[tile].clear();  // (the diagnostics' owner words: this launch's, from its marker ranges)
            cleared.push_back(tile);
        }
        if (hi > lo) add_payload_range(tile, lo, hi);
    }
    for (uint32_t t : cleared) diag_cb_region(t);  // (the diagnostics' CB check: the tile's program's CBs)
    diag_host_ = true;  // (the host's writes: not a kernel's, for the CB check)
    struct Reset {
        bool& f;
        ~Reset() { f = false; }
    } reset{diag_host_};
    while (p < end) {
        const uint32_t tile0 = u32(), addr = u32();
        if (tile0 & 0x40000000u) {  // a shared image (host_image_add) by its id
            const uint32_t tile = tile0 & 0x3FFFFFFFu;
            ORRERY_CHECK(tile < chip.tiles.size(), "host write blob: tile %u", tile);
            auto img = host_image(u32());
            chip.tiles[tile]->l1.write(addr, img->data(), uint32_t(img->size()));
            l1_written(tile, addr, uint32_t(img->size()));
            continue;
        }
        // (0x20000000 | tile: an L1 write to any core at the program's go, with the DRAM writes, the program's cores or
        // not: host_blob_filter / HostBlobIndex take it as they take those; orrery.fill's L1 picks)
        const uint32_t tile = tile0 & ~kHostAnyTile, len = u32();
        ORRERY_CHECK(p + len <= end, "host write blob: truncated data");
        if (tile & 0x80000000u) {
            const uint32_t ch = tile & 0xFFFF;
            ORRERY_CHECK(ch < chip.dram.size(), "host write blob: DRAM channel %u", ch);
            chip.dram[ch].write(addr, p, len);
        } else {
            ORRERY_CHECK(tile < chip.tiles.size(), "host write blob: tile %u", tile);
            chip.tiles[tile]->l1.write(addr, p, len);
            l1_written(tile, addr, len);
        }
        p += len;
    }
}

// The records of a host write blob for the listed tiles only (their payload ranges and writes; DRAM writes dropped).
std::vector<uint8_t> host_blob_filter(const std::vector<uint8_t>& blob, const std::vector<uint8_t>& want, bool dram) {
    std::vector<uint8_t> out;
    const uint8_t* p = blob.data();
    const uint8_t* end = p + blob.size();
    auto u32 = [&]() {
        ORRERY_CHECK(p + 4 <= end, "host write blob: truncated");
        uint32_t v;
        memcpy(&v, p, 4);
        p += 4;
        return v;
    };
    out.reserve(blob.size());
    auto put = [&](uint32_t v) { out.insert(out.end(), (const uint8_t*)&v, (const uint8_t*)&v + 4); };
    auto in = [&](uint32_t t) { return t < want.size() && want[t]; };
    const uint32_t n_ranges = u32();
    std::vector<uint32_t> r;
    for (uint32_t i = 0; i < n_ranges; i++) {
        const uint32_t tile = u32(), lo = u32(), hi = u32();
        if (in(tile)) r.insert(r.end(), {tile, lo, hi});
    }
    put(uint32_t(r.size() / 3));
    for (uint32_t v : r) put(v);
    while (p < end) {
        const uint32_t tile0 = u32(), addr = u32();
        if (tile0 & 0x40000000u) {
            const uint32_t id = u32();
            if (in(tile0 & 0x3FFFFFFFu)) put(tile0), put(addr), put(id);
            continue;
        }
        const uint32_t len = u32();
        ORRERY_CHECK(p + len <= end, "host write blob: truncated data");
        if ((tile0 & (0x80000000u | kHostAnyTile)) ? dram : in(tile0)) {
            put(tile0), put(addr), put(len);
            out.insert(out.end(), p, p + len);
        }
        p += len;
    }
    return out;
}

void HostBlobIndex::build(const std::vector<uint8_t>& blob, size_t tiles) {
    built = true;
    ranges.assign(tiles, {});
    recs.assign(tiles, {});
    dram.clear();
    const uint8_t* const b = blob.data();
    const uint8_t* p = b;
    const uint8_t* end = p + blob.size();
    auto u32 = [&]() {
        ORRERY_CHECK(p + 4 <= end, "host write blob: truncated");
        uint32_t v;
        memcpy(&v, p, 4);
        p += 4;
        return v;
    };
    const uint32_t n_ranges = u32();
    for (uint32_t i = 0; i < n_ranges; i++) {
        const uint32_t at = uint32_t(p - b), tile = u32();
        u32(), u32();
        if (tile < tiles) ranges[tile].push_back(at);
    }
    while (p < end) {
        const uint32_t at = uint32_t(p - b), tile0 = u32();
        u32();
        if (tile0 & 0x40000000u) {
            u32();
            if ((tile0 & 0x3FFFFFFFu) < tiles) recs[tile0 & 0x3FFFFFFFu].push_back({at, 12});
            continue;
        }
        const uint32_t len = u32();
        ORRERY_CHECK(p + len <= end, "host write blob: truncated data");
        p += len;
        if (tile0 & (0x80000000u | kHostAnyTile)) dram.push_back({at, 12 + len});
        else if (tile0 < tiles) recs[tile0].push_back({at, 12 + len});
    }
}

std::vector<uint8_t> host_blob_filter(const std::vector<uint8_t>& blob, const HostBlobIndex& idx,
                                      const std::vector<uint8_t>& want, bool dram) {
    ORRERY_CHECK(idx.built, "host write blob index: not built");
    // (the wanted tiles' records back in the blob's order: by offset)
    std::vector<uint32_t> rg;
    std::vector<std::pair<uint32_t, uint32_t>> rc;
    const size_t nt = std::min(want.size(), idx.ranges.size());
    for (size_t t = 0; t < nt; t++)
        if (want[t]) {
            rg.insert(rg.end(), idx.ranges[t].begin(), idx.ranges[t].end());
            rc.insert(rc.end(), idx.recs[t].begin(), idx.recs[t].end());
        }
    if (dram) rc.insert(rc.end(), idx.dram.begin(), idx.dram.end());
    std::sort(rg.begin(), rg.end());
    std::sort(rc.begin(), rc.end());
    size_t n = 4 + 12 * rg.size();
    for (const auto& r : rc) n += r.second;
    std::vector<uint8_t> out(n);
    uint8_t* o = out.data();
    const uint32_t nr = uint32_t(rg.size());
    memcpy(o, &nr, 4), o += 4;
    for (uint32_t at : rg) memcpy(o, blob.data() + at, 12), o += 12;
    for (const auto& r : rc) memcpy(o, blob.data() + r.first, r.second), o += r.second;
    static const bool chk = getenv("ORRERY_CHECK_BLOB_INDEX") != nullptr;  // (test: the same bytes as by parsing)
    if (chk) ORRERY_CHECK(out == host_blob_filter(blob, want, dram), "host write blob index: differs");
    return out;
}

std::vector<uint8_t> host_blob_filter_one(const std::vector<uint8_t>& blob, const HostBlobIndex& idx, uint32_t tile) {
    ORRERY_CHECK(tile < idx.ranges.size(), "host write blob index: tile %u", tile);
    const auto& rg = idx.ranges[tile];
    const auto& rc = idx.recs[tile];
    size_t n = 4 + 12 * rg.size();
    for (const auto& r : rc) n += r.second;
    std::vector<uint8_t> out(n);
    uint8_t* o = out.data();
    const uint32_t nr = uint32_t(rg.size());
    memcpy(o, &nr, 4), o += 4;
    for (uint32_t at : rg) memcpy(o, blob.data() + at, 12), o += 12;
    for (const auto& r : rc) memcpy(o, blob.data() + r.first, r.second), o += r.second;
    static const bool chk = getenv("ORRERY_CHECK_BLOB_INDEX") != nullptr;
    if (chk) {
        std::vector<uint8_t> one(idx.ranges.size(), 0);
        one[tile] = 1;
        ORRERY_CHECK(out == host_blob_filter(blob, one), "host write blob index: differs (one tile)");
    }
    return out;
}

}  // namespace orrery
