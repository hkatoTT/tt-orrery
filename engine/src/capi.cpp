// SPDX-License-Identifier: Apache-2.0
// orrery: the C interface the Python carrier (orrery/carrier.py) loads with ctypes.
// Every call returns 0 on success; on a failure the message is kept for orrery_last_error().
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <array>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <string>

#include "chip.h"
#include "orrery.h"
#include "sim.h"
#include "system.h"
#include "tensix_isa.h"

using namespace orrery;

#if (defined(__linux__) && defined(__x86_64__)) || (defined(__APPLE__) && defined(__aarch64__))
// A sampling profiler for hosts that allow no other one (Linux with perf_event_paranoid 4): ORRERY_PROF=<file> at load
// starts ITIMER_PROF (every ORRERY_PROF_US microseconds of the process's CPU, default 1000); each signal records the
// interrupted pc and, through the frame pointer, its caller's return address (meaningful in a build with
// -fno-omit-frame-pointer). At exit the samples go to <file> as "pc caller" offsets from this library's base
// ("-" for a pc outside it), to be named from the library's symbols. Off (no ORRERY_PROF): nothing is installed.
// (macOS arm64 too: the pc's own line, which sample(1) does not give, from a build that keeps its LTO object for
// atos. arm64 keeps frame pointers; the caller is the frame's saved lr.)
#include <csignal>
#include <dlfcn.h>
#include <sys/time.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/ucontext.h>
#include <thread>
#include <unistd.h>
#else
#include <ucontext.h>
#endif
namespace {
struct Sampler {
    static constexpr uint32_t kMax = 1u << 22;
    std::unique_ptr<uint64_t[]> buf;
    std::atomic<uint32_t> n{0};
    std::string path;
    uintptr_t base = 0, end = ~uintptr_t(0);
    static void on_sig(int, siginfo_t*, void* ctx) {
        Sampler& s = get();
        const ucontext_t* uc = (const ucontext_t*)ctx;
#if defined(__APPLE__)
        const uintptr_t pc = uintptr_t(uc->uc_mcontext->__ss.__pc);
        const uintptr_t fp = uintptr_t(uc->uc_mcontext->__ss.__fp);
        // (a leaf that keeps no frame: its caller is in lr; a pc in a frameless leaf is told apart only by the
        // frame's own saved lr, so the leaf's lr is recorded when the frame pointer looks unset)
#else
        const uintptr_t pc = uintptr_t(uc->uc_mcontext.gregs[REG_RIP]);
        const uintptr_t fp = uintptr_t(uc->uc_mcontext.gregs[REG_RBP]);
#endif
        uintptr_t caller = 0;
        // (the frame pointer only when it points into this thread's stack above the handler's frame: a build
        // without frame pointers leaves anything in it)
        const uintptr_t sp = uintptr_t(&caller);
#if defined(__APPLE__)
        if (!(fp & 7) && fp > sp && fp - sp < (uintptr_t(1) << 20)) {  // (arm64 macOS keeps frame pointers)
#else
        if (pc >= s.base && pc < s.end && !(fp & 7) && fp > sp && fp - sp < (uintptr_t(1) << 20)) {
#endif
            caller = *(const uintptr_t*)(fp + 8);
#if defined(__APPLE__)
            // (outside the library, e.g. malloc: walk up to the first frame in the library, a few at most)
            uintptr_t f2 = fp;
            const bool in_lib = pc >= s.base && pc < s.end;
            for (int d = 0; d < 6 && !in_lib; d++) {
                if ((caller & 0x0000FFFFFFFFFFFFull) >= s.base && (caller & 0x0000FFFFFFFFFFFFull) < s.base + (uintptr_t(1) << 30)) break;
                const uintptr_t nf = *(const uintptr_t*)f2;
                if ((nf & 7) || nf <= f2 || nf - sp >= (uintptr_t(1) << 20)) break;
                f2 = nf;
                caller = *(const uintptr_t*)(f2 + 8);
            }
            caller &= 0x0000FFFFFFFFFFFFull;  // (pointer authentication bits off)
#endif
        }
        const uint32_t i = s.n.fetch_add(1, std::memory_order_relaxed);
        if (i < kMax) s.buf[2 * i] = pc, s.buf[2 * i + 1] = caller;
    }
    static Sampler& get() {
        static Sampler s;
        return s;
    }
#if defined(__APPLE__)
    // ORRERY_PROF_MACH=1 (macOS): a sampler thread suspends each running thread of the process every ORRERY_PROF_US and
    // reads its pc and caller (thread_get_state), as sample(1) does: no signal, so no bias from where macOS delivers
    // ITIMER_PROF's SIGPROF (its line weights are skewed). Only threads running at that
    // moment are sampled (the process's CPU, as ITIMER_PROF counts).
    std::thread mach_thr;
    std::atomic<bool> mach_stop{false};
    void mach_loop(long period_us) {
        const thread_act_t self = mach_thread_self();
        while (!mach_stop.load(std::memory_order_relaxed)) {
            usleep(useconds_t(period_us));
            thread_act_array_t th = nullptr;
            mach_msg_type_number_t nt = 0;
            if (task_threads(mach_task_self(), &th, &nt) != KERN_SUCCESS) continue;
            for (mach_msg_type_number_t k = 0; k < nt; k++) {
                if (th[k] != self) {
                    thread_basic_info_data_t bi;
                    mach_msg_type_number_t bc = THREAD_BASIC_INFO_COUNT;
                    if (thread_info(th[k], THREAD_BASIC_INFO, (thread_info_t)&bi, &bc) == KERN_SUCCESS &&
                        bi.run_state == TH_STATE_RUNNING && thread_suspend(th[k]) == KERN_SUCCESS) {
                        arm_thread_state64_t st;
                        mach_msg_type_number_t sc = ARM_THREAD_STATE64_COUNT;
                        if (thread_get_state(th[k], ARM_THREAD_STATE64, (thread_state_t)&st, &sc) == KERN_SUCCESS) {
                            const uintptr_t pc = uintptr_t(arm_thread_state64_get_pc(st)) & 0x0000FFFFFFFFFFFFull;
                            const uintptr_t fp = uintptr_t(arm_thread_state64_get_fp(st));
                            uintptr_t caller = 0;
                            if (fp && !(fp & 7)) {
                                vm_size_t got = 0;
                                uint64_t two[2];
                                if (vm_read_overwrite(mach_task_self(), fp, sizeof two, (vm_address_t)two, &got) == KERN_SUCCESS)
                                    caller = uintptr_t(two[1]) & 0x0000FFFFFFFFFFFFull;
                            }
                            const uint32_t i = n.fetch_add(1, std::memory_order_relaxed);
                            if (i < kMax) buf[2 * i] = pc, buf[2 * i + 1] = caller;
                        }
                        thread_resume(th[k]);
                    }
                }
                mach_port_deallocate(mach_task_self(), th[k]);
            }
            vm_deallocate(mach_task_self(), (vm_address_t)th, nt * sizeof(thread_act_t));
        }
        mach_port_deallocate(mach_task_self(), self);
    }
#endif
    void start(const char* file) {
        path = file;
        buf.reset(new uint64_t[2 * size_t(kMax)]);
        Dl_info di;
        if (dladdr((void*)&Sampler::on_sig, &di)) base = uintptr_t(di.dli_fbase);
#if defined(__APPLE__)
        if (const char* m = getenv("ORRERY_PROF_MACH"); m && atoi(m)) {
            const char* us = getenv("ORRERY_PROF_US");
            const long period = us ? atol(us) : 1000;
            mach_thr = std::thread([this, period] { mach_loop(period); });
            return;
        }
#endif
        struct sigaction sa = {};
        sa.sa_sigaction = &Sampler::on_sig;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigaction(SIGPROF, &sa, nullptr);
        const char* us = getenv("ORRERY_PROF_US");
        const long period = us ? atol(us) : 1000;
        itimerval it = {};
        it.it_interval.tv_usec = decltype(it.it_interval.tv_usec)(period);
        it.it_value = it.it_interval;
        setitimer(ITIMER_PROF, &it, nullptr);
    }
    ~Sampler() {
        if (path.empty()) return;
#if defined(__APPLE__)
        if (mach_thr.joinable()) {
            mach_stop = true;
            mach_thr.join();
        }
#endif
        itimerval off = {};
        setitimer(ITIMER_PROF, &off, nullptr);
        FILE* f = fopen(path.c_str(), "w");
        if (!f) return;
        const uint32_t m = std::min(n.load(), kMax);
        fprintf(f, "# base 0x%lx samples %u\n", (unsigned long)base, m);
        for (uint32_t i = 0; i < m; i++) {
            const uintptr_t pc = buf[2 * i], c = buf[2 * i + 1];
            if (pc >= base && pc - base < (uintptr_t(1) << 30)) {
                fprintf(f, "%lx %lx\n", (unsigned long)(pc - base), c >= base && c - base < (uintptr_t(1) << 30) ? (unsigned long)(c - base) : 0ul);
            } else {
                // (outside the library: the image and the nearest symbol, for the tally of where else the time goes)
                Dl_info di;
                const char* img = "?";
                const char* sym = "?";
                if (pc && dladdr((void*)pc, &di)) {
                    if (di.dli_fname) img = strrchr(di.dli_fname, '/') ? strrchr(di.dli_fname, '/') + 1 : di.dli_fname;
                    if (di.dli_sname) sym = di.dli_sname;
                }
                fprintf(f, "- %lx %s %s\n", c >= base && c - base < (uintptr_t(1) << 30) ? (unsigned long)(c - base) : 0ul, img, sym);
            }
        }
        fclose(f);
    }
};
struct SamplerInit {
    SamplerInit() {
        if (const char* p = getenv("ORRERY_PROF")) Sampler::get().start(p);
    }
} g_sampler_init;
}  // namespace
#endif

namespace {
thread_local std::string g_err;

template <class F>
int guard(F&& f) {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        g_err = e.what();
        return -1;
    }
}

struct Run {
    std::unique_ptr<Chip> chip;
    std::unique_ptr<Sim> sim;
    Timing tm;
    // done detection: the run stops once every listed (tile, address) holds the value under the mask
    std::vector<std::pair<uint32_t, uint32_t>> done_at;
    std::vector<uint64_t> done_t;  // when each was seen done
    uint32_t done_mask = 0, done_value = 0;
    // a dispatcher (many chips): programs launched one after another, each `gap` cycles after
    // the previous one's last core is DONE (its go word's top byte 0), as one host write (host.cpp)
    struct Launch {
        std::vector<uint8_t> blob;
        std::vector<uint32_t> cores;
        uint32_t go = 0;
        uint64_t gap = 0;
        int64_t tag = 0;
        // the kernel config ring's stall (orrery_dispatch_wait): the dispatcher writes this program's config only once
        // the program `ago` launches back is done, taking `w` cycles (0: no such wait)
        uint32_t ago = 0;
        uint64_t w = 0;
        // dispatch_preload (orrery_dispatch_pre): the launch messages and kernel config (a host write blob, its launch
        // messages with the preload flag), where the launch message is, and the program's kernel groups
        std::vector<uint8_t> pre;
        HostBlobIndex pre_idx;  // (by tile: a finishing core's part, Run::done_write)
        uint32_t launch_addr = 0, groups = 1;
        bool has_pre = false;
        uint64_t pre_extra = 0;  // (orrery_dispatch_pre_extra: the dispatcher's write's more cycles, dispatch_w_bin)
        uint32_t rta = ~0u;  // (orrery_dispatch_pre_rta: its cores with runtime args of their own; ~0: not given)
        // (orrery_dispatch_host_gap: the host enqueued it only this long after the previous program's last DONE, an eager
        // op behind a host sync or read; its config is not written ahead, the dispatcher writes it from then; 0: none)
        uint64_t host_gap = 0;
        // the L1 the pre blob writes but the launch message (its kernel config): (address, bytes, the shared image's
        // id or ~0 for other data), each once
        std::vector<std::array<uint32_t, 3>> cfg;
        // the snapshot records of `blob` (not its go words): (target: a tile, or 0x80000000 | a DRAM channel; address;
        // bytes; the record's offset in blob; 1 once a remote write hit it), and per record the byte ranges remote writes
        // put there while it waited (absolute addresses): Run::remote_write
        std::vector<std::array<uint32_t, 5>> snaps;
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> snap_skip;
        bool snaps_early = false;  // some hit: launch_next leaves those bytes out of blob
    };
    std::deque<Launch> dq;
    // Snapshots against the fabric. A program's snapshot (the device's small buffers before
    // its enqueue, while no chip ran it) is written at its go; data another chip sends for that program may land before
    // the go (the chips do not keep step: e.g. the MoE experts op's H1 routing tiles), and the go would put the device's older
    // bytes over it. So the bytes a NoC write from an Ethernet tile puts where a queued program's snapshot records are
    // stay: those records are written at their go without them. Only the next program to go is looked at (the one
    // just launched, until its go; else the queue's first): which later programs are queued when a write lands depends
    // on when the caller tops the queue up (orrery_system_dispatch_low's stops), and the answer must not (the same input,
    // the same values, whatever the threads or the machine); with low >= 2 the next program is always queued. (Looking
    // at every queued program's records made the values differ from one machine to another.) ORRERY_SNAP_EARLY=0:
    // the cases only counted (ORRERY_SNAP_EARLY_LOG=<file>: a line a record hit, either way). (The next program's records'
    // 4 KB pages are counted, so that a write elsewhere costs one lookup a page; not for ORRERY_TILE_GROUPS > 1.)
    std::unordered_map<uint64_t, uint32_t> snap_pages;
    int snap_mode = -1;
    uint64_t snap_hits = 0, snap_recs = 0;
    static uint64_t snap_key(uint32_t target, uint32_t page) { return (uint64_t(target) << 32) | page; }
    static void parse_snaps(Launch& l) {
        const uint8_t* b = l.blob.data();
        const size_t size = l.blob.size();
        auto u32 = [&](size_t at) {
            uint32_t v;
            memcpy(&v, b + at, 4);
            return v;
        };
        if (size < 4) return;
        size_t o = 4 + 12 * size_t(u32(0));
        while (o + 8 <= size) {
            const uint32_t tile0 = u32(o), addr = u32(o + 4);
            if (tile0 & 0x40000000u) {  // (a shared image by its id: none in a go blob)
                o += 12;
                continue;
            }
            const uint32_t len = u32(o + 8);
            const bool go_word = !(tile0 & 0x80000000u) && addr == l.go && len == 4;
            if (!go_word && len) l.snaps.push_back({tile0, addr, len, uint32_t(o), 0});
            o += 12 + size_t(len);
        }
    }
    void snap_pages_of(const std::array<uint32_t, 5>& s, int d) {
        for (uint32_t pg = s[1] >> 12; pg <= (s[1] + s[2] - 1) >> 12; pg++) {
            const uint64_t k = snap_key(s[0], pg);
            if (d > 0) {
                snap_pages[k]++;
            } else if (auto it = snap_pages.find(k); it != snap_pages.end() && --it->second == 0) {
                snap_pages.erase(it);
            }
        }
    }
    void snap_index(const Launch& l, int d) {
        for (const auto& s : l.snaps) snap_pages_of(s, d);
    }
    // (the program just launched, until its go: its records' pages; a remote write there in that window is written
    // again right after the go's records, as the device has it)
    std::unordered_set<uint64_t> cur_pages;
    void remote_write(uint32_t coord, uint64_t addr, uint32_t n, const uint8_t* data) {
        if ((snap_pages.empty() && cur_pages.empty()) || !n) return;
        uint64_t off;
        if (chip->drisc_l1(coord, addr, &off)) return;
        const auto [kind, id] = chip->coord_kind(coord);
        uint32_t target;
        if (kind == 'D') {
            target = 0x80000000u | id;
        } else if (kind == 'T' || kind == 'E') {
            if (addr >= chip->tiles[id]->l1.size) return;
            target = id;
        } else {
            return;
        }
        const uint32_t a = uint32_t(addr);
        if (!cur_pages.empty()) {
            const uint64_t now = sim->t_cur_time_eth();
            if (now >= cur_go_t) {
                cur_pages.clear();
            } else {
                bool in_cur = false;
                for (uint32_t pg = a >> 12; pg <= (a + n - 1) >> 12 && !in_cur; pg++) in_cur = cur_pages.count(snap_key(target, pg)) != 0;
                for (const auto& s : cur.snaps) {
                    if (!in_cur) break;
                    if (s[0] != target || !(s[1] < a + n && a < s[1] + s[2])) continue;
                    const uint32_t lo = std::max(a, s[1]), up = std::min(a + n, s[1] + s[2]);
                    std::vector<uint8_t> blob(16 + (up - lo), 0);
                    const uint32_t hdr[4] = {0u, target, lo, up - lo};
                    memcpy(blob.data(), hdr, 16);
                    if (data) memcpy(blob.data() + 16, data + (lo - a), up - lo);
                    // (right after the go's records there; not sooner than the engine's lookahead from this write: Sim::push)
                    const uint64_t at = std::max(now + look(), cur_go_t + ((target & 0x80000000u) || target >= go_off.size() ? 0 : go_off[target]));
                    sim->host_at(at, std::move(blob));
                    snap_hits++, snap_recs++;
                    static FILE* lg2 = getenv("ORRERY_SNAP_EARLY_LOG") ? fopen(getenv("ORRERY_SNAP_EARLY_LOG"), "a") : nullptr;
                    if (lg2) {
                        fprintf(lg2, "%p tag %lld target %#x addr %#x len %u remote %#x+%u t %llu mode %d (before its go)\n", (void*)this,
                                (long long)cur.tag, target, s[1], s[2], a, n, (unsigned long long)now, snap_mode);
                        fflush(lg2);
                    }
                }
            }
        }
        if (snap_pages.empty()) return;
        bool any = false;
        for (uint32_t pg = a >> 12; pg <= (a + n - 1) >> 12 && !any; pg++) any = snap_pages.count(snap_key(target, pg)) != 0;
        if (!any) return;
        snap_hits++;
        static FILE* lg = getenv("ORRERY_SNAP_EARLY_LOG") ? fopen(getenv("ORRERY_SNAP_EARLY_LOG"), "a") : nullptr;
        for (auto& l : dq) {
            if (&l != &dq.front()) break;  // (the next program to go only: the comment above)
            for (auto& s : l.snaps) {
                if (s[0] != target || !(s[1] < a + n && a < s[1] + s[2])) continue;
                if (!s[4]) snap_recs++;
                if (lg && !s[4]) {
                    fprintf(lg, "%p tag %lld target %#x addr %#x len %u remote %#x+%u t %llu mode %d\n", (void*)this,
                            (long long)l.tag, target, s[1], s[2], a, n, (unsigned long long)sim->t_cur_time_eth(), snap_mode);
                    fflush(lg);
                }
                if (snap_mode == 0) {
                    s[4] = 1;
                    continue;
                }
                const size_t i = size_t(&s - l.snaps.data());
                if (l.snap_skip.size() < l.snaps.size()) l.snap_skip.resize(l.snaps.size());
                l.snap_skip[i].push_back({std::max(a, s[1]), std::min(a + n, s[1] + s[2])});
                s[4] = 1;
                l.snaps_early = true;
            }
        }
    }
    // the go blob with the bytes remote writes put in its snapshot records left out (those records split around them)
    static void strip_snaps(Launch& l) {
        std::vector<std::pair<uint32_t, size_t>> hit;  // (offset in blob, record index)
        for (size_t i = 0; i < l.snaps.size() && i < l.snap_skip.size(); i++)
            if (!l.snap_skip[i].empty()) hit.push_back({l.snaps[i][3], i});
        if (hit.empty()) return;
        std::sort(hit.begin(), hit.end());
        const uint8_t* b = l.blob.data();
        const size_t size = l.blob.size();
        uint32_t nr;
        memcpy(&nr, b, 4);
        size_t o = 4 + 12 * size_t(nr), hi = 0;
        std::vector<uint8_t> out(b, b + o);
        out.reserve(size + 12 * 8);
        auto put = [&](uint32_t v) { out.insert(out.end(), (const uint8_t*)&v, (const uint8_t*)&v + 4); };
        while (o + 8 <= size) {
            uint32_t tile0, len = 0;
            memcpy(&tile0, b + o, 4);
            if (!(tile0 & 0x40000000u)) memcpy(&len, b + o + 8, 4);
            const size_t rl = (tile0 & 0x40000000u) ? 12 : 12 + size_t(len);
            while (hi < hit.size() && hit[hi].first < o) hi++;
            if (hi < hit.size() && hit[hi].first == o) {
                const auto& s = l.snaps[hit[hi].second];
                auto sk = l.snap_skip[hit[hi].second];
                std::sort(sk.begin(), sk.end());
                uint32_t at = s[1];
                const uint32_t end = s[1] + s[2];
                auto piece = [&](uint32_t lo, uint32_t up) {
                    if (up <= lo) return;
                    put(s[0]), put(lo), put(up - lo);
                    out.insert(out.end(), b + o + 12 + (lo - s[1]), b + o + 12 + (up - s[1]));
                };
                for (const auto& [x0, x1] : sk) {
                    piece(at, std::min(x0, end));
                    at = std::max(at, x1);
                }
                piece(at, end);
            } else {
                out.insert(out.end(), b + o, b + o + rl);
            }
            o += rl;
        }
        l.blob.swap(out);
    }
    // ORRERY_SNAP_CMP=<file> (diagnostics; values and time unchanged): at a program's go, just before its snapshot records
    // are written, the memory under each record is compared with it (the record holds the device's bytes before the
    // enqueue, the memory what orrery's own programs left there): a line a record that differs (the run: the order the
    // process made its runs in, a MultiChip's chips in order; the program's tag, the target, address and bytes, how many
    // bytes differ, how many of orrery's are not 0 (0: all 0 in orrery, never written or zeros), the first one's offset and the 4 bytes
    // there in orrery / on the device), and a line a run at its end with the counts. What a producer program left for a later
    // one, against the device, wherever the capture recorded it. The go words are not
    // compared; a timing run without --keep-payload compares what it dropped, so use it with --keep-payload.
    // ORRERY_SNAP_CMP_DUMP=<dir> with ORRERY_SNAP_CMP_TAGS=<tag,tag,..>: orrery's bytes of each record that differs in those
    // programs, a file each (<dir>/run<run>_n<tag>_<target>_<address>.bin; the device's are the capture's snapshot);
    // with ORRERY_SNAP_CMP_DUMP_ALL=1 every record of those programs (those the same as the device's: .same.bin).
    FILE* cmp_f = nullptr;
    uint32_t cmp_id = 0;  // (orrery_new's count in this process)
    static bool cmp_dump_tag(int64_t tag) {
        static const std::vector<int64_t> tags = [] {
            std::vector<int64_t> v;
            const char* e = getenv("ORRERY_SNAP_CMP_TAGS");
            for (const char* q = e; q && *q;) {
                v.push_back(strtoll(q, nullptr, 10));
                q = strchr(q, ',');
                if (q) q++;
            }
            return v;
        }();
        return getenv("ORRERY_SNAP_CMP_DUMP") && std::find(tags.begin(), tags.end(), tag) != tags.end();
    }
    std::unordered_map<const uint8_t*, std::pair<int64_t, uint32_t>> cmp_blobs;  // (a queued go blob's data: tag, go)
    uint64_t cmp_recs = 0, cmp_bytes = 0, cmp_diff_recs = 0, cmp_diff_bytes = 0;
    void cmp_mark(const std::vector<uint8_t>& b) {
        if (cmp_f && !b.empty()) cmp_blobs[b.data()] = {cur.tag, cur.go};
    }
    void cmp_blob(const uint8_t* p, size_t size) {
        auto it = cmp_blobs.find(p);
        if (it == cmp_blobs.end()) return;
        const auto [tag, go] = it->second;
        cmp_blobs.erase(it);
        auto u32 = [&](size_t at) {
            uint32_t v;
            memcpy(&v, p + at, 4);
            return v;
        };
        if (size < 4) return;
        size_t o = 4 + 12 * size_t(u32(0));
        std::vector<uint8_t> m;
        while (o + 8 <= size) {
            const uint32_t tile0 = u32(o), addr = u32(o + 4);
            if (tile0 & 0x40000000u) {
                o += 12;
                continue;
            }
            const uint32_t len = u32(o + 8);
            const uint8_t* d = p + o + 12;
            o += 12 + size_t(len);
            if (!len || o > size || (!(tile0 & 0x80000000u) && addr == go && len == 4)) continue;
            m.assign(len, 0);
            if (tile0 & 0x80000000u) {
                const uint32_t ch = tile0 & 0xFFFF;
                if (ch >= chip->dram.size() || uint64_t(addr) + len > chip->dram[ch].size) continue;
                chip->dram[ch].read(addr, m.data(), len);
            } else {
                if (tile0 >= chip->tiles.size() || uint64_t(addr) + len > chip->tiles[tile0]->l1.size) continue;
                chip->tiles[tile0]->l1.read(addr, m.data(), len);
            }
            cmp_recs++, cmp_bytes += len;
            static const bool dump_all = getenv("ORRERY_SNAP_CMP_DUMP_ALL") != nullptr;
            if (dump_all && cmp_dump_tag(tag)) {  // (every record of those programs, the same ones too: .same.bin)
                char fn[1024];
                const bool same = memcmp(m.data(), d, len) == 0;
                snprintf(fn, sizeof fn, "%s/run%u_n%lld_%x_%x%s.bin", getenv("ORRERY_SNAP_CMP_DUMP"), cmp_id, (long long)tag,
                         tile0, addr, same ? ".same" : "");
                if (FILE* f = fopen(fn, "wb")) {
                    fwrite(m.data(), 1, len, f);
                    fclose(f);
                }
            }
            uint32_t nd = 0, first = 0, nz = 0;
            for (uint32_t i = 0; i < len; i++) {
                nz += m[i] != 0;
                if (m[i] != d[i]) {
                    if (!nd) first = i;
                    nd++;
                }
            }
            if (!nd) continue;
            cmp_diff_recs++, cmp_diff_bytes += nd;
            uint32_t wk = 0, wd = 0;
            const uint32_t w0 = first & ~3u, wn = std::min<uint32_t>(4, len - w0);
            memcpy(&wk, m.data() + w0, wn);
            memcpy(&wd, d + w0, wn);
            fprintf(cmp_f, "run %u tag %lld target 0x%x addr 0x%x len %u differ %u orrery_nonzero %u first %u orrery 0x%08x device 0x%08x t %llu\n",
                    cmp_id, (long long)tag, tile0, addr, len, nd, nz, first, wk, wd, (unsigned long long)sim->now());
            if (cmp_dump_tag(tag)) {
                char fn[1024];
                snprintf(fn, sizeof fn, "%s/run%u_n%lld_%x_%x.bin", getenv("ORRERY_SNAP_CMP_DUMP"), cmp_id, (long long)tag, tile0, addr);
                if (FILE* f = fopen(fn, "wb")) {
                    fwrite(m.data(), 1, len, f);
                    fclose(f);
                }
            }
        }
    }
    ~Run() {
        if (cmp_f && cmp_recs)
            fprintf(cmp_f, "run %u compared %llu records %llu bytes, differ %llu records %llu bytes\n",
                    cmp_id, (unsigned long long)cmp_recs, (unsigned long long)cmp_bytes,
                    (unsigned long long)cmp_diff_recs, (unsigned long long)cmp_diff_bytes);
        if (cmp_f) fflush(cmp_f);
    }
    // orrery_dispatch_go_offsets (on the device the go reaches the worker cores column by column, the same order whatever the
    // program, 0..730 cycles apart): per tile the cycles after the program's go its own go lands (empty: all at once)
    std::vector<uint32_t> go_off;
    bool dq_active = false;
    uint32_t dq_starved = 0;  // times a chip had run out of queued programs when orrery_system_dispatch_low resumed, or a
                              // program was queued behind a running one with nothing queued (orrery_dispatch_add)
    bool dq_more = false;  // the caller has more programs for this chip (orrery_system_dispatch_low stops to take them)
    bool dq_dry = false;   // it ran out of queued programs while dq_more (not when a sequence ended: dq_more 0 then)
    Launch cur;
    std::vector<uint8_t> cur_done;
    size_t cur_left = 0;
    uint64_t cur_go_t = 0;
    std::vector<std::array<uint64_t, 3>> dq_done;  // (tag, go, the last core's DONE)
    // the kernel span (orrery_dispatch_kspan): per program done, the earliest *-KERNEL zone start and the latest end
    // over its cores and RISCs (the device profiler's op time), read from each core's profiler buffer at its DONE
    bool ks_on = false;
    uint32_t ks_addr = 0, ks_ctl = 0, ks_vec = 0;
    std::vector<uint16_t> ks_ids;
    uint64_t ks_lo = ~0ull, ks_hi = 0;
    std::vector<std::array<uint64_t, 2>> dq_kspan;
    // (orrery_dispatch_kspan_detail: per program also each RISC's earliest KERNEL start and latest end over the cores,
    // the cores' start spread (latest core start - earliest; a core's start = its earliest KERNEL start) and the
    // longest / shortest core span: the streaming profiler's program rows; statistics only, no value changes)
    bool kd_on = false;
    std::array<uint64_t, 13> kd_cur{};
    std::vector<std::array<uint64_t, 13>> dq_kdetail;
    void kd_reset() {
        for (int i = 0; i < 5; i++) kd_cur[i] = ~0ull, kd_cur[5 + i] = 0;
        kd_cur[10] = ~0ull, kd_cur[11] = 0;  // (the earliest / latest core start)
        kd_cur[12] = 0;                       // (the cores seen)
        kd_cmax = 0, kd_cmin = ~0ull;
    }
    uint64_t kd_cmax = 0, kd_cmin = ~0ull;
    // (orrery_dispatch_kcores: per program, each core's each RISC's KERNEL zone start and end from the program's go: the
    // device profiler's per-core kernel rows, e.g. one group of an op's cores against another; statistics only)
    bool kc_on = false;
    struct KCore {
        uint32_t prog;  // (the program's index among this chip's done ones: orrery_dispatch_done's order)
        uint8_t px, py, rv;
        uint32_t s, e;  // (cycles from the program's go; ~0u: no marker)
    };
    std::vector<KCore> dq_kcore;
    void kspan_core(uint32_t tile) {
        // the guaranteed markers (words 4 .. 11 of each RISC's buffer: the FW and KERNEL zones' start and end)
        const Tile& tl = *chip->tiles[tile];
        uint64_t c_lo = ~0ull, c_hi = 0;
        uint64_t rk_lo[5] = {~0ull, ~0ull, ~0ull, ~0ull, ~0ull}, rk_hi[5] = {0, 0, 0, 0, 0};  // (ORRERY_KCORE_LOG: per RISC)
        for (uint32_t rv = 0; rv < 5; rv++) {
            const uint32_t base = ks_addr + 4 * ks_ctl + rv * 4 * ks_vec;
            uint64_t r_lo = ~0ull, r_hi = 0;  // (kc_on: this RISC's KERNEL start / end)
            for (uint32_t w = 4; w < 12; w += 2) {
                const uint32_t h = tl.l1.rd32(base + 4 * w), low = tl.l1.rd32(base + 4 * w + 4);
                if (!(h >> 31)) continue;
                const uint32_t tid = (h >> 12) & 0x7FFFF, sid = tid & 0xFFFF, typ = (tid >> 16) & 7;
                if (std::find(ks_ids.begin(), ks_ids.end(), uint16_t(sid)) == ks_ids.end()) continue;
                const uint64_t ts = (uint64_t(h & 0xFFF) << 32) | low;
                if (ts < cur_go_t) continue;  // (a marker left from an earlier program)
                if (typ == 0)
                    ks_lo = std::min(ks_lo, ts), r_lo = std::min(r_lo, ts), rk_lo[rv] = std::min(rk_lo[rv], ts);
                else if (typ == 1)
                    ks_hi = std::max(ks_hi, ts), r_hi = std::max(r_hi, ts), rk_hi[rv] = std::max(rk_hi[rv], ts);
                if (kd_on) {
                    if (typ == 0) kd_cur[rv] = std::min(kd_cur[rv], ts), c_lo = std::min(c_lo, ts);
                    else if (typ == 1) kd_cur[5 + rv] = std::max(kd_cur[5 + rv], ts), c_hi = std::max(c_hi, ts);
                }
            }
            if (kc_on && (r_lo != ~0ull || r_hi))
                dq_kcore.push_back({uint32_t(dq_done.size()), uint8_t(tl.px), uint8_t(tl.py), uint8_t(rv),
                                    r_lo != ~0ull ? uint32_t(std::min<uint64_t>(r_lo - cur_go_t, 0xFFFFFFFEull)) : ~0u,
                                    r_hi ? uint32_t(std::min<uint64_t>(r_hi - cur_go_t, 0xFFFFFFFEull)) : ~0u});
        }
        static FILE* klog = getenv("ORRERY_KCORE_LOG") ? fopen(getenv("ORRERY_KCORE_LOG"), "w") : nullptr;
        if (klog && c_lo != ~0ull) {  // (debug: tag, physical x, y, the core's first kernel start - go, last end - go,
                                      // then BRISC's 4 guaranteed markers (FW start / end, KERNEL start / end) - go, signed)
            fprintf(klog, "%lld %u %u %llu %llu", (long long)cur.tag, tl.px, tl.py,
                    (unsigned long long)(c_lo - cur_go_t), (unsigned long long)(c_hi - cur_go_t));
            const uint32_t base = ks_addr + 4 * ks_ctl;
            for (uint32_t w = 4; w < 12; w += 2) {
                const uint32_t h = tl.l1.rd32(base + 4 * w), low = tl.l1.rd32(base + 4 * w + 4);
                const int64_t ts = (h >> 31) ? int64_t((uint64_t(h & 0xFFF) << 32) | low) - int64_t(cur_go_t) : 0;
                fprintf(klog, " %lld", (long long)ts);
            }
            for (uint32_t rv = 0; rv < 5; rv++)  // (then each RISC's first kernel start and last end - go; -1 none)
                fprintf(klog, " %lld %lld", rk_lo[rv] == ~0ull ? -1LL : (long long)(rk_lo[rv] - cur_go_t),
                        rk_hi[rv] == 0 ? -1LL : (long long)(rk_hi[rv] - cur_go_t));
            fprintf(klog, "\n");
        }
        if (kd_on && c_lo != ~0ull && c_hi >= c_lo) {
            kd_cur[10] = std::min(kd_cur[10], c_lo), kd_cur[11] = std::max(kd_cur[11], c_lo), kd_cur[12]++;
            kd_cmax = std::max(kd_cmax, c_hi - c_lo), kd_cmin = std::min(kd_cmin, c_hi - c_lo);
        }
    }
    // dispatch_preload: the next program's launch messages are written at nxt_pre_t (nxt_pre: known); the cores of
    // the current program that are in the next one get them at their DONE if that is later (cur_in_nxt)
    bool nxt_pre = false, nxt_late = false;
    bool nxt_ring1 = false;  // (dispatch_ring_pre: the next program's ring slot is the current program's: written at its end)
    uint64_t nxt_pre_t = 0, prev_go_t = 0;
    uint64_t cur_pre_t = 0;  // (when the current program's config was written: dispatch_pre_ahead)
    uint64_t cur_chain_t = 0, nxt_chain_t = 0;  // (dispatch_pre_depth: the dispatcher's own chain of write times)
    uint64_t jit_n = 0;  // (chip_jitter: programs launched on this chip so far)
    bool first_led = false;  // (dispatch_first_lead: the run's first launch done)
    std::vector<uint8_t> cur_in_nxt;
    uint64_t pre_cycles(const Launch& l) const {
        // (dispatch_w_rta: the per-core term for the cores given runtime args of their own only, when known)
        const uint64_t nc = tm.dispatch_w_rta && l.rta != ~0u ? l.rta : l.cores.size();
        return uint64_t(tm.dispatch_w_base) + uint64_t(tm.dispatch_w_core) * (nc ? nc - 1 : 0) +
               uint64_t(tm.dispatch_w_group) * (l.groups ? l.groups - 1 : 0) + l.pre_extra;
    }
    // (a host write the dispatcher makes from a core's step lands at least the engine's lookahead after it: noc_issue
    // + noc_hop, Sim::push; any sooner it goes at once, as part of that step)
    uint64_t look() const { return uint64_t(tm.noc_issue) + tm.noc_hop + 1; }
    std::vector<uint8_t> tile_mask(const std::vector<uint32_t>& tiles) const {
        std::vector<uint8_t> m(chip->tiles.size(), 0);
        for (uint32_t t : tiles) m[t] = 1;
        return m;
    }
    // the next program's launch messages: when, and to its cores that are free (not in the current program)
    void schedule_next_pre(uint64_t now) {
        nxt_pre = false;
        if (!tm.dispatch_preload || !dq_active || dq.empty() || !dq.front().has_pre) return;
        Launch& n = dq.front();
        if (n.host_gap) return;  // (the host has not enqueued it yet: launch_next writes it, orrery_dispatch_host_gap)
        // (dispatch_pre_ahead: the dispatcher writes it right after the current program's config, not from its go;
        // dispatch_pre_depth: after the dispatcher's chain, unclamped, and no sooner than program k - D's DONE, where
        // dq_done.back() is k - 2 now that k - 1 launches)
        const uint32_t depth = tm.dispatch_pre_depth;
        uint64_t chain = (depth ? cur_chain_t : tm.dispatch_pre_ahead ? cur_pre_t : prev_go_t) + pre_cycles(n);
        if (depth >= 2 && dq_done.size() >= depth - 1) chain = std::max(chain, dq_done[dq_done.size() - (depth - 1)][2]);
        nxt_pre_t = std::max(now + look(), chain);
        // dispatch_ring_pre: its kernel config waits for its ring slot too (the program `ago` launches before it done,
        // then `w` cycles), as its go does (orrery_dispatch_wait); ago 1 is the current program: at its last DONE
        nxt_ring1 = false;
        if (tm.dispatch_ring_pre && n.ago) {
            if (n.ago == 1) nxt_ring1 = true;
            else if (dq_done.size() >= n.ago - 1) {
                const uint64_t r = dq_done[dq_done.size() - (n.ago - 1)][2] + n.w;
                nxt_pre_t = std::max(nxt_pre_t, r);
                chain = std::max(chain, r);
            }
        }
        nxt_chain_t = chain;
        const auto in_cur = tile_mask(cur.cores);
        cur_in_nxt.assign(cur.cores.size(), 0);
        // (its kernel config where the current program's is, the trace allocator's ring come round: the current
        // program's cores take it only once that program is done everywhere, nxt_late)
        nxt_late = false;
        for (const auto& a : n.cfg) {
            for (const auto& b : cur.cfg) {
                if (a[0] < b[0] + b[1] && b[0] < a[0] + a[1] &&
                    !(a[2] != ~0u && a[2] == b[2] && a[0] == b[0])) {  // (the same kernel binary there: no clash)
                    nxt_late = true;
                    break;
                }
            }
            if (nxt_late) break;
        }
        std::vector<uint32_t> free;
        for (uint32_t t : n.cores) {
            if (in_cur[t]) continue;
            free.push_back(t);
        }
        const auto in_n = tile_mask(n.cores);
        for (size_t i = 0; i < cur.cores.size(); i++) cur_in_nxt[i] = in_n[cur.cores[i]];
        if (nxt_ring1) {  // (every core's at the current program's last DONE + w: done_write)
            nxt_pre = true;
            nxt_late = true;
            return;
        }
        if (!free.empty()) sim->host_at(nxt_pre_t, host_blob_filter(n.pre, n.pre_idx, tile_mask(free)));
        nxt_pre = true;
    }
    // (orrery/approx.py's dispatch_model / go_at mirrors this go and schedule_next_pre's write time: change both)
    void launch_next(uint64_t t) {
        if (dq.empty()) {
            dq_dry |= dq_more;  // (out of programs while the caller has more: orrery_system_dispatch_low counts it)
            dq_active = false;
            sim->prof_tag = -1;
            nxt_pre = false;
            return;
        }
        const bool had_pre = nxt_pre;
        const uint64_t pre_t = nxt_pre_t, chain_t = nxt_chain_t;
        const bool was_late = nxt_late, was_ring1 = nxt_ring1;
        cur = std::move(dq.front());
        dq.pop_front();
        snap_index(cur, -1);  // (its records are written at its go now, without the bytes remote writes put there)
        if (!dq.empty()) snap_index(dq.front(), +1);  // (the next one: its records' pages, until its launch)
        if (cur.snaps_early) strip_snaps(cur);
        cur_pages.clear();
        if (snap_mode != 0)
            for (const auto& s : cur.snaps)
                for (uint32_t pg = s[1] >> 12; pg <= (s[1] + s[2] - 1) >> 12; pg++) cur_pages.insert(snap_key(s[0], pg));
        sim->prof_tag = cur.tag;
        cur_go_t = t + cur.gap;
        if (tm.dispatch_preload && cur.has_pre) {
            uint64_t pt = pre_t, ch = chain_t;
            if (!had_pre) {  // (not written ahead: the dispatcher had not got it; every core is free now)
                pt = std::max(t + look(), (cur.host_gap ? t + cur.host_gap : prev_go_t) + pre_cycles(cur));
                ch = pt;
                sim->host_at(pt, host_blob_filter(cur.pre, cur.pre_idx, tile_mask(cur.cores)));
            }
            cur_go_t = std::max({t + (cur.cores.size() > 1 ? tm.dispatch_go_mc : tm.dispatch_go_uc), t + look(), pt});
            // (dispatch_first_lead: the run's first program, set up by the firmware before its go)
            if (!had_pre && tm.dispatch_first_lead && dq_done.empty() && !first_led)
                cur_go_t = std::max(cur_go_t, pt + tm.dispatch_first_lead);
            first_led = true;
            cur_pre_t = pt;
            // (dispatch_pre_depth: a config whose ring slot was the program just done is written at its DONE + w)
            cur_chain_t = had_pre && was_ring1 ? std::max(ch, t + cur.w) : ch;
        }
        if (cur.host_gap) cur_go_t = std::max(cur_go_t, t + cur.host_gap);  // (the host's enqueue: without the preload)
        if (cur.ago && dq_done.size() >= cur.ago)  // (t is the previous program's DONE: dq_done.back())
            cur_go_t = std::max(cur_go_t, dq_done[dq_done.size() - cur.ago][2] + cur.w);
        static FILE* dlog = getenv("ORRERY_DISPATCH_LOG") ? fopen(getenv("ORRERY_DISPATCH_LOG"), "w") : nullptr;
        if (dlog)  // (debug: tag, previous DONE, the pre's time as planned, had it ahead, late, ring1, go, cores, groups, ago, w)
            fprintf(dlog, "%lld %llu %llu %d %d %d %llu %zu %u %u %u\n", (long long)cur.tag, (unsigned long long)t,
                    (unsigned long long)pre_t, int(had_pre), int(was_late), int(was_ring1), (unsigned long long)cur_go_t,
                    cur.cores.size(), unsigned(cur.groups), unsigned(cur.ago), unsigned(cur.w));
        if (tm.chip_jitter || tm.chip_jitter_static) {  // (chip_jitter: this program's factor on this chip)
            auto normal = [](uint64_t key) {  // (splitmix64, then Box-Muller; clipped to +-3)
                auto mix = [](uint64_t z) {
                    z += 0x9E3779B97F4A7C15ull;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
                    return z ^ (z >> 31);
                };
                const uint64_t a = mix(key), b = mix(a);
                const double u1 = (double(a >> 11) + 0.5) / 9007199254740992.0, u2 = double(b >> 11) / 9007199254740992.0;
                const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                return std::max(-3.0, std::min(3.0, z));
            };
            const uint64_t seed = (uint64_t(tm.chip_jitter_seed) << 40) ^ (uint64_t(tm.chip_jitter_index) << 24);
            const double f = 1.0 + normal(seed ^ jit_n) * tm.chip_jitter / 10000.0 +
                             normal(seed ^ 0xFFFFFFull) * tm.chip_jitter_static / 10000.0;
            sim->jit_bp_ = uint32_t(std::max(5000.0, std::min(20000.0, 10000.0 * f + 0.5)));
            jit_n++;
        }
        cur_done.assign(cur.cores.size(), 0);
        cur_left = cur.cores.size();
        dq_active = true;
        prev_go_t = cur_go_t;
        if (std::find(sim->done_words.begin(), sim->done_words.end(), cur.go) == sim->done_words.end())
            sim->done_words.push_back(cur.go);
        sim->add_go_word(cur.go);
        if (go_off.empty()) {
            cmp_mark(cur.blob);
            sim->host_at(cur_go_t, std::move(cur.blob));
        } else {  // (the DRAM writes at the go; each core's ranges, L1 writes and go at its own offset)
            HostBlobIndex bi;  // (the main blob's records by tile: one pass, then each group's)
            bi.build(cur.blob, chip->tiles.size());
            {
                auto b = host_blob_filter(cur.blob, bi, {}, true);
                cmp_mark(b);
                sim->host_at(cur_go_t, std::move(b));
            }
            std::vector<std::pair<uint32_t, uint32_t>> by;  // (offset, tile)
            for (uint32_t tile : cur.cores) by.push_back({tile < go_off.size() ? go_off[tile] : 0, tile});
            std::sort(by.begin(), by.end());
            for (size_t i = 0; i < by.size();) {
                size_t j = i;
                std::vector<uint32_t> tiles;
                while (j < by.size() && by[j].first == by[i].first) tiles.push_back(by[j++].second);
                auto b = host_blob_filter(cur.blob, bi, tile_mask(tiles));
                cmp_mark(b);
                sim->host_at(cur_go_t + by[i].first, std::move(b));
                i = j;
            }
        }
        schedule_next_pre(t);
    }
    void done_write(uint32_t tile, uint32_t addr, uint64_t t) {
        if (!dq_active || addr != cur.go || t < cur_go_t) return;
        for (size_t i = 0; i < cur.cores.size(); i++) {
            if (cur.cores[i] != tile || cur_done[i]) continue;
            if (chip->tiles[tile]->l1.rd32(addr) & 0xFF000000u) return;  // (the go itself, or not done yet)
            cur_done[i] = 1;
            {  // (ORRERY_CDONE_LOG=<file>, debug: each core's DONE - go a program: tag, physical x, y, cycles; no zones needed)
                static FILE* cdl = getenv("ORRERY_CDONE_LOG") ? fopen(getenv("ORRERY_CDONE_LOG"), "w") : nullptr;
                if (cdl) fprintf(cdl, "%lld %u %u %llu\n", (long long)cur.tag, chip->tiles[tile]->px, chip->tiles[tile]->py,
                                 (unsigned long long)(t - cur_go_t));
            }
            if (ks_on) kspan_core(tile);
            if (tm.dispatch_preload && cur.has_pre) {
                // the firmware goes round again: its launch message's preload flag cleared now (else it would run
                // this program again), then the next program's launch message once the dispatcher has written it
                const uint8_t zero = 0;
                chip->tiles[tile]->l1.write(cur.launch_addr + 143, &zero, 1);
                sim->l1_written(tile, cur.launch_addr + 143, 1);
                static const bool late_all = getenv("ORRERY_PRELOAD_LATE") != nullptr;  // (debug: always so)
                if ((nxt_late || late_all) && nxt_pre && cur_in_nxt[i]) {
                    late_tiles.push_back(tile);
                } else if (nxt_pre && cur_in_nxt[i]) {
                    auto b = host_blob_filter_one(dq.front().pre, dq.front().pre_idx, tile);
                    if (t + look() > nxt_pre_t) sim->host_blob_apply(b.data(), b.size());
                    else sim->host_at(nxt_pre_t, std::move(b));
                }
            }
            if (--cur_left == 0) {
                dq_done.push_back({uint64_t(cur.tag), cur_go_t, t});
                if (ks_on) {
                    dq_kspan.push_back({ks_lo, ks_hi});
                    ks_lo = ~0ull, ks_hi = 0;
                    if (kd_on) {
                        // stored: RISC lo[5] / hi[5] (absolute), the core start spread, longest / shortest core span
                        std::array<uint64_t, 13> o = kd_cur;
                        o[10] = kd_cur[12] ? kd_cur[11] - kd_cur[10] : 0;
                        o[11] = kd_cur[12] ? kd_cmax : 0;
                        o[12] = kd_cur[12] ? kd_cmin : 0;
                        dq_kdetail.push_back(o);
                        kd_reset();
                    }
                }
                if (nxt_ring1 && nxt_pre && !dq.empty()) {  // (its ring slot was this program's: all of it now + w)
                    late_tiles.clear();
                    nxt_pre_t = std::max(t + look(), t + dq.front().w);
                    sim->host_at(nxt_pre_t, host_blob_filter(dq.front().pre, dq.front().pre_idx, tile_mask(dq.front().cores)));
                } else if (!late_tiles.empty()) {
                    auto b = host_blob_filter(dq.front().pre, dq.front().pre_idx, tile_mask(late_tiles));
                    late_tiles.clear();
                    if (tm.dispatch_late_defer) sim->host_at(std::max(nxt_pre_t, t + look()), std::move(b));
                    else if (t + look() > nxt_pre_t) sim->host_blob_apply(b.data(), b.size());
                    else sim->host_at(nxt_pre_t, std::move(b));
                }
                launch_next(t);
            }
            return;
        }
    }
    std::vector<uint32_t> late_tiles;
};

bool set_timing(Timing& tm, const char* name, uint32_t v) {
    for (size_t c = 0; c < size_t(Cls::Count); c++)
        if (std::string("cpi.") + cls_name(Cls(c)) == name) return tm.cpi[c] = v, true;
    if (!strncmp(name, "tt_cost.", 8)) {
        for (int op = 0; op < 256; op++)
            if (tt_op(uint8_t(op)) && !strcmp(tt_op(uint8_t(op))->name, name + 8)) return tm.tt_cost[op] = v, true;
        return false;
    }
#define T(f) if (!strcmp(name, #f)) return tm.f = v, true;
    T(noc_issue) T(noc_bytes_per_cycle) T(eth_noc_bytes_per_cycle) T(noc_hop) T(noc_return_wrap) T(noc_link_bytes_per_cycle) T(noc_link_resp_bytes_per_cycle) T(noc_l1_read_bytes_per_cycle) T(noc_l1_read_latency) T(noc_l1_read_cut_through) T(noc1_y_first) T(noc_link_mode) T(noc_link_window) T(noc_link_hold) T(noc_link_buffer) T(noc_link_hold_reads) T(noc_ack_bytes) T(noc_ack_mode) T(noc_header) T(dram_bytes_per_cycle) T(dram_latency) T(dram_port_bytes_per_cycle) T(dram_port_request_cycles) T(dram_share) T(dram_share_window) T(dram_share_alpha) T(dram_share_resp) T(dram_share_last) T(noc_req_net) T(noc_req_buf) T(noc_req_endq) T(noc_req_vcfirst) T(noc_req_dateline) T(noc_req_vcprio) T(noc_req_niu) T(noc_req_endq_port) T(noc_req_voq) T(noc_req_wr_share) T(noc_wr_req_share) T(dram_chan_queue) T(dram_chan_frac) T(dram_dma_bytes_per_cycle) T(dram_dma_issue) T(dram_dma_latency) T(dram_dma_piece) T(dram_dma_turns) T(dram_dma_turn_pct) T(dram_dma_turn_min) T(dram_dma_queue) T(chip_jitter) T(chip_jitter_static) T(chip_jitter_seed) T(chip_jitter_index) T(chip_jitter_dram) T(dram_write_issue) T(dram_write_min_cycles) T(dram_read_min_cycles) T(dram_read_min_bytes_per_cycle) T(dram_write_partial_cycles) T(dram_pw_same) T(dram_pw_recent) T(boot_profiler_ids) T(dispatch_preload) T(dispatch_w_base) T(dispatch_w_core) T(dispatch_w_rta) T(dispatch_w_group) T(dispatch_go_mc) T(dispatch_go_uc) T(dispatch_first_lead) T(noc_rd_cap_lo) T(noc_rd_cap_hi) T(noc_rd_cap_xmask) T(tt_scale_xmask) T(tt_scale_pct) T(tt_scale2_xmask) T(tt_scale2_pct)
    T(l1_atomic) T(noc_ans_atomic) T(noc_ans_write) T(noc_ans_inline) T(noc_ans_read) T(tt_issue) T(tt_mop_buffer) T(tt_gate_fifo) T(poll_wake) T(poll_phase) T(tt_unpack_dest_bytes_per_cycle) T(tt_done_math) T(tt_done_isa) T(tt_done_sfpu) T(tt_done_pack) T(tt_done_unpack) T(tt_sfpu_mad_latency) T(tt_dest_raw) T(tt_dest_raw_elw) T(tt_push_q4) T(tt_push_burst) T(tt_pack_dest_bytes_per_cycle) T(noc_write_cmd_early) T(noc_write_sent) T(noc_write_sent_max) T(noc_write_sent_hold) T(noc_issue_hold) T(noc_req_tick) T(dram_port_min_cycles) T(dram_port_flow_bytes_per_cycle) T(noc_mc_dest_pct) T(noc_mc_dest_cycles) T(noc_mc_n1_col_pct) T(noc_mc_n1_col_cycles) T(noc_mc_n1_colout_pct) T(noc_mc_n1_colout_cycles) T(noc_mc_n1_rect_pct) T(noc_mc_n1_rect_cycles)
    T(noc_read_bypass)
    T(dispatch_ring_w) T(dispatch_ring_beam) T(dispatch_w_bin_kb) T(noc_port_l1_in) T(noc_l1_shared) T(noc_l1_write_bytes) T(noc_xnoc_pct) T(noc_xnoc_window) T(noc_xnoc_mode) T(noc_backpressure) T(noc_atomic_serial) T(dispatch_go_spread) T(noc_mc_dest_fixed) T(noc_mc_n1_col_fixed) T(noc_mc_n1_colout_fixed) T(noc_mc_n1_rect_fixed) T(noc_mc_n1_rowin) T(noc_mc_n1_rowin_pct) T(noc_mc_n1_rowin_cycles) T(noc_mc_n1_rowin_fixed)
    T(dispatch_ring_pre) T(dispatch_ring_base) T(dispatch_pre_ahead) T(dispatch_pre_depth) T(dispatch_w_rects) T(dispatch_w_bin) T(dispatch_late_defer) T(dispatch_w_cb) T(dispatch_w_cb_base) T(dispatch_w_cb_col) T(dispatch_w_cb_row) T(dispatch_w_cb_rect) T(dispatch_w_cb_rect_col) T(dispatch_w_cb_rect_row)
    T(noc_mc_linked) T(noc_mc_linked_fixed)
    T(noc_port_l1_bytes) T(dram_wq_reads_first) T(dram_wq_entries) T(noc_link_vc_split) T(noc_link_vc_weight) T(noc_link_gaps) T(noc_link_gaps_hold) T(noc_link_wbp) T(noc_in_vc) T(dram_dma_fair) T(noc_resp_hold) T(dram_resp_hold_chan) T(noc_l1_net) T(noc_l1_net_early) T(noc_l1_net_buf) T(noc_l1_net_flit) T(noc_l1_net_svc) T(noc_l1_net_classes) T(noc_l1_net_slave) T(noc_l1_net_svc_gap) T(noc_req_l1) T(noc_req_inject) T(noc_niu_rd) T(noc_niu_rd_bytes) T(noc_l1_net_pool) T(noc_l1_net_req_buf) T(noc_l1_net_resp_vcs) T(dram_write_net) T(dram_write_net_cmdq) T(dram_write_net_links) T(dram_write_net_buf) T(noc_l1_net_link_bytes) T(noc_l1_net_coarse) T(noc_l1_net_xbar_in) T(dram_write_net_rdhold) T(l1_write_net) T(l1_write_net_early) T(dram_read_net) T(dram_read_net_q) T(dram_read_net_poll) T(dram_read_net_qflits) T(dram_wq_chan) T(dram_wq_chan_entries) T(noc_mc_hop_fixed) T(noc_mc_hop_base) T(dram_write_reqnet) T(dram_write_np_cycles) T(dram_rw_turn) T(dram_port_vc) T(dram_write_bytes_per_cycle) T(dram_bank_n) T(dram_bank_lsb) T(dram_bank_xor) T(dram_row_lsb) T(dram_row_miss) T(dram_row_miss_w) T(dram_row_cal) T(dram_row_close) T(dram_act_rc) T(dram_chan_fair) T(dram_frfcfs) T(dram_frfcfs_cap) T(dram_bank_occ) T(dram_bank_occ_w) T(dram_bank_fold)
    T(rv_lsu) T(rv_mmio_use) T(rv_mmio_use_win) T(rv_load_latency) T(rv_load_local_latency) T(rv_mul_latency) T(rv_retire_queue) T(rv_load_ahead) T(rv_load_retire) T(rv_load_rq_bypass) T(rv_load_retire_use) T(rv_store_group_cycles)
    T(rv_store_queue) T(rv_store_load_word) T(rv_store_drain_load) T(rv_store_load_wait) T(rv_store_group_timeout) T(rv_store_timeout_mode) T(rv_l1_port) T(rv_l1_port_harts) T(rv_l1_port_load) T(rv_l1_port_store) T(rv_l1_port_rmw) T(rv_l1_port_wait) T(rv_l1_port_rmw_load) T(rv_load_commit) T(rv_l0_lines) T(rv_l0_line_bytes) T(rv_l0_hit_latency) T(rv_load_inflight)
    T(rv_bp) T(rv_bp_miss) T(rv_bp_entries) T(rv_bp_ways) T(rv_bp_jalr) T(mailbox_depth) T(rv_icache) T(rv_ic_line_bytes) T(rv_ic_ways) T(rv_ic_miss) T(rv_ic_fill) T(rv_ic_bytes_brisc) T(rv_ic_bytes_trisc0)
    T(rv_ic_bytes_trisc1) T(rv_ic_bytes_trisc2) T(rv_ic_bytes_ncrisc) T(tt_pack_out_bytes_per_cycle) T(tt_pack_dest_x100) T(tt_pack_dest32_x100) T(rv_div) T(tt_setdvalid)
    if (!strcmp(name, "rv_div_fast")) return tm.rv_div_cycles[0] = v, true;
    if (!strcmp(name, "rv_div_base")) return tm.rv_div_cycles[1] = v, true;
    if (!strcmp(name, "rv_div_per4")) return tm.rv_div_cycles[2] = v, true;
    if (!strcmp(name, "rv_div_max")) return tm.rv_div_cycles[3] = v, true;
    T(eth_bytes_per_kcycle) T(eth_frame_bytes) T(eth_frame_overhead) T(eth_latency) T(eth_reg_latency) T(eth_cmd_cycles) T(eth_reg_bytes)
    T(eth_ptp_value) T(host_poll)
#undef T
    return false;
}
}  // namespace

extern "C" {

const char* orrery_last_error() { return g_err.c_str(); }

int orrery_new(uint32_t harvest_mask, void** out) {
    return guard([&] {
        auto r = new Run();
        static std::atomic<uint32_t> made{0};
        r->cmp_id = made++;
        r->chip = std::make_unique<Chip>(chip_spec_default(), harvest_mask);
        *out = r;
    });
}

void orrery_free(void* h) { delete (Run*)h; }

// A second run from this one's current state (boot once, then one clone per program).
int orrery_clone(void* h, void** out) {
    return guard([&] {
        Run* r = (Run*)h;
        auto c = new Run();
        c->tm = r->tm;
        c->chip = r->chip->clone();
        if (r->sim) c->sim = r->sim->clone_onto(*c->chip);
        // the done condition and the times already seen (a clone made mid-run goes on as the run would)
        c->done_at = r->done_at;
        c->done_t = r->done_t;
        c->done_mask = r->done_mask;
        c->done_value = r->done_value;
        *out = c;
    });
}

int orrery_set_timing(void* h, const char* name, uint32_t value) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->sim, "set the timing before orrery_start");
        ORRERY_CHECK(set_timing(r->tm, name, value), "no timing parameter %s", name);
    });
}

int orrery_keep_payload(void* h, int keep) {
    return guard([&] { ((Run*)h)->chip->keep_payload = keep != 0; });
}

// ORRERY_SPLIT_RUN's pieces for this engine's later runs (0: none), the value before in *prev: a check, not a setting
// (launch.boot runs the boot to its end uncut: a run with nothing left to do ends at its latest event's time, the
// engine's own accounting of its retries, which the cuts move)
int orrery_split_run(void* h, uint64_t n, uint64_t* prev) {
    return guard([&] {
        ORRERY_CHECK(((Run*)h)->sim, "orrery_split_run before orrery_start");
        *prev = ((Run*)h)->sim->split_run_;
        ((Run*)h)->sim->split_run_ = n;
    });
}

// Diagnostics (Chip::payload_loads / dram_beyond / note_diag): which 0 = core loads of dropped payload, 1 = DRAM accesses
// past the allocatable bank size, 2 = NoC transfers of 0 bytes, 3 = NoC responses on their way at a core's DONE, 4 = the
// same at its next go, 5 = L1 writes in the static CB region outside every CB, 6 = linked multicast chains crossing,
// 7 = a Tensix multicast sent on a NoC while Tensix DRAM reads go on it (ChipSpec::noc_mc_dram_read_jam_readers), 8 = a
// persistent semaphore whose value at its core's DONEs grows over three programs (Sim::diag_psem_*: with the growths
// still held, not yet followed by a fall of the word's values), 9 = such a growth within the largest value the word was
// set back from (not an alarm), 10 = a NoC read landing in the issuing Tensix core's L1, or a write into a Tensix core's L1,
// below the firmware's region end (ChipSpec::l1_read_only_end: the watcher's "Local L1 overwrites mailboxes"). out[10]: count (2 words), then the first one's tile, hart, pc, chan (1: the DRAM channel; 2..4:
// Chip::note_diag), address (2 words), time (2 words).
int orrery_diag(void* h, int which, uint32_t* out) {
    return guard([&] {
        Run* r = (Run*)h;
        Chip& c = *r->chip;
        ORRERY_CHECK(which >= 0 && uint32_t(which) < 2 + Chip::kDiagMore, "orrery_diag: no diagnostic %d", which);
        uint64_t n = which >= 2 ? c.diag_more[which - 2].load() : which ? c.dram_beyond.load() : c.payload_loads.load();
        Chip::DiagFirst f = which >= 2 ? c.diag_more_first[which - 2] : which ? c.dram_first : c.payload_first;
        if (which == 8 && r->sim) {  // (the growths still held count as 8 when read: the count never set back so far)
            Chip::DiagFirst pf;
            const uint64_t held = r->sim->diag_psem_pending(&pf);
            if (held && !n) f = pf;
            n += held;
        }
        uint32_t v[10] = {uint32_t(n), uint32_t(n >> 32), f.tile, f.hart, f.pc, f.chan, uint32_t(f.addr),
                          uint32_t(f.addr >> 32), uint32_t(f.t), uint32_t(f.t >> 32)};
        memcpy(out, v, sizeof v);
    });
}

// How many diagnostics orrery_diag has (a caller asks before reading a kind an older library does not have).
int orrery_diag_kinds() { return int(2 + Chip::kDiagMore); }

// This run's chip number in ORRERY_DIAG_LOG's lines (Chip::diag_id).
int orrery_diag_id(void* h) { return int(((Run*)h)->chip->diag_id); }

// The tile at a physical NoC 0 coordinate (x | y << 6), or -1.
int orrery_tile_at(void* h, uint32_t coord) {
    Tile* t = ((Run*)h)->chip->tile_at(coord);
    return t ? int(t->id) : -1;
}

// A virtual (translated) coordinate as tile 0's NoC 0 sees it -> physical.
int orrery_virtual_to_physical(void* h, uint32_t vcoord, uint32_t* out) {
    return guard([&] {
        Run* r = (Run*)h;
        *out = r->chip->remap(r->chip->tiles[0]->noc[0], 0, vcoord);
    });
}

int orrery_l1_write(void* h, uint32_t tile, uint32_t addr, const void* data, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(tile < r->chip->tiles.size(), "tile %u", tile);
        r->chip->tiles[tile]->l1.host_write(addr, data, n);
        if (r->sim) r->sim->host_written(tile, addr, n);
    });
}

// Several host writes in one call, in order, each as orrery_l1_write would do it: piece i is lens[i] bytes of data (the
// pieces back to back) at (tiles[i], addrs[i]).
int orrery_l1_write_many(void* h, uint32_t n, const uint32_t* tiles, const uint32_t* addrs, const uint32_t* lens,
                       const uint8_t* data) {
    return guard([&] {
        Run* r = (Run*)h;
        for (uint32_t i = 0; i < n; i++) {
            ORRERY_CHECK(tiles[i] < r->chip->tiles.size(), "tile %u", tiles[i]);
            r->chip->tiles[tiles[i]]->l1.host_write(addrs[i], data, lens[i]);
            if (r->sim) r->sim->host_written(tiles[i], addrs[i], lens[i]);
            data += lens[i];
        }
    });
}

int orrery_l1_read(void* h, uint32_t tile, uint32_t addr, void* data, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(tile < r->chip->tiles.size(), "tile %u", tile);
        r->chip->tiles[tile]->l1.read(addr, data, n);
    });
}

int orrery_dram_write(void* h, uint32_t channel, uint64_t addr, const void* data, uint32_t n) {
    return guard([&] { ((Run*)h)->chip->dram.at(channel).host_write(addr, data, n); });
}

// A DRAM channel's bytes as they are now (a diagnostic: what a program wrote there; values unchanged)
int orrery_dram_read(void* h, uint32_t channel, uint64_t addr, void* data, uint32_t n) {
    return guard([&] { ((Run*)h)->chip->dram.at(channel).read(addr, data, n); });
}

uint64_t orrery_l1_bytes_held(void* h) {
    size_t n = 0;
    for (auto& t : ((Run*)h)->chip->tiles) n += t->l1.bytes_held();
    return n;
}

// Shares the memory pages with the same bytes among the given chips' L1s and DRAMs, and lets go of the pages of only
// zeros (SparseMem dedup_pages: the values do not change). Between runs. *let_go: the pages let go.
int orrery_dedup(void** hs, uint32_t n, uint64_t* let_go) {
    return guard([&] {
        std::vector<SparseMem*> mems;
        for (uint32_t i = 0; i < n; i++) {
            Run* r = (Run*)hs[i];
            for (auto& t : r->chip->tiles) mems.push_back(&t->l1);
            for (auto& d : r->chip->dram) mems.push_back(&d);
        }
        *let_go = dedup_pages(mems);
    });
}

// The same for the pages made since the last dedup only (dedup_fresh: a short interval costs little). Between runs.
int orrery_dedup_fresh(void** hs, uint32_t n, uint64_t* let_go) {
    return guard([&] {
        std::vector<SparseMem*> mems;
        for (uint32_t i = 0; i < n; i++) {
            Run* r = (Run*)hs[i];
            for (auto& t : r->chip->tiles) mems.push_back(&t->l1);
            for (auto& d : r->chip->dram) mems.push_back(&d);
        }
        *let_go = dedup_fresh(mems);
    });
}

// The chips' memory pages (no state changed): out[0] L1 page slots, out[1] DRAM page slots, out[2] distinct pages
// behind them (shared ones once), out[3] distinct pages that are all zeros, out[4] the L1 slots' distinct pages,
// out[5] the DRAM slots' distinct pages; with n_out 10, out[6..9] the distinct pages by their 64-byte lines holding
// a non-zero byte (1-4, 5-16, 17-48, 49-64).
int orrery_mem_census(void** hs, uint32_t n, uint64_t* out, uint32_t n_out) {
    return guard([&] {
        for (uint32_t i = 0; i < n_out; i++) out[i] = 0;
        std::unordered_set<const MemPage*> all, l1s, drams;
        auto zero = [](const MemPage* p) {
            for (uint32_t i = 0; i < SparseMem::kPage; i++)
                if (p->data[i]) return false;
            return true;
        };
        for (uint32_t i = 0; i < n; i++) {
            Run* r = (Run*)hs[i];
            for (auto& t : r->chip->tiles)
                t->l1.each_slot([&](uint64_t, MemPage*& p) { out[0]++; l1s.insert(p); all.insert(p); });
            for (auto& d : r->chip->dram)
                d.each_slot([&](uint64_t, MemPage*& p) { out[1]++; drams.insert(p); all.insert(p); });
        }
        out[2] = all.size();
        for (const MemPage* p : all) out[3] += zero(p);
        out[4] = l1s.size();
        out[5] = drams.size();
        if (n_out > 6)  // the distinct pages by their 64-byte lines holding a non-zero byte: 1-4, 5-16, 17-48, 49-64
            for (const MemPage* p : all) {
                uint32_t lines = 0;
                for (uint32_t l = 0; l < SparseMem::kPage / 64; l++) {
                    uint64_t acc = 0;
                    for (uint32_t k = 0; k < 64; k += 8) {
                        uint64_t w;
                        memcpy(&w, p->data + l * 64 + k, 8);
                        acc |= w;
                    }
                    lines += acc != 0;
                }
                if (lines) out[lines <= 4 ? 6 : lines <= 16 ? 7 : lines <= 48 ? 8 : 9]++;
                if (n_out > 11)  // ... and their non-zero 1 KiB quarters (out[10]) and 2 KiB halves (out[11])
                    for (uint32_t part = 0; part < 6; part++) {
                        const uint32_t sz = part < 4 ? 1024 : 2048, off = part < 4 ? part * 1024 : (part - 4) * 2048;
                        bool nz = false;
                        for (uint32_t i = 0; i < sz && !nz; i++) nz = p->data[off + i] != 0;
                        out[part < 4 ? 10 : 11] += nz;
                    }
            }
    });
}

// The pages a chip's memories hold: (memory, page index) as memory << 48 | index (memory: 0 .. tiles - 1 a tile's L1,
// 0x8000 + channel a DRAM channel), up to max of them into out; returns how many there are (a memory
// study: where the run's pages are).
int64_t orrery_mem_pages(void* h, uint64_t* out, uint64_t max) {
    int64_t n = 0;
    int rc = guard([&] {
        Run* r = (Run*)h;
        for (size_t t = 0; t < r->chip->tiles.size(); t++)
            r->chip->tiles[t]->l1.each_slot([&](uint64_t idx, MemPage*&) {
                if (uint64_t(n) < max) out[n] = (uint64_t(t) << 48) | idx;
                n++;
            });
        for (size_t c = 0; c < r->chip->dram.size(); c++)
            r->chip->dram[c].each_slot([&](uint64_t idx, MemPage*&) {
                if (uint64_t(n) < max) out[n] = (uint64_t(0x8000 + c) << 48) | idx;
                n++;
            });
    });
    return rc ? -1 : n;
}

// orrery_mem_pages with each slot's page (its address: equal ids, the same page shared) into ids, and the page's 64-byte
// lines holding a non-zero byte into lines (memory studies).
int64_t orrery_mem_page_ids(void* h, uint64_t* slots, uint64_t* ids, uint8_t* lines, uint64_t max) {
    int64_t n = 0;
    int rc = guard([&] {
        Run* r = (Run*)h;
        auto put = [&](uint64_t slot, const MemPage* p) {
            if (uint64_t(n) < max) {
                slots[n] = slot;
                ids[n] = uint64_t(reinterpret_cast<uintptr_t>(p));
                uint32_t nz = 0;
                for (uint32_t l = 0; l < SparseMem::kPage / 64; l++) {
                    uint64_t acc = 0;
                    for (uint32_t k = 0; k < 64; k += 8) {
                        uint64_t w;
                        memcpy(&w, p->data + l * 64 + k, 8);
                        acc |= w;
                    }
                    nz += acc != 0;
                }
                lines[n] = uint8_t(nz);
            }
            n++;
        };
        for (size_t t = 0; t < r->chip->tiles.size(); t++)
            r->chip->tiles[t]->l1.each_slot([&](uint64_t idx, MemPage*& p) { put((uint64_t(t) << 48) | idx, p); });
        for (size_t c = 0; c < r->chip->dram.size(); c++)
            r->chip->dram[c].each_slot([&](uint64_t idx, MemPage*& p) { put((uint64_t(0x8000 + c) << 48) | idx, p); });
    });
    return rc ? -1 : n;
}

// The page pool (MemPage::make): out[0] the pages made (the most held at once, all chips of the process), out[1] free,
// and (orrery_page_pool3) out[2] the bytes of the pool given back to the OS (its slabs with every page free).
int orrery_page_pool(uint64_t* out) {
    return guard([&] { MemPage::pool_stats(&out[0], &out[1]); });
}
int orrery_page_pool3(uint64_t* out) {
    return guard([&] { MemPage::pool_stats(&out[0], &out[1], &out[2]); });
}

int orrery_mem_stats(void* h, uint64_t* out) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(r->sim, "orrery_start first");
        r->sim->mem_stats(out);
    });
}

uint64_t orrery_dram_bytes_held(void* h) {
    size_t n = 0;
    for (auto& d : ((Run*)h)->chip->dram) n += d.bytes_held();
    return n;
}

// Creates the timing engine; from here on the chip runs under it.
int orrery_start(void* h) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->sim, "already started");
        r->sim = std::make_unique<Sim>(*r->chip, r->tm);
    });
}

int orrery_add_payload(void* h, uint32_t tile, uint32_t lo, uint32_t hi) {
    return guard([&] {
        ((Run*)h)->sim->add_payload_range(tile, lo, hi);
        ((Run*)h)->sim->diag_cb_refresh(tile);  // (a program's CBs: the diagnostics' CB check)
    });
}

// n payload ranges (tiles[i], [los[i], his[i])), in order, as orrery_add_payload would add them.
int orrery_add_payload_many(void* h, uint32_t n, const uint32_t* tiles, const uint32_t* los, const uint32_t* his) {
    return guard([&] {
        for (uint32_t i = 0; i < n; i++) ((Run*)h)->sim->add_payload_range(tiles[i], los[i], his[i]);
        std::vector<uint32_t> seen;  // (a program's CBs: the diagnostics' CB check, each tile once)
        for (uint32_t i = 0; i < n; i++)
            if (std::find(seen.begin(), seen.end(), tiles[i]) == seen.end()) {
                seen.push_back(tiles[i]);
                ((Run*)h)->sim->diag_cb_refresh(tiles[i]);
            }
    });
}

int orrery_add_readonly(void* h, uint32_t lo, uint32_t hi) {
    return guard([&] { ((Run*)h)->sim->add_readonly_range(lo, hi); });
}

int orrery_log_noc(void* h, int on) {
    return guard([&] {
        Sim& s = *((Run*)h)->sim;
        s.log_noc = uint8_t((s.log_noc & ~1u) | (on ? 1u : 0u));
    });
}

// The DRISC log (Sim::log_noc bit 1, off by default): each DRAM tile's DMA reads (taken, landed) and the NoC commands
// its RISC issues, kept per tile (Sim::DriscRec). on: 1 on from now, 2 on and the records so far dropped, 0 off (the
// records kept), 3 off and the records dropped (their memory freed).
int orrery_drisc_log(void* h, int on) {
    return guard([&] {
        Run* r = (Run*)h;
        Sim& s = *r->sim;
        if (on == 3) {
            s.drisc_drop(0);
            s.log_noc = uint8_t(s.log_noc & ~2u);
            return;
        }
        if (on == 2 || s.drisc_log_.size() != r->chip->tiles.size()) s.drisc_drop(r->chip->tiles.size());
        s.log_noc = uint8_t((s.log_noc & ~2u) | (on ? 2u : 0u));
    });
}

// How many DRISC log records tile has.
int orrery_drisc_log_count(void* h, uint32_t tile, uint64_t* n) {
    return guard([&] {
        const auto& v = ((Run*)h)->sim->drisc_log_;
        *n = tile < v.size() ? v[tile].size() : 0;
    });
}

// n of tile's DRISC log records from i on, 5 words each: t0, t1, addr, len | far << 32,
// kind | noc_kind << 8 | posted << 16 | noc << 24 (Sim::DriscRec)
int orrery_drisc_log_get(void* h, uint32_t tile, uint64_t i, uint64_t n, uint64_t* out) {
    return guard([&] {
        const Sim& s = *((Run*)h)->sim;
        ORRERY_CHECK(tile < s.drisc_log_.size(), "orrery_drisc_log_get: tile %u has no DRISC log", tile);
        std::vector<DriscRec> buf(size_t(std::min<uint64_t>(n, 65536)));  // (a piece at a time: the spilled records read back)
        for (uint64_t base = 0; base < n && !buf.empty();) {
            const uint64_t got = s.drisc_get(tile, i + base, std::min<uint64_t>(n - base, buf.size()), buf.data());
            if (!got) break;
            for (uint64_t k = 0; k < got; k++) {
                const DriscRec& e = buf[k];
                uint64_t* o = out + 5 * (base + k);
                o[0] = e.t0, o[1] = e.kind == 2 ? e.t0 + e.dt : 0, o[2] = e.addr, o[3] = e.len | (uint64_t(e.far) << 32);
                o[4] = e.kind | (uint64_t(e.noc_kind) << 8) | (uint64_t(e.posted) << 16) | (uint64_t(e.noc) << 24);
            }
            base += got;
        }
    });
}

// Takes cores out of reset as a host write of SOFT_RESET_0 would (bit set = held in reset).
int orrery_soft_reset(void* h, uint32_t tile, uint32_t value) {
    return guard([&] {
        Run* r = (Run*)h;
        Tile& t = *r->chip->tiles.at(tile);
        if (r->sim) r->chip->now = r->sim->now();
        ORRERY_CHECK(t.mmio_wr32(0xFF, 0xFFB121B0u, value) == Acc::Done, "soft reset");
    });
}

int orrery_set_done(void* h, const uint32_t* tiles, uint32_t n, uint32_t addr, uint32_t mask, uint32_t value) {
    return guard([&] {
        Run* r = (Run*)h;
        r->done_at.clear();
        for (uint32_t i = 0; i < n; i++) r->done_at.push_back({tiles[i], addr});
        if (r->sim)  // (the diagnostics' CB check: the program's cores run from its go, written next, to their DONE)
            for (uint32_t i = 0; i < n; i++) r->sim->diag_set_running(tiles[i]);
        r->done_mask = mask;
        r->done_value = value;
        r->done_t.assign(n, 0);
    });
}

int orrery_done_times(void* h, uint64_t* out, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        for (uint32_t i = 0; i < n && i < r->done_t.size(); i++) out[i] = r->done_t[i];
    });
}

// Runs to `until` cycles, until every done location holds its value, or (events > 0) until the engine has taken
// `events` events in all. Each done location's time is taken when a write to it is seen.
static void run_done(Run* r, uint64_t until, uint64_t events, uint64_t* out_t, int* out_done) {
    ORRERY_CHECK(r->sim, "orrery_start first");
    size_t left = 0;
    for (uint64_t d : r->done_t) left += d == 0;
    auto check = [&] {
        for (size_t i = 0; i < r->done_at.size() && left; i++) {
            if (r->done_t[i]) continue;
            auto [tile, addr] = r->done_at[i];
            if ((r->chip->tiles[tile]->l1.rd32(addr) & r->done_mask) != r->done_value) continue;
            r->done_t[i] = r->sim->now();
            left--;
        }
        return left == 0;
    };
    std::function<bool()> stop = nullptr;
    // check only after a write to a done word (and once at the start)
    r->sim->done_words.clear();
    for (auto [tile, addr] : r->done_at) {
        if (std::find(r->sim->done_words.begin(), r->sim->done_words.end(), addr) == r->sim->done_words.end())
            r->sim->done_words.push_back(addr);
        r->sim->add_go_word(addr);  // (orrery_set_done's: the program's DONE word)
    }
    uint64_t seen = ~0ull;
    auto gated = [&] {
        if (r->sim->done_writes == seen) return false;
        seen = r->sim->done_writes;
        return check();
    };
    const Stats& st = r->sim->stats;
    // (Sim::run asks stop() only after the first event and after done-word writes: the event count is its max_events)
    if (!r->done_at.empty()) stop = gated;
    ReadTrackCtl& tc = r->chip->track_ctl;
    tc.in_run = r->chip->tracking, tc.used = true, tc.events = &r->sim->stats.events;
    if (events && st.events >= events) *out_t = r->sim->now();
    else *out_t = r->sim->run(until, stop, events ? events : ~0ull);
    if (out_done) *out_done = r->done_at.empty() ? 0 : check();
    tc.in_run = false;
}

int orrery_run(void* h, uint64_t until, uint64_t* out_t, int* out_done) {
    return guard([&] { run_done((Run*)h, until, 0, out_t, out_done); });
}

// Runs until the engine has taken `events` events in all (stats.events), `until` cycles, or the done condition, as
// orrery_run; stops between events, so a clone made then goes on as the run would.
int orrery_run_events(void* h, uint64_t events, uint64_t until, uint64_t* out_t) {
    return guard([&] { run_done((Run*)h, until, events, out_t, nullptr); });
}

// Writes the bytes of [addr, addr + n) that still hold the host's content (read tracking on): what the host would
// have left there had it written `data` instead (the bytes the simulation has overwritten since are its own). space:
// a tile (its L1) or 0x10000 + a DRAM channel. *out_n: the bytes written.
int orrery_host_patch(void* h, uint32_t space, uint64_t addr, const void* data, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        Run* r = (Run*)h;
        SparseMem& m = space >= 0x10000u ? r->chip->dram.at(space - 0x10000u) : r->chip->tiles.at(space)->l1;
        ORRERY_CHECK(m.track, "host_patch needs read tracking");
        const uint8_t* d = (const uint8_t*)data;
        uint32_t k = 0;
        for (uint32_t i = 0; i < n; i++) {
            const uint64_t a = addr + i;
            const ReadTrack::Page* p = m.track->page(a / ReadTrack::kPage);
            const uint32_t off = uint32_t(a % ReadTrack::kPage);
            if (!p || !((p->host[off / 64] >> (off % 64)) & 1)) continue;
            uint8_t* pg = m.page_rw(a / SparseMem::kPage);  // (not write(): the byte stays the host's)
            pg[a % SparseMem::kPage] = d[i];
            k++;  // (no core watches it: a watched word was read, and these bytes were not)
        }
        *out_n = k;
    });
}

// Read tracking (ReadTrack in chip.h): on for every L1 and DRAM channel; call before anything is written.
int orrery_track(void* h) {
    return guard([&] { ((Run*)h)->chip->enable_tracking(); });
}

struct OrrerySeen {
    uint32_t space;  // the tile (its L1), or 0x10000 + a DRAM channel
    uint32_t epoch;
    uint64_t page;
    uint64_t bits[64];   // the bytes of the page first read in that epoch (host content)
    uint32_t first[64];  // per 64-byte line, the event of its first read (~0: none)
};

// The tracked reads: up to n records; *out_n gets how many there are.
int orrery_track_dump(void* h, OrrerySeen* out, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        Run* r = (Run*)h;
        uint32_t i = 0;
        auto put = [&](uint32_t space, const SparseMem& m) {
            if (!m.track) return;
            for (const auto& [k, sn] : m.track->seen) {
                if (i < n) {
                    OrrerySeen& o = out[i];
                    o.space = space, o.epoch = uint32_t(k >> 40), o.page = k & ((1ull << 40) - 1);
                    memcpy(o.bits, sn.bits, sizeof(o.bits));
                    memcpy(o.first, sn.first, sizeof(o.first));
                }
                i++;
            }
        };
        for (auto& t : r->chip->tiles) put(t->id, t->l1);
        for (size_t c = 0; c < r->chip->dram.size(); c++) put(0x10000u + uint32_t(c), r->chip->dram[c]);
        *out_n = i;
    });
}

struct OrreryStats {
    uint64_t events, hart_runs, yields, parks, wakes, tt_insts, noc_txns;
    uint64_t instret[5];
    uint64_t by_kind[4];
};

int orrery_stats(void* h, OrreryStats* s) {
    return guard([&] {
        const Stats& st = ((Run*)h)->sim->stats;
        s->events = st.events;
        s->hart_runs = st.hart_runs;
        s->yields = st.yields;
        s->parks = st.parks;
        s->wakes = st.wakes;
        s->tt_insts = st.tt_insts;
        s->noc_txns = st.noc_txns;
        for (int i = 0; i < 5; i++) s->instret[i] = st.instret[i];
        for (int i = 0; i < 4; i++) s->by_kind[i] = st.by_kind[i];
    });
}

struct OrreryHart {
    uint32_t pc, state;
    uint64_t t, instret, parked_cycles;
};

int orrery_hart(void* h, uint32_t tile, uint32_t rv, OrreryHart* out) {
    return guard([&] {
        Run* r = (Run*)h;
        const Hart& hh = r->chip->tiles.at(tile)->hart[rv];
        out->pc = hh.pc;
        out->instret = hh.instret;
        if (r->sim) {
            const Sim::HartInfo& hi = r->sim->hart_info(tile, rv);
            out->state = uint32_t(hi.state);
            out->t = hi.t;
            out->parked_cycles = hi.parked_cycles;
        } else {
            out->state = 0;
            out->t = 0;
            out->parked_cycles = 0;
        }
    });
}

// The words a parked core waits on (Sim::HartInfo::watched: up to n (address, the value it saw) pairs into out,
// address 0 an MMIO register's); returns how many there are (0: not parked, or no engine).
int orrery_hart_watched(void* h, uint32_t tile, uint32_t rv, uint32_t* out, uint32_t n) {
    Run* r = (Run*)h;
    if (!r->sim || tile >= r->chip->tiles.size() || rv >= 5) return 0;
    const Sim::HartInfo& hi = r->sim->hart_info(tile, rv);
    if (hi.state != Sim::HartInfo::Parked) return 0;
    for (uint32_t i = 0; i < n && i < hi.watched.size(); i++) out[2 * i] = hi.watched[i].first, out[2 * i + 1] = hi.watched[i].second;
    return int(hi.watched.size());
}

// orrery_hart for n (tile, rv) pairs at once.
int orrery_harts(void* h, uint32_t n, const uint32_t* tiles, const uint32_t* rvs, OrreryHart* out) {
    for (uint32_t i = 0; i < n; i++)
        if (int rc = orrery_hart(h, tiles[i], rvs[i], out + i)) return rc;
    return 0;
}

// A tile's mailboxes: out[4 writer + reader] the words its FIFO holds, out[16 + writer] the reader + 1 the writer is
// held on (its FIFO full; 0: none).
int orrery_mailboxes(void* h, uint32_t tile, uint8_t* out) {
    return guard([&] {
        const auto& t = *((Run*)h)->chip->tiles.at(tile);
        for (int w = 0; w < 4; w++) {
            for (int r = 0; r < 4; r++) out[4 * w + r] = t.mailbox_n[w][r];
            out[16 + w] = t.mailbox_blocked[w];
        }
    });
}

int orrery_count_pcs(void* h, int on) {
    return guard([&] { ((Run*)h)->sim->count_pcs = on != 0; });
}

// The pc histogram of one core: up to n (pc, count) pairs; *out_n gets how many there are.
int orrery_pc_counts(void* h, uint32_t tile, uint32_t rv, uint32_t* pcs, uint64_t* counts, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        const auto& m = ((Run*)h)->sim->pc_counts.at(tile * 5 + rv);
        uint32_t i = 0;
        for (auto [pc, c] : m) {
            if (i < n) {
                pcs[i] = pc;
                counts[i] = c;
            }
            i++;
        }
        *out_n = i;
    });
}

// The cycles each pc's steps took on one core (count_pcs; the waits for a step's sources included, a parked core's
// waits not): up to n (pc, cycles) pairs; *out_n gets how many there are.
int orrery_pc_cycles(void* h, uint32_t tile, uint32_t rv, uint32_t* pcs, uint64_t* cycles, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        const auto& m = ((Run*)h)->sim->pc_cycles.at(tile * 5 + rv);
        uint32_t i = 0;
        for (auto [pc, c] : m) {
            if (i < n) {
                pcs[i] = pc;
                cycles[i] = c;
            }
            i++;
        }
        *out_n = i;
    });
}

int orrery_wait_loops(void* h, uint32_t tile, uint32_t rv, uint32_t* lo_hi, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        const auto& w = ((Run*)h)->sim->wait_loops.at(tile * 5 + rv);
        for (uint32_t i = 0; i < w.size() && i < n; i++) {
            lo_hi[2 * i] = w[i].first;
            lo_hi[2 * i + 1] = w[i].second;
        }
        *out_n = uint32_t(w.size());
    });
}

// Cycles a core waited, by where (a parked loop's branch pc or a stalled instruction's pc), with count_pcs on.
int orrery_wait_cycles(void* h, uint32_t tile, uint32_t rv, uint32_t* pcs, uint64_t* cycles, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        const auto& m = ((Run*)h)->sim->wait_cycles.at(tile * 5 + rv);
        uint32_t i = 0;
        for (auto [p, c] : m) {
            if (i < n) pcs[i] = p, cycles[i] = c;
            i++;
        }
        *out_n = i;
    });
}

int orrery_wait_pcs(void* h, uint32_t tile, uint32_t rv, uint32_t* pcs, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        const auto& c = ((Run*)h)->sim->wait_pcs.at(tile * 5 + rv);
        for (uint32_t i = 0; i < c.size() && i < n; i++) pcs[i] = c[i];
        *out_n = uint32_t(c.size());
    });
}

int orrery_clock_pcs(void* h, uint32_t tile, uint32_t rv, uint32_t* pcs, uint32_t n, uint32_t* out_n) {
    return guard([&] {
        const auto& c = ((Run*)h)->sim->clock_pcs.at(tile * 5 + rv);
        for (uint32_t i = 0; i < c.size() && i < n; i++) pcs[i] = c[i];
        *out_n = uint32_t(c.size());
    });
}

// A core's integer registers (32) and, for its parked loop, the watched (address, value) pairs (up to 16).
int orrery_hart_regs(void* h, uint32_t tile, uint32_t rv, uint32_t* x32, uint32_t* watch32, uint32_t* n_watch) {
    return guard([&] {
        Run* r = (Run*)h;
        const Hart& hh = r->chip->tiles.at(tile)->hart[rv];
        memcpy(x32, hh.x, sizeof(hh.x));
        *n_watch = 0;
        if (r->sim) {
            const auto& loads = r->sim->hart_info(tile, rv).loads;
            for (size_t i = 0; i < loads.size() && i < 16; i++) {
                watch32[2 * i] = loads[i].first;
                watch32[2 * i + 1] = loads[i].second;
            }
            *n_watch = uint32_t(std::min<size_t>(loads.size(), 16));
        }
    });
}

int orrery_tensix_view(void* h, uint32_t tile, Sim::TtView* out) {
    return guard([&] { *out = ((Run*)h)->sim->tensix_view(tile); });
}

int orrery_tt_disasm(uint32_t word, char* buf, uint32_t n) {
    return guard([&] {
        TtInst in;
        std::string s = tt_decode(word, &in) || in.op ? tt_disasm(in) : "?";
        snprintf(buf, n, "%s", s.c_str());
    });
}

struct OrreryNoc {
    uint64_t t_issue, t_done;
    uint32_t tile, kind, noc, posted, far_coord, len;
    uint64_t local_addr, far_addr;
};

// A tile's NoC counters, as ttsim's oracle gives them: 2 NoCs x {atomic_resp, wr_ack, rd_resp, posted_atomic,
// nonposted_wr, posted_wr}.
int orrery_noc_counters(void* h, uint32_t tile, uint32_t* out12) {
    return guard([&] {
        const Tile& t = *((Run*)h)->chip->tiles.at(tile);
        for (int nn = 0; nn < 2; nn++) {
            const NocRegs& r = t.noc[nn];
            const uint32_t v[6] = {r.atomic_resp_received, r.wr_ack_received, r.rd_resp_received,
                                   r.posted_atomic_sent, r.nonposted_wr_req_sent, r.posted_wr_req_sent};
            memcpy(out12 + 6 * nn, v, sizeof(v));
        }
    });
}

// DRAM channel usage (Sim::chan_stats_on, a study: values unchanged): bin > 0 on (counts from now), 0 off.
int orrery_chan_stats_on(void* h, uint32_t bin) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(r->sim, "orrery_start first");
        r->sim->chan_stats_on(bin);
    });
}

// Channel ch's counts, [bin][kind 0 NoC read / 1 NoC write / 2 DMA][busy, waited, serves]: up to max words into out
// (out may be null), *n the words there are. *channels: the chip's DRAM channels.
int orrery_chan_stats(void* h, uint32_t ch, uint64_t* out, uint32_t max, uint32_t* n, uint32_t* channels) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(r->sim, "orrery_start first");
        const auto& v = r->sim->chan_stats(ch);
        *n = uint32_t(v.size());
        *channels = uint32_t(r->chip->dram.size());
        if (out) memcpy(out, v.data(), sizeof(uint64_t) * std::min<size_t>(max, v.size()));
    });
}

void orrery_trace(void* h, int on) {
    ((Run*)h)->sim->trace = on != 0;
    if (const char* e = getenv("ORRERY_TRACE_KINDS"); e && *e) ((Run*)h)->sim->trace_kinds = uint32_t(strtoul(e, nullptr, 0));
}
uint64_t orrery_trace_count(void* h) { return ((Run*)h)->sim->trace_evs.size(); }
// n events from i on: 6 words each (t0 lo, t0 hi, t1 lo, t1 hi, tile | kind << 16 | track << 24, n) and a, b
int orrery_trace_get(void* h, uint64_t i, uint64_t n, uint32_t* out) {
    return guard([&] {
        const auto& v = ((Run*)h)->sim->trace_evs;
        for (uint64_t k = 0; k < n && i + k < v.size(); k++) {
            const auto& e = v[i + k];
            uint32_t* o = out + 8 * k;
            o[0] = uint32_t(e.t0), o[1] = uint32_t(e.t0 >> 32), o[2] = uint32_t(e.t1), o[3] = uint32_t(e.t1 >> 32);
            o[4] = e.tile | (uint32_t(e.kind) << 16) | (uint32_t(e.track) << 24), o[5] = e.n, o[6] = e.a, o[7] = e.b;
        }
    });
}

// trace_tx (off by default): with trace, record per traced wait the NoC transaction that woke it (Sim::wake_tx)
void orrery_trace_tx(void* h, int on) { ((Run*)h)->sim->trace_tx = on != 0; }
uint64_t orrery_wake_tx_count(void* h) { return ((Run*)h)->sim->wake_tx.size(); }
// n entries from i on: per traced wait (in trace order), the waking transaction's index among the trace's NoC events,
// or 0xFFFFFFFF
int orrery_wake_tx_get(void* h, uint64_t i, uint64_t n, uint32_t* out) {
    return guard([&] {
        const auto& v = ((Run*)h)->sim->wake_tx;
        for (uint64_t k = 0; k < n && i + k < v.size(); k++) out[k] = v[i + k];
    });
}

// trace_tx: per traced wait (in trace order), its parked L1 word (Sim::wake_word): 5 words an entry (addr, v_park,
// v_wake, effects low, effects high), n entries from i on
uint64_t orrery_wake_word_count(void* h) { return ((Run*)h)->sim->wake_word.size(); }
int orrery_wake_word_get(void* h, uint64_t i, uint64_t n, uint32_t* out) {
    return guard([&] {
        const auto& v = ((Run*)h)->sim->wake_word;
        for (uint64_t k = 0; k < n && i + k < v.size(); k++) {
            const auto& w = v[i + k];
            uint32_t* o = out + 5 * k;
            o[0] = w.addr, o[1] = w.v_park, o[2] = w.v_wake, o[3] = uint32_t(w.effects), o[4] = uint32_t(w.effects >> 32);
        }
    });
}

// trace_tx: per traced NoC event (in trace order), what issued it (the waker word's encoding: 1 << 28 | hart, ...)
uint64_t orrery_tx_cause_count(void* h) { return ((Run*)h)->sim->tx_cause.size(); }
int orrery_tx_cause_get(void* h, uint64_t i, uint64_t n, uint32_t* out) {
    return guard([&] {
        const auto& v = ((Run*)h)->sim->tx_cause;
        for (uint64_t k = 0; k < n && i + k < v.size(); k++) out[k] = v[i + k];
    });
}

uint64_t orrery_read_resp_count(void* h) { return ((Run*)h)->sim->read_resps.size(); }
// n read responses from i on (Sim::ReadResp), 8 words each: t_ready lo / hi, t_done lo / hi, tile, noc | txn << 8,
// far coordinate, length
int orrery_read_resp_get(void* h, uint64_t i, uint64_t n, uint32_t* out) {
    return guard([&] {
        const auto& v = ((Run*)h)->sim->read_resps;
        for (uint64_t k = 0; k < n && i + k < v.size(); k++) {
            const auto& e = v[i + k];
            uint32_t* o = out + 8 * k;
            o[0] = uint32_t(e.t_ready), o[1] = uint32_t(e.t_ready >> 32), o[2] = uint32_t(e.t_done);
            o[3] = uint32_t(e.t_done >> 32), o[4] = e.tile, o[5] = e.noc | (uint32_t(e.txn) << 8), o[6] = e.far;
            o[7] = e.len;
        }
    });
}

uint64_t orrery_noc_count(void* h) { return ((Run*)h)->sim->noc_log.size(); }

int orrery_noc_get(void* h, uint64_t i, OrreryNoc* out) {
    return guard([&] {
        const NocLogEntry& e = ((Run*)h)->sim->noc_log.at(i);
        out->t_issue = e.t_issue;
        out->t_done = e.t_done;
        out->tile = e.tile;
        out->kind = e.x.kind;
        out->noc = e.x.noc;
        out->posted = e.x.posted;
        out->far_coord = e.x.kind == NocTxn::Multicast ? (e.x.mc_x0 | (e.x.mc_y0 << 6) | (e.x.mc_x1 << 12) | (e.x.mc_y1 << 18))
                                                       : e.x.far_coord;
        out->len = e.x.len;
        out->local_addr = e.x.local_addr;
        out->far_addr = e.x.far_addr;
    });
}

// ---------------------------------------------------------------- many chips (system.h)

// A register write from the host (as its write_reg): the tile's MMIO, then what may read it is woken.
int orrery_mmio_write(void* h, uint32_t tile, uint32_t addr, uint32_t value) {
    return guard([&] {
        Run* r = (Run*)h;
        Tile& t = *r->chip->tiles.at(tile);
        if (r->sim) r->chip->now = r->sim->now();
        ORRERY_CHECK(t.mmio_wr32(0xFD, addr, value) == Acc::Done, "host register write at 0x%x stalled", addr);
    });
}

int orrery_mmio_read(void* h, uint32_t tile, uint32_t addr, uint32_t* value) {
    return guard([&] {
        Run* r = (Run*)h;
        Tile& t = *r->chip->tiles.at(tile);
        if (r->sim) r->chip->now = r->sim->now();
        ORRERY_CHECK(t.mmio_rd32(0xFD, addr, value) == Acc::Done, "host register read at 0x%x stalled", addr);
    });
}

// A core's register (the boot code another core would have set: e.g. the stack pointer the base firmware leaves to
// an Ethernet core's firmware it jumps into).
int orrery_hart_set_reg(void* h, uint32_t tile, uint32_t rv, uint32_t reg, uint32_t value) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(reg >= 1 && reg < 32 && rv < 5, "register x%u of core %u", reg, rv);
        r->chip->tiles.at(tile)->hart[rv].x[reg] = value;
    });
}

// A core's local memory (as the core that ran before left it: e.g. an Ethernet core's base firmware's data).
int orrery_lmem_write(void* h, uint32_t tile, uint32_t rv, uint32_t off, const void* data, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        Tile& t = *r->chip->tiles.at(tile);
        ORRERY_CHECK(rv < 5 && off + n <= t.hart[rv].lmem_size, "local memory write of %u bytes at 0x%x", n, off);
        memcpy(t.lmem[rv].get() + off, data, n);
    });
}

// The physical coordinate and kind of a tile ('T', 'E' or 'D'), its channel for 'E' (Ethernet) and 'D' (DRAM).
int orrery_tile_info(void* h, uint32_t tile, uint32_t* coord, char* kind, uint32_t* chan) {
    return guard([&] {
        Run* r = (Run*)h;
        Tile& t = *r->chip->tiles.at(tile);
        *coord = t.phys_coord();
        *kind = t.kind;
        *chan = t.kind == 'D' ? t.dram_chan : t.eth_chan;
    });
}

// The DRAM tiles' RISCs (DRISC, chip.h Chip::add_dram_risc): one at every DRAM NoC endpoint, as tiles after the
// Ethernet ones. Before orrery_start (the engine sizes its per-tile state then). *out: how many (0: the chip has none).
int orrery_add_dram_risc(void* h, uint32_t* out) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->sim, "add the DRAM tiles' RISCs before orrery_start");
        r->chip->add_dram_risc();
        *out = r->chip->n_drisc;
    });
}

// A core out of reset at `pc` now (its local memory cleared, as the reset leaves it): a core whose release the run
// does not replay, e.g. a DRISC started at its firmware's entry.
int orrery_hart_start(void* h, uint32_t tile, uint32_t rv, uint32_t pc) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(rv < 5, "core %u", rv);
        Tile& t = *r->chip->tiles.at(tile);
        t.hart[rv].pc = pc;
        memset(t.lmem[rv].get(), 0, t.hart[rv].lmem_size);
        t.active_mask |= 1u << rv;
        if (r->sim) r->sim->wake_hart(tile, rv, r->sim->now());
    });
}

namespace {
struct SysRun {
    std::unique_ptr<System> sys;
    std::vector<Run*> runs;
};

// Every run with a done list (orrery_set_done) checked after a write to one of its words; true once all are done.
struct DoneCheck {
    std::vector<Run*> runs;
    std::vector<uint64_t> seen;
    explicit DoneCheck(const std::vector<Run*>& all) {
        for (Run* r : all)
            if (!r->done_at.empty()) {
                runs.push_back(r);
                r->sim->done_words.clear();
                for (auto [tile, addr] : r->done_at) {
                    if (std::find(r->sim->done_words.begin(), r->sim->done_words.end(), addr) == r->sim->done_words.end())
                        r->sim->done_words.push_back(addr);
                    r->sim->add_go_word(addr);  // (orrery_set_done's: the programs' DONE words)
                }
            }
        seen.assign(runs.size(), ~0ull);
    }
    bool check_run(Run* r) {
        bool all = true;
        for (size_t i = 0; i < r->done_at.size(); i++) {
            if (r->done_t[i]) continue;
            auto [tile, addr] = r->done_at[i];
            if ((r->chip->tiles[tile]->l1.rd32(addr) & r->done_mask) != r->done_value) {
                all = false;
                continue;
            }
            r->done_t[i] = r->sim->now();
        }
        return all;
    }
    bool operator()() {
        bool all = true;
        for (size_t k = 0; k < runs.size(); k++) {
            Run* r = runs[k];
            if (r->sim->done_writes != seen[k]) {
                seen[k] = r->sim->done_writes;
                if (!check_run(r)) all = false;
            } else {
                for (uint64_t d : r->done_t) all &= d != 0;
            }
        }
        return !runs.empty() && all;
    }
};
}  // namespace

// links: n * n_chan pairs (chip, channel) of the other end, or (-1, -1). Every run started (orrery_start).
int orrery_system_new(void** runs, uint32_t n, const int32_t* links, uint32_t n_chan, uint64_t window, uint32_t threads,
                    void** out) {
    return guard([&] {
        auto sr = new SysRun();
        std::vector<Sim*> sims;
        std::vector<std::vector<System::Link>> l(n);
        for (uint32_t i = 0; i < n; i++) {
            Run* r = (Run*)runs[i];
            ORRERY_CHECK(r->sim, "chip %u: orrery_start first", i);
            sr->runs.push_back(r);
            sims.push_back(r->sim.get());
            l[i].resize(n_chan);
            for (uint32_t c = 0; c < n_chan; c++) l[i][c] = {links[2 * (i * n_chan + c)], links[2 * (i * n_chan + c) + 1]};
        }
        sr->sys = std::make_unique<System>(std::move(sims), std::move(l), window, threads);
        *out = sr;
    });
}

void orrery_system_free(void* h) { delete (SysRun*)h; }

// The system on to `at` (the host's next action then), its clock moved there if nothing was left to run.
static void system_to(System& s, uint64_t at) {
    s.run(at, nullptr);
    if (s.now < at) {
        s.now = at;
        for (Sim* x : s.sims) x->advance_to(at);
    }
}

// Runs the chips to `until`, or until every run with a done list is done (*out_done). With host_poll (Timing): each
// done word's time is that of the write that made it hold, and the run ends host_poll cycles after the last one
// (whatever the system's windows); without, the time each is seen at a window's end, and the run ends there.
int orrery_system_run(void* h, uint64_t until, uint64_t* out_t, int* out_done) {
    return guard([&] {
        SysRun* sr = (SysRun*)h;
        System& s = *sr->sys;
        s.level();
        DoneCheck done(sr->runs);
        std::function<bool()> stop = nullptr;
        if (!done.runs.empty()) stop = [&] { return done(); };
        const uint64_t poll = done.runs.empty() ? 0 : done.runs[0]->sim->tm.host_poll;
        if (!poll) {
            *out_t = s.run(until, stop);
            *out_done = done.runs.empty() ? 0 : done();
            return;
        }
        ORRERY_CHECK(poll >= s.window, "host_poll %llu is shorter than the system's window %llu", (unsigned long long)poll,
                   (unsigned long long)s.window);
        std::vector<std::function<void(uint32_t, uint32_t, uint64_t)>> prev;
        for (Run* r : done.runs) {
            prev.push_back(r->sim->on_done_write);
            auto pv = prev.back();
            r->sim->on_done_write = [r, pv](uint32_t tl, uint32_t a, uint64_t tw) {
                if (pv) pv(tl, a, tw);
                for (size_t i = 0; i < r->done_at.size(); i++)
                    if (!r->done_t[i] && r->done_at[i].first == tl && r->done_at[i].second == a &&
                        (r->chip->tiles[tl]->l1.rd32(a) & r->done_mask) == r->done_value)
                        r->done_t[i] = tw;
            };
        }
        auto restore = [&] {
            for (size_t k = 0; k < done.runs.size(); k++) done.runs[k]->sim->on_done_write = prev[k];
        };
        try {
            s.run(until, stop);
        } catch (...) {
            restore();
            throw;
        }
        restore();
        *out_done = done();
        if (*out_done) {
            uint64_t last = 0;
            for (Run* r : done.runs)
                for (uint64_t d : r->done_t) last = std::max(last, d);
            system_to(s, last + poll);  // (>= the window's end: the last DONE was in the last window)
        }
        *out_t = s.now;
    });
}

// Runs the chips until chip `chip`'s tile word (masked) holds `value` (as the host polls it), or `until`.
int orrery_system_wait(void* h, uint32_t chip, uint32_t tile, uint32_t addr, uint32_t mask, uint32_t value,
                     uint64_t until, uint64_t* out_t, int* out_ok) {
    return guard([&] {
        SysRun* sr = (SysRun*)h;
        sr->sys->level();
        Run* r = sr->runs.at(chip);
        Tile& t = *r->chip->tiles.at(tile);
        auto ok = [&] { return (t.l1.rd32(addr) & mask) == (value & mask); };
        *out_ok = ok();
        if (*out_ok) {
            *out_t = sr->sys->now;
            return;
        }
        System& s = *sr->sys;
        Sim& sim = *r->sim;
        const uint64_t poll = sim.tm.host_poll;
        if (!poll) {  // (the host acts at the end of the window the write fell in)
            *out_t = s.run(until, [&] { return ok(); });
            *out_ok = ok();
            return;
        }
        ORRERY_CHECK(poll >= s.window, "host_poll %llu is shorter than the system's window %llu",
                   (unsigned long long)poll, (unsigned long long)s.window);
        // the time of the write that made the word hold (a done word of the chip's engine for the wait), then the
        // system on to that time + host_poll: the host's next action then, whatever the windows
        uint64_t t_ok = ~0ull;
        auto prev = sim.on_done_write;
        auto& dw = sim.done_words;
        const bool added = std::find(dw.begin(), dw.end(), addr) == dw.end();
        if (added) dw.push_back(addr);
        sim.on_done_write = [&](uint32_t tl, uint32_t a, uint64_t tw) {
            if (prev) prev(tl, a, tw);
            if (t_ok == ~0ull && tl == tile && a == addr && ok()) t_ok = tw;
        };
        try {
            s.run(until, [&] { return t_ok != ~0ull || ok(); });
        } catch (...) {
            sim.on_done_write = prev;
            if (added) dw.erase(std::find(dw.begin(), dw.end(), addr));
            throw;
        }
        sim.on_done_write = prev;
        if (added) dw.erase(std::find(dw.begin(), dw.end(), addr));
        ORRERY_CHECK(t_ok != ~0ull || !ok(), "orrery_system_wait: chip %u tile %u word 0x%x holds without a write seen",
                   chip, tile, addr);
        if (t_ok != ~0ull) system_to(s, t_ok + poll);  // (>= the window's end: the write was in the last window)
        *out_t = s.now;
        *out_ok = ok();
    });
}

// windows, skipped gaps, messages, now
int orrery_system_stats(void* h, uint64_t* out4) {
    return guard([&] {
        System& s = *((SysRun*)h)->sys;
        out4[0] = s.windows;
        out4[1] = s.skips;
        out4[2] = s.messages;
        out4[3] = s.now;
    });
}

// Where the system's wall time went (System::Prof): out7 = window, chips summed, slowest chip summed, hand-over, scan,
// stop (ns); chips[n] (if not null) each chip's runs; with tags / ns (if not null, room for cap) every (chip, tag, ns)
// entry flattened as chip << 48 | (tag + 1) in tags; *count gets how many entries there are.
int orrery_system_prof(void* h, uint64_t* out6, uint64_t* chips, uint64_t* tags, uint64_t* ns, uint32_t cap,
                     uint32_t* count) {
    return guard([&] {
        System& s = *((SysRun*)h)->sys;
        const auto& p = s.prof;
        uint64_t v[6] = {p.window_ns, p.chips_ns, p.chip_max_ns, p.handover_ns, p.scan_ns, p.stop_ns};
        for (int i = 0; i < 6; i++) out6[i] = v[i];
        if (chips)
            for (size_t i = 0; i < p.chip_ns.size(); i++) chips[i] = p.chip_ns[i];
        uint32_t n = 0;
        for (size_t c = 0; c < p.tag_ns.size(); c++)
            for (auto [tag, d] : p.tag_ns[c]) {
                if (tags && n < cap) {
                    tags[n] = (uint64_t(c) << 48) | uint64_t(tag + 1);
                    ns[n] = d;
                }
                n++;
            }
        *count = n;
    });
}

// The system's clock to `t` (if later), and every chip's engine to the system's clock: what the host does next
// (writes, resets) happens then.
int orrery_system_set_now(void* h, uint64_t t) {
    return guard([&] {
        ((SysRun*)h)->sys->set_now(t);
    });
}

// ---------------------------------------------------------------- a dispatcher (many chips)

// Queues a program on a chip: the host write blob (host.cpp: payload ranges, then writes, the go last), its cores, its
// go word, the gap after the previous program's last DONE, a tag for the results.
int orrery_dispatch_add(void* h, const void* blob, uint32_t n, const uint32_t* cores, uint32_t n_cores, uint32_t go,
                      uint64_t gap, int64_t tag) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(r->sim, "orrery_start first");
        Run::Launch l;
        l.blob.assign((const uint8_t*)blob, (const uint8_t*)blob + n);
        l.cores.assign(cores, cores + n_cores);
        l.go = go;
        l.gap = gap;
        l.tag = tag;
        Run::parse_snaps(l);
        if (r->snap_mode < 0) r->snap_mode = getenv("ORRERY_SNAP_EARLY") ? atoi(getenv("ORRERY_SNAP_EARLY")) : 1;
        // (a program running with nothing queued behind it: this one's kernel config (orrery_dispatch_pre's preload)
        // and the routing of remote writes into its snapshot records start from now, where the threads stopped the
        // run: counted with the starved launches, not exact; with orrery_system_dispatch_low's low >= 2 it does not
        // happen)
        if (r->dq.empty() && r->dq_active) r->dq_starved++;
        if (r->dq.empty()) r->snap_index(l, +1);  // (the queue's first only: Run::remote_write)
        r->dq.push_back(std::move(l));
        if (!r->sim->on_remote_write)
            r->sim->on_remote_write = [r](uint32_t c, uint64_t a, uint32_t n, const uint8_t* d) { r->remote_write(c, a, n, d); };
        if (!r->sim->on_done_write)
            r->sim->on_done_write = [r](uint32_t tile, uint32_t addr, uint64_t t) { r->done_write(tile, addr, t); };
        if (!r->sim->on_host_blob && getenv("ORRERY_SNAP_CMP")) {
            static FILE* cf = fopen(getenv("ORRERY_SNAP_CMP"), "a");
            r->cmp_f = cf;
            if (cf) r->sim->on_host_blob = [r](const uint8_t* p, size_t n) { r->cmp_blob(p, n); };
        }
        // (the dispatcher writes the waiting cores' next launch messages at once inside a step unless
        // dispatch_late_defer: the engine in key order then, Timing::dispatch_late_defer)
        if (r->tm.dispatch_preload && !r->tm.dispatch_late_defer) r->sim->tile_batch_off();
    });
}

// dispatch_preload: the launch messages and kernel config of the program queued last (a host write blob, with the
// preload flag set in its launch messages), where its launch message is, and its kernel groups. Written ahead of the
// go (Run::schedule_next_pre); its main blob (orrery_dispatch_add) then holds the snapshots and the go only.
int orrery_dispatch_pre(void* h, const void* pre, uint32_t n, uint32_t launch_addr, uint32_t groups) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->dq.empty(), "orrery_dispatch_pre: nothing queued");
        Run::Launch& l = r->dq.back();
        l.pre.assign((const uint8_t*)pre, (const uint8_t*)pre + n);
        l.pre_idx.build(l.pre, r->chip->tiles.size());
        l.launch_addr = launch_addr;
        l.groups = groups;
        l.has_pre = true;
        {  // (the kernel config's extent: the pre blob's L1 writes but the launch message)
            const uint8_t* p = l.pre.data();
            const uint8_t* e = p + l.pre.size();
            auto u32 = [&]() { uint32_t v; memcpy(&v, p, 4); p += 4; return v; };
            const uint32_t nr = u32();
            p += 12 * size_t(nr);
            while (p < e) {
                const uint32_t tile0 = u32(), addr = u32();
                uint32_t len;
                if (tile0 & 0x40000000u) {
                    len = uint32_t(host_image_size(u32()));
                } else {
                    len = u32();
                    p += len;
                }
                if ((tile0 & 0x80000000u) || (addr >= launch_addr && addr < launch_addr + 144)) continue;
                uint32_t id = ~0u;
                if (tile0 & 0x40000000u) memcpy(&id, p - 4, 4);
                std::array<uint32_t, 3> iv{addr, len, id};
                if (std::find(l.cfg.begin(), l.cfg.end(), iv) == l.cfg.end()) l.cfg.push_back(iv);
            }
        }
        if (r->dq.size() == 1 && r->dq_active && !r->nxt_pre) r->schedule_next_pre(r->sim->now());
    });
}

// The go's arrival by core (dispatch_preload's dispatcher): tiles[i] gets its go offs[i] cycles after the program's go
// (on the device the worker grid's cores get it column by column, 0..730 cycles apart, whatever the program). n 0: at once.
int orrery_dispatch_go_offsets(void* h, const uint32_t* tiles, const uint32_t* offs, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        r->go_off.clear();
        for (uint32_t i = 0; i < n; i++) {
            if (r->go_off.size() <= tiles[i]) r->go_off.resize(tiles[i] + 1, 0);
            r->go_off[tiles[i]] = offs[i];
        }
    });
}

// The last queued program waits for the kernel config ring: its go no earlier than `w` cycles after the DONE of the
// program `ago` launches before it on this chip (orrery's dispatch_ring: the trace allocator's stall and the write).
// dispatch_w_bin: the program queued last takes `cycles` more for the dispatcher's write of its config (its binaries
// sent: orrery.ring.waits' bins), added to pre_cycles.
int orrery_dispatch_pre_extra(void* h, uint64_t cycles) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->dq.empty(), "orrery_dispatch_pre_extra: nothing queued");
        r->dq.back().pre_extra = cycles;
    });
}

// dispatch_w_rta: the program queued last gives `n` of its cores runtime args of their own (the dispatcher writes
// those core by core; the rest of the launch goes by multicast): pre_cycles' per-core term counts these
int orrery_dispatch_pre_rta(void* h, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->dq.empty(), "orrery_dispatch_pre_rta: nothing queued");
        r->dq.back().rta = n;
    });
}

int orrery_dispatch_host_gap(void* h, uint64_t cycles) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->dq.empty(), "orrery_dispatch_host_gap: nothing queued");
        r->dq.back().host_gap = cycles;
    });
}

int orrery_dispatch_wait(void* h, uint32_t ago, uint64_t w) {
    return guard([&] {
        Run* r = (Run*)h;
        ORRERY_CHECK(!r->dq.empty(), "orrery_dispatch_wait: nothing queued");
        r->dq.back().ago = ago;
        r->dq.back().w = w;
    });
}

// An image every chip's host write blobs may name (host.cpp): its id.
uint32_t orrery_image_add(const void* data, uint32_t n) { return host_image_add((const uint8_t*)data, n); }
void orrery_images_clear() { host_images_clear(); }

// A part of a system: drop what is sent on a channel whose other end is not simulated.
int orrery_system_drop_unlinked(void* h, int on) {
    return guard([&] { ((SysRun*)h)->sys->drop_unlinked = on != 0; });
}

// The message log (System::msg_log): on >= 0 turns it on / off (gap: cycles between two entries of one pair, 0: keep
// the gap); copies out up to cap entries (t, from << 32 | to; the oldest first) and drops them from the log; *count
// gets how many were copied, *lost the entries not kept for the cap so far.
int orrery_system_msglog(void* h, int on, uint64_t gap, uint64_t* out, uint32_t cap, uint32_t* count, uint64_t* lost) {
    return guard([&] {
        System& s = *((SysRun*)h)->sys;
        if (on >= 0) s.msg_log_on = on != 0;
        if (gap) s.msg_log_gap = gap;
        const uint32_t n = uint32_t(std::min<size_t>(cap, s.msg_log.size()));
        for (uint32_t i = 0; i < n; i++) {
            out[2 * i] = s.msg_log[i].t;
            out[2 * i + 1] = (uint64_t(s.msg_log[i].from) << 32) | s.msg_log[i].to;
        }
        s.msg_log.erase(s.msg_log.begin(), s.msg_log.begin() + n);
        *count = n;
        *lost = s.msg_log_lost;
    });
}

uint32_t orrery_dispatch_done_count(void* h) { return uint32_t(((Run*)h)->dq_done.size()); }

// Records each program's kernel span (Run::kspan_core): the profiler buffers' address and layout (control words, a
// RISC's vector words) and the static ids of the *-KERNEL zones.
int orrery_dispatch_kspan(void* h, uint32_t addr, uint32_t control_words, uint32_t vector_words, const uint16_t* ids,
                        uint32_t n_ids) {
    return guard([&] {
        Run* r = (Run*)h;
        r->ks_on = true;
        r->ks_addr = addr, r->ks_ctl = control_words, r->ks_vec = vector_words;
        r->ks_ids.assign(ids, ids + n_ids);
    });
}

// With orrery_dispatch_kspan: also each program's per-RISC kernel spans, the cores' start spread and the longest /
// shortest core span (statistics only).
int orrery_dispatch_kspan_detail(void* h, int on) {
    return guard([&] {
        Run* r = (Run*)h;
        r->kd_on = on != 0;
        r->kd_reset();
    });
}

// With orrery_dispatch_kspan: also each core's each RISC's KERNEL start and end per program (statistics only; the
// device profiler's per-core kernel rows), read with orrery_dispatch_kcore_rows.
int orrery_dispatch_kcores(void* h, int on) {
    return guard([&] {
        Run* r = (Run*)h;
        r->kc_on = on != 0;
    });
}
uint32_t orrery_dispatch_kcore_count(void* h) { return uint32_t(((Run*)h)->dq_kcore.size()); }
// The rows so far, 6 numbers each: the program's index among the chip's done ones, the core's physical x, y, the RISC
// (0 BRISC, 1 NCRISC, 2 .. 4 TRISC0 .. 2), the KERNEL start and end in cycles from the program's go (~0u: none).
int orrery_dispatch_kcore_rows(void* h, uint32_t* out, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        for (uint32_t i = 0; i < n && i < r->dq_kcore.size(); i++) {
            const auto& k = r->dq_kcore[i];
            uint32_t* o = out + 6 * i;
            o[0] = k.prog, o[1] = k.px, o[2] = k.py, o[3] = k.rv, o[4] = k.s, o[5] = k.e;
        }
    });
}

// The details of the programs done, 13 numbers each: BRISC, NCRISC, TRISC0, TRISC1, TRISC2 earliest KERNEL start
// (~0: none), the same five latest ends (0: none), the cores' start spread, the longest and shortest core span.
int orrery_dispatch_kdetails(void* h, uint64_t* out, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        for (uint32_t i = 0; i < n && i < r->dq_kdetail.size(); i++)
            for (int j = 0; j < 13; j++) out[13 * i + j] = r->dq_kdetail[i][j];
    });
}

// The kernel spans of the programs done (as orrery_dispatch_done; ~0 / 0: no marker seen).
int orrery_dispatch_kspans(void* h, uint64_t* lo, uint64_t* hi, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        for (uint32_t i = 0; i < n && i < r->dq_kspan.size(); i++) lo[i] = r->dq_kspan[i][0], hi[i] = r->dq_kspan[i][1];
    });
}

// The programs queued on a chip and not yet launched; whether the caller has more for it (see orrery_system_dispatch_low).
uint32_t orrery_dispatch_queued(void* h) { return uint32_t(((Run*)h)->dq.size()); }
void orrery_dispatch_more(void* h, int more) {
    Run* r = (Run*)h;
    r->dq_more = more != 0;
    if (!more && r->dq.empty()) r->dq_dry = false;  // (it ran out, and nothing more comes: no late launch to count)
}
uint32_t orrery_dispatch_starved(void* h) { return ((Run*)h)->dq_starved; }

int orrery_dispatch_done(void* h, int64_t* tags, uint64_t* go, uint64_t* end, uint32_t n) {
    return guard([&] {
        Run* r = (Run*)h;
        for (uint32_t i = 0; i < n && i < r->dq_done.size(); i++) {
            tags[i] = int64_t(r->dq_done[i][0]);
            go[i] = r->dq_done[i][1];
            end[i] = r->dq_done[i][2];
        }
    });
}

// A dispatcher's run that stopped done or at `until`: every chip on to one time for the host. By per-chip horizons the
// chips stand wherever the threads let them run to (each within System::lead() of the earliest send), so the time is
// the last DONE + lead() (or `until`), from simulated times only: the same input gives the same end and the same
// chips' state there, at any thread count or speed. The windows' path ends at a window's end.
static void level_done(SysRun* sr, uint64_t until) {
    System& s = *sr->sys;
    if (!s.async_path()) return s.level();
    uint64_t fin = 0, hi = 0;
    for (Run* r : sr->runs)
        if (!r->dq_done.empty()) fin = std::max(fin, r->dq_done.back()[2]);
    for (uint32_t i = 0; i < s.sims.size(); i++) hi = std::max(hi, s.clock(i));
    const uint64_t lead_end = fin > ~0ull - s.lead() ? ~0ull : fin + s.lead();
    s.level_to(std::max(hi, std::min(until, lead_end)));
}

// Starts every chip's queue (its first program `gap` after the system's now) and runs until every queue is empty and
// its last program done, or `until`. *out_done: all done.
int orrery_system_dispatch(void* h, uint64_t until, uint64_t* out_t, int* out_done) {
    return guard([&] {
        SysRun* sr = (SysRun*)h;
        System& s = *sr->sys;
        for (uint32_t i = 0; i < s.sims.size(); i++) s.sims[i]->advance_to(s.clock(i));
        for (uint32_t i = 0; i < sr->runs.size(); i++)
            if (!sr->runs[i]->dq_active && !sr->runs[i]->dq.empty()) sr->runs[i]->launch_next(s.clock(i));
        auto idle = [&] {
            for (Run* r : sr->runs)
                if (r->dq_active || !r->dq.empty()) return false;
            return true;
        };
        // (per chip after its run: the system stops once every chip's queue is done)
        std::vector<char> done_q(sr->runs.size());
        size_t n_done = 0;
        auto chip_stop = [&](uint32_t i) {
            const bool d = !sr->runs[i]->dq_active && sr->runs[i]->dq.empty();
            if (d != bool(done_q[i])) n_done += d ? 1 : -1, done_q[i] = d;
            return n_done == done_q.size();
        };
        for (uint32_t i = 0; i < sr->runs.size(); i++) chip_stop(i);
        // (nothing queued anywhere: per-chip horizons would run the chips some way, as far as the threads get before
        // the first stop; the windows' path runs a window)
        if (!(s.async_path() && idle())) s.run_async(until, chip_stop);
        level_done(sr, until);
        *out_t = s.now;
        *out_done = idle();
    });
}

// As orrery_system_dispatch, but also stops (at a window's end) once a chip that has more programs (orrery_dispatch_more)
// has fewer than `low` queued: the caller queues more and calls again. With low >= 2 a chip never runs out of queued
// programs, so the result is that of queuing everything at the start.
// Whether the system can never move again by itself (the caller's dispatch loop asks when a call came back without
// the time moving): no chip has an event left (no core running, no NoC transfer, message or host write on its way:
// every core that is not done is parked on a word nobody will write), some chip is running a program, and no chip is
// waiting for the caller's next programs (its queue empty while the caller has more). 1 then: a deadlock (the device
// would hang there; orrery_hart_watched names what the parked cores wait on).
int orrery_system_stalled(void* h) {
    SysRun* sr = (SysRun*)h;
    bool running = false;
    for (Run* r : sr->runs) {
        if (!r->dq_active && r->dq.empty() && r->dq_more) return 0;  // (starved: the caller queues more)
        running |= r->dq_active;
    }
    if (!running) return 0;
    for (Sim* s : sr->sys->sims)
        if (s->next_event() != ~uint64_t(0)) return 0;
    return 1;
}

int orrery_system_dispatch_low(void* h, uint64_t until, uint32_t low, uint64_t* out_t, int* out_done) {
    return guard([&] {
        SysRun* sr = (SysRun*)h;
        System& s = *sr->sys;
        // (with per-chip horizons the chips may stand at different times, each at or after now: a chip's own)
        for (uint32_t i = 0; i < s.sims.size(); i++) s.sims[i]->advance_to(s.clock(i));
        for (uint32_t i = 0; i < sr->runs.size(); i++) {
            Run* r = sr->runs[i];
            if (!r->dq_active && !r->dq.empty()) {
                if (r->dq_dry) r->dq_starved++;  // (it ran out before the caller queued more: not exact)
                r->dq_dry = false;
                r->launch_next(s.clock(i));
            }
        }
        auto idle = [&] {
            for (Run* r : sr->runs)
                if (r->dq_active || !r->dq.empty()) return false;
            return true;
        };
        // (per chip after its run, as System::run_async asks: it wants more programs, or every chip's queue is done)
        std::vector<char> done_q(sr->runs.size());
        size_t n_done = 0;
        auto chip_stop = [&](uint32_t i) {
            Run* r = sr->runs[i];
            const bool d = !r->dq_active && r->dq.empty();
            if (d != bool(done_q[i])) n_done += d ? 1 : -1, done_q[i] = d;
            return (r->dq_more && r->dq.size() < low) || n_done == done_q.size();
        };
        for (uint32_t i = 0; i < sr->runs.size(); i++) chip_stop(i);
        // (stopped for more programs, the chips stay where they are; done or at `until`, together for the host.
        // Nothing queued anywhere: no run on per-chip horizons, see orrery_system_dispatch)
        *out_t = s.async_path() && idle() ? s.now : s.run_async(until, chip_stop);
        *out_done = idle();
        if (*out_done || *out_t >= until) {
            level_done(sr, until);
            *out_t = s.now;
        }
    });
}

}  // extern "C"
