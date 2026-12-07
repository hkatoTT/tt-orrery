// SPDX-License-Identifier: Apache-2.0
// orrery: the timing engine for one chip (orrery's own; not from ttsim).
//
// Every agent keeps its own clock: each RV32 core, each Tensix thread. An agent runs ahead on its
// own state (registers, local memory) and is held (Acc::Yield) at an access to anything shared
// until no other agent or pending effect is earlier, so shared state changes in time order.
// A core that loops reading the same values with nothing else changing is parked until one of the
// locations it reads is written (wait detection), so waiting costs nothing to simulate.
// NoC and DRAM transfers are flows through servers (each tile's NIU in and out per NoC, each DRAM
// channel) with hop latency; their effects (data, counters) land as events. Tensix instructions
// occupy their unit for a cost from a table; only the control state (Src valid bits, semaphores,
// mutexes, config, GPRs) is kept; no tile data is computed.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <thread>
#include <cstdint>
#include <deque>
#include <functional>
#include <queue>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <memory>
#include <vector>

#include "chip.h"
#include "orrery.h"
#include "tensix_isa.h"

namespace orrery {

struct CfgField;

// Cycle costs. Defaults are placeholders until calibrated against device zones; the carrier sets
// them from data (orrery/data/<chip>/timing.json).
// A map from a register's word address to a 64-bit value (0: absent), open addressing with linear probing, the
// capacity a power of two at most half full (Sim::mmio_last_: looked up at every MMIO load, written at every MMIO
// store; std::unordered_map's nodes cost more there than the rest of the step).
struct WordMap {
    // (an entry's key and value side by side: one cache line a lookup; 8 words in a row share a group of 8 slots, the
    // groups spread by a hash, so a core writing a register block finds its words' slots together)
    struct Ent {
        uint32_t key;  // address | 1 (0: empty; addresses are word aligned)
        uint32_t val;  // (a 32-bit write sequence, MmioLoaded::wseq: 8 bytes an entry, not 16 with padding, so a lookup's
                       // group of 8 slots is one cache line, not two; speed only)
    };
    std::vector<Ent> e;
    uint32_t n = 0;
    uint64_t get(uint32_t addr) const {
        if (e.empty()) return 0;
        const uint32_t m = uint32_t(e.size()) - 1, k = addr | 1;
        for (uint32_t i = hash(addr) & m;; i = (i + 1) & m) {
            if (e[i].key == k) return e[i].val;
            if (e[i].key == 0) return 0;
        }
    }
    void set(uint32_t addr, uint64_t v) {
        if (2 * (n + 1) > e.size()) grow();
        const uint32_t m = uint32_t(e.size()) - 1, k = addr | 1;
        for (uint32_t i = hash(addr) & m;; i = (i + 1) & m) {
            if (e[i].key == k) {
                e[i].val = v;
                return;
            }
            if (e[i].key == 0) {
                e[i] = {k, uint32_t(v)}, n++;
                return;
            }
        }
    }
    size_t size() const { return n; }
    size_t capacity() const { return e.capacity(); }

private:
    static uint32_t hash(uint32_t a) { return ((((a >> 5) * 0x9E3779B1u) >> 7) << 3) | ((a >> 2) & 7); }
    void grow() {
        std::vector<Ent> old = std::move(e);
        e.assign(old.empty() ? 64 : old.size() * 2, Ent{0, 0});
        n = 0;
        for (const Ent& x : old)
            if (x.key) set(x.key & ~1u, x.val);
    }
};

struct Timing {
    uint32_t cpi[size_t(Cls::Count)];  // cycles a RISC instruction holds its core, by class
    uint32_t noc_issue = 8;             // command register write to the first flit
    uint32_t noc_bytes_per_cycle = 64;  // per NIU direction per NoC
    // eth_noc_bytes_per_cycle (0: noc_bytes_per_cycle): an Ethernet tile's NIU moves a unicast write's data
    // at this rate, out (the fabric router's writes to the workers and to the next router) and in (the workers' and
    // the other routers' writes into its buffers); its L1 is shared with the MAC (the fabric pass-through bench,
    // examples/captures/fab_ar)
    uint32_t eth_noc_bytes_per_cycle = 0;
    uint32_t noc_hop = 4;               // per router hop
    // noc_return_wrap 1: a read's data, a write's ack and an atomic's reply come back on the same NoC its way round
    // (NoC 0 +x / +y, NoC 1 -x / -y: from the far tile to this one, hops(noc, far, me)), so a round trip in one row is the
    // whole row's ring (measured: a 64-byte L1 read along row 0 takes the same 228 cycles at every distance, along
    // column 0 188, to the far corner 340, from its own core 76). 0: back over as many hops as the request went
    uint32_t noc_return_wrap = 0;
    uint32_t noc_link_bytes_per_cycle = 0;  // per router link (0: links not modelled, only the NIUs)
    // noc_link_resp_bytes_per_cycle (0: noc_link_bytes_per_cycle): a read's data on its way back takes the
    // links at this rate (for studies: the remote-L1 8 KB reads of a two-stage row all-reduce)
    uint32_t noc_link_resp_bytes_per_cycle = 0;
    // noc_l1_read_bytes_per_cycle / noc_l1_read_latency (0: noc_bytes_per_cycle / none): a read served by
    // another core's L1 leaves that core's NIU at this rate, this many cycles after the request reaches it (a study,
    // the remote-L1 8 KB reads of the two-stage row all-reduce; DRAM's reads keep the DRAM endpoint's own timing)
    uint32_t noc_l1_read_bytes_per_cycle = 0;
    uint32_t noc_l1_read_latency = 0;
    // noc_l1_read_cut_through (0: off): a read served by another core's L1 goes onto the links as its far end starts
    // sending it (its head), not once its last byte has left: off, the bytes' serialization counts twice, at the far
    // end's NIU and on the links (one 8 KB read: 496 cycles on the device, 621 with it off).
    // 2: the same for a DRAM endpoint's read: its data goes onto the links as the channel streams it (the head dram_latency after the channel starts this read, the tail when the
    // channel ends + dram_latency), not after the channel has served all of it (a lone 2 KB read: dprobe 562 -> 528
    // cycles, device 528; mread's lone 2 x 4 KB 912 -> 842, device 814)
    uint32_t noc_l1_read_cut_through = 0;
    uint32_t noc1_y_first = 1;          // NoC 1's dimension order (1: y then x; 0: x then y, as NoC 0)
    uint32_t noc_link_mode = 2;         // 1: a packet takes the links one after another (its waits add up); 2: its flits
                                        // interleave with the others' on every link at once (the longest wait counts);
                                        // 3: fluid: each link carries at most rate x window bytes a time window, the
                                        // flows crossing it filling the windows in turn; 4: as 2, but a link's rate is
                                        // shared by its input ports in turn (the router's round robin: injected here,
                                        // through from the same dimension, turned in from the other), each port's
                                        // packets one after another (a "parking lot": flows that merged upstream share
                                        // one port's turn)
    uint32_t noc_link_window = 256;     // mode 3's window (cycles)
    // mode 6 (wormhole): a packet's head takes the links of its path one after another (waiting where one is busy),
    // and each link stays held until the packet's tail has passed it: with the head blocked downstream, the links
    // behind it carry nothing else meanwhile. noc_link_hold: how much of that blocking wait the links behind keep (%:
    // 100 full wormhole without buffers, 0 none, as mode 1 without the hold)
    uint32_t noc_link_hold = 100;
    // mode 7: a packet that fits a router's input buffer (noc_link_buffer bytes) is carried as in mode 2 (it never holds
    // the links behind it); a larger one as in mode 6
    uint32_t noc_link_buffer = 2048;
    uint32_t noc_link_hold_reads = 1;  // mode 7: read responses (from DRAM or another core) may hold too (0: never)
    // a non-posted write's ack (and an atomic's response) goes back over the links as a packet of this many bytes,
    // behind what holds them (0: hops x noc_hop; only with noc_link_bytes_per_cycle)
    uint32_t noc_ack_bytes = 0;
    // noc_ack_mode 1: the ack waits only for the packets' own bytes on each link (it passes a packet held further on,
    // another virtual channel), not for the holds; 0: behind everything that holds the links
    uint32_t noc_ack_mode = 0;
    uint32_t noc_header = 1;            // cycles a request without data holds the NIU
    // noc_issue_hold (0: noc_issue): cycles of noc_issue that hold the command buffer (and the NIU's turn);
    // the rest (noc_issue - noc_issue_hold) is a latency the packet takes after that, overlapping the next command.
    // noc_issue was measured as a latency only (a barrier after every transfer); back-to-back commands do not wait it
    uint32_t noc_issue_hold = 0;
    uint32_t dram_bytes_per_cycle = 32; // per DRAM channel
    uint32_t dram_latency = 500;        // request at the channel to first data
    uint32_t dram_port_bytes_per_cycle = 0;  // per DRAM NoC endpoint, what its reads return (0: no limit)
    uint32_t dram_port_request_cycles = 0;   // and a fixed cost a read request at the endpoint (cycles)
    // dram_port_min_cycles (0: none): a read request holds its endpoint at least this long, whatever its size
    // (measured: 12 / 64 / 120 cores' 32-byte reads to one bank take 16.4 cycles each at the endpoint; 2 KB and the decode
    // matmuls' tiles keep request_cycles + bytes / dram_port_bytes_per_cycle)
    uint32_t dram_port_min_cycles = 0;
    // dram_port_flow_bytes_per_cycle F (0: off): a read request also holds its endpoint at least bytes / F
    // cycles, the fixed cost overlapping the data's flow: max(dram_port_min_cycles, dram_port_request_cycles + bytes /
    // dram_port_bytes_per_cycle, bytes / F). Measured (many cores' reads of one bank): 32 B 16.4, 576 B 21.3,
    // 1,088 B 24.8 cycles a read (16 + bytes / 123), while the decode matmuls' multi-tile reads keep ~45 B/c
    uint32_t dram_port_flow_bytes_per_cycle = 0;
    // dram_share 1: a DRAM endpoint serves its readers by the round-robin shares of their requests' merges on the way
    // (each router on a request's path splits its output among the input ports with requests to that endpoint seen in
    // the last dram_share_window cycles; a reader's share is the product along its path: a "parking lot", readers that
    // join near the endpoint get more), each reader at its share of dram_port_bytes_per_cycle, in place of one FIFO
    // The shares are normalized over the readers seen at that endpoint within the window (they sum to 1), and the
    // per-router factor is softened: weight = product of (1 / active ports) ^ (dram_share_alpha / 100).
    // dram_share 1 paces each reader at its share (not work-conserving: an idle reader's share is lost); 2 makes the
    // endpoint a server that takes, whenever it is free, the waiting request with the smallest weighted finish tag
    // (self-clocked weighted fair queuing with those weights: work-conserving)
    uint32_t dram_share = 0;
    uint32_t dram_share_window = 2000;
    uint32_t dram_share_alpha = 100;
    // dram_share_resp 1: the weight also takes the data's way back (far -> reader): at each router of that path,
    // 1 / the input ports with read data (to any reader, from this NoC's DRAM endpoints) seen lately
    uint32_t dram_share_resp = 0;
    // dram_share_last 1: the request's weight counts only the routers of its last dimension (where the requests to an
    // endpoint back up: NoC 0's DRAM column, NoC 1's DRAM row) and not the merges along its first
    uint32_t dram_share_last = 0;
    // noc_req_net 1: DRAM read requests cross a cycle-stepped request network (one flit each, a torus with dateline
    // virtual channels, noc_req_buf flits a (port, VC) queue, round robin at each output, a hop every noc_hop cycles)
    // into a FIFO queue of noc_req_endq at the endpoint, served at dram_port_bytes_per_cycle; requests that back up in
    // the routers give the readers near an endpoint more of it (the device's per-row skew)
    uint32_t noc_req_net = 0;
    // noc_req_tick (0: noc_hop): the request network's step (each router output moves one flit a step); a
    // hop's latency stays noc_hop (the rest, hops x (noc_hop - noc_req_tick), is added to the response)
    uint32_t noc_req_tick = 0;
    uint32_t noc_req_buf = 4;
    uint32_t noc_req_endq = 16;
    // noc_req_vcfirst (0: off; with noc_req_net; a study switch): a router output picks a virtual channel first
    // (taking turns between the two that have a flit ready for it), then a (port) slot of it in its round robin, in place
    // of one round robin over the six (port, VC) slots. noc_req_dateline 1 (0: off): a flit takes the dateline VC on
    // the link leaving coordinate 0 (NoC 0; NoC 1 the last one) in place of the wrap link arriving there, so a request
    // that wraps to the DRAM column x = 0 and stops there keeps VC 0 (with both, the endpoint shares its bank 1/2 a
    // VC, then 1/2 a port)
    uint32_t noc_req_vcfirst = 0;
    uint32_t noc_req_dateline = 0;
    // noc_req_vcprio 1 (0: off; with noc_req_net; a study switch): a router output takes a flit of the
    // dateline VC (1) whenever one is ready for it and has room downstream, a VC 0 flit only when none is (in each VC
    // its (port) slots in their round robin, as noc_req_vcfirst): the requests that have crossed the dateline go first.
    // A device bench: with the four west banks read at once on
    // NoC 0, bank 3 (endpoint (0, 5)) serves the readers whose requests wrapped round the column (rows 6..11) first,
    // its own row 5 next and rows 2..4 last; round robin over the slots serves row 5 first
    uint32_t noc_req_vcprio = 0;
    // noc_req_niu K (0: off; with noc_req_net; a study switch): a core's NIU puts a request into the network
    // (out of its router's local port) only while fewer than K of its requests on that NoC are in the network (out of
    // its local port and not yet in an endpoint's queue); the rest wait in the NIU and take no router buffer. Off, every
    // request goes on as the router's round robin lets it, so a core reading many blocks ahead fills the queues on its
    // way and the requests stuck behind a full endpoint block the other banks'
    uint32_t noc_req_niu = 0;
    // noc_req_endq_port P (0: off; with noc_req_net; a study switch): a DRAM endpoint takes a request from
    // its router's input port (local, x or y) only while it holds fewer than P from that port (besides noc_req_endq
    // over all), and serves them in the order they came: a backed-up column (the y port) does not stop the endpoint's
    // own row (the x port) from getting in. Off, one queue of noc_req_endq whatever the port
    uint32_t noc_req_endq_port = 0;
    // noc_req_voq 1 (0: off; with noc_req_net; a study switch): a router's input (port, VC) keeps its
    // requests in one queue per output they want there (next in x, next in y, the eject), noc_req_buf over the three:
    // a request waiting for a full queue or endpoint ahead does not stop the ones behind it that go another way (the
    // row's requests for the bank at its end of the DRAM column eject past those turning into the column; the
    // requests for the other DRAM column go on in x past those waiting to turn). Off, one FIFO a (port, VC): its head
    // blocks the rest
    uint32_t noc_req_voq = 0;
    // noc_req_wr_share 1 (0: off; with noc_req_net and the flit-level network of dram_write_net /
    // l1_write_net): a DRAM read request does not cross a router output (x, y or the eject at its endpoint) whose virtual
    // channel (the dateline's, the one it would take) a packet of the flit-level network holds: on Blackhole the read
    // requests and the unicast writes travel in the same static VC (tt-metal's noc_nonblocking_api.h: reads
    // NOC_CMD_STATIC_VC(1), writes NOC_UNICAST_WRITE_VC 1), so a request behind a write's flits in that VC waits for its
    // tail. Off, the request network and the writes' network never see each other.
    // 2: also, a read request keeps its place in its router input's FIFO among the
    // flit-level network's packets of its VC (one buffer an input and VC on the device): it leaves that input only once
    // every packet whose head came in before it has left (rfifo_note / rfifo_wait), whatever output each wants
    uint32_t noc_req_wr_share = 0;
    // noc_wr_req_share 1 (0: off; with noc_req_net and dram_write_net):
    // the other way round, a DRAM write takes its turn with the read requests of its endpoint, as the device's write
    // head does in their VC: at the write's issue a 1-flit token for it enters the request network at the writer's
    // router as a read request to that endpoint would (its port and VC, the routers' FIFOs and round robin); the
    // endpoint takes the token in its turn (no port or channel time), and a non-posted write's ack leaves only then
    // (the hops back from then, or when it would leave without the token if later). The packet itself crosses the
    // flit-level network and lands as without the token (a packet waiting for its token would hold outputs that hold
    // back the requests ahead of the token: noc_req_wr_share, a deadlock). Under a read load a write so waits for the
    // share of its endpoint that a reader at the writer's place gets: device benches with 64 readers of every bank on
    // NoC 0 and one writer at (0, 0): ~21,000 cycles a 2 KB write to bank 0, 3,000-4,500 to banks 3 / 4, as alone on NoC 1 or to a bank
    // nobody reads. 2: as 1, and while reads are queued at the endpoint the writer's NIU keeps counting the write as
    // not yet in until its token is taken (dram_write_net_cmdq's next command, dram_write_net_rdhold's reads): the
    // writer's next writes and its reads wait behind it as behind a write held in the network, without holding the
    // network. Off, a write's ack leaves once it is written (or buffered)
    uint32_t noc_wr_req_share = 0;
    // dram_chan_queue (0: off): a DRAM endpoint of the request network (noc_req_net) hands its next read to
    // the channel only while the channel's backlog (the work it has taken and not yet done, dram_free_ - now) is at most
    // this many cycles; else it waits, and the channel's waiting endpoints take turns (FIFO by when they began to wait)
    // as the backlog drains. Off, an endpoint passes reads to the channel at its own port rate whatever the channel's
    // backlog, so a channel read through two or three endpoints (both NoCs) queues them in time order there and its
    // endpoints' request queues stay short: no requests back up in the routers, no round-robin shares by where they
    // join (the per-row skew of the experts op's reads)
    uint32_t dram_chan_queue = 0;
    // dram_chan_frac 1 (0: off; a study switch): a DRAM channel's time for an
    // access is its bytes / dram_bytes_per_cycle (or the writes' rate) with the fraction of a cycle carried to its next
    // access (dropped when the channel was idle), in place of the bytes rounded up to whole cycles each: a channel kept
    // busy moves exactly its rate. Off, 1,088 B reads at 47 B/c take 24 cycles each (23.15 at the rate: the device's two
    // endpoints of one bank, 23.2), 2,048 B 44 (43.6; the device 43.9)
    uint32_t dram_chan_frac = 0;
    // dram_write_issue (0: off): a DRAM write takes its channel's time from when it is issued (start =
    // max(the issue's time, the channel's free time); done no earlier than its arrival), not from its arrival. Off, a
    // write reaching an idle channel books it from its arrival, a time ahead of the engine's: the channel's one free
    // time then holds a gap no read arriving meanwhile can use (they are served after the write), and with
    // dram_chan_queue the gap counts as backlog (endpoints wait for it)
    uint32_t dram_write_issue = 0;
    // dram_write_min_cycles (0: off): a DRAM write holds its channel at least this many cycles, whatever its
    // size (the channel's time is otherwise len / dram_bytes_per_cycle: a 32 B write 1 cycle). Many cores writing 32 B
    // to one bank, the device passes about one write each 8 cycles
    uint32_t dram_write_min_cycles = 0;
    // dram_read_min_cycles R (0: off; a study switch): a NoC read of
    // a DRAM channel holds the channel at least R cycles, whatever its size (otherwise len / dram_bytes_per_cycle: a 64 B
    // read 2 cycles): the controller's time for a read command, shared by every NoC endpoint of the channel. With it
    // a channel read through its NoC 0 and NoC 1 endpoints at once can be the bound of both (a device bench:
    // decode_prepare's 24 readers of a bank pair, both NoCs at once, 10-20 % slower than each NoC alone; orrery without it
    // gives each the same time as alone). The DRISC's DMA reads and the writes are not changed
    // dram_read_min_bytes_per_cycle B (with dram_read_min_cycles; 0: none): the floor grows with the read's size, R + len / B
    // (measured: both NoCs at once on one channel, 64 / 256 / 512 B reads, R 10, B 128: the floor 10.5 / 12 / 14 cycles)
    uint32_t dram_read_min_cycles = 0;
    uint32_t dram_read_min_bytes_per_cycle = 0;
    // dram_write_partial_cycles (0: off): a DRAM write that does not cover whole 64 B atoms (its length or
    // its bank address not a multiple of 64) holds its channel at least this many cycles: the controller merges it
    // into the atom (a read, then the write). Whole-atom writes keep the channel's rate (32 writers posting 64 B to
    // one address, 1.6 cycles a write), 32 B writes from 12 cores to one bank pass about one each 8 cycles
    uint32_t dram_write_partial_cycles = 0;
    // dram_pw_same R (0: off): two partial writes (as above: not whole 64 B atoms, the bank address known)
    // to the same 64 B atom of a channel do not overlap: the later takes the channel no sooner than R cycles after the
    // earlier took it (the controller merges one atom at a time; measured: 12 or 120 writers posting 32 B to
    // one address pass one each 11.3 cycles, 32 B to addresses of their own one each 4.9-7.2)
    uint32_t dram_pw_same = 0;
    // dram_pw_recent W (0: off): a partial write to an atom a partial write of the channel took the channel
    // for less than W cycles before does not pay dram_write_partial_cycles (the atom is still in the controller's
    // buffer and is merged there without a read; measured: each writer rewriting an address of its own, or every writer
    // the same sequence of addresses a few writes apart, pass at the writers' own issue rate)
    uint32_t dram_pw_recent = 0;
    // boot_profiler_ids (0: off): not read by the engine; the Python boot (orrery.launch.plan,
    // capture.MultiChip) gives each core its own device profiler FLAT_ID / NOC_X / NOC_Y in its static L1 image, as
    // the host does (tt-metal setControlBuffer: one FLAT_ID a core, numbered over the chip's Tensix and Ethernet cores),
    // instead of the probe core's for all (every core's profiler writes to one DRAM bank, one address).
    // Here so that it travels with the timing: the boot caches and the reuse keys hold the timing
    uint32_t boot_profiler_ids = 0;
    // dispatch_preload (0: off): the dispatcher (capi.cpp, orrery_dispatch_pre) writes a program's launch
    // messages (preload flag set) and kernel config ahead of its go, as fast dispatch does: dispatch_w_base +
    // dispatch_w_core x (cores - 1) + dispatch_w_group x (kernel groups - 1) cycles after the previous program's go (the
    // dispatcher's writes), on each core once its previous program is done there; the firmware sets the program up then
    // and its kernels wait for the go, which comes dispatch_go_mc (dispatch_go_uc for a one-core program) cycles after
    // the previous program's last DONE, and not before the launch messages. Off, the launch messages, config and go
    // come as one write `gap` cycles after the last DONE and the firmware sets up after the go. The values are from a
    // dispatch microbenchmark on the device
    uint32_t dispatch_preload = 0;
    uint32_t dispatch_w_base = 1190;
    uint32_t dispatch_w_core = 45;
    uint32_t dispatch_w_group = 1350;
    // dispatch_w_rta 1 (with dispatch_preload; 0: off; orrery's capture / ring / approx give each program's
    // count, orrery_dispatch_pre_rta): dispatch_w_core is paid for each core with runtime args of its own only (the
    // dispatcher writes those core by core); a program without them costs dispatch_w_base whatever its cores
    // (measured: 1 / 16 / 64 / 120 cores with no runtime args 0.93 / 0.92 / 0.89 / 0.96 us, 120 cores with 16 words
    // each 4.83 us; orrery without it 0.88 / 1.38 / 2.98 / 4.85 and 4.85)
    uint32_t dispatch_w_rta = 0;
    // dispatch_w_cb 1 (read by orrery's capture.run_sequence, ring.write_cycles and approx's dispatch, nothing here;
    // with dispatch_preload; 0: off): a program with circular buffers takes dispatch_w_cb_base +
    // dispatch_w_cb_col x columns + dispatch_w_cb_row x rows more cycles for the dispatcher's write (its CB config: a
    // multicast to each of its CB core ranges, the farthest range's extent counted; orrery.ring.cb_write_cycles),
    // whatever its CB count. Measured (the launch floor with 0 / 8 / 16 / 32 CBs on 1 / 8 x 2 / 8 x 8 / 12 x 10
    // cores): the device +405 / 675 / 780 / 945 cycles over the same program without CBs, the CB count not mattering
    // (8 / 16 / 32 on 120 cores 1.664 / 1.667 / 1.663 us); without it orrery has only the firmware's per-CB setup (go
    // to end 0.55 / 0.615 / 0.757 / 1.028 us at 0 / 8 / 16 / 32 CBs on any core count)
    // dispatch_w_cb 2 (orrery.ring.cb_ranges / cb_write_cycles): the dispatcher multicasts the CB config to each
    // of tt-metal's CB core ranges (ProgramImpl::circular_buffers_unique_coreranges: every CB's ranges, overlaps split;
    // the program dump's cb_config_ranges, else inferred from the per-core configs): the largest range as in 1, each
    // other range dispatch_w_cb_rect + dispatch_w_cb_rect_col x columns + dispatch_w_cb_rect_row x rows. Measured:
    // 60 one-core ranges 24.32 / 24.79 us (2 / 26 CBs), 5 ranges of 12 x 1 3.51 us, 5 of 12 x 2 3.54 / 3.58 us, one
    // 12 x 10 1.65 us; form 1 gives 1.5-1.6 us for all
    uint32_t dispatch_w_cb = 0;
    uint32_t dispatch_w_cb_base = 351;
    uint32_t dispatch_w_cb_col = 36;
    uint32_t dispatch_w_cb_row = 18;
    uint32_t dispatch_w_cb_rect = 515;
    uint32_t dispatch_w_cb_rect_col = 12;
    uint32_t dispatch_w_cb_rect_row = 0;
    uint32_t dispatch_go_mc = 125;
    uint32_t dispatch_go_uc = 125;
    // dispatch_go_spread 1 (with dispatch_preload): each core's go lands its own offset after the program's go (orrery
    // capture.run_sequence passes engine/data/bh/go_offsets_wallclock.json, measured column by column, 0..732 cycles);
    // 0: at once; 2: go_offsets.json, the same less each core's clock offset (the columns' wall clocks differ by up to
    // 555 cycles, so most of the measured spread was the clocks): 0..225 cycles from the right
    uint32_t dispatch_go_spread = 0;
    // dispatch_ring_pre 1 (with dispatch_preload and the ring's stalls, orrery_step --ring-gaps): a program's kernel config is
    // written ahead only once its ring slot is free (the program `ago` launches back done, + w); 0: ahead regardless,
    // the stall only delaying its go
    uint32_t dispatch_ring_pre = 0;
    // dispatch_ring_base 1 (with dispatch_preload; read by orrery's capture.run_sequence, nothing here): each
    // program's kernel config goes in a ring over the KERNEL_CONFIG region, as the device's trace places them (the
    // capture has every program at the region's base, so each next program's config clashed with the current one's
    // and was written only at its last DONE); 0: at the base as captured; 2: at the region's two ends by turns, the
    // current and the next program apart (with orrery_step --ring-log: the stalls from the device's log)
    uint32_t dispatch_ring_base = 0;
    // dispatch_ring_w 1 (read by orrery.ring.waits, nothing here): a ring stall's write W (the dispatcher writes
    // the stalled program's config once its slot is free) is the dispatcher's write time of the program, as the preload
    // takes it: dispatch_w_base + dispatch_w_core x (cores - 1) + dispatch_w_group x (kernel groups - 1), plus
    // dispatch_w_bin_kb a KB of its binary when the allocator sends it (both from a dispatch microbenchmark). 0: W
    // from orrery's GapModel (measured gaps by kernel set name, else 0.45 us + the binary at 9.2 KB / us): a kernel set
    // not in its table (e.g. the experts op with h1 / route_build: 9 groups, 119 cores) falls to the binary formula,
    // 3.86 us against the device's 12.0
    uint32_t dispatch_ring_w = 0;
    uint32_t dispatch_ring_beam = 0;  // (read by orrery.ring.waits: tt-metal's TT_METAL_TRACE_ALLOC_BEAM plan, B > 1)
    uint32_t dispatch_w_bin_kb = 42;  // (dispatch_ring_w: the binary's write, cycles a KB, when the trace sends it)
    // dispatch_pre_ahead 1 (with dispatch_preload): the dispatcher writes the next program's kernel config right after
    // the current program's (its write time pre_cycles after the current one's was written; the device's dispatch_s
    // sends the goes while dispatch_d goes on writing), not pre_cycles after the current program's go; 0: from the go
    uint32_t dispatch_pre_ahead = 0;
    // dispatch_pre_depth D (with dispatch_preload; 0: off): the dispatcher's writes run ahead of the launches
    // as a chain of their own: program k's launch messages and kernel config are written once the previous program's
    // are (the chain's time, not clamped to the moment orrery schedules the write) + its pre_cycles, no sooner than the
    // DONE of program k - D (the cores' launch message buffer: tt-metal's dev_msgs.h launch_msg_buffer_num_entries 8)
    // and its ring slot (dispatch_ring_pre); the write itself lands no sooner than the engine allows (now + look).
    // dispatch_pre_ahead alone takes the previous write's time as it landed, so the run-ahead a long program gave
    // (the device writes the next several programs while it runs) is lost at each launch: after a 48 us matmul the
    // device ran 12 short programs back to back, dispatch_pre_ahead alone 3 (a small dense model on one chip)
    uint32_t dispatch_pre_depth = 0;
    // dispatch_w_rects 1 (read by orrery's capture.run_sequence, nothing here): dispatch_w_group is priced a core
    // rectangle of the kernel groups (each a multicast of the group's binaries, launch message and config), not a group
    uint32_t dispatch_w_rects = 0;
    // dispatch_w_bin C (read by orrery's ring.waits and capture.run_sequence; 0: off): a program whose
    // binaries the trace's kernel config ring sends (the allocator's choice: orrery_step --ring-gaps / --ring-log)
    // takes C cycles a KB of each kernel group's binaries (the kernels' packed sizes) times the group's core
    // rectangles more for the dispatcher's write (orrery_dispatch_pre_extra): the dispatcher multicasts a group's
    // binaries once a rectangle (measured: 24 KB sent every program +0.71 us on one rectangle of 60 cores, +3.82 us on
    // five of 12, +0.75 on all 120 cores: 38 - 42 cycles a KB a rectangle; the kept binaries cost nothing)
    uint32_t dispatch_w_bin = 0;
    // dispatch_late_defer 1 (with dispatch_preload): the next program's launch messages for the cores that finished
    // the current program early and wait for them (nxt_late) are written at the program's last DONE + look (noc_issue +
    // noc_hop + 1) at the earliest, as a host write in turn; 0: if their time falls within that, at once, inside the
    // step of the last DONE. The 0 form writes other tiles with no delay, which the order rule does not allow (a tile
    // reaches another only look_ later): its result depends on how far those tiles' cores had run ahead, i.e. on the
    // order the engine took the events in. With 0 the engine runs a dispatcher's chip
    // without tile batches (Sim::tile_batch_off), so the values stay those of key order.
    uint32_t dispatch_late_defer = 0;
    // dispatch_first_lead L (with dispatch_preload; 0: off): the run's first program on a chip, whose launch
    // messages and kernel config the dispatcher had not written ahead (no program before it in the run), gets its go
    // no sooner than L cycles after they are written, so the firmware sets it up before the go and its kernels wait at
    // the go together, as in the middle of a trace replay (the dispatcher wrote it during the program before). Off, its
    // go comes with the write (dispatch_go_mc after the run's start) and the firmware sets it up after the go: each
    // kernel group starts when its own setup (its CBs) is done, the groups apart by a few hundred cycles, and the order
    // of their first DRAM reads differs from the step's (an mHC write + read program alone: 43.3 us, 39.2 us with L
    // 2,000 or more, 39.0 in the step after another program). A window's first program
    // (orrery_step --first) or a one-program run then times as it does in the sequence
    uint32_t dispatch_first_lead = 0;
    // A DRAM tile's GDDR DMA engine (the DRISC's dma_async_read, gddr_dma.h): a read is taken dram_dma_issue cycles
    // after its start register is written, after the engine's earlier reads; the engine moves its bytes at
    // dram_dma_bytes_per_cycle (0: as fast as the channel) while the channel serves them in turn with the NoC's reads
    // (dram_serve: so they hold back the endpoints' reads, dram_chan_queue); the data lands in the DRISC's L1
    // dram_dma_latency cycles after both (0: dram_latency). Only runs with DRAM tiles' RISCs (orrery_add_dram_risc) use it
    uint32_t dram_dma_bytes_per_cycle = 0;
    uint32_t dram_dma_issue = 0;
    uint32_t dram_dma_latency = 0;
    // dram_dma_piece (0: off): the engine's read takes the channel a piece of this many bytes at a time, each
    // when the engine reaches it (start + offset / dram_dma_bytes_per_cycle), so the NoC's reads arriving meanwhile
    // go between the pieces. Off, the whole read books the channel at its start (a 34,816 B block holds it ~740 cycles
    // in one go: the endpoints' reads behind it wait, and with dram_chan_queue the endpoints hold)
    uint32_t dram_dma_piece = 0;
    // dram_dma_turns (0: off; with dram_chan_queue): the engine hands its read to the channel this many
    // bytes at a time, each when the engine reaches it, and like an endpoint of the request network only while the
    // channel's backlog is at most dram_chan_queue cycles; else the piece waits in the channel's queue and takes its
    // turn with the waiting endpoints (one piece a turn, chan_tick). Off, the engine books the channel whatever its
    // backlog, so the NoC's reads to that bank wait behind it (measured: the device shares a bank about evenly between
    // one DRISC's DMA and 64 cores' 8-page reads, 23.5 / 23.9 B/c; off, the DMA gets 44.5 and the reads 2.8).
    // 1: a piece as long in the channel as the endpoint's last read held its port (its port time x
    // dram_bytes_per_cycle bytes: the channel's time shared evenly by turns; for 1 / 2-page reads, where a turn of
    // fixed bytes gives the DMA far too much); 2: a piece of the endpoint's last read's bytes x dram_dma_turn_pct / 100;
    // 64 and up: that many bytes a piece
    uint32_t dram_dma_turns = 0;
    uint32_t dram_dma_turn_pct = 100;
    // dram_dma_turn_min B (with dram_dma_turns 1 / 2; 0: 64; a study switch):
    // the engine's piece is at least B bytes, whatever the endpoint's last read (beside a reader of 64-512 B reads, e.g.
    // decode_prepare's, a piece scaled from that read leaves the DMA almost nothing: a DRISC weight copy then costs the
    // reads too little, the opposite of the device)
    uint32_t dram_dma_turn_min = 0;
    // dram_dma_queue (cycles; 0: off; with dram_dma_turns and dram_chan_queue): while a DMA read is under way in a
    // channel (from its issue to its last piece taken), the channel's queue holds this many cycles of work instead of
    // dram_chan_queue, for the engine's pieces and the NoC's reads and writes alike: above it, each waits in the
    // channel's queue and they take turns (chan_tick). So the DMA's pieces never fill the backlog that a NoC read
    // coming alone waits behind (the controller's queue holds few DMA requests), while a NoC that keeps the bank full
    // still shares it by turns. Measured with a DRISC copy of the next MoE layer's W2 weights beside the mHC: the
    // device's copy 25.3 B/c a bank and the mHC 5 us longer than after attention; dram_dma_turns 2 / 53 alone 31 B/c
    // and 15 us.
    uint32_t dram_dma_queue = 0;
    // dram_dma_fair 1 (with dram_dma_turns and dram_chan_queue; 0: off): the engine's next piece, finding
    // others (the NoC's endpoints, held writes) waiting for its channel, takes its turn behind them (chan_tick) even
    // when the channel's backlog is short. Off, a piece the engine reaches as the backlog drains goes straight in
    // ahead of the waiting reads (the engine, 42 B/c against the channel's 47, then takes most of the channel from
    // reads that come one by one: a DRISC copy of the next layer's W2 weights beside the mHC's reads)
    // 2: also in the channel's turns the NoC goes first: a piece whose turn comes while endpoints or writes wait
    // goes to the back of the queue (the controller serves the DMA's requests only when no NoC request is pending)
    uint32_t dram_dma_fair = 0;
    // noc_rd_cap_lo / _hi: at most this many DRAM reads in flight a core (all its RISCs and NoCs), by the core's grid
    // row y, 4 bits a row (_lo rows 0-7, _hi rows 8-11; 0: no cap). A core's further DRAM reads wait in its NIU (their
    // transaction ids count them as outstanding) until one of its reads has come back: the effect of a kernel reading
    // fewer blocks ahead on those rows (throttling the rows the endpoints favor)
    uint32_t noc_rd_cap_lo = 0;
    uint32_t noc_rd_cap_hi = 0;
    uint32_t noc_rd_cap_xmask = 0;  // and only on the grid columns x whose bit is set (0: every column)
    // tt_scale_xmask / _pct: the Tensix instructions of the cores on the grid columns x whose bit is set take
    // tt_scale_pct % of their cost and of the thread's issue interval (fractions carried per unit / thread): a core with less (or more) compute work an item, as a
    // redesign that spreads a stage over more cores would give it (0: off)
    uint32_t tt_scale_xmask = 0;
    uint32_t tt_scale_pct = 100;
    uint32_t tt_scale2_xmask = 0;  // a second set of columns at tt_scale2_pct (the first mask wins)
    uint32_t tt_scale2_pct = 100;
    // chip_jitter (0: off): each program on each chip runs its Tensix instructions (cost and issue) and, with
    // chip_jitter_dram, its DRAM channels' time at a factor 1 + z x chip_jitter / 10000 (z a standard normal, clipped
    // to +-3, drawn from chip_jitter_seed, the chip's chip_jitter_index (orrery's MultiChip sets it) and the program's
    // launch count on that chip), plus a factor per chip from chip_jitter_static the same way: the device's op-to-op
    // spread between chips (measured in replays: the same op's time differs between the 32 chips by 0.7-1 % (decode
    // matmuls, KDA prepare, router), 2 % (mHC), 5 % (KDA recurrence), mostly from call to call, a fifth or less from
    // the chip; without it orrery's chips differ only by routing: 0.1-0.4 %). In units of 0.01 % (100: a standard deviation of 1 %)
    uint32_t chip_jitter = 0;
    uint32_t chip_jitter_static = 0;
    uint32_t chip_jitter_seed = 1;
    uint32_t chip_jitter_index = 0;
    uint32_t chip_jitter_dram = 1;
    uint32_t l1_atomic = 4;             // the far tile's read-modify-write
    // noc_atomic_serial C (0: off; a study switch): a far tile's NIU takes the atomics that reach it one at a
    // time, each C cycles (in place of l1_atomic) after its header is in through the port: many cores' semaphore
    // increments to one sender (a multicast op's receivers saying they are ready) queue there. 0: each its own
    // l1_atomic, however many arrive together
    uint32_t noc_atomic_serial = 0;
    // noc_ans_atomic / _write / _inline / _read (0: none): the cycles a Tensix core's NIU takes to form the
    // answer to a request that reached it through the L1 network, by kind: an atomic's response after its
    // read-modify-write, a non-posted write's ack (an inline write's apart), an L1 read's data. With a short noc_issue
    // they split the one-way latency into the issue (the requester's command to its packet out) and the answer:
    // one-way signals faster, round trips by kind
    uint32_t noc_ans_atomic = 0, noc_ans_write = 0, noc_ans_inline = 0, noc_ans_read = 0;
    uint32_t tt_issue = 1;              // a Tensix thread issues at most one instruction a cycle
    uint32_t tt_unpack_dest_bytes_per_cycle = 0;  // an UNPACR of 32-bit data into Dest (output format Float32 /
                                        // Int32) holds its unpacker at least Tile_x_dim x 4 bytes / this (0: off)
    // A unit's instruction is done (for a STALLWAIT that waits for the unit to be idle) tt_done_<unit> cycles after
    // it stops holding the unit (its pipeline: on Blackhole, ZEROACC then STALLWAIT SFPU on MATH then SFPLOAD takes
    // ~15 cycles against ~1.25 an instruction). 0: idle when it stops holding it.
    uint32_t tt_done_math = 0, tt_done_sfpu = 0, tt_done_pack = 0, tt_done_unpack = 0;
    // tt_done_isa D (0: off, tt_done_math for every Matrix Unit instruction): a Matrix Unit instruction is
    // done by the ISA's latency table (tt-isa-documentation, MatrixUnit.md: MVMUL / DOTPV / GAPOOL / ELWMUL / GMPOOL /
    // ELWADD / ELWSUB 5 cycles, MOVA2D / MOVB2D / MOVB2A / MOVDBGA2D 4, MOVD2A 2, SETRWC / INCRWC / CLEARDVALID /
    // CLREXPHIST / GATESRCRST / SHIFTXA / ZEROSRC / TRNSPSRCB 1, SHIFTXB 2 at 2 a cycle): D cycles after it stops holding
    // the unit for the 5-cycle ones (the latency less the issue cycle: 4 as the table has it), D - 1 for the 4-cycle
    // ones, D - 3 for MOVD2A, none for the 1-cycle ones; ZEROACC and the rest keep tt_done_math (ZEROACC ->
    // STALLWAIT -> SFPLOAD measures ~15 cycles: 12)
    uint32_t tt_done_isa = 0;
    // An SFPU multiply-add's result (SFPMAD / ADD / MUL / MUL24 / MULI / ADDI) is ready tt_sfpu_mad_latency cycles
    // after it starts: an SFPU instruction reading that LREG waits for it (measured: a chain of dependent SFPMADs 2.0
    // cycles an instruction, 1.25 independent). 0: no wait.
    uint32_t tt_sfpu_mad_latency = 0;
    // tt_dest_raw L (0: off): an FPU instruction (MVMUL, GMPOOL / GAPOOL) that writes Dest rows (its block
    // of 8: the math thread's Dest counter + its dst + DEST_TARGET_REG_CFG_MATH_Offset, the counter kept as ttsim's
    // RWC rules: SETRWC, INCRWC and the instructions' address modes) starts no sooner than L cycles after the start of
    // the FPU instruction that wrote that block before (the Dest accumulation's read-after-write); ELWADD / ELWSUB /
    // ELWMUL by tt_dest_raw_elw (0: L). A run of instructions that each accumulate onto the rows one or a few before
    // them (a row reduce through MVMUL, an elementwise product's fidelity phases) then goes at L per block (the
    // reduce_row and fpu_mul_hifi4 microbenchmarks); a matmul's (each block every 8 or more) does not wait.
    uint32_t tt_dest_raw = 0, tt_dest_raw_elw = 0;
    // tt_push_q4 (0: off): a TRISC's pushes of Tensix instructions into its thread (its own TTI words)
    // go no faster than one each tt_push_q4 / 4 cycles on average, with up to tt_push_burst of them back to back
    // (a token bucket, GCRA: the core waits at a push until it conforms). A run of pushes longer than the burst (an
    // SFPU loop issued word by word, as tt-llk's exp: 40 words an element row) then goes at that rate; a loop of a
    // few pushes and some RISC instructions (the unit microbenchmarks: 8 pushes, an addi and a branch, 10 cycles) does
    // not wait. BRISC's pushes past the expander are not limited.
    uint32_t tt_push_q4 = 0, tt_push_burst = 1;
    // A PACR holds the packer at least its Dest bytes (64 datums, 4 bytes each from an fp32 Dest, else 2) / this (0:
    // tt_cost.PACR only)
    uint32_t tt_pack_dest_bytes_per_cycle = 0;
    // tt_pack_out_bytes_per_cycle P (0: off): a PACR
    // holds the packer for the larger of its Dest read, tt_pack_dest_x100 / tt_pack_dest32_x100 hundredths of a cycle
    // (a 16-bit / an fp32 Dest), and its output's L1 bytes (64 datums of the packer's output format, + 4 shared
    // exponent bytes for a BFP format) / P, the fractions carried from one PACR to the next (Sim::pack_carry), in place
    // of tt_pack_dest_bytes_per_cycle. The device: an fp32 Dest packed into bf16 / BFP8 / BFP4 / FP8 costs about what a
    // 16-bit one does (~1.4 against ~1.2 cycles a PACR), into fp32 about twice (~2.5): the output's bytes, not the
    // Dest's width, set the time
    uint32_t tt_pack_out_bytes_per_cycle = 0, tt_pack_dest_x100 = 100, tt_pack_dest32_x100 = 200;
    // 1: a NoC write's (and multicast's) command buffer takes the next command once the header has gone, not once its
    // data has left the port (measured: one core's back-to-back 2 KB writes ~58 B/c on the device, ~33 in orrery with 0)
    uint32_t noc_write_cmd_early = 0;
    // noc_write_sent S (0: off): a unicast write's sent counters (NIU_MST_POSTED / NONPOSTED_WR_REQ_SENT and
    // the write reqs outgoing: what noc_async_writes_flushed polls) land at the writer S cycles after the issuing step
    // plus its data's cycles (len / the NIU's bytes a cycle), no sooner than the same port's previous write's, in place
    // of its data's start + ser (start >= the step + noc_issue) or, with dram_write_net / l1_write_net, its tail in its
    // router + the lookahead (noc_issue + noc_hop); its landing and ack unchanged. The NIU's hold on writes not yet in
    // the network stays the command buffer's (dram_write_net_cmdq). A device bench (test_dram_many_bench.py): one
    // core's 64-byte DRAM write +
    // flush 42 cycles a write with the code around it, 108 cores alike, beside 108 cores' reads alike (off: 103, the
    // flush polled 3 times)
    uint32_t noc_write_sent = 0;
    // noc_write_sent_max M (with noc_write_sent; 0: every unicast write): only writes of at most M bytes count their
    // sent at the issue as above; a longer one keeps the way it counted without noc_write_sent (its data's start + ser,
    // or with the flit-level network its tail in its router + the lookahead) (an experiment)
    uint32_t noc_write_sent_max = 0;
    // noc_write_sent_hold H (with noc_write_sent and a network the writes cross: dram_write_net / l1_write_net; 0: off):
    // a write counts its sent at the issue (noc_write_sent) only while its port's network entry is free:
    // the network tells the writer's port, when a write's tail goes into its router (the lookahead later), whether the
    // tail went in more than H cycles after it would have with nothing in its way (its packet's ready time + its flits);
    // while the newest such word says held, the port's next writes count their sent when their tail goes in (as
    // without noc_write_sent), and the first write that goes in freely turns it back. A device bench: a lone
    // writer's 64 B - 2 KB write + flush 42 - 83 cycles (the issue's count), a 2 KB write beside 108 cores' reads 520 -
    // 1,140 (the network's push-back)
    uint32_t noc_write_sent_hold = 0;
    // noc_read_bypass 1: a read request leaves the core's NoC port on its own way (rd_free), not behind the write and
    // multicast data the port is still sending (out_free). 0: in turn behind them. The MoE router matmul's x sender
    // (rm_x: 32 KB multicasts on NoC 1 and its next chunks' reads on the same NoC) takes a block 1,150 cycles on the
    // device, the multicast alone 1,085: the reads overlap it; with 0 orrery serializes them, 1,712 cycles
    uint32_t noc_read_bypass = 0;
    // noc_mc_linked 1: a multicast after a linked one (NOC_CMD_VC_LINKED) from the same port to the same rectangle,
    // with no unicast write between them, pays no noc_mc_*_fixed (the path stays reserved: noc_async_write_multicast
    // with linked links every packet of a large one, and rm_x's data multicast is linked to its semaphore's)
    uint32_t noc_mc_linked = 0;
    uint32_t noc_mc_linked_fixed = 0;  // (noc_mc_linked: the cycles such a packet pays in place of noc_mc_*_fixed)
    // noc_port_l1_bytes B: a core's NoC port moves its outgoing write / multicast data and its incoming read responses
    // through one L1 side of B bytes a cycle (measured: one core's DRAM reads and its multicasts overlap 271 cycles of a
    // 32 KB chunk's 1,548 on the device, 520 on orrery with them apart). 0: apart (the ways in and out independent)
    uint32_t noc_port_l1_bytes = 0;
    // noc_port_l1_in 1 (with noc_port_l1_bytes; a study switch): a write or multicast landing in a Tensix core also goes
    // through that core's port's L1 side (shared with the read responses it takes and its own outgoing data), not only
    // its incoming link: a core streaming DRAM reads takes multicast data slower (the multicast-heavy ops with linked
    // multicasts). 0: through its incoming link only
    uint32_t noc_port_l1_in = 0;
    // noc_l1_shared (with noc_port_l1_bytes): a core's two NoC ports' L1 sides (their incoming data, the read responses
    // they take and their outgoing data) not apart: a core's NoC 0 DRAM read responses slow a NoC 1 multicast landing
    // in it (the nocmc bench: decode_matmul's x multicast to the 12 x 10 grid 741.5 -> 872.5 cycles a 16 KB
    // chunk on the device while every core streams DRAM reads on NoC 0, unchanged on orrery with the sides apart).
    // 1: one side a core, booked in turn (a booking waits behind every one made before it, also those booked for later:
    // too slow where a port books responses ahead, the 1D matmul 1.03 -> 1.20); 2: one side a core as a calendar of
    // 16-cycle slots of noc_port_l1_bytes x 16 bytes each, a booking taking the room left in the slots from its start
    // on (a later booking does not hold an earlier one back); 3: the sides a port as 0, and every incoming transfer
    // (read responses, writes and multicasts landing) on either NoC also through one write side a core of
    // noc_l1_write_bytes a cycle, as the calendar of 2 (the same bench: the multicast slows +131 / +162 cycles
    // a chunk with the background on the receivers / a quarter of them, +91 on the sender alone). 0: apart
    uint32_t noc_l1_shared = 0;
    uint32_t noc_l1_write_bytes = 64;  // (noc_l1_shared 3: the core's write side, bytes a cycle)
    // noc_xnoc_pct P (0: off): a write or multicast landing in a core, or leaving it, while the core's other NoC port has
    // had read responses landing within noc_xnoc_window cycles moves at P % of its rate (its time x 100 / P). The
    // nocmc bench (decode_matmul's x multicast from (0, 0) to the 12 x 10 grid on NoC 1):
    // 741.8 cycles a 16 KB chunk alone, +106 .. +133 with the receivers streaming DRAM reads on NoC 0 whatever their
    // rate (1 / 2 / 4 / 8 requests of 8 KB in flight), +84 with 2 KB requests, +91 with the sender alone streaming: a
    // cost of the other NoC's responses being there, not of their bandwidth (the shared L1 sides of noc_l1_shared do
    // not give it). The same NoC's responses are noc_port_l1_bytes'
    uint32_t noc_xnoc_pct = 0;
    uint32_t noc_xnoc_window = 256;
    uint32_t noc_xnoc_mode = 0;  // (noc_xnoc_pct: bit 0 also unicast writes; 0: multicasts only, as the bench measured)
    // noc_backpressure (bits): 1 a multicast, 2 a write, to Tensix cores holds its sender's port until its slowest
    // destination has taken the data (the packet's tail leaves the sender the destination's hops before it lands
    // there: a wormhole held by a destination slow to take it, an L1 side or an incoming port busy with other data),
    // so the next transfer waits. On writes (2) it makes the SDPA and decode_prepare of a captured decode step 1.16 and
    // 1.04 of the device; multicasts only (1) leaves them. 0: the sender's port is free once the data has left it
    uint32_t noc_backpressure = 0;
    // dram_wq_reads_first 1 (with dram_chan_queue): a NoC write to a DRAM channel whose endpoints have reads waiting
    // for it (the channel's backlog over dram_chan_queue) waits, behind any write held before it, until no read waits;
    // then the held writes take the channel in order (measured: under a read load a write's ack is the idle one's
    // for most writes and tens of thousands of cycles for the rest, a lone writer too). 2: the same at the write's NoC
    // endpoint: it waits while that endpoint has reads queued (rend_q_), until its queue empties. 3: the endpoint
    // takes a write into a buffer of dram_wq_entries writes and acks it at once; the buffer is written into the channel
    // when no read is queued there; a write finding the buffer full waits for that. 0: a write books the channel at
    // once, beside the reads
    uint32_t dram_wq_reads_first = 0;
    uint32_t dram_wq_entries = 6;
    // noc_link_vc_split 1: responses (read data, acks) take the links on their own way (a timeline of their own), not
    // behind the requests' data (writes) or the other way round: the NoC's request and response virtual channels
    // share a link flit by flit (measured: a write under a read load acked as fast as alone, 437 against 405 cycles,
    // where one timeline a link adds ~200). 2: the same, but the two share the link's rate while both are on it: the part of
    // a packet's time on a link that overlaps the other class's last packet there ([its free time - its length, its
    // free time]) is shared: each of the two takes half of it more (processor sharing). 3: processor sharing on each
    // class's busy period: a packet starting on a link (after its own class's queue) while the other class still has
    // work R there (its busy period's work, spread over the period's time) takes min(its time, R) more and pushes the
    // other class's booking by as much (the bytes conserved: measured, a reader's 8 KB responses behind 8 KB writes on a
    // full link, +28 % on the device, which 1 / 2 lost). 0: one timeline a link
    uint32_t noc_link_vc_split = 0;
    // noc_link_vc_weight W (with noc_link_vc_split 3; 0 / 1: equal shares): the response class takes W times
    // the write class's share of a link both are on (a response pays 1 / W of its overlap with the writes' remaining
    // work, a write up to W times its own time, at most the responses' remaining work: W large is the responses first)
    uint32_t noc_link_vc_weight = 0;
    // noc_link_gaps K (0: off; a study switch): each link keeps the
    // busy intervals booked on it (touching ones merged; over K a link, the two nearest merged, never dropped) and a
    // packet's flits (mode 2) or head (mode 6,
    // the wormhole of noc_link_mode 7's packets over noc_link_buffer) take the earliest gap from when they reach the
    // link that fits their bytes, not only the time after the link's last booking. Off, a link is one "free at" time:
    // a packet booked after another but reaching the link earlier waits for the other's whole booking, and in mode 6 a
    // head held at one link books every link after it that late, so merging wormholes leave gaps nobody can use and
    // their bookings run ahead without bound (e.g. the DRISCs' 16 KB posted writes into Tensix columns at 12 B/c on
    // 60 B/c links arrived 11K -> 73K cycles late within a run, readers on those cores never finished)
    uint32_t noc_link_gaps = 0;
    // noc_link_gaps_hold 1 (0: off; a study switch, with noc_link_gaps): a wormhole's head (mode 6) takes a gap that
    // fits its whole hold of the link (from its entry until its tail
    // has passed, noc_link_hold of the wait downstream), not only its own bytes. Off, the gap fits the head's bytes and
    // the longer hold is booked over the next booking: two packets on one link at once (too fast where many wormholes
    // cross: the row ring, the experts op)
    uint32_t noc_link_gaps_hold = 0;
    // noc_link_wbp 1 (0: off; a study switch): a write carried as a wormhole (mode 6, over
    // noc_link_buffer) holds its sender's port, and its sent counters (a posted write's flush), until its tail has
    // entered the path's first link: the routers' buffers (noc_link_buffer a link) take its first ceil(len / buffer)
    // - 1 links' worth, so its tail leaves once its head has entered the link after those (a head held further on
    // stops the sender only once those buffers are full). Off, the port is free once the data has left it at the
    // port's rate, whatever the path's backlog, so a sender of back-to-back posted writes (a DRISC's copy) books its
    // links without bound. A value of 2 or more is a router's buffer in bytes in place of noc_link_buffer (how deep
    // the buffers along a write's path are)
    uint32_t noc_link_wbp = 0;
    // noc_in_vc 1 (0: off; a study switch): a core's NIU takes the read
    // responses and the writes landing in it as two classes (their virtual channels), sharing its rate as
    // noc_link_vc_split 3 shares a link: a landing waits for its own class's queue, then takes longer by the other
    // class's remaining work there (at most its own time) and pushes that class's queue as much. Off, one queue: a read
    // response landing behind a 16 KB write waits for the whole write (measured: the device's reads on the cores the
    // DRISCs write are as fast as on the others; the writes yield). 2: the responses first (a response does not wait
    // for the writes' work; a write waits for the responses' remaining work and pushes nothing). 3: two queues, no
    // sharing (the path's links share the rate already, noc_link_vc_split 3)
    uint32_t noc_in_vc = 0;
    // (the other class's remaining work at s on a link: its busy period's work spread over the period's time)
    static uint64_t rem_of(uint64_t fo, uint64_t bo, uint64_t wo, uint64_t s) {
        if (!wo || fo <= s) return 0;
        return bo >= s ? wo : (fo - s) * wo / (fo - bo);
    }
    // noc_resp_hold R (0: off): a DRAM endpoint whose read response cannot get onto its path's links (they
    // are booked ahead: the response's arrival later than unloaded by more than R cycles) holds its next request for
    // the excess over R, as the NoC's finite buffers stop the endpoint's NIU and the channel behind it. Off, the links
    // queue any backlog (flood readers' responses waited ~13,800 cycles on physical row 11's x links while the endpoints
    // served on at their port rate: no requests backed up in the request network and its round robin by where they
    // join, the device's per-row skew, never acted)
    uint32_t noc_resp_hold = 0;
    // dram_resp_hold_chan T (0: off; a study switch): a DRAM read whose
    // response comes in later than unloaded by more than T cycles (its path's links booked ahead, as noc_resp_hold
    // measures it) holds its channel for the excess over T: the channel's data path returns its reads in order, so a
    // response its endpoint cannot send stops the reads of the channel's other endpoints (the other NoC's) too
    uint32_t dram_resp_hold_chan = 0;
    // noc_l1_net 1 (0: off): a read served by another Tensix core's L1 crosses a flit-level wormhole network
    // instead of the links' bookings: its request (1 flit) from the reader's NIU, its response (1 + len / flit flits)
    // from the far core's NIU noc_l1_net_svc cycles after the request lands there, each NIU injecting one flit a cycle
    // from one queue (requests and responses in order). Each router has three inputs (its NIU, the link in x, the link in
    // y), each a FIFO of noc_l1_net_buf flits per virtual channel (VCs: the dateline's two, times two with
    // noc_l1_net_classes 2 for requests / responses apart); an output (eject, x, y) is held by one packet per downstream
    // VC from its head to its tail, given to the inputs in turn; a link carries one flit a cycle (round robin over its
    // held VCs with credit: room downstream), a flit taking noc_hop cycles a hop; the NIU ejects one flit a cycle. The
    // head of an input's FIFO waiting for its output holds what is behind it (head of line). The other traffic (DRAM,
    // writes, multicasts) keeps the bookings and does not see this network (for many cores reading other cores' L1 at
    // once: the device's network carries about half of the links' rate under many flows)
    uint32_t noc_l1_net = 0;
    // noc_l1_net_early 1 (with noc_l1_net; 0: off; a study switch): a
    // read's request enters the network noc_issue cycles before the command's start (at the issuing step's time, as
    // l1_write_net_early's writes); its response still lands the lookahead (noc_issue + noc_hop) after its tail is out
    // in the network's time, so at most noc_hop late in the true time. Off, a read crossing the network pays noc_issue
    // more than a read on the links' bookings (64 B from the next core: 262 cycles against the device's 228)
    uint32_t noc_l1_net_early = 0;
    uint32_t noc_l1_net_buf = 20;   // (L1 cross-read benches: 16 / 20 / 24 / 28 / 40 flits mean |log| 0.168 / 0.140 / 0.149 / 0.147 / 0.165)
    uint32_t noc_l1_net_flit = 64;
    uint32_t noc_l1_net_svc = 0;   // (the landing's lookahead, look_ cycles, is taken out of it: l1net_land)
    uint32_t noc_l1_net_classes = 1;
    // with noc_l1_net (each 0 / 1: off): noc_l1_net_slave S: a far core's
    // NIU holds at most S read requests (taken, their response not yet fully injected); a request beyond waits at the
    // head of its router input. noc_l1_net_pool P: a router input's VCs share P flits (each VC still at most its own
    // buffer, and a VC holding no flit has room for one). noc_l1_net_req_buf: with noc_l1_net_classes 2, the request
    // VCs' buffer (0: noc_l1_net_buf). noc_l1_net_resp_vcs R: with noc_l1_net_classes 2, R response VCs a dateline
    // half, a packet taking the free one with the most room at each hop (BH: two, the buddy bit; tt-isa-documentation
    // NoC). Together (S 6, P 40, response buffers 12, request buffers 32, R 2, classes 2) the L1 cross-read benches'
    // 91 arms come within mean |log| 0.149 of the device (the links' bookings 0.539, noc_l1_net alone 0.333):
    // requests waiting at their targets take the shared input buffers the responses pass through, so a ring whose
    // demand passes its capacity collapses, NoC 1's checkerboard against NoC 0's
    uint32_t noc_l1_net_slave = 0;
    // noc_l1_net_svc_gap G (with noc_l1_net; 0: off): a far core's NIU
    // takes its read requests one at a time: a response is ready no sooner than G cycles after the previous response
    // was (or its flits, when more: l1net_svc_gap; its own flits follow at a flit a cycle). Measured: 60 readers' reads
    // on 8 far cores, 120 reads of 256 B / 480 reads of 64 B a core, ran +34 / +49 % against the same reads spread over
    // 120 cores, while off (a response ready when its request lands, its flits a flit a cycle) gives +1.5 / 0 %
    uint32_t noc_l1_net_svc_gap = 0;
    // noc_req_l1 1 (0: off; with noc_req_net and noc_l1_net): a read
    // from another Tensix core's L1 sends its request (one flit) through the DRAM reads' request network (noc_req_net:
    // the same local port, router queues, VCs and round robin) to the far core's router, whose NIU then takes it as a
    // request of the flit-level network (noc_l1_net_slave; its response unchanged). On Blackhole every read request
    // travels in one static VC whatever it reads (tt-metal's noc_nonblocking_api.h: NOC_CMD_STATIC_VC for reads), so an
    // L1 read request behind DRAM read requests waiting for full endpoints waits with them. 2: the request waits only in
    // its reader's local port of the request network (behind its own DRAM read requests there, and for room in the next
    // router's queue as they do), then enters the flit-level network at its reader's NIU as without it (its links and
    // buffers unchanged). Off, the two never meet
    uint32_t noc_req_l1 = 0;
    // noc_req_inject Q (0: off; with noc_req_net): a core's NIU holds at most Q of its read requests in the
    // request network not yet out of its router's local port on a NoC (DRAM reads, and L1 reads with noc_req_l1); a
    // read issued beyond that is taken but keeps its command buffer busy until one of them leaves the local port, so the
    // RISC's next command on that buffer waits there (the issue stalls, as the device's 128-user KDA recurrence reader's
    // first batch on the top rows). A read held in the NIU behind the core's own writes (dram_write_net_rdhold)
    // counts as one not yet out of the local port too.
    // Off, the local port takes every request at once
    uint32_t noc_req_inject = 0;
    // noc_niu_rd N / noc_niu_rd_bytes B (0: off): a core's NIU on a NoC
    // takes at most N reads (or B bytes of reads; a read alone always goes) that have not fully come back, whatever they
    // read (DRAM, another core's L1, a DRISC's L1). A read beyond that waits in its command buffer, which stays busy
    // (the RISC's next command on it waits: the issue stalls), until a response completes; the oldest waiting read goes
    // then (tt-metal's Blackhole noc_nonblocking_api.h: a command buffer is ready again only once the NIU takes the
    // command; measured: 36 DRAM reads a core stall their own issue 11 us, 18 do not)
    uint32_t noc_niu_rd = 0;
    uint32_t noc_niu_rd_bytes = 0;
    uint32_t noc_l1_net_pool = 0;
    uint32_t noc_l1_net_req_buf = 0;
    uint32_t noc_l1_net_resp_vcs = 1;
    // dram_write_net 1 (0: off): a NoC write to a DRAM bank crosses the flit-level network of noc_l1_net (its
    // packet, 1 + len / noc_l1_net_flit flits, of the request class, from the writer's NIU; the same routers, buffers and
    // round robin, whatever noc_l1_net is) in place of the links' bookings, and its tail at the DRAM endpoint writes it
    // into the channel then (dram_serve) and acks it (the ack's hops back). Its sent counters (noc_async_writes_flushed)
    // move when its tail is in the router. Off, a write books its links at issue as a stream (noc_link_mode) and the
    // channel beside the reads: writes converging on the DRAM columns share each link perfectly (mode 2, a packet up to
    // noc_link_buffer) or hold it as a wormhole (mode 6, larger): the device's chip-wide 2 KB writes about 1.4 x slower,
    // its 4 KB writes 2-3 x faster than that. The other traffic (reads,
    // writes to L1, multicasts) keeps the bookings.
    // dram_write_net_cmdq Q (with dram_write_net; 0: off): a core's NIU holds at most Q DRAM writes (of either NoC's port)
    // whose head is not yet in its router; a write command beyond keeps the command buffer busy until one of them goes
    // in (the core's next noc_async_write waits there: the device's egress stalls under a write load).
    // dram_write_net_links 1 (with dram_write_net; 0: off): a write's flit takes a router link the links' bookings (the
    // other traffic: reads' data, writes to L1, multicasts) hold by turns with them (every other cycle, each such flit
    // pushing the booked traffic's free time a cycle on) and books a free one for its cycle; 0: the network's links
    // apart from the bookings (the two never see each other). 2 (a study switch):
    // the same turns, but only while a booking holds the link now (each link keeps its last two busy runs, start and
    // end): with 1, a booking made ahead (a read's response booked when the DRAM serves it, before the network's time
    // gets there) counts from now until its end, so the network's flits take every other cycle of an idle link and
    // push the booking on (column writers under one-at-a-time reads: 35.7 B/c, the device 58.0)
    uint32_t dram_write_net = 0;
    uint32_t dram_write_net_cmdq = 0;
    uint32_t dram_write_net_links = 0;
    // dram_write_net_buf W (with dram_write_net; 0: the VC's buffer, noc_l1_net_req_buf): a write's flits fill at most W
    // flits of a router input's VC (the unicast write VC's buffer; the L1 benches' request buffer was fitted on 1-flit
    // read requests and does not hold a write's data)
    uint32_t dram_write_net_buf = 0;
    // dram_write_net_rdhold 1 (with dram_write_net; 0: off): a core's DRAM read on a NoC whose NIU still has DRAM writes
    // to put into the network (queued, or the one going in) waits in the NIU until the next write's tail is in (the
    // request takes its turn between the writes' packets: one port into the router); off, the request leaves at once
    // (noc_read_bypass, the request network)
    uint32_t dram_write_net_rdhold = 0;
    // noc_l1_net_link_bytes L (0: one flit a cycle): the network's router links carry L bytes a cycle (a token
    // bucket a link: a flit of noc_l1_net_flit bytes goes when its link has that many; noc_link_bytes_per_cycle is the
    // bookings' rate)
    uint32_t noc_l1_net_link_bytes = 0;
    // noc_l1_net_coarse K (0 / 1: off, every value unchanged): the flit-level
    // network ticks every K cycles with flits K times as large (a data packet of F = 1 + ceil(len / noc_l1_net_flit)
    // fine flits at far address a: floor((j + 1) F / K) - floor(j F / K) flits, j = a / len, the remainder carried
    // along a run of equal packets so that its link bytes are the fine network's; fewer than K fine flits: one),
    // its buffers and pools in K times fewer flits (rounded up),
    // a link's bytes K cycles' worth a tick, a hop the nearest multiple of K cycles. The same routers, VCs, credits
    // and arbitration on a K-cycle quantum: the approximate mode's (values change; K = 3 makes the 9-cycle hop exact)
    uint32_t noc_l1_net_coarse = 0;
    // noc_l1_net_xbar_in 1 (0: off): a router input port gives
    // the crossbar one flit a cycle over all its VCs (a flit going on and one turning or ejecting from the same input
    // take turns; merging from two inputs into one output is the output's turn as without it); the outputs take turns
    // being served first. l1net_tick<true>, a separate instance of the same loop, so that the switch costs main's
    // loop nothing
    uint32_t noc_l1_net_xbar_in = 0;
    // l1_write_net 1 (0: off): a NoC write (or inline write) to a Tensix core's L1 crosses the same flit-level
    // network as dram_write_net's DRAM writes (a packet of 1 + len / noc_l1_net_flit flits, the request class, from the
    // writer's NIU, whatever dram_write_net and noc_l1_net are), in place of the links' bookings (noc_link_mode) and the
    // destination port's: its bytes land when its tail is out at the destination's router, its ack goes back over its
    // hops then; its sent counters move when its tail is in the writer's router, as a DRAM write's. The switches of the
    // network's writes (dram_write_net_cmdq, dram_write_net_links, dram_write_net_rdhold, dram_write_net_buf) count
    // these writes too (one NIU, either destination). 2: atomics to a Tensix core's L1 too (a 1-flit packet; the
    // read-modify-write when it is out at the far router, noc_atomic_serial there as at the port; its response back over
    // its hops), so that a semaphore increment after writes to the same core never overtakes them in the network.
    // Multicasts keep the bookings. Off, writes converging on cores (a grid column's all-to-all exchange: the expert
    // op's down cores, row swaps) share each link perfectly up to noc_link_buffer and hold it as a wormhole
    // above. 3: as 2, and a write (or inline write) to an
    // Ethernet core's L1 too (a fabric mux's packets to its router's channel buffers): every write packet then crosses
    // the network the read requests of its NoC see (noc_req_wr_share), whatever it writes
    uint32_t l1_write_net = 0;
    // l1_write_net_early 1 (with l1_write_net; 0: off): these packets enter the network noc_issue cycles before the
    // command's start (at the issuing step's time: the start is that step's time + noc_issue or later), and their
    // landing, counters and ack are that much later than their times in the network. The network runs in the global
    // domain, whose effects on a tile land no sooner than the lookahead (noc_issue + noc_hop): without this a packet
    // lands a whole lookahead after its tail is out (a 2 KB write to the next core 1.13 x the device's time);
    // with it noc_hop after at most (none for the ack of a write that crossed a hop). The network's arbitration sees
    // these packets that much early beside DRAM writes'
    uint32_t l1_write_net_early = 0;
    // dram_read_net 1 (0: off; a study switch): a DRAM read's response (the
    // request network's reads, req_endpoint) crosses the flit-level network of noc_l1_net / dram_write_net from the
    // endpoint's router to the reader (1 + len / noc_l1_net_flit flits, the response class), in place of the links'
    // bookings and the reader's port (read_response): its data and counters when its tail is out at the reader. It
    // enters the network the lookahead (noc_issue + noc_hop) before its data is ready at the endpoint and lands that
    // much after its tail is out (the network runs in the global domain). One network for the DRAM reads' data, the
    // DRAM writes (dram_write_net) and the L1 writes (l1_write_net): its routers' round robin and buffers share a link
    // among the flows that meet there (the rows far from a DRAM column starved on NoC 0). With it,
    // noc_resp_hold is replaced by dram_read_net_q Q (0: no limit): an endpoint whose router's NIU holds Q responses
    // not yet all in waits (polling every dram_read_net_poll cycles, 0: 8) before it serves the next read
    uint32_t dram_read_net = 0;
    uint32_t dram_read_net_q = 0;
    uint32_t dram_read_net_poll = 0;
    // dram_read_net_qflits F (with dram_read_net; 0: off, Q counts responses): the endpoint waits while its NIU holds
    // responses with F flits or more not yet in (a buffer of flits: small responses do not hold it as soon as large ones)
    uint32_t dram_read_net_qflits = 0;
    // dram_wq_chan 1 (with dram_write_net and dram_chan_queue; 0: off): a DRAM write
    // whose tail lands at an endpoint while its channel has endpoints (reads of either NoC) waiting for it, or holds
    // buffered writes, goes into the channel's write buffer (acked as taken) and is written in its turn in the
    // channel's queue with the waiting endpoints (chan_wait_, FIFO: a read of each endpoint, each buffered write, in the
    // order they came); 2: the buffer takes one place in that queue (one write a turn, its next turn at the back: the
    // waiting endpoints and the writes alternate); a write whose head finds that buffer full (dram_wq_entries) waits in
    // the router. Off, a write landing at an endpoint without reads queued at that same endpoint takes the
    // channel at once, ahead of the other NoC's waiting reads (measured with NoC 1 writes beside NoC 0 reads: 1.66 x
    // the device's rate, the reads 0.98)
    uint32_t dram_wq_chan = 0;
    uint32_t dram_wq_chan_entries = 0;  // (dram_wq_chan: the channel's write buffer, writes; 0: dram_wq_entries)
    // dram_write_reqnet 1 (0: off; with noc_req_net): a NoC write to a DRAM bank takes its turn at the
    // endpoint with the reads: its request crosses the request network (one flit, the routers' round robin) into the
    // endpoint's FIFO, and the endpoint, when it comes to it, writes it into the channel (bytes / its port's rate)
    // and acks it. Off, a write books the channel as it arrives, beside the queued reads. (Measured: under flood
    // readers a write waits 10-20 thousand cycles at first and less as the readers finish, a lone writer too: a far
    // requester's share of the endpoint, as the top rows' reads)
    // dram_write_reqnet 2: as 1, and the write's data follows its request's turn at the endpoint (its links not booked
    // at issue; the endpoint adds the data's serialization at the link's rate): the writers' data then take the request
    // network's order, the row next to the endpoint first
    uint32_t dram_write_reqnet = 0;
    // dram_write_np_cycles W (with dram_write_reqnet; 0: off): a non-posted DRAM write holds its endpoint at least W
    // cycles when the endpoint takes it (a small acked write's turn; the posted ones keep the port rate: 32 writers
    // posting 64 B to one bank, 1.7 cycles a write)
    uint32_t dram_write_np_cycles = 0;
    // dram_rw_turn T (0: off): a DRAM channel switching between a read and a write (either way) loses T cycles (the
    // GDDR bus turnaround; the channel's last kind is kept per channel)
    uint32_t dram_rw_turn = 0;
    // dram_port_vc 1 (0: off; with dram_write_net, dram_chan_queue and dram_wq_reads_first 3):
    // a DRAM endpoint's NoC port takes its reads and the writes of the reads' request
    // class (static VC 1, or no static VC) into ONE queue: such a write waits in the endpoint's write buffer behind the
    // reads queued there (dram_wq_reads_first 3) and the buffer goes into the channel in one run. A write of another
    // static VC (0, 2, 3) is another input: it is held in its router until the channel takes it in its turn with the
    // waiting endpoints' reads (chan_wait_; acked when written), never buffered. With dram_rw_turn T the channel's bus
    // turns round only between a port's reads and such a write at the same port (each access carries its port's tag,
    // port_tag_; the other accesses break the run). (The nvc device bench: writes on VC 0 / 2 / 3 beside DRAM reads
    // make both 1.3 - 1.7 x slower, VC 1 writes do not; a NoC 1 write is another port and stays cheap.)
    uint32_t dram_port_vc = 0;
    // dram_write_bytes_per_cycle (0: dram_bytes_per_cycle): a DRAM channel's rate for writes
    uint32_t dram_write_bytes_per_cycle = 0;
    // dram_bank_n N (0: off): a DRAM channel's GDDR banks. A NoC read or write's channel-local address a (its
    // far address) picks the bank ((a >> dram_bank_lsb) ^ (dram_bank_xor ? a >> dram_row_lsb : 0)) mod N and the row
    // a >> dram_row_lsb; a request to another row than the one its bank holds open waits dram_row_miss cycles (precharge
    // and activate) from when the bank is free, then takes the channel's bus for its bytes; the bank is busy until its
    // data has gone. dram_row_cal 1: the bus is booked on a calendar of 16-cycle slots (a request to another bank takes
    // the bus while an earlier one's row opens, as the controller reorders); 0: in order. The DRISC's DMA reads and the
    // write buffer's writes (no address) take the bus without bank timing
    uint32_t dram_bank_n = 0;
    uint32_t dram_bank_lsb = 11;
    uint32_t dram_bank_xor = 0;
    uint32_t dram_row_lsb = 15;
    uint32_t dram_row_miss = 0;
    uint32_t dram_row_miss_w = 0;  // (a write's row miss, 0: dram_row_miss; write recovery added)
    uint32_t dram_row_cal = 0;
    // dram_bank_occ / dram_bank_occ_w P (0: 100): a read's / write's bank is busy P % of its bus time (a bank, or a
    // GDDR channel of the pair a controller drives, moving its data at 100 / P of the controller's rate: 2 channels
    // interleaved at a bit, each at half the rate, are dram_bank_n 2, dram_bank_lsb the bit, occ 200)
    // dram_bank_fold F (0: off): the bank index is the XOR of the F bits from dram_bank_lsb on, taken log2 N at a time
    // (N 2, F 6: the parity of bits lsb .. lsb + 5, so every power-of-two stride in that range alternates the banks)
    uint32_t dram_bank_fold = 0;
    // dram_row_close W (with dram_bank_n; 0: off): a bank idle for W cycles or more before a request comes
    // (from its last access's end) has closed its row: the request pays no dram_row_miss (an idle bank's activate is in
    // dram_latency, as a lone read's), only a bank used within W cycles and holding another row does. dram_act_rc T
    // (with dram_bank_n; 0: off): a bank opens a row (a request to another row than its open one, or any request after
    // dram_row_close's idle) no sooner than T cycles after its last opening (the row cycle time): readers interleaving
    // their runs in one bank wait for it, a lone reader's runs and the banks taking turns do not
    uint32_t dram_row_close = 0;
    uint32_t dram_act_rc = 0;
    // dram_chan_fair 1 (with dram_chan_queue; 0: off): an endpoint whose read finds other endpoints (or the
    // DMA, or held writes) waiting for its channel takes its turn behind them (chan_park), even when the channel's
    // backlog is short: the channel's ports share it by turns. Without it an endpoint ready again as the backlog drains
    // goes straight in ahead of the waiting ones (a port as fast as its channel then starves the other ports)
    uint32_t dram_chan_fair = 0;
    // dram_frfcfs W (with dram_bank_n; 0: off): an endpoint whose next read (the head of its queue) would
    // open another row in its bank serves instead the oldest of its next W queued reads that hits its bank's open row
    // (first-ready, first-come first-served: a GDDR controller's row hits ahead of the misses), at most
    // dram_frfcfs_cap times in a row past the same head (0: 4)
    uint32_t dram_frfcfs = 0;
    uint32_t dram_frfcfs_cap = 0;
    uint32_t dram_bank_occ = 0;
    uint32_t dram_bank_occ_w = 0;
    // Measured (one core's multicasts on the device): on NoC 0 each destination slows a multicast by
    // noc_mc_dest_pct percent and lands its data noc_mc_dest_cycles later; on NoC 1 the rectangle's shape does, not
    // the count: one grid column holding the sender noc_mc_n1_col_pct / _cycles (the experts op's x down a column,
    // 36 B/c), one without it noc_mc_n1_colout_pct / _cycles, wider noc_mc_n1_rect_pct / _cycles (its records to the
    // 64 + 32 cores, 20 B/c). 0: the link's rate
    uint32_t noc_mc_dest_pct = 0, noc_mc_dest_cycles = 0;
    uint32_t noc_mc_n1_col_pct = 0, noc_mc_n1_col_cycles = 0, noc_mc_n1_colout_pct = 0, noc_mc_n1_colout_cycles = 0;
    uint32_t noc_mc_n1_rect_pct = 0, noc_mc_n1_rect_cycles = 0;
    // A multicast bench (the same multicasts back to back, one barrier at the end): a multicast also holds its port a
    // fixed time before its data, the next one waiting it out (the stream of 8 / 32 KB to a rectangle: ~270 + bytes /
    // 30 cycles each), which one-at-a-time transfers cannot tell from latency. noc_mc_*_fixed: those cycles of port
    // time a multicast (NoC 0: noc_mc_dest_fixed a destination; NoC 1 by its shape); 0: none. (The bench fits them as
    // part of noc_mc_*_cycles moved from latency to port time.) noc_mc_n1_rowin 1: a NoC 1 multicast to a one-row
    // rectangle in the sender's own row (the router matmul's x, rm_x) takes noc_mc_n1_rowin_pct / _cycles / _fixed,
    // else the rect values
    uint32_t noc_mc_dest_fixed = 0, noc_mc_n1_col_fixed = 0, noc_mc_n1_colout_fixed = 0, noc_mc_n1_rect_fixed = 0;
    uint32_t noc_mc_n1_rowin = 0, noc_mc_n1_rowin_pct = 0, noc_mc_n1_rowin_cycles = 0, noc_mc_n1_rowin_fixed = 0;
    // noc_mc_hop_fixed (0: off, the shape classes above): an unlinked multicast's fixed port time a packet is
    // noc_mc_hop_base + noc_mc_hop_fixed x H / 16 cycles, H the hops to its farthest destination along the NoC (either
    // NoC, any rectangle), in place of noc_mc_dest_fixed / noc_mc_n1_*_fixed (five measured shapes: a NoC 1 column
    // 139 / 173, the sender's row 262, a rectangle 396 / ~456, a NoC 0 row of 8 ~187 = 16-18 cycles a hop of the
    // farthest destination, not a constant per shape class)
    uint32_t noc_mc_hop_fixed = 0, noc_mc_hop_base = 0;
    // rv_lsu 1: the cores' pipeline timing (rv32.h RvPipe): loads and multiplies
    // hold the core one cycle and their results are ready rv_load_latency (L1) / rv_load_local_latency (the core's
    // RAM) / rv_mul_latency later; an instruction waits for its sources and for room in the retire-order queue
    // (rv_retire_queue, at most 16); L1 stores coalesce in a queue of rv_store_queue groups (at most 16), a group of a
    // 16-byte region draining every rv_store_group_cycles. 0: every instruction holds its core for its cpi
    uint32_t rv_lsu = 0;
    // rv_mmio_use (with rv_lsu; 0: off): an MMIO load (a register outside L1: the NoC's command buffers and
    // status, the wall clock, the CB and mailbox registers) still holds its core cpi.load_mmio cycles, and its result is
    // ready rv_mmio_use cycles after that: the next instruction that reads it waits for it, an independent one does not
    // (a device bench: the same MMIO load loop is 1 cycle longer when the use is
    // right behind the load than with one instruction between; a NoC command buffer's poll and its branch pay it)
    uint32_t rv_mmio_use = 0;
    uint32_t rv_mmio_use_win = 0;  // 1: rv_mmio_use only for the NIUs' registers and the debug ones (the wall clock)
    uint32_t rv_load_latency = 8;
    uint32_t rv_load_local_latency = 2;
    uint32_t rv_mul_latency = 2;
    uint32_t rv_retire_queue = 8;
    // rv_load_ahead K (0: off; with rv_lsu; a study switch): an instruction
    // other than a load issues only once every L1 load missing L0 that came K or more instructions before it has its
    // result; loads themselves are held only by rv_load_inflight. A device bench: decode_prepare's widen loop as
    // captured (8 L1 loads among ALU ops and 16 stores) takes 83.6 cycles a turn, orrery without it 64 (rv_retire_queue
    // 4: 84, but independent loads back to back then 17 % slow: 2.89 cycles a load against the device's 2.47)
    uint32_t rv_load_ahead = 0;
    // rv_load_retire R (0: off; with rv_lsu): an L1 load (L0 missed) holds its
    // entry of the retire-order queue (rv_retire_queue) R cycles from its issue, while its value reaches the
    // instructions that use it rv_load_latency cycles on (retire later than the data); rv_load_rq_bypass 1:
    // a load (LOAD / LOAD-FP) issues even when the queue is full, only the other instructions wait for room. Device
    // benches (an L1 load then K independent addis): each load costs ~3 cycles over its slot at K 2..7 and
    // ~7 at K 8..12, a 64-nop tail adds nothing, two loads a unit ~2.6, independent loads 1.84 cycles each; queue 8 +
    // R 15 + the bypass gives 3.6 / 7.1 / 2.5-3.3 / 1.88 (without them 0.5-1 at every K; rv_retire_queue 4 gives 4 at
    // K >= 3)
    uint32_t rv_load_retire = 0;
    uint32_t rv_load_rq_bypass = 0;
    // rv_load_retire_use 1 (with rv_load_retire; a study switch): an L1 load's long hold
    // of its retire-queue entry ends when an instruction reads its result (at that reader's issue, not before the value
    // is there): only a load whose value no instruction has read yet holds it the R cycles. 2: also, an L1 load right after
    // another (the instruction before it a held L1 load) takes no hold of its own: its group's first load holds for
    // them all, and reading any of them ends it. 3: the groups of 2 without the reading (a read ends no hold). 4: a load
    // to another word of a 16-byte region that a held load (one of the last 4) still holds takes no hold of its own. 5: 3 + 4
    // (the cpidiv device bench: a load read at position 1 / 3 / 5 / 7 of the 8 instructions after it costs
    // 17.0 cycles a unit each, as R 15 alone: a read ends no hold, so 1 / 2 are out; 3 + 4 bring copy64 / move32 and the
    // routing top-k's zero keys to the device)
    uint32_t rv_load_retire_use = 0;
    uint32_t rv_store_group_cycles = 5;
    uint32_t rv_store_queue = 4;
    // a load from the store queue's 16-byte regions not yet drained waits for the queue to drain, then
    // rv_store_load_wait more cycles; rv_store_load_word 1: only a load of a word stored there (measured: the device
    // waits for a load of the word just stored, 2 more cycles, and not for another word of the same region), 0: any
    // word of the region (the default, which the fitted cost tables assume)
    uint32_t rv_store_load_word = 0;
    // rv_store_drain_load 1 (0: off; with rv_lsu): a load from L1 issued while a closed group of the store
    // queue drains (a store to another 16-byte region closed it: from its drain's start + 2 cycles to its end +
    // rv_store_load_wait) waits as a load of a stored word does (to the drain's end + rv_store_load_wait), whatever word
    // it reads; a load in the drain's first cycle goes first (measured: a byte or word store to a new region every
    // unit, then K addis, then a load: the device 16.6 cycles a unit for K = 1..4, 17.0 / 17.2 / 18.9 for K = 5 / 6 /
    // 8, 11.0 for K = 0, against 10.9 + K with it off; the same region every unit as with it off)
    uint32_t rv_store_drain_load = 0;
    uint32_t rv_store_load_wait = 0;
    // rv_store_group_timeout T (0: off; with rv_lsu): the store queue's open group closes by itself T cycles
    // after the last store into it when no store to another region has closed it by then, and drains from that time as
    // a group closed by a store does (rv_store_drain_load: a load that comes during that drain waits for it).
    // rv_store_timeout_mode, bits: 1 the T cycles from the store that opened the group; 2 such a drain holds a load
    // only once a store to the same 16-byte region has come since it began; 4 only a group that took two stores or
    // more times out (a group of one store closes at the next store elsewhere: a walk with a token of its own a pick,
    // each byte in another group, waits as a store-closed drain makes it). Fitted: T 16,
    // mode 4, with rv_store_drain_load 1 (the cpidiv captures' mean |log| 0.0229 -> 0.0143). Off, an open group closes
    // only at a store to another region, a load of a word in it or a fence (measured: a byte store to the same
    // byte or the same group every unit, G addis, a load from elsewhere and its use, K addis: the device as with it off
    // for a store period of 11 .. 15 cycles, +1.6 / +2.2 / +1.0 cycles a unit at 17 / 19 / 21, +1.7 / +1.4 / +0.5 / 0
    // for G = 1 / 2 / 4 / 6 at 19; a store to a new group every unit as with it off)
    uint32_t rv_store_group_timeout = 0;
    uint32_t rv_store_timeout_mode = 0;
    // rv_l1_port 1 (0: off; with rv_lsu): the cores of a Tensix tile (rv_l1_port_harts, bit i = hart i: 0 BRISC,
    // 1..3 TRISC0..2, 4 NCRISC; 0: all five) share one L1 port (rv32.h RvL1Port): a load
    // from L1 (not from L0) holds it rv_l1_port_load cycles when it issues, a store group's write rv_l1_port_store when
    // it drains (rv_l1_port_store + rv_l1_port_rmw for a group with a word not stored), each at the first time from its
    // own that the port is free; a load that found it taken waits rv_l1_port_wait cycles more. The cpidiv device bench
    // (both cores at once): BRISC and NCRISC running the same load / store loop at once take 1.1-1.8x as long as
    // either alone; off, each core has an L1 port of its own
    uint32_t rv_l1_port = 0;
    uint32_t rv_l1_port_harts = 0;
    uint32_t rv_l1_port_load = 1;
    uint32_t rv_l1_port_store = 1;
    uint32_t rv_l1_port_rmw = 0;
    uint32_t rv_l1_port_wait = 0;
    // (rv_l1_port_rmw_load R: no load of the tile's cores issues within R cycles of the start of a group's write that
    // was not filled: measured, one such group an iteration costs a row move ~9 cycles whatever its words, eight of them in
    // a row ~5.5 each: a wait, not the port held)
    uint32_t rv_l1_port_rmw_load = 0;
    // rv_store_drain_load 2 (a study): a load waits for any closed group's drain it comes
    // during (from the drain's second cycle to its end), whatever the group's place in the queue (1: only a drain with no
    // backlog, to its end + rv_store_load_wait)
    // with rv_lsu: 1 records a load's miss (rv_load_inflight, the L0 line) once the load is done, so a load the core
    // tries again (a yield: the events pending, a system's windows) waits as it did the first time; 0 at each try (a
    // load tried twice has two misses in flight: the result depends on the yields; the default, which the fitted cost
    // tables assume)
    uint32_t rv_load_commit = 0;
    // with rv_lsu: the L0 data cache (rv_l0_lines lines of rv_l0_line_bytes, an L1 load from a held line ready
    // rv_l0_hit_latency later; 0 lines: none, every L1 load rv_load_latency) and at most rv_load_inflight L1 loads
    // missing it outstanding (0: no such limit, only the retire queue)
    uint32_t rv_l0_lines = 0;
    uint32_t rv_l0_line_bytes = 16;
    uint32_t rv_l0_hit_latency = 2;
    uint32_t rv_load_inflight = 0;
    // rv_icache 1: each Tensix tile core's instruction cache (rv32.h RvIcache): lines of
    // rv_ic_line_bytes, rv_ic_ways ways (0: fully associative), rv_ic_bytes_<core> bytes a core, rv_ic_miss cycles a
    // missed line; emptied when the firmware writes RISCV_IC_INVALIDATE (before every program). 0: free fetches. The
    // sizes are the Wormhole page's (the Blackhole one gives none); the miss cost is a placeholder until measured.
    // rv_bp (0: off): the branch predictor (rv32.h RvBpred): 1 static (backward taken, forward not), 2 a
    // 2-bit counter a pc (rv_bp_entries, by pc / 4), 3 a table of the branches last taken (fitted: rv_bp_entries 256,
    // rv_bp_miss 4, cpi.branch_taken 1, cpi.jump 1); a conditional branch guessed wrong costs rv_bp_miss cycles more
    // (the values from a device branch bench)
    uint32_t rv_bp = 0;
    uint32_t rv_bp_miss = 5;
    uint32_t rv_bp_entries = 64;
    uint32_t rv_bp_ways = 1;  // (mode 3: the table's entries a set, least recently used replaced)
    uint32_t rv_bp_jalr = 1;  // (mode 3: a JALR's cycles more than cpi.jump; 1 keeps its cost of cpi.jump 2 at cpi.jump 1)
    // A mailbox's FIFO, [writer][reader]: words it holds (1..8; 1: ttsim's single slot; 5: the device, measured: a
    // TRISC completes 5 writes to a mailbox nobody reads and waits at the 6th)
    uint32_t mailbox_depth = 1;
    uint32_t rv_icache = 0;
    uint32_t rv_ic_line_bytes = 16;
    uint32_t rv_ic_ways = 0;
    uint32_t rv_ic_miss = 8;
    // rv_ic_fill F (0: off; with rv_icache and rv_l1_port): a missed
    // line's fill holds the Tensix tile's shared L1 port (rv_l1_port's, whatever rv_l1_port_harts) F cycles from the
    // first time it is free; the miss costs the wait more. The icl1 device bench: TRISC1's 8 KB of straight-line
    // code refetched each pass costs 2.0 cycles a 32-byte line on an idle L1 and with heavy NoC traffic into and out of
    // the core's L1, +2.1 with TRISC0 loading and TRISC2 storing L1 words in loops meanwhile
    uint32_t rv_ic_fill = 0;
    uint32_t rv_ic_bytes_brisc = 2048;
    uint32_t rv_ic_bytes_trisc0 = 2048;
    uint32_t rv_ic_bytes_trisc1 = 512;
    uint32_t rv_ic_bytes_trisc2 = 2048;
    uint32_t rv_ic_bytes_ncrisc = 512;
    // rv_div 1: a divide costs by its operands (rv32.h div_cycles): rv_div_cycles = {fast: by 0 or 1 (and the signed
    // -2^31 / -1), base, per4, max}: min(max, base + per4 x floor((bits(|dividend|) - 1) / 4)), in place of cpi.div
    // (measured: 2, and 6 + 4 a further 4 bits up to 33). 0: cpi.div for every divide
    uint32_t rv_div = 0;
    uint32_t tt_setdvalid = 0;  // SETDVALID's form (a study: sim.cpp's TT_OP_SETDVALID; 0 the default reading)
    uint32_t rv_div_cycles[4] = {2, 6, 4, 33};
    uint32_t tt_mop_buffer = 16;        // raw pushes a thread's MOP buffer holds (a MOP or REPLAY is one)
    uint32_t tt_gate_fifo = 13;         // expanded instructions between the expander and the Wait Gate
    uint32_t tt_cost[256];              // cycles a Tensix instruction holds its unit, by opcode
    uint32_t poll_wake = 2;             // a parked core sees a change this much after it, plus one loop
    // Ethernet links: each tile's transmitter serializes a command's bytes plus a frame's
    // overhead for every eth_frame_bytes of it at eth_bytes_per_kcycle bytes a thousand cycles (25 GB/s at 1.35 GHz:
    // 18,519); the bytes land at the peer eth_latency cycles after they are serialized, in order. A queue's command
    // is ongoing (TXQ CMD / STATUS) from the register write until its bytes are serialized; eth_cmd_cycles before its
    // first byte. A remote register write is eth_reg_bytes on the wire. The peer's PTP timer reads eth_ptp_value.
    uint32_t eth_bytes_per_kcycle = 18519;
    uint32_t eth_frame_bytes = 1500;  // ETH_TXQ_MAX_PKT_SIZE_BYTES: 1500 by default (the fabric does not set it)
    uint32_t eth_frame_overhead = 64;  // preamble, header, FCS, gap and the packet mode's own (placeholder)
    uint32_t eth_latency = 600;
    uint32_t eth_cmd_cycles = 8;
    uint32_t eth_reg_bytes = 64;
    // eth_reg_latency L (0: eth_latency): a remote register write (the fabric's credits and completions,
    // TXQ CMD reg) lands L cycles after it is serialized, the data eth_latency
    uint32_t eth_reg_latency = 0;
    uint32_t eth_ptp_value = 0;
    // The host's wait on a word (a system's orrery_system_wait: the boot's replay): its next action host_poll cycles
    // after the write that made the word hold, whatever the system's windows (at least a window: the chips have run
    // to its end). 0: at the end of the window the write fell in (the result then depends on the window's length).
    uint32_t host_poll = 0;
    // (at the end: a field in the middle moves the hot timing fields after it)
    // poll_phase 1: a parked loop sees a change at its first load poll_wake or more after it, the loop going on round
    // with its period from the park (its phase kept), instead of poll_wake plus a whole loop after the change
    uint32_t poll_phase = 0;
    Timing();
};

enum TtUnit : uint8_t { U_SYNC, U_MATH, U_SFPU, U_UNPACK0, U_UNPACK1, U_PACK, U_THCON, U_CFG, U_XMOV, U_COUNT };

struct NocLogEntry {
    uint64_t t_issue, t_done;
    uint32_t tile;
    NocTxn x;
};

// A DRAM tile's RISC's (DRISC) data movement, as the DRISC log keeps it (Sim::log_noc bit 1; orrery_drisc_log): its DMA
// engine's reads (kind 0: t0 the read taken, t1 0; kind 1: t0 its bytes landed in the DRISC's L1) and the NoC commands
// its RISC issues (kind 2: t0 the issue, t1 the transaction's done as the issue books it; noc_kind the NocTxn kind,
// posted). addr: the DRAM address (kinds 0 / 1) or the far address (kind 2); far: the far coordinate (kind 2).
struct DriscRec {
    uint64_t t0, addr;
    uint32_t dt;   // t1 - t0 (kind 2; 0 otherwise)
    uint32_t len;
    uint32_t far;
    uint8_t kind, noc_kind, posted, noc;
};

// A DRAM tile's DRISC log: its latest records in memory (tail), the earlier ones spilled in whole chunks of
// Sim::drisc_chunk_ records to the Sim's own unlinked temporary file (Sim::drisc_push), so that a step's 11-15 M
// records (32 B each, 0.35-0.48 GB) do not stay in the process's memory; Sim::drisc_get reads them back in order.
struct DriscLog {
    std::vector<DriscRec> tail;    // the records after the spilled chunks
    std::vector<uint64_t> chunks;  // each spilled chunk's offset in the file, in order
    uint64_t spilled = 0;          // the records in the chunks
    uint64_t size() const { return spilled + tail.size(); }
};

struct Stats {
    uint64_t events = 0, hart_runs = 0, yields = 0, parks = 0, wakes = 0, tt_insts = 0, noc_txns = 0;
    uint64_t instret[5] = {};
    uint64_t by_kind[4] = {};  // events: hart, Tensix thread, effect, tile wake
};

class Sim final {
public:
    // A table of decoded Tensix words (tt_decoded's: a word's decode depends on the word alone) that the chips one
    // thread runs in turn share (System: one a thread), so that it stays in that core's caches; each chip's own table
    // was cold at each of its runs (32 chips: 32 tables of 512 KB). Values are the same with any table.
    static void* tt_table_new();
    static void tt_table_free(void* t);
    void tt_table_use(void* t);  // (nullptr: the chip's own)
    Sim(Chip& chip, const Timing& tm);
    // The engine state onto a clone of its chip (Chip::clone), e.g. after a boot, to run several programs from there.
    std::unique_ptr<Sim> clone_onto(Chip& c) const;
    ~Sim();
    Chip& chip;
    Timing tm;
    // a DRAM read request's time at its endpoint (dram_port_*), one small inline helper for the hot paths
    inline uint64_t dram_port_cycles(uint64_t len) const {
        uint64_t sp = std::max<uint64_t>(tm.dram_port_min_cycles, tm.dram_port_request_cycles +
                                                                       (len + tm.dram_port_bytes_per_cycle - 1) / tm.dram_port_bytes_per_cycle);
        if (tm.dram_port_flow_bytes_per_cycle) [[unlikely]]
            sp = std::max<uint64_t>(sp, (len + tm.dram_port_flow_bytes_per_cycle - 1) / tm.dram_port_flow_bytes_per_cycle);
        return sp;
    }
    // The state of the step being run (the engine's time, the running core, the earliest pending key, ...): the
    // serial engine's in hot_; a tile group's worker in a parallel phase (Sim::run_par) has its own, H() finds it
    // through the thread (tl_sim_ / tl_hot_), so every step reads and writes the one of its thread.
    struct HartInfo;
    struct Hot {
        uint64_t now = 0;          // the event's time (between runs: the engine's)
        uint64_t cur_time = 0;     // the time of the action being applied (for wakes)
        uint64_t hz_t = 0, hz_k = 0, barrier = ~0ull;  // (must_wait)
        uint64_t issue_start = 0;  // when the last Tensix instruction entered its unit
        uint64_t seq = 0;
        // (run_tb: seq when it took the agent's event now running at H().now, admitted as the batch admits: while
        // nothing has been pushed since (seq the same) and the agent is still at that time, must_wait_local's answer
        // for it is that admission's, go: its first ordered step need not ask again; Sim::agent_admitted)
        uint64_t admit_seq = ~0ull;
        // (ORRERY_TURN_CHECK: the time at which the running step is known to be at its turn, every smaller key taken: an
        // event taken in key order, a tile's event at its turn, a global step that passed must_wait; ~0: ahead of it)
        uint64_t turn_t = ~0ull;
        uint64_t cnow = 0;         // a worker's Chip::now (the wall clock its cores read: Chip::cnow)
        HartInfo* cur_hart = nullptr;  // the core being run (order needs its clock)
        Stats* st = nullptr;       // a worker's counters (nullptr: stats)
        // what is running now, for the waker of a wait: 1 << 28 | hart, 2 << 28 | thread (tile * 3 + th), 3 << 28 |
        // the NoC effect's issuing tile | effect kind << 16, 4 << 28 | tile (a stalled-core recheck), 5 << 28 (host)
        uint32_t cause = 0;
        uint32_t cause_tx = ~0u;   // trace_tx: the transaction of the effect running now (~0: none)
        uint32_t cur_tx = ~0u;     // trace_tx: the transaction new effects belong to (set while one is issued)
        uint32_t escope = 0;       // (ecount_: the scope effects made now are counted in)
        uint32_t cur_dom = ~0u;    // the domain of the step running now (the check that look_ holds)
        uint32_t cur_tile = ~0u;   // the tile whose batch is running (its pending events are not in q_ then)
        bool push_fits = false;    // order_push found the push fits (the tile need not ask again)
        // (run_tb's serial batches: a Tensix thread's run may go on past a push-ahead boundary, Sim::run_thread;
        // tcont_tmax the latest time it went on to, folded into the run's end time as the event it stands for)
        bool tcont = false;
        uint64_t tcont_tmax = 0;
        const Sim* owner = nullptr;  // (a worker's: the engine it runs a phase of)
#if ORRERY_PAR
        // a worker's: events made for other domains (applied after the phase, in any order: keys order them), the
        // effect slots it may take and those it let go, ghosts, its Tensix decode cache, the latest event it ran
        struct Out {
            uint64_t t, k;
            uint32_t kind, id;
        };
        std::vector<Out> out;
        std::vector<uint32_t> eff_free, eff_freed;
        std::vector<uint64_t> ghosts;
        void* ttd = nullptr;  // (its TtDec cache)
        uint64_t g0_lim = 0;  // (the running tile's earliest G0 event that touches it; 0: none set)
        uint64_t t_max = 0;
#endif
    };
    Hot hot_;
#if ORRERY_PAR
    // (the build with tile groups, liborrery_par: make par) the thread's worker Hot (nullptr: none; its owner says
    // which engine it is for), a thread slot read inline (Darwin arm64: the TSD array at tpidrro_el0, a pthread key's
    // slot; elsewhere a thread_local: initial-exec does not load with dlopen, "cannot allocate memory in static TLS
    // block" on Linux). It costs the serial engine 2.5-4.5 % cycles on examples/captures/moe_experts_256 (a load and a
    // compare at every H()), so the default build has none of it: H() is hot_.
    static Hot* tl_get();
    static void tl_put(Hot* h);
    [[gnu::always_inline]] Hot& H() {
        Hot* p = tl_get();
        return p && p->owner == this ? *p : hot_;
    }
    [[gnu::always_inline]] const Hot& H() const {
        Hot* p = tl_get();
        return p && p->owner == this ? *p : hot_;
    }
    [[gnu::always_inline]] Stats& ST() { Stats* p = H().st; return p ? *p : stats; }
    // Chip::now (the wall clock the cores read) as the step's thread sees it
    [[gnu::always_inline]] void cnow_set(uint64_t v) {
        Hot* p = tl_get();
        if (p && p->owner == this) p->cnow = v;
        else chip.now = v;
    }
    [[gnu::always_inline]] uint64_t cnow_get() const {
        Hot* p = tl_get();
        return p && p->owner == this ? p->cnow : chip.now;
    }
#else
    [[gnu::always_inline]] Hot& H() { return hot_; }
    [[gnu::always_inline]] const Hot& H() const { return hot_; }
    [[gnu::always_inline]] Stats& ST() { return stats; }
    [[gnu::always_inline]] void cnow_set(uint64_t v) { chip.now = v; }
    [[gnu::always_inline]] uint64_t cnow_get() const { return chip.now; }
#endif
    int64_t prof_tag = -1;  // the dispatcher's program running here (its launch tag; -1 none): System::prof
    Stats stats;
    // bit 0: every NoC transaction into noc_log (orrery_log_noc; the tile groups off); bit 1: the DRISC log, each DRAM
    // tile's own records (drisc_log_, by tile: written in the tile's own turn, so the tile groups stay; orrery_drisc_log)
    uint8_t log_noc = 0;
    std::vector<NocLogEntry> noc_log;
    std::vector<DriscLog> drisc_log_;  // (a tile's records past drisc_chunk_ in its tail go to drisc_fd_; the spill
                                       // file's fields at the class's end, drisc_chunk_ ..)
    void drisc_push(uint32_t tile, const DriscRec& r);  // a record into tile's log (its tail; a full tail spilled)
    void drisc_drop(size_t tiles);    // every tile's records and the spill file gone; then `tiles` empty logs
    // n of tile's records from i on into out (fewer at the log's end); how many
    uint64_t drisc_get(uint32_t tile, uint64_t i, uint64_t n, DriscRec* out) const;
    // (out of line, so the hot callers keep their control flow) a NoC command issued (log_noc
    // set): into noc_log (bit 0) and, from a DRAM tile, its DRISC log (bit 1)
    void noc_log_add(const Tile& t, const NocTxn& x, uint64_t done);
    // the DRISC log's DMA records (log_noc bit 1): a read taken (kind 0) / landed (kind 1) at t
    void drisc_dma_note(uint32_t tile, uint8_t kind, uint64_t t, uint64_t addr, uint32_t len);
    // For the oracle comparison: how often each core executed each pc, and the wait loops it was parked in
    // a write to one of these L1 words bumps done_writes (the run's done condition is checked only then)
    std::vector<uint32_t> done_words;
    // the done words that are programs' go / DONE words (the dispatcher's go words, orrery_set_done's): the diagnostics
    // 3 / 4 and 8 and the CB check's running state (diag_done_word) look at these only; a word the host polls
    // (orrery_system_wait: e.g. a fabric router's status, 0xA2B2C2D2 when its handshake is done) is a done word but not
    // one of these (its writes are no core's go or DONE: counted as a go, it would end a 32-chip run's program with
    // the router's transfers still on their way)
    std::vector<uint32_t> go_words;
    void add_go_word(uint32_t a) {
        if (std::find(go_words.begin(), go_words.end(), a) == go_words.end()) go_words.push_back(a);
    }
    uint64_t done_writes = 0;
    // Structured events for a timeline (off unless trace is set; orrery_trace): each core's waits with what woke it, each
    // Tensix unit's busy intervals (consecutive instructions of one opcode merged), each NoC transaction.
    struct TraceEv {
        uint64_t t0, t1;
        uint32_t tile;
        uint8_t kind;   // 1 a core's wait, 2 a Tensix unit busy (instructions back to back merged), 3 a NoC transaction
        uint8_t track;  // 1: the core (0 BRISC, 1-3 TRISC0-2, 4 NCRISC); 2: the unit (TtUnit); 3: the NoC
        uint16_t n;     // 2: instructions merged
        uint32_t a;     // 1: the wait site's pc; 2: the opcode; 3: the length
        uint32_t b;     // 1: the waker (H().cause when it woke); 3: the far coordinate | kind << 24
    };
    bool trace = false;
    // trace_kinds: which kinds the trace keeps (bit k: kind k, 2 the waits, 4 the Tensix units, 8 the NoC; 0xFF all).
    // A study knob, read by orrery_trace from ORRERY_TRACE_KINDS: a long run's waits alone (2) without every Tensix
    // unit's busy intervals (84 enqueues on 32 chips, two chips traced: 4.0 GB at 2, too much with all). Only what is
    // kept changes (each kind's records are made regardless); trace_tx needs the NoC kind (8) kept
    uint32_t trace_kinds = 0xFF;
    // the trace on and keeping kind k (bit k of trace_kinds). (A call, so that a hot function testing it has the
    // control flow its PGO profile was taken with, `trace` alone)
    [[gnu::always_inline]] bool trace_on(uint32_t k) const { return trace && (trace_kinds & k); }
    std::vector<TraceEv> trace_evs;
    // trace_tx (off by default; with trace): per traced wait, in trace order, the NoC transaction whose effect woke it
    // (its index among the trace's NoC events, kind 3) or ~0 (woken by anything else, or by a transaction not traced:
    // a held read before it goes). Kept apart from trace_evs, whose records the golden hashes; nothing else changes.
    bool trace_tx = false;
    std::vector<uint32_t> wake_tx;
    // trace_tx: per traced wait, in trace order, the L1 word the core was parked on and its values (the count-join
    // check, orrery/countjoin.py): addr the first watched L1 word whose value changed while parked (else the
    // first watched L1 word; ~0: none, an MMIO register only), v_park its value when the core parked, v_wake when it
    // woke, effects the core's side-effecting instructions so far (HartInfo::effects: a loop parks only without one, so
    // a rise between one wake and the next park means the core left the loop and did something). Kept apart from
    // trace_evs (the golden hashes those) and filled out of line (wake_word_note); nothing else changes.
    struct WakeWord {
        uint32_t addr, v_park, v_wake, pad;
        uint64_t effects;
    };
    std::vector<WakeWord> wake_word;
    void wake_word_note(uint32_t i);
    // trace_tx: per traced NoC event (in trace order), what issued it (H().cause then: 1 << 28 | hart for a core's command)
    std::vector<uint32_t> tx_cause;
    // With trace or log_noc: each read's data on its way back (read_response: the request network's reads and the DRAM
    // server's), the far end ready at t_ready, the last byte at the reader at t_done (the read's trace / log entry ends
    // at the request's issue then). Kept apart from trace_evs and noc_log, whose records the golden hashes.
    struct ReadResp {
        uint64_t t_ready, t_done;
        uint32_t tile, far, len;
        uint8_t noc;
        uint16_t txn;
    };
    std::vector<ReadResp> read_resps;
    // what is running now, for the waker of a wait: 1 << 28 | hart, 2 << 28 | thread (tile * 3 + th), 3 << 28 | the
    // NoC effect's issuing tile | effect kind << 16, 4 << 28 | tile (a stalled-core recheck), 5 << 28 (the host)
    uint64_t noc_trace_n_ = 0;     // NoC events traced so far (the next one's index)
    std::vector<int64_t> trace_unit_last_;  // per (tile, unit): the index of its last busy interval, or -1
    bool count_pcs = false;
    std::vector<std::unordered_map<uint32_t, uint64_t>> pc_counts;      // per hart (tile * 5 + rv)
    std::vector<std::unordered_map<uint32_t, uint64_t>> pc_cycles;      // per hart: the cycles each pc's steps took
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> wait_loops;  // per hart: [target, branch] pc ranges
    // per hart: every pc of the parked loops' last iteration (a loop can leave [target, branch], e.g. jump back to
    // an earlier poll), from a ring of the most recent pcs
    std::vector<std::vector<uint32_t>> wait_pcs;
    std::vector<std::array<uint32_t, 256>> recent_pcs;
    std::vector<uint32_t> recent_n;
    // per hart: the pcs that read the wall clock (a loop through one runs as often as its time allows: timing, not
    // control)
    std::vector<std::vector<uint32_t>> clock_pcs;
    // per hart: cycles spent waiting, by where (a parked loop's branch pc, or a stalled instruction's pc)
    std::vector<std::unordered_map<uint32_t, uint64_t>> wait_cycles;

    // Payload: data a NoC transfer carries into or out of these L1 ranges is not stored (timing only).
    void add_payload_range(uint32_t tile, uint32_t lo, uint32_t hi);
    void diag_cb_refresh(uint32_t tile) { diag_cb_region(tile); }  // (the CB check's region after ranges were added)
    // a single program's run (orrery_set_done before its go): its cores run from now to their DONE, for the CB check
    // (its go word is written before orrery_run lists the done words, so the go's write does not mark them)
    void diag_set_running(uint32_t tile) { diag_running_[tile] = 1; }
    // L1 ranges no core writes while a program runs (kernel config, runtime args): reading them needs no ordering.
    void add_readonly_range(uint32_t lo, uint32_t hi);

    // ---- many chips (eth.cpp, system.cpp)
    // What an Ethernet tile sends its peer: data into the peer's L1, or a write of one of its registers.
    struct EthMsg {
        uint64_t t;        // when it lands at the peer
        uint64_t seq;      // the sending tile's order
        uint64_t sent = 0; // when the transmit command was taken (diagnostics: ORRERY_ETH_LOG)
        uint32_t tile;     // the sending Ethernet tile (its channel: tile - chip.n_tensix)
        uint8_t reg;       // 1: a register write
        uint32_t addr, value;
        std::vector<uint8_t> data;
    };
    std::vector<EthMsg> eth_out;  // sent and not yet delivered (the system takes them at each window's end)
    uint64_t eth_seq = 0;
    // Lands a message from another chip at the Ethernet tile `tile` at m.t (not earlier than the window's end).
    void eth_inject(uint32_t tile, const EthMsg& m, uint32_t from = 0);  // from: the sending chip (its index)
    // No shared access past this time (a system's window: what another chip sends cannot land before it).
    uint64_t window_end = ~0ull;
    bool eth_txq_busy(uint32_t tile, uint32_t q);
    void eth_tx(Tile& t, uint32_t q, uint32_t cmd);
    void stop_hart(uint32_t tile, uint32_t rv);  // a core put in reset: it stops where it is
    uint64_t t_cur_time_eth() const;  // the time of the access or effect being applied
    // Called at each write to one of done_words (the tile, the word, the write's time): a dispatcher's hook.
    std::function<void(uint32_t, uint32_t, uint64_t)> on_done_write;
    // Called before a NoC write that an Ethernet tile issued (the fabric's data from another chip) lands in this chip's
    // DRAM or L1: the destination (coordinate, address, bytes, the data or nullptr for zeros). A dispatcher's hook (Run::remote_write: the queued
    // programs' snapshot records there are written first). Empty: nothing.
    std::function<void(uint32_t, uint64_t, uint32_t, const uint8_t*)> on_remote_write;
    // Called with a host write blob just before it is applied (diagnostics: capi's ORRERY_SNAP_CMP compares a go's
    // snapshot records with the memory they are written over). Empty: nothing.
    std::function<void(const uint8_t*, size_t)> on_host_blob;
    // The host's writes at time t (host.cpp): a blob of payload ranges to set ((tile, lo, hi), replacing the tile's)
    // then writes ((tile, address, bytes); tile 0x80000000 | c: DRAM channel c), applied in order as one event.
    void host_at(uint64_t t, std::vector<uint8_t> blob);  // (blob: host.cpp; images by id: host_image_add)
    void host_blob_apply(const uint8_t* p, size_t n);  // a host write blob applied now (at the current time)
    // Bytes in the engine's containers (memory studies): out[0..9] = effects (slots, their data's capacity), the
    // event queue (events, slot vectors' capacity), harts' logs, MMIO write records, watched words, payload ranges,
    // request flits, held reads.
    void mem_stats(uint64_t* out) const;
    // DRAM channel usage (a study, values unchanged; off unless chan_stats_on with bin > 0): per channel and time bin
    // (the serve's start / bin), per kind (0 a NoC read, 1 a NoC write, 2 a DRISC's DMA read): the channel's busy
    // cycles, the cycles the serve waited for the channel (its start - when it asked), the serves. chan_stats(ch) gives
    // them as [bin][kind][3] (bins from 0, the last one used).
    void chan_stats_on(uint32_t bin) { chan_bin_ = bin; chan_hist_.clear(); }
    const std::vector<uint64_t>& chan_stats(uint32_t ch) const;
    // the earliest pending event's time (~0: none; as in key order, a core's or thread's stale event counts: ghosts_)
    uint64_t next_event() { return std::min<uint64_t>(q_.min_time(), ghosts_.empty() ? ~uint64_t(0) : ghosts_.top()); }  // (ghosts: tb_)
    // The engine's clock to t (no event is earlier): a host action between a system's runs happens then.
    void advance_to(uint64_t t) {
        if (t > H().now) H().now = t;
        cnow_set(H().now);
    }

    // Tile batches off from now on (every pending event moved into q_ as key order holds them): before a host-side
    // hook may write other tiles at once during a step (a dispatcher without dispatch_late_defer). One way.
    void tile_batch_off();
    bool tile_batch() const { return tb_; }
    // the result depends on where the runs end (a system's windows), so System::run_async keeps the windows: set by
    // tile_batch_off (a hook writes other tiles inside a step: how far the tiles had run ahead counts, which a run's
    // end bounds) and by rv_lsu without rv_load_commit (a load tried again after a yield counts its miss again)
    bool order_broken = false;
    // Starts a core of a tile now (as the firmware's soft reset release would) at its reset pc.
    void wake_hart(uint32_t tile, uint32_t rv, uint64_t t);
    // Runs until nothing is left to do, `until` (cycles) passes, or stop() returns true after an event (it is asked
    // after the first event and after each event that wrote a done word: done_writes moved), or (after stop() was
    // asked, if it was) the event that brings stats.events to max_events. Returns the time reached.
    uint64_t run(uint64_t until, const std::function<bool()>& stop = nullptr, uint64_t max_events = ~0ull);
    uint64_t run_q(uint64_t until, const std::function<bool()>& stop, uint64_t max_events);   // (!tb_)
    uint64_t run_tb(uint64_t until, const std::function<bool()>& stop, uint64_t max_events);  // (tb_)
    bool stopped_ = false;  // (run_tb / run_q ended because stop() said so)
    // ORRERY_SPLIT_RUN=N (a check of the order rule, not a setting: every value must stay the same): each run to `until`
    // goes in pieces of N cycles from its next event on, as the windows of a system and the fill rule cut the chips'
    // runs (stop() asked as one run asks it; not with an event count, not in tile groups' runs)
    uint64_t split_run_ = 0;
    uint64_t now() const { return H().now; }

    // Per-core and per-thread accounting
    struct HartInfo {
        uint64_t t = 0;
        enum State : uint8_t { Off, Ready, Parked, Stalled } state = Off;
        // 0 a TRISC's push into its thread's FIFO, 1 MOP_SYNC, 2 TENSIX_SYNC, 3 a mailbox (or the PC buffer's PC),
        // 4 BRISC's push past the MOP expander; held on thread stall_list (3: the mailbox list)
        uint8_t stall_kind = 0, stall_list = 3;
        bool park_pending = false;  // the park decision waits for its turn (an ordered step)
        bool cfg = false;  // pipe / ic / bp hold the timing's parameters (set at the core's first run: the timing is fixed)
        uint8_t evalid = 0;  // (bit k: edge k valid; see ekey)
        // wait detection: a few recent backward edges, each with the registers and the load-log position at its
        // last visit; a visit with the same registers and no side effect since closes a wait loop. Their keys (branch,
        // target) and valid bits apart, in a line of their own and in evalid: the search at every backward branch and
        // the reset at every wake read and write those only (the edges are ~170 B each)
        struct Edge {
            uint32_t snap[32] = {};
            uint32_t log_start = 0;
            uint64_t effects = 0, t0 = 0;
        };
        uint32_t edge_next = 0;
        // shared loads: address, value (an L1 load: the word then), the tile's register write sequence (an MMIO load)
        struct LogEnt {
            uint32_t addr, value, seq;
            uint32_t t;  // (the load's start, low 32 bits: poll_phase)
        };
        std::vector<LogEnt> log;
        uint64_t effects = 0;                            // side-effecting instructions so far
        // the parked loop
        uint32_t loop_branch = 0, loop_target = 0;
        uint32_t loop_load = 0;  // (poll_phase: the first load's offset in the parked loop's iteration)
        uint32_t credit = 0;     // (poll_phase: cycles the instructions before that load are free after a wake)
        uint64_t loop_t0 = 0;
        std::vector<std::pair<uint32_t, uint32_t>> loads;
        std::vector<uint32_t> load_seq;  // (the log's seq of each)
        std::vector<std::pair<uint32_t, uint32_t>> watched;  // (word, its value when parked; 0 for MMIO)
        // (its pending event's time, ~0: none, is in Sim::pend_ (hq): must_wait_local reads a tile's in one place)
        uint64_t park_since = 0, parked_cycles = 0;
        uint32_t wait_pc = 0;    // where it waits: the parked loop's branch, or the stalled instruction
        struct alignas(64) EdgeKeys {
            uint32_t branch[4] = {}, target[4] = {};
        } ekey;
        void edges_reset() { evalid = 0; }
        RvPipe pipe;             // the pipeline timing's state (Timing::rv_lsu)
        RvIcache ic;             // the instruction cache's state (Timing::rv_icache)
        RvBpred bp;              // the branch predictor's state (Timing::rv_bp)
        Edge edges[4];     // (last: read at backward branches only; the fields above at every run)
    };
    const HartInfo& hart_info(uint32_t tile, uint32_t rv) const { return harts_[tile * 5 + rv]; }
    void hart_config(uint32_t i, const Tile& tile, HartInfo& hi) const;  // (run_hart: the parameters, once)
    mutable std::vector<RvL1Port> l1port_;  // (Timing::rv_l1_port: a tile's shared L1 port, by tile)
    uint32_t cpi_pipe_[size_t(Cls::Count)] = {};  // tm.cpi with the pipeline timing's own classes at 1 (Timing::rv_lsu)

    // Debug view of a tile's Tensix: per thread FIFO depth, front instruction, blocked; Src valid / pending / banks
    struct TtView {
        uint32_t fifo[3], front[3], blocked[3];
        uint64_t thread_t[3], unit_free[U_COUNT];
        uint32_t src_valid[2], pending_valid[2], unpack_bank[2], matrix_bank[2];
        uint8_t sem[8], sem_max[8];
    };
    TtView tensix_view(uint32_t tile) const;

    // Hooks the tile calls (see Tile::sim)
    Acc order(Hart& h, uint32_t addr, bool write);  // Yield if h is ahead of the earliest pending agent
    // A push of `word` into thread th's FIFO (TTI or the instruction window): order's answer, but a TRISC's push that
    // fits now goes at once (see order_push)
    Acc order_push(Hart& h, uint32_t th, uint32_t word, bool bypass);
    // A TRISC's push of one plain instruction (Tile::tti): 0 when it fit and went at once (order_push's lookahead):
    // all of it done here (order_push, Tile::tti, TensixFront::push, tensix_pushed), the same state after; 2 when it
    // does not fit at the core's time (order_push's next step, order, is left to do: f.now set as order_push sets
    // it); 1: nothing done, the general path.
    int tti_fast(Hart& h, uint32_t th, uint32_t word);
    // A location changed (L1, or MMIO registers of the tile): wake the cores whose wait loops read [addr, addr + n).
    void l1_written(uint32_t tile, uint32_t addr, uint32_t n);
    // (speed only, Bus::loaded) run_hart's steps after a stepped load past local memory (Load, LoadMmio) once its cost
    // and pipeline are done: mmio_use, its entry in the load log (and the log's restart past 512), mmio_loaded
    void hart_loaded(Hart& h);
    bool load_cont_ = true;  // (ORRERY_LOAD_CONT=0: such a load is the stepped one)
    void mmio_written(uint32_t tile, uint32_t addr);  // a write of one MMIO register: wakes what may read it
    void host_written(uint32_t tile, uint32_t addr, uint32_t n);  // the host wrote L1 now (between runs)
    void mmio_changed(uint32_t tile) { tile_change(tile, ~0ull); }
    void noc_issue(Tile& t, uint32_t noc, uint32_t cmd_buf, const NocTxn& x);
    void noc_issue_(Tile& t, uint32_t noc, uint32_t cmd_buf, const NocTxn& x);
    // a unicast write's serialization at a tile's NIU (eth_noc_bytes_per_cycle at an Ethernet tile's); niu_ser_dst: at
    // its destination, no shorter than ser, the source's (the tests here, not in noc_issue_: its profile stays)
    uint64_t niu_ser(const Tile& t, uint32_t len) const {
        const uint32_t bpc = t.kind == 'E' && tm.eth_noc_bytes_per_cycle ? tm.eth_noc_bytes_per_cycle : tm.noc_bytes_per_cycle;
        return (len + bpc - 1) / bpc;
    }
    uint64_t niu_ser_dst(uint32_t far_coord, uint32_t len, uint64_t ser) const {
        return tm.eth_noc_bytes_per_cycle ? std::max(ser, niu_ser(*chip.tile_at(far_coord), len)) : ser;
    }
    bool cmd_buf_busy(uint32_t tile, uint32_t noc, uint32_t cmd_buf) const;
    void tensix_pushed(uint32_t tile, uint32_t thread);
    bool tensix_thread_idle(uint32_t tile, uint32_t thread);
    bool payload(uint32_t tile, uint64_t addr, uint32_t n) const;
    // A DRAM tile's DMA engine took a read (its stream s, src in the tile's DRAM channel, dst in its L1, len bytes):
    // when the bytes land (Tile::dma_wr32 counted it in flight; the landing counts it down)
    void dma_read(Tile& t, uint32_t s, uint64_t src, uint32_t dst, uint32_t len);
    void dma_piece(uint32_t e, bool turn);
    // the diagnostics at a write of a go word d on a tile (its DONE or its next go): Chip::note_diag 3 / 4
    void diag_done_word(uint32_t tile, uint32_t d);

private:
    enum EvKind : uint32_t { EV_HART, EV_THREAD, EV_EFFECT, EV_TILE };
    struct Effect {
        enum Kind : uint8_t { NocData, NocCounter, Valid, CmdFree, DramServe, ReqTick, CapRelease, EthLand, EthTxDone, HostWrite, Nop, DmaDone, DmaPiece, WqRelease } kind;
        uint32_t tile = 0;
        // NocData: deliver x's data / atomic at its far end; NocCounter: bump a counter of noc `a`
        NocTxn x{};
        uint32_t a = 0, b = 0, c = 0;
        bool zeros = false;  // NocData: a write whose source bytes were all 0 (carried as that, not as bytes)
        std::shared_ptr<const std::vector<uint8_t>> pay;  // NocData: a write's bytes (one copy for a multicast's
                                                          // destinations; freed with the last of them)
        uint32_t dom = 0;  // the domain its event is in (domain_of)
        uint64_t key = ~0ull;  // its key's index if set before it is scheduled (an Ethernet landing: the sender's
                               // chip and order, the same whatever the windows); ~0: the scheduling scope's count
        std::vector<uint8_t> data;  // HostWrite, EthLand
        uint32_t tx = ~0u;  // trace_tx: the traced NoC transaction it belongs to (H().cur_tx when made)
        uint64_t t2 = 0;    // DmaPiece: the latest channel completion of the read's pieces so far
        uint64_t t3 = 0;    // DmaPiece: the engine's start on the read (its pieces leave at t3 + offset / rate)
    };
    struct Thread {
        uint64_t t = 0;
        bool blocked = false;  // (its pending event's time: Sim::tq)
        // (while blocked: the instruction it stalled on, its FIFO's front until it issues, kept for wake_ok: its word,
        // and its decode's run flag and first two fields, as tt_decoded gives them)
        uint8_t bk_run = 0;
        uint32_t bk_inst = 0, bk_f0 = 0, bk_f1 = 0;
        uint64_t last_done = 0;  // completion of the latest instruction this thread issued
    };
    struct DestPlan;
    struct TtState {
        uint64_t unit_free[U_COUNT] = {};
        uint64_t unit_done[U_COUNT] = {};  // (tt_done_*: when the unit's last instruction is done, for STALLWAIT)
        uint64_t lreg_ready[16] = {};      // (tt_sfpu_mad_latency: when each LREG's multiply-add result is ready)
        // (tt_dest_raw: the math thread's Dest counter and carriage return, and when an FPU instruction last started
        // writing each block of 8 Dest rows)
        uint32_t dst_rwc = 0, dst_rwc_cr = 0;
        uint64_t dst_last[128] = {};
        // (tt_dest_raw: dest_batch's plan of the last periodic MVMUL run, a cache: a copy of the state starts without)
        struct PlanBox {
            std::unique_ptr<DestPlan> p;
            PlanBox() = default;
            PlanBox(const PlanBox&) {}
            PlanBox& operator=(const PlanBox&) {
                p.reset();
                return *this;
            }
        } dplan;
        uint32_t src_valid[2] = {}, unpack_bank[2] = {}, matrix_bank[2] = {};
        uint32_t pack_frac = 0;  // (tt_pack_out_bytes_per_cycle: the packer's hundredths of a cycle carried over)
        uint32_t pending_valid[2] = {};  // valid bits that will be set / cleared by in-flight instructions
        uint32_t clearing[2] = {};       // valid bits the Matrix Unit has given back, cleared at its completion: the
                                         // Matrix Unit's later instructions see them as not valid already
        uint8_t sem_max[8];
        uint8_t mutex[8] = {};
        uint8_t unit_owner[U_COUNT] = {};  // 1 + the thread that last issued on the unit (0: none yet)
        std::vector<uint32_t> thread_cfg[kTtThreads];
        Thread th[kTtThreads];
        // harts the hardware holds (Acc::Stall): [k] TRISC k on its thread (FIFO room, MOP / thread idle), [3] the rest
        std::vector<uint32_t> stalled[4];
        TtState();
    };
    struct NocPort {
        uint64_t out_free = 0, in_free = 0;
        uint64_t rd_free = 0;  // (noc_read_bypass: the read requests' own way out)
        uint64_t mc_link = 0;  // (noc_mc_linked: the last multicast's rectangle + 1 if it was linked, else 0)
        uint64_t l1_free = 0;  // (noc_port_l1_bytes: when the port's L1 side is free)
        uint64_t at_free = 0;  // (noc_atomic_serial: when the NIU's atomic unit is free)
        uint64_t resp_end = 0;  // (noc_xnoc_pct: when the last read response landing through this port ends)
        uint64_t cmd_busy[4] = {};
        uint64_t ws_free = 0;  // (noc_write_sent: the last write's sent counters)
        // (noc_write_sent_hold: the network's newest word on this port's writes, 1 held; its writes' numbers: the
        // last issued on the network and the newest word's)
        uint8_t ws_held = 0;
        uint32_t ws_seq = 0, ws_seen = 0;
        // (noc_in_vc: the read responses' intake queue apart from the writes' in_free; each class's busy period's
        // start and work)
        uint64_t in_free_r = 0, in_bs_r = 0, in_w_r = 0, in_bs_w = 0, in_w_w = 0;
    };
    uint64_t in_share_(NocPort& p, uint64_t s, uint64_t ser, bool resp);
    // (noc_in_vc: a landing's queue, its share of the intake, and the response class's free time; calls of their own:
    // read_response / noc_issue_ keep their PGO control flow)
    [[gnu::always_inline]] uint64_t in_free_of(const NocPort& p, bool resp) const {
        return tm.noc_in_vc && resp ? p.in_free_r : p.in_free;
    }
    [[gnu::always_inline]] uint64_t in_share(NocPort& p, uint64_t s, uint64_t ser, bool resp) {
        return tm.noc_in_vc ? in_share_(p, s, ser, resp) : 0;
    }
    [[gnu::always_inline]] void in_resp_done(NocPort& p, uint64_t done) {
        (tm.noc_in_vc ? p.in_free_r : p.in_free) = done;
    }
    // noc_write_sent: when a unicast write's sent counters land (off: `sent`, the data's start + ser)
    [[gnu::always_inline]] bool write_sent_early(uint32_t len) const {
        return tm.noc_write_sent && (!tm.noc_write_sent_max || len <= tm.noc_write_sent_max);
    }
    // (noc_write_sent_hold: a write on the network counts at the issue only while its port's newest word is not held)
    [[gnu::always_inline]] bool write_sent_early(const NocPort& out, uint32_t len) const {
        return write_sent_early(len) && !(tm.noc_write_sent_hold && out.ws_held);
    }
    [[gnu::always_inline]] uint64_t write_sent_at(NocPort& out, uint64_t sent, uint64_t ser, uint32_t len) {
        if (!write_sent_early(len)) [[likely]]
            return sent;
        out.ws_free = std::max(H().cur_time + tm.noc_write_sent, out.ws_free) + ser;
        return out.ws_free;
    }
    uint64_t l1_book(NocPort& p, uint64_t from, uint64_t n, uint32_t len = 0, bool in = false);  // (a port's L1 side
    // from `from` on for n cycles, and with noc_l1_shared 3 an incoming transfer's len bytes on its core's write side)
    uint64_t l1_cal(size_t tile, uint64_t from, uint64_t bytes, uint64_t rate);  // (bytes into a core's L1 calendar)

    // The event queue, in key order (the order rule): an event's key is (t, k), k = class << 60
    // | index (class 0 an effect, by the scope that scheduled it and its count; 1 a tile's recheck; 2 a core,
    // tile * 5 + core; 3 a Tensix thread, tile * 3 + thread). A ring of one slot a cycle for the next kSlots cycles, a
    // heap for later events, and one for events pushed earlier than the ring's start. In a slot (one time) the effects
    // (classes 0 and 1) are a list sorted by k from its head; a core's or a thread's events are a count per agent
    // with a bit per agent that has any (an agent's events at one time have one key: the extra ones are stale), so a
    // push is O(1) and the earliest is the first bit. The earliest key is cached (the horizon every agent asks for at
    // each step) until a pop.
    struct EvQueue {
        // (the hot operations always inline: one call site each made them calls once the batches added a second, +3 %
        // on moe_experts_256 without the batches)
        // (speed only: 256 slots; on moe_experts_256 the hart events 99.9 % and the thread events 100 % within 127
        // cycles, the effects 94 % within 255; the rest go to `later`. 4096 slots made the ring's words a cache miss at
        // most pushes and cost CPU time. ORRERY_QSLOTS=<power of two> at build)
#ifndef ORRERY_QSLOTS
#define ORRERY_QSLOTS 256
#endif
        static constexpr uint32_t kSlots = ORRERY_QSLOTS;
        struct Ent {
            uint64_t k;
            uint32_t ki;
        };
        struct Far {
            uint64_t t, k;
            uint32_t ki;
            bool operator>(const Far& o) const { return t != o.t ? t > o.t : k > o.k; }
        };
        uint64_t base = 0;  // the time of the ring's first slot
        uint32_t nh = 0, nt = 0, wh = 0, wt = 0;  // cores, threads, and the 64-bit words of their bits per slot
        std::vector<std::vector<Ent>> eff = std::vector<std::vector<Ent>>(kSlots);
        std::vector<uint32_t> head = std::vector<uint32_t>(kSlots, 0);
        std::vector<uint32_t> agents = std::vector<uint32_t>(kSlots, 0);  // agent events in the slot
        std::vector<uint64_t> hbits, tbits;  // [slot * wh + w], [slot * wt + w]
        std::vector<uint64_t> hsum, tsum;    // [slot]: which of its words are not 0 (wh, wt <= 64)
        // (an agent's events at one time have one key and are one: a second one there is not kept. Whichever of them
        // comes runs the agent if it is still queued then, as the first would; the rest were stale)
        std::vector<uint64_t> bits = std::vector<uint64_t>(kSlots / 64, 0);  // slots with any event
        std::priority_queue<Far, std::vector<Far>, std::greater<Far>> later, late;
        size_t n = 0, in_ring = 0;
        uint64_t min_t = ~0ull, min_k = ~0ull;  // the earliest event's key (~0ull: none), while min_ok
        bool min_ok = true;
        void init(uint32_t harts, uint32_t threads) {
            nh = harts, nt = threads, wh = (harts + 63) / 64, wt = (threads + 63) / 64;
            ORRERY_CHECK(wh <= 64 && wt <= 64, "event queue: %u cores, %u threads", harts, threads);
            hbits.assign(size_t(kSlots) * wh, 0), tbits.assign(size_t(kSlots) * wt, 0);
            hsum.assign(kSlots, 0), tsum.assign(kSlots, 0);
        }
        bool empty() const { return n == 0; }
        // false: an agent's event already there (not kept)
        [[gnu::always_inline]] bool put(uint32_t s, uint64_t k, uint32_t ki) {
            const uint64_t c = k >> 60;
            if (c >= 2) {
                const uint32_t i = uint32_t(k & ((1ull << 60) - 1));
                uint64_t& w = c == 2 ? hbits[size_t(s) * wh + i / 64] : tbits[size_t(s) * wt + i / 64];
                const uint64_t bit = 1ull << (i & 63);
                if (w & bit) return false;
                w |= bit;
                (c == 2 ? hsum : tsum)[s] |= 1ull << (i / 64);
                agents[s]++;
            } else {
                auto& v = eff[s];
                if (v.size() == head[s] || v.back().k <= k) {
                    v.push_back({k, ki});
                } else {
                    auto it = std::upper_bound(v.begin() + head[s], v.end(), k,
                                               [](uint64_t a, const Ent& e) { return a < e.k; });
                    v.insert(it, {k, ki});
                }
            }
            bits[s >> 6] |= 1ull << (s & 63);
            in_ring++;
            return true;
        }
        // the slot's earliest key and kind << 30 | id (the slot has an event)
        [[gnu::always_inline]] void slot_min(uint32_t s, uint64_t* k, uint32_t* ki) const {
            if (head[s] < eff[s].size()) {
                *k = eff[s][head[s]].k, *ki = eff[s][head[s]].ki;
                return;
            }
            if (const uint64_t m = hsum[s]) {
                const uint32_t w = uint32_t(__builtin_ctzll(m));
                const uint32_t i = w * 64 + uint32_t(__builtin_ctzll(hbits[size_t(s) * wh + w]));
                *k = (2ull << 60) | i, *ki = (0u << 30) | i;  // (EV_HART)
                return;
            }
            if (const uint64_t m = tsum[s]) {
                const uint32_t w = uint32_t(__builtin_ctzll(m));
                const uint32_t i = w * 64 + uint32_t(__builtin_ctzll(tbits[size_t(s) * wt + w]));
                *k = (3ull << 60) | i, *ki = (1u << 30) | i;  // (EV_THREAD)
                return;
            }
            ORRERY_CHECK(false, "event queue: an empty slot marked");
        }
        [[gnu::always_inline]] void push(uint64_t t, uint64_t k, uint32_t ki) {
            if (t >= base && t < base + kSlots) {
                if (!put(uint32_t(t & (kSlots - 1)), k, ki)) return;
            } else if (t < base) {
                late.push({t, k, ki});
            } else {
                later.push({t, k, ki});
            }
            n++;
            if (min_ok && (t < min_t || (t == min_t && k < min_k))) min_t = t, min_k = k;
        }
        bool slot_busy(uint32_t s) const { return head[s] < eff[s].size() || agents[s]; }
        // the slot of the earliest event in the ring (moving the ring to it), or -1
        [[gnu::always_inline]] int first() {
            // (the ring starts at its earliest event once found: that slot, while it lasts)
            const uint32_t sb = uint32_t(base & (kSlots - 1));
            if (in_ring && slot_busy(sb)) return int(sb);
            if (!in_ring) {
                if (later.empty()) return -1;
                advance(later.top().t);
            }
            uint32_t s0 = uint32_t(base & (kSlots - 1));
            for (uint32_t k = 0; k <= kSlots / 64; k++) {
                uint32_t w = ((s0 >> 6) + k) % (kSlots / 64);
                uint64_t m = bits[w];
                if (k == 0) m &= ~0ull << (s0 & 63);
                if (k == kSlots / 64) m &= (s0 & 63) ? ~(~0ull << (s0 & 63)) : 0;
                if (m) {
                    uint32_t s = w * 64 + uint32_t(__builtin_ctzll(m));
                    advance(base + ((s - s0) & (kSlots - 1)));
                    return int(s);
                }
            }
            return -1;
        }
        // moves the ring's start to t (no ring event is earlier), taking the later events that now fit
        void advance(uint64_t t) {
            if (t <= base) return;
            base = t;
            while (!later.empty() && later.top().t < base + kSlots) {
                const Far& e = later.top();
                if (!put(uint32_t(e.t & (kSlots - 1)), e.k, e.ki)) n--;  // (one already in the ring)
                later.pop();
            }
        }
        // the earliest event's key ((~0ull, ~0ull) if none)
        [[gnu::always_inline]] void min_key(uint64_t* t, uint64_t* k) {
            if (!min_ok) {
                if (n == 0) {
                    min_t = min_k = ~0ull;
                } else if (!late.empty()) {
                    min_t = late.top().t, min_k = late.top().k;
                } else {
                    const int s = first();
                    uint32_t ki;
                    min_t = base;
                    slot_min(uint32_t(s), &min_k, &ki);
                }
                min_ok = true;
            }
            *t = min_t, *k = min_k;
        }
        uint64_t min_time() {  // the earliest event's time (~0ull: none)
            uint64_t t, k;
            min_key(&t, &k);
            return t;
        }
        // takes the earliest event if there is one no later than `until`: its time, key and kind << 30 | id
        [[gnu::always_inline]] bool pop_next(uint64_t until, uint64_t* t, uint64_t* k, uint32_t* ki) {
            if (n == 0) return false;
            if (!late.empty()) {
                const Far& f = late.top();
                if (f.t > until) return false;
                *t = f.t, *k = f.k, *ki = f.ki;
                late.pop();
                n--;
                min_ok = false;
                return true;
            }
            const int s = first();  // (base is its time now)
            if (base > until) return false;
            *t = base;
            slot_min(uint32_t(s), k, ki);
            n--;
            in_ring--;
            const uint64_t c = *k >> 60;
            if (c >= 2) {
                const uint32_t i = uint32_t(*k & ((1ull << 60) - 1));
                if (c == 2) {
                    uint64_t& w = hbits[size_t(s) * wh + i / 64];
                    if (!(w &= ~(1ull << (i & 63)))) hsum[s] &= ~(1ull << (i / 64));
                } else {
                    uint64_t& w = tbits[size_t(s) * wt + i / 64];
                    if (!(w &= ~(1ull << (i & 63)))) tsum[s] &= ~(1ull << (i / 64));
                }
                agents[s]--;
            } else if (++head[s] == eff[s].size()) {
                // (a slot keeps its vector's room for the next time it comes round; room four times what this round
                // took is given back: a burst once at this slot would otherwise keep its room for the whole run, and
                // the ring's rooms grew with the run, to hundreds of MB over 32 chips)
                std::vector<Ent>& v = eff[s];
                if (v.capacity() > 64 && v.capacity() > 4 * v.size()) {
                    std::vector<Ent> fresh;
                    fresh.reserve(2 * v.size());
                    v.swap(fresh);
                } else {
                    v.clear();
                }
                head[s] = 0;
            }
            if (!slot_busy(uint32_t(s))) {
                bits[s >> 6] &= ~(1ull << (s & 63));
                min_ok = false;
            } else {
                uint32_t ki2;
                min_t = base;  // (late is empty: the same slot is next)
                slot_min(uint32_t(s), &min_k, &ki2);
                min_ok = true;
            }
            return true;
        }
    };
    EvQueue q_;
    // Tile batches (speed only; the order rule as it is): a tile's pending events are
    // kept with the tile (its cores' hq_, its threads' queued_at, its own effects in teq_), and q_ holds, for each tile
    // with pending events, one entry with the key of its earliest event (live_t_ / live_k_: an older entry of the tile
    // with another key is stale and skipped), besides the effects of the global domains G0 and G1. When a tile's entry
    // comes up, run() runs that tile's events in their key order while each is the earliest of all, or may go ahead
    // of the earlier events elsewhere as a tile-local step may (lookahead: within look_ of them, none of G0 at or
    // before it, not past the run's barrier: what must_wait_local asks of a tile-local step, a core's park decision
    // too); an effect on DRAM's contents or a done word goes only as the earliest of all. The tile's state stays in the cache over its batch, and the
    // queue's work is one entry a batch, not one an event.
    struct TEnt {
        uint64_t t, k;
        uint32_t id;
        bool operator>(const TEnt& o) const { return t != o.t ? t > o.t : k > o.k; }
    };
    std::vector<std::priority_queue<TEnt, std::vector<TEnt>, std::greater<TEnt>>> teq_;  // per tile: its effects
    // per tile: the time of its earliest effect in teq_ (~0: none), kept by teq_push / teq_pop; tile_min and
    // must_wait_local read this dense array at every event and the heap (a line of its own a tile) only when an
    // effect may come first (speed only)
    std::vector<uint64_t> teq_t_;
    void teq_push(uint32_t dom, const TEnt& e) {
        teq_[dom].push(e);
        teq_t_[dom] = std::min(teq_t_[dom], e.t);
    }
    void teq_pop(uint32_t dom) {
        auto& q = teq_[dom];
        q.pop();
        teq_t_[dom] = q.empty() ? ~0ull : q.top().t;
    }
    std::vector<uint64_t> live_t_, live_k_;  // per tile: its live entry's key in q_ (~0: none)
    // the batches on (ORRERY_TILE_BATCH=0: off); off too when the timing's results depend on the events pending (rv_lsu
    // without rv_load_commit: a load tried again has its miss twice, so the yields count), every event in q_ then
    bool tb_ = true;
    // the tile's earliest pending event (t = ~0: none): its key and kind << 30 | id
    // (always inline: run_tb calls it 2 to 3 times an event, and the profile made clang call it out of line after small
    // changes elsewhere, about +1 % host instructions on 32 chips)
    [[gnu::always_inline]] void tile_min(uint32_t tile, uint64_t* t, uint64_t* k, uint32_t* ki) const;
    void tile_enqueue(uint32_t tile);  // (no batch of it running) its live entry for its earliest event, if any
#if ORRERY_PAR
    // Tile groups (liborrery_par only; ORRERY_TILE_GROUPS=G > 1, with tile batches): the
    // chip's Tensix tiles in G groups, each run by a worker thread (the caller is worker 0). The run goes in windows:
    // T the earliest pending event, W = min(T + look_, the first G0 event, until + 1); in each window every group runs
    // its tiles' events before W in each tile's key order at once (a tile-local step there cannot touch another tile
    // before W: anything from elsewhere lands look_ later), stopping a tile at an event that needs its turn (a NoC
    // command or a store to a done word: the step yields, its hz the window's start; an effect on DRAM or a done
    // word); then the engine takes every event left before W in key order (run_tb). DRAM and Ethernet tiles only in
    // that part. The values: those of the tile batches (the same order rule).
    uint32_t groups_ = 1;
    std::vector<std::vector<uint32_t>> gtiles_;      // per group its Tensix tiles
    std::vector<std::unique_ptr<DecodeMemo>> gmemo_;  // groups 1..: their own decode memos (the chip's is group 0's)
    struct Worker;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::vector<std::thread> wthreads_;
    std::atomic<uint64_t> wgen_{0};
    std::atomic<uint32_t> wleft_{0};
    std::atomic<bool> wquit_{false};
    std::atomic<uint32_t> wsleep_{0};
    uint64_t wT_ = 0, wW_ = 0, win_n_ = 0;
    std::vector<uint64_t> tile_ev_;  // per tile its events in the parallel phases since the last rebalance
    // the pending G0 effects (time, id), with the tile batches: a G0 effect from a NoC read or atomic touches only
    // its issuer's and the far tile's state, so a window stops only those tiles at it (the rest go on to W)
    std::set<std::pair<uint64_t, uint32_t>> g0set_;
    std::vector<uint64_t> g0lim_;  // per tile: the window's earliest G0 event touching it (~0: none)
    std::multiset<uint64_t> dramw_;  // the pending writes into DRAM's contents (G1 effects' times)
    uint64_t wDramW_ = 0;            // the window's earliest of them (a read from DRAM before it may go in the window)
    bool dram_write_eff(uint32_t e) const;
    bool dram_read_eff(uint32_t e) const;
    uint64_t par_windows_ = 0, par_win_cycles_ = 0, par_par_ns_ = 0, par_ser_ns_ = 0, par_par_ev_ = 0, par_ser_ev_ = 0, par_max_ev_ = 0, wmax_ev_ = 0, par_own_ns_ = 0, par_wait_ns_ = 0, par_own_ev_ = 0;
    uint64_t par_ser_kind_[4] = {};
    std::mutex eff_mu_;
    void par_setup();
    void par_worker(uint32_t w);
    void par_phase(uint32_t w);
    uint64_t run_par(uint64_t until, const std::function<bool()>& stop);
    void free_effect(uint32_t e) {
        if (Hot* p = tl_get(); p && p->owner == this) return p->eff_freed.push_back(e);
        free_effects_.push_back(e);
    }
#else
    void free_effect(uint32_t e) { free_effects_.push_back(e); }
#endif
    static Effect::Kind strict_as_dma(Effect::Kind k) { return k == Effect::WqRelease ? Effect::DmaDone : k; }
    // (dram_chan_fair) when channel ch frees for a request: never (~0) while others wait for it outside their turn
    // (dram_dma_fair) whether the DMA's next piece waits in channel ch's queue (out of line: dma_piece's control flow)
    [[gnu::noinline]] bool dma_must_wait(uint32_t ch, uint64_t now) const {
        return dram_free_[ch] > now + chq(ch) || (tm.dram_dma_fair && !chan_wait_[ch].empty());
    }
    [[gnu::always_inline]] uint64_t chan_free(uint32_t ch) const {
        return tm.dram_chan_fair && !chan_turn_ && !chan_wait_[ch].empty() ? ~0ull : dram_free_[ch];
    }
    [[gnu::noinline]] bool dma_defer(uint32_t ch, uint32_t key);  // (dram_dma_fair 2)
    void dram_frfcfs_pick(uint32_t key, uint64_t now);
    // (dram_resp_hold_chan) a response later than unloaded by ex cycles: the channel held for the excess over T (a call
    // of its own, so that req_endpoint keeps the control flow its PGO profile has)
    [[gnu::always_inline]] void resp_hold_chan(uint32_t ch, uint64_t now, uint64_t ex) {
        if (tm.dram_resp_hold_chan && ex > tm.dram_resp_hold_chan)
            dram_free_[ch] = std::max(dram_free_[ch], now + (ex - tm.dram_resp_hold_chan));
    }
    bool effect_strict(uint32_t e) const;  // a tile's effect that touches DRAM's contents or a done word: at its turn
    bool touches_done(uint64_t addr, uint32_t n) const {
        for (uint32_t d : done_words)
            if (addr < uint64_t(d) + 4 && addr + n > d) return true;
        return false;
    }
    // (the times of the events a core or thread had pending when its time moved without that event being taken: a
    // queue holding every event (no tile batches) still holds such a stale one, takes it at its time (doing
    // nothing) and counts it in the engine's time (a run's end, next_event). Kept so that those stay the same)
    std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<uint64_t>> ghosts_;
    void ghost(uint64_t t) {
        if (!tb_ || t == ~0ull) return;
#if ORRERY_PAR
        if (Hot* p = tl_get(); p && p->owner == this) return p->ghosts.push_back(t);
#endif
        ghosts_.push(t);
    }
    // An effect's index in its key: the scope that scheduled it (0 a NoC issue or a global effect, 1 + tile a step
    // of that tile's agents) << 40 | that scope's count so far. Each scope's steps run in their order whatever the
    // engine interleaves between scopes, so the index (and the order of effects at one time) is the same.
    std::vector<uint64_t> ecount_;
    // An agent's ordered step at time t with key k goes only if no pending event's key is smaller and t <= H().barrier
    // (the run's until; a done word's write time for the rest of that event)
    bool must_wait(uint64_t t, uint64_t k) const { return t > H().hz_t || (t == H().hz_t && k > H().hz_k) || t > H().barrier; }
    // Lookahead (the same order, fewer events): each pending event is in a domain, the state it can touch at its
    // time: a tile (its agents and the effects that touch only that tile), G0 (effects that touch two tiles at once:
    // reads from another tile's L1, non-posted atomics; ORRERY_NOP_EVERY's effects) or G1 (the DRAM servers, held
    // reads, writes to DRAM). Anything outside a tile reaches it only through a NoC transaction, look_ cycles or more
    // later (noc_issue + noc_hop). So a tile-local step (every step but a NoC command) at (t, k) only waits for its
    // tile's events with smaller keys, for G0 events at t or earlier, and for any event at t - look_ or earlier; the
    // events elsewhere it passes cannot touch what it reads or writes before t. NoC commands touch the links, the
    // ports and DRAM shared by all: they wait for every smaller key (must_wait). ORRERY_LOOKAHEAD=0: off.
    using KeyHeap = std::priority_queue<std::pair<uint64_t, uint64_t>, std::vector<std::pair<uint64_t, uint64_t>>,
                                        std::greater<std::pair<uint64_t, uint64_t>>>;
    // per domain (tiles, then G0): the keys of its pending effects (a tile's agents' pending events are their
    // queued_at: a stale event does nothing, so it holds nothing back)
    std::vector<KeyHeap> dq_;
    uint32_t dom_g0_ = 0, dom_g1_ = 0;
    // The G0 events again, by the tiles they touch (dq_[dom_g0_] holds them all, for run_par): a NoC read or atomic
    // touches only its two tiles, the reader's (its landing, its counters, the cores woken there) and the far one's
    // (the bytes read, the atomic's word), and makes nothing elsewhere sooner than look_ (run_par's windows stop only
    // those two tiles at it, the same rule); its key is in g0t_ of both tiles. Any other G0 event (a host write, a
    // ORRERY_NOP_EVERY effect, an atomic whose far end is not a tile) may touch any tile: g0w_. A tile-local step of a
    // tile waits only for the G0 events in g0w_ and in its own g0t_ (g0_after), not for those of two other tiles.
    // Not with order_broken (rv_lsu without rv_load_commit: a load tried again after a yield counts its miss
    // again; a dispatcher writing other tiles inside a step): there the values depend on the yields and on how far the
    // tiles ran ahead, so every G0 event holds every tile (dq_[dom_g0_]; with the rule by tile, 8 of 13 checked
    // programs differed). Nor with l1_write_net 2 (g0_global_: its atomics' read-modify-write through the network;
    // its values already depend on how the engine interleaves the tiles: moe_experts_256 differs with
    // ORRERY_TILE_BATCH=0), so that its values stay unchanged.
    std::vector<KeyHeap> g0t_;
    KeyHeap g0w_;
    bool g0_global_ = false;
    // (the two tiles of a NoC read's or atomic's G0 effect, as run_par marks them; false: every tile)
    bool g0_two(uint32_t id, uint32_t* a, uint32_t* b) const;
    void g0_push(uint64_t t, uint64_t k, uint32_t id);
    void g0_pop(uint64_t t, uint64_t k, uint32_t id);
    // no G0 event that touches the tile at t or earlier
    bool g0_after(uint32_t tile, uint64_t t) const {
        if (order_broken || g0_global_) [[unlikely]] {
            const KeyHeap& g = dq_[dom_g0_];
            return g.empty() || g.top().first > t;
        }
        return (g0w_.empty() || g0w_.top().first > t) && (g0t_[tile].empty() || g0t_[tile].top().first > t);
    }
    std::vector<uint64_t> dma_free_;  // per tile: when its DMA engine has moved its last read (DRAM tiles' RISCs)
    // dram_dma_turns: per tile, whether its engine is moving a read (its pieces not all handed to the channel) and
    // the reads issued behind it (their DmaPiece effects, in order: the engine moves one read at a time)
    std::vector<uint8_t> dma_active_;
    std::vector<std::deque<uint32_t>> dma_next_;
    std::vector<uint32_t> chan_last_sp_;  // (dram_dma_turns 1 / 2: per DRAM channel its last NoC read's port time / bytes)
    uint64_t look_ = 0;
    uint32_t unit_dl_[U_COUNT] = {};  // a Tensix unit's tt_done_* (0: none), by TtUnit
    bool lookahead_ = true;
    bool push_ahead_ = true, mopcfg_free_ = true;  // (ORRERY_PUSH_AHEAD=0 / ORRERY_MOPCFG_FREE=0: those two off)
    std::vector<uint64_t> push_ahead_t_;  // per (tile, thread): the latest TRISC push done ahead of its turn
    uint32_t domain_of(uint32_t kind, uint32_t id) const;
    // The running agent's step at t may go without asking must_wait_local: the batch took its event at t (H().now) and
    // nothing changed since (no event pushed: seq; the barrier no lower): the question has the answer the batch gave
    [[gnu::always_inline]] bool agent_admitted(uint64_t t) const {
        return H().admit_seq == H().seq && t == H().now && t <= H().barrier;
    }
    // (the helpers keep the tests out of the hot callers' own control flow: their PGO profile)
    // run_thread's go_t at its start: t when admitted, else none; order's question
    [[gnu::always_inline]] uint64_t admitted_go(uint64_t t) const { return agent_admitted(t) ? t : ~0ull; }
    // (rv_ic_fill: a missed instruction line's fill of hart id at t must wait for the tile's earlier events, as a load)
    static bool ic_fill_gate(void* s, uint32_t id, uint64_t t) {
        return static_cast<Sim*>(s)->must_wait_admitted(t, kClassHart | id, id / 5);
    }
    [[gnu::always_inline]] bool must_wait_admitted(uint64_t t, uint64_t k, uint32_t tile) const {
        return !agent_admitted(t) && must_wait_local(t, k, tile);
    }
    bool must_wait_local(uint64_t t, uint64_t k, uint32_t tile) const {
        if (!must_wait(t, k)) return false;  // (nothing pending is earlier at all)
        if (!look_ || t > H().barrier || (H().hz_t != ~0ull && H().hz_t + look_ <= t)) return true;
        auto before = [&](uint64_t at, uint64_t kk) { return at < t || (at == t && kk < k); };
        // (the slots' keys grow with the slot (the cores' class, then the threads'), so one of them is before (t, k)
        // when the earliest one, the first at the earliest time, is)
        {
            uint64_t bt;
            const uint32_t r = pend_min(tile, &bt);
            if (bt != ~0ull &&
                before(bt, r < 5 ? kClassHart | (tile * 5 + r) : kClassThread | (tile * kTtThreads + (r - 5))))
                return true;
        }
        if (const uint64_t et = teq_t_[tile]; et < t || (et == t && et != ~0ull && teq_[tile].top().k < k)) return true;
#if ORRERY_PAR
        if (H().g0_lim) return t >= H().g0_lim;  // (a tile group's worker: the G0 events that touch this tile, run_par)
#endif
        return !g0_after(tile, t);  // (G0: the events that touch this tile, g0t_, or any tile, g0w_)
    }
    // (cores before Tensix threads at one time: a thread's run that a core's push at t starts comes after that push)
    static constexpr uint64_t kClassTile = 1ull << 60, kClassHart = 2ull << 60, kClassThread = 3ull << 60;
    // ORRERY_NOP_EVERY=k: an effect that does nothing every k cycles from the run's start (on a clone: the program's
    // run), the order rule's test (every value must stay the same)
    uint64_t nop_every_ = 0;
    bool nop_seed_ = false;
    // park_fresh: per tile, each register (word) and register block (4 KB | 1, 64 KB | 2) and the sequence number of
    // its last write; a core's MMIO load logs the sequence then
    struct MmioSeq {  // (flat tables: a register write is a lookup each, std::unordered_map's nodes cost more)
        WordMap word, blk4k, blk64k;
    };
    std::vector<MmioSeq> mmio_seq_;
    // per tile: the registers its cores have loaded (bit hash(word) of 512, hash(4 KB block), hash(64 KB block) of 64);
    // a register write that can touch none of them is not logged: park_fresh asks only about loaded ones, and a write
    // after such a load always finds its bit set (a write before the load, logged or not, is older than the load's
    // sequence either way). In the second line, what the writes touch most kept in place of the tables (the same
    // values: Sim::mmio_seq64 / mmio_seq4k): the tile's write sequence, the last write of the 4 KB block of the Tensix
    // semaphores (0xFFE80000) and of the 64 KB blocks 0xFFB00000 .. 0xFFB70000 (the NoCs' registers, the streams').
    // On a captured 32-chip decode step: 0.37 register writes an event, 64 % of them logged, 31 % of those the NoCs'
    // blocks, 9 % the semaphores (each a lookup into a cold table otherwise: ~4.7 of 230 ns an event)
    struct alignas(64) MmioLoaded {
        uint64_t w[8] = {};
        uint64_t b4 = 0, b64 = 0;
        uint32_t wseq = 0;     // the tile's register write sequence (sequences start at 1; 0: never written)
        uint32_t seq_sem = 0;  // 0xFFE80000's 4 KB block
        uint32_t seq64[8] = {};
    };
    std::vector<MmioLoaded> mmio_ld_;
    static uint32_t mmio_bit(uint32_t v) { return (v * 0x9E3779B1u) >> 26; }
    static uint32_t mmio_wbit(uint32_t word) { return (word * 0x9E3779B1u) >> 23; }  // (of 512)
    static bool mmio_wtest(const MmioLoaded& f, uint32_t word) {
        const uint32_t b = mmio_wbit(word);
        return (f.w[b >> 6] >> (b & 63)) & 1;
    }
    void mmio_loaded(uint32_t tile, uint32_t addr) {
        MmioLoaded& f = mmio_ld_[tile];
        const uint32_t b = mmio_wbit(addr >> 2);
        f.w[b >> 6] |= 1ull << (b & 63);
        f.b4 |= 1ull << mmio_bit(addr >> 12), f.b64 |= 1ull << mmio_bit(addr >> 16);
    }
    // the last write's sequence of a 64 KB / 4 KB register block (blk: the block's address), kept in place or in the table
    uint32_t mmio_seq64(uint32_t tile, uint32_t blk) const {
        if ((blk >> 19) == (0xFFB00000u >> 19)) return mmio_ld_[tile].seq64[(blk >> 16) & 7];
        return uint32_t(mmio_seq_[tile].blk64k.get(blk));
    }
    uint32_t mmio_seq4k(uint32_t tile, uint32_t blk) const {
        if (blk == 0xFFE80000u) return mmio_ld_[tile].seq_sem;
        return uint32_t(mmio_seq_[tile].blk4k.get(blk));
    }
    void mmio_bump(uint32_t tile, uint32_t addr, uint32_t n);
    bool park_fresh(uint32_t i);
    std::vector<HartInfo> harts_;
    // per tile, in one cache line: its cores' (0..4) and its Tensix threads' (5..7) pending event times (~0: none; a
    // stale event, one at another time, does nothing), what tile_min and must_wait_local scan at every event. Apart
    // from HartInfo (7 KB each) and TtState
    struct alignas(64) Pend {
        uint64_t t[8] = {~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull};
    };
    std::vector<Pend> pend_;
    // per tile: the slot of pend_ with the earliest time (the first such slot), kept as slots are set (pend_set), or
    // kPendDirty when the earliest one moved later: tile_min / must_wait_local scan the 8 slots only then
    static constexpr uint8_t kPendDirty = 0xFF;
    std::vector<uint8_t> pmin_;
    bool pmin_check_ = false;  // (ORRERY_PMIN_CHECK=1: every use checked against a full scan)
    // ORRERY_TURN_CHECK=1 (a check of the order rule, not a setting): a global step (a NoC command, a DRAM tile's DMA
    // read) may only run at its turn, in key order with the other global steps: checked at noc_issue and dma_read
    // against Hot::turn_t. A step ahead of its turn there (lookahead) would make the values follow how far the tiles'
    // batches ran ahead, i.e. where the runs end (e.g. a WqRelease ahead of its turn)
    bool turn_check_ = false;
    // (its notes and its check in calls of their own, so that run_tb, order, noc_issue and dma_read keep the control
    // flow their PGO profiles have: a test in a hot function's body drops its profile)
    static uint64_t turn_or_ahead(bool turn, uint64_t t) { return turn ? t : ~0ull; }
    [[gnu::always_inline]] void turn_global(bool global, uint64_t t) {
        if (global) H().turn_t = t;
    }
    [[gnu::always_inline]] void turn_assert(uint32_t tile, const char* what) const {
        if (turn_check_) [[unlikely]]
            ORRERY_CHECK(H().turn_t == H().cur_time, "order rule: %s (tile %u) at %llu ahead of its turn (the running "
                       "step's turn %llu)", what, tile, (unsigned long long)H().cur_time, (unsigned long long)H().turn_t);
    }
    [[gnu::always_inline]] void pend_set(uint32_t tile, uint32_t r, uint64_t v) {
        Pend& pd = pend_[tile];
        uint8_t& m = pmin_[tile];
        const uint64_t old = pd.t[r];
        pd.t[r] = v;
        if (m == kPendDirty) return;
        if (r == m) {
            if (v > old) m = kPendDirty;  // (the earliest moved later: another may be earliest now)
        } else if (v < pd.t[m] || (v == pd.t[m] && r < m)) {
            m = uint8_t(r);
        }
    }
    // the tile's earliest slot of pend_ (the first at the earliest time) and its time
    [[gnu::always_inline]] uint32_t pend_min(uint32_t tile, uint64_t* bt) const {
        const Pend& pd = pend_[tile];
        uint8_t m = pmin_[tile];
        if (m == kPendDirty || pmin_check_) [[unlikely]] {
            // (pairs, then pairs of pairs: three levels in place of a chain of 7; the later of two only when earlier,
            // so the first slot at the earliest time, as the scan in order)
            auto pick = [&](uint32_t a, uint64_t ta, uint32_t b, uint64_t tb, uint64_t* t) {
                const bool l = tb < ta;
                *t = l ? tb : ta;
                return l ? b : a;
            };
            uint64_t t01, t23, t45, t67, t03, t47, b;
            const uint32_t r01 = pick(0, pd.t[0], 1, pd.t[1], &t01), r23 = pick(2, pd.t[2], 3, pd.t[3], &t23);
            const uint32_t r45 = pick(4, pd.t[4], 5, pd.t[5], &t45), r67 = pick(6, pd.t[6], 7, pd.t[7], &t67);
            const uint32_t r03 = pick(r01, t01, r23, t23, &t03), r47 = pick(r45, t45, r67, t67, &t47);
            const uint32_t br = pick(r03, t03, r47, t47, &b);
            ORRERY_CHECK(m == kPendDirty || (m == br && pd.t[m] == b), "pend_min: tile %u kept slot %u, scan %u", tile,
                       unsigned(m), br);
            const_cast<uint8_t&>(pmin_[tile]) = uint8_t(br);
            m = uint8_t(br);
        }
        *bt = pd.t[m];
        return m;
    }
    // run_tb's take of the tile's earliest slot r (its agent runs now: no time pending): pend_set(tile, r, ~0) and the
    // tile's next earliest found at once, from the 8 slots read before the slot's store (the scan pend_min would make
    // next, the slot's ~0 in place of its time: the same slot, the first at the earliest time). The scan after the store
    // read the line the store had just written part of, so its loads waited for the store (no forwarding into a wider
    // load: 1.7 % of the samples of a 32-chip step on macOS were on that scan; speed only)
    [[gnu::always_inline]] void pend_pop(uint32_t tile, uint32_t r) {
        Pend& pd = pend_[tile];
        uint8_t& m = pmin_[tile];
        if (m != r || pmin_check_) [[unlikely]]
            return pend_set(tile, r, ~0ull);
        uint64_t t[8];
        memcpy(t, pd.t, sizeof(t));
        pd.t[r] = ~0ull;
        t[r] = ~0ull;
        auto pick = [](uint32_t a, uint64_t ta, uint32_t b, uint64_t tb, uint64_t* tt) {
            const bool l = tb < ta;
            *tt = l ? tb : ta;
            return l ? b : a;
        };
        uint64_t t01, t23, t45, t67, t03, t47, b;
        const uint32_t r01 = pick(0, t[0], 1, t[1], &t01), r23 = pick(2, t[2], 3, t[3], &t23);
        const uint32_t r45 = pick(4, t[4], 5, t[5], &t45), r67 = pick(6, t[6], 7, t[7], &t67);
        const uint32_t r03 = pick(r01, t01, r23, t23, &t03), r47 = pick(r45, t45, r67, t67, &t47);
        m = uint8_t(pick(r03, t03, r47, t47, &b));
    }
    // (run_tb: the tile's next agent, as known before the running one goes, its state fetched into the cache ahead: a
    // core's first lines (its time and state, the pipeline's, the instruction cache's and the predictor's first fields),
    // an effect's record; read while the running one runs. A hint only, nothing changes; speed only)
    [[gnu::always_inline]] void prefetch_next(uint64_t nt, uint32_t nki) const {
        if (nt == ~0ull) return;
        const uint32_t kd = nki >> 30, id = nki & ((1u << 30) - 1);
        if (kd == EV_HART) {
            const HartInfo& hi = harts_[id];
            __builtin_prefetch(&hi);
            __builtin_prefetch(&hi.pipe);
            __builtin_prefetch(&hi.ic);
            __builtin_prefetch(reinterpret_cast<const char*>(&hi.ic) + 64);
            __builtin_prefetch(&hi.bp);
            const Hart& h = chip.tiles[id / 5]->hart[id % 5];  // (its pc, fetch cache, pipeline pointers)
            __builtin_prefetch(&h.x[0]);
            __builtin_prefetch(&h.x[16]);
            __builtin_prefetch(&h.pc);
            __builtin_prefetch(&h.fc);
            __builtin_prefetch(&h.tp);
            if (!pf_rpc_) return;
            const uint32_t pc = rpc_[id];
            if (const PfIc& g = pf_ic_[id % 5]; g.mask) {
                const char* w = reinterpret_cast<const char*>(&hi.ic.wy[((pc >> g.shift) & g.mask) * g.ways]);
                __builtin_prefetch(w);
                __builtin_prefetch(w + 64);
            }
            if (pf_bp_mask_) {
                const char* b = reinterpret_cast<const char*>(&hi.bp.tag[(pc >> 2) & pf_bp_mask_]);
                __builtin_prefetch(b);
                __builtin_prefetch(b + 64);
            }
        } else if (kd == EV_EFFECT) {
            __builtin_prefetch(&effects_[id]);
        }
    }
    void hq_set(uint32_t core, uint64_t v) { pend_set(core / 5, core % 5, v); }
    uint64_t hq(uint32_t core) const { return pend_[core / 5].t[core % 5]; }
    void tq_set(uint32_t tile, uint32_t th, uint64_t v) { pend_set(tile, 5 + th, v); }
    uint64_t tq(uint32_t tile, uint32_t th) const { return pend_[tile].t[5 + th]; }
    std::vector<TtState> tts_;
    std::vector<NocPort> ports_;  // tile * nocs + noc
    // (noc_l1_shared 2: a core's L1 side as slots of 16 cycles, a ring of L1_SLOTS a tile: the slot's absolute index
    // and the bytes booked in it)
    static constexpr uint32_t L1_SLOTS = 4096;
    std::vector<uint64_t> l1_slot_id_;
    std::vector<uint32_t> l1_slot_used_;
    std::vector<uint64_t> dram_free_;
    // (dram_bank_n: per channel and bank, when the bank is free and the row it holds open, ~0 none; dram_row_cal: the
    // bus's slots of 16 cycles, a ring of DRAM_SLOTS a channel, each slot's absolute index and the bytes booked in it)
    std::vector<uint64_t> dram_bank_free_, dram_bank_row_, dram_bank_act_;
    // (dram_pw_same / dram_pw_recent: per channel PW_N slots by the atom's hash, the atom + 1 (0 none) of the last
    // partial write there and when it took the channel)
    static constexpr size_t PW_N = 256;
    std::vector<uint64_t> pw_tag_, pw_start_;
    static constexpr uint32_t DRAM_SLOTS = 8192;
    std::vector<uint64_t> dram_slot_id_;
    std::vector<uint32_t> dram_slot_used_;
    uint64_t dram_cal(uint32_t ch, uint64_t from, uint64_t bytes, uint64_t R);
    uint32_t chan_bin_ = 0;  // (chan_stats_on)
    std::vector<std::vector<uint64_t>> chan_hist_;  // per channel [bin][kind][busy, waited, serves]
    void chan_note(uint32_t ch, uint64_t asked, uint64_t start, uint64_t busy, uint32_t kind);
    std::vector<uint32_t> dram_last_port_;  // (dram_port_vc: each channel's last access's port tag, ~0u none)
    uint32_t port_tag_ = ~0u;               // (dram_port_vc: the endpoint port of the access dram_serve books)
    std::vector<uint8_t> dram_last_w_;  // (dram_rw_turn: each channel's last access, 1 read, 2 write)
    std::vector<uint64_t> dram_port_free_;  // by the DRAM endpoint's physical coordinate (x | y << 6)
    // dram_share: per (endpoint, router, input port 0 local / 1 from x / 2 from y) the last time a request to that
    // endpoint came in there, and per (endpoint, reader tile) when its share of the endpoint is next free
    std::unordered_map<uint32_t, std::vector<uint64_t>> share_seen_;
    std::unordered_map<uint64_t, uint64_t> share_free_;
    struct ShareFlow { double w; uint64_t seen; };
    // dram_share 2: per endpoint (noc << 12 | coordinate), the waiting reads and the server's state
    struct DramReq {
        uint64_t arrive;
        double tag;
        uint32_t tile, noc, h, ch;
        NocTxn x;
        uint32_t tx = ~0u;  // trace_tx: its transaction
    };
    struct DramServer {
        std::vector<DramReq> q;
        uint64_t busy_until = 0;
        bool scheduled = false;
        double v = 0;  // the virtual time: the tag of the last request served
        std::unordered_map<uint32_t, double> last_tag;  // per reader tile
    };
    std::unordered_map<uint32_t, DramServer> dram_servers_;
    // noc_req_net: the request flits, per NoC the queues (router * 6 + port * 2 + vc) and round-robin pointers
    // to / want: where the flit goes from the queue it is in (req_route: the next router's queue, or the endpoint's key
    // when it ejects there), set as it enters a queue; want is the router output it needs (0 x, 1 y, 2 eject)
    struct ReqFlit {
        uint32_t tile, noc, h, ch, far;
        NocTxn x;
        uint32_t tx = ~0u;  // (tx: trace_tx's transaction)
        uint32_t to = 0;
        uint8_t want = 0;
        uint16_t src = 0xFFFF;  // (noc_req_niu: the router whose local port it left, counted in ReqNet::niu)
        uint8_t inp = 0;        // (noc_req_endq_port: the input port it came into its endpoint's router by)
        uint32_t l1 = ~0u;      // (noc_req_l1: an L1 read's request, its packet in l1pk_; ~0u a DRAM read)
        uint32_t need = 0;      // (noc_req_wr_share 2: the flit network's packet heads into its input before it)
    };
    std::vector<ReqFlit> rflits_;
    std::vector<uint32_t> rflits_free_;
    // A FIFO of 32-bit ids: a ring in a vector that doubles as it fills (from 4), nothing held before its first push.
    // (std::deque kept a 4 KiB block for every queue it had ever used: the request network's router queues and
    // endpoints, thousands a chip, ~330 MB over 32 chips.)
    struct Fifo32 {
        std::vector<uint32_t> b;
        uint32_t h = 0, n = 0;
        bool empty() const { return n == 0; }
        size_t size() const { return n; }
        uint32_t front() const { return b[h]; }
        void pop_front() {
            h = (h + 1) & (uint32_t(b.size()) - 1);
            n--;
        }
        uint32_t at(uint32_t i) const { return b[(h + i) & (uint32_t(b.size()) - 1)]; }
        void to_front(uint32_t i) {  // (the i-th entry to the head, the ones before it one place back)
            const uint32_t m = uint32_t(b.size()) - 1, v = b[(h + i) & m];
            for (uint32_t j = i; j > 0; j--) b[(h + j) & m] = b[(h + j - 1) & m];
            b[h] = v;
        }
        void push_back(uint32_t v) {
            if (n == b.size()) {
                std::vector<uint32_t> nb(b.empty() ? 4 : b.size() * 2);
                for (uint32_t i = 0; i < n; i++) nb[i] = b[(h + i) & (uint32_t(b.size()) - 1)];
                b.swap(nb);
                h = 0;
            }
            b[(h + n) & (uint32_t(b.size()) - 1)] = v;
            n++;
        }
    };
    struct ReqNet {
        std::vector<Fifo32> q;
        std::vector<uint8_t> rr;   // router * 4 + output (0 next in x, 1 next in y, 2 eject)
        std::vector<uint32_t> occ; // flits a router holds
        std::vector<uint64_t> occ_bits;  // the routers holding any (req_tick visits only these, in router order)
        // per router and output (router * 4 + output), the (port, VC) slots whose head flit wants that output: kept as
        // the heads change (req_tick reads them instead of looking at all six heads)
        std::vector<uint8_t> wants;
        // (per queue: its flits, q[qi].size(), and its head flit's next queue or endpoint, rflits_[head].to: kept as the
        // queues and heads change, so that req_tick's choice reads neither a downstream queue nor the flit)
        std::vector<uint32_t> qn;
        std::vector<uint32_t> hto;
        void occ_inc(uint32_t r) {
            if (occ[r]++ == 0) occ_bits[r >> 6] |= 1ull << (r & 63);
        }
        void occ_dec(uint32_t r) {
            if (--occ[r] == 0) occ_bits[r >> 6] &= ~(1ull << (r & 63));
        }
        // The routers req_tick looks at (a bit each, as occ_bits): those whose decision may have changed since they
        // last moved nothing. A router's choice reads only its own heads (wants, hto), its round robin (rr, moved only
        // by its own moves) and the room downstream of them (qn of the next router's queue, rend_n_ of its endpoint),
        // so a router that moved nothing moves nothing again until one of those changes: a flit into or out of one of
        // its queues (marked there), a flit out of a queue it feeds (its upstream router, up[queue]), or its
        // endpoint taking one (req_endpoint). The moves are decided first and applied after in router order, so
        // leaving out the routers that cannot move gives the same moves in the same order. (Not with noc_req_wr_share:
        // there a choice also reads the flit-level network's holds, which change in its own tick; req_tick then looks
        // at every router holding a flit.)
        std::vector<uint64_t> cand_bits;
        // (noc_req_wr_share: the routers whose last look met a hold of the flit-level network, wheld; req_tick looks
        // at those and the marked ones only. A router that moved nothing and met no hold moves nothing again until
        // marked: a hold set since can only stop more, one released was not met)
        std::vector<uint64_t> held_bits;
        std::vector<uint16_t> up;  // per queue: the router that feeds it (0xFFFF: the local port, fed by the NIU)
        std::vector<uint16_t> niu;  // noc_req_niu: per router, its local port's requests in the network
        void mark(uint32_t r) { cand_bits[r >> 6] |= 1ull << (r & 63); }
        uint64_t flits = 0;
        bool ticking = false;
        // A tick that moves nothing leaves the network as it was, and the next one moves nothing either unless a queue
        // changed in between: a flit came in (noc_issue_) or an endpoint took one (req_endpoint), dirty. last_zero:
        // the last tick moved nothing (a tick after it with dirty clear is skipped: the same nothing, the same next
        // tick; only the scan's work is saved)
        bool dirty = true, last_zero = false;
    };
    ReqNet rnet_[2];
    // per endpoint (noc << 12 | coord: flat, 8,192 of them) its flits, when it is free, whether its serve is scheduled
    std::vector<Fifo32> rend_q_ = std::vector<Fifo32>(2 << 12);
    std::vector<uint32_t> rend_n_ = std::vector<uint32_t>(2 << 12, 0);  // (rend_q_[key].size(): req_tick's eject check)
    std::vector<uint16_t> rend_np_;  // noc_req_endq_port: per (endpoint key, input port) the requests held
    std::vector<uint64_t> rend_busy_ = std::vector<uint64_t>(2 << 12, 0);
    std::vector<uint8_t> rend_bypass_ = std::vector<uint8_t>(2 << 12, 0);  // (dram_frfcfs: the head passed over)
    std::vector<uint8_t> rend_sched_ = std::vector<uint8_t>(2 << 12, 0);
    void req_tick(uint32_t noc);
    void req_net_init(uint32_t noc);  // (rnet_[noc]'s tables, at its first flit)
    void req_route(uint32_t noc, uint32_t r, int p, int v, ReqFlit& f) const;
    // queue `qi` (router * 6 + slot) of network `net`: its head changed (a flit taken off the front, or the first one in)
    // noc_req_voq: the sub-queue of (port, VC) slot qi for output o changed: its want bit and head's next queue
    void req_vhead(ReqNet& net, uint32_t qi, uint32_t o) {
        const uint32_t r = qi / 6, slot = qi % 6;
        uint8_t* w = &net.wants[size_t(r) * 4];
        const uint8_t bit = uint8_t(1u << slot);
        const size_t vi = size_t(qi) * 3 + o;
        if (net.q[vi].empty()) {
            w[o] &= uint8_t(~bit);
        } else {
            w[o] |= bit, net.hto[vi] = rflits_[net.q[vi].front()].to;
        }
    }
    // a request (id, its route at this router in want / to) into slot qi's queue (its output's, noc_req_voq)
    void req_push(ReqNet& net, uint32_t qi, uint32_t id) {
        if (tm.noc_req_wr_share >= 2) [[unlikely]] rfifo_note(qi, id);
        if (tm.noc_req_voq) {
            const uint32_t o = rflits_[id].want;
            Fifo32& f = net.q[size_t(qi) * 3 + o];
            f.push_back(id), net.qn[qi]++;
            if (f.size() == 1) req_vhead(net, qi, o);
        } else {
            net.q[qi].push_back(id), net.qn[qi]++;
            if (net.q[qi].size() == 1) req_head(net, qi);
        }
    }
    // noc_req_wr_share 2: a read request keeps its place in its router input's FIFO among the flit network's packets
    // of its VC (one buffer an input and VC on the device): rfifo_note at its arrival, rfifo_wait before it moves
    // (out of line: the hot paths only test the switch)
    void rfifo_note(uint32_t qi, uint32_t id);
    bool rfifo_wait(uint32_t noc, uint32_t qi, uint32_t id) const;
    uint32_t rfifo_fqi(uint32_t qi) const;
    void req_head(ReqNet& net, uint32_t qi) {
        const uint32_t r = qi / 6, slot = qi % 6;
        uint8_t* w = &net.wants[size_t(r) * 4];
        const uint8_t bit = uint8_t(1u << slot);
        w[0] &= uint8_t(~bit), w[1] &= uint8_t(~bit), w[2] &= uint8_t(~bit);
        if (!net.q[qi].empty()) {
            const ReqFlit& f = rflits_[net.q[qi].front()];
            w[f.want] |= bit, net.hto[qi] = f.to;
        }
    }
    void req_endpoint(uint32_t key);
    // noc_req_l1 / noc_req_inject (out of line: the hot paths only test the switch)
    void req_l1_issue(Tile& t, NocPort& out, uint32_t noc, uint32_t cb, uint32_t me, const NocTxn& x, uint32_t h,
                      uint64_t ready);
    void req_l1_land(uint32_t id);
    void req_inj_in(uint32_t tile, uint32_t noc, NocPort& out, uint32_t cb);
    void req_inj_out(uint32_t tile, uint32_t noc);
    std::vector<uint16_t> rinj_n_;   // noc_req_inject: per tile * 2 + noc, its requests not yet out of the local port
    std::vector<uint8_t> rinj_cb_;   // ... and the command buffer it holds busy (0xFF none)
    // noc_l1_net: the L1 reads' flit-level network, per NoC (l1net_issue puts a read's request in; l1net_tick moves the
    // flits one cycle; a response's tail at the reader lands it, l1net_land)
    // (a FIFO in a vector that doubles as it fills. push_back and pop_front always inline: the PGO profile, taken
    // while the flit-level network was off, counts them 0, so clang kept them as cold calls in l1net_tick, a
    // flit's every step; the growth out of line)
    template <class T> struct Ring {
        std::vector<T> b;
        uint32_t h = 0, n = 0;
        bool empty() const { return n == 0; }
        const T& front() const { return b[h]; }
        [[gnu::always_inline]] void pop_front() { h = (h + 1) & (uint32_t(b.size()) - 1), n--; }
        [[gnu::always_inline]] void push_back(const T& v) {
            if (n == b.size()) [[unlikely]] grow();
            b[(h + n) & (uint32_t(b.size()) - 1)] = v, n++;
        }
        [[gnu::noinline]] void grow() {
            std::vector<T> nb(b.empty() ? 4 : b.size() * 2);
            for (uint32_t i = 0; i < n; i++) nb[i] = b[(h + i) & (uint32_t(b.size()) - 1)];
            b.swap(nb), h = 0;
        }
    };
    struct L1Pkt {
        uint32_t tile = 0, src = 0, dst = 0, nflits = 0, kind = 0, tx = ~0u, noc = 0;  // (kind 0 request, 1 response,
        uint64_t ready = 0;                                                             // 2 a DRAM write: dram_write_net)
        NocTxn x{};
        uint32_t de = 0, ch = 0, cb = 0;  // (a DRAM write: its data effect, channel, command buffer)
        uint8_t turn = 0;                 // (dram_port_vc: another class's write 1 waiting in the channel's queue, 2 its turn given)
        uint8_t cmdq = 0;                 // (dram_write_net_cmdq: counted at the NIU, its head frees a held command)
        uint32_t tokfid = ~0u;            // (noc_wr_req_share: its token's flit in the request network, ~1u taken)
        uint32_t early = 0;            // (l1_write_net_early: its network times this much before its true times)
        uint8_t ws_issue = 0;             // (noc_write_sent: its sent counters counted at the issue, write_sent_at)
        uint32_t ws_seq = 0;              // (noc_write_sent_hold: its number at its port, NocPort::ws_seq)
        uint64_t booked = 0;              // (the same: the end of its channel time, booked at its turn)
        uint8_t dram_rd = 0;              // (dram_read_net: a DRAM read's response, its landing ends a read the diagnostic 7 counts)
    };
    struct L1Transit { uint64_t t; uint32_t qi, r; uint64_t f; };  // (r: qi's router)
    struct L1Net {
        // input queue qi = (router * 3 + input) * NV + VC: its flits (packet << 16 | index) in a ring of 1 << qs
        // slots at qb[qi << qs ..], its head and count in qhn[qi] (head | count << 8): every queue the same power of
        // two, at least the largest VC buffer (the credits, cnt, keep a queue within its VC's buffer: qpush checks). One
        // small array of heads and counts and one flat array of slots in place of a ring object a queue with its own
        // heap block: a flit's hop reads no ring header and follows no pointer (the same queues and order)
        std::vector<uint64_t> qb;
        std::vector<uint16_t> qhn;
        uint32_t qs = 0;
        [[gnu::always_inline]] bool qempty(uint32_t qi) const { return (qhn[qi] >> 8) == 0; }
        [[gnu::always_inline]] uint64_t qfront(uint32_t qi) const { return qb[(size_t(qi) << qs) + (qhn[qi] & 0xFFu)]; }
        [[gnu::always_inline]] void qpop(uint32_t qi) {
            const uint32_t v = qhn[qi];
            qhn[qi] = uint16_t((((v & 0xFFu) + 1) & ((1u << qs) - 1)) | ((v - 256u) & 0xFF00u));
        }
        [[gnu::always_inline]] void qpush(uint32_t qi, uint64_t f) {
            const uint32_t v = qhn[qi], c = v >> 8;
            if (c >> qs) [[unlikely]] qfull(qi);
            qb[(size_t(qi) << qs) + (((v & 0xFFu) + c) & ((1u << qs) - 1))] = f;
            qhn[qi] = uint16_t(v + 256u);
        }
        [[noreturn, gnu::noinline, gnu::cold]] static void qfull(uint32_t qi) {
            throw std::runtime_error("l1net: input queue " + std::to_string(qi) + " over its slots (a credit leak)");
        }
        std::vector<uint16_t> cnt;      // the same: flits held or on their way to it (credit)
        std::vector<int32_t> oal;       // (router * 3 + output) * NV + VC downstream: the input queue holding it, -1
        std::vector<int32_t> ial;       // input queue: output * NV + VC it holds, -1
        // (noc_req_wr_share 2: per input queue, the packet heads that came into it and the tails that left it, so
        // far: a read request waits until every packet whose head came in before it has left, rfifo_wait)
        std::vector<uint32_t> hin, tout;
        std::vector<Ring<uint32_t>> nic;  // router * classes + class: packets to inject
        std::vector<uint16_t> nic_idx;    // the same: the next flit of its head packet
        std::vector<uint8_t> nic_vc;      // the same: the local input VC its head packet goes into
        std::vector<uint16_t> slave;      // router: requests its NIU holds (Timing::noc_l1_net_slave)
        std::vector<uint64_t> sfree;      // router: when its NIU takes the next read request (noc_l1_net_svc_gap)
        Ring<L1Transit> transit;
        std::vector<uint32_t> alist;
        std::vector<uint32_t> lacc;     // (noc_l1_net_link_bytes: router * 3 + output: the link's bytes in hand)
        std::vector<uint64_t> lat_;     // (the same: when they were counted)
        // Per router, what a visit of l1net_tick reads first, in one record (one cache line):
        // - what l1net_tick would otherwise find by looking at every queue: the same values, kept as they change. Bit
        //   input * NV + VC: its queue holds a flit (qm), it holds an output (im: ial >= 0); per output, bit VC: held
        //   (om: oal >= 0); per input: the flits held or on their way to its VCs (itot, the sum of their cnt:
        //   noc_l1_net_pool). 3 x VCs <= 64, l1net_push. oh: bit o, output o has a VC held (om != 0); nm: bit c, NIU
        //   queue c has a packet
        // - fixed once the network is made (l1net_push), so that a flit's step divides by nothing: its x, y and the
        //   routers its outputs 1 (x) and 2 (y) lead to (nbr)
        // - arr: the inputs' turn for allocation; lrr: per output, the VCs' turn; nrr: the classes' turn at its NIU;
        //   act: in alist
        // - frz: frozen, a visit that moved nothing, allocated nothing, and met nothing that changes with time or
        //   outside the network: it does nothing again until one of its own queues or NIU queue changes (a flit in, a
        //   packet in) or a queue it feeds lets a flit out (room); l1net_tick passes it until then
        struct alignas(64) Rt {
            uint64_t qm = 0, im = 0;
            uint32_t om[3] = {}, itot[3] = {}, nbr[2] = {};
            uint16_t rx = 0, ry = 0;
            uint8_t frz = 0, act = 0, nm = 0, oh = 0, arr = 0, nrr = 0, lrr[3] = {};
            uint8_t orr = 0;  // (noc_l1_net_xbar_in: the output served first next)
        };
        std::vector<Rt> rt;
        // (per input queue li of a router (< 64) its input li / VCs and VC li % VCs; per VC its dateline bit (dl_of))
        uint8_t lport[64] = {}, lvc[64] = {}, vdl[64] = {};
        std::vector<uint32_t> keep;  // (the routers still active after a tick)
        // (ups: per router * 2 + input port - 1, the router whose output feeds that input (a step back in x / y))
        std::vector<uint32_t> ups;
        uint64_t live = 0;
        bool ticking = false;
    };
    L1Net l1net_[2];
    std::vector<L1Pkt> l1pk_;
    // (what l1net_tick reads of a packet at each flit it injects and each head it routes, 16 B a packet: its ready,
    // dst, nflits, kind and cmdq as l1net_push put it into the network; every packet enters l1net_tick's queues through
    // l1net_push, and l1net_tick turns a request into its response before pushing it again. A hop then touches no
    // L1Pkt, a struct of over 100 B)
    struct L1Hot { uint64_t ready = 0; uint32_t dst = 0; uint16_t nflits = 0; uint8_t kind = 0, cmdq = 0; };
    std::vector<L1Hot> l1hot_;
    void l1hot_set(uint32_t pid);
    std::vector<uint32_t> l1pk_free_;
    void l1net_issue(uint32_t tile, uint32_t noc, uint32_t me, const NocTxn& x, uint64_t ready);
    // (XB: noc_l1_net_xbar_in; l1net_tick<true> is the default timing's loop, l1net_tick_plain the out-of-line false
    // instance for timing sets without it)
    template <bool XB> void l1net_tick(uint32_t noc);
    void l1net_tick_plain(uint32_t noc);
    void l1net_push(uint32_t noc, uint32_t pid);
    uint64_t l1net_svc_gap(L1Net& n, uint32_t r, uint64_t ready, uint32_t nflits);
    void l1net_land(uint32_t pid, uint64_t now);
    // (a data packet's flits: 1 header + its data; noc_l1_net_coarse: in K-flit units, out of line, by the packet's
    // far address `addr`: l1_nflits_coarse)
    inline uint32_t l1_nflits(uint32_t len, uint64_t addr) const {
        if (tm.noc_l1_net_coarse > 1) [[unlikely]] return l1_nflits_coarse(len, addr);
        const uint32_t fb = std::max<uint32_t>(1, tm.noc_l1_net_flit);
        return 1 + (len + fb - 1) / fb;
    }
    [[gnu::noinline]] uint32_t l1_nflits_coarse(uint32_t len, uint64_t addr) const;
    void land_dram_rd(const L1Pkt& p, uint64_t now);  // (dram_read_net: a DRAM read's landing for the diagnostic 7)
    // dram_write_net: a DRAM write's packet into the network (l1net_wissue), its tail in its router (l1net_wsent: the
    // writer's sent counters), its head in (l1net_whead: the command buffer, dram_write_net_cmdq) and its tail at the
    // DRAM endpoint (l1net_wland: the channel, the data, the ack)
    // (ch: a DRAM write's channel; ~0u a write to a Tensix core's L1, ~1u an atomic there: l1_write_net)
    // (noc_wr_req_share: a DRAM write's token, wtok_issue)
    void l1net_wissue(uint32_t tile, uint32_t noc, uint32_t me, const NocTxn& x, uint64_t ready, uint32_t de, uint32_t ch,
                      uint32_t cb, bool cmdq = false, bool ws_issue = false, uint32_t ws_seq = 0);
    // noc_wr_req_share: write pid's token into the request network at router `me` (its read request's way to its
    // endpoint far); the endpoint takes it in its turn, wtok_take; the write's tail at the endpoint, wtok_land: its
    // ack waits for the token's turn (out of line: the hot loops only test the switch)
    void wtok_issue(uint32_t tile, uint32_t noc, uint32_t me, uint32_t h, uint32_t ch, const NocTxn& x, uint64_t start,
                    uint32_t pid);
    struct WTok {
        uint32_t tile = 0, noc = 0, txn = 0, hops = 0, pid = 0;  // (pid: its packet, until it lands)
        uint8_t landed = 0, niu = 0;  // (niu, 2: bit 0 its head, 1 its tail in its router, held in the NIU's counts)
        uint32_t cb = 0, early = 0;   // (2: its command buffer, l1_write_net_early)
        uint64_t ack = ~0ull;  // (landed: its ack's time as without the token; ~0 posted)
    };
    bool wtok_take(uint32_t key);
    bool wtok_empty(uint32_t key);
    bool wtok_land(const L1Pkt& p, uint64_t ack);
    void wtok_ack(const WTok& w, uint64_t at);
    bool wtok_niu(const L1Pkt& p, uint32_t what);
    void wtok_release(const WTok& w);
    std::unordered_map<uint32_t, WTok> rtok_;  // (noc_wr_req_share: a token flit's write)
    void ws_word(const L1Pkt& p, uint64_t now, uint64_t at);  // (noc_write_sent_hold)
    // (dram_read_net_q / _qflits: whether an endpoint's NIU queue qi of network n holds its responses back)
    inline bool resp_nic_full(const L1Net& n, size_t qi) const {
        const auto& q = n.nic[qi];
        if (!tm.dram_read_net_qflits) return q.n >= tm.dram_read_net_q;
        uint32_t fl = 0;
        for (uint32_t i = 0; i < q.n; i++) fl += l1pk_[q.b[(q.h + i) & (uint32_t(q.b.size()) - 1)]].nflits;
        if (q.n) fl -= n.nic_idx[qi];
        return fl >= tm.dram_read_net_qflits;
    }
    bool ws_dbg_ = false;  // (ORRERY_WS_DBG: each word on stderr)
    void l1net_wsent(uint32_t pid, uint64_t now);
    void l1net_whead(uint32_t pid, uint64_t now);
    void l1net_wland(uint32_t pid, uint64_t now);
    uint64_t write_ans(const L1Pkt& p) const;  // (noc_ans_write / _inline: a write's ack formed at a core's NIU)
    std::vector<uint16_t> wq_pending_;  // (dram_write_net_cmdq: per tile, its DRAM writes whose head is not yet in)
    std::vector<uint16_t> wq_nic_;      // (dram_write_net_rdhold: per tile x 2 + NoC, its DRAM writes not all in yet)
    std::vector<std::deque<std::pair<uint32_t, NocTxn>>> wq_rdheld_;  // (the same: the reads held behind them: cb, txn)
    // dram_chan_queue: per DRAM channel the endpoints (keys) waiting for its backlog to drain, and whether its turn is
    // scheduled
    std::vector<Fifo32> chan_wait_;
    bool chan_turn_ = false;  // (dram_chan_fair: req_endpoint called in its turn by chan_tick)
    std::vector<std::deque<std::pair<uint32_t, uint64_t>>> wchan_;  // (dram_wq_chan: per channel its buffered writes: bytes, address)
    std::vector<uint8_t> chan_sched_;
    std::vector<uint32_t> dma_live_;  // (dram_dma_queue: per channel its DMA reads under way)
    // the channel's queue length now (cycles): dram_chan_queue, or dram_dma_queue while a DMA read is under way in it
    uint64_t chq(uint32_t ch) const {
        return (tm.dram_dma_queue && ch < dma_live_.size() && dma_live_[ch]) ? tm.dram_dma_queue : tm.dram_chan_queue;
    }
    void chan_park(uint32_t ch, uint32_t key);
    // dram_port_vc: a DRAM write in its endpoint's read queue (the request class: static VC 1, or none)
    bool wr_rq(const NocTxn& x) const { return !tm.dram_port_vc || x.svc == 0xFF || x.svc == 1; }
    void chan_tick(uint32_t ch);
    // dram_wq_reads_first: per DRAM channel the NoC writes held back while reads wait for it (chan_wait_), in order;
    // each with its data effect made at issue (the source bytes as they were then) and scheduled when it is served
    struct HeldWrite {
        uint32_t tile, noc, h, data_e;
        uint64_t arrive;
        NocTxn x;
        uint32_t ch;
    };
    std::vector<std::deque<HeldWrite>> wq_;
    std::unordered_map<uint32_t, std::deque<HeldWrite>> wqk_;  // (dram_wq_reads_first 2 / 3: by NoC endpoint key)
    // (dram_wq_reads_first 3: per endpoint key the writes accepted into its buffer and not yet written: channel, bytes)
    std::unordered_map<uint32_t, std::deque<std::pair<uint32_t, uint32_t>>> wbuf_;
    std::unordered_map<uint32_t, HeldWrite> rwrite_;  // (dram_write_reqnet: the write a request flit carries)
    void wq_drain(uint32_t ch);
    void wq_complete(uint32_t ch, const HeldWrite& hw);
    double dram_share_weight(uint32_t noc, uint32_t me, uint32_t far, uint32_t tile, uint64_t now);
    void dram_server_step(uint32_t key);
    // (returns how much later than unloaded the links bring it: noc_resp_hold)
    uint64_t read_response(uint32_t tile, uint32_t noc, const NocTxn& x, uint32_t h, uint64_t ready, uint64_t head = 0);
    uint64_t dram_head(uint64_t ready, uint64_t at, uint32_t len) const;  // (0 unless noc_l1_read_cut_through >= 2)
    // noc_rd_cap_*: per tile the DRAM reads in flight and the ones held back (noc, command buffer, transaction)
    struct HeldRead { uint32_t noc, cb; NocTxn x; };
    std::vector<uint32_t> cap_inflight_;
    std::vector<std::deque<HeldRead>> cap_held_;
    bool cap_releasing_ = false;
    // noc_niu_rd / noc_niu_rd_bytes: per tile * 2 + noc the reads in flight, their bytes, and the reads waiting for room
    // (out of line: the hot path tests the switch only)
    bool niu_on() const { return (tm.noc_niu_rd | tm.noc_niu_rd_bytes) != 0; }
    bool niu_hold(uint32_t tile, uint32_t noc, uint32_t cb, const NocTxn& x, NocPort& out, bool block);
    void niu_release(uint32_t tile, uint32_t noc, uint32_t len, uint64_t at);
    void niu_released(uint32_t tile, uint32_t noc, uint32_t len);
    std::vector<uint32_t> niu_n_, niu_b_;
    std::vector<std::deque<HeldRead>> niu_held_;
    bool niu_releasing_ = false;
    std::vector<uint32_t> tt_pct_;    // tt_scale_*: per tile, tt_scale_of its coordinate (set as run starts)
    uint64_t tt_pct_key_[4] = {~0ull, ~0ull, ~0ull, ~0ull};  // (the tt_scale_* fields tt_pct_ was made from)
    std::vector<uint32_t> tt_carry_;  // tt_scale_*: per tile and unit, the cost's fraction carried (/ 100)
    std::vector<uint32_t> tt_carry_issue_;  // ... and per tile and thread, the issue interval's
public:
    uint32_t jit_bp_ = 10000;  // chip_jitter: the current program's factor, in 1 / 10000 (10000: as is)
private:
    std::vector<uint32_t> dram_jit_carry_;  // chip_jitter_dram: per channel the time's fraction carried (/ 10000)
    std::vector<uint32_t> dram_frac_carry_;  // dram_chan_frac: per channel the bytes not yet a whole cycle
    uint32_t tt_scale_of(uint32_t coord) const {  // tt_scale_*: the percent for the tile at coord (100: as is)
        const uint32_t x = coord & 63;
        if (x >= 32) return 100;
        if (tm.tt_scale_xmask && ((tm.tt_scale_xmask >> x) & 1)) return tm.tt_scale_pct;
        if (tm.tt_scale2_xmask && ((tm.tt_scale2_xmask >> x) & 1)) return tm.tt_scale2_pct;
        return 100;
    }  // noc_issue of a held read: the RISC's command buffer is not involved
    uint32_t rd_cap(uint32_t coord) const {
        const uint32_t y = coord >> 6, x = coord & 63;
        if (tm.noc_rd_cap_xmask && (x >= 32 || !((tm.noc_rd_cap_xmask >> x) & 1))) return 0;
        return y < 8 ? (tm.noc_rd_cap_lo >> (4 * y)) & 15 : y < 16 ? (tm.noc_rd_cap_hi >> (4 * (y - 8))) & 15 : 0;
    }
    void cap_release_at(uint32_t tile, uint64_t at);
    std::unordered_map<uint32_t, std::unordered_map<uint32_t, ShareFlow>> share_flows_;  // endpoint -> reader tile
    uint64_t dram_share_ready(uint32_t noc, uint32_t me, uint32_t far, uint32_t tile, uint64_t at_far, uint32_t len);
    // Router links (noc_link_bytes_per_cycle): when each is free, by (noc, dimension, x, y): the link out of (x, y)
    // along the NoC's direction in that dimension (NoC 0 +x / +y, NoC 1 -x / -y, wrapping).
    std::vector<uint64_t> link_free_;
    std::vector<uint64_t> link_free_resp_;  // (noc_link_vc_split: the links' time for responses)
    std::vector<uint64_t> link_last_ser_, link_last_ser_resp_;  // (noc_link_vc_split 2: each class's last packet's time on a link; 3: its busy period's work)
    std::vector<uint64_t> link_bs_, link_bs_resp_;  // (noc_link_vc_split 3: when each class's busy period on a link began)
    std::vector<uint64_t> link_ser_free_;  // noc_ack_mode 1: when each link has carried its packets' own bytes
    // dram_write_net_links 2: each link's current busy run's start and the run before it (start, end) of the bookings
    std::vector<uint64_t> link_run_s_, link_prun_s_, link_prun_e_;
    void link_run_note_(size_t li, uint64_t s, uint64_t f_old);
    // (dram_write_net_links, a link booked past now: 1 while one of its last two busy runs covers now, else 0 (a
    // booking ahead only). The runs are noted with 2 only: with 1 they stay 0 and this is always 1. Branch-free, so
    // that l1net_tick keeps the control flow of its PGO profile)
    [[gnu::always_inline]] uint64_t net_link_held_now(size_t li, uint64_t now) const {
        return uint64_t(now >= link_run_s_[li]) | (uint64_t(now >= link_prun_s_[li]) & uint64_t(now < link_prun_e_[li]));
    }
    // noc_link_gaps: each link's busy intervals (start, end), by start; with noc_link_vc_split, the responses' apart
    std::vector<std::vector<std::pair<uint64_t, uint64_t>>> link_cal_, link_cal_resp_;
    uint64_t link_gap_fit(size_t li, uint64_t at, uint64_t len);
    uint64_t write_tail_held(NocPort& out, uint64_t sent);
    void link_gap_book(size_t li, uint64_t s, uint64_t e);
    void link_wbp_set(const uint64_t* hs, int n, uint32_t len, uint64_t ser);
    void link_gaps_refit_(const size_t* li, int n, uint64_t ser, uint64_t* hs);
    // mode 6: noc_link_gaps_hold's refit of the heads (each link's whole hold in a gap)
    [[gnu::always_inline]] void link_gaps_refit(const size_t* li, int n, uint64_t ser, uint64_t* hs) {
        if (tm.noc_link_gaps && tm.noc_link_gaps_hold) [[unlikely]] link_gaps_refit_(li, n, ser, hs);
    }
    // (the switches' tests as calls of their own, so that route_links_raw / its take / noc_issue_ keep the control
    // flow their PGO profiles have)
    // mode 6: when a head reaching link li at `at` enters it (noc_link_gaps: the earliest gap that fits)
    [[gnu::always_inline]] uint64_t link_head_at(size_t li, uint64_t at, uint64_t ser) {
        return tm.noc_link_gaps ? link_gap_fit(li, at, ser) : std::max(at, link_free_[li]);
    }
    // mode 6: link li held from s to end
    [[gnu::always_inline]] void link_book_end(size_t li, uint64_t s, uint64_t end) {
        if (tm.dram_write_net_links >= 2) [[unlikely]] link_run_note_(li, s, link_free_[li]);
        link_free_[li] = std::max(link_free_[li], end);
        if (tm.noc_link_gaps) [[unlikely]] link_gap_book(li, s, end);
    }
    // mode 6: noc_link_wbp's tail time of this packet
    [[gnu::always_inline]] void link_wbp_tail(const uint64_t* hs, int n, uint32_t len, uint64_t ser) {
        if (tm.noc_link_wbp) [[unlikely]] link_wbp_set(hs, n, len, ser);
    }
    // mode 2: when a packet's bytes reaching link li (free at f) at `reach` cross it; f advanced
    [[gnu::always_inline]] uint64_t link_flit_at(size_t li, uint64_t& f, uint64_t reach, uint64_t ser) {
        if (tm.noc_link_gaps) [[unlikely]] {
            const uint64_t s = link_gap_fit(li, reach, ser);
            link_gap_book(li, s, s + ser);
            f = std::max(f, s + ser);
            return s;
        }
        const uint64_t s = std::max(reach, f);
        if (tm.dram_write_net_links >= 2) [[unlikely]] link_run_note_(li, s, f);
        f = s + ser;
        return s;
    }
    // a posted write's sent time (noc_link_wbp: a wormhole write's tail held at the sender until in the path)
    [[gnu::always_inline]] uint64_t write_tail_sent(NocPort& out, uint64_t sent, uint32_t len) {
        return tm.noc_link_wbp && len > tm.noc_link_buffer && tm.noc_link_mode == 7 ? write_tail_held(out, sent) : sent;
    }
    uint64_t link_tail_out_ = 0;  // (noc_link_wbp: when the last mode-6 packet's tail entered its first link)
    // mode 3: bytes taken in each window, a ring of windows per link (window index % kLinkWindows)
    static constexpr uint32_t kLinkWindows = 1024;
    std::vector<uint32_t> link_win_used_;
    std::vector<uint64_t> link_win_idx_;
    // mode 4: when each (link, input port) is free: port 0 injected at the link's router, 1 through, 2 turned in
    std::vector<uint64_t> link_port_free_;
    // A packet of len bytes whose head leaves `from` at t, routed dimension-order (NoC 0 x first, NoC 1 y first):
    // each link carries it after the links before it and once it is free, then is busy for its length. Returns when
    // its tail reaches `to`.
    uint64_t route_links(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len, bool response = false);
    uint64_t route_links_ps(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len, bool response);
    uint64_t route_links_raw(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len, bool response);
    std::vector<uint64_t> link_bytes_;  // (ORRERY_LINK_BYTES=<file>, diagnostics: the bytes each link carried, written at the end)
    uint64_t route_ack(uint32_t noc, uint32_t from, uint32_t to, uint64_t t, uint32_t len);
    std::vector<Effect> effects_;
    // per tile (Ethernet tiles only): when its transmitter is free, when each queue's command is done, the last landing
    struct EthTx {
        uint64_t link_free = 0;
        uint64_t last_land[4] = {};  // per queue: the order its messages land in
        uint64_t txq_done[4] = {};
        std::deque<uint64_t> pending;  // the sends being serialized: when each is done
        uint64_t seq = 0;              // its sends so far (a message's order: the tile's, not the chip's)
    };
    std::vector<EthTx> eth_tx_;
    void eth_apply(uint32_t e);
    void host_apply(uint32_t e);
    std::vector<uint32_t> free_effects_;
    // per tile: the words parked cores watch and those cores (a flat list: a few words a tile, read at every write
    // into the tile; the order of its entries does not matter, a write wakes each watcher of the words it touches)
    struct WatchEnt {
        uint32_t addr;
        std::vector<uint32_t> harts;
    };
    std::vector<std::vector<WatchEnt>> watch_;
    // per tile: the lists of the entries l1_written took out (empty, their room kept), for park's next new entries:
    // otherwise a park and the wake that empties its entry make a malloc and a free each (speed only)
    std::vector<std::vector<std::vector<uint32_t>>> watch_spare_;
    // per tile: a bit for each watched word ((addr >> 2) & 63) of watch_, and the lowest and highest watched word: a
    // superset (set at park, made again from the entries left after l1_written looks at them). A write touching none
    // of the bits, or outside [lo, hi + 4), looks at no entry (speed only). The span is what filters a register
    // block's write (mmio_written: a NoC's 64 KB, a stream's 4 KB, which cover every bit) while the parked cores
    // watch L1 words, and a long NoC write into L1 away from them
    struct WatchSum {
        uint64_t bits = 0;
        uint32_t lo = ~0u, hi = 0;
    };
    std::vector<WatchSum> watch_bits_;
    // (l1_written: the summary to start from, and the entries to fold into it: from nothing over all of them when
    // `gone` entries were left out, else the kept summary and none)
    [[gnu::always_inline]] static WatchSum watch_sum_start(const WatchSum& kept, size_t gone) {
        return gone ? WatchSum{} : kept;
    }
    [[gnu::always_inline]] static std::span<const WatchEnt> watch_sum_entries(const std::vector<WatchEnt>& w, size_t gone) {
        return {w.data(), gone ? w.size() : 0};
    }
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> payload_;  // per tile
    // the diagnostics' CB check (Chip::note_diag 5, diag_cb_write): per tile the static CBs of its program (the
    // payload ranges a launch's blob sets are its CBs: the run of them from the lowest up, as the allocator places
    // them from the unreserved base; a CB well above that run is one on a buffer and is not in it), whether a program
    // runs on it (between its go and its DONE: diag_done_word), and whether the host is writing (its writes are not
    // a kernel's). ORRERY_DIAG_CB=0: off
    struct CbRegion {
        uint32_t lo = 0, top = 0;
        std::vector<std::pair<uint32_t, uint32_t>> cbs;
    };
    // the diagnostics' multicast crossings (Chip::note_diag 6, diag_mc): linked multicast chains on one NoC from two
    // senders, in flight at the same time, whose routers meet (each chain's: its way from the sender to its rectangle's
    // start corner in the NoC's dimension order, and its rectangle's every router).  A layout with three senders'
    // multicast trees crossing hung the device within seconds.  ORRERY_DIAG_MC=0: off;
    // 2: every multicast, a lone one too (a study); 1 (default): linked chains only
    struct McChain {
        uint32_t tile = 0, noc = 0, id = 0;
        uint64_t t0 = 0, t1 = 0;
        bool open = false;
        std::vector<uint64_t> nodes;  // (a bit a router: y * grid_x + x)
        std::vector<uint32_t> met;    // (the chains already counted against this one)
        uint32_t rect = 0;            // (the first rectangle: x0 | y0 << 8 | x1 << 16 | y1 << 24, for the report)
    };
    std::vector<McChain> mc_chains_;
    std::vector<int32_t> mc_open_;  // per tile * nocs + noc: its open chain's index (-1: none)
    uint32_t diag_mc_mode_ = 1, mc_next_id_ = 1;
    std::mutex mc_mu_;
    void diag_mc(const Tile& t, uint32_t noc, const NocTxn& x, uint64_t t0, uint64_t t1);
    // the diagnostics' multicast with DRAM reads on one NoC (Chip::note_diag 7, on a chip whose spec has
    // noc_mc_dram_read_jam_readers R): a Tensix multicast being sent (from its issue until its port has sent it) on a
    // NoC while at least R Tensix tiles of the same chip have DRAM reads on their way on that NoC (issued, their data
    // not landed). Counted at a multicast's issue when so (chan: the NoC << 16 | the reading tiles), and at a DRAM
    // read's issue while a multicast is being sent and R tiles read (chan: the sender | the NoC << 16 | 1 << 24; once a
    // reading tile a multicast). Per tile and NoC: the last landing of its DRAM reads whose time is known at the issue
    // (the direct path) and the count of those whose response comes later (the request network, the fair-queued
    // server: diag_mcdr_resp). Atomics: tiles and effects may run on other threads (ORRERY_PAR). ORRERY_DIAG_MCDR=R in place
    // of the spec's (0: off; 1: every overlap, a study)
    bool diag_mcdr_on_ = false;
    uint32_t diag_mcdr_min_ = 0;
    uint32_t mcdr_readers(uint32_t noc, uint64_t now) const;
    std::unique_ptr<std::atomic<uint64_t>[]> mcdr_rd_until_, mcdr_mc_until_;
    std::unique_ptr<std::atomic<uint32_t>[]> mcdr_rd_async_, mcdr_noted_, mcdr_mc_tile_, mcdr_mc_id_;
    void diag_mcdr_init();
    void diag_mcdr_read(const Tile& t, uint32_t noc, uint64_t now, uint64_t landed);
    void diag_mcdr_resp(uint32_t tile, uint32_t noc, uint64_t landed);
    void diag_mcdr_mc(const Tile& t, uint32_t noc, uint64_t now, uint64_t sent);
    // the diagnostics' persistent semaphores (Chip::note_diag 8): per Tensix tile, the L1 words above its program's
    // static CB region (where global semaphores live) that a NoC atomic raised (at most kPsemWords a tile), each with
    // its values at the tile's last three DONEs after programs that raised it; three that grow (v0 < v1 < v2) are
    // counted once a word (chan: the last value, addr: the word). A count designed to be set back after its use
    // (one-shot receive counters, a parity's set) never grows so. A count set back only once it reached its wait
    // target can grow so too: the next call's increments come in early, while the core still runs other programs, and
    // show at their DONEs (e.g. a two-stage row all-reduce's parity semaphore: 1, 2, 3 = ring - 1, then the receiver
    // sets it to 0; the k + 4th share is held back by the program order). Such a growth is held
    // (pend) until the word's values fall (a set back seen at a DONE: `bound` = the largest value a fall came from):
    // if it stayed within that bound it is diagnostic 9 (bounded: not an alarm, once a word), else 8; a growth after a
    // fall is judged at once against the bound. A growth never followed by a fall (the count never set back) is
    // counted as 8 when read (diag_psem_pending: the run may still go on). ORRERY_DIAG_PSEM=0: off
    struct PsemWord {
        uint32_t addr = 0, v[3] = {0, 0, 0}, n = 0;
        bool touched = false, noted = false;
        bool fell = false, pend = false, bounded = false;
        uint32_t bound = 0, pend_top = 0;
        Chip::DiagFirst pend_first;
    };
    static constexpr uint32_t kPsemWords = 64;
    bool diag_psem_on_ = true;
    std::vector<std::vector<PsemWord>> psem_;
    // a word's owners: the L1 words the program a tile was last given takes as
    // arguments (the launcher's marker payload ranges, hi 0xFFFFFFFF: orrery.launch.psem_arg_ranges), and those
    // of the program running there, latched at its go (the next program's payload ranges may come ahead of this one's
    // DONE). A word's values are taken only at the DONEs of programs that take it as an argument (or of every program
    // when no launch gave any: a launcher without the markers): a receiver's increments from chips ahead
    // land while other programs run on the core and looked at their DONEs like a count never set back
    std::vector<std::vector<uint32_t>> psem_own_, psem_cur_;
    bool psem_marked_ = false;
    void psem_own_add_(uint32_t tile, uint32_t word);
    std::mutex psem_mu_;
    void diag_psem_atomic(uint32_t coord, uint64_t addr);
    void diag_psem_done(uint32_t tile);
    void diag_psem_fall(uint32_t tile, PsemWord& w);

  public:
    // The growths of diagnostic 8 still held (no fall of the word's values seen yet), as of now: their count, and the
    // earliest one's event in *first (when non-null and the count is not 0). orrery_diag adds them to 8's count.
    uint64_t diag_psem_pending(Chip::DiagFirst* first);

  private:
    std::vector<CbRegion> diag_cbs_;
    std::vector<uint8_t> diag_running_;
    bool diag_host_ = false, diag_cb_on_ = true;
    void diag_cb_region(uint32_t tile);
    void diag_cb_write(uint32_t tile, uint32_t addr, uint32_t n);
    std::vector<std::pair<uint32_t, uint32_t>> readonly_;
    bool running_ = false;  // (in Sim::run's loop: a write then into a read-only range is a check failure)
    std::vector<uint8_t> pending_tile_change_;
    int trace_tile_ = -1;
    // A thread's run goes on past an instruction pushed ahead of its turn, at that push's time, when the event it would
    // make for it there is the tile's earliest and may run then (speed only, the same values; ORRERY_TT_CONT=0: off)
    bool tt_cont_ = true;
    bool run_ahead_ = true;     // private Tensix instructions issue ahead (ORRERY_TT_AHEAD=0: off)  // ORRERY_TT_TRACE=<tile>: print that tile's Tensix instructions as they issue

    void push(uint64_t t, uint32_t kind, uint32_t id);
    void push_tb(uint64_t t, uint32_t kind, uint32_t id);  // (tb_; push itself is the form without)
    uint32_t new_effect();
    void schedule_effect(uint64_t t, uint32_t e);
    void run_hart(uint32_t i);
    void park(uint32_t i, Hart& h);
    void wake(uint32_t i, uint64_t t);
    [[gnu::noinline, gnu::cold]] void loop_load_off(HartInfo& hi, uint32_t from);  // (poll_phase)
    [[gnu::noinline, gnu::cold]] void hart_credit(HartInfo& hi, Cls cls, uint64_t t_step);  // (poll_phase)
    void run_thread(uint32_t tile, uint32_t th);
    void apply_effect(uint32_t e);
    void noc_read_copy(Tile& t, uint32_t far, uint64_t far_addr, uint64_t local_addr, uint32_t len);
    void tile_change(uint32_t tile, uint64_t t);  // wake the mailbox-held cores and the blocked Tensix threads of the tile
    void wake_threads(uint32_t tile, uint64_t t);
    // wake_threads' test for a thread: blocked, and (tt_wake_ >= 1) not blocked on a SEMWAIT whose semaphores still
    // hold it. A thread woken there would run at its turn and stall again on that SEMWAIT, with no effect: the stall
    // test reads only tile.sem and sem_max, and every write of those (SEMINIT / SEMPOST / SEMGET's sem_changed, a core's
    // PC buffer write's mmio_written) calls wake_threads in the same step, which asks again; a tile's wakes come in key
    // order, so the thread's time when its wake does come (max(T.t, that time)) is the same as after the futile run,
    // and that run's key is what the waking write's wake gives it when the write comes before it. The futile runs are
    // 83 % of the wakes of a blocked thread in the experts op (moe_experts_256: 1.06 M SEMWAIT stalls a run). Not with
    // order_broken or g0_global_, whose values depend on how the engine interleaves the agents (the yields; 2 checked
    // programs differed with it): there every blocked thread is woken, as with ORRERY_TT_WAKE=0. (A call with its test inside, so that wake_threads' own control flow stays as the PGO profile
    // knows it.)
    // tt_wake_ 2 (the default): also not a thread blocked on an instruction whose stall test on the Src valid bits
    // stays a stall through every write that does not call wake_threads (src_wake_ok): an UNPACR or UNPACR_NOP of Src
    // ab while both banks of ab are valid or pending (src_valid[ab] | pending_valid[ab] == 0b11), or a math instruction
    // (MVMUL, ELW*, GMPOOL / GAPOOL, MOV*2*, TRNSPSRCB: tt_execute's math_src) that needs a Src ab of which no bank is
    // valid and not being given back (src_valid[ab] & ~clearing[ab] == 0). Those tests read only src_valid,
    // pending_valid, clearing and a bank pointer (unpack_bank, matrix_bank), and stall whatever the pointer. The writes
    // that do not call wake_threads (an UNPACR / UNPACR_NOP / SETDVALID, private and possibly ahead of their turn: they
    // set bits of pending_valid and flip unpack_bank; a math instruction's give-back: it sets bits of clearing and
    // flips matrix_bank) keep both tests a stall; the only writes that set a bit of src_valid & ~clearing or clear a
    // bit of src_valid | pending_valid (the Valid effect: a set moves a bit from pending to src, a clear takes it out
    // of src and clearing; CLEARDVALID) call wake_threads in the same step, which asks again. So the SEMWAIT argument
    // above holds as it is. Otherwise (one bank's bit, an instruction not listed) it is woken. ORRERY_TT_WAKE=1:
    // SEMWAIT only.
    int tt_wake_ = 2;
    [[gnu::always_inline]] bool wake_ok(uint32_t tile, uint32_t th, const Thread& T) {
        if (!T.blocked) return false;
        if (!tt_wake_ || order_broken || g0_global_) return true;
        // (the instruction it stalled on is its FIFO's front until it runs again: kept with the thread when it
        // stalled, not read through the FIFO and the decode table)
        const uint32_t op = T.bk_inst >> 24;
        if (op != TT_OP_SEMWAIT) return src_wake_ok(tile, op, T);
        if (!T.bk_run) return true;
        const uint32_t sel = T.bk_f0, cond = T.bk_f1;
        if (cond != 1 && cond != 2) return true;  // (tt_execute's check fails on it: woken)
        const Tile& tl = *chip.tiles[tile];
        const TtState& s = tts_[tile];
        for (uint32_t m = sel; m; m &= m - 1) {
            const uint32_t k = uint32_t(std::countr_zero(m));
            if (cond == 2 ? tl.sem[k] >= s.sem_max[k] : !tl.sem[k]) return false;  // (it stalls again: as tt_execute)
        }
        return true;
    }
    // (tt_wake_ 2) wake_ok for a thread whose next instruction (word inst, opcode op) is not a SEMWAIT: false when its
    // stall test on the Src valid bits holds whatever the writes that do not wake do (see above)
    [[gnu::always_inline]] bool src_wake_ok(uint32_t tile, uint32_t op, const Thread& T) {
        uint32_t need;  // the Srcs (bit ab) a math instruction waits for
        switch (op) {
            case TT_OP_UNPACR: case TT_OP_UNPACR_NOP: need = 0; break;
            case TT_OP_MVMUL: case TT_OP_ELWADD: case TT_OP_ELWSUB: case TT_OP_ELWMUL: case TT_OP_GMPOOL:
            case TT_OP_GAPOOL:
                need = 3;
                break;
            case TT_OP_MOVA2D: need = 1; break;
            case TT_OP_MOVB2D: case TT_OP_TRNSPSRCB: case TT_OP_MOVB2A: need = 2; break;
            default: return true;
        }
        if (tt_wake_ < 2) return true;
        if (!T.bk_run) return true;  // (tt_execute stops on it: woken)
        const TtState& s = tts_[tile];
        if (!need) {
            const uint32_t ab = T.bk_f0;
            if (ab > 1 || (op == TT_OP_UNPACR ? T.bk_f1 == 0 : T.bk_f1 != 1)) return true;  // (tt_execute's checks)
            return ((s.src_valid[ab] | s.pending_valid[ab]) & 3u) != 3u;
        }
        for (uint32_t ab = 0; ab < 2; ab++)
            if (((need >> ab) & 1) && !(s.src_valid[ab] & ~s.clearing[ab] & 3u)) return false;
        return true;
    }
    void wake_stalled(uint32_t tile, uint64_t t);  // the cores held on a mailbox (list 3)
    void sem_changed(uint32_t tile, uint64_t t);
    // the cores held on thread th: each whose hold ends at a time known now goes on then (held_ready)
    void recheck_held(uint32_t tile, uint32_t th);
    uint64_t held_ready(uint32_t tile, uint32_t th, uint32_t i);  // ~0ull: not known yet
    // Tensix back end
    enum class TtRes { Issued, Stall, Wait };
    uint32_t tcfg_field(Tile& tile, TtState& s, uint32_t th, const char* name);
    uint32_t tcfg_field(Tile& tile, TtState& s, uint32_t th, const CfgField* f);
    // A Tensix instruction word decoded once (a kernel repeats few words many times: MVMULs, UNPACRs, PACRs): its unit
    // (unit_raw: unit_of's, the one run_thread keys the owner by; unit: an unpacker picked by its fields), whether it
    // may issue ahead (tt_private), and the fields the frequent instructions read (f, by opcode: see tt_decoded).
    struct TtDec {
        uint32_t word = ~0u;
        uint8_t ok = 0, unit = 0, unit_raw = 0, priv = 0;
        uint8_t run = 0;  // (ok and the op supported: tt_execute's checks in one)
        const TtOpInfo* op = nullptr;
        uint32_t f[4] = {};
        // (tt_dest_raw: dk 1 an FPU instruction on a Dest block, 2 a pool, 3 an address mode only (MOV*, ZEROACC,
        // SFPLOAD / SFPSTORE), 4 SETRWC, 5 INCRWC; its address mode and dst, SETRWC / INCRWC's rwc_d, rwc_cr, bit_mask)
        uint8_t dk = 0, am = 0, rcr = 0, bm = 0;
        uint16_t dst = 0, rd = 0;
    };
    static constexpr uint32_t kTtDecSlots = 16384;
    std::vector<TtDec> tt_dec_ = std::vector<TtDec>(kTtDecSlots);
    TtDec* tt_dec_p_ = tt_dec_.data();  // (the table in use: the chip's own, or the running thread's, tt_table_use)
    // (a multiplicative hash: moe_experts_256's 659 distinct words miss 3 % of the lookups with an xor-shift hash, ~0
    // with this one). The hit inline, a miss's decode out of line (tt_decode_slot): with the decode in the same body
    // (tt_dest_raw's fields made it longer) clang stopped inlining it into run_thread, +3 % host instructions on the
    // experts op
    [[gnu::always_inline]] const TtDec& tt_decoded(uint32_t inst) {
#if ORRERY_PAR
        TtDec* base = tt_dec_p_;
        if (Hot* p = tl_get(); p && p->owner == this) base = static_cast<TtDec*>(p->ttd);  // (a worker's own: it is written)
        TtDec& d = base[((inst * 0x9E3779B1u) >> 16) & (kTtDecSlots - 1)];
#else
        TtDec& d = tt_dec_p_[((inst * 0x9E3779B1u) >> 16) & (kTtDecSlots - 1)];
#endif
        if (d.word == inst && d.ok) [[likely]] return d;
        return tt_decode_slot(d, inst);
    }
    [[gnu::noinline]] const TtDec& tt_decode_slot(TtDec& d, uint32_t inst);  // (decodes inst into its slot d)
    // (the slot tt_decoded reads for inst, fetched ahead: the table is cold after the chip's last run)
    // An MVMUL word's clear_dvalid as tt_decoded gives it (f[0]; 0 for a word that does not decode), for run_thread's
    // scan of an MVMUL run: with the field's bits 0 that is 0 either way, so the table is read only when they are not
    // (most words of a run differ from the two before them only in other fields; the slot of each was a cold line)
    static uint32_t mvmul_clear_mask() {
        static const uint32_t mask = [] {
            const TtOpInfo* op = tt_op(uint8_t(TT_OP_MVMUL));
            const int i = op ? tt_field_index(op, "clear_dvalid") : -1;
            if (i < 0) return ~0u;  // (no such field: always the table)
            const TtField& f = op->args[i];
            return uint32_t(((1ull << (f.hi - f.lo + 1)) - 1) << f.lo);
        }();
        return mask;
    }
    [[gnu::always_inline]] uint32_t mvmul_clear(uint32_t w) {
        const uint32_t mask = mvmul_clear_mask();
        return (w & mask) ? tt_decoded(w).f[0] : 0;
    }
    // (the scan's fast part, before run_thread's loop: from 1, the words that are MVMULs with clear_dvalid's bits 0,
    // whose clear_dvalid is 0 either way, as the loop finds word by word; it stops at the first other one, which the
    // loop then looks at. A call: run_thread's own control flow stays as its PGO profile knows it)
    // (its first part, 8 words at a time: from k, while each word is an MVMUL with clear_dvalid's bits 0, the ring's
    // words in two vectors of 4 where they do not wrap, one at a time across its end; it stops at the 8 holding the
    // first other word, from which mvmul_scan's loop goes on one by one: the same k. A scan ran 56 words on the
    // average (the PGO profile's counts: 140 M words in 2.5 M scans); speed only)
    [[gnu::always_inline]] static uint32_t mvmul_scan8(const uint32_t* d, uint32_t m, uint32_t h, uint32_t k,
                                                       uint32_t limit, uint32_t mask) {
        typedef uint32_t v4 __attribute__((ext_vector_type(4)));
        const v4 op = uint32_t(TT_OP_MVMUL), mk = mask;
        while (k + 8 <= limit) {
            const uint32_t i = (h + k) & m;
            if (i + 8 <= m + 1) [[likely]] {
                v4 a, b;
                memcpy(&a, d + i, sizeof(a));
                memcpy(&b, d + i + 4, sizeof(b));
                if (__builtin_reduce_or(((a >> 24) != op) | ((a & mk) != 0) | ((b >> 24) != op) | ((b & mk) != 0))) break;
                k += 8;
            } else {
                const uint32_t w = d[i];
                if (((w >> 24) != uint32_t(TT_OP_MVMUL)) | ((w & mask) != 0)) break;
                k++;
            }
        }
        return k;
    }
    [[gnu::always_inline]] static uint32_t mvmul_scan(const ::orrery::Ring<uint32_t>& f, uint32_t limit) {
        const uint32_t mask = mvmul_clear_mask();
        if (mask == ~0u) [[unlikely]]
            return 1;
        const uint32_t* d = f.b.data();
        const uint32_t m = f.m, h = f.h;
        uint32_t k = mvmul_scan8(d, m, h, 1, limit, mask);
        while (k < limit) {
            const uint32_t w = d[(h + k) & m];
            if (((w >> 24) != uint32_t(TT_OP_MVMUL)) | ((w & mask) != 0)) break;
            k++;
        }
        return k;
    }
    // (run_thread's stall: the instruction wake_ok asks about, kept with the thread)
    [[gnu::always_inline]] static void block_note(Thread& T, uint32_t inst, const TtDec& d) {
        T.bk_inst = inst, T.bk_run = d.run, T.bk_f0 = d.f[0], T.bk_f1 = d.f[1];
    }
    void tt_prefetch(uint32_t inst) const {
        __builtin_prefetch(&tt_dec_p_[((inst * 0x9E3779B1u) >> 16) & (kTtDecSlots - 1)]);
    }
    TtRes tt_execute(Tile& tile, TtState& s, uint32_t th, uint32_t inst, const TtDec& d, uint64_t t, uint64_t* done);
    // tt_dest_raw: the Dest row block an FPU instruction writes (-1: not one), and the counters after it issued
    int32_t dest_block(Tile& tile, TtState& s, uint32_t th, const TtDec& d);
    void dest_after(Tile& tile, TtState& s, uint32_t th, const TtDec& d, uint64_t start);
    // run_thread's MVMUL run under tt_dest_raw (see there)
    // tt_execute's PACR at the FIFO's head with more PACRs of its push behind it: all but the last of the run issue
    // here, each as tt_execute's issue and run_thread take it one by one (the packer's start, end and done time, the
    // issue start, the unit's owner, the FIFO pop with its expander step, the counts, the thread's time and last
    // done), and the thread's time for the last is returned (t when there is no run). Only where run_thread's loop
    // would take the next one with nothing else in between: a plain run (no tt_scale / chip_jitter step, no trace),
    // private instructions issuing ahead (run_ahead_), not the math thread under the Dest model; a PACR changes nothing
    // the next one reads but the packer's time (its cost: tt_cost and the config's Dest read width, which no PACR
    // writes). ORRERY_PACK_RUN=0: one by one. (A call in tt_execute's PACR case, so that tt_execute's own
    // control flow stays as the PGO profile knows it)
    bool pack_run_ = true;
    uint64_t pack_run(Tile& tile, TtState& s, uint32_t th, uint64_t t, uint64_t cost_at_least, uint32_t q100 = 0);
    // (tt_pack_out_bytes_per_cycle) a PACR's time in hundredths of a cycle from the packer's config, and the whole
    // cycles of the next PACR with the fraction carried
    uint32_t pack_q100(Tile& tile, TtState& s, uint32_t th);
    // (a PACR: tt_pack_out_bytes_per_cycle on, q its hundredths of a cycle and no whole-cycle floor; off, at_least)
    uint64_t pack_model(Tile& tile, TtState& s, uint32_t th, uint64_t at_least, uint32_t& q) {
        if (!tm.tt_pack_out_bytes_per_cycle) [[likely]]
            return at_least;
        q = pack_q100(tile, s, th);
        return 0;
    }
    static uint64_t pack_head(TtState& s, uint32_t q, uint64_t at_least) { return q ? pack_carry(s, q) : at_least; }
    static uint32_t pack_carry(TtState& s, uint32_t q100) {
        const uint32_t a = s.pack_frac + q100;
        s.pack_frac = a % 100;
        return a / 100;
    }
    // run_thread's MVMUL run of k (the Dest model off), in closed form: each MVMUL starts at max(the thread's time, the
    // Matrix Unit's free); after the first, that is the one before's start + max(tt_issue, cost) (the thread's time is
    // its start + tt_issue, the unit's its start + cost), so the starts are s0 + i x step and the run's end values
    // follow from the last (the same values as the loop one by one, without its chain of max a step). *tt, *uf, *ld,
    // *start, *pre: as the run's loop (*pre: the thread's time before the last one)
    [[gnu::always_inline]] static void mvmul_run(TensixFront::Thr& T, uint32_t k, uint64_t cost, uint64_t issue,
                                                 uint64_t* tt, uint64_t* uf, uint64_t* ld, uint64_t* start,
                                                 uint64_t* pre) {
        const uint64_t s0 = std::max(*tt, *uf), step = std::max(issue, cost), sl = s0 + uint64_t(k - 1) * step;
        T.ahead.push_seq(s0, step, k);
        *pre = k > 1 ? sl - step + issue : *tt;
        *start = sl, *uf = sl + cost, *ld = std::max(*ld, sl + cost), *tt = sl + issue;
    }
    // rv_mmio_use: a stepped MMIO load's result ready that many cycles after the core's release (a call with its test
    // inside: the stepping's own control flow stays as the PGO profile knows it)
    [[gnu::always_inline]] void mmio_use(Hart& h, uint64_t t) {
        if (tm.rv_mmio_use && h.pipe && h.cls == Cls::LoadMmio) [[unlikely]]
            mmio_use_(h, t);
    }
    void mmio_use_(Hart& h, uint64_t t);
    // the MVMUL run's unit done time, as tt_execute sets it one by one (the ends only grow, so the last end's): a
    // STALLWAIT on the math unit waits until then. The closed-form run (the Dest model off) sets it here: left at the
    // run's first instruction's, such a wait could pass up to tt_done_math (12) cycles early (with the model on,
    // dest_run set it already: the same value again)
    [[gnu::always_inline]] void mvmul_done(TtState& s, uint32_t u, uint64_t uf) {
        if (const uint32_t dl = mvmul_dl(u)) s.unit_done[u] = std::max(s.unit_done[u], uf + dl);
    }
    // the done latency of an MVMUL (tt_done_isa when set, else the unit's tt_done_*) and of opcode op on unit u
    [[gnu::always_inline]] uint32_t mvmul_dl(uint32_t u) const {
        return tm.tt_done_isa && u == U_MATH ? tm.tt_done_isa : unit_dl_[u];
    }
    [[gnu::always_inline]] uint32_t op_dl(uint32_t u, uint32_t op) const {
        if (tm.tt_done_isa && u == U_MATH) [[unlikely]]
            return isa_dl(op);
        return unit_dl_[u];
    }
    uint32_t isa_dl(uint32_t op) const;
    // run_thread's MVMUL run while the expander still has instructions to move (a MOP, a REPLAY's playback): one by
    // one, the expander keeps the FIFO full, and each MVMUL's pop gives one place that frontend_step fills at once (at
    // most one word moves in; the steps that move none, a NOP, a skipped MOP step, a REPLAY taken in, go on until one
    // does or the expander is done), at that MVMUL's issue time. Nothing it moves in is ahead of the run (the words go
    // to the back), and after the run's k pops the k places filled at once take the same words, in the same order,
    // into the same raw runs (mvmul_refill, before the run's raw count goes down, as one by one); the times it keeps,
    // the MOP's and the expander's idle times, are those of the pop whose step saw them go idle. (Speed only;
    // moe_experts_256: 1.02 M of its 1.08 M MVMULs issued one by one go so, under a MOP.)
    // (as a "not": run_thread's condition keeps the shape its PGO profile hashes, a `!expanding`)
    [[gnu::always_inline]] static bool mvmul_front_busy(const TensixFront& F, uint32_t th) {
        return F.expanding(th) && F.th_[th].fifo.size() != kTtFifoSize - 1;
    }
    [[gnu::always_inline]] static void mvmul_refill(TensixFront& F, uint32_t th, uint32_t k) {
        if (!F.expanding(th)) [[likely]]
            return;
        mvmul_refill_(F, th, k);
    }
    static void mvmul_refill_(TensixFront& F, uint32_t th, uint32_t k);
    void dest_batch(Tile& t, TtState& s, uint32_t th, uint32_t k, uint64_t cost, uint64_t* tt, uint64_t* uf,
                    uint64_t* ld, uint64_t* start, uint64_t* pre);
    bool dest_period_ = true;  // (dest_batch's periodic runs, ORRERY_DEST_PERIOD)
    // tt_dest_raw's steps in run_thread and tt_execute, each a call with its test inside: the two functions' own control
    // flow stays as the PGO profile knows it (a function whose control flow changed loses its profile; with the tests
    // in their bodies the experts op took +2-3 % host instructions with the model off). dest_run: the MVMUL run of k
    // (dest_batch and the unit's done time) when the model is on
    // for this thread, returning k, else 0; dest_note: dest_after; dest_wait_of: when the instruction's Dest block may
    // be written again (0: no wait)
    [[gnu::always_inline]] uint32_t dest_run(Tile& t, TtState& s, uint32_t th, uint32_t u, uint32_t k, uint64_t cost,
                                             uint64_t* tt, uint64_t* uf, uint64_t* ld, uint64_t* start, uint64_t* pre) {
        if (!tm.tt_dest_raw || th != 1) [[likely]]
            return 0;
        dest_batch(t, s, th, k, cost, tt, uf, ld, start, pre);
        // (issue's unit_done, as each MVMUL's issue one by one: the ends only grow)
        if (const uint32_t dl = mvmul_dl(u)) s.unit_done[u] = std::max(s.unit_done[u], *uf + dl);
        return k;
    }
    [[gnu::always_inline]] void dest_note(Tile& t, TtState& s, uint32_t th, const TtDec& d, uint64_t start) {
        if (tm.tt_dest_raw && th == 1) [[unlikely]]
            dest_after(t, s, th, d, start);
    }
    [[gnu::always_inline]] uint64_t dest_wait_of(Tile& t, TtState& s, uint32_t th, const TtDec& d, uint32_t op) {
        if (tm.tt_dest_raw && th == 1) [[unlikely]]
            return dest_wait_slow(t, s, th, d, op);
        return 0;
    }
    uint64_t dest_wait_slow(Tile& t, TtState& s, uint32_t th, const TtDec& d, uint32_t op);

public:
    struct DestAm {  // (tt_dest_raw) an address mode's Dest fields
        uint32_t incr = 0;
        bool cr = false, clr = false, c2cr = false;
    };
    // (tt_dest_raw) dest_batch's plan of a periodic MVMUL run (from its words, its address modes' fields, the Dest
    // counters at its start and the Dest offset mod 8; never from times): the period P of the words, after which the
    // counters are back; the words repeated to TL (the largest multiple of P up to kDestTile); each position's Dest block
    // less the offset's multiple-of-8 part (rb: (rwc + dst + off mod 8) mod 1024 / 8; the block is rb + off / 8, mod
    // 128) and the counters before it; the address modes read (used) and their fields; the smallest distance between two
    // uses of a block in the endless repetition (g); the distinct blocks in the order of their first use (db, dfp)
    static constexpr uint32_t kDestPmax = 64, kDestTile = 128;

private:
    struct DestPlan {
        uint32_t P = 0, TL = 0, r0 = 0, c0 = 0, o7 = 0, g = 0, nd = 0, used = 0;
        DestAm am[8];
        // (the used address modes' register words, when each has its four fields in one register: equal words, equal
        // fields; amr: the register's index, with bit 31 for the thread's config, ~0: read the fields)
        uint32_t amr[8], amw[8];
        uint32_t tw[kDestTile];
        uint8_t rb[kDestPmax], db[kDestPmax], dfp[kDestPmax];
        uint16_t rw[kDestPmax], cr[kDestPmax];
    };

private:
    DestAm dest_am(Tile& tile, TtState& s, uint32_t th, uint32_t am);
    bool dest_am_same(Tile& t, TtState& s, uint32_t th, const DestPlan& pl);
    bool dest_plan_run(Tile& t, TtState& s, uint32_t th, uint32_t k, uint64_t cost, uint32_t off, uint64_t* tt,
                       uint64_t* uf, uint64_t* ld, uint64_t* start, uint64_t* pre);
    uint32_t hops(uint32_t noc, uint32_t from, uint32_t to) const;
    __attribute__((noinline)) uint64_t dram_frac_busy(uint32_t ch, uint64_t start, uint32_t len, uint32_t bpc,
                                                      uint32_t min_cycles);
    int dram_row_hit(uint32_t ch, uint64_t addr, uint64_t t) const;  // (dram_bank_n: 1 a hit on the open row, 0 not)
    [[gnu::noinline]] uint32_t read_min_cycles(uint32_t len) const;
    uint64_t dram_serve(uint32_t ch, uint64_t t, uint32_t len, uint32_t min_cycles = 0, bool write = false, bool dma = false,
                        uint64_t addr = ~0ull);

public:
    // the DRISC log's spill file (drisc_log_ above). Here, after every other member: placed with drisc_log_, their 88
    // bytes (the mutex 64 on macOS) move the members after them, and Sim::run_hart's block loop (rv32_run_step
    // inlined, arm64) keeps its instruction count k and budget in the stack, not in registers (speed only)
    uint32_t drisc_chunk_ = 4096;     // records a spilled chunk (128 KB; a test sets it small)
    int drisc_fd_ = -1;               // the spill file (created at the first spill under $TMPDIR, unlinked at once)
    uint64_t drisc_off_ = 0;          // its end
    std::mutex drisc_mu_;             // (tiles of one chip spill from their own turns, the tile groups in parallel)
    // (prefetch_next: each core's pc where its last run ended, and the instruction cache's geometry by core kind
    // (Timing: rv_ic_*, hart_config's) and the predictor's index mask (mode 3, one way), from the timing: the lines a
    // core's run reads first in its cache's and predictor's arrays, asked for ahead; a hint only, speed only)
    std::vector<uint32_t> rpc_;
    struct PfIc {
        uint32_t shift = 0, mask = 0, ways = 0;  // (mask 0: no prefetch)
    } pf_ic_[5];
    uint32_t pf_bp_mask_ = 0;
    bool pf_rpc_ = false;  // (either of them: rpc_ kept and read; a timing with neither pays nothing)
    // (the dispatch's note of a core's pc after its run, its test in a call of its own: run_tb's dispatch keeps the
    // control flow its PGO profile has)
    [[gnu::always_inline]] void note_pc(uint32_t id) {
        if (pf_rpc_) rpc_[id] = chip.tiles[id / 5]->hart[id % 5].pc;
    }
};

#if ORRERY_PAR
#if defined(__APPLE__) && defined(__aarch64__)
extern unsigned long g_hot_key;  // (sim.cpp: a pthread key; Darwin's TSD slots are indexed by key)
[[gnu::always_inline]] inline Sim::Hot* Sim::tl_get() {
    uintptr_t b;
    asm("mrs %0, tpidrro_el0" : "=r"(b));  // (not volatile: the same value all the thread long, so it may be shared)
    return reinterpret_cast<Hot**>(b & ~uintptr_t(7))[g_hot_key];
}
#else
extern thread_local Sim::Hot* g_tl_hot;
[[gnu::always_inline]] inline Sim::Hot* Sim::tl_get() { return g_tl_hot; }
#endif
#endif

// Shared images for host write blobs (host.cpp), process-wide.
uint32_t host_image_add(const uint8_t* p, uint32_t n);
void host_images_clear();
size_t host_image_size(uint32_t id);
// A host write blob's record for an L1 write to any core at the program's go (its tile | kHostAnyTile): written with the
// DRAM writes (host_blob_filter's `dram`, HostBlobIndex::dram), not with the program's cores' own records (those at each
// core's go offset only: a core outside the program has none). orrery.fill's picks in an L1-interleaved tensor.
constexpr uint32_t kHostAnyTile = 0x20000000u;
// A host write blob's records for the tiles marked in `want` (by tile index) only.
std::vector<uint8_t> host_blob_filter(const std::vector<uint8_t>& blob, const std::vector<uint8_t>& want, bool dram = false);
// A host write blob's records by tile (offsets into the blob, in the blob's order), for host_blob_filter_one: a
// dispatcher takes one tile's part of a program's pre blob each time a core finishes, which parsing the whole blob
// each time made a cost of tiles x blob per program.
struct HostBlobIndex {
    std::vector<std::vector<uint32_t>> ranges;               // per tile: the offsets of its payload ranges
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> recs;  // per tile: its writes' records (offset, bytes)
    std::vector<std::pair<uint32_t, uint32_t>> dram;              // the DRAM writes' records (and kHostAnyTile's)
    bool built = false;
    void build(const std::vector<uint8_t>& blob, size_t tiles);
};
// host_blob_filter(blob, want, dram) from the blob's index (the same bytes), and with only `tile` marked
std::vector<uint8_t> host_blob_filter(const std::vector<uint8_t>& blob, const HostBlobIndex& idx,
                                      const std::vector<uint8_t>& want, bool dram = false);
std::vector<uint8_t> host_blob_filter_one(const std::vector<uint8_t>& blob, const HostBlobIndex& idx, uint32_t tile);

}  // namespace orrery
