"""The dispatcher's kernel config ring in a trace (tt-metal's SimpleTraceAllocator) and the gaps its stalls leave.

When a trace is captured, tt-metal places each program's config on the worker cores' kernel config ring: its non-binary
part (runtime args, CB configs, semaphores; short-lived, placed from the top) and its binary (kept for the program's
next launch when it fits, Belady-like eviction).  A placement that overlaps the region of a program still within the
last few launches makes the dispatcher wait, in the trace's command stream, for that program to finish before it
writes ("stall"); waiting for the program right before leaves a gap of the whole write.

`simulate` is a port of `allocate_trace_programs_on_subdevice` (Tensix only; cross-node DFB programs not modelled).  On
GLM-5.3-Flash decode traces with the allocator's choices logged it makes the logged choice at every node of every trace
(695 / 695 nodes of a profiled verify step, 1,028 - 1,037 / the same of speculative decode steps) and, re-run at a larger
ring, the choices logged at that ring.

`GapModel`: a program that waits for the program `ago` before it starts W after that one ends, less the programs in
between (their kernel time + the floor gap each); W of a kernel set is its gap when it waited for the previous program
in a calibration profile, else floor + binary / rate.

Trace format (the compact JSON `load_traces` reads, gzipped or not): per node `pid`
(program id: the same program launched again keeps its binary), `nb` / `bin` (non-binary / binary bytes a core),
`workers`, `kernels` (a name for the kernel set), and the logged choice (`stall_first`, `stall_before`, `sync_ago`,
`send_binary`).
"""

from __future__ import annotations

import gzip
import json
import statistics
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

LAUNCH_ENTRIES = 8  # dev_msgs::launch_msg_buffer_num_entries (tt-metal; RuntimeSpec.launch_entries)
MAX_QUEUED = LAUNCH_ENTRIES - 1
WRITE_AHEAD = min(LAUNCH_ENTRIES, 7)
NB, BIN = 0, 1


def _f32(x: float) -> float:
    """x rounded to a C++ float (the allocator's costs are floats)."""
    return struct.unpack("f", struct.pack("f", x))[0]


class _Region:
    __slots__ = ("trace_idx", "data_type", "size", "pid")

    def __init__(self, trace_idx, data_type, size, pid):
        self.trace_idx, self.data_type, self.size, self.pid = trace_idx, data_type, size, pid


class _RegionAllocator:
    def __init__(self, ring: int, next_use):
        self.ring = ring
        self.next_use = next_use
        self.maps = [dict(), dict()]
        self.regions: Dict[int, _Region] = {}

    def reset(self):
        self.maps = [dict(), dict()]
        self.regions = {}

    def copy(self) -> "_RegionAllocator":
        c = _RegionAllocator.__new__(_RegionAllocator)
        c.ring, c.next_use = self.ring, self.next_use
        c.maps = [dict(self.maps[0]), dict(self.maps[1])]
        c.regions = {a: _Region(r.trace_idx, r.data_type, r.size, r.pid) for a, r in self.regions.items()}
        return c

    def candidates(self, size, i, top_down):
        """tt-metal's RegionAllocator::candidates (TT_METAL_TRACE_ALLOC_BEAM): the places allocate's own
        walk would consider, each (addr, Belady cost as a C++ float, sync), nothing evicted."""
        out = []
        if size == 0 or size > self.ring:
            return out
        order = sorted(self.regions)

        def evaluate(addr):
            cost = _f32(0)
            sync = None
            for raddr in order:
                r = self.regions[raddr]
                if raddr >= addr + size:
                    break
                if addr < raddr + r.size and raddr < addr + size:
                    if r.trace_idx == i:
                        return
                    nu = self.next_use[r.trace_idx][r.data_type]
                    if nu is not None:
                        cost = _f32(cost + (_f32(1000000000) if nu == i else _f32(_f32(r.size) * _f32(1.0) / _f32(nu - i))))
                    sync = r.trace_idx if sync is None else max(sync, r.trace_idx)
            out.append((addr, cost, sync))

        if top_down:
            top = self.ring - size
            evaluate(top)
            for raddr in reversed(order):
                if raddr < size:
                    break
                a = raddr - size
                if a != top:
                    evaluate(a)
        else:
            a, k = 0, 0
            while a + size <= self.ring:
                evaluate(a)
                if k == len(order):
                    break
                a = order[k] + self.regions[order[k]].size
                k += 1
        return out

    def place_at(self, addr, size, i, dtype, pid):
        """tt-metal's RegionAllocator::place_at: (ok, sync); the regions it overlaps evicted (not this node's own)."""
        if addr + size > self.ring:
            return False, None
        for raddr in sorted(self.regions):
            r = self.regions[raddr]
            if raddr >= addr + size:
                break
            if addr < raddr + r.size and raddr < addr + size and r.trace_idx == i:
                return False, None
        sync = None
        for raddr in list(self.regions):
            r = self.regions[raddr]
            if addr < raddr + r.size and raddr < addr + size:
                sync = _merge(sync, r.trace_idx)
                self.maps[r.data_type].pop(r.pid, None)
                del self.regions[raddr]
        self.regions[addr] = _Region(i, dtype, size, pid)
        return True, sync

    def allocate(self, size, i, dtype, pid, top_down=False):
        if size == 0:
            return None, 0
        if top_down and size > self.ring:
            return None, None
        marked = set()
        best = {"addr": None, "cost": float("inf"), "sync": None}
        order = sorted(self.regions)

        def evaluate(addr):
            cost = _f32(0)
            sync = None
            for raddr in order:
                r = self.regions[raddr]
                if raddr >= addr + size:
                    break
                if addr < raddr + r.size and raddr < addr + size:
                    if r.trace_idx == i:
                        return False
                    nu = self.next_use[r.trace_idx][r.data_type]
                    if nu is not None:
                        if nu == i:
                            cost = _f32(cost + _f32(1000000000))
                        else:
                            cost = _f32(cost + _f32(_f32(r.size) * _f32(1.0) / _f32(nu - i)))
                    elif i - r.trace_idx > LAUNCH_ENTRIES:
                        marked.add(raddr)
                    sync = r.trace_idx if sync is None else max(sync, r.trace_idx)
            if sync is not None and i - sync < WRITE_AHEAD:
                cost = _f32(cost + _f32(100000000) * _f32(1 << (WRITE_AHEAD - (i - sync))))
            if cost < best["cost"]:
                best.update(addr=addr, cost=cost, sync=sync)
            return cost == 0

        if top_down:
            top = self.ring - size
            if not evaluate(top):
                for raddr in reversed(order):
                    if raddr < size:
                        break
                    a = raddr - size
                    if a == top:
                        continue
                    if evaluate(a):
                        break
        else:
            a, k = 0, 0
            while True:
                if a + size > self.ring:
                    break
                if evaluate(a):
                    break
                if k == len(order):
                    break
                a = order[k] + self.regions[order[k]].size
                k += 1
        for raddr in marked:
            r = self.regions.pop(raddr)
            self.maps[r.data_type].pop(r.pid, None)
        if best["addr"] is None:
            return None, None
        ba = best["addr"]
        for raddr in list(self.regions):
            r = self.regions[raddr]
            if ba < raddr + r.size and raddr < ba + size:
                self.maps[r.data_type].pop(r.pid, None)
                del self.regions[raddr]
        self.regions[ba] = _Region(i, dtype, size, pid)
        return best["sync"], ba


def _merge(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


@dataclass(frozen=True)
class Choice:
    stall_first: int
    stall_before: int
    ago: int  # programs back the dispatcher waits for (-1: no wait)
    send_binary: int

    @property
    def stalled(self) -> bool:
        return bool(self.stall_first or self.stall_before)


PLAN_FREE, PLAN_RESET = -1, -2


def plan_binaries(nodes: Sequence[dict], sizes: Sequence[Tuple[int, int]], ring: int, next_use, beam: int) -> List[int]:
    """tt-metal's SimpleTraceAllocator::plan_binaries (TT_METAL_TRACE_ALLOC_BEAM=beam): the binaries'
    places by a beam search over the whole trace (a state: the ring's regions, the launch window, the last stall; its
    cost the bytes written right after a stall on the program 1 / 2 / 3 back, weighted 1 / 0.25 / 0.05, + 512 each), the
    best final state's choices; [] where the device returns no plan."""
    children = min(4, beam)
    # (alloc, window, last_stall, cost)
    states = [(_RegionAllocator(ring, next_use), [], None, 0.0)]
    history: List[List[Tuple[int, int]]] = [[] for _ in nodes]
    for i, n in enumerate(nodes):
        nb, b = sizes[i]
        pid = n["pid"]
        bin_td = next_use[i][BIN] is None
        nxt_states, origin = [], []
        for si, (st_alloc, window, last0, cost0) in enumerate(states):
            base = st_alloc.copy()
            nb_sync, _ = base.allocate(nb, i, NB, pid, top_down=True)
            choices = []  # (alloc, nb_sync, bin_sync, plan, sent)
            if b == 0:
                choices.append((base, nb_sync, None, PLAN_FREE, False))
            elif pid in base.maps[BIN]:
                base.regions[base.maps[BIN][pid]].trace_idx = i
                choices.append((base, nb_sync, None, PLAN_FREE, False))
            else:
                cands = base.candidates(b, i, bin_td)
                if not cands:
                    reset = base.copy()
                    reset.reset()
                    reset.allocate(nb, i, NB, pid, top_down=True)
                    rs, ra = reset.allocate(b, i, BIN, pid, bin_td)
                    if ra is None or not window:
                        return []
                    reset.maps[BIN][pid] = ra
                    last = window[-1]
                    choices.append((reset, _merge(nb_sync, last), _merge(rs, last), PLAN_RESET, True))
                else:
                    def key(c):
                        rec = min(i - c[2], WRITE_AHEAD) if c[2] is not None else WRITE_AHEAD
                        return (-rec, c[1])
                    cands = sorted(cands, key=key)  # (stable, as std::stable_sort)
                    for c in cands[:children]:
                        placed = base.copy()
                        ok, sync = placed.place_at(c[0], b, i, BIN, pid)
                        if not ok:
                            continue
                        placed.maps[BIN][pid] = c[0]
                        choices.append((placed, nb_sync, sync, c[0], True))
                    if not choices:
                        return []
            for alloc_c, nb_s, bin_s, plan, sent in choices:
                w = list(window)
                if len(w) >= MAX_QUEUED:
                    bin_s = _merge(bin_s, w[0])
                last = last0
                cost = cost0
                need_nb = nb_s is not None and (last is None or nb_s > last)
                need_b = bin_s is not None and (last is None or bin_s > last)
                if need_nb or need_b:
                    comb = _merge(nb_s, bin_s)
                    ago = i - comb
                    weight = 1.0 if ago == 1 else 0.25 if ago == 2 else 0.05 if ago == 3 else 0.0
                    cost += weight * ((b if sent else 0) + (nb if need_nb else 0) + 512)
                    last = comb
                w.append(i)
                if len(w) > MAX_QUEUED:
                    w.pop(0)
                nxt_states.append((alloc_c, w, last, cost))
                origin.append((si, plan))
        order = sorted(range(len(nxt_states)), key=lambda k: nxt_states[k][3])[:beam]  # (stable)
        states = [nxt_states[k] for k in order]
        history[i] = [origin[k] for k in order]
    plan = [PLAN_FREE] * len(nodes)
    s = 0
    for i in range(len(nodes) - 1, -1, -1):
        if not history[i]:
            continue
        plan[i] = history[i][s][1]
        s = history[i][s][0]
    return plan


def simulate(nodes: Sequence[dict], ring: int, bin_scale: Optional[Dict[str, float]] = None, beam: int = 0,
             addrs: Optional[list] = None) -> List[Choice]:
    """The allocator's choices for these nodes (pid, nb, bin, kernels) on a ring of `ring` bytes; `bin_scale`: the
    binaries of the kernel sets whose name contains a key scaled by its value (rounded up to 16 bytes). beam > 1: the
    binaries placed by plan_binaries first (tt-metal's TT_METAL_TRACE_ALLOC_BEAM, e.g. 8). addrs: a list to fill with each node's (nb address, binary address)."""
    nxt: Dict[int, int] = {}
    next_use = [[None, None] for _ in nodes]
    for i in range(len(nodes) - 1, -1, -1):
        pid = nodes[i]["pid"]
        if pid in nxt:
            next_use[i][BIN] = nxt[pid]
        nxt[pid] = i
    sizes = []
    for n in nodes:
        b = n["bin"]
        if bin_scale:
            f = scale_of(n.get("kernels", ""), bin_scale)
            if f != 1.0:
                b = int(b * f + 15) // 16 * 16
        sizes.append((n["nb"], b))
    plan = plan_binaries(nodes, sizes, ring, next_use, min(beam, 64)) if beam > 1 else []
    alloc = _RegionAllocator(ring, next_use)
    window: List[int] = []
    last_stall = None
    out: List[Choice] = []
    for i, n in enumerate(nodes):
        pid = n["pid"]
        nb, b = sizes[i]
        nb_sync = bin_sync = None
        rs, nba = alloc.allocate(nb, i, NB, pid, top_down=True)
        nb_sync = _merge(nb_sync, rs)
        cached = True
        a = None
        if b > 0:
            if pid in alloc.maps[BIN]:
                alloc.regions[alloc.maps[BIN][pid]].trace_idx = i
                a = alloc.maps[BIN][pid]
            else:
                cached = False
                td = next_use[i][BIN] is None
                ok = False
                if i < len(plan) and plan[i] >= 0:
                    ok, s = alloc.place_at(plan[i], b, i, BIN, pid)
                    a = plan[i] if ok else None
                if not ok:
                    s, a = alloc.allocate(b, i, BIN, pid, td)
                if a is None:
                    alloc.reset()
                    _, nba = alloc.allocate(nb, i, NB, pid, top_down=True)
                    s, a = alloc.allocate(b, i, BIN, pid, td)
                    if a is None:
                        raise ValueError(f"node {i}: a binary of {b} bytes does not fit a ring of {ring}")
                    bin_sync = _merge(bin_sync, window[-1])
                    nb_sync = _merge(nb_sync, window[-1])
                else:
                    bin_sync = _merge(s, bin_sync)
                alloc.maps[BIN][pid] = a
        if len(window) >= MAX_QUEUED:
            bin_sync = _merge(bin_sync, window[0])
        sf = sb = 0
        ago = -1
        if i == 0:
            sf = 1
        need_nb = nb_sync is not None and (last_stall is None or nb_sync > last_stall)
        need_b = bin_sync is not None and (last_stall is None or bin_sync > last_stall)
        if need_nb or need_b:
            comb = _merge(nb_sync, bin_sync)
            if need_nb:
                sf = 1
            else:
                sb = 1
            last_stall = comb
            ago = i - comb
        out.append(Choice(sf, sb, ago, 0 if cached else 1))
        if addrs is not None:
            addrs.append((nba, a))
        window.append(i)
        if len(window) > MAX_QUEUED:
            window.pop(0)
    return out


def scale_of(kernels: str, scale: Dict[str, float]) -> float:
    """The smallest factor of the keys found in the kernel set's name (1.0 if none)."""
    fs = [f for k, f in scale.items() if k in kernels]
    return min(fs) if fs else 1.0


def logged_choices(nodes: Sequence[dict]) -> List[Choice]:
    return [Choice(n["stall_first"], n["stall_before"], n["sync_ago"] if (n["stall_first"] or n["stall_before"]) else -1,
                   n["send_binary"]) for n in nodes]


@dataclass
class GapModel:
    """W (us) a kernel set takes to be written after a stall on the previous program, and the kernel times used to
    cover a stall on an older one."""

    w_us: Dict[str, float] = field(default_factory=dict)
    dur_us: Dict[str, float] = field(default_factory=dict)
    rate_kb_us: float = 9.2  # binary write rate of a one-group program (KB / us)
    floor_us: float = 0.45  # the gap between programs without a stall
    default_dur_us: float = 5.0  # a kernel set the calibration did not see

    def w(self, node: dict, scale: Optional[Dict[str, float]] = None) -> float:
        k = node.get("kernels", "")
        w = self.w_us.get(k, self.floor_us + node["bin"] / 1024.0 / self.rate_kb_us)
        if scale:
            f = scale_of(k, scale)
            w = self.floor_us + (w - self.floor_us) * f
        return w

    def gaps(self, nodes: Sequence[dict], choices: Sequence[Choice], durs: Optional[Sequence[float]] = None,
             scale: Optional[Dict[str, float]] = None) -> List[float]:
        """The predicted gap before each node (us)."""
        if durs is None:
            durs = [self.dur_us.get(n.get("kernels", ""), self.default_dur_us) for n in nodes]
        out = []
        for i, (n, c) in enumerate(zip(nodes, choices)):
            if i == 0 or not c.stalled or c.ago < 1:
                out.append(self.floor_us)
                continue
            w = self.w(n, scale) if (c.stall_first or c.send_binary) else self.floor_us + 0.3
            cover = sum(durs[j] + self.floor_us for j in range(i - c.ago + 1, i))
            out.append(max(self.floor_us, w - cover))
        return out

    def excess_us(self, nodes, choices, durs=None, scale=None) -> float:
        """The gaps' total beyond the floor (us a step)."""
        return sum(g - self.floor_us for g in self.gaps(nodes, choices, durs, scale))

    @classmethod
    def calibrate(cls, pairs: Iterable[Tuple[Sequence[dict], Sequence[Tuple[str, float, float]]]],
                  floor_us: float = 0.45) -> "GapModel":
        """From traces joined with a profile of the same programs: per node (op, kernel time us, gap us)."""
        W: Dict[str, list] = {}
        D: Dict[str, list] = {}
        rates = []
        for nodes, prof in pairs:
            if len(nodes) != len(prof):
                raise ValueError(f"{len(nodes)} nodes against {len(prof)} profiled programs")
            for i, (n, (_, dur, gap)) in enumerate(zip(nodes, prof)):
                k = n.get("kernels", "")
                D.setdefault(k, []).append(dur)
                if i and (n["stall_first"] or n["stall_before"]) and n["sync_ago"] == 1 and n["send_binary"]:
                    W.setdefault(k, []).append(gap)
                    if gap > floor_us + 0.5:
                        rates.append(n["bin"] / 1024.0 / (gap - floor_us))
        return cls(w_us={k: statistics.median(v) for k, v in W.items()},
                   dur_us={k: statistics.median(v) for k, v in D.items()},
                   rate_kb_us=statistics.median(rates) if rates else 9.2, floor_us=floor_us)


def load_traces(path: str) -> List[dict]:
    """The compact JSON (gzipped or not): [{"name", "nodes": [dict ..], "profile": [(op, dur, gap)] or None}]."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        d = json.load(f)
    fields, ksets = d["fields"], d["kernel_sets"]
    out = []
    for t in d["traces"]:
        nodes = []
        for row in t["nodes"]:
            n = dict(zip(fields, row))
            n["kernels"] = ksets[n["kernels"]]
            nodes.append(n)
        out.append({"name": t["name"], "nodes": nodes, "profile": t.get("profile")})
    return out


@dataclass
class DispatchSpec:
    """A step's dispatch plan for a graph-level step model: the trace's nodes, which graph op each node is (-1:
    none, e.g. a program outside the simulated graph), the gap model, and the ring / binary variant to evaluate.  The
    step model prices the graph once, re-runs the allocator on the nodes (`simulate`), and adds each aligned stalled
    node's gap beyond the floor to its op's gap (then carried across chips); the unaligned nodes' excess is a constant
    added to the step."""

    nodes: List[dict]
    node_op: List[int]
    model: GapModel
    ring: int  # the kernel config ring's bytes (RuntimeSpec.kernel_config_ring_bytes, plus what the model adds)
    bin_scale: Optional[Dict[str, float]] = None
    w_scale: Optional[Dict[str, float]] = None  # W of these kernel sets scaled (default: as bin_scale)
    _cache: Dict[tuple, List[Choice]] = field(default_factory=dict, repr=False)

    def choices(self) -> List[Choice]:
        key = (self.ring, tuple(sorted((self.bin_scale or {}).items())))
        c = self._cache.get(key)
        if c is None:
            c = self._cache[key] = simulate(self.nodes, self.ring, self.bin_scale)
        return c

    def gaps(self, op_dur_us: Optional[Sequence[float]] = None) -> Tuple[Dict[int, float], float, dict]:
        """({graph op: gap beyond the floor, us}, unaligned nodes' excess us, summary).  Node kernel times: the op's
        (op_dur_us, e.g. the graph's first pricing) where aligned, else the model's table."""
        durs = []
        for j, n in enumerate(self.nodes):
            i = self.node_op[j]
            if op_dur_us is not None and i >= 0:
                durs.append(float(op_dur_us[i]))
            else:
                durs.append(self.model.dur_us.get(n.get("kernels", ""), self.model.default_dur_us))
        ch = self.choices()
        g = self.model.gaps(self.nodes, ch, durs, self.w_scale if self.w_scale is not None else self.bin_scale)
        per_op: Dict[int, float] = {}
        extra = 0.0
        for j, x in enumerate(g):
            e = x - self.model.floor_us
            if e <= 0:
                continue
            i = self.node_op[j]
            if i >= 0:
                per_op[i] = per_op.get(i, 0.0) + e
            else:
                extra += e
        summ = {"stalls_prev": sum(1 for c in ch[1:] if c.stalled and c.ago == 1),
                "excess_us": sum(per_op.values()) + extra, "aligned_excess_us": sum(per_op.values()),
                "unaligned_excess_us": extra, "binaries_sent": sum(c.send_binary for c in ch)}
        return per_op, extra, summ
