"""The kernel config ring's stalls for a captured step on orrery: orrery's port of
tt-metal's trace allocator (orrery.dispatch_ring.simulate) run on each chip's programs in the capture's order, and the
write each stalled program then takes (orrery's GapModel), as orrery dispatcher waits (capture.run_sequence's
ring_wait: the program's go no earlier than W after the DONE of the program the stall waits for).

- a program's non-binary bytes (runtime args, semaphores, CBs) and binary bytes: its program_config (
  kernel_text_offset, kernel_text_size); the same program launched again (its pid) keeps its binary;
- the ring: the captured device's own (ring_bytes: the programs' HAL KERNEL_CONFIG address up to the allocator's L1
  unreserved base, which moves with the worker_l1_size the device was opened with: e.g. GLM-5.3-Flash's
  GLM53_KERNEL_CONFIG_EXTRA_KB, vLLM's worker_l1_size, 70,656 bytes at tt-metal's default); ORRERY_RING_BYTES overrides
  it; a capture without the record the constant orrery.ring_model.RING (112,000 - 41,344 plus 24 KB);
- W: orrery's GapModel calibrated on two profiled 32-user GLM-5.3-Flash verify steps on a Blackhole Galaxy with their
  allocator logs (TT_METAL_TRACE_ALLOC_LOG): per kernel set its gap when it waited for the previous
  program (the experts op 10.74, the KDA prepare 5.31, the recurrence 5.21, route_only 4.03, the finish 3.16 us), else
  0.45 us + its binary at 9.2 KB / us; a stall with the binary cached: 0.45 + 0.3 us.
"""

from __future__ import annotations

from .dispatch_ring import Choice, GapModel, simulate

CLK_MHZ = 1350.0
# (the timing values cb_write_cycles reads: dispatch_w_cb's form and its cycles)
CB_KEYS = ("dispatch_w_cb", "dispatch_w_cb_base", "dispatch_w_cb_col", "dispatch_w_cb_row", "dispatch_w_cb_rect",
           "dispatch_w_cb_rect_col", "dispatch_w_cb_rect_row")


def kernel_set(prog) -> str:
    """A program's kernel set as the allocator logs name it (orrery's GapModel keys): its kernels' names, sorted."""
    return "+".join(sorted({k["name"] for k in prog.d["kernels"]}))


def _norm(k: str) -> str:
    return "+".join(sorted(k.split("+")))


def rta_cores(prog) -> int:
    """How many of the program's cores its kernels give runtime args of their own (a non-empty list a core: the
    dispatcher writes them core by core; dispatch_w_rta). Kept on the program object like cb_rects (its kernels' args
    never change once loaded): the approximate mode asked it ~190,000 times a member, and a lazy program parses its json
    again each time once dropped (bundle._PARSED_MAX: ~150 s of a member's wall on a 32-chip decode step)."""
    memo = prog.__dict__.get("_rta_cores_memo")
    if memo is not None:
        return memo
    out = len({c for k in prog.d.get("kernels", []) for c, v in (k.get("runtime_args") or {}).items() if v})
    prog.__dict__["_rta_cores_memo"] = out
    return out


def cb_rects(prog) -> list[tuple[int, int]]:
    """The (columns, rows) extent of each of the program's CB core ranges: its cores with circular buffers grouped by
    their CB config (tt-metal's dispatch writes one multicast of the config to each unique CB core range), each group's
    bounding rectangle in logical cores; [] for a program without CBs (dispatch_w_cb). Kept on the program object (its
    CB table never changes once loaded): the approximate mode asked it ~190,000 times a member, each a json.dumps of
    every CB core's config (~25 % of such a member's wall)."""
    memo = prog.__dict__.get("_cb_rects_memo")
    if memo is not None:
        return list(memo)
    import json  # noqa: PLC0415

    groups: dict[str, list[tuple[int, int]]] = {}
    for c, v in (prog.d.get("circular_buffers") or {}).items():
        if v:
            x, y = (int(t) for t in c.split(","))
            groups.setdefault(json.dumps(v, sort_keys=True), []).append((x, y))
    out = []
    for cs in groups.values():
        xs, ys = [c[0] for c in cs], [c[1] for c in cs]
        out.append((max(xs) - min(xs) + 1, max(ys) - min(ys) + 1))
    out = sorted(out)
    prog.__dict__["_cb_rects_memo"] = tuple(out)
    return list(out)


def _core_rects(cores) -> list[tuple[int, int, int, int]]:
    """Cores as rectangles (x0, y0, x1, y1): each row's runs of consecutive x, then a run repeating on consecutive rows
    merged (how a program hands a scattered core set to tt-metal in practice, e.g. GLM-5.3-Flash's core_rects)."""
    rows: dict[int, list[int]] = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    runs: dict[tuple[int, int], list[int]] = {}
    for y, xs in rows.items():
        xs = sorted(set(xs))
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
                j += 1
            runs.setdefault((xs[i], xs[j]), []).append(y)
            i = j + 1
    out = []
    for (x0, x1), ys in sorted(runs.items(), key=lambda kv: (min(kv[1]), kv[0])):
        ys = sorted(ys)
        i = 0
        while i < len(ys):
            j = i
            while j + 1 < len(ys) and ys[j + 1] == ys[j] + 1:
                j += 1
            out.append((x0, ys[i], x1, ys[j]))
            i = j + 1
    return out


def _r_and(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 <= x1 and y0 <= y1 else None


def _r_minus(a, b) -> list:
    """tt-metal's CoreRangeSet::subtract of one range from another: left and right at full height, then the bottom and
    the top within the overlap's columns."""
    i = _r_and(a, b)
    if i is None:
        return [a]
    out = []
    if a[0] < i[0]:
        out.append((a[0], a[1], i[0] - 1, a[3]))
    if a[2] > i[2]:
        out.append((i[2] + 1, a[1], a[2], a[3]))
    if a[1] < i[1]:
        out.append((max(a[0], i[0]), a[1], min(a[2], i[2]), i[1] - 1))
    if a[3] > i[3]:
        out.append((max(a[0], i[0]), i[3] + 1, min(a[2], i[2]), a[3]))
    return out


def unique_cb_ranges(cb_ranges: list[list[tuple]]) -> list[tuple]:
    """tt-metal's ProgramImpl::circular_buffers_unique_coreranges: every CB's ranges in the CBs' order, duplicates
    dropped; while two overlap, the first overlapping pair is replaced by A minus B, B minus A and A and B (appended)
    and the scan restarts (the dispatcher multicasts the CB config to each resulting range)."""
    res: list[tuple] = []
    for rs in cb_ranges:
        for r in rs:
            if r not in res:
                res.append(r)
    i = 0
    while i < len(res):
        j = i + 1
        while j < len(res) and _r_and(res[i], res[j]) is None:
            j += 1
        if j == len(res):
            i += 1
            continue
        a, b = res[i], res[j]
        del res[j]
        del res[i]
        res += _r_minus(a, b) + _r_minus(b, a) + [_r_and(a, b)]
        i = 0
    return res


def cb_ranges(prog) -> list[tuple[int, int, int, int]]:
    """dispatch_w_cb 2: the core ranges (x0, y0, x1, y1, logical) the dispatcher sends the program's CB config to, one
    multicast each. The program dump's cb_config_ranges when the capture has them (tt-metal's own list); else inferred
    from the per-core CB configs: a CB = the cores with the same (index, address, size, page size, format), its
    ranges _core_rects of them, the CBs in creation order (each core lists its CBs in that order; ties: fewer cores,
    then address, then index), then unique_cb_ranges. The inference cannot tell one CB on many cores (which tt-metal
    splits against the others) from per-set copies of one CB at one address (which it does not split), nor a CB given
    one range a core (CoreRange(c, c)) from its merged rectangles. Kept on the
    program object like cb_rects."""
    memo = prog.__dict__.get("_cb_ranges_memo")
    if memo is not None:
        return list(memo)
    out = _cb_ranges(prog)
    prog.__dict__["_cb_ranges_memo"] = tuple(out)
    return list(out)


def _cb_ranges(prog) -> list[tuple[int, int, int, int]]:
    got = prog.d.get("cb_config_ranges")
    if got is not None:
        return [tuple(int(t) for t in str(r).split(",")) for r in got]
    objs: dict[tuple, list[tuple[int, int]]] = {}
    lists = []
    for c, v in (prog.d.get("circular_buffers") or {}).items():
        if not v:
            continue
        x, y = (int(t) for t in c.split(","))
        lst = []
        for cb in v:
            k = (cb["index"], cb["address"], cb["size"], cb.get("page_size"), cb.get("data_format"))
            objs.setdefault(k, []).append((x, y))
            if k not in lst:
                lst.append(k)
        lists.append(lst)
    if not objs:
        return []
    import heapq  # noqa: PLC0415

    succ: dict[tuple, set] = {k: set() for k in objs}
    indeg = dict.fromkeys(objs, 0)
    for lst in lists:
        for a, b in zip(lst, lst[1:]):
            if b not in succ[a]:
                succ[a].add(b)
                indeg[b] += 1
    first = {k: i for i, k in enumerate(objs)}
    h = [(len(objs[k]), k[1], k[0], first[k], k) for k in objs if indeg[k] == 0]
    heapq.heapify(h)
    order = []
    while h:
        k = heapq.heappop(h)[-1]
        order.append(k)
        for b in succ[k]:
            indeg[b] -= 1
            if indeg[b] == 0:
                heapq.heappush(h, (len(objs[b]), b[1], b[0], first[b], b))
    order += [k for k in objs if k not in order]  # (a cycle: per-core orders that disagree; keep the rest as listed)
    return unique_cb_ranges([_core_rects(objs[k]) for k in order])


def cb_write_cycles(prog, timing: dict) -> int:
    """dispatch_w_cb: the dispatcher's more cycles for a program's CB config; 0 without CBs or with dispatch_w_cb off.
    1: dispatch_w_cb_base + the largest of dispatch_w_cb_col x columns +
    dispatch_w_cb_row x rows over its CB core ranges (each config group's bounding rectangle; the farthest decides).
    2: the multicasts to cb_ranges one by one: the largest range as in 1, each other range
    dispatch_w_cb_rect + dispatch_w_cb_rect_col x columns + dispatch_w_cb_rect_row x rows (tt-metal's dispatcher sends
    one multicast a range: 60 one-core ranges 24.3 us, 5 rows of 12 x 1 3.5 us, one 12 x 10 range 1.65 us)."""
    form = int(timing.get("dispatch_w_cb", 0))
    if not form:
        return 0
    col, row = int(timing.get("dispatch_w_cb_col", 36)), int(timing.get("dispatch_w_cb_row", 18))
    base = int(timing.get("dispatch_w_cb_base", 351))
    if form == 1:
        rects = cb_rects(prog)
        if not rects:
            return 0
        return base + max(col * c + row * r for c, r in rects)
    rs = cb_ranges(prog)
    if not rs:
        return 0
    dims = [(r[2] - r[0] + 1, r[3] - r[1] + 1) for r in rs]
    big = max(range(len(dims)), key=lambda i: col * dims[i][0] + row * dims[i][1])
    rect, rcol = int(timing.get("dispatch_w_cb_rect", 515)), int(timing.get("dispatch_w_cb_rect_col", 12))
    rrow = int(timing.get("dispatch_w_cb_rect_row", 0))
    return (base + col * dims[big][0] + row * dims[big][1]
            + sum(rect + rcol * c + rrow * r for i, (c, r) in enumerate(dims) if i != big))


def write_cycles(prog, timing: dict) -> tuple[int, int]:
    """The dispatcher's write time of a program's config, cycles: (the preload's dispatch_w_base + dispatch_w_core x
    (cores - 1) + dispatch_w_group x (kernel groups - 1), capi.cpp pre_cycles; the binary's part when it is sent,
    dispatch_w_bin_kb cycles a KB of program_config's kernel_text_size: +0.75 us for 24 KB on the device)."""
    groups = prog.groups()
    cores = len({c for g in groups for c in g["core_list"]})
    if int(timing.get("dispatch_w_rta", 0)):  # (dispatch_w_rta: the per-core term for the cores with own runtime args)
        cores = rta_cores(prog)
    pre = (int(timing.get("dispatch_w_base", 1190)) + int(timing.get("dispatch_w_core", 45)) * max(0, cores - 1)
           + int(timing.get("dispatch_w_group", 1350)) * max(0, len(groups) - 1)
           + cb_write_cycles(prog, timing))  # (dispatch_w_cb: its CB config's multicasts; 0 off)
    b = int(prog.d.get("program_config", {}).get("kernel_text_size", 0))
    return pre, int(round(b / 1024 * int(timing.get("dispatch_w_bin_kb", 42))))


def capture_env(root) -> dict | None:
    """The environment the captured process ran with, as the capture records it (dump/env.json: the TT_METAL_* / TTNN_*
    variables at the first enqueue, and the variables of the prefixes named in TT_METAL_PROGRAM_DUMP_ENV, such as a
    model's GLM53_*; orrery.dump_names), or None for a capture without the record."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if root is None:
        return None
    for p in (Path(root) / "dump" / "env.json", Path(root) / "env.json"):
        if p.exists():
            return json.loads(p.read_text())
    src = assembled_source(root)
    if src is not None:
        p = src / "dump" / "env.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


def assembled_source(root):
    """The no-device capture an assembled capture was made from (orrery_assemble.py's assembled.json "programs_from",
    a path relative to where the assembly ran: tried against the capture's parent and grandparent), or None. The
    assembler links the programs, binaries, runtime args and the sequence from it but not dump/env.json, so the trace
    allocator's record (TT_METAL_TRACE_ALLOC_BEAM) is read there with ORRERY_RING_ENV_SOURCE=1 (0 / unset: not read, so an
    assembled capture keeps the plain allocator unless dispatch_ring_beam is set)."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    if os.environ.get("ORRERY_RING_ENV_SOURCE", "0") != "1":
        return None
    a = Path(root) / "assembled.json"
    if not a.exists():
        return None
    try:
        frm = json.loads(a.read_text()).get("programs_from")
    except (OSError, ValueError):
        return None
    if not frm:
        return None
    for base in (Path(root).parent, Path(root).parent.parent):
        for cand in (base / frm, base / Path(frm).name):
            if (cand / "dump").is_dir():
                return cand
    return None


def ring_bytes(cap, default: int | None = None) -> tuple[int, str]:
    """The kernel config ring the captured device had, bytes, and where it came from: ORRERY_RING_BYTES if set; else the
    capture's programs' l1.unreserved_base - hal_l1 KERNEL_CONFIG address (tt-metal's kernel config buffer: the region
    from the firmware's map end to the allocator's L1 start, so it grows by what worker_l1_size gives up), the
    smallest over the programs read (the strictest); else `default` (None: the constant
    orrery.ring_model.RING). Reads the sequence's first
    programs only (a lazy capture parses each program's json once more when asked)."""
    import os  # noqa: PLC0415

    v = os.environ.get("ORRERY_RING_BYTES", "")
    if v:
        return int(v), "ORRERY_RING_BYTES"
    seen = []
    pids = []
    for e in getattr(cap, "seq", None) or []:
        for rg in e["ranges"]:
            if rg["pid"] not in pids:
                pids.append(rg["pid"])
        if len(pids) >= 4:
            break
    for pid in pids[:4]:
        try:
            d = cap.program(pid).d
        except Exception:  # noqa: BLE001  (a program whose json cannot be read: the next one)
            continue
        kc = d.get("hal_l1", {}).get("KERNEL_CONFIG")
        ub = d.get("l1", {}).get("unreserved_base")
        if kc and ub and int(ub) > int(kc[0]):
            seen.append(int(ub) - int(kc[0]))
        elif kc and int(kc[1]) > 0:
            seen.append(int(kc[1]))
    if seen:
        return min(seen), "capture (HAL KERNEL_CONFIG to the L1 unreserved base)"
    if default is None:
        from . import ring_model as gd  # noqa: PLC0415
        default = gd.RING
    return default, "constant (the capture records no ring)"


def resolve_allocator(cap, timing: dict | None) -> tuple[dict, str]:
    """The trace allocator the device used for this capture, as timing's dispatch_ring_beam (a copy of timing; the
    message to print). An explicit dispatch_ring_beam (a named timing or ORRERY_TIMING_SET) is kept; otherwise it comes
    from the capture's TT_METAL_TRACE_ALLOC_BEAM (dump/env.json: B > 1 the beam plan, else the plain allocator).
    Without the record the plain allocator is kept, with a warning: a process that sets the beam (e.g. 8) places the
    configs by the beam plan, and the plain allocator's port then makes stalls the device does not have (a 32-chip
    decode step, chip 1: route / decode_prepare / KDA recurrence +73 / +24 / +41 us). Called where the timing is made
    (orrery_step, approx.ring_waits before its cache key), so the exact and approximate runs take the same stalls."""
    t = dict(timing or {})
    if "dispatch_ring_beam" in t:
        return t, f"trace allocator: dispatch_ring_beam {t['dispatch_ring_beam']} (as set)"
    env = capture_env(getattr(cap, "root", None))
    if env is None:
        return t, ("WARNING trace allocator: the capture records no environment (dump/env.json): the plain allocator "
                   "assumed. If the captured process placed the trace's configs by the beam plan "
                   "(TT_METAL_TRACE_ALLOC_BEAM, e.g. 8 or 64): set dispatch_ring_beam=8 / 64, give "
                   "--ring-log, or ORRERY_RING_ENV_SOURCE=1 (an assembled capture: its no-device capture's dump/env.json)")
    v = env.get("TT_METAL_TRACE_ALLOC_BEAM")
    try:
        b = int(v) if v not in (None, "") else 0
    except ValueError:
        b = 0
    t["dispatch_ring_beam"] = b if b > 1 else 0
    return t, f"trace allocator: dispatch_ring_beam {t['dispatch_ring_beam']} from the capture (TT_METAL_TRACE_ALLOC_BEAM={v!r})"


def bin_cycles(prog, w_bin: int) -> int:
    """dispatch_w_bin: the dispatcher's write of a program's binaries when they are sent, cycles: w_bin a KB of each
    kernel group's binaries (its kernels' packed sizes) times the group's core rectangles (one multicast each)."""
    size = {k["id"]: sum(int(b.get("packed_size", b.get("text_size", 0))) for b in k.get("binaries", []))
            for k in prog.d.get("kernels", [])}
    tot = 0.0
    for g in prog.d.get("kernel_groups", []):
        ids = {x & 0xFFFF for x in g.get("kernel_ids", [])}
        tot += sum(size.get(i, 0) for i in ids) / 1024 * max(1, g.get("cores", "").count("["))
    return int(round(tot * w_bin))


def read_log(path) -> list[list[dict]]:
    """tt-metal's TT_METAL_TRACE_ALLOC_LOG file: its traces (each '# trace alloc: ..' header and its node lines, e.g.
    one per chip), each node {field: int, .., "kernels": the kernel names sorted and joined by '+'}."""
    traces: list[list[dict]] = []
    cur = None
    with open(path) as f:
        for line in f:
            if line.startswith("# trace alloc"):
                cur = []
                traces.append(cur)
                continue
            fs = line.split()
            if cur is None or not fs or not fs[0].isdigit():
                continue
            d: dict = {}
            i = 1
            while i + 1 < len(fs):
                k = fs[i]
                if k == "kernels":
                    d[k] = "+".join(sorted(set(fs[i + 1].split("+"))))
                    break
                v = fs[i + 1]
                d[k] = int(v) if v.lstrip("-").isdigit() else v
                i += 2
            cur.append(d)
    return traces


def logged_choices(nodes: list[dict], traces: list[list[dict]]) -> tuple[list, int, int]:
    """The device allocator's choices for a chip's programs (nodes with "kernels"): the logged trace whose kernel sets
    line up best with them (difflib), each matched node its logged choice (stall_first / stall_before / sync_ago /
    send_binary), the rest no stall. Returns (choices, matched, the trace's length)."""
    import difflib  # noqa: PLC0415
    keys = [nd["kernels"] for nd in nodes]
    best = None
    seen = set()
    for t in traces:
        sig = tuple((x.get("kernels"), x.get("sync_ago"), x.get("stall_first"), x.get("stall_before"),
                     x.get("send_binary")) for x in t)
        if sig in seen:
            continue
        seen.add(sig)
        sm = difflib.SequenceMatcher(None, keys, [x.get("kernels", "") for x in t], autojunk=False)
        blocks = sm.get_matching_blocks()
        m = sum(b.size for b in blocks)
        if best is None or m > best[0]:
            best = (m, t, blocks)
    out = [Choice(0, 0, -1, 0) for _ in nodes]
    if best is None:
        return out, 0, 0
    m, t, blocks = best
    for b in blocks:
        for k in range(b.size):
            x = t[b.b + k]
            out[b.a + k] = Choice(int(x.get("stall_first", 0)), int(x.get("stall_before", 0)), int(x.get("sync_ago", -1)),
                                  int(x.get("send_binary", 0)))
    return out, m, len(t)


def trace_log(trace_dir, ring: int, beam: int, programs=None) -> list[list[dict]]:
    """A logged trace made without the device: the programs the mock's trace capture window enqueued (<case>/trace_dump:
    seq.jsonl + program_*.json), per chip in order, run through orrery's port of
    the allocator (beam: TT_METAL_TRACE_ALLOC_BEAM) into nodes of read_log's form, one trace per chip. programs: a dir
    of the program jsons if not next to seq.jsonl (default: the capture's <case>/dump)."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415
    d = Path(trace_dir)
    seq = [json.loads(x) for x in (d / "seq.jsonl").read_text().splitlines() if x.strip()]
    progs: dict = {}
    # the programs' jsons: in the trace's dir, else the same capture's dump (<case>/trace_dump/<k>/ -> <case>/dump/: the
    # trace dump holds only seq.jsonl when the programs were dumped once already; the same program ids)
    dirs = [d] + ([programs] if programs else []) + [d.parent.parent / "dump"]

    def prog(pid):
        if pid not in progs:
            f = next((x / f"program_{pid}.json" for x in map(Path, dirs) if (x / f"program_{pid}.json").exists()), None)
            if f is None:
                raise FileNotFoundError(f"program_{pid}.json in none of {[str(x) for x in dirs]}")
            j = json.loads(f.read_text())
            pc = j.get("program_config", {})
            progs[pid] = (int(pc.get("kernel_text_offset", 0)), int(pc.get("kernel_text_size", 0)),
                          "+".join(sorted({k["name"] for k in j.get("kernels", [])})))
        return progs[pid]

    by_dev: dict = {}
    for e in seq:
        for rg in e["ranges"]:
            for dev in rg["devices"]:
                by_dev.setdefault(dev, []).append(rg["pid"])
    out = []
    memo: dict = {}
    for dev in sorted(by_dev):
        nodes = [{"pid": pid, "nb": prog(pid)[0], "bin": prog(pid)[1], "kernels": prog(pid)[2]} for pid in by_dev[dev]]
        canon: dict = {}
        sig = tuple((canon.setdefault(nd["pid"], len(canon)), nd["nb"], nd["bin"]) for nd in nodes)
        if sig not in memo:
            memo[sig] = simulate(nodes, ring, beam=beam)
        out.append([dict(nd, stall_first=c.stall_first, stall_before=c.stall_before, sync_ago=c.ago,
                         send_binary=c.send_binary) for nd, c in zip(nodes, memo[sig])])
    return out


def waits(cap, entries: list[dict], ring: int | None = None, model: GapModel | None = None,
          info=None, timing: dict | None = None, log=None, exclude=None, trace=None,
          bins: dict | None = None) -> tuple[dict, dict]:
    """(n, device id) -> (ago, W cycles) for each stalled program, and a summary per device id 0's programs. info(prog)
    -> {"nb", "bin", "kset"} instead of reading each program's json (orrery.approx.prog_facts: a lazy capture's
    programs are parsed again when asked; the same values). timing with dispatch_ring_w 1: a stall that writes the
    program's config takes the dispatcher's write time of it (write_cycles, info's "wcyc" (pre, binary) if given; the
    binary's part only when the allocator sends it) in place of the GapModel's W. log:
    a TT_METAL_TRACE_ALLOC_LOG file of the same form (the device's allocator, its beam plan included): its choices in
    place of the port's (logged_choices), the summary then also "matched" / "log_nodes". exclude: enqueue numbers left
    out of the ring (the eager step's programs the trace does not have: its inputs' tilize / typecast; they never stall).
    trace: a mock's trace capture window's programs (trace_log; the allocator's port with dispatch_ring_beam) in place
    of a log: the device's placement without the device; of the same capture, the enqueues it does not have are
    excluded by themselves. bins: a dict to fill with (n, device id) -> the dispatcher's more write cycles of each
    program whose binaries the allocator sends (timing's dispatch_w_bin cycles a KB of each kernel group's binaries
    times its core rectangles, bin_cycles; orrery_dispatch_pre_extra); with dispatch_w_bin a stall that sends them takes
    those cycles as its binary part too. dispatch_ring_w 2: the GapModel's W for the
    kernel sets its calibration named, the dispatcher's write time (as 1) for every other set (the calibration's names
    drift with the kernels: of a 128-user capture's 65 kinds on chip 0 only the KDA prepare, finish and the router
    matched, the experts op of 9 groups fell to the 0.45 us + binary / 9.2 KB/us fallback, 3.9 us against the device's
    10.7-12)."""
    w_mode = int(timing.get("dispatch_ring_w", 0)) if timing else 0
    w_pre = bool(w_mode)
    w_bin = int(timing.get("dispatch_w_bin", 0)) if timing else 0
    bcyc: dict[int, int] = {}  # (dispatch_w_bin: pid -> the binaries' write cycles)
    # dispatch_ring_beam B (> 1): tt-metal's TT_METAL_TRACE_ALLOC_BEAM plan (orrery.dispatch_ring.plan_binaries); 0: the
    # plain allocator
    beam = int(timing.get("dispatch_ring_beam", 0)) if timing else 0
    traces = read_log(log) if log else None
    memo: dict = {}
    if ring is None:
        ring, _ = ring_bytes(cap)
    if model is None:
        from . import ring_model as gd  # noqa: PLC0415

        model = gd.gap_model()
    if trace and traces is None:
        traces = trace_log(trace, ring, beam if beam > 1 else 8)
        # a trace of the same capture (its program ids are the eager step's): the eager step's enqueues none of whose
        # programs the trace has (its inputs' tilize / typecast, programs built only for eager) are left out as exclude
        # would; a trace of another capture (other ids) leaves them to the kernel sets' matching
        tp = {nd["pid"] for t in traces for nd in t}
        ep = {rg["pid"] for e in entries for rg in e["ranges"]}
        if tp and len(tp & ep) >= 0.9 * len(tp):
            exclude = set(exclude or ()) | {e["n"] for e in entries if not any(rg["pid"] in tp for rg in e["ranges"])}
    w_norm = {_norm(k): v for k, v in model.w_us.items()}
    model = GapModel(w_us=w_norm, dur_us=model.dur_us, rate_kb_us=model.rate_kb_us, floor_us=model.floor_us)
    by_dev: dict[int, list] = {}
    for e in entries:
        if exclude and e["n"] in exclude:
            continue
        for rg in e["ranges"]:
            for dev in rg["devices"]:
                by_dev.setdefault(dev, []).append((e["n"], rg["pid"]))
    out, summ = {}, {}
    wcyc: dict[int, int] = {}  # (dispatch_ring_w: pid -> the dispatcher's write cycles)
    for dev, seq in by_dev.items():
        nodes = []
        for n, pid in seq:
            p = cap.program(pid)
            if w_pre and pid not in wcyc:
                fx = info(p) if info is not None else {}
                wcyc[pid] = tuple(fx["wcyc"]) if "wcyc" in fx else write_cycles(p, timing)
            if info is not None:
                fx = info(p)
                nodes.append({"pid": pid, "nb": fx["nb"], "bin": fx["bin"], "kernels": fx["kset"]})
                continue
            pc = p.d.get("program_config", {})
            nodes.append({"pid": pid, "nb": int(pc.get("kernel_text_offset", 0)), "bin": int(pc.get("kernel_text_size", 0)),
                          "kernels": kernel_set(p)})
        extra = {}
        if traces is not None:
            sig = tuple(nd["kernels"] for nd in nodes)
            if sig not in memo:
                memo[sig] = logged_choices(nodes, traces)
            choices, mt, ln = memo[sig]
            extra = {"matched": mt, "log_nodes": ln}
        else:
            canon: dict = {}  # (the chips' programs differ in id only: the allocator sees ids only as equal or not)
            sig = (tuple((canon.setdefault(nd["pid"], len(canon)), nd["nb"], nd["bin"]) for nd in nodes), beam)
            if sig not in memo:
                memo[sig] = simulate(nodes, ring, beam=beam)
            choices = memo[sig]
        stalls = 0
        for (n, _), node, c in zip(seq, nodes, choices):
            if w_bin and c.send_binary:
                pid = node["pid"]
                if pid not in bcyc:
                    bcyc[pid] = bin_cycles(cap.program(pid), w_bin)
                if bins is not None:
                    bins[(n, dev)] = bcyc[pid]
            if not c.stalled or c.ago < 1:
                continue
            if c.stall_first or c.send_binary:
                if w_pre and not (w_mode == 2 and _norm(node["kernels"]) in model.w_us):
                    pre, wb = wcyc[node["pid"]]
                    if w_bin:
                        wb = bcyc.get(node["pid"], 0)
                    wc = pre + (wb if c.send_binary else 0)
                else:
                    wc = int(round(model.w(node) * CLK_MHZ))
            else:
                wc = int(round((model.floor_us + 0.3) * CLK_MHZ))
            out[(n, dev)] = (c.ago, wc)
            stalls += 1
        summ[dev] = {"programs": len(nodes), "stalls": stalls,
                     "ago1": sum(1 for (n, d), v in out.items() if d == dev and v[0] == 1), **extra}
    return out, summ
