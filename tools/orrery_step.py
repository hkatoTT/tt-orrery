"""One captured decode step on every chip under orrery, against the
device profile of the same run.

    python3 tools/orrery_step.py <case dir> [--count N] [--gap CYCLES | --gap profile] [--no-keep-payload] [--threads T]

- boots the chips, replays the host's setup (the fabric routers running), then runs the dumped enqueues (the step's
  eager run) in order, each chip's programs one after another (a dispatcher's gap), each enqueue's snapshots written
  before its go;
- the device: the perf report's rows of the same eager step (per chip, the rows just before the first traced one, as
  many as the chip's programs in the dump), and the traced replays' step (the first to the last op of a replay);
- prints the step (the first go to the last DONE, per chip), the op-by-op comparison by op name, and where orrery and
  the device differ most.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery.cache import default_timing  # noqa: E402
from orrery.capture import Capture, MultiChip, diag_summary, run_sequence  # noqa: E402
from orrery.thp import reexec_for_thp  # noqa: E402

CLK_GHZ = 1.35


# the report's columns this script reads (the rest dropped as read: all 36 of a 32-chip decode step's 44,736 rows took ~120 MB)
REPORT_COLS = ("DEVICE ID", "DEVICE FW START CYCLE", "DEVICE FW END CYCLE", "DEVICE FW DURATION [ns]", "METAL TRACE ID",
               "METAL TRACE REPLAY SESSION ID")


def report_rows(case: Path) -> list[dict]:
    rows = []
    for p in sorted((case / "prof").glob("cpp_device_perf_report*.csv.gz")):
        with gzip.open(p, "rt") as f:
            header = None
            for line in f:
                cells = [c.strip() for c in line.rstrip("\n").split(",")]
                if header is None:
                    header = cells
                    continue
                rows.append({k: v for k, v in zip(header, cells) if k in REPORT_COLS})
    return rows


def device_step(rows: list[dict], n_programs: dict) -> tuple[dict, dict, dict]:
    """Per chip: the eager step's rows (in order), the traced replays' step times (us), and the rows of the first
    complete traced replay (in order: the same ops as the dumped eager step)."""
    by_dev = collections.defaultdict(list)
    for r in rows:
        by_dev[int(r["DEVICE ID"])].append(r)
    eager, traced, replay = {}, {}, {}
    for dev, rs in by_dev.items():
        rs.sort(key=lambda r: int(r["DEVICE FW START CYCLE"] or 0))
        first_trace = next((k for k, r in enumerate(rs) if r["METAL TRACE ID"]), len(rs))
        n = n_programs.get(dev, 0)
        eager[dev] = rs[max(0, first_trace - n):first_trace]
        sess = collections.defaultdict(list)
        for r in rs[first_trace:]:
            sess[(r["METAL TRACE ID"], r["METAL TRACE REPLAY SESSION ID"])].append(r)
        traced[dev] = [(int(v[-1]["DEVICE FW END CYCLE"]) - int(v[0]["DEVICE FW START CYCLE"])) / CLK_GHZ / 1e3
                       for v in sess.values() if v and len(v) >= n]
        full = [v for v in sess.values() if len(v) >= n]
        replay[dev] = full[0][:n] if full else []
    return eager, traced, replay


def _no_eth_check(cap, entries: list[dict], skip_pids: set) -> None:
    """A capture whose system has active Ethernet cores but no Ethernet init image (a no-device capture: the mock gives
    the programs only): its Ethernet cores stay idle, so it runs only programs off the fabric. Stops if the run has a
    program that talks over the fabric (capture's fabric_programs: kernels built against the fabric's headers, or the
    names known), else says the cores are idle."""
    fab = cap.fabric_programs() - set(skip_pids)
    used = sorted({rg["pid"] for e in entries for rg in e["ranges"]} & fab)
    if used:
        names = sorted({k for p in used for k in cap.program(p).kernel_names})[:6]
        raise SystemExit(f"no Ethernet init images in {cap.root} (a no-device capture) and the run has fabric "
                         f"programs {used[:6]} ({', '.join(names)}): give it a system part first "
                         f"(orrery_assemble.py --programs <this> --system <a capture with the system part>)")
    print(f"no Ethernet init images (a no-device capture): the active Ethernet cores stay idle; the run has no "
          f"fabric program", flush=True)


def mock_capture(cap, entries: list[dict]) -> bool:
    """Every program the entries run was made by a mock (a no-device capture: the program records' 'target')."""
    pids = {rg["pid"] for e in entries for rg in e.get("ranges", [])}
    return bool(pids) and all(cap.program(p).d.get("target") == "mock" for p in pids)


def main() -> None:
    reexec_for_thp()  # (Linux: glibc's malloc in huge pages, orrery/thp.py; ORRERY_THP=0: off)
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("--count", type=int, default=0, help="the end of the enqueues run (an index into the capture's, "
                    "with --first: enqueues first .. count - 1; 0: to the end)")
    ap.add_argument("--first", type=int, default=0, help="start at this enqueue (the step's k): the chips' DRAM and L1 "
                    "then hold only the boot's image and each enqueue's snapshots, not what the earlier programs wrote")
    ap.add_argument("--first-lead", type=int, default=None, help="cycles: the timing's dispatch_first_lead (the run's "
                    "first program on a chip gets its go no sooner than this after its kernel config is written, so its "
                    "kernels wait at the go together as in the middle of a trace replay). Default: 5000 when --first is "
                    "over 0 and the timing does not set it (a run started mid-step otherwise starts its first program's cores in the order the host "
                    "writes their config, and the go's arrival has no effect), else the timing's own; 0: off")
    ap.add_argument("--prelude", default="", help="I,..: enqueue indices run before the --first .. --count range "
                    "(the programs whose writes the range reads, e.g. a step's input unpack that makes the positions "
                    "a mid-step range's ops read: with --first alone those are the capture's zeros)")
    ap.add_argument("--snap-changed", action=argparse.BooleanOptionalAction, default=None, help="a buffer's snapshot "
                    "written again only when its bytes changed since its last record (orrery.capture.run_sequence "
                    "snap_changed: for no-device captures, whose snapshots are the mock's copies of host writes; a buffer a "
                    "device program makes, e.g. a step's positions from its input unpack, keeps what the run wrote, not the "
                    "mock's older copy). Default: on for a no-device capture (every program run made by a mock, its "
                    "'target'), off for a device capture (its snapshots are the device's own bytes, written again at each "
                    "enqueue: what a Tensix op made on the device, which orrery does not compute, comes back)")
    ap.add_argument("--snap-catchup", action=argparse.BooleanOptionalAction, default=None, help="with --snap-changed "
                    "and --first: each chip's first enqueue of the --first .. --count range first gets the DRAM records "
                    "of the earlier enqueues the run has not written (orrery.approx.snap_catchup_extra, as the "
                    "approximate mode's --snap-catchup: a no-device capture records a buffer once, at its first reader, "
                    "so a range that starts after that reader read zeros there unless it was put in --prelude by hand). "
                    "Default: on with --snap-changed and --first > 0")
    ap.add_argument("--gap", default="700")
    ap.add_argument("--host-gap", type=float, default=0.0, help="us: every eager (not traced) enqueue but the first "
                    "goes only after the host enqueued it, this long after the chip's previous program's last DONE "
                    "(a test that syncs or reads between its ops: the device runs them apart, not back to back; its "
                    "config is not written ahead). 0 (the default): off")
    ap.add_argument("--keep-payload", action="store_true", default=True,
                    help="keep the data of NoC transfers and DMAs landing in CBs (the default: the kernels' control reads positions, page tables, routing through CBs)")
    ap.add_argument("--no-keep-payload", dest="keep_payload", action="store_false",
                    help="timing only: such data dropped (16 bytes or less still carried); loads of dropped data are warned")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--skip-unsupported", action="store_true")
    ap.add_argument("--until", type=int, default=200_000_000, help="cycles to run at most (after the boot)")
    ap.add_argument("--sprof", type=Path, help="the streaming profiler's match_eager csv (chip, runtime_id = enqueue n "
                    "+ 1, start_ns, end_ns): the device's op times of the same eager step, in place of prof/")
    ap.add_argument("--chips", default="", help="run on these device ids only (a part of the system: collectives "
                    "with a chip left out are skipped)")
    ap.add_argument("--fill-logits", action="store_true", help="N(0, 1) logits in DRAM before the head's argmax and "
                    "top16 (orrery.fill: the capture keeps no buffer over 64 KB, and on zeros they take a "
                    "faster or slower path than on the device)")
    ap.add_argument("--logits-from", type=Path, help="saved logits [rows, vocab] (.npy float32 / float16, "
                    "x.bf16.npy uint16, or a torch file) in place of --fill-logits' N(0, 1): chip d the vocab's "
                    "d-th 1/chips (orrery.fill.logits; for scans whose time depends on the values)")
    ap.add_argument("--logits-shift", type=int, default=0, help="with --logits-from: chip d gets the vocab slice of "
                    "chip (d + K) mod chips (one chip run on another's slice)")
    ap.add_argument("--fill-state", action="store_true", help="small control tensors as the profiled runs held them "
                    "(orrery.fill.STATE_WORDS), where the capture's eager step held another; none at "
                    "present (KDA's keep codes: the capture's own values are the device's)")
    ap.add_argument("--fill-picks", action="store_true", help="a sparse attention's top-k picks (distinct U(0, n) "
                    "uint32) in DRAM before the RISC loops that read them (orrery.fill.PICKS_READERS: the "
                    "GLM-5.3-Flash long-context decode's candidates and token selection); orrery computes no scores, so without it "
                    "the picks are zeros and every query reads the same few keys of the cache")
    ap.add_argument("--picks-seed", type=int, default=0, help="with --fill-picks: the picks' seed")
    ap.add_argument("--chip-mhz", default="", help="ID:MHZ,..: chips whose AI clock is not 1,350 MHz (hardware data, "
                    "orrery.capture.clock_scaled)")
    ap.add_argument("--fill-l1", action=argparse.BooleanOptionalAction, default=True, help="U(0, 1) fp32 values in "
                    "the L1 CBs a RISC's data-dependent loop reads after the Tensix wrote them (orrery.fill.L1_FILL: "
                    "the routing's scores and choice keys, whose top-k inserts 8 keys a row on zeros and ~35 on the "
                    "device's values); on by default, "
                    "--no-fill-l1 off")
    ap.add_argument("--fill-l1-seed", choices=("enqueue", "occ"), default=None, help="--fill-l1's seed: enqueue or occ (the routing kernel's occurrence in the capture: an A / B whose arms add or remove programs gets the same routing a layer in both arms; orrery.fill.l1). Default ORRERY_FILL_L1_SEED or enqueue")
    ap.add_argument("--fill-l1-from", type=Path, help="L1 CB bytes recorded from the device (orrery.fill.l1_from: "
                    ".npz of '<kernel>|<occurrence>|<device id>|<x>,<y>|<cb>' -> bytes), written over --fill-l1's values "
                    "before those programs: e.g. the routing's scores and choice keys from the device's router logits "
                    "(tools/orrery_route_fill.py), so a step's experts ops read the device's experts")
    ap.add_argument("--layout-carry", action=argparse.BooleanOptionalAction, default=None, help="a tilize's tiles made "
                    "from the row-major data in its own snapshot and written before the chip's next program "
                    "(orrery.fill.layout: orrery computes no Tensix values, so a tilize leaves zeros, and a scan "
                    "that reads its tiles takes the all-zero path). Default: on for no-device (mock) captures only, as "
                    "--snap-changed (a device capture's snapshots hold the device's own tiles)")
    ap.add_argument("--drisc", nargs=3, metavar=("RECORD", "IMAGES", "IMAGE_RECORD"), help="a program on DRAM cores "
                    "beside the step (orrery.drisc): W1's landing as the capture "
                    "recorded the run's start (RECORD), booted from the device's L1 images of chip 0's DRISCs (IMAGES, "
                    "read back after the start whose record is IMAGE_RECORD); go at the step's start")
    ap.add_argument("--drisc-log", type=Path, help="with --drisc: each DRAM core's DMA reads and NoC commands with their "
                    "cycles into this .npz (orrery.drisc.log_dump, a diagnostic: no value changes; "
                    "tools/orrery_drisc_windows.py reads it with --out's progs)")
    ap.add_argument("--ring-gaps", action=argparse.BooleanOptionalAction, default=True, help="the kernel config "
                    "ring's stalls (orrery.ring: the trace allocator per chip, the write W from orrery's GapModel "
                    "calibrated on device profiles) on top of the --gap after each program; on by default (the timing "
                    "defaults' dispatch_ring_pre holds the preloaded config until the ring slot is free), "
                    "--no-ring-gaps off")
    ap.add_argument("--ring-log", type=Path, help="with --ring-gaps: the stalls as the device's trace allocator logged "
                    "them (TT_METAL_TRACE_ALLOC_LOG of a run of the same form: its beam plan included) in place of "
                    "orrery's port of the allocator (orrery.ring.logged_choices)")
    ap.add_argument("--ring-trace", type=Path, help="with --ring-gaps: the trace's programs as a mock's trace capture "
                    "window enqueued them (<case>/trace_dump), placed by orrery's port of the allocator with "
                    "dispatch_ring_beam (8 if unset), in place of a device log (orrery.ring.trace_log)")
    ap.add_argument("--mem-census", action="store_true", help="with each progress line, the memory the run holds "
                    "(orrery.memstat: pages, the page pool, the engine's structures, the footprint / RSS)")
    ap.add_argument("--kcores", type=Path, help="each core's each RISC's KERNEL zone start and end a program, from its go "
                    "(cycles), as CSV: chip, enqueue n, physical x, y, RISC (0 BRISC, 1 NCRISC, 2..4 TRISC0..2), start, end "
                    "(the device profiler's per-core kernel rows, e.g. one group of an op's cores against another; a capture "
                    "made with the profiler's zones; values unchanged)")
    ap.add_argument("--count-join", default="", help="ID,..: on these chips, the count-join check (orrery/countjoin.py: "
                    "a counting semaphore raised by several cores and waited on below its final count; trace of the waits, "
                    "trace_tx and the NoC log on those chips, which slows them, values and times unchanged)")
    ap.add_argument("--pc-profile", type=Path, help="after the run, each Tensix worker RISC's cycles by pc (count_pcs: pc_cycles, pc_counts, wait_cycles) as JSON lines (a diagnostic; best with --chips)")
    ap.add_argument("--noc-log", type=Path, help="after the run, every NoC transaction of the chips run (Run.noc_log: issue / done cycles, tile, kind, NoC, length, addresses) as JSON lines, the tile as its logical core "
                    "(a diagnostic; best with --chips)")
    ap.add_argument("--peek", default="", help="X,Y,ADDR,N[;..]: after the run, N 32-bit words of L1 at ADDR of the Tensix "
                    "worker at logical (X, Y) on every chip, one PEEK line a chip and core (a bench kernel's own results; "
                    "values unchanged)")
    ap.add_argument("--zones-csv", type=Path, help="after the run, every chip's Tensix workers' profiler markers as the "
                    "device profiler's CSV (profile_log_device.csv: physical NoC 0 coordinates, the device id as its "
                    "first column, zone names from the capture's ELF zone table), for tools written for device zone "
                    "profiles (a capture made with the profiler's zones; best with --first / --count of one program, as "
                    "the buffers hold every marker since the start)")
    ap.add_argument("--zones-names", type=Path, help="with --zones-csv: a capture's compile log (its '#pragma message: "
                    "NAME,FILE,LINE,KERNEL_PROFILER' lines) to name the zones the capture's ELF zone table does not hold "
                    "(else written as id<hash>): tt-metal's 16-bit zone hash of that string (FNV-1a 32, folded)")
    ap.add_argument("--zones-from", type=int, default=None, help="with --zones-csv: empty every worker's profiler buffer "
                    "again at the go of enqueue N (the capture's n), so the csv holds the markers from that program on "
                    "(as the device's profile read after each program) while the enqueues before it still run")
    args = ap.parse_args()
    t0 = time.perf_counter()
    cap = Capture.load(args.case)
    n_chips_all = len(cap.spec.chips)  # (the vocab's split of --logits-from, before a --chips part)
    skip_pids = set()
    if args.chips:
        cap = cap.subset([int(x) for x in args.chips.split(",")])
        # (the collectives that need the chips left out: kernels built against the fabric's headers, capture)
        skip_pids = cap.fabric_programs()
    entries = cap.seq[args.first:args.count] if args.count else cap.seq[args.first:]
    ranged = list(entries)  # (the --first .. --count range without the prelude: snap_catchup's run)
    if args.prelude:
        pre = [int(x) for x in args.prelude.split(",") if x != ""]
        if any(i >= args.first for i in pre):
            raise SystemExit("--prelude: indices before --first only")
        entries = [cap.seq[i] for i in sorted(set(pre))] + entries
    n_prog = collections.Counter(d for e in entries for rg in e["ranges"] for d in rg["devices"])
    print(f"capture: {len(cap.spec.chips)} chips, {len(cap.bundle.programs)} programs, {len(entries)} enqueues "
          f"({time.perf_counter() - t0:.1f} s)", flush=True)
    sprof = {}
    if args.sprof:
        import csv  # noqa: PLC0415
        with open(args.sprof) as f:
            for r in csv.DictReader(f):
                sprof[(int(r["chip"]), int(r["runtime_id"]) - 1)] = (int(r["end_ns"]) - int(r["start_ns"])) / 1e3
        rows = []
    else:
        rows = report_rows(args.case)
    eager, traced, replay = device_step(rows, n_prog)
    del rows  # (the rows kept are the eager step's and one traced replay's)
    ref = replay if any(replay.values()) else eager  # (the traced replay's ops when one is complete)
    print(f"device rows: eager {sum(map(len, eager.values()))}, a full traced replay on {sum(1 for v in replay.values() if v)} "
          f"chips", flush=True)
    tm = default_timing()
    if args.first_lead is not None:
        tm["dispatch_first_lead"] = args.first_lead
    elif args.first > 0 and not tm.get("dispatch_first_lead", 0):
        tm["dispatch_first_lead"] = 5000  # (the default for a window started mid-step, as in the sequence)
        print("dispatch_first_lead 5000 (--first over 0: the run's first program set up before its go, as in the "
              "sequence; --first-lead 0: off)", flush=True)
    from orrery import ring as _ring_alloc  # noqa: PLC0415

    tm, msg = _ring_alloc.resolve_allocator(cap, tm)  # (the device's trace allocator: dump/env.json)
    if args.ring_gaps and not args.ring_log:
        print(msg, flush=True)
        rb, rsrc = _ring_alloc.ring_bytes(cap)
        print(f"kernel config ring: {rb} bytes ({rsrc})", flush=True)
    chip_mhz = {int(k): float(v) for k, v in (kv.split(":") for kv in filter(None, args.chip_mhz.split(",")))}
    if not cap.l1_init_eth and any(c.extra.get("active_eth") for c in cap.spec.chips):
        _no_eth_check(cap, entries, skip_pids)
    mc = MultiChip(cap, tm, threads=args.threads, dram_risc=bool(args.drisc), chip_mhz=chip_mhz)
    for r in mc.runs:
        r.keep_payload(args.keep_payload)
    if args.chips:
        mc.sys.drop_unlinked(True)
    mc.start_eth_firmware()
    st = mc.replay(wait_budget=200_000 if args.chips else 5_000_000)  # (a part: the routers' handshakes with the
    # chips left out never come)
    print(f"booted: replay {st.waits} waits ({len(st.waits_failed)} not met), {st.wall_s:.1f} s", flush=True)
    cap.hostlog.clear()  # (the host's setup is replayed: its records, ~40 MB on a 32-chip decode step, are not read again)
    if args.drisc:
        from orrery import drisc  # noqa: PLC0415
        go_t = drisc.go_addr_from(cap.bundle.programs[0].hal("GO_MSG")[0])
        cols = [int(c.coord[-1]) if c.coord else i % 4 for i, c in enumerate(cap.spec.chips)]
        cenv = _ring_alloc.capture_env(cap.root)
        late, lsrc = drisc.w1_late(args.drisc[0], json.loads(Path(args.drisc[0]).read_text()), cenv)
        print(f"DRISC: W1's late slots (mailbox word 11) {late} ({lsrc})", flush=True)
        launch = drisc.w1_launch(args.drisc[0], args.drisc[1], args.drisc[2], go_t, cols, env=cenv)
        started = drisc.add_to_multichip(mc, launch)
        if args.drisc_log:
            drisc.log_on(mc, 2)
        t_boot = mc.sys.now
        mc.sys.run(t_boot + launch.boot_cycles)
        drisc.go(mc, started)
        print(f"DRISC: {sum(map(len, started))} DRAM cores booted ({launch.boot_cycles} cycles), go at {mc.sys.now}",
              flush=True)
    # the dispatcher's gap: a constant, or each op's gap before it in the device's traced replay (median over chips)
    gap_of = {}
    if args.gap == "profile":
        gaps = collections.defaultdict(list)
        for dev, rs in eager.items():
            for k in range(1, len(rs)):
                g = int(rs[k]["DEVICE FW START CYCLE"]) - int(rs[k - 1]["DEVICE FW END CYCLE"])
                gaps[k].append(max(0, g))
        gap_of = {k: int(statistics.median(v)) for k, v in gaps.items()}
        default_gap = int(statistics.median([g for v in gaps.values() for g in v])) if gaps else 700
    else:
        default_gap = int(args.gap)
    order = {e["n"]: k for k, e in enumerate(entries)}
    if args.kcores:
        import os  # noqa: PLC0415
        os.environ["ORRERY_KCORES"] = "1"
    t1 = time.perf_counter()
    last = [0.0]

    def progress(t, k, total):
        now = time.perf_counter()
        if now - last[0] > 30:
            last[0] = now
            print(f"  ... {k}/{total} launches queued, at {t / CLK_GHZ / 1e3:.1f} us, {now - t1:.0f} s", flush=True)
            if args.mem_census:
                from orrery import memstat  # noqa: PLC0415
                print(f"      memory: {memstat.line(mc.runs)}", flush=True)

    ring_wait = None
    ring_bin = None
    if args.ring_gaps:
        from orrery import ring  # noqa: PLC0415
        bins: dict = {}
        rw, summ = ring.waits(cap, entries, timing=tm, log=args.ring_log, trace=args.ring_trace, bins=bins)
        if bins:
            b0 = [v for (n, d), v in bins.items() if d == min(summ)]
            print(f"dispatch_w_bin: {len(bins)} sends with the binaries' write (chip {min(summ)}: {len(b0)}, "
                  f"{sum(b0) / 1350:.1f} us in all)", flush=True)
        ring_bin = lambda n, chip: bins.get((n, chip), 0)  # noqa: E731
        s0 = summ.get(min(summ)) if summ else {}
        print(f"ring stalls (chip {min(summ) if summ else '-'}): {s0}; W of the stalls (us): "
              f"{sorted({round(w / 1350, 2) for (n, d), (a, w) in rw.items() if d == min(summ)})[-8:]}", flush=True)
        ring_wait = lambda n, chip: rw.get((n, chip))  # noqa: E731
    host_gap = None
    if args.host_gap > 0:  # (eager enqueues after the first: the host's sync between ops, orrery_dispatch_host_gap)
        eager_ns = {e["n"] for e in entries if not e.get("trace")} - {min(e["n"] for e in entries)}
        hg_cycles = int(round(args.host_gap * 1350))
        host_gap = lambda n, chip: hg_cycles if n in eager_ns else 0  # noqa: E731
        print(f"host gap: {args.host_gap} us before {len(eager_ns)} eager enqueues", flush=True)
    extra = None
    if args.fill_logits or args.logits_from:
        from orrery import fill  # noqa: PLC0415
        extra = fill.logits(cap, source=args.logits_from, chips=n_chips_all, shift=args.logits_shift)
        if args.logits_from:
            print(f"logits from {args.logits_from} (vocab split over {n_chips_all} chips, shift {args.logits_shift})", flush=True)
    if args.fill_state:
        from orrery import fill  # noqa: PLC0415
        extra = fill.state(cap, inner=extra)
    if args.fill_picks:
        from orrery import fill  # noqa: PLC0415
        extra = fill.picks(cap, inner=extra, seed=args.picks_seed)
    if args.fill_l1:
        from orrery import fill  # noqa: PLC0415
        extra = fill.l1(cap, inner=extra, seed=args.fill_l1_seed)
    if args.fill_l1_from:
        from orrery import fill  # noqa: PLC0415
        extra = fill.l1_from(cap, args.fill_l1_from, inner=extra)
        print(f"L1 values from {args.fill_l1_from}", flush=True)
    layout_carry = args.layout_carry
    if layout_carry is None:  # (auto: a no-device capture only, as --snap-changed)
        layout_carry = mock_capture(cap, entries)
    layout_x = None
    if layout_carry:
        from orrery import fill  # noqa: PLC0415
        extra = layout_x = fill.layout(cap, inner=extra)
    if args.zones_csv:  # (the workers' profiler buffers emptied first: the init images hold the device's own markers)
        from orrery import zones as _zones  # noqa: PLC0415
        _paddr = cap.bundle.programs[0].hal("PROFILER")[0]
        _zero = bytes(4 * (_zones.CONTROL_WORDS + len(_zones.RISCS) * _zones.VECTOR_WORDS))
        if args.zones_from is not None:  # (--zones-from: the buffers emptied again at that enqueue's go)
            _zw = {int(_c.id): [tuple(map(int, _k.split(","))) for _k in _c.extra.get("workers", {})] for _c in cap.spec.chips}
            _zin = extra

            def extra(entry, dev, _zin=_zin, _zw=_zw, _zero=_zero, _paddr=_paddr, _n=args.zones_from):  # noqa: F811
                out = list(_zin(entry, dev)) if _zin is not None else []
                if int(entry["n"]) == _n:
                    out += [("A", x, y, _paddr, _zero) for x, y in _zw.get(int(dev), [])]
                return out
        for _i in range(len(cap.spec.chips)):
            for _t in mc.workers[_i].values():
                mc.runs[_i].l1_write(_t, _paddr, _zero)
    cj_idx = []
    if args.count_join:
        from orrery import countjoin as _cj  # noqa: PLC0415
        _ids = [c.id for c in cap.spec.chips]
        cj_idx = [_ids.index(int(d)) for d in args.count_join.split(",") if d]
        for _i in cj_idx:
            _cj.setup(mc.runs[_i])
    if args.noc_log:
        for _r in mc.runs:
            _r.log_noc(True)
    if args.pc_profile:
        for _r in mc.runs:
            _r.count_pcs(True)
    snap_changed = args.snap_changed
    if snap_changed is None:  # (auto: a no-device capture's snapshots are the mock's copies, a device's its own bytes)
        snap_changed = mock_capture(cap, entries)
        if snap_changed:
            print("snapshots: a no-device (mock) capture: each buffer's written again only when changed (--snap-changed)",
                  flush=True)
    snap_state, catchup = None, None
    if snap_changed and (args.snap_catchup or (args.snap_catchup is None and args.first > 0)):
        from orrery import approx as _approx  # noqa: PLC0415
        snap_state = {}
        extra = catchup = _approx.snap_catchup_extra(cap, ranged, snap_state, inner=extra)
        print(f"snapshots: the chips' first enqueue of the range (--first {args.first}) first gets the earlier enqueues' "
              "DRAM records the run has not written (--snap-catchup)", flush=True)
    out = run_sequence(mc, entries, gap=lambda n, chip: gap_of.get(order[n], default_gap) if gap_of else default_gap,
                       progress=progress, skip_unsupported=args.skip_unsupported, until=mc.sys.now + args.until,
                       skip_pids=skip_pids, ring_wait=ring_wait, extra=extra, ring_bin=ring_bin, host_gap=host_gap,
                       snap_changed=snap_changed, snap_state=snap_state)
    if catchup is not None:
        print(f"snap catch-up: {catchup.records} DRAM records written at the chips' first enqueue of the range", flush=True)
    wall = time.perf_counter() - t1
    if args.drisc:  # the DRISCs' own records (W1's mailbox: windows, skipped, cut, a ring of (start, W1, W2, layer))
        import statistics as _st  # noqa: PLC0415
        rec = json.loads(Path(args.drisc[0]).read_text())
        mb = rec["mailbox"]
        summ = []
        for i, lst in enumerate(started):
            wins, skipped, cuts, w1c, w2c, xs = [], [], [], [], [], 0
            for t, _ in lst:
                box = struct.unpack("<528I", mc.runs[i].l1_read(t, mb, 528 * 4))
                wins.append(box[1]); skipped.append(box[8]); cuts.append(box[13]); xs += box[15]
                for w in range(min(box[1], 128)):
                    if box[16 + 4 * w] or box[17 + 4 * w]:
                        w1c.append(box[17 + 4 * w]); w2c.append(box[18 + 4 * w])
            summ.append({"windows": [min(wins), max(wins)], "skipped": max(skipped), "cut": max(cuts), "x_sealed": xs,
                         "w1_cycles": int(_st.median(w1c)) if w1c else 0, "w2_cycles": int(_st.median(w2c)) if w2c else 0})
        # the op cores' counts (stream_active.cpp MOE_W1_RECV: at the landing + C slots + 2 KB, blocks from the
        # landing and read again), the first mesh row's 4 chips as W1Landing.counts
        at = rec["addr"] + rec["c"] * rec["slot"] + 2048
        cnt = [0, 0, 0, 0]
        for i, c in enumerate(cap.spec.chips[:4]):
            for (lx, ly), t in mc.workers[i].items():
                if ly < 8 and lx < 12:
                    hit, again = struct.unpack("<2I", mc.runs[i].l1_read(t, at, 8))
                    k = 0 if lx >= 4 else 2
                    cnt[k] += hit
                    cnt[k + 1] += again
        print(f"DRISC: the first mesh row's 4 chips' gate | up blocks from the landing {cnt[0]}, read again {cnt[1]}; "
              f"down halves from the landing {cnt[2]}, read again {cnt[3]}", flush=True)
        summ.append({"counts": cnt})
        s0 = summ[0]
        # (W1X, drisc_w1.cpp: mailbox word 15 counts the x regions a DRISC sealed; the device test prints chip 0's
        # sum as "x regions sealed": a step's readers x cores x layers when no copy was cut)
        xs0 = f", x regions sealed {s0['x_sealed']}" if s0.get("x_sealed") else ""
        print(f"DRISC (chip 0): windows {s0['windows']}, skipped {s0['skipped']}, cut {s0['cut']}{xs0}, a window W1 "
              f"{s0['w1_cycles']} + W2 {s0['w2_cycles']} cycles (median); W1 over chips "
              f"{min(x['w1_cycles'] for x in summ[:-1])}..{max(x['w1_cycles'] for x in summ[:-1])}", flush=True)
        out["_drisc"] = summ
        if args.drisc_log:
            _nl = drisc.log_dump(mc, started, args.drisc_log, meta={
                "source": "orrery_step", "capture": str(args.case),
                "progs": {str(dev): [list(x) for x in v] for dev, v in out.items() if not str(dev).startswith("_")},
                "chips": [c.id for c in cap.spec.chips]})
            print(f"DRISC log: {_nl} records -> {args.drisc_log}", flush=True)
    if layout_x is not None and (layout_x.stats["carried"] or layout_x.stats["skipped"]):
        print(f"layout carry: {layout_x.stats['carried']} tilize outputs made from their snapshots' row-major data "
              f"(chip x enqueue), {layout_x.stats['skipped']} left as they are {layout_x.stats['why']}", flush=True)
    print(f"ran {len(entries)} enqueues on {len(cap.spec.chips)} chips: done {out['_done']}, {wall:.0f} s; "
          f"{mc.sys.stats()}; starved {out['_starved']}, skipped {len(out['_skipped'])} programs", flush=True)
    for (n, pid), why in list(out["_skipped"].items())[:5]:
        print(f"  skipped enqueue {n} program {pid}: {why}")
    if args.pc_profile:
        with open(args.pc_profile, "w") as _f:
            for _i, _c in enumerate(cap.spec.chips):
                for _xy, _t in mc.workers[_i].items():
                    for _rv in range(5):
                        _cy = mc.runs[_i].pc_cycles(_t, _rv)
                        if not _cy:
                            continue
                        _f.write(json.dumps({"chip": _c.id, "core": _xy, "rv": _rv, "cycles": _cy,
                                             "counts": mc.runs[_i].pc_counts(_t, _rv),
                                             "waits": mc.runs[_i].wait_cycles(_t, _rv)}) + "\n")
        print(f"pc profile -> {args.pc_profile}", flush=True)
    if args.noc_log:
        with open(args.noc_log, "w") as _f:
            for _i, _c in enumerate(cap.spec.chips):
                _inv = {t: xy for xy, t in mc.workers[_i].items()}
                import os as _os  # noqa: PLC0415
                _kinds = set(filter(None, _os.environ.get("ORRERY_NOC_LOG_KINDS", "").split(",")))
                for _e in mc.runs[_i].noc_log():
                    if _kinds and _e["kind"] not in _kinds:
                        continue
                    _e["chip"], _e["core"] = _c.id, _inv.get(_e["tile"])
                    _f.write(json.dumps(_e) + "\n")
        print(f"NoC log -> {args.noc_log}", flush=True)
    for _pk in [p for p in args.peek.split(";") if p]:
        _x, _y, _a, _n = (int(v, 0) for v in _pk.split(","))
        for _i, _c in enumerate(cap.spec.chips):
            _t = mc.workers[_i].get((_x, _y))
            if _t is None:
                continue
            _w = struct.unpack(f"<{_n}I", mc.runs[_i].l1_read(_t, _a, 4 * _n))
            print(f"PEEK chip {_c.id} core ({_x},{_y}) 0x{_a:x}: " + " ".join(str(v) for v in _w), flush=True)
    if out.get("_deadlock"):
        print(f"DEADLOCK at {out['_end']} cycles: no event left on any chip while programs run (stopped; the device "
              f"would hang). The parked cores' waits below.")
    if out["_stuck"]:
        print(f"NOT DONE on {len(out['_stuck'])} chips (at {out['_end']} cycles):")
        for dev, st in sorted(out["_stuck"].items())[:8]:
            names = "+".join(sorted(set(cap.program(st["pid"]).kernel_names)))[:80]
            print(f"  chip {dev}: program {st['done']} of {st['queued']} (enqueue {st['n']}, pid {st['pid']}: {names}); "
                  f"{len(st['cores_left'])} cores not DONE: "
                  + "; ".join(f"{lc} {[(s_, hex(pc)) for s_, pc in hs if s_ != 'reset']}" for lc, hs in st["cores_left"][:3]))
            for lc, ws in st.get("waits", [])[:3]:
                print(f"    core {lc} waits: " + ("; ".join(
                    f"{rv} pc 0x{pc:x} on " + (", ".join(f"0x{a:x} (saw {v})" if a else "MMIO" for a, v in wl) or "?")
                    for rv, pc, wl in ws) or "every RISC off (never let out of reset: is the host log there?)"))
    steps, ops = {}, collections.defaultdict(lambda: [[], []])
    names = {}
    for e in entries:
        for rg in e["ranges"]:
            p = cap.program(rg["pid"])
            names[(e["n"], rg["pid"])] = "+".join(sorted(set(p.kernel_names)))[:60]
    for dev, progs in out.items():
        if str(dev).startswith("_") or not progs:
            continue
        steps[dev] = (progs[-1][2] - progs[0][1]) / CLK_GHZ / 1e3
        drows = ref.get(dev, [])
        pid_of = {e["n"]: next(rg["pid"] for rg in e["ranges"] if dev in rg["devices"]) for e in entries
                  if any(dev in rg["devices"] for rg in e["ranges"])}
        for k, (n, go, end) in enumerate(progs):
            name = names.get((n, pid_of.get(n)), "?")
            ops[name][0].append((end - go) / CLK_GHZ / 1e3)
            if sprof:
                if (dev, n) in sprof:
                    ops[name][1].append(sprof[(dev, n)])
            elif k < len(drows):
                ops[name][1].append(float(drows[k]["DEVICE FW DURATION [ns]"] or 0) / 1e3)
    ks = statistics.median(steps.values()) if steps else 0
    if sprof:
        per = collections.defaultdict(float)
        for (dv, n), us in sprof.items():
            if n in order:
                per[dv] += us
        dev_eager = statistics.median(per.values()) if per else 0
    else:
        ev = [sum(float(r["DEVICE FW DURATION [ns]"] or 0) for r in v) / 1e3 for v in eager.values() if v]
        dev_eager = statistics.median(ev) if ev else 0  # (none for a window whose chips' rows the profile lacks)
    tr = [statistics.median(v) for v in traced.values() if v]
    # (a run stopped before every chip was done, at --until or a deadlock: its step is a lower bound, said on the
    # line itself so that a reader of this line alone does not take it for a whole step; e.g. a 1-chip whole-model
    # capture can run into the default --until at 148 ms)
    nd = "" if out["_done"] else f" (NOT DONE at {out.get('_end', args.until)} cycles: a lower bound; --until {args.until})"
    print(f"step: orrery {'>= ' if nd else ''}{ks / 1e3:.2f} ms (median over chips; max {max(steps.values(), default=0) / 1e3:.2f}){nd}; "
          f"device: sum of the eager step's op times {dev_eager / 1e3:.2f} ms, traced replay "
          f"{statistics.median(tr) / 1e3 if tr else 0:.2f} ms")
    print(f"{'op (kernels)':62s} {'n':>5s} {'orrery us':>9s} {'device us':>9s} {'ratio':>6s} {'orrery sum ms':>11s} {'dev sum':>8s}")
    tot = sorted(ops.items(), key=lambda kv: -sum(kv[1][0]))
    for name, (kv, dv) in tot[:40]:
        km = statistics.median(kv)
        dm = statistics.median(dv) if dv else 0
        nchips = max(1, len(steps))
        print(f"{name:62s} {len(kv):5d} {km:9.2f} {dm:9.2f} {km / dm if dm else 0:6.2f} {sum(kv) / nchips / 1e3:11.3f} "
              f"{sum(dv) / nchips / 1e3 if dv else 0:8.3f}")
    # where the wall time went (the engine's System::Prof and this side's queuing)
    pr = mc.sys.prof()
    w = out.get("_wall", {})
    thr = max(1, args.threads)
    print(f"wall: {wall:.0f} s = engine {w.get('engine_s', 0):.0f} s + queuing (Python) {w.get('queuing_s', 0):.0f} s; "
          f"engine: windows {pr['window']:.0f} s (chips' runs summed {pr['chips']:.0f} s, the critical path (each "
          f"window's slowest chip, or the chain of runs waiting on one another) {pr['chip_max']:.0f} s), hand-over {pr['handover']:.1f} s, scan {pr['scan']:.1f} s, stop "
          f"{pr['stop']:.1f} s; the threads busy {pr['chips'] / thr / max(pr['window'], 1e-9):.0%} of the windows "
          f"({thr} threads; with every chip on its own thread the windows would take {pr['chip_max']:.0f} s)")
    if w.get("snap_files"):
        print(f"  snapshots: {w['snap_files']} files read whole, {w.get('snap_rereads', 0)} of them again, and {w.get('snap_parts', 0)} "
              f"chips' records read alone after the memo let their enqueue go, in {w.get('snap_read_s', 0):.1f} s "
              f"(ORRERY_SNAP_MEMO / ORRERY_SNAP_MEMO_MB)")
    pc = pr["per_chip"]
    if pc:
        srt = sorted(range(len(pc)), key=lambda i: -pc[i])
        print(f"  per chip: median {statistics.median(pc):.0f} s, min {min(pc):.0f}, max {max(pc):.0f} "
              f"(the 4 slowest: {', '.join(f'{cap.spec.chips[i].id} {pc[i]:.0f}' for i in srt[:4])})")
    by_op = collections.defaultdict(float)
    for (ci, tag), sec in pr["per_tag"].items():
        dev = cap.spec.chips[ci].id
        if tag < 0:
            by_op["(no program)"] += sec
            continue
        e = entries[order[tag]] if tag in order else None
        pid = next((rg["pid"] for rg in e["ranges"] if dev in rg["devices"]), None) if e else None
        by_op[names.get((tag, pid), "?")] += sec
    print(f"  the chips' runs by op (s, all chips): " + "; ".join(f"{k[:40]} {v:.0f}" for k, v in
                                                            sorted(by_op.items(), key=lambda kv: -kv[1])[:12]))
    count_join = {}
    if cj_idx:
        from orrery import countjoin as _cj  # noqa: PLC0415
        from orrery.system import tile_info as _ti  # noqa: PLC0415
        for _i in cj_idx:
            _r, _dev = mc.runs[_i], cap.spec.chips[_i].id
            _progs = out.get(_dev) or out.get(str(_dev)) or []
            _co = lambda t, _r=_r: (lambda xy: xy[0] | (xy[1] << 6))(_ti(_r, t)[0])  # noqa: E731
            _f = _cj.analyze(_r, [tuple(p) for p in _progs], _co)
            count_join[str(_dev)] = _f
            _st = [x for x in _f if x["kind"] == "staged"]
            _on = [x for x in _f if x["kind"] == "once"]
            _pc = [x for x in _f if x["kind"] == "paced"]
            print(f"count-join (chip {_dev}): {len(_st)} staged join(s), {len(_on)} once-each join(s) below the "
                  f"total, {len(_pc)} paced through another counted join (for review)" + ("" if _f else ": none"), flush=True)
            for _x in (_st + _on + _pc)[:20]:
                print(f"  {_x['kind']}: " + _cj.line(_x), flush=True)
    if args.kcores:
        _rows = 0
        with open(args.kcores, "w") as _f:
            _f.write("chip,n,x,y,risc,start,end\n")
            for _dev, _lst in sorted(out.get("_kcore", {}).items()):
                for _n, _x, _y, _rv, _s, _e in _lst:
                    _f.write(f"{_dev},{_n},{_x},{_y},{_rv},{'' if _s == 0xFFFFFFFF else _s},{'' if _e == 0xFFFFFFFF else _e}\n")
                    _rows += 1
        print(f"kcores: {_rows} rows -> {args.kcores}", flush=True)
    if args.zones_csv:
        from orrery import zones as _zones  # noqa: PLC0415
        _names = _zones.elf_zone_ids(cap.root)
        if args.zones_names:  # (--zones-names: the names the ELF table lacks, from the compile log's pragma lines)
            for _k, _v in _zones.pragma_zone_ids(args.zones_names).items():
                _names.setdefault(_k, _v)
        _paddr = cap.bundle.programs[0].hal("PROFILER")[0]
        _rows = 0
        with open(args.zones_csv, "w") as _f:
            _f.write(f"ARCH: blackhole, CHIP_FREQ[MHz]: 1350, Max Compute Cores: 130\n{_zones.CSV_HEADER}\n")
            for _i, _c in enumerate(cap.spec.chips):
                _r = mc.runs[_i]
                for _key, (_vx, _vy) in sorted(_c.extra.get("workers", {}).items()):
                    _px, _py = _r.virtual_to_physical(_vx, _vy)
                    _t = mc.workers[_i][tuple(map(int, _key.split(",")))]
                    for _rv, _risc in enumerate(_zones.RISCS):
                        _a = _paddr + 4 * _zones.CONTROL_WORDS + _rv * 4 * _zones.VECTOR_WORDS
                        for _sid, _typ, _ts in sorted(_zones.sim_markers(_r.l1_read(_t, _a, 4 * _zones.VECTOR_WORDS)),
                                                      key=lambda m: m[2]):
                            if _typ in (0, 1):
                                _f.write(f"{_c.id},{_px},{_py},{_risc},{(_typ << 16) | _sid},{_ts},0,1,,0,"
                                         f"{_names.get(_sid, f'id{_sid}')},{'ZONE_START' if _typ == 0 else 'ZONE_END'},0,,\n")
                                _rows += 1
        print(f"zones: {_rows} marker rows of {len(cap.spec.chips)} chips -> {args.zones_csv}", flush=True)
    if args.out:
        # progs: every chip's programs as run, (enqueue n, go, end) in cycles, by device id
        progs = {str(dev): [list(x) for x in v] for dev, v in out.items() if not str(dev).startswith("_")}
        # kspans: per chip, each program's kernel span (the earliest *-KERNEL zone start, the latest end; cycles), in
        # the order of progs: the device profiler's op time (orrery_step_replay.py --kspan)
        kspans = {str(dev): [list(x) for x in v] for dev, v in out.get("_kspan", {}).items()}
        # kdetails (ORRERY_KDETAIL=1): per chip, each program's per-RISC kernel spans (B, N, T0, T1, T2 earliest start,
        # the same latest end; cycles), the cores' start spread, the longest and shortest core span
        kdetails = {str(dev): v for dev, v in out.get("_kdetail", {}).items()}
        args.out.write_text(json.dumps({"steps_us": steps, "ops": {k: v for k, v in ops.items()},
                                        "prof": {k: v for k, v in pr.items() if k != "per_tag"},
                                        "prof_by_op": by_op, "wall": w, "progs": progs, "kspans": kspans, "kdetails": kdetails,
                                        "drisc": out.get("_drisc"),
                                        # (the snapshot mode the run took, for orrery_pair's comparison with the approximate
                                        # mode's form)
                                        "snap_changed": bool(snap_changed),
                                        # (--snap-catchup: the catch-up records written; absent: none taken)
                                        **({"snap_catchup": catchup.records} if catchup is not None else {}),
                                        # (done: every chip's queue ran to its end; False when --until cut the run: the
                                        # step is then the cut, a lower bound. end: the cycle the run stopped at)
                                        "done": bool(out["_done"]), "end": out.get("_end"),
                                        # (diag: the run's diagnostics, capture.diag_summary: 0-byte NoC transfers,
                                        # NoC responses left at a DONE, stray CB writes ...; a watcher arm stops on
                                        # some of them)
                                        "diag": diag_summary(out.get("_diag")),
                                        # (count_join: --count-join's staged joins per chip, orrery/countjoin.py)
                                        **({"count_join": count_join} if cj_idx else {})}, indent=0))


if __name__ == "__main__":
    main()
