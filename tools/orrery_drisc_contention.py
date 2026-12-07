"""DRISC DMA reads against Tensix DRAM reads on orrery, one chip (the device side of this bench is not shipped: it
needs DRAM-core DMA support in tt-metal).
The readers are the DRAM write-queue bench's captured G program (test_dram_wq_bench.py, kernels/dram_wq_bench.cpp role
0, the 64 gate | up cores; `all`: every-bank reads as in the channel bench, `b0`: bank-0 reads, the args made here as
the test makes them); the DRISCs are the device's own L1 images of chip 0's role-0 DRAM cores right after a waiting
launch of kernels/drisc_window.cpp (the test's DRC_IMAGES), their runtime args patched to free-running (signals 0) and
their mailbox cleared, started at the firmware's entry and given go (orrery.drisc). One chip, one clock: so

  R   the readers alone (the DRISCs never started)
  D   the DRISCs' windows before the readers' go (alone)
  C1  the readers' records with the DRISCs running (from DRISC go + `--lead` cycles)
  C2  the DRISCs' windows that start and end inside the readers' programs (`--reps` programs back to back)

and the same summaries as the test's "DRC" lines, next to the device's (the test's DRC_JSON output, drisc.json.gz) when
given.

    PYTHONPATH=. python tools/orrery_drisc_contention.py <dram_wq case dir> <image prefix> [--device drisc.json.gz]
        [--layouts all,b0] [--writes 0,1] [--reps 3] [--lead 60000] [--set k=v ..]
        [--blocks 16] [--landing ADDR] [--readers-only] [--dst-cols A-B] [--out out.json]
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery import drisc, launch  # noqa: E402
from orrery.bundle import Bundle, Program  # noqa: E402
from orrery.cache import default_timing  # noqa: E402
from orrery.carrier import Run  # noqa: E402

G_X0, G_X, G_SPAN, G_COUNT, PAGE, MAGIC, MHZ = 4, 8, 896, 90, 1088, 0xD3A1, 1350.0
LAYOUT = {"all": (0, 9, 8, 90), "b0": (0, 72, 8, 90), "b0r1": (0, 16, 1, 720), "b0r2": (0, 24, 2, 360),
          "b0dh": (0, 72, 8, 90, (2, 4), (1, 1)), "b0hd": (0, 72, 8, 90, (1, 1), (2, 4)),
          "b0ss": (0, 72, 8, 90, (1, 1), (1, 1)), "alldh": (0, 9, 8, 90, (2, 4), (1, 1)),
          # (a few readers beside the DRISCs, as mHC's beside W1's W2 copy)
          # lt<n>: n of the 64 cores read (core (x, y) of the G grid when (x + y) mod 64 / n is 0, the others count
          # 0), each one 2-page read (2,176 B) at a time over the 8 banks, 360 reads
          "lt8": (0, 9, 2, 360, (1, 1), (1, 1), 8), "lt16": (0, 9, 2, 360, (1, 1), (1, 1), 4),
          "lt32": (0, 9, 2, 360, (1, 1), (1, 1), 2), "lt64": (0, 9, 2, 360, (1, 1), (1, 1), 1),
          # (the response share) rc1: grid rows 1 and 5 (2 a column); rc8: all 64
          "rc1": (0, 9, 2, 360, (1, 1), (1, 1), "r15"), "rc8": (0, 9, 2, 360, (1, 1), (1, 1), 1)}
# a worker core's NoC (translated) coordinates from its logical ones (Blackhole: the same on every chip; the DRISC
# images' destination lists are these)
VX = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]


def reads_at(layout: str, x: int, y: int) -> bool:
    """whether G core (x, y) reads in this layout (lt<n>: (x - 4 + y) mod 64 / n == 0; rc1: rows 1 and 5)"""
    act = LAYOUT[layout][6] if len(LAYOUT[layout]) > 6 else 1
    if act == "r15":
        return y in (1, 5)
    return ((x - G_X0) + y) % act == 0


M32 = 0xFFFFFFFF
L1_BYTES = 128 * 1024


def reader_program(prog: Program, layout: str, slot: int) -> tuple[Program, int]:
    off, step, rp_, cnt = LAYOUT[layout][:4]
    lo, hi = LAYOUT[layout][4:6] if len(LAYOUT[layout]) > 4 else ((2, 4), (2, 4))
    d = copy.deepcopy(prog.d)
    rec = None
    for k in d["kernels"]:
        if k["name"] != "dram_wq_bench":
            continue
        any_args = next(iter(k["runtime_args"].values()))
        addr, rec = any_args[0], any_args[7]
        ra = {}
        for key in k["runtime_args"]:
            x, y = (int(v) for v in key.split(","))
            i = y * G_X + (x - G_X0)
            dd, gg = lo if y < 4 else hi
            ra[key] = [addr, i * G_SPAN + off, cnt if reads_at(layout, x, y) else 0, rp_, step, dd, gg, rec, slot]
        k["runtime_args"] = ra
    return Program(prog.path, d, prog.bins), rec


def g_only(prog) -> bool:
    ks = [k for k in prog.d["kernels"] if k["name"] == "dram_wq_bench"]
    return bool(ks) and all(k["compile_time_args"][1] == 0 for k in ks)


def boot_with_dram_tiles(bundle, prog, timing):
    """launch.boot without its cache, the DRAM tiles' RISCs made before the engine starts."""
    hv = prog.harvest_mask()
    mapper = Run(hv)
    pl = launch.plan(bundle, prog, mapper.virtual_to_physical, mapper.tile_at)
    run = Run(hv, timing)
    n = drisc.add_tiles(run)
    t_boot, _ = launch.apply_steps(run, launch.boot_steps(pl, 5_000_000))
    return run, pl, t_boot, n


def find_words(image: bytes, words: list[int]) -> int:
    pat = struct.pack(f"<{len(words)}I", *[w & M32 for w in words])
    at = image.find(pat)
    if at < 0:
        raise ValueError("the DRISC's runtime args are not in its image")
    return at


def images_of(images: str, layout: str, wr: int) -> str:
    """the DRISC images for a layout: <images>-<layout>-w<wr>, else those of the layout's DRISCs (the readers' layout
    does not change the DRISC's program: bank 0's DRISC for the b0* layouts, all 8 for the others): -b0- / -all-"""
    own = f"{images}-{layout}-w{wr}"
    if Path(f"{own}.json").exists():
        return own
    return f"{images}-{'b0' if layout.startswith('b0') else 'all'}-w{wr}"


def run_case(bundle, prog, layout, wr, images, timing, reps, lead, with_drisc, landing_to=None, dst_cols=None):
    rp, rec = reader_program(prog, layout, 0)
    run, pl, t_boot, n_dr = boot_with_dram_tiles(bundle, rp, timing)
    meta, raw, mailbox, ring_n = {}, b"", 0, 0
    if with_drisc:
        img = images_of(images, layout, wr)
        meta = json.loads(Path(f"{img}.json").read_text())
        raw = Path(f"{img}.bin").read_bytes()
        mailbox, ring_n = meta["mailbox"], meta["ring"]
    go_addr = drisc.go_addr_from(bundle.programs[0].hal("GO_MSG")[0])
    tiles = []
    if with_drisc:
        for i, (nx, ny) in enumerate(meta["nocs"]):
            im = bytearray(raw[i * L1_BYTES:(i + 1) * L1_BYTES])
            rt = list(meta["rt"][i])
            at = find_words(bytes(im), rt)
            rt[3] = 0  # free-running: every window at once until the stop
            if wr and landing_to is not None:
                rt[5] = landing_to
            if wr and dst_cols is not None:  # (--dst-cols) bank i's DRISC writes only the cores (x, i), x in A..B
                xs = range(dst_cols[0], dst_cols[1] + 1)
                rt = rt[:8] + [len(xs)] + [v for x in xs for v in (VX[x], i + 2)]
            struct.pack_into(f"<{len(rt)}I", im, at, *[w & M32 for w in rt])
            struct.pack_into(f"<{16 + 2 * ring_n}I", im, mailbox, *([0] * (16 + 2 * ring_n)))
            struct.pack_into("<I", im, go_addr, 0xFFFFFFFF)
            px, py = run.virtual_to_physical(nx, ny)
            t = run.tile_at(px | (py << 6))
            if t < 0:
                raise ValueError(f"DRAM core {nx, ny} -> ({px},{py}) is no tile ({n_dr} DRAM tiles made)")
            run.l1_write(t, 0, bytes(im))
            drisc.hart_start(run, t, 0, drisc.FIRMWARE_BASE)
            tiles.append(t)
        run.run(t_boot + 30000)
        for t in tiles:
            run.l1_write(t, go_addr, bytes([0, 0, 0, drisc.RUN_MSG_GO]))
        t_dgo = t_boot + 30000
        run.run(t_dgo + lead)
    t_now = t_dgo + lead if with_drisc else t_boot
    # (no read-only ranges: they are addresses on every tile, and the DRISCs' DMA lands in their own L1 there)
    steps = [st for st in launch.program_steps(rp, pl, False) if st[0] != "readonly"]
    progs = []
    for k in range(reps):
        launch.apply_steps(run, steps)
        t_e, done = run.run(t_now + 50_000_000)
        if not done:
            raise RuntimeError(f"{layout} w{wr}: reader program {k} not done by {t_e}")
        times = run.done_times(len(pl.cores))
        recs = []
        for cr in pl.cores:
            w = struct.unpack_from("<16I", run.l1_read(cr.tile, rec, 64))
            if w[0] != (MAGIC << 16) | 0:
                continue
            recs.append((cr.logical, w[2], (w[3] - w[2]) & M32))
        progs.append({"start": min(r[1] for r in recs), "end": max(r[1] + r[2] for r in recs), "rc": rc_split(layout, recs, dst_cols),
                      "slowest": max(r[2] for r in recs), "rows": recs, "done": max(times)})
        run.set_done([], 0, 0, 0)
        t_now = max(times) + 2000
        run.run(t_now)
    out = {"readers": progs, "drisc": []}
    for t in tiles:
        box = struct.unpack_from(f"<{16 + 2 * ring_n}I", run.l1_read(t, mailbox, 4 * (16 + 2 * ring_n)))
        nwin = box[1]
        ring = [(box[16 + 2 * (w % ring_n)], box[16 + 2 * (w % ring_n) + 1]) for w in range(max(0, nwin - ring_n), nwin)]
        out["drisc"].append({"windows": nwin, "ring": ring})
    return out


def rc_split(layout, recs, cols):
    """(--dst-cols) the active readers' mean read (cycles) in the written columns and in the others"""
    if cols is None or not layout.startswith("rc"):
        return None
    cnt = LAYOUT[layout][3]
    tg = [dt / cnt for (x, y), t0, dt in recs if reads_at(layout, x, y) and cols[0] <= x <= cols[1]]
    ot = [dt / cnt for (x, y), t0, dt in recs if reads_at(layout, x, y) and not cols[0] <= x <= cols[1]]
    return [tg, ot]


def rc_rows(rs, layout) -> str:
    """(rc layouts) the active readers' mean read (cycles) per grid row, median of the row's cores and programs"""
    if not layout.startswith("rc"):
        return ""
    cnt, rows = LAYOUT[layout][3], {}
    for p in rs:
        for (x, y), t0, dt in p["rows"]:
            if reads_at(layout, x, y):
                rows.setdefault(y, []).append(dt / cnt)
    return " ".join(f"{y}:{statistics.median(v):.0f}" for y, v in sorted(rows.items()))


def rc_line(rs) -> str:
    tg = [v for p in rs if p.get("rc") for v in p["rc"][0]]
    ot = [v for p in rs if p.get("rc") for v in p["rc"][1]]
    if not tg or not ot:
        return "(no other columns)"
    return (f"written columns {statistics.median(tg):.0f} (p90 {sorted(tg)[int(0.9 * len(tg))]:.0f}), other columns "
            f"{statistics.median(ot):.0f} (p90 {sorted(ot)[int(0.9 * len(ot))]:.0f})")


def device_rc(dev, layout, cols):
    """(--dst-cols) the device's RC numbers from DRC_JSON: per arm (R / C1w<wr>) the active readers' mean read (cycles) in
    the columns `cols` (A, B) and in the others; the writing arms of the spec "cols:A-B" only"""
    if dev is None or cols is None:
        return {}
    a0, a1 = cols
    spec = f"cols:{a0}-{a1}"
    cnt = LAYOUT[layout][3]
    out = {}
    for a in dev["arms"]:
        if a["layout"] != layout or "readers" not in a:
            continue
        if a["arm"] == "C" and a.get("write", 0) and a.get("dst", "") != spec:
            continue
        key = "R" if a["arm"] == "R" else f"C1w{a.get('write', 0)}"
        tg, ot = out.setdefault(key, ([], []))
        for chip in a["readers"]:
            for sl, x, y, t0, dt in chip:
                if reads_at(layout, x, y):
                    (tg if a0 <= x <= a1 else ot).append(dt / cnt)
    return {k: (statistics.median(v[0]), statistics.median(v[1])) for k, v in out.items() if v[0] and v[1]}


def summarize(case, blocks, block, nbytes):
    rs = case["readers"]
    r_slow = statistics.median(p["slowest"] for p in rs) / MHZ if rs else float("nan")
    first = min(p["start"] for p in rs) if rs else 0
    last = max(p["end"] for p in rs) if rs else 0
    solo, under = [], []
    for d in case["drisc"]:
        for s, dur in d["ring"]:
            if s + dur <= first:
                solo.append(dur)
            elif s >= first and s + dur <= last:
                under.append(dur)
    f = lambda v: (statistics.median(v), blocks * block / statistics.median(v)) if v else (float("nan"), float("nan"))  # noqa: E731
    return {"r_us": r_slow, "r_bpc": nbytes / (r_slow * MHZ) if rs else float("nan"),
            "d_solo": f(solo), "d_under": f(under), "n_solo": len(solo), "n_under": len(under)}


def device_rows(dev, layout, blocks, block, nbytes):
    """The device's medians from DRC_JSON: R / C1 readers' slowest core a program (over chips and programs), D / C2
    windows (chip 0's DRISCs, over the reps)."""
    if dev is None:
        return {}
    out = {}
    for a in dev["arms"]:
        if a["layout"] != layout:
            continue
        key = a["arm"] + (f"w{a.get('write', 0)}" if a["arm"] != "R" else "")
        if "readers" in a:
            slow = []
            for chip in a["readers"]:
                per = {}
                for sl, x, y, t0, dt in chip:
                    per[sl] = max(per.get(sl, 0), dt)
                slow += list(per.values())
            k2 = "R" if a["arm"] == "R" else f"C1w{a.get('write', 0)}"
            out.setdefault(k2, []).extend(slow)
        if "drisc" in a:
            durs = [d for r in a["drisc"] for _, d in r["ring"]]
            k2 = f"Dw{a['write']}" if a["arm"] == "D" else f"C2w{a['write']}"
            out.setdefault(k2, []).extend(durs)
    res = {}
    for k, v in out.items():
        if not v:
            continue
        m = statistics.median(v)
        res[k] = (m / MHZ, nbytes / m) if k in ("R",) or k.startswith("C1") else (m, blocks * block / m)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", type=Path)
    ap.add_argument("images")
    ap.add_argument("--device", type=Path)
    ap.add_argument("--layouts", default="all,b0")
    ap.add_argument("--writes", default="0,1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lead", type=int, default=60000)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--landing", type=lambda s: int(s, 0), default=None, help="move the DRISCs' landing (L1 address)")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--readers-only", action="store_true", help="the readers alone, their time per grid row")
    ap.add_argument("--dst-cols", default="", help="A-B: bank b's DRISC writes only the G cores (x, b), x in A..B")
    args = ap.parse_args()
    timing = default_timing()
    for kv in args.set:
        k, v = kv.split("=")
        timing[k] = int(v)
    dev = json.load(gzip.open(args.device, "rt")) if args.device else None
    b = Bundle.load(args.case)
    prog = next(p for p in b.programs if g_only(p))
    block = 34816
    nbytes = 64 * G_COUNT * 8 * PAGE
    cbs = sorted((cb["address"], cb["address"] + cb["size"]) for cb in prog.cbs((G_X0, 0)))
    print(f"G program (dram_wq_bench): CBs on (4,0) {[(hex(a), hex(e)) for a, e in cbs]}; set {args.set or 'none'}; timing "
          f"dram_dma_bytes_per_cycle {timing.get('dram_dma_bytes_per_cycle')} piece {timing.get('dram_dma_piece')}",
          flush=True)  # fmt: skip
    results = {}
    if args.readers_only:
        for layout in args.layouts.split(","):
            r = run_case(b, prog, layout, 0, args.images, timing, args.reps, args.lead, False)
            rows = {}
            for p in r["readers"]:
                for (lx, ly), t0, dt in p["rows"]:
                    rows.setdefault(ly, []).append(dt / MHZ)
            line = " ".join(f"{y}:{statistics.median(v):.1f}" for y, v in sorted(rows.items()))
            print(f"KDRC {layout} R per grid row (us, median of the row's cores and programs) {line}", flush=True)
        return
    dcols = tuple(int(v) for v in args.dst_cols.split("-")) if args.dst_cols else None
    for layout in args.layouts.split(","):
        dv = device_rows(dev, layout, args.blocks, block, nbytes)
        drc = device_rc(dev, layout, dcols)
        r = run_case(b, prog, layout, 0, args.images, timing, args.reps, args.lead, False, dst_cols=dcols)
        sr = summarize(r, args.blocks, block, nbytes)
        dline = f"; device {dv['R'][0]:.1f} us, {dv['R'][1]:.1f} B/c" if "R" in dv else ""
        print(f"KDRC {layout} R   : readers' slowest core {sr['r_us']:.1f} us, {sr['r_bpc']:.1f} B/c{dline}", flush=True)
        if layout.startswith("rc"):
            dd = drc.get("R")
            print(f"KRC {layout} R   : a read {rc_line(r['readers'])}"
                  + (f"; device {dd[0]:.0f} / {dd[1]:.0f}" if dd else "") + f"; per row {rc_rows(r['readers'], layout)}",
                  flush=True)  # fmt: skip
        results[(layout, "R")] = sr
        for wr in [int(v) for v in args.writes.split(",")]:
            try:
                c = run_case(b, prog, layout, wr, args.images, timing, args.reps, args.lead, True, args.landing, dcols)
            except RuntimeError as e:  # (a pattern orrery's links never drain)
                print(f"KDRC {layout} C1{wr} : {e}", flush=True)
                continue
            s = summarize(c, args.blocks, block, nbytes)
            results[(layout, wr)] = s
            dd = dv.get(f"Dw{wr}")
            d1 = dv.get(f"C1w{wr}")
            d2 = dv.get(f"C2w{wr}")
            print(f"KDRC {layout} D{wr}  : a window {s['d_solo'][0]:.0f} cycles, {s['d_solo'][1]:.1f} B/c a bank "
                  f"({s['n_solo']} windows)" + (f"; device {dd[0]:.0f}, {dd[1]:.1f}" if dd else ""), flush=True)
            print(f"KDRC {layout} C1{wr} : readers' slowest core {s['r_us']:.1f} us, {s['r_bpc']:.1f} B/c"
                  + (f"; device {d1[0]:.1f} us, {d1[1]:.1f}" if d1 else ""), flush=True)  # fmt: skip
            if layout.startswith("rc"):
                dd = drc.get(f"C1w{wr}")
                print(f"KRC {layout} C1{wr} : a read {rc_line(c['readers'])}"
                      + (f"; device {dd[0]:.0f} / {dd[1]:.0f}" if dd else "")
                      + f"; per row {rc_rows(c['readers'], layout)}", flush=True)  # fmt: skip
            print(f"KDRC {layout} C2{wr} : a window {s['d_under'][0]:.0f} cycles, {s['d_under'][1]:.1f} B/c a bank "
                  f"({s['n_under']} windows)" + (f"; device {d2[0]:.0f}, {d2[1]:.1f}" if d2 else ""), flush=True)
    if args.out:
        args.out.write_text(json.dumps({f"{k[0]}:{k[1]}": v for k, v in results.items()}, indent=0))


if __name__ == "__main__":
    main()
