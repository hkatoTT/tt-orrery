"""Data a capture could not keep, put in DRAM before the programs that read it (capture.run_sequence's extra).

A capture's snapshots hold only the buffers an enqueue's arguments point at up to TT_METAL_PROGRAM_DUMP_SNAP_KB (64 KB):
a large tensor that steers a kernel's work is zeros on orrery. The GLM-5.3-Flash head's argmax and top16 scan the logits
(1,216 pages of 4 KB a chip in a speculative decode step) and take a faster path on zeros (argmax: its slow path every
face, top16: every value under its threshold), so their times are off by 1.5x / 0.46x. `logits`
puts N(0, 1) fp32 values there just before each such program, the same values on each chip and enqueue (seeded by
the chip and the enqueue), as tiles interleaved over the DRAM banks: page i in bank i % banks at the buffer's address
+ (i // banks) x 4096.

`logits(cap, source=...)` puts a saved [rows, vocab] array of logits there instead (`load_logits`: .npy of float32 /
float16, or a torch file of one tensor), for scans whose time depends on the values (the GLM-5.3-Flash argmax's fast
path takes a face only when it holds a positive value: N(0, 1) has one in every face, a real model's logits in ~70 % of
them, and in 30 % on the vocab's last chips). Chip d gets the vocab columns d x per_chip .. (per_chip = ceil(vocab /
chips), the head's mesh split, chip k = device id k) and a program's tile rows the source's rows 0, 1, .. (cycled);
columns past the vocab or past per_chip are 0 (the head's zero-padded weight rows), each page a tile in the face order.

`picks` puts top-k picks (distinct uint32 indices, U(0, n) without replacement) in DRAM before the programs whose RISC
loops read them: a sparse attention's indexer picks its keys on the Tensix (scores, a top-k sort), which orrery does not
compute, so on orrery the picks are what DRAM held (zeros) and every query reads the same few keys, where the device's
read a scattered set (GLM-5.3-Flash's long-context decode: a step's DRAM reads of the latent cache).
"""

from __future__ import annotations

import os
import struct
import sys

import numpy as np

from .capture import _seq_program

# kernel name -> (runtime arg: the logits' address, compile-time arg: column tiles, runtime arg: the core's tile row)
LOGITS_READERS = {"argmax": (0, 1, 3), "top16": (0, 1, 2)}
PAGE = 4096  # an fp32 tile
BANKS = 8


def _int(v) -> int:
    return int(v)


def load_logits(path) -> np.ndarray:
    """A saved logits array [rows, vocab] (any leading dims folded into rows) from .npy (float32 / float16 / bfloat16
    stored as uint16 with a name ending in .bf16.npy) or a torch file holding one tensor."""
    path = str(path)
    if path.endswith(".npy"):
        a = np.load(path, mmap_mode="r")
        if path.endswith(".bf16.npy"):
            a = (np.asarray(a, dtype=np.uint32) << 16).view(np.float32)
    else:
        import torch  # noqa: PLC0415

        a = torch.load(path, map_location="cpu", weights_only=False).float().numpy()
    return np.asarray(a).reshape(-1, np.asarray(a).shape[-1])


def tiles_of(block: np.ndarray) -> bytes:
    """A [32 R, 32 C] float32 block as R x C fp32 tiles, row-major over the tiles, each in the face order (faces
    (0, 0), (0, 1), (1, 0), (1, 1) of 16 x 16, each row-major): the pages of an interleaved TILE tensor."""
    r, c = block.shape[0] // 32, block.shape[1] // 32
    t = np.ascontiguousarray(block, dtype=np.float32).reshape(r, 32, c, 32).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(t.reshape(r, c, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5)).tobytes()


def logits(cap, readers: dict | None = None, source=None, chips: int | None = None, shift: int = 0):
    """extra(entry, chip) for capture.run_sequence: the logits of each program whose kernels include a reader:
    N(0, 1), or `source`'s values (an array [rows, vocab] or a path for load_logits; `chips`: the vocab's split,
    default the capture's device count; chip d gets the slice of chip (d + shift) mod chips, e.g. to run one chip on
    the slice the slowest device chip scans)."""
    readers = LOGITS_READERS if readers is None else readers
    memo = {}
    src = load_logits(source) if isinstance(source, (str, bytes)) or hasattr(source, "__fspath__") else source
    n_chips = [chips]

    def chip_count(entry):
        if n_chips[0] is None:
            devs = set()
            for e in getattr(cap, "seq", None) or [entry]:
                for rg in e.get("ranges", []):
                    devs.update(rg["devices"])
            n_chips[0] = max(devs) + 1 if devs else 1
        return n_chips[0]

    def from_source(dev, n_pages, ct, entry):
        rows, vocab = src.shape
        tr = n_pages // ct
        per = -(-vocab // chip_count(entry))
        c0 = ((dev + shift) % chip_count(entry)) * per
        block = np.zeros((tr * 32, ct * 32), dtype=np.float32)
        w = max(0, min(ct * 32, per, vocab - c0))
        if w:
            ridx = np.arange(tr * 32) % rows
            block[:, :w] = np.asarray(src[:, c0:c0 + w], dtype=np.float32)[ridx]
        return tiles_of(block)

    def pages_of(entry, rg):
        key = (entry["n"], rg["pid"])
        if key not in memo and not any(nm in readers for nm in cap.program(rg["pid"]).kernel_names):
            memo[key] = None  # (no reader: the enqueue's runtime args not read at all)
        if key not in memo:
            prog = _seq_program(cap, entry, rg)
            hit = None
            for k in prog.d["kernels"]:
                spec = readers.get(k["name"])
                if spec is None:
                    continue
                ai, wi, ti = spec
                rts = [v for v in k["runtime_args"].values() if v]
                ct = k["compile_time_args"]
                ct = [int(x) for x in str(ct).strip("[]").split(",")] if not isinstance(ct, list) else ct
                if rts:
                    hit = (_int(rts[0][ai]), (max(_int(v[ti]) for v in rts) + 1) * int(ct[wi]), int(ct[wi]))
                break
            memo[key] = hit
        return memo[key]

    def extra(entry, dev):
        out = []
        for rg in entry["ranges"]:
            if dev not in rg["devices"]:
                continue
            hit = pages_of(entry, rg)
            if hit is None:
                continue
            addr, n_pages, ct = hit
            if src is not None:
                vals = from_source(dev, n_pages, ct, entry)
            else:
                rng = np.random.default_rng((entry["n"] << 8) | dev)
                vals = rng.standard_normal(n_pages * (PAGE // 4), dtype=np.float32).tobytes()
            for i in range(n_pages):
                out.append(("D", i % BANKS, 0, addr + (i // BANKS) * PAGE, vals[i * PAGE:(i + 1) * PAGE]))
        return out

    return extra


# kernel name -> the CBs (by index) of its cores that a RISC's data-dependent loop reads after the Tensix wrote them.
# orrery computes no tile data, so those CBs keep what L1 held (zeros in the step), and the loop takes another path than
# on the device's values:
#  - rt_compute (the decode MoE's routing, moe_route.route_only): the scores (CB 16) and the choice keys (CB 17), fp32,
#    which rt_common.hpp's top_k scans per token row (rt_reader, rt_writer and the compute's unpack thread). On zeros
#    it inserts the first 8 of 288 keys only (28 shifts a row); on the device's values ~35 (~130 shifts), and the
#    chip-0 zones T-TOPK / R-ROUTE / W-ROUTE were 0.53 / 0.77 / 0.70 of the device's, 0.86 / 0.87 / 0.85 with
#    U(0, 1) values.
#  - moe_decode_route (the prefill MoE's routing, deepseek_prefill.moe_decode_route): the scores (CB 16) and the choice
#    keys (CB 17) its writer's top k scans per token row. On zeros every token takes the first K of 288 experts, a mesh
#    column whose experts lie elsewhere gets no pair, and the plan's table (tpair) holds none: the prefill combine read
#    no Y (8,192 tokens a column, 38 cores: 234 us on orrery against the device's 593)
L1_FILL = {"rt_compute": (16, 17), "moe_decode_route": (16, 17)}


def l1(cap, cbs: dict | None = None, inner=None, seed: str | None = None):
    """extra(entry, chip) for capture.run_sequence: U(0, 1) fp32 values in each listed kernel's CBs on its cores
    before its program, the same values in each listed CB of a core (the routing's choice keys are its scores plus the
    bias, 0 with the synthetic weights' spread routing), seeded by the enqueue, the chip and the core (then `inner`'s
    records).

    seed "occ" (or ORRERY_FILL_L1_SEED=occ; default "enqueue"): seeded by the listed kernel's
    occurrence in the whole capture (its k-th program, as l1_from's keys) in place of the enqueue number, so two
    captures of one model whose programs differ elsewhere (an A / B that adds or removes programs before a routing:
    every later enqueue number shifts) give each layer's routing the same values in both arms (with the enqueue seed every MoE layer of the two arms
    draws another routing)."""
    cbs = L1_FILL if cbs is None else cbs
    memo = {}
    seed = seed or os.environ.get("ORRERY_FILL_L1_SEED", "enqueue")
    if seed not in ("enqueue", "occ"):
        raise ValueError(f"fill.l1 seed {seed!r}: enqueue or occ")
    occ_of = {}
    if seed == "occ":
        for kern in cbs:
            ns = sorted({e["n"] for e in cap.seq for rg in e["ranges"] if kern in cap.program(rg["pid"]).kernel_names})
            for i, n in enumerate(ns):
                occ_of.setdefault(n, i)

    def hits(entry, rg):
        key = (entry["n"], rg["pid"])
        if key not in memo:
            out = []
            if any(nm in cbs for nm in cap.program(rg["pid"]).kernel_names):
                prog = _seq_program(cap, entry, rg)
                table = prog.d.get("circular_buffers", {})
                for k in prog.d["kernels"]:
                    want = cbs.get(k["name"])
                    if want is None:
                        continue
                    for i, c in enumerate(sorted(k["runtime_args"], key=lambda s: tuple(map(int, s.split(","))))):
                        x, y = (int(v) for v in c.split(","))
                        here = {d["index"]: d for d in table.get(c, [])}
                        regions = [(here[j]["address"], here[j]["size"]) for j in want if j in here]
                        if regions:
                            out.append((x, y, i, regions))
            memo[key] = out
        return memo[key]

    def extra(entry, dev):
        out = []
        for rg in entry["ranges"]:
            if dev not in rg["devices"]:
                continue
            for x, y, i, regions in hits(entry, rg):
                key = occ_of[entry["n"]] if occ_of else entry["n"]
                rng = np.random.default_rng((key << 16) | (dev << 8) | i)
                vals = rng.uniform(0.0, 1.0, max(n for _, n in regions) // 4).astype(np.float32).tobytes()
                for addr, n in regions:
                    out.append(("L", x, y, addr, vals[:n]))
        return out + (inner(entry, dev) if inner is not None else [])

    return extra


def npz_items(path):
    """(key, array) of every member of an .npz, in the file's order: one pass over the zip (numpy's NpzFile looks each
    key up in a list, quadratic in the members: an l1_from file of 53,760 records took 35 s through it, about 1 s here).
    The arrays are numpy's own read of each member (the same bytes)."""
    import zipfile  # noqa: PLC0415

    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            name = info.filename
            if not name.endswith(".npy"):
                continue
            with zf.open(info) as f:
                yield name[:-4], np.lib.format.read_array(f, allow_pickle=False)


def l1_from(cap, path, inner=None):
    """extra(entry, chip) for capture.run_sequence: L1 bytes recorded from the device (or made from its values) in a
    kernel's CBs on its cores before its program, after `inner`'s records (so over `l1`'s U(0, 1) values there).

    `path` (.npz): keys "<kernel>|<occurrence>|<device id>|<x>,<y>|<cb index>" -> uint8 bytes (the occurrence may be a
    range "a-b": the same bytes for each of them), the occurrence the
    kernel's 0-based place among the capture's enqueues that run it (cap.seq order), x, y the core as the kernel's
    runtime args name it; written at the CB's address in that program on that core. Keys
    "<kernel>|<occurrence>|<device id>|D|<bank>|<address>" put the bytes in DRAM bank `bank` at that address with the
    enqueue's snapshot (after it: a buffer the device's step had written before this enqueue, e.g. the routing an
    experts op reads, replaced by another step's). What the device's Tensix computed
    there steers a RISC loop that orrery runs but whose inputs it does not compute (a routing's top-k: which experts the
    next op reads); the values come from the device run whose times orrery is compared
    with (e.g. tools/orrery_route_fill.py from a decode step's router logits)."""
    recs: dict = {}

    def occs(o):  # ("a-b": the occurrences a .. b alike, one array for all of them: tools/orrery_cbrec_fill.py)
        lo, _, hi = o.partition("-")
        return range(int(lo), int(hi or lo) + 1)

    same: dict = {}  # (equal bytes kept once: a value replicated over the chips, e.g. an op test's 32 chips' copies)
    for key, arr in npz_items(path):
        parts = key.split("|")
        data = arr.tobytes()
        data = same.setdefault(data, data)
        if len(parts) == 6:  # (DRAM: kernel, occurrence, device, "D", bank, address)
            kern, occ, dev, _, bank, addr = parts
            for o in occs(occ):
                recs.setdefault(kern, {}).setdefault((o, int(dev)), []).append(("D", int(bank), int(addr), data))
            continue
        kern, occ, dev, xy, cb = parts
        x, y = (int(v) for v in xy.split(","))
        for o in occs(occ):
            recs.setdefault(kern, {}).setdefault((o, int(dev)), []).append((x, y, int(cb), data))
    occ_of = {}
    for kern in recs:
        ns = sorted({e["n"] for e in cap.seq for rg in e["ranges"] if kern in cap.program(rg["pid"]).kernel_names})
        occ_of[kern] = {n: i for i, n in enumerate(ns)}
    used = [0]
    memo = {}

    def cbs_of(entry, rg):
        key = (entry["n"], rg["pid"])
        if key not in memo:
            prog = _seq_program(cap, entry, rg)
            memo[key] = (set(prog.kernel_names), {c: {d["index"]: d for d in v}
                                                  for c, v in prog.d.get("circular_buffers", {}).items()})
        return memo[key]

    def extra(entry, dev):
        out = []
        for rg in entry["ranges"]:
            if dev not in rg["devices"]:
                continue
            names, table = None, None
            for kern, per in recs.items():
                occ = occ_of[kern].get(entry["n"])
                if occ is None or (occ, dev) not in per:
                    continue
                if names is None:
                    names, table = cbs_of(entry, rg)
                if kern not in names:
                    continue
                for x, y, cb, data in per[(occ, dev)]:
                    if x == "D":  # (y the bank, cb the address)
                        out.append(("D", y, 0, cb, data))
                        used[0] += 1
                        continue
                    d = table.get(f"{x},{y}", {}).get(cb)
                    if d is not None:
                        out.append(("L", x, y, d["address"], data[: d["size"]]))
                        used[0] += 1
        return (inner(entry, dev) if inner is not None else []) + out  # (after inner's: over `l1`'s U(0, 1) values)

    extra.used = used  # (records written so far: a run can report that the file matched its capture)
    return extra


def l1_from_dram(cap, path, kernel: str) -> dict:
    """The DRAM records of an `l1_from` file (keys "<kernel>|<occurrence>|<device id>|D|<bank>|<address>") for one
    kernel, by the capture's enqueue number: {n: {device id: [(bank, address, bytes)]}} (the occurrence the kernel's
    0-based place among the capture's enqueues that run it, as l1_from). A reader of the capture's snapshots that wants
    the step those records stand for (approx_step --fill-l1-from: the experts op's routing loads from route_build's
    w_all, orrery.moe_routing.summary `over`) reads these over the snapshot's."""
    ns = sorted({e["n"] for e in cap.seq for rg in e["ranges"] if kernel in cap.program(rg["pid"]).kernel_names})
    out: dict = {}
    for key, arr in npz_items(path):
        parts = key.split("|")
        if len(parts) != 6 or parts[0] != kernel or parts[3] != "D":
            continue
        lo, _, hi = parts[1].partition("-")  # (an occurrence range "a-b", as l1_from)
        dev, bank, addr, data = int(parts[2]), int(parts[4]), int(parts[5]), arr.tobytes()
        for occ in range(int(lo), int(hi or lo) + 1):
            if occ < len(ns):
                out.setdefault(ns[occ], {}).setdefault(dev, []).append((bank, addr, data))
    return out


def file_mark(path) -> str:
    """A fill file's content digest (a runs cache made with one file's values is not taken for another's: approx
    run_approx fills_mark)."""
    import hashlib  # noqa: PLC0415

    h = hashlib.blake2b(digest_size=12)
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


# The device's state of small control tensors in the profiled runs, where the capture's eager step held another:
# kernel name -> (runtime arg: the tensor's DRAM address, its bytes: a number or ("arg", i) the runtime arg i, the byte
# value), put in its page 0 (bank 0). Empty: an entry reader_decode_prepare -> (9, 32, 0x00) would write keep code 0
# (every user's history rolled back) for every user of KDA's verify step, as if the profiled runs (synthetic weights)
# accepted no draft, but a device profile of the step (decode_prepare's zones) shows the opposite: the rejected users'
# row move (PR-S-MV) takes 90 cycles on every reader core, i.e. no user is rolled back, as the capture's own eager keep
# codes (7, 7, 7, 7: the chip's 4 users kept whole, then 4 unused words) say; with code 0 orrery ran 48 row moves a core
# (about 3.5k cycles) the device does not run. The mechanism stays for another kernel's control words.
STATE_WORDS: dict = {}


# ttnn's layout programs (a tilize: row-major pages in DRAM -> tile pages in DRAM, interleaved over the banks). orrery
# computes no Tensix values (a PACR writes nothing), so a tilize's output on orrery is what its output CB held (zeros), and
# a no-device capture holds no device output either (its snapshots are the host's writes as the mock kept them). A
# tilize is a pure permutation of its input, so its tiles can be made from bytes the run does hold: the row-major data
# the host wrote, in the tilize's own snapshot. `layout` makes them and writes them before the next program on the chip
# (after the tilize ran: its writer put the CB's zeros there), so a later program that reads the tiles with a RISC loop
# whose path depends on the values (a scan: top16, argmax) reads the host's data, as on the device
# (without it orrery's top16 scanned zeros: 43.5 us against the device's 127).
# compute kernel name prefix -> the layout it makes; reader / writer: TensorAccessorArgs (.., the aligned page size) as
# their compile-time args and the buffer's address as their first common runtime arg.
LAYOUT_KERNELS = ("tilize",)


def _tilize_pages(rows: np.ndarray, esize: int) -> bytes:
    """[32 R, 32 C] elements of esize bytes (uint view) as R x C tiles, row-major over the tiles, each in the face order."""
    r, c = rows.shape[0] // 32, rows.shape[1] // 32
    t = rows.reshape(r, 32, c, 32).transpose(0, 2, 1, 3).reshape(r, c, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5)
    return np.ascontiguousarray(t).tobytes()


def layout(cap, inner=None, banks: int = BANKS, log=None):
    """extra(entry, chip) for capture.run_sequence: the tiles of each tilize program, made from the row-major data in
    its own snapshot, written with the snapshots of the next enqueue on the chip (then `inner`'s records). A tilize
    whose input the snapshot does not hold in full (a device op's output, or a record cut by the capture's cap) is left
    alone (counted in `layout.skipped`). Only for no-device captures (a device capture's snapshots hold the device's
    own tiles, written again at each enqueue)."""
    from .capture import snapshot_file  # noqa: PLC0415

    seq = list(getattr(cap, "seq", None) or [])
    order = {}  # chip -> its enqueue numbers in the capture's order
    for e in seq:
        for rg in e["ranges"]:
            for d in rg["devices"]:
                order.setdefault(d, []).append(e["n"])
    prev_of = {}  # (n, chip) -> the chip's enqueue before n
    for d, ns in order.items():
        ns = sorted(set(ns))
        for a, b in zip(ns, ns[1:]):
            prev_of[(b, d)] = a
    by_n = {e["n"]: e for e in seq}
    memo, made = {}, []
    stats = {"carried": 0, "skipped": 0, "why": {}}

    def skip(why):
        stats["skipped"] += 1
        stats["why"][why] = stats["why"].get(why, 0) + 1
        return None

    def snap(n, dev, addr):
        """{bank: bytes} of the chip's DRAM records at `addr` in enqueue n's snapshot (read by walking the record
        headers and seeking past the rest: a snapshot of a large capture is GBs, and the run keeps its own copies)."""
        sp = snapshot_file(cap.root / "dump", n)
        out = {}
        if sp is None:
            return out
        with open(sp, "rb") as f:
            while True:
                h = f.read(20)
                if len(h) < 20:
                    break
                kind, _, dv, x, _y, a, ln = struct.unpack("<BBHHHQI", h)
                if kind == ord("D") and dv == dev and a == addr:
                    out[x] = f.read(ln)
                else:
                    f.seek(ln, 1)
        return out

    def tiles(n, dev):
        """[(bank, address, bytes)] of the tilize's output pages on the chip, or None."""
        key = (n, dev)
        if key in memo:
            return memo[key]
        memo[key] = None
        entry = by_n.get(n)
        rg = next((r for r in (entry or {}).get("ranges", []) if dev in r["devices"]), None)
        if rg is None:
            return None
        names = cap.program(rg["pid"]).kernel_names
        if not any(nm.startswith(LAYOUT_KERNELS) for nm in names):
            return None
        prog = _seq_program(cap, entry, rg)
        rd = wr = None
        for k in prog.d["kernels"]:
            if "reader" in k["name"]:
                rd = k
            elif "writer" in k["name"]:
                wr = k
        try:
            src, dst = int(rd["common_runtime_args"][0]), int(wr["common_runtime_args"][0])
            stick, tpage = int(_ct_list(rd["compile_time_args"])[-1]), int(_ct_list(wr["compile_time_args"])[-1])
        except (TypeError, KeyError, IndexError, ValueError):
            return skip("args")
        esize = {4096: 4, 2048: 2}.get(tpage)
        if esize is None or stick % esize or (stick // esize) % 32:
            return skip("format")  # (a block float tile or a width not of whole tiles: not made here)
        width = stick // esize
        s = snap(n, dev, src)
        per = [s.get(b) for b in range(banks)]
        if any(p is None for p in per):
            return skip("no input record")
        pages = min(len(p) for p in per) // stick
        if pages == 0:
            return skip("no input record")
        # the output's tiles from the writer's cores: [start_id, tiles across, tile rows] (writer_unary_interleaved_
        # start_id_wh): its last tile bounds what is written (a buffer's rows rounded up to the banks are not data)
        wt = width // 32
        try:
            last = max(int(v[0]) + (int(v[2]) - 1) * wt + int(v[1]) for v in wr["runtime_args"].values() if v)
        except (TypeError, ValueError, IndexError):
            return skip("args")
        ht = -(-last // wt)
        if ht * 32 > pages * banks:
            return skip("input short")
        dt = np.uint32 if esize == 4 else np.uint16
        rows = np.empty((ht * 32, width), dtype=dt)
        for r in range(ht * 32):
            b, o = r % banks, (r // banks) * stick
            rows[r] = np.frombuffer(per[b], dtype=dt, count=width, offset=o)
        raw = _tilize_pages(rows, esize)
        out = [(i % banks, dst + (i // banks) * tpage, raw[i * tpage:(i + 1) * tpage]) for i in range(last)]
        stats["carried"] += 1
        memo[key] = out
        made.append(key)  # (the tiles of the last 4 chip-enqueues made kept, for a launch blob packed twice; a tile set
        while len(made) > 4:  # let go is made again if asked: 64 kept 640 MB on a 512-row argmax op-test capture, which
            memo.pop(made.pop(0), None)  # then ran out of a 12 GiB memory limit with the run's own snapshot memo)
        return out

    def extra(entry, dev):
        out = []
        p = prev_of.get((entry["n"], dev))
        if p is not None:
            t = tiles(p, dev)
            if t:
                out = [("D", b, 0, a, data) for b, a, data in t]
        return out + (inner(entry, dev) if inner is not None else [])

    extra.stats = stats
    return extra


def state(cap, words: dict | None = None, inner=None):
    """extra(entry, chip) for capture.run_sequence: STATE_WORDS' bytes in page 0 (bank 0) of each listed kernel's
    tensor before its program (then `inner`'s records, e.g. logits)."""
    words = STATE_WORDS if words is None else words
    memo = {}

    def hits(entry, rg):
        key = (entry["n"], rg["pid"])
        if key not in memo:
            out = []
            if any(nm in words for nm in cap.program(rg["pid"]).kernel_names):
                prog = _seq_program(cap, entry, rg)
                for k in prog.d["kernels"]:
                    spec = words.get(k["name"])
                    rts = [v for v in k["runtime_args"].values() if v]
                    if spec is not None and rts:
                        ai, size, byte = spec
                        n = _int(rts[0][size[1]]) if isinstance(size, tuple) else size
                        if _int(rts[0][ai]):  # (no tensor: a form of the kernel that does not read it)
                            out.append((_int(rts[0][ai]), bytes([byte]) * n))
            memo[key] = out
        return memo[key]

    def extra(entry, dev):
        out = []
        for rg in entry["ranges"]:
            if dev in rg["devices"]:
                for addr, data in hits(entry, rg):
                    out.append(("D", 0, 0, addr, data))
        return out + (inner(entry, dev) if inner is not None else [])

    return extra


# kernel name -> how to find a top-k picks tensor it reads ([.., N, k] uint32 row-major, DRAM interleaved: page q a
# query's k picks) and the picks' range, as ("rt", i) a runtime arg of the kernel's first core, ("rtmax", i) the largest
# runtime arg i over its cores (a core's last query + 1), ("ct", i) a compile-time arg, or an int; "upto": ("ct", i, m)
# compile-time arg i times m; "nargs": only when the kernel's runtime args have this length (a form that reads them).
#  - shard_cand (GLM-5.3-Flash's sharded DSA indexer's candidates, kernels/dsa/shard_cand.cpp): RT 1 the top 512 of
#    this chip's pools (topk_split / topk_share / topk_large_indices of the scores [N, width], CT 0 width, CT 1 k), RT 4
#    a core's q1
#  - select_tokens (its mapped form, RT 6 / 7 the candidates of shard_cand): RT 0 the top 512 of the row's 4 k candidates
#    (topk_large_indices over plane 0 [N, 4 k]), CT 0 k, RT 4 a core's u1
# The picks are in the visible range when the step's positions are near the cache's end (the long-context speed tests'
# GLM53_TRACE_START: max_seq - 512): every pool visible, none -inf.
# "acc": (first, i): the kernel's TensorAccessorArgs chain starts at compile-time arg `first` and the picks' is its i-th
# (0-based; each accessor's words as tt-metal's tensor_accessor_args.h counts them: _accessor_len); its config word
# (tt-metal's ArgConfig: bit 0 Sharded, bit 1 IsDram) says where the picks are; when bit 1 is clear they are an L1 tensor
# (GLM53_DSA_SCORES_L1 puts the 32K forms' top-k indices in L1). shard_cand's chain is the scores' rows (CT 3), then
# the picks: the rows' config word is not the picks' (the two agree at 32K, both L1-interleaved; at 1M the rows are
# L1-sharded and the picks in DRAM: taking the rows' word left the picks unfilled and every query read the same keys,
# the split 316 against the device's 104 us).
# An L1-interleaved one (bit 0 clear too) is filled as the TensorAccessor reads it: page q in L1 bank
# q % n at address + (q // n) x the page (k x 4 bytes, L1-aligned) + the bank's offset, on the bank's core (the boot
# image's bank table BANK_TO_NOC_SCRATCH: the DRAM banks' NoC coordinates, the L1 banks', then the offsets; the core's
# logical x, y from the program's virtual_cores). An L1-sharded one is passed as is, with a warning.
PICKS_READERS = {
    "shard_cand": {"addr": ("rt", 1), "rows": ("rtmax", 4), "k": ("ct", 1), "upto": ("ct", 0, 1), "acc": (3, 1)},
    "select_tokens": {"addr": ("rt", 0), "rows": ("rtmax", 4), "k": ("ct", 0), "upto": ("ct", 0, 4), "nargs": 8},
}
DRAM_ALIGN = 64
L1_ALIGN = 16
_PICKS_L1_WARNED: set = set()


def _l1_banks(cap, prog) -> list[tuple[int, int, int]]:
    """(logical x, logical y, offset) of each L1 bank of the program's chip, from its boot image's bank table. A bank's
    core by its virtual (translated) coordinates: the program's virtual_cores where it lists the core, else the chip's
    translated Tensix grid (logical x i at tensix_columns[i], y j at tensix_rows[j]: the harvested columns are the
    translated grid's last; checked against every core the program lists)."""
    import struct  # noqa: PLC0415
    from .launch import _chip_json, boot_image  # noqa: PLC0415
    spec = _chip_json()
    nd = len(spec["dram_columns"]) * len(spec["dram_channel_rows"])
    nl = spec["firmware_l1_banks"]
    img = boot_image(cap.bundle, prog)[0]
    lo = prog.hal("BANK_TO_NOC_SCRATCH")[0]
    xy = struct.unpack_from(f"<{nl}H", img, lo + 4 * nd)  # (NoC 0's: the L1 banks after both NoCs' DRAM banks)
    offs = struct.unpack_from(f"<{nl}i", img, lo + 4 * nd + 4 * nl + 4 * nd)
    cols, rows = spec["tensix_columns"], spec["tensix_rows"]
    logical = {tuple(v): tuple(map(int, k.split(","))) for k, v in prog.d["virtual_cores"].items()}
    for (vx, vy), (lx, ly) in logical.items():
        if (lx < len(cols) and ly < len(rows)) and (cols[lx], rows[ly]) != (vx, vy):
            raise ValueError(f"fill.picks: the program's core {lx},{ly} is at NoC ({vx}, {vy}), not the translated "
                             f"grid's ({cols[lx]}, {rows[ly]})")
    out = []
    for b, v in enumerate(xy):
        vx, vy = v & 63, v >> 6
        c = logical.get((vx, vy))
        if c is None and vx in cols and vy in rows:
            c = (cols.index(vx), rows.index(vy))
        if c is None:
            raise ValueError(f"fill.picks: L1 bank {b} at NoC ({vx}, {vy}) is not a Tensix core")
        out.append((c[0], c[1], offs[b]))
    return out


def _accessor_len(ct: list, off: int) -> int | None:
    """The compile-time words of the TensorAccessorArgs whose config word is ct[off] (tt-metal's tensor_accessor_args.h
    NumArgsCT; ArgConfig bits: 0 Sharded, 1 IsDram, 2 RuntimeRank, 3 RuntimeNumBanks, 4 RuntimeTensorShape, 5
    RuntimeShardShape, 6 RuntimeBankCoords, 7 RuntimePageSize): interleaved, the config and the aligned page size (the
    config alone with a runtime page size); sharded, the config, the page size, then the rank, the bank count (its top bit
    the shard-contiguous flag), the tensor shape and the shard shape (rank words each) and the bank coordinates (two a
    word), each omitted when runtime. None when ct ends before the words it needs."""
    if off >= len(ct):
        return None
    cfg = int(ct[off])
    if not cfg & 1:
        return 1 if cfg & (1 << 7) else 2
    o = off + 2
    rank = nb = 0
    if not cfg & (1 << 2):
        if o >= len(ct):
            return None
        rank, o = int(ct[o]), o + 1
    if not cfg & (1 << 3):
        if o >= len(ct):
            return None
        nb, o = int(ct[o]) & 0x7FFFFFFF, o + 1
    o += (0 if cfg & (1 << 4) else rank) + (0 if cfg & (1 << 5) else rank) + (0 if cfg & (1 << 6) else (nb + 1) // 2)
    return o - off if o <= len(ct) else None


def _accessor_at(ct: list, first: int, i: int) -> int | None:
    """The compile-time index of the i-th TensorAccessorArgs config word of a chain starting at ct[first] (as a kernel's
    TensorAccessorArgs<a.next_compile_time_args_offset()> chain), None when ct is too short."""
    off = first
    for _ in range(i):
        n = _accessor_len(ct, off)
        if n is None:
            return None
        off += n
    return off if off < len(ct) else None


def _ct_list(ct) -> list:
    return ct if isinstance(ct, list) else [int(x) for x in str(ct).strip("[]").split(",") if x.strip()]


def _spec_val(spec, rts: list, ct: list) -> int:
    if isinstance(spec, int):
        return spec
    kind, i = spec[0], spec[1]
    if kind == "rt":
        return _int(rts[0][i])
    if kind == "rtmax":
        return max(_int(v[i]) for v in rts)
    if kind == "ct":
        return int(ct[i]) * (spec[2] if len(spec) > 2 else 1)
    raise ValueError(f"fill.picks: spec {spec!r}")


def picks(cap, readers: dict | None = None, inner=None, seed: int = 0):
    """extra(entry, chip) for capture.run_sequence: in each listed kernel's picks tensor, before its program, query q's
    k picks distinct U(0, upto) uint32 in a random order (as a top-k's rank order of random scores; seeded by `seed`,
    the enqueue, the chip and q; past upto 0xFFFFFFFF, the top-k's mark of a -inf pick), page q at bank q % BANKS, address + (q // BANKS) x the page (k x 4 bytes, DRAM-aligned);
    an L1-interleaved picks tensor at its L1 bank's core (PICKS_READERS' note); then `inner`'s records. A program
    whose kernels list none is passed as is."""
    readers = PICKS_READERS if readers is None else readers
    memo = {}

    def hits(entry, rg):
        key = (entry["n"], rg["pid"])
        if key not in memo and not any(nm in readers for nm in cap.program(rg["pid"]).kernel_names):
            memo[key] = ()
        if key not in memo:
            out = {}
            prog = _seq_program(cap, entry, rg)
            for k in prog.d["kernels"]:
                spec = readers.get(k["name"])
                rts = [v for v in k["runtime_args"].values() if v]
                if spec is None or not rts:
                    continue
                if "nargs" in spec and len(rts[0]) != spec["nargs"]:
                    continue
                ct = _ct_list(k["compile_time_args"])
                banks = None  # (None: DRAM-interleaved)
                acc = _accessor_at(ct, *spec["acc"]) if "acc" in spec else None
                if acc is not None and not (int(ct[acc]) >> 1) & 1:
                    if int(ct[acc]) & 1:
                        if key not in _PICKS_L1_WARNED:
                            _PICKS_L1_WARNED.add(key)
                            print(f"fill.picks: enqueue {entry['n']}: {k['name']}'s picks are an L1-sharded tensor (its "
                                  f"accessor config ct[{acc}] = {ct[acc]}): not filled, the run reads "
                                  "what L1 held (zeros on a no-device capture)", file=sys.stderr)
                        continue
                    banks = _l1_banks(cap, prog)
                addr = _spec_val(spec["addr"], rts, ct)
                if addr:
                    out[addr] = (_spec_val(spec["rows"], rts, ct), _spec_val(spec["k"], rts, ct),
                                 _spec_val(spec["upto"], rts, ct), banks)
            memo[key] = tuple((a, *v) for a, v in sorted(out.items()))
        return memo[key]

    def extra(entry, dev):
        out = []
        for rg in entry["ranges"]:
            if dev not in rg["devices"]:
                continue
            for addr, rows, k, upto, banks in hits(entry, rg):
                align = DRAM_ALIGN if banks is None else L1_ALIGN
                page = -(-k * 4 // align) * align
                for q in range(rows):
                    rng = np.random.default_rng([seed, entry["n"], dev, q])
                    n = min(k, upto)
                    v = np.full(k, 0xFFFFFFFF, dtype=np.uint32)  # (past upto: -inf's mark, as the top-k's)
                    v[:n] = rng.choice(upto, size=n, replace=False).astype(np.uint32)
                    if banks is None:
                        out.append(("D", q % BANKS, 0, addr + (q // BANKS) * page, v.tobytes()))
                    else:
                        x, y, off = banks[q % len(banks)]
                        # ('A': the bank's core may be outside the reading program; an 'L' record there is dropped)
                        out.append(("A", x, y, addr + (q // len(banks)) * page + off, v.tobytes()))
        return out + (inner(entry, dev) if inner is not None else [])

    return extra


XSEAL_READERS = ("decode_matmul_weights",)  # (GLM-5.3-Flash's decode_matmul with DM_LANDING: region A's seal check)


def x_seal_records(runtime_args: dict, region: int, tags, seen: set | None = None, xor: int = 0) -> list:
    """x_seals' records for one kernel: per core ("x,y" -> its runtime args) whose args hold `region` followed by
    (region B, tag, a) with the tag in `tags` and 0 < a < 2^16, the 'L' record of the 64-byte seal ((tag << 16) | a) ^ xor
    at `region` (one a core; `seen`: the cores already sealed for this program; xor: what the DRISC's seal carries over
    the reader's, 0x8000 for the tests' seal no reader takes, orrery.drisc.w1x_layout)."""
    seen = set() if seen is None else seen
    out = []
    for xy, rt in runtime_args.items():
        if not rt or xy in seen:
            continue
        v = [int(x) for x in rt]
        for i in range(len(v) - 3):
            if v[i] == region and v[i + 2] in tags and 0 < v[i + 3] < 1 << 16:
                seen.add(xy)
                x, y = (int(c) for c in xy.split(","))
                out.append(("L", x, y, region,
                            struct.pack("<I", (((v[i + 2] << 16) | v[i + 3]) ^ xor) & 0xFFFFFFFF) + bytes(60)))
                break
    return out


def x_seals(cap, region, tags, inner=None, readers=XSEAL_READERS):
    """extra(entry, chip) for capture.run_sequence: W1X's x region sealed, just before each reader's go, as the step's
    DRAM cores leave it (drisc_w1.cpp's x part: the next KDA layer's x_proj chunks into the region at `region` on
    the reader's cores, then the 64-byte seal (tag << 16) | a). A reader is a kernel of `readers` whose runtime args on a
    core hold `region` followed by (region B, tag, a) with the tag one of the W1 table's X words (`tags`, drisc.w1x_region)
    and 0 < a: its seal check (decode_matmul_weights.cpp DM_LANDING: region A only on that exact seal, else DRAM) then
    passes and it reads its first `a` chunks from L1, as in the step whose DRISC copy finished before the reader (a copy
    cut at the next experts op's start would leave some cores reading DRAM: not modelled). The approximate mode's local
    kinds run on a system without DRAM cores (approx_step --local-apart), so without this the x arm's readers read DRAM
    as the arm without W1X does, and a W1X design's decode_matmul difference comes out near 0 (+16 against the
    exact mode's +286 us). The region's chunk bytes are left as they are (their values do not change
    the times). An arm whose readers ask for no chunks (GLM53_W1X_READ=0, a = 0) gets no record.
    `region` may instead be a list of (address, tags, xor), one per W1X region (x_proj's, o_proj's with GLM53_W1X_O;
    xor 0x8000 for the tests' seal no reader takes, orrery.drisc.w1x_layout), `tags` then unused."""
    if isinstance(region, (list, tuple)):
        regs = [(int(r_), {int(t) for t in tg_}, int(x_)) for r_, tg_, x_ in region]
    else:
        regs = [(int(region), {int(t) for t in tags}, 0)]
    memo: dict = {}
    used = [0]

    def seals_of(entry, rg):
        key = (entry["n"], rg["pid"])
        if key not in memo:
            hit = []
            if any(nm in readers for nm in cap.program(rg["pid"]).kernel_names):
                prog = _seq_program(cap, entry, rg)
                seen: set = set()
                for k in prog.d["kernels"]:
                    if k["name"] in readers:
                        for r_, tg_, x_ in regs:
                            hit += x_seal_records(k.get("runtime_args") or {}, r_, tg_, seen, x_)
            memo[key] = hit
        return memo[key]

    def extra(entry, dev):
        out = []
        for rg in entry["ranges"]:
            if dev in rg["devices"]:
                h = seals_of(entry, rg)
                out += h
                used[0] += len(h)
        return (inner(entry, dev) if inner is not None else []) + out

    def records(entry):  # (the entry's seal records, chip aside: one a core)
        seen, out = set(), []
        for rg in entry["ranges"]:
            for r in seals_of(entry, rg):
                if (r[1], r[2]) not in seen:
                    seen.add((r[1], r[2]))
                    out.append(r)
        return out

    extra.used = used  # (seals written so far)
    extra.records = records
    return extra
