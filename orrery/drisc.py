"""DRAM tiles' RISCs (DRISC) in a multichip run: a program that runs on DRAM cores beside
the captured enqueues, booted from the device's own L1 image of those cores.

The capture's fast-dispatch dump holds no DRAM-core program (tt-metal launches it by slow dispatch). What orrery needs is
what the device's DRAM cores held once it was launched: their whole L1 (128 KB: the firmware, its mailbox and launch
message, the kernel's config region as slow dispatch wrote it, the kernel's own data), read back on the device right
after the launch, one image a DRAM core. orrery then
  1. makes the DRAM tiles (`add_tiles`, before the engines start: Chip::add_dram_risc),
  2. writes each core's image into its tile, with what the host writes differently for this run patched in (`Patch`:
     words at an address, e.g. the kernel's runtime args, a table, a mailbox reset), its go message cleared,
  3. starts each core at its firmware's entry (the firmware sets the NIUs' modes, initializes the NoC, waits for go),
  4. writes go when the run wants the kernel to start (`go`).
Nothing here knows the program: which cores, the images, the entry and the patches are data (`DriscLaunch`). The W1
landing's form (in a GLM-5.3-Flash decode step the DRAM cores copy the next MoE layer's expert weights into the
experts op's L1: w1_landing.py) is built by `w1_launch`.
"""

from __future__ import annotations

import ctypes as C
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .carrier import Run, _ok, lib

RUN_MSG_GO = 0x80
RUN_MSG_DONE = 0x00
L1_BYTES = 128 * 1024
# tt-metal dev_mem_map.h (Blackhole): the DRISC's mailboxes_t at 64; the firmware after the mailboxes and its inline
# words; mailboxes_t's go_messages at the same offset as a Tensix core's (dev_msgs.h: the same struct)
MAILBOX_BASE = 64
FIRMWARE_BASE = 64 + 4432 + 64
TENSIX_MAILBOX_BASE = 96

_SIGS = False


def _sigs():
    global _SIGS
    L = lib()
    if not _SIGS:
        L.orrery_add_dram_risc.restype = C.c_int
        L.orrery_add_dram_risc.argtypes = [C.c_void_p, C.POINTER(C.c_uint32)]
        L.orrery_hart_start.restype = C.c_int
        L.orrery_hart_start.argtypes = [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32]
        _SIGS = True
    return L


def add_tiles(run: Run) -> int:
    """The DRAM tiles' RISCs on this chip (before run.start()); how many."""
    n = C.c_uint32()
    _ok(_sigs().orrery_add_dram_risc(run.h, C.byref(n)))
    return n.value


def hart_start(run: Run, tile: int, rv: int, pc: int) -> None:
    _ok(_sigs().orrery_hart_start(run.h, tile, rv, pc))


def go_addr_from(tensix_go: int) -> int:
    """The DRISC's go message from a Tensix program's (its HAL GO_MSG): the same offset in mailboxes_t."""
    return MAILBOX_BASE + tensix_go - TENSIX_MAILBOX_BASE


def elf_entry(path: str | Path) -> int:
    raw = Path(path).read_bytes()[:64]
    if raw[:4] != b"\x7fELF":
        raise ValueError(f"{path}: not an ELF")
    return struct.unpack_from("<I", raw, 24)[0]


@dataclass
class Core:
    """One DRAM core of one chip: its virtual NoC coordinate, its L1 image, the host's writes over it."""
    chip: int                      # index into the capture's chips
    virtual: tuple[int, int]
    image: bytes
    patches: list[tuple[int, bytes]] = field(default_factory=list)


@dataclass
class DriscLaunch:
    cores: list[Core]
    entry: int = FIRMWARE_BASE     # the firmware's entry (its ELF's e_entry)
    go_addr: int = 0               # the go message's signal word in the DRAM core's L1
    boot_cycles: int = 30000       # how long the firmware gets to boot before go may be written
    # host writes into worker cores' L1 before go: (chip, logical (x, y), address, bytes), e.g. what the program's
    # previous run left there (W1: the first layer's seals, as the last window of the step before writes them)
    worker_writes: list[tuple[int, tuple[int, int], int, bytes]] = field(default_factory=list)


def add_to_multichip(mc, launch: DriscLaunch) -> list[list[tuple[int, int]]]:
    """Writes the images (patched) and starts the cores at the firmware's entry; per chip [(tile, go address)]."""
    out: list[list[tuple[int, int]]] = [[] for _ in mc.runs]
    for core in launch.cores:
        r = mc.runs[core.chip]
        px, py = r.virtual_to_physical(*core.virtual)
        t = r.tile_at(px | (py << 6))
        if t < 0:
            raise ValueError(f"chip {core.chip}: DRAM core virtual {core.virtual} -> ({px},{py}) is no tile "
                             f"(add_tiles before the engines start)")
        im = bytearray(core.image)
        for addr, data in core.patches:
            im[addr:addr + len(data)] = data
        struct.pack_into("<I", im, launch.go_addr, 0xFFFFFFFF)  # (the firmware writes DONE at its boot)
        r.l1_write(t, 0, bytes(im))
        hart_start(r, t, 0, launch.entry)
        out[core.chip].append((t, launch.go_addr))
    for chip, (lx, ly), addr, data in launch.worker_writes:
        mc.runs[chip].l1_write(mc.workers[chip][(lx, ly)], addr, data)
    return out


# ---------------------------------------------------------------- the DRISC log (a diagnostic)
# Each DRAM tile's own data movement, as orrery times it: its DMA engine's reads (taken / landed) and the NoC commands
# its RISC issues (the posted writes of a copy, its semaphore writes ...), with the cycle of each. Off by default;
# turning it on changes no value (the records are kept beside the run). LOG_COLS: the columns of log_records' rows.
LOG_COLS = ("t0", "t1", "addr", "len", "far", "kind", "noc_kind", "posted", "noc")
LOG_KINDS = {0: "dma_taken", 1: "dma_landed", 2: "noc"}  # (noc_kind: 0 read, 1 write, 2 multicast, 3 inline, 4 atomic)


def _log_sigs():
    L = _sigs()
    if not getattr(L, "_drisc_log_sigs", False):
        L.orrery_drisc_log.restype = C.c_int
        L.orrery_drisc_log.argtypes = [C.c_void_p, C.c_int]
        L.orrery_drisc_log_count.restype = C.c_int
        L.orrery_drisc_log_count.argtypes = [C.c_void_p, C.c_uint32, C.POINTER(C.c_uint64)]
        L.orrery_drisc_log_get.restype = C.c_int
        L.orrery_drisc_log_get.argtypes = [C.c_void_p, C.c_uint32, C.c_uint64, C.c_uint64, C.POINTER(C.c_uint64)]
        L._drisc_log_sigs = True
    return L


def log_on(mc, on: int = 1) -> None:
    """The DRISC log on every chip's run (after the runs started): 1 on from now, 2 on and the records so far dropped,
    0 off (the records kept), 3 off and the records dropped."""
    L = _log_sigs()
    for r in mc.runs:
        _ok(L.orrery_drisc_log(r.h, on))


def log_records(run: Run, tile: int):
    """tile's DRISC log as a numpy uint64 array, a row of LOG_COLS a record, in the order taken."""
    import numpy as np  # noqa: PLC0415
    L = _log_sigs()
    n = C.c_uint64()
    _ok(L.orrery_drisc_log_count(run.h, tile, C.byref(n)))
    raw = np.zeros((n.value, 5), dtype=np.uint64)
    if n.value:
        _ok(L.orrery_drisc_log_get(run.h, tile, 0, n.value, raw.ctypes.data_as(C.POINTER(C.c_uint64))))
    out = np.empty((n.value, len(LOG_COLS)), dtype=np.uint64)
    out[:, 0:3] = raw[:, 0:3]
    out[:, 3] = raw[:, 3] & 0xFFFFFFFF
    out[:, 4] = raw[:, 3] >> 32
    for k, sh in ((5, 0), (6, 8), (7, 16), (8, 24)):
        out[:, k] = (raw[:, 4] >> sh) & 0xFF
    return out


def log_dump(mc, started: list[list[tuple[int, int]]], path: str | Path, meta: dict | None = None,
             drop: bool = True) -> int:
    """Every started DRISC's log into path (.npz: one array a DRAM tile, key "c{chip}_t{tile}", columns LOG_COLS, and
    "meta": a JSON string with the columns, the tiles and `meta`), written a tile at a time; then (drop) the records
    dropped from the runs (log off). How many records."""
    import zipfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    n, tiles = 0, []
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i, lst in enumerate(started):
            for t, _ in lst:
                arr = log_records(mc.runs[i], t)
                with zf.open(f"c{i}_t{t}.npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, arr)
                tiles.append([i, t])
                n += len(arr)
        with zf.open("meta.npy", "w") as f:
            np.lib.format.write_array(f, np.array(json.dumps({"cols": LOG_COLS, "kinds": LOG_KINDS, "tiles": tiles,
                                                              **(meta or {})})))
    if drop:
        log_on(mc, 3)
    return n


def go(mc, started: list[list[tuple[int, int]]]) -> None:
    """Go for every started DRAM core (the firmware jumps into the kernel), now."""
    for i, lst in enumerate(started):
        for t, addr in lst:
            mc.runs[i].l1_write(t, addr, bytes([0, 0, 0, RUN_MSG_GO]))  # (go_msg_t: the signal in its last byte)


# ---------------------------------------------------------------- W1's landing (GLM-5.3-Flash: w1_landing.py)

def _find_words(image: bytes, words: list[int], lo: int = 0) -> int:
    pat = struct.pack(f"<{len(words)}I", *[w & 0xFFFFFFFF for w in words])
    at = image.find(pat, lo)
    if at < 0:
        raise ValueError("W1: the DRISC's runtime args are not in its image")
    return at


def w1_table_stride(table: list[int]) -> int:
    """A W1 DRISC table's words a layer.  The table: a header [layers, C, slot, block, ..] (5 words), the layers'
    entries (the kernel's stride 3 + max(C, 8): tag, w1, w2, then the experts), then, from a kernel with W1X
    (GLM53_W1X, drisc_w1.cpp X0 = 5 + layers * stride), the X table (x_on 0 / 1 at its head, then its own words).  A
    table without W1X ends with the layers' entries, so (len - 5) / layers is its stride; with the X table after them
    it is not (a W1X table rewritten with a stride from its whole length loses the X table, and the DRISC stops on a
    NoC coordinate out of range)."""
    layers, c = int(table[0]), int(table[1])
    s = 3 + max(c, 8)
    x0 = 5 + layers * s
    if x0 == len(table) or (x0 < len(table) and int(table[x0]) in (0, 1)):
        return s
    if x0 < len(table) and _x_flags(int(table[x0])) and _x_chain(table, x0, layers) is not None:
        return s  # (x_on with the tests' flags, GLM53_W1X_TEST: its head word not 1, its lists chaining as the kernel's)
    return (len(table) - 5) // max(1, layers)  # (an older kernel's table: the layers' entries only)


def _x_flags(word: int) -> bool:
    """An X table's head word with x_on (drisc_w1.cpp: bit 0 x_on, bits 4 .. 7 the tests' switches
    GLM53_W1X_TEST, bits 8 .. 23 the DMA piece in 64 B, bit 24 GLM53_W1X_DMA=2: the region parts' DMA with two reads
    in flight, one on each TX stream, three slots; the kernel reads x_on as (word & 0xF) == 1). A head word with bit 24
    set is W1X too (its seals and stretch)."""
    return (word & 0xF) == 1 and word < 1 << 25


def _lists_chain(table: list[int], x0: int, rl: int, end: int) -> bool:
    """The 8 bank lists whose offsets (from the X table's start x0) are at rl chain from the first to `end` (each list:
    its count n, then n x 4 words)."""
    offs = [int(v) for v in table[rl:rl + 8]]
    if len(offs) < 8:
        return False
    for b in range(8):
        lst = x0 + offs[b]
        nxt = x0 + offs[b + 1] if b < 7 else end
        if lst >= len(table) or lst + 1 + 4 * int(table[lst]) != nxt:
            return False
    return True


def _x_chain(table: list[int], x0: int, layers: int) -> list[dict] | None:
    """The W1X regions of the X table at x0, by the kernel's layout (drisc_w1.cpp, three forms: the windows at
    x0 + 11 without the pacing words GLM53_W1X_PACE, x0 + 13 with them, x0 + 14 when word 13 holds the O table's
    offset, GLM53_W1X_O): the one whose 8 bank lists after the windows chain exactly to their end (the O table's start,
    or the table's end) is taken, and with it the O table's (o_proj's region: its chunk bytes, its address, then
    windows and lists as the X table's, the lists' offsets from x0 too). Per region: name, chunk bytes, its L1 address,
    rw (the first window's word: per MoE layer j the tag to wait off, the tag to fill, the packed copy's address) and
    rl (the 8 lists' offsets); the x region's also "banks", where the 8 words a DRISC finds its bank by start (x0 + 3
    without the pacing words, else x0 + 5). None when no layout fits."""
    for d in (14, 13, 11):
        xw = x0 + d
        rl = xw + 3 * layers
        if rl + 8 > len(table) or int(table[rl]) != d + 3 * layers + 8:
            continue
        o0 = x0 + int(table[x0 + 13]) if d == 14 and int(table[x0 + 13]) != 0 else 0
        if o0 and (o0 + 2 + 3 * layers + 8 > len(table) or o0 <= rl):
            continue
        if not _lists_chain(table, x0, rl, o0 or len(table)):
            continue
        out = [{"name": "x", "chunk": int(table[x0 + 1]), "addr": int(table[x0 + 2]), "rw": xw, "rl": rl,
                "banks": x0 + (3 if d == 11 else 5)}]
        if o0:
            orl = o0 + 2 + 3 * layers
            if int(table[orl]) != o0 - x0 + 2 + 3 * layers + 8 or not _lists_chain(table, x0, orl, len(table)):
                continue
            if int(table[o0 + 1]) != 0:
                out.append({"name": "o", "chunk": int(table[o0]), "addr": int(table[o0 + 1]), "rw": o0 + 2, "rl": orl})
        return out
    return None


def w1x_layout(table: list[int]) -> dict | None:
    """A W1 DRISC table's W1X parts (drisc_w1.cpp): {"x0", "flags" (the X table's head word), "xor" (what the
    DRISC's seals carry over the readers': a's bit 15, 0x8000, when the tests' bits 4 .. 6 ask for a seal no reader
    takes, GLM53_W1X_TEST bogus / nodma / nowrite), "regions": [x, and o with GLM53_W1X_O] (_x_chain), "banks": the
    8 words a DRISC finds its bank by (bank b's first gate | up core's NoC x, its runtime arg 1)}; None without W1X
    (no X table, x_on 0) or when no known layout fits."""
    layers = int(table[0])
    x0 = 5 + layers * w1_table_stride(table)
    if x0 + 3 > len(table) or not _x_flags(int(table[x0])) or int(table[x0 + 2]) == 0:
        return None
    regions = _x_chain(table, x0, layers)
    if regions is None:
        return None
    flags = int(table[x0])
    return {"x0": x0, "flags": flags, "xor": 0x8000 if flags & 0x70 else 0, "regions": regions,
            "banks": [int(table[regions[0]["banks"] + b]) for b in range(8)]}


def w1x_waits_any(table: list[int], region: dict) -> bool:
    """Whether a W1X region's windows wait for the region's seal to be 0 (drisc_w1.cpp's newer form: a window's
    wait word a flag, non-zero; the reader after the experts op clears the seal after its reads, whichever seal it found,
    and the DRISC copies once it reads 0) rather than for one reader's tag (the older form: the wait word the window
    before's fill tag, the reader taking that exact seal). True when a window's non-zero wait word is no window's fill
    tag."""
    layers, rw = int(table[0]), region["rw"]
    fills = {int(table[rw + 1 + 3 * j]) for j in range(layers)}
    return any(int(table[rw + 3 * j]) not in fills and int(table[rw + 3 * j]) != 0 for j in range(layers))


def w1x_bank_list(table: list[int], layout: dict, region: dict, bank: int) -> list[tuple[int, int, int, int]]:
    """Bank `bank`'s list of a W1X region: per core (NoC x, y, a, its first chunk k in the bank's packed copy)."""
    x0 = layout["x0"]
    lst = x0 + int(table[region["rl"] + bank])
    return [tuple(int(v) for v in table[lst + 1 + 4 * i:lst + 5 + 4 * i]) for i in range(int(table[lst]))]


def w1_layers(ops: list[int], tables: list[list[int]], op_ints: dict | None = None) -> dict[int, int]:
    """Each armed experts op's W1 table entry {enqueue n: layer}. The arming gives layer j's op the tag in the table's
    entry j (w1_landing.py: epoch << 6 | j + 1) among its runtime args, and the DRISC kernel counts only the ops
    that signal it (drisc_w1.cpp: window w, the w-th of them, copies layer (w + 1) mod layers). op_ints {n: the ints of
    its runtime args}: an op whose args hold exactly one entry's tag is that layer; one with none is not armed (left out:
    e.g. MTP's experts op in its verify step, 43 experts ops beside a 42-layer table, which the device arms not); one
    with several is taken by its order. Without op_ints, or when no op holds a tag (a capture of a kernel without the tags), the
    i-th op is entry i, the ops past the table's layers left out."""
    layers = min(int(t[0]) for t in tables)
    stride = w1_table_stride(tables[0])
    tags = {int(tables[0][5 + stride * j]): j for j in range(layers)}
    if op_ints:
        hits = {n: {tags[x] for x in op_ints.get(n, ()) if x in tags} for n in ops}
        if any(hits.values()):
            out = {}
            for i, n in enumerate(ops):
                if len(hits[n]) == 1:
                    out[n] = next(iter(hits[n]))
                elif len(hits[n]) > 1 and i < layers:
                    out[n] = i
            return out
    return {n: i for i, n in enumerate(ops) if i < layers}


def w1_table_one_layer(table: list[int], layer: int) -> list[int]:
    """The table with every layer's entry set to `layer`'s (so each window copies that layer), the header and any X
    table after the entries kept as they are (the approximate mode's sample rounds, tools/orrery_approx_step.py)."""
    s = w1_table_stride(table)
    layers = int(table[0])
    ent = list(table[5 + s * layer:5 + s * (layer + 1)])
    return list(table[:5]) + ent * layers + list(table[5 + s * layers:])


def w1x_region(table: list[int]) -> tuple[int, set[int]] | None:
    """A W1 DRISC table's W1X part (drisc_w1.cpp's X table after the layers' entries, x_on at its head): the x
    region's L1 address (the X table's word 2, the host's at the start: the same on every reader core) and the set of
    the X table's words (the windows' tags among them, an O table's too); None without W1X (no X table, or x_on 0). The
    words after word 2 changed with the kernel (w1x_layout): only words 0 and 2 are read here, and the reader's tag is
    taken from its own runtime args (orrery.fill.x_seals). The head word's x_on is its bit 0 (the tests'
    switches GLM53_W1X_TEST in bits 4 .. 23)."""
    s = w1_table_stride(table)
    x0 = 5 + int(table[0]) * s
    if x0 + 2 < len(table) and _x_flags(int(table[x0])) and int(table[x0 + 2]) != 0:
        return int(table[x0 + 2]), {int(w) for w in table[x0:]}
    return None


def w1x_windows(table: list[int]) -> tuple[int, int] | None:
    """A W1X X table's place: (x0, xw), xw the first window's word of the x region (per MoE layer j: the tag to wait
    off, the tag to fill, the packed copy's address; w1x_layout). None without W1X or with no known layout."""
    lay = w1x_layout(table)
    return None if lay is None else (lay["x0"], lay["regions"][0]["rw"])


def w1x_table_one_window(table: list[int], window: int) -> list[int]:
    """The table with every window's three words (tag to wait off, tag to fill, the copy's address) of every W1X region
    (x, and o with GLM53_W1X_O) set to `window`'s, so that each window's parts wait for and fill as the step's window
    `window` does (the approximate mode's sample rounds: the DRISC counts its own windows, which do not follow the
    rounds' layers); a table without W1X as it is."""
    lay = w1x_layout(table)
    if lay is None:
        return list(table)
    layers = int(table[0])
    t = list(table)
    for r in lay["regions"]:
        rw = r["rw"]
        ent = t[rw + 3 * window:rw + 3 * window + 3]
        for j in range(layers):
            t[rw + 3 * j:rw + 3 * j + 3] = ent
    return t


def w1_late(record: str | Path, rec: dict, env: dict | None = None) -> tuple[int, str]:
    """The W1 landing's late slots (mailbox word 11, GLM53_W1_LATE: slots k .. copied at their reader's start, not in
    the window before; the kernel reads it only with the cut switch, word 14) the run had, and where it came from:
    ORRERY_W1_LATE if set (an override, e.g. 0 for a launch that does not write word 11: every slot copied in the
    window before); else the record's "late"; else the run's environment (`env`, or the dump/env.json of the capture
    the record sits in: GLM53_W1_LATE); else 0."""
    import os  # noqa: PLC0415

    v = os.environ.get("ORRERY_W1_LATE", "")
    if v != "":
        return int(v), "ORRERY_W1_LATE"
    if "late" in rec:
        return int(rec["late"]), "the record"
    if env is None:
        p = Path(record).resolve().parent / "dump" / "env.json"
        env = json.loads(p.read_text()) if p.exists() else None
    if env is not None:
        from . import dump_names  # noqa: PLC0415

        if "GLM53_W1_LATE" not in env and not dump_names.recorded(env, "GLM53_"):
            # (a program-dump capture records GLM53_* only with TT_METAL_PROGRAM_DUMP_ENV=GLM53_: dump_names)
            return 0, "not recorded (the capture's env.json holds no GLM53_*: TT_METAL_PROGRAM_DUMP_ENV=GLM53_ was not set)"
        return int(env.get("GLM53_W1_LATE", "0") or 0), "the capture's environment (GLM53_W1_LATE)"
    return 0, "none recorded"


def w1_launch(record: str | Path, images: str | Path, image_record: str | Path | None, go_addr: int,
              columns: list[int], entry: int = FIRMWARE_BASE, mailbox_words: int = 16 + 4 * 128,
              steady: bool = True, env: dict | None = None) -> DriscLaunch:
    """The W1 landing's DRISCs (8 a chip, `record`: the capture's JSON record of the run's W1Landing.start; `images`: the
    8 DRISCs' L1 of chip 0 read back on the device after a start, `image_record` that start's record): per chip and
    bank, the bank's image with the run's runtime args (in place of the image's, found by their values), the run's
    table for the chip's mesh column at the table's address, and the mailbox as `start` writes it (zeros, word 9 the
    generation, word 11 the late slots (w1_late; `env`: the run's environment if not next to the record), word 14 the
    cut switch; the ring of window records after word 16). `columns`: each chip's mesh column (the run's chip order;
    the record's runtime args are the same on every chip)."""
    rec = json.loads(Path(record).read_text())
    late, _ = w1_late(record, rec, env)
    img_rec = json.loads(Path(image_record).read_text()) if image_record else rec
    raw = Path(images).read_bytes()
    n_banks = len(rec["cores"])
    if len(raw) != n_banks * L1_BYTES:
        raise ValueError(f"{images}: {len(raw)} bytes, not {n_banks} x {L1_BYTES}")
    cols = len(rec["tables"])
    if (img_rec["stage"], img_rec["mailbox"]) != (rec["stage"], rec["mailbox"]):
        raise ValueError(f"W1: the image's kernel was built for stage / mailbox {img_rec['stage']} / {img_rec['mailbox']}, "
                         f"the run's are {rec['stage']} / {rec['mailbox']}")
    if img_rec["table"] != rec["table"] and not (rec["stage"] + 2 * max(t[3] for t in rec["tables"]) <= img_rec["table"]
                                                 or img_rec["table"] + 4 * max(len(t) for t in rec["tables"]) <= rec["stage"]):
        raise ValueError(f"W1: the image's table address {img_rec['table']} is inside the run's stage")
    cores = []
    n_chips = len(columns)
    for chip in range(n_chips):
        for b in range(n_banks):
            image = raw[b * L1_BYTES:(b + 1) * L1_BYTES]
            at = _find_words(image, img_rec["rt"][b])  # (chip 0's, bank b's args in the image)
            rt = rec["rt"][b]  # (chip 0's: the args are virtual coordinates, the same on every chip)
            patches = [(at, struct.pack(f"<{len(rt)}I", *rt))]
            table = rec["tables"][columns[chip] % cols]
            # (the table at the image's own address too: the kernel's compile-time args are stage, mailbox, table, and the
            # table follows the stage's two blocks, so a landing of another block size (a BFP4 one) has its table
            # elsewhere than the image's build, which reads its own)
            tw = struct.pack(f"<{len(table)}I", *[w & 0xFFFFFFFF for w in table])
            patches.append((rec["table"], tw))
            if img_rec["table"] != rec["table"]:
                patches.append((img_rec["table"], tw))
            box = [0] * mailbox_words
            box[9] = int(rec.get("gen", 1))
            box[11] = late
            box[14] = int(rec.get("cut", 0))
            patches.append((rec["mailbox"], struct.pack(f"<{mailbox_words}I", *box)))
            cores.append(Core(chip, tuple(rec["nocs"][b]), image, patches))
    # steady: the landing as the step before's last window left it (the device's replays run back to back: window w
    # fills layer w + 1, the last one the first layer of the next replay): each op core's C seals of the first layer
    # (its tag | the slot's expert << 16, 64 bytes after each slot's block). Without it the run's first layer reads all
    # from DRAM (a cold start)
    writes = []
    if steady:
        # (the tables' header [layers, C, slot, block, 0] is the landing's own: a BFP4 landing's slot is not BFP8's, which
        # an older record's "slot" / "block" held)
        hdr = {(t[1], t[2], t[3]) for t in rec["tables"]}
        c, slot, block = hdr.pop() if len(hdr) == 1 else (rec["c"], rec["slot"], rec["block"])
        for chip in range(n_chips):
            t = rec["tables"][columns[chip] % cols]
            tag, experts = t[5], t[5 + 3:5 + 3 + c]
            for s_ in range(c):
                seal = struct.pack("<I", (tag | (experts[s_] << 16)) & 0xFFFFFFFF) + bytes(60)
                for x in range(4, 12):
                    for y in range(8):
                        writes.append((chip, (x, y), rec["addr"] + s_ * slot + block, seal))
                for q in range(32):
                    writes.append((chip, (q % 4, q // 4), rec["addr"] + s_ * slot + block, seal))
    return DriscLaunch(cores, entry=entry, go_addr=go_addr, worker_writes=writes)
