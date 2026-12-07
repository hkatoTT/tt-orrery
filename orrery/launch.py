"""Run one captured program on one chip under orrery, as the device ran it: the firmware boots from the
captured static L1, the kernel config region is laid out as fast dispatch writes it, a go message starts
the cores, and the run ends when every core's go message reads DONE.

    from orrery import bundle, launch
    b = bundle.Bundle.load("examples/captures/decode_matmul_x_proj")
    res = launch.run_program(b, b.programs[0])
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
import warnings
from pathlib import Path
from dataclasses import dataclass, field

from .bundle import DISPATCH_MODE_HOST, RUN_MSG_GO, Bundle, LaunchMsg, Program
from .cache import default_timing
from .carrier import Run

SOFT_RESET_ALL = 0x47800  # every RISC held in reset (RISCV_DEBUG_REGS_SOFT_RESET_0's reset value)
BRISC_RESET_BIT = 0x800


@dataclass
class CoreRun:
    logical: tuple[int, int]
    virtual: tuple[int, int]
    physical: tuple[int, int]
    tile: int
    done_t: int = 0


@dataclass
class Result:
    cores: list[CoreRun]
    t_go: int
    t_end: int
    boot_cycles: int
    wall_s: float
    stats: dict
    harts: dict = field(default_factory=dict)
    noc: list = field(default_factory=list)
    l1_held: int = 0
    run: object = None
    boot_wall_s: float = 0.0
    plan: object = None
    snapshot: dict = field(default_factory=dict)  # (run_program: the enqueue whose snapshot was written, bytes, warnings)

    @property
    def cycles(self) -> int:
        return self.t_end - self.t_go


def _patch_core_info(img: bytearray, core_info: tuple[int, int], probe: tuple[int, int], target: tuple[int, int],
                     grid: tuple[int, int]) -> None:
    """The static L1 is one core's; core_info.absolute_logical_x/y follow noc_size_x/y and the worker grid size
    (dev_msgs.h core_info_msg_t). Find that run of bytes in the CORE_INFO range and put the target's coordinates."""
    lo, size = core_info
    size = max(size, 512)  # the HAL may report 0 for it
    region = img[lo:lo + size]
    nx, ny = grid
    for i in range(len(region) - 6):
        if region[i] == nx and region[i + 1] == ny and region[i + 4] == probe[0] and region[i + 5] == probe[1]:
            img[lo + i + 4] = target[0]
            img[lo + i + 5] = target[1]
            return
    raise ValueError("core_info: could not find noc_size / absolute_logical in the static L1")


# The device profiler's control vector (tt_metal/hw/inc/hostdev/profiler_common.h, enum ControlBuffer): after the end
# indices of PROFILER_MAX_RISC_COUNT RISCs (host's, then device's) come FW_RESET_H, FW_RESET_L,
# DRAM_PROFILER_ADDRESS_DEFAULT, RUN_COUNTER, NOC_X, NOC_Y, FLAT_ID, CORE_COUNT_PER_DRAM. A core's markers go to DRAM
# bank FLAT_ID / CORE_COUNT_PER_DRAM at an offset by FLAT_ID % CORE_COUNT_PER_DRAM (kernel_profiler.hpp
# finish_profiler); the host writes each core its own FLAT_ID (tt_metal_profiler.cpp setControlBuffer), the firmware
# its NOC_X / NOC_Y at its first run. The PROFILER_MAX_RISC_COUNTs of the firmware builds seen:
PROFILER_RISC_COUNTS = (24, 5)
_FW_RESET_TO = {"noc_x": 4, "noc_y": 5, "flat_id": 6, "per_bank": 7}  # slots after FW_RESET_H (= 2 x the count)


def profiler_flat_ids(ref_harvest: int) -> tuple[dict[tuple[int, int], int], int]:
    """tt-metal's profiler numbering of a chip's cores (metal_soc_descriptor.cpp
    generate_physical_routing_to_profiler_flat_id): the reference chip's Tensix and Ethernet cores, NOC0 (physical)
    coordinates, the harvested ones left out, in (x, y) order, numbered from 0; and the cores one DRAM bank's profiler
    buffer holds (ceil(cores / the chip's DRAM views)). The host numbers the first chip of the board type so and gives
    every chip's core at the same virtual coordinate that number (tt_cluster.cpp
    generate_virtual_to_profiler_flat_id_mapping). The Ethernet cores: the chip data's live channels.
    -> ({(x, y) physical on the reference chip: id}, cores per bank)"""
    ch = _chip_json()
    cores = [(x, y) for i, x in enumerate(ch["tensix_columns"]) if not (ref_harvest >> i) & 1
             for y in ch["tensix_rows"]]
    live = int(ch["eth_live_mask"])
    cores += [(x, int(ch["eth_row"])) for c, x in enumerate(ch["eth"]["channels_x"]) if (live >> c) & 1]
    views = len(ch["dram_columns"]) * len(ch["dram_channel_rows"])
    ids = {c: i for i, c in enumerate(sorted(cores))}
    return ids, -(-len(ids) // views)


def profiler_control(img: bytes, lo: int, per_bank: int) -> int | None:
    """Where FW_RESET_H is in the control vector at `lo` (the slot 2 x PROFILER_MAX_RISC_COUNT): the layout whose
    CORE_COUNT_PER_DRAM slot holds per_bank (the host's value; profiler_flat_ids). None: no layout does (the profiler
    was off, or a firmware build not known): the image is left as it is."""
    for n in PROFILER_RISC_COUNTS:
        k = 2 * n + _FW_RESET_TO["per_bank"]
        if lo + 4 * k + 4 <= len(img) and struct.unpack_from("<I", img, lo + 4 * k)[0] == per_bank:
            return 2 * n
    return None


def find_profiler_control(img: bytes, lo: int, hi: int, like: bytes, fw_reset: int) -> int | None:
    """The control vector in [lo, hi) of an image whose layout (its mailbox) is not in the capture (an active Ethernet
    core's): the one 256-byte run, on a 4-byte boundary, holding the same host settings as `like` (a Tensix core's
    control vector, FW_RESET_H at fw_reset): DRAM_PROFILER_ADDRESS_DEFAULT, CORE_COUNT_PER_DRAM and the five
    DRAM_PROFILER_ADDRESS_*_0 after PROFILER_DISPATCH_CORE. None unless exactly one run does."""
    def key(b: bytes, at: int) -> tuple:
        w = struct.unpack_from("<64I", b, at)
        return w[fw_reset + 2], w[fw_reset + 7], w[fw_reset + 12:fw_reset + 17]

    want = key(like, 0)
    hits = [a for a in range(lo, min(hi, len(img) - 256) + 1, 4) if key(img, a) == want]
    return hits[0] if len(hits) == 1 else None


def patch_profiler_ids(img: bytearray, lo: int, fw_reset: int, flat_id: int, noc: tuple[int, int]) -> None:
    """One core's own FLAT_ID and NOC_X / NOC_Y in its profiler control vector (at `lo`, FW_RESET_H at fw_reset)."""
    struct.pack_into("<3I", img, lo + 4 * (fw_reset + _FW_RESET_TO["noc_x"]), noc[0], noc[1], flat_id)


_PROF_WARNED: set = set()


def _warn_profiler_once(msg: str) -> None:
    if msg not in _PROF_WARNED:
        _PROF_WARNED.add(msg)
        warnings.warn(msg, stacklevel=3)


class Unsupported(ValueError):
    """A program the capture does not carry enough of to run (e.g. dataflow buffers in a capture without the dispatcher's config words)."""


def _group_pieces(prog: Program, group: dict, base: int) -> list:
    """One kernel group's kernel config pieces, in dispatch's order, as (address, bytes) or (address, kernel) for a
    kernel's runtime args (they differ by core); the same for every core of the group."""
    lm: LaunchMsg = group["launch"]
    out = []
    kernels = prog.kernels()
    rta = lm.rta_offset
    for kid in group["kernel_ids"]:
        k = kernels[kid] if kid in kernels else kernels[kid & 0xFFFF]  # (a group may list handles with high bits set)
        for b, info in enumerate(k["binaries"]):
            p = info["processor_index"]
            blob = prog.bins.get((k["id"], b))
            if blob is None:
                raise ValueError(f"kernel {k['name']}: binary {b} missing from the bundle")
            out.append((base + lm.kernel_text_offset[p], blob))
            out.append((base + rta[p][0], k))
            if k["common_runtime_args"]:
                ca = k["common_runtime_args"]
                out.append((base + rta[p][1], struct.pack(f"<{len(ca)}I", *ca)))
    return out


# (a payload range with this end is no range: its start is an argument word of the program on that core, for the
# diagnostics' persistent semaphores, Sim::add_payload_range / diag_psem_done)
PSEM_ARG_END = 0xFFFFFFFF


def psem_arg_ranges(prog: Program, group: dict | None, core: tuple[int, int], cbs: list) -> list[tuple[int, int]]:
    """The words a program's kernels on `core` take as arguments (runtime and common runtime args) that could be a
    global semaphore's L1 address there (in the unreserved L1, word aligned), as marker payload ranges
    (word, PSEM_ARG_END): the engine counts a persistent semaphore word's growth only at the DONEs of programs that take
    it so (a receiver's early increments from chips ahead land at the DONEs of other programs on the core and
    look like a count never set back)."""
    if group is None:  # (the core's group)
        group = next((g for g in prog.groups() if list(core) in [list(c) for c in g["core_list"]]), None)
        if group is None:
            return []
    top = prog.hal("DEFAULT_UNRESERVED")[0]  # (the engine's test is the CBs' top; any word above this is a candidate)
    l1 = prog.hal("BASE")[1]
    ck = f"{core[0]},{core[1]}"
    kernels = prog.kernels()
    vals = set()
    for kid in group["kernel_ids"]:
        k = kernels[kid] if kid in kernels else kernels[kid & 0xFFFF]
        for v in list(k["runtime_args"].get(ck, [])) + list(k["common_runtime_args"] or []):
            if top <= v < l1 and not v & 3:
                vals.add(v)
    return [(v, PSEM_ARG_END) for v in sorted(vals)]


def kernel_config_image(prog: Program, group: dict, core: tuple[int, int], base: int,
                        common: list | None = None) -> list[tuple[int, bytes]]:
    """(address, bytes) pieces dispatch writes into one core's kernel config region. `common`: the group's
    _group_pieces (made once a group)."""
    lm: LaunchMsg = group["launch"]
    pieces = []
    ck = f"{core[0]},{core[1]}"
    for addr, x in (common if common is not None else _group_pieces(prog, group, base)):
        if isinstance(x, dict):
            args = x["runtime_args"].get(ck, [])
            if args:
                pieces.append((addr, struct.pack(f"<{len(args)}I", *args)))
        else:
            pieces.append((addr, x))
    cfg = prog.d.get("cfg")
    if cfg is not None:  # (the buffers' tables as dispatch wrote them for this enqueue)
        pc = prog.d["program_config"]
        c = cfg["cores"].get(ck)
        if c and c["cb"]:
            pieces.append((base + pc["cb_offset"], bytes.fromhex(c["cb"])))
        if c and c["dfb"]:
            pieces.append((base + pc["dfb_offset"], bytes.fromhex(c["dfb"])))
    else:
        if prog.d["program_config"].get("dfb_size", 0):
            raise Unsupported(f"program {prog.id}: dataflow buffers (their table is in the rta records' cfg, which this capture lacks)")
        for cb in prog.cbs(core):
            pieces.append((base + lm.local_cb_offset + 16 * cb["index"],
                           struct.pack("<4I", cb["address"], cb["size"], cb["num_pages"], cb["page_size"])))
    for off, init, cores in prog.semaphores():
        if core in cores:  # (the program's semaphores here are all on its worker cores)
            pieces.append((base + lm.sem_offset[0] + off, struct.pack("<I", init)))
    return pieces


@dataclass
class Plan:
    """What dispatch would write for one program: per core, the static L1 image (its core_info), the kernel config
    pieces and the launch message; where the go message is. The static images are made when first asked for (only a
    boot needs them)."""
    cores: list[CoreRun]
    pieces: dict[tuple[int, int], list[tuple[int, bytes]]]
    launch: dict[tuple[int, int], bytes]
    launch_addr: int
    go_addr: int
    base: int
    unreserved: int
    dram: list = field(default_factory=list)  # (channel, address, bytes): tensors that steer control (dram_pieces)
    boot_src: tuple = None  # (boot image, probe core, CORE_INFO range, PROFILER range)
    # boot_profiler_ids: (FW_RESET_H's slot, {logical core: (its profiler FLAT_ID, its (x, y) physical)}); None: every
    # core keeps the probe core's control vector
    prof: tuple = None
    _static: dict = field(default=None, repr=False)

    @property
    def static(self) -> dict[tuple[int, int], bytes]:
        if self._static is None:
            img0, probe, core_info, (plo, psize) = self.boot_src
            self._static = {}
            for cr in self.cores:
                img = bytearray(img0)
                _patch_core_info(img, core_info, probe, cr.logical, (17, 12))
                # the profiler buffers hold the device's markers of earlier programs: clear them (the control vector,
                # its first 256 bytes, has the host's settings and stays)
                img[plo + 256:plo + psize] = bytes(psize - 256)
                if self.prof is not None:
                    flat, noc = self.prof[1][cr.logical]
                    patch_profiler_ids(img, plo, self.prof[0], flat, noc)
                self._static[cr.logical] = bytes(img)
        return self._static

    def static_id(self, logical: tuple[int, int]) -> tuple:
        """What a core's static image depends on beyond the boot image (reuse.py's content ids)."""
        return self.prof[1][logical] if self.prof is not None else ()


def boot_image(bundle: Bundle, prog: Program) -> tuple[bytes, tuple[int, int], str]:
    """L1 [0, unreserved) to boot from, the logical core it was read from, and where it came from: the capture's
    init image, else the static image with the init-time scratch rebuilt (scratch.py, provisional)."""
    unreserved = prog.d["l1"]["unreserved_base"]
    init = bundle.l1_init.get(prog.device_id)
    if init is not None:
        return init[:unreserved], (0, 0), "l1_init"
    static = bundle.l1_static.get(prog.device_id)
    if static is None:
        raise ValueError(f"no static L1 for device {prog.device_id}")
    from . import scratch  # noqa: PLC0415
    cores = sorted({c for g in prog.groups() for c in g["core_list"]}, key=lambda c: (c[1], c[0]))
    img = scratch.rebuild(bundle.root, static, unreserved, 0, [0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6], [0, 9],
                          prog.harvest_mask(), [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16],
                          [2, 3, 4, 5, 6, 7, 8, 9, 10, 11], len(cores), cores)
    return img, tuple(prog.d["l1_static"]["core"]), "l1_static + rebuilt scratch"


_CHIP_JSON = None


def _chip_json() -> dict:
    global _CHIP_JSON
    if _CHIP_JSON is None:
        import json  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        _CHIP_JSON = json.loads((Path(__file__).resolve().parents[1] / "engine" / "data" / "bh" / "chip.json").read_text())
    return _CHIP_JSON


def _tilize32(rows: bytes, n_rows: int, width: int = 32, elem: int = 4) -> list[bytes]:
    """[n_rows, 32] row-major elements -> 32 x 32 tiles, each as its four 16 x 16 faces, every face row-major."""
    tiles = []
    rb = width * elem
    for t in range(n_rows // 32):
        out = bytearray()
        for fr, fc in ((0, 0), (0, 16), (16, 0), (16, 16)):
            for r in range(16):
                row = (32 * t + fr + r) * rb
                out += rows[row + fc * elem:row + (fc + 16) * elem]
        tiles.append(bytes(out))
    return tiles


def dram_pieces(bundle: Bundle, prog: Program, image: bytes, virtual_to_physical) -> list[tuple[int, int, bytes]]:
    """(channel, address, bytes) to put in DRAM before the program: the bundle's saved tensors that the
    program's arguments point at, DRAM-interleaved in tiles, page i in bank i % banks at address + (i // banks) *
    page + the bank's offset, the bank's channel from the boot image's bank table (BANK_TO_NOC_SCRATCH: the NoC 0
    coordinates of the DRAM banks, then NoC 1's, then the L1 banks'; the offsets after)."""
    if not bundle.dram:
        return []
    args = prog.arg_values()
    spec = _chip_json()
    cols, groups = spec["dram_columns"], spec["dram_channel_rows"]
    n_banks = len(cols) * len(groups)
    lo = prog.hal("BANK_TO_NOC_SCRATCH")[0]
    xy = struct.unpack_from(f"<{2 * n_banks}H", image, lo)[:n_banks]
    n_l1 = spec["firmware_l1_banks"]
    offs = struct.unpack_from(f"<{n_banks}i", image, lo + 4 * n_banks + 4 * n_l1)
    chans = []
    for v in xy:
        px, py = virtual_to_physical(v & 63, v >> 6)
        ch = next(i * len(groups) + g for i, c in enumerate(cols) if c == px for g, rows in enumerate(groups)
                  if py in rows)
        chans.append(ch)
    out = []
    for buf in bundle.dram:
        m = buf["meta"]
        addr = m.get("address")
        if addr is None or addr not in args:
            continue
        mc = m.get("memory_config", "")
        if "DRAM" not in mc or "INTERLEAVED" not in mc or "TILE" not in m.get("layout", ""):
            raise ValueError(f"{buf['name']}: only DRAM-interleaved tiles are placed ({mc}, {m.get('layout')})")
        n_rows, width = m["shape"]
        assert width == 32, m
        for i, page in enumerate(_tilize32(buf["rows"], n_rows)):
            b = i % n_banks
            out.append((chans[b], addr + (i // n_banks) * len(page) + offs[b], page))
    return out


def plan(bundle: Bundle, prog: Program, virtual_to_physical, tile_at, profiler_ids: int | None = None) -> Plan:
    """profiler_ids: the harvesting of the chip the cores run on (the reference of profiler_flat_ids: one chip) to give
    each core its own profiler FLAT_ID (the timing's boot_profiler_ids); None: the probe core's for all."""
    static, probe, _ = boot_image(bundle, prog)
    base = prog.kernel_config_base
    cores, pieces, launch = [], {}, {}
    for g in prog.groups():
        common = _group_pieces(prog, g, base)
        lm = LaunchMsg(bytearray(g["launch"].raw))
        lm.set_kernel_config_base(0, base)
        lm.set_mode(DISPATCH_MODE_HOST)  # no dispatcher to notify
        # Fast dispatch marks its launch messages preloaded (the go comes separately); the host path does not,
        # and a host-mode core keeps its launch message, so a preloaded one would run again after DONE.
        lm.set_preload(0)
        raw = bytes(lm.raw)
        for c in g["core_list"]:
            v = prog.virtual(c)
            phys = virtual_to_physical(*v)
            tile = tile_at(phys[0] | (phys[1] << 6))
            if tile < 0:
                raise ValueError(f"core {c} (virtual {v}) maps to {phys}, not a Tensix tile")
            cores.append(CoreRun(c, v, phys, tile))
            pieces[c] = kernel_config_image(prog, g, c, base, common)
            launch[c] = raw
    prof = None
    if profiler_ids is not None:
        prof = _plan_profiler_ids(prog, static, probe, cores, virtual_to_physical, profiler_ids)
    return Plan(cores, pieces, launch, prog.hal("LAUNCH")[0], prog.hal("GO_MSG")[0], base,
                prog.d["l1"]["unreserved_base"], dram_pieces(bundle, prog, static, virtual_to_physical),
                (static, probe, prog.hal("CORE_INFO"), prog.hal("PROFILER")), prof)


def _plan_profiler_ids(prog: Program, static: bytes, probe, cores: list, virtual_to_physical, harvest: int):
    """Plan.prof for one chip (its own numbering's reference); None, with a warning, when the boot image's control
    vector is not one profiler_control knows. A probe whose captured FLAT_ID is not the one profiler_flat_ids gives
    is warned about (the host's reference chip, the first of the board type, may be harvested otherwise than this
    one: the ids then differ by one or two, the banks and the addresses stay one a core)."""
    plo = prog.hal("PROFILER")[0]
    ids, per_bank = profiler_flat_ids(harvest)
    fw = profiler_control(static, plo, per_bank)
    if fw is None:
        if not any(static[plo:plo + 256]):  # (the profiler was off in the capture: nothing to give)
            return None
        _warn_profiler_once(f"boot_profiler_ids: the boot image's profiler control vector has no CORE_COUNT_PER_DRAM "
                            f"{per_bank} in a known layout: the probe core's FLAT_ID stays for every core")
        return None
    out = {}
    for cr in cores:
        if cr.physical not in ids:
            raise ValueError(f"boot_profiler_ids: core {cr.logical} at {cr.physical} is not a live Tensix core")
        out[cr.logical] = (ids[cr.physical], tuple(cr.physical))
    try:
        pp = virtual_to_physical(*prog.virtual(probe))
    except KeyError:
        pp = None
    got = struct.unpack_from("<I", static, plo + 4 * (fw + _FW_RESET_TO["flat_id"]))[0]
    if pp is not None and ids.get(tuple(pp)) != got:
        _warn_profiler_once(f"boot_profiler_ids: the probe core {probe} has FLAT_ID {got} in the capture, "
                            f"{ids.get(tuple(pp))} by the chip's own numbering")
    return fw, out


_LAST_RUN = None
_LAST_PLAN = None
_BOOTS: dict = {}  # booted chips, by (boot image, its probe, cores, harvest, timing): clone one per program
_MAPPERS: dict = {}  # harvest -> a chip without an engine, for the coordinate map
_DIGESTS: dict = {}  # id(boot image) -> (the image, its digest)


def _digest(img: bytes) -> bytes:
    hit = _DIGESTS.get(id(img))
    if hit is None or hit[0] is not img:
        hit = _DIGESTS[id(img)] = (img, hashlib.blake2b(img, digest_size=16).digest())
    return hit[1]


class Lazy:
    """Bytes made when asked for (len() without making them)."""

    def __init__(self, n: int, get):
        self.n, self.get = n, get

    def __len__(self):
        return self.n

    def __call__(self) -> bytes:
        return self.get()


def boot_steps(pl: Plan, boot_limit: int, lazy: bool = False) -> list[tuple]:
    """The host's calls that boot the program's cores (on a new chip): the static images, the engine, BRISC out of
    reset (the firmware boots and releases the others), the boot run. lazy: the images as Lazy (for reuse.script)."""
    n = len(pl.boot_src[0])
    img = (lambda c: Lazy(n, lambda: pl.static[c])) if lazy else (lambda c: pl.static[c])
    return [("l1", [(cr.tile, 0, img(cr.logical)) for cr in pl.cores]), ("start",),
            ("soft_reset", [(cr.tile, SOFT_RESET_ALL & ~BRISC_RESET_BIT) for cr in pl.cores]), ("run", boot_limit)]


def readonly_ranges(prog: Program, pl: Plan) -> list[tuple[int, int]]:
    """The kernel config region [base, unreserved) less its semaphores' 16-byte slots: what no agent writes while the
    program runs, so orrery need not order the cores' loads there (Sim::order). A semaphore is written by other cores'
    NoC writes and atomics (and by its own core): a core polling one must see those writes at its time, also in a
    loop that does not park (a bounded wait: `for (t < N) { invalidate_l1_cache(); if (*sem >= v) break; }`)."""
    holes = set()
    for g in prog.groups():
        sem_base = pl.base + g["launch"].sem_offset[0]
        for off, _, _ in prog.semaphores():
            holes.add((sem_base + off) & ~15)
    out, lo = [], pl.base
    for h in sorted(holes):
        if h >= pl.unreserved or h + 16 <= lo:
            continue
        if h > lo:
            out.append((lo, h))
        lo = h + 16
    if lo < pl.unreserved:
        out.append((lo, pl.unreserved))
    return out


def program_steps(prog: Program, pl: Plan, keep_payload: bool) -> list[tuple]:
    """The host's calls that set up and start the program on a clone of the booted chip, in order (as dispatch would
    write it, in host mode): the payload / read-only ranges, the DRAM tensors that steer control, the kernel config
    pieces and launch messages, the done condition, the go messages."""
    writes = []
    for cr in pl.cores:
        writes += [(cr.tile, addr, blob) for addr, blob in pl.pieces[cr.logical]]
        writes.append((cr.tile, pl.launch_addr, pl.launch[cr.logical]))
    go = bytes([0, 0, 0, RUN_MSG_GO])
    return ([("keep_payload", keep_payload)] + [("readonly", lo, hi) for lo, hi in readonly_ranges(prog, pl)]
            + [("payload", [(cr.tile, lo, hi) for cr in pl.cores
                            for cbs in [[(cb["address"], cb["address"] + cb["size"]) for cb in prog.cbs(cr.logical)]]
                            for lo, hi in cbs + psem_arg_ranges(prog, None, tuple(cr.logical), cbs)])]
            + [("dram", ch, addr, blob) for ch, addr, blob in pl.dram]
            + [("l1", writes), ("set_done", tuple(cr.tile for cr in pl.cores), pl.go_addr, 0xFF000000, 0),
               ("l1", [(cr.tile, pl.go_addr, go) for cr in pl.cores])])


def apply_steps(run: Run, steps: list[tuple]):
    """Makes the host calls; returns the last run's (time, done)."""
    out = None
    for st in steps:
        op = st[0]
        if op == "l1":
            run.l1_write_many(st[1])
        elif op == "dram":
            run.dram_write(st[1], st[2], st[3])
        elif op == "keep_payload":
            run.keep_payload(st[1])
        elif op == "readonly":
            run.add_readonly(st[1], st[2])
        elif op == "payload":
            run.add_payload_many(st[1])
        elif op == "set_done":
            run.set_done(list(st[1]), st[2], st[3], st[4])
        elif op == "start":
            run.start()
        elif op == "soft_reset":
            for tile, v in st[1]:
                run.soft_reset(tile, v)
        elif op == "run":
            out = run.run(st[1])
        else:
            raise ValueError(op)
    return out


def boot(bundle: Bundle, prog: Program, timing: dict | None = None, *, harvest: int | None = None,
         boot_limit: int = 5_000_000, track: bool = False) -> tuple[Run, Plan, int]:
    """The firmware booted on the program's cores (every BRISC waiting for its go message). Cached: a later program
    on the same cores starts from a clone. `timing` None = the chip data's table (data/bh/timing.json); {} = the
    engine's built-in values (not fitted). `track`: with read tracking (carrier.Run.track_reads) from the start."""
    if timing is None:
        timing = default_timing()
    hv = prog.harvest_mask() if harvest is None else harvest
    mapper = _MAPPERS.get(hv)
    if mapper is None:
        mapper = _MAPPERS[hv] = Run(hv)  # only for the coordinate map (no engine)
    pl = plan(bundle, prog, mapper.virtual_to_physical, mapper.tile_at,
              hv if int((timing or {}).get("boot_profiler_ids", 0)) else None)
    img, probe, core_info, prof = pl.boot_src
    # what the boot depends on: the image each core boots from (one image, its core_info patched per core from probe,
    # the profiler buffers cleared), the cores, the harvesting and the timing
    key = (_digest(img), probe, core_info, prof, tuple(sorted(c.logical for c in pl.cores)), hv,
           tuple(sorted((timing or {}).items())), track)
    if key in _BOOTS:
        run, t_boot = _BOOTS[key]
        return run, pl, t_boot
    run = Run(hv, timing, track=track)
    # (uncut whatever ORRERY_SPLIT_RUN says: the boot runs until nothing is left to do, and such a run ends at its latest
    # event's time, the engine's own accounting: the polling cores' last retries before their parks, which depend on
    # how far each tile's batch ran ahead of the others, and the cuts move that (a go moved 8,192 -> 8,201 cut at
    # 37 while every core's state after the boot stayed the same). A system
    # boots for a fixed time (orrery_step: launch.boot_cycles) and the programs' runs end at their done words, so the
    # check cuts those; checks/boot_split.py checks the boot's state cut against uncut)
    steps = boot_steps(pl, boot_limit)
    apply_steps(run, steps[:-1])
    split = run.split_run(0)
    t_boot, _ = apply_steps(run, steps[-1:])
    run.split_run(split)
    for cr in pl.cores:
        h = run.hart(cr.tile, 0)
        if h.state not in ("parked", "stalled"):
            raise RuntimeError(f"boot: BRISC of {cr.logical} is {h.state} at pc 0x{h.pc:x} (t {h.t})")
    _BOOTS[key] = (run, t_boot)
    return run, pl, t_boot


class EmptyInput(RuntimeError):
    """run_program(snapshot="strict"): an input the program's snapshot holds as zeros that an earlier enqueue had
    pointed at (on a capture without launches, a device op's output that was never computed)."""


def snapshot_steps(bundle: Bundle, prog: Program, pl: Plan, run, enqueue: int | None = None) -> tuple[list, dict]:
    """The host's writes of the capture's data snapshots (TT_METAL_PROGRAM_DUMP_SNAP: the buffers an enqueue's
    arguments point at, read just before its go) for one enqueue of this program (`enqueue`, else its first in
    seq.jsonl), as run_sequence writes them: every snapshot of the enqueues up to it, the latest one per buffer winning;
    'D' records to their DRAM bank, 'L' records to the program's cores. -> (steps, info: the enqueue, the bytes, and a
    warning per buffer the enqueue's own snapshot holds as zeros although an earlier enqueue had pointed at it: on a
    capture without launches (TT_METAL_PROGRAM_DUMP_NOLAUNCH) a device op's output is never computed, so a program that
    reads it runs on zeros, e.g. top16 after the device's tilize)."""
    dump = Path(bundle.root) / "dump"
    seqp = dump / "seq.jsonl"
    info = {"enqueue": None, "bytes": 0, "warnings": []}
    if not seqp.exists():
        return [], info
    seq = [json.loads(line) for line in seqp.read_text().splitlines() if line.strip()]
    mine = [e["n"] for e in seq if any(r["pid"] == prog.id and prog.device_id in r.get("devices", [prog.device_id])
                                       for r in e["ranges"])]
    if not mine:
        return [], info
    n0 = enqueue if enqueue is not None else mine[0]
    from .capture import _dram_banks, read_snapshot, snapshot_file  # noqa: PLC0415
    latest, before = {}, {}
    for e in sorted(seq, key=lambda e: e["n"]):
        if e["n"] > n0:
            break
        sp = snapshot_file(dump, e["n"])
        if sp is None:
            continue
        for kind, dv, x, y, addr, data in read_snapshot(sp):
            if dv != prog.device_id:
                continue
            k = (kind, x, y, addr)
            if e["n"] < n0:
                before.setdefault(k, e["n"])
            latest[k] = (e["n"], data)
    if not latest:
        return [], info
    image = bundle.l1_init.get(prog.device_id)
    banks = _dram_banks(image, prog, run) if image is not None else None
    tile_of = {cr.logical: cr.tile for cr in pl.cores}
    dram, l1, zeros = [], [], {}
    for (kind, x, y, addr), (n, data) in latest.items():
        if kind == "D":
            if banks is None:
                continue
            ch, off = banks[x]
            dram.append(("dram", ch, addr + off, data))
        else:
            t = tile_of.get((x, y))
            if t is None:
                continue
            l1.append((t, addr, data))
        info["bytes"] += len(data)
        if n == n0 and (kind, x, y, addr) in before and not any(data):
            z = zeros.setdefault((kind, addr), [0, before[(kind, x, y, addr)]])
            z[0] += len(data)
    try:  # (a capture without launches is a simulator's: a device capture's zero buffers are its data)
        sim_target = json.loads((dump / "system.json").read_text()).get("target") == "simulator"
    except (OSError, ValueError):
        sim_target = True
    for (kind, addr), (nb, first) in (sorted(zeros.items()) if sim_target else []):
        info["warnings"].append(
            f"program {prog.id} (enqueue {n0}): its input at {'DRAM' if kind == 'D' else 'L1'} 0x{addr:x} ({nb} bytes) is "
            f"all zeros in the snapshot, and enqueue {first} pointed at it before: if a device op produced it on a "
            f"capture without launches (NOLAUNCH), this run reads zeros, not that op's output")
    info["enqueue"] = n0
    return dram + ([("l1", l1)] if l1 else []), info


def enqueue_rta(root, n: int) -> dict:
    """dump/rta_<n>.json (or its member of dump/rta.tgz), decoded; {} when the capture has none."""
    dump = Path(root) / "dump"
    p = dump / f"rta_{n}.json"
    if p.exists():
        return json.loads(p.read_text())
    tgz = dump / "rta.tgz"
    if tgz.exists():
        import tarfile  # noqa: PLC0415
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.split("/")[-1] == f"rta_{n}.json":
                    return json.loads(tf.extractfile(m).read())
    return {}


def enqueue_program(bundle: Bundle, prog: Program, n: int) -> Program:
    """The program with enqueue n's runtime args (rta_<n>.json: each kernel's per-core and common runtime args, and
    the dispatcher's config words 'cfg'), as capture._seq_program gives run_sequence: program_<id>.json holds the args of the
    program's first enqueue only, so a later enqueue of a cached program (the same binaries, other args: e.g. the
    DSA indexer's pool scores at 4 and 8 users a row, one program, 69 against 137 blocks a core) would run with the
    first one's. The program itself when the enqueue has no range for it (its device)."""
    rngs = enqueue_rta(bundle.root, n).get("ranges", [])
    x = next((r for r in rngs if r.get("pid") == prog.id and prog.device_id in r.get("devices", [prog.device_id])),
             None)
    if x is None:
        return prog
    d = dict(prog.d)
    d["kernels"] = [dict(k) for k in prog.d["kernels"]]
    for k in d["kernels"]:
        a = x["kernels"].get(str(k["id"]))
        if a is not None:
            k["runtime_args"] = a["rt"]
            k["common_runtime_args"] = a.get("crt", [])
    if "cfg" in x:
        d["cfg"] = x["cfg"]
    return Program(prog.path, d, prog.bins)


def _go_writes(run: Run, go_step: tuple, done_steps: list, pl: Plan, timing: dict | None, t_go: int) -> None:
    """The go messages (program_steps' last step) on the booted chip at t_go: at once; with the timing's
    dispatch_go_spread 3 each core's at its own offset after t_go, from the go multicast's route on this chip
    (goroute.py), as run_sequence gives the step's programs. A core whose time the
    engine could not reach first (it ran out of events: every started core waiting on one not started) gets its go
    when the engine stopped (warned). The done condition (done_steps) is set after the last go: before it the cores
    not yet started read DONE."""
    if int((timing or {}).get("dispatch_go_spread", 0)) != 3:
        apply_steps(run, done_steps + [go_step])
        return
    run.set_done([], 0, 0, 0)
    from .goroute import chip_offsets  # noqa: PLC0415
    offs = chip_offsets(run.virtual_to_physical, {cr.tile: tuple(cr.physical) for cr in pl.cores}, timing)
    by_off: dict[int, list] = {}
    for w in go_step[1]:
        by_off.setdefault(offs.get(w[0], 0), []).append(w)
    short = 0
    # (the runs to each go uncut whatever ORRERY_SPLIT_RUN says, as the boot's end: a run that runs out of events ends at
    # its latest event's time, the polling cores' last retries, which the cuts move, and a go that comes early comes
    # then; cut at 37 the value checks' programs' early gos moved and their values with them)
    split = run.split_run(0)
    for o in sorted(by_off):
        if o:
            t, _ = run.run(t_go + o)
            short = max(short, t_go + o - t)
        run.l1_write_many(by_off[o])
    run.split_run(split)
    apply_steps(run, done_steps)
    if short > 0:
        warnings.warn(f"run_program: dispatch_go_spread 3: the engine stopped {short} cycles before a core's go "
                      f"(every started core waiting); that go came early", stacklevel=3)


def run_program(bundle: Bundle, prog: Program, timing: dict | None = None, *, keep_payload: bool | None = None,
                log_noc: bool = False, count_pcs: bool = False, harvest: int | None = None, trace: bool = False,
                boot_limit: int = 5_000_000, run_limit: int = 50_000_000, settle: int = 20_000,
                track: bool = False, trace_tx: bool = False, snapshot: bool | str = True,
                enqueue: int | None = None, repeat: int = 1, preload: int = 0, enqueue_args: bool = True) -> Result:
    """The program on orrery, from a booted chip. `harvest` overrides the captured chip's (e.g. ttsim's, for the
    oracle comparison). Result.wall_s counts the program only; Result.boot_wall_s the boot (0 when reused). `timing`
    None = data/bh/timing.json (as the scripts pass it). `track`: record the reads of the host's inputs (boot and
    program) for exact reuse (reuse.py; Result.run.track_reads()). `trace_tx` (with trace): each traced wait's waking
    NoC transaction too (Result.run.wake_tx(); off by default, changes nothing else). `snapshot` (default True): the
    capture's data snapshots of this program's enqueue (`enqueue`, else its first) written before the go, as
    run_sequence does (snapshot_steps; False: none); "strict": a buffer the snapshot holds as zeros
    that an earlier enqueue pointed at stops the run (EmptyInput), else such a buffer is a warning (Result.snapshot).
    `repeat` (default 1): launch the same program that many times back to back on the same chip (the RISCs' state,
    the mailboxes and L1 kept between them, as two calls of an op), the Result being the first's and
    Result.repeat_cycles each one's go -> last DONE; a launch that does not finish raises with the mailbox hangs (a
    writer held on a full mailbox nobody reads shows only on a later call).
    `preload` (cycles, default 0: off): the launch messages with fast dispatch's preload flag, written with
    the kernel config `preload` cycles before the go, so the firmware sets the program up before the go and the
    kernels wait at it together, as in a trace replay (the dispatcher wrote the config during the program before; the
    timing's dispatch_first_lead for orrery_step; the go comes sooner when every core is parked at it before then, the
    same run). Off, the firmware sets up after the go: each kernel group starts when
    its own setup is done, a few hundred cycles apart, and the order of the first DRAM reads differs (a 128-user
    decode step's mHC write + read: 43.3 us, 39.2 us with preload 2,000 or more; the device's replay 40.95). The Result's cycles still run from the go. Only with repeat 1.
    `enqueue` (with `enqueue_args`, the default): the program with that enqueue's runtime args too (enqueue_program). `keep_payload` None (the
    default): kept when the bundle saved DRAM tensors for the program or the snapshot writes any of its inputs (a
    snapshot is what the kernels read: positions, page tables, ids steer their control; with the saved tensors alone
    counted, a capture's snapshot reaches DRAM but a core's NoC read of it lands without its data and the control sees
    zeros: the DSA indexer's pool scores counted no visible block, 35 us against 100 with the payload).
    Loads of dropped payload in the run are warned (carrier.Run.diag 0)."""
    t0 = time.perf_counter()
    if enqueue is not None and enqueue_args:
        prog = enqueue_program(bundle, prog, enqueue)
    booted, pl, t_boot = boot(bundle, prog, timing, harvest=harvest, boot_limit=boot_limit, track=track)
    boot_wall = time.perf_counter() - t0
    t_wall = time.perf_counter()
    run = booted.clone()
    snap = {"enqueue": None, "bytes": 0, "warnings": []}
    extra = []
    if snapshot:
        extra, snap = snapshot_steps(bundle, prog, pl, run, enqueue)
    if keep_payload is None:
        # a program whose control reads DRAM tensors (the bundle's saved ones, e.g. the experts op's routing, or the
        # capture's snapshot of its inputs) moves them through CBs: keep the CBs' data then (timing only would drop
        # it and the control would see zeros)
        keep_payload = bool(pl.dram) or bool(snap["bytes"])
    if log_noc:
        run.log_noc(True)
    if count_pcs:
        run.count_pcs(True)
    if trace:
        run.trace(True)
        if trace_tx:
            run.trace_tx(True)
    steps = program_steps(prog, pl, keep_payload)
    if snapshot:
        if snap["warnings"]:
            if snapshot == "strict":
                raise EmptyInput("; ".join(snap["warnings"]))
            for w in snap["warnings"]:
                warnings.warn(w, stacklevel=2)
        steps = steps[:-1] + extra + steps[-1:]  # (before the go messages, as run_sequence)
    if preload:
        if repeat != 1:
            raise ValueError("run_program: preload only with repeat 1 (a preloaded launch message would run again "
                             "after its DONE on a host-mode core)")
        pre = []
        for st in steps[:-1]:  # (the go last: steps' last; the done condition with it, the go word DONE until then)
            if st[0] == "set_done":
                continue
            if st[0] == "l1":
                ws = []
                for tile, addr, blob in st[1]:
                    if addr == pl.launch_addr:
                        lm = LaunchMsg(bytearray(blob))
                        lm.set_preload(0x80)  # (DISPATCH_ENABLE_FLAG_PRELOAD)
                        blob = bytes(lm.raw)
                    ws.append((tile, addr, blob))
                st = ("l1", ws)
            pre.append(st)
        apply_steps(run, pre)
        run.set_done([], 0, 0, 0)  # (the boot's done condition would stop the run at once)
        # (the go at t_boot + preload, or sooner when the engine has nothing more to do before it: every core set up
        # and parked at the go, so the go then and later give the same run)
        t_go, _ = run.run(t_boot + preload)
        _go_writes(run, steps[-1], [st for st in steps[:-1] if st[0] == "set_done"], pl, timing, t_go)
    else:
        apply_steps(run, [st for st in steps[:-1] if st[0] != "set_done"])
        t_go = t_boot
        _go_writes(run, steps[-1], [st for st in steps[:-1] if st[0] == "set_done"], pl, timing, t_go)
    t_end, done = run.run(t_go + run_limit)
    global _LAST_RUN, _LAST_PLAN
    _LAST_RUN, _LAST_PLAN = run, pl  # for debugging a run that did not finish
    times = run.done_times(len(pl.cores))
    if done:  # a little longer: the firmware closes its zones (BRISC-FW, ...) after writing DONE
        run.set_done([], 0, 0, 0)  # (with the condition still set the run would stop at once)
        run.run(max(times) + settle)
    repeat_cycles = [max(times) - t_go] if done else []
    t_k = max(times) + settle
    for k in range(1, repeat if done else 1):
        apply_steps(run, steps)
        t_e, done_k = run.run(t_k + run_limit)
        if not done_k:
            hs = run.harts([(cr.tile, rv) for cr in pl.cores for rv in range(5)])
            stuck = {(cr.logical, rv): hs[5 * i + rv] for i, cr in enumerate(pl.cores) for rv in range(5)
                     if hs[5 * i + rv].state != "off"}
            hangs = mailbox_hangs(run, [(cr.logical, cr.tile) for cr in pl.cores])
            raise RuntimeError(f"launch {k + 1} of {repeat} not done by {t_e}: {list(stuck.items())[:6]}"
                               + (f"; mailbox hangs ({len(hangs)}): {hangs[:4]}" if hangs else ""))
        tk = run.done_times(len(pl.cores))
        repeat_cycles.append(max(tk) - t_k)
        run.set_done([], 0, 0, 0)
        run.run(max(tk) + settle)
        t_k = max(tk) + settle
    cores = [CoreRun(cr.logical, cr.virtual, cr.physical, cr.tile, t) for cr, t in zip(pl.cores, times)]
    res = Result(cores, t_go, max(times) if done else t_end, t_boot, time.perf_counter() - t_wall, run.stats(),
                 l1_held=run.l1_bytes_held())
    res.boot_wall_s = boot_wall
    hs = run.harts([(cr.tile, rv) for cr in cores for rv in range(5)])
    res.harts = {(cr.logical, rv): hs[5 * i + rv] for i, cr in enumerate(cores) for rv in range(5)}
    res.run = run
    res.plan = pl
    res.snapshot = snap
    res.repeat_cycles = repeat_cycles
    res.diag = program_diag(run, cores)
    if log_noc:
        res.noc = run.noc_log()
    if not done:
        stuck = {k: v for k, v in res.harts.items() if v.state != "off"}
        hangs = mailbox_hangs(run, [(cr.logical, cr.tile) for cr in cores])
        raise RuntimeError(f"not done by {t_end}: {list(stuck.items())[:6]}"
                           + (f"; mailbox hangs ({len(hangs)}): {hangs[:4]}" if hangs else ""))
    return res


RISC_NAMES = ("BRISC", "TRISC0", "TRISC1", "TRISC2", "NCRISC")

PROGRAM_DIAGS = {0: "core loads of L1 a NoC transfer or a DMA landed in without its data (keep_payload off: the "
                    "kernels steer by what was there before, so the control and the time may be off; run with "
                    "keep_payload=True)",
                 2: "NoC transfers of 0 bytes", 3: "cores at DONE with NoC responses on their way",
                 4: "cores at a go with NoC responses on their way", 5: "L1 writes in the static CB region outside every CB",
                 6: "pairs of linked multicast chains crossing (one NoC, two senders, in flight together)",
                 7: "Tensix multicasts sent on a NoC while many Tensix cores' DRAM reads went on it "
                    "(noc_mc_dram_read_jam_readers)",
                 8: "persistent semaphores (L1 words above the static CB region raised by NoC atomics) growing at the "
                    "core's DONEs over three programs",
                 10: "NoC transfers into a Tensix L1 below the firmware's region end (ChipSpec l1_read_only_end: the "
                     "watcher stops these, 'Local L1 overwrites mailboxes')"}


def program_diag(run, cores, warn: bool = True) -> dict:
    """The diagnostics 0 and 2.. of a program's run (carrier.Run.diag; nothing in the timing reads them), each warned once
    with its first: 0-byte NoC transfers, NoC responses still on their way at a core's DONE / next go, L1 writes in the
    static CB region outside every CB. {which: the diag dict} for the non-zero ones."""
    out = {}
    by_tile = {cr.tile: cr.logical for cr in cores}
    for which, text in PROGRAM_DIAGS.items():
        d = run.diag(which)
        if not d.get("count"):
            continue
        out[which] = d
        if warn:
            who = RISC_NAMES[d["hart"]] if d["hart"] < 5 else "a NoC / DMA landing"
            warnings.warn(f"{d['count']} {text}; the first: core {by_tile.get(d['tile'], d['tile'])} {who} pc "
                          f"0x{d['pc']:x}, chan 0x{d['chan']:x}, address 0x{d['addr']:x}, at {d['t']} "
                          f"(carrier.Run.diag {which})", stacklevel=3)
    return out


def mailbox_hangs(run, cores) -> list[str]:
    """The RISCs held writing to a full mailbox FIFO (Timing mailbox_depth words; the device's 5) whose reader is done or itself
    held on a mailbox write: they never go on (a hang on the device; e.g. get_tile_address on the unpack thread alone
    fills the math / pack threads' mailboxes nobody reads). cores: [(label, tile)]."""
    out = []
    for label, t in cores:
        held, blocked = run.mailboxes(t)
        for w, r in enumerate(blocked):
            if r < 0:
                continue
            hr = run.hart(t, r)
            if hr.state == "off" or blocked[r] >= 0:
                out.append(f"core {label}: {RISC_NAMES[w]} held writing to {RISC_NAMES[r]}'s mailbox ({held[w][r]} "
                           f"words, full), {RISC_NAMES[r]} {'done' if hr.state == 'off' else 'held on its own write'}")
    return out
