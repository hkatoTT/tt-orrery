"""A multi-chip capture under orrery: boot every chip as the host left it, replay the
host's setup (the routing tables, the fabric routers' launch and their ready signal, the firmware's launch), then
run the captured programs on every chip of their device ranges.

    <case>/dump/system.json            the chips (mesh coordinate, harvesting, worker grid, Ethernet channels + peers)
    <case>/dump/l1_init_<dev>.bin      a Tensix core's L1 at firmware init (each core: its core_info patched)
    <case>/dump/l1_init_eth_<dev>.*    an active Ethernet core's whole L1 after its firmware's launch (+ json)
    <case>/dump/hostlog.bin(.gz)       the host's accesses from the firmware init to the first program
    <case>/dump/program_<id>.json      every device range's program (its "devices"); bin_*.bin its kernels
    <case>/dump/seq.jsonl, rta_<n>.json   the enqueues in order and each enqueue's runtime args

    from orrery.capture import Capture, boot
    cap = Capture.load("examples/captures/fab_ar")
    sim = boot(cap)                 # every chip booted, the host's setup replayed: the routers running
    res = sim.run_enqueue(cap.seq[0])
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import os
import struct
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from . import basefw
from .bundle import DISPATCH_MODE_HOST, RUN_MSG_GO, Bundle, LaunchMsg, Program
from .cache import default_timing
from .launch import Unsupported
from .carrier import Run
from .launch import _patch_core_info, kernel_config_image, mailbox_hangs, psem_arg_ranges
from .system import System, SystemSpec, hart_set_reg, lmem_write, mmio_read, mmio_write, tile_info

# hostlog ops (tt_metal/llrt/host_setup_log.hpp)
OP_WRITE, OP_READ, OP_REG_WRITE, OP_REG_READ, OP_ASSERT, OP_DEASSERT = 1, 2, 3, 4, 5, 6
SOFT_RESET_0 = 0xFFB121B0
SOFT_RESET_ALL = 0x47800
# UMD's RiscType bits (tt-umd types/risc_type.hpp) -> Blackhole's SOFT_RESET_0 bits, for a Tensix tile and an
# Ethernet tile (whose ERISC0 / ERISC1 share BRISC's / TRISC0's UMD bits; their SOFT_RESET_0 bits are in chip.json)
_UMD_TENSIX = {0: 0x47800, 1: 0x7000, 2: 0x40800, 3: 0x800, 4: 0x1000, 5: 0x2000, 6: 0x4000, 7: 0x40000}


@dataclass
class HostRec:
    op: int
    kind: str          # 'T' Tensix, 'E' Ethernet, 'D' DRAM, 'P' PCIe, 'A' ARC, '?' other
    chip: int
    x: int             # the coordinates the host used (translated)
    y: int
    addr: int
    length: int
    data: bytes | None  # None: left out of the log (too large)


def _fw_frames(root: Path) -> int:
    """The active Ethernet firmware's stack frames between _start's entry and enter_reset's caller: _start's and
    main's (their first `addi sp,sp,-N` in the capture's disasm); 0 if the disasm is not there."""
    import re  # noqa: PLC0415
    p = root / "disasm" / "firmware__active_erisc__active_erisc.elf.txt"
    if not p.exists():
        return 0
    total, fn, found = 0, None, set()
    for line in p.read_text(errors="replace").splitlines():
        m = re.match(r"^[0-9a-f]{8} <(.+)>:$", line)
        if m:
            fn = m.group(1)
            continue
        if fn in ("_start", "main", "main.isra.0") and fn not in found:
            m = re.search(r"addi\s+sp,sp,-(\d+)", line)
            if m:
                total += int(m.group(1))
                found.add(fn)
    return total if "_start" in found and len(found) == 2 else 0


_ETH_NO_DISASM_WARNED = set()


def _warn_eth_no_disasm(root: Path) -> None:
    if str(root) in _ETH_NO_DISASM_WARNED:
        return
    _ETH_NO_DISASM_WARNED.add(str(root))
    import warnings  # noqa: PLC0415
    warnings.warn(f"{root}: no disasm/firmware__active_erisc__active_erisc.elf.txt (a raw program dump: run "
                  f"orrery_collect.py on it): the active Ethernet firmware's stack starts above enter_reset's frame "
                  f"(its global pointer and local data are from the saved frame as with the disasm)", stacklevel=3)


def read_hostlog(path: Path) -> list[HostRec]:
    raw = gzip.open(path).read() if path.suffix == ".gz" else path.read_bytes()
    out, i = [], 0
    while i + 20 <= len(raw):
        op, ct, chip, x, y, addr, ln = struct.unpack_from("<BBHHHQI", raw, i)
        i += 20
        data = None
        if not op & 0x80:
            data = raw[i:i + ln]
            i += ln
            if len(data) < ln:  # (the file ends inside this record's data: cut short)
                READ_HOSTLOG_CUT[str(path)] = (len(raw), len(out))
                break
        out.append(HostRec(op & 0x7F, chr(ct), chip, x, y, addr, ln, data))
    if 0 < len(raw) - i < 20 and str(path) not in READ_HOSTLOG_CUT:  # (a partial record header at the end)
        READ_HOSTLOG_CUT[str(path)] = (len(raw), len(out))
    return out


HOSTLOG_MAX_DATA = 1 << 20  # (the capture's TT_METAL_PROGRAM_DUMP_HOSTLOG_MAX_KB default: larger writes come without data)
READ_HOSTLOG_CUT: dict = {}  # path -> (bytes, the records read before the cut): read_hostlog found the file cut short


def hostlog_check(path: Path | None, log: list, dump: Path, warn: bool = True) -> list[str]:
    """What a capture's host log lacks, said before the boot (warned once each; returned): no log at all (the host's
    setup of the cores before the first program - its writes to L1 and DRAM, the routing tables, the fabric routers'
    launch and their ready words - is not replayed, and a program that waits on any of it waits forever: orrery stops
    such a run as a deadlock, run_sequence), a file cut short (the records after the cut are missing), and the writes
    logged without their data past TT_METAL_PROGRAM_DUMP_HOSTLOG_MB (or larger than
    TT_METAL_PROGRAM_DUMP_HOSTLOG_MAX_KB): the replay
    cannot write those, so the L1 / DRAM they set holds only what the snapshots give (a capture with the cap usually
    runs: the setup comes first)."""
    msgs = []
    if path is None:
        msgs.append(f"capture {dump.parent}: no host log (dump/hostlog.bin(.gz) is not there): the host's setup of the "
                    f"cores before the first program (writes to L1 / DRAM, routing tables, the fabric routers' launch "
                    f"and ready words) will not be replayed, and a program waiting on any of it never finishes "
                    f"(run_sequence stops that as a deadlock). Capture again with TT_METAL_PROGRAM_DUMP_HOSTLOG=1 (a cap "
                    f"such as TT_METAL_PROGRAM_DUMP_HOSTLOG_MB=32 keeps it small)")
    else:
        cut = READ_HOSTLOG_CUT.get(str(path))
        if cut:
            msgs.append(f"capture {dump.parent}: the host log {path.name} is cut short ({cut[0]:,} bytes; {cut[1]:,} "
                        f"records read before the cut): the host's accesses after it are not replayed")
        if not log:
            msgs.append(f"capture {dump.parent}: the host log {path.name} holds no record: nothing of the host's "
                        f"setup will be replayed")
        # (a write over TT_METAL_PROGRAM_DUMP_HOSTLOG_MAX_KB, 1 MiB by default, is logged without its data on purpose:
        # the weights' uploads; one at or under it without data means the log hit TT_METAL_PROGRAM_DUMP_HOSTLOG_MB's
        # cap)
        capped = lambda r: r.data is None and r.op in (OP_WRITE, OP_REG_WRITE) and r.length <= HOSTLOG_MAX_DATA
        nodata = [r for r in log if capped(r)]
        if nodata:
            first = next(i for i, r in enumerate(log) if capped(r))
            msgs.append(f"capture {dump.parent}: {len(nodata):,} of the host log's {len(log):,} records are writes "
                        f"logged without their data past TT_METAL_PROGRAM_DUMP_HOSTLOG_MB's cap ({sum(r.length for r in nodata) / 2**20:,.1f} "
                        f"MiB; the first at record {first:,}): the replay "
                        f"cannot write them, so what they set holds only what the snapshots give (with a cap the "
                        f"setup at the head is usually all there and the run goes; if a program waits for ever, "
                        f"capture with a larger TT_METAL_PROGRAM_DUMP_HOSTLOG_MB)")
    if warn:
        import warnings  # noqa: PLC0415
        for m in msgs:
            warnings.warn(m, stacklevel=3)
    return msgs


@dataclass
class Capture:
    root: Path
    bundle: Bundle
    system: dict
    spec: SystemSpec
    l1_init: dict          # device id -> Tensix image
    l1_init_eth: dict      # device id -> (image, meta)
    hostlog: list
    seq: list = field(default_factory=list)

    @classmethod
    def load(cls, root: str | Path) -> "Capture":
        root = Path(root)
        dump = root / "dump"
        b = Bundle.load(root, lazy=True)
        system = json.loads((dump / "system.json").read_text())
        spec = SystemSpec.from_capture(dump / "system.json")
        eth = {}
        keep = os.environ.get("ORRERY_ETH_BASE_FW", "stub") == "keep"
        held = 0
        for p in dump.glob("l1_init_eth_*.bin"):
            dev = int(p.stem.split("_")[-1])
            img = p.read_bytes()
            if not keep:  # (the Ethernet base firmware's parts -> the stub: orrery.basefw, docs/capture.md section 7)
                s = basefw.strip(img)
                held += s != img
                img = s
            eth[dev] = (img, json.loads(p.with_suffix(".json").read_text()))
        if held:
            warnings.warn(f"{root}: the Ethernet base firmware in {held} of the capture's images replaced by the stub "
                          f"(docs/capture.md, section 7; python3 -m orrery.basefw rewrites the capture, "
                          f"ORRERY_ETH_BASE_FW=keep runs the captured base firmware)", stacklevel=2)
        hl = dump / "hostlog.bin.gz"
        if not hl.exists():
            hl = dump / "hostlog.bin"
        log = read_hostlog(hl) if hl.exists() else []
        hostlog_check(hl if hl.exists() else None, log, dump)
        seq = []
        if (dump / "seq.jsonl").exists():
            seq = [json.loads(line) for line in (dump / "seq.jsonl").read_text().splitlines() if line.strip()]
        return cls(root, b, system, spec, dict(b.l1_init), eth, log, seq)

    def subset(self, chip_ids) -> "Capture":
        """The capture on some of its chips only (memory and speed studies): the chips, the
        links between them, their host records, and each enqueue's ranges cut to them. A collective with a chip left
        out waits for ever: run with skip_programs, and MultiChip(.., part=True) (the routers' sends to a chip left out
        are dropped)."""
        import dataclasses  # noqa: PLC0415
        keep = set(chip_ids)
        chips = [c for c in self.spec.chips if c.id in keep]
        new = {c.id: i for i, c in enumerate(chips)}
        old = self.spec.chips
        links = [(new[old[a].id], ca, new[old[b].id], cb) for a, ca, b, cb in self.spec.links
                 if old[a].id in keep and old[b].id in keep]
        spec = SystemSpec(f"{self.spec.name}-part{len(chips)}", chips, links, self.spec.mesh, self.spec.n_chan)
        seq = []
        for e in self.seq:
            rgs = [dict(rg, devices=[d for d in rg["devices"] if d in keep]) for rg in e["ranges"]]
            rgs = [rg for rg in rgs if rg["devices"]]
            if rgs:
                seq.append(dict(e, ranges=rgs))
        return dataclasses.replace(self, spec=spec, hostlog=[r for r in self.hostlog if r.chip in keep], seq=seq)

    def fabric_programs(self) -> set:
        """The programs that talk to other chips through tt-metal's fabric (a part of a system, subset, cannot run
        them: they wait for ever on the chips left out): those with a kernel whose build depends on a fabric header,
        a build of that kernel (<case>/elf/kernels/<name>/<hash>/<risc>/*.dephash, the dependency list) naming a file
        under /fabric/ (in GLM-5.3-Flash decode captures: ar2_sender, h1_send / h1_relay / rs_send, head_pick2_row /
        _col, the ccl unicast / multicast readers and writers, tt_fabric_mux). Without the builds' dependency lists, a
        fixed list of names (worker_writer, multicast_writer, tt_fabric_mux, head_pick2_col, h1_send)."""
        fab = {"worker_writer", "multicast_writer", "tt_fabric_mux", "head_pick2_col", "h1_send"}
        kdir = self.root / "elf" / "kernels"
        if kdir.is_dir():
            for d in kdir.iterdir():
                deps = list(d.glob("*/*/*.dephash"))
                if deps:
                    fab.discard(d.name)
                    if any("/fabric/" in f.read_text(errors="replace") for f in deps):
                        fab.add(d.name)
        return {p.id for p in self.bundle.programs if any(k in fab for k in p.kernel_names)}

    def program(self, pid: int) -> Program:
        idx = self.__dict__.get("_prog_index")
        if idx is None or len(idx) != len(self.bundle.programs):
            idx = {p.id: p for p in self.bundle.programs}
            self.__dict__["_prog_index"] = idx
        p = idx.get(pid)
        if p is None:
            raise KeyError(f"program {pid} not dumped")
        return p

    def rta(self, n: int) -> dict:
        """rta_<n>.json (or its member of dump/rta.tgz, where the capture's job packed them). The last few are kept
        decoded (an enqueue's ranges each ask for it: a decode is a few ms)."""
        memo = self.__dict__.setdefault("_rta_memo", {})
        if n in memo:
            return memo[n]
        d = self._rta_read(n)
        memo[n] = d
        while len(memo) > 8:
            memo.pop(next(iter(memo)))
        return d

    def rta_lines(self, n: int) -> dict:
        """rta_<n>'s ranges as the capture wrote them, one a line ({"pid": P, "devices": [..], "kernels": ..}): pid ->
        (a digest of the bytes from "kernels" on: what the range carries besides its pid and devices, its signature
        by itself; and the line). The last 64 enqueues kept. (The digest, 16 bytes of BLAKE2b, stands for those bytes
        as a key: run_sequence's launch images are keyed by it and hold no copy of a line, which held up to 256 lines of
        a megabyte or so in memory; two different contents with one digest are not to be expected.) Kept: the last
        ORRERY_RTA_MEMO (16) enqueues asked for (the chips are queued a few enqueues apart; a miss reads the member again:
        64 kept about 135 MB of lines on a captured 32-chip decode step); self.__dict__["_rta_line_reads"] counts the reads."""
        memo = self.__dict__.setdefault("_rta_line_memo", {})
        if n in memo:
            out = memo.pop(n)  # (the last asked for at the end: the least recent goes first)
            memo[n] = out
            return out
        self.__dict__["_rta_line_reads"] = self.__dict__.get("_rta_line_reads", 0) + 1
        raw = self._rta_raw(n)
        out = {}
        if raw:
            lines = raw.split(b"\n")
            if not (lines[0].startswith(b'{"n": ') and lines[0].endswith(b'"ranges": [')):
                raise ValueError(f"rta_{n}: not the capture's line format")
            for ln in lines[1:]:
                if not ln.startswith(b'{"pid": '):
                    continue
                ln = ln[:-1] if ln.endswith(b",") else ln
                pid = int(ln[8:ln.index(b",", 8)])
                k = ln.index(b', "kernels": ')
                out[pid] = (hashlib.blake2b(memoryview(ln)[k + 2:-1], digest_size=16).digest(), ln)
        memo[n] = out
        keep = int(os.environ.get("ORRERY_RTA_MEMO", "16"))
        while len(memo) > keep:
            memo.pop(next(iter(memo)))
        return out

    def _rta_tgz_member(self, name: str) -> bytes | None:
        """A member of dump/rta.tgz. The archive is read once, in order, and each member kept compressed on its own
        (zlib, level 1): reading members of a gzip'd tar out of order decompressed it from the start each time (a
        captured 32-chip decode step's 1.5 GB of runtime args: about 2,000 s of its queuing), one member now costs its own bytes."""
        if not hasattr(self, "_rta_blobs") and not self._rta_from_cache():
            import tarfile  # noqa: PLC0415
            import tempfile  # noqa: PLC0415
            import zlib  # noqa: PLC0415
            # (the compressed members go to an unnamed temporary file, each read back by its place: ~53 MB a 32-chip
            # step's process does not hold; with ORRERY_CACHE_DIR, to a file there kept for the next processes)
            cdir = self._orrery_cache_dir()
            spill = tempfile.NamedTemporaryFile(dir=cdir, delete=False) if cdir else tempfile.TemporaryFile()
            blobs = {}
            with tarfile.open(self.root / "dump" / "rta.tgz", "r|gz") as tf:
                for m in tf:
                    f = tf.extractfile(m) if m.isfile() else None
                    if f is not None:
                        z = zlib.compress(f.read(), 1)
                        blobs[m.name.split("/")[-1]] = (spill.tell(), len(z))
                        spill.write(z)
            spill.flush()
            if cdir:  # (the blobs and their index under the cache dir, each renamed in place: a reader sees both or none)
                os.replace(spill.name, cdir / "rta.blobs")
                tmp = cdir / f"rta.idx.{os.getpid()}"
                tmp.write_text(json.dumps({"stamp": self._rta_stamp(), "blobs": blobs}))
                os.replace(tmp, cdir / "rta.idx")
            self._rta_spill = spill
            self._rta_blobs = blobs
        at = self._rta_blobs.get(name)
        if at is None:
            return None
        import zlib  # noqa: PLC0415
        return zlib.decompress(os.pread(self._rta_spill.fileno(), at[1], at[0]))

    def _orrery_cache_dir(self):
        """ORRERY_CACHE_DIR/<the capture's key>/ (made), or None: unset (the default, nothing kept between processes).
        What a capture's processes make again each time and that only its files decide (the runtime args' members
        recompressed, orrery.approx's routing summaries) is kept there, stamped with those files' sizes and times."""
        base = os.environ.get("ORRERY_CACHE_DIR", "")
        if not base:
            return None
        d = Path(base) / hashlib.blake2b(str(Path(self.root).resolve()).encode(), digest_size=8).hexdigest()
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _rta_stamp(self) -> list:
        st = (self.root / "dump" / "rta.tgz").stat()
        return [str(Path(self.root).resolve()), st.st_size, st.st_mtime_ns]

    def _rta_from_cache(self) -> bool:
        """The members' blobs and index a process before this one kept under ORRERY_CACHE_DIR, if their stamp is the
        capture's (the same bytes as making them here)."""
        cdir = self._orrery_cache_dir()
        if not cdir or not (cdir / "rta.idx").exists() or not (cdir / "rta.blobs").exists():
            return False
        try:
            idx = json.loads((cdir / "rta.idx").read_text())
        except (OSError, ValueError):
            return False
        if idx.get("stamp") != self._rta_stamp():
            return False
        self._rta_spill = open(cdir / "rta.blobs", "rb")  # noqa: SIM115
        self._rta_blobs = {k: tuple(v) for k, v in idx["blobs"].items()}
        return True

    def _rta_raw(self, n: int) -> bytes:
        p = self.root / "dump" / f"rta_{n}.json"
        if p.exists():
            return p.read_bytes()
        if not (self.root / "dump" / "rta.tgz").exists():
            return b""
        b = self._rta_tgz_member(f"rta_{n}.json")
        return b if b is not None else b""

    def _rta_read(self, n: int) -> dict:
        raw = self._rta_raw(n)
        return json.loads(raw) if raw else {}


@dataclass
class ReplayStats:
    writes: int = 0
    reg_writes: int = 0
    resets: int = 0
    waits: int = 0
    waits_failed: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)
    cycles: int = 0
    wall_s: float = 0.0
    synth_boots: int = 0   # chips the host log has no record of, their Tensix firmware launched by orrery (_boot_unlogged)
    eth_harts_parked: int = 0  # Ethernet harts the host released with no reset PC set, kept in reset (_eth_release_bits)


def clock_scaled(timing: dict, s: float) -> dict:
    """The timing of a chip whose AI clock is 1 / s of the reference (hardware data per chip: a power-capped chip of a
    Galaxy runs ~910 MHz against 1,350, s ~1.48). The engine counts reference cycles, so
    what runs on the AI clock takes s times the cycles: the Tensix instructions and their issue (tt_scale_* over the
    whole grid, the fraction carried), the RISCs' cycles a class, the NoC's per-hop / issue / header cycles and its bytes
    a cycle (NIU and links), the Tensix pack / unpack rates, the L1 atomic and the poll wake. The DRAM channels and the
    Ethernet links keep their own clocks (unchanged). RISC costs of 1 cycle stay 1 (integer cycles)."""
    if abs(s - 1.0) < 1e-6:
        return timing
    t = dict(timing)
    t["tt_scale_xmask"] = (1 << 31) - 1
    t["tt_scale_pct"] = int(round(100 * s * int(timing.get("tt_scale_pct", 100)) / 100))
    cost = [k for k in t if k.startswith("cpi.")] + ["noc_issue", "noc_hop", "noc_header", "noc_issue_hold", "l1_atomic",
                                                     "poll_wake", "noc_mc_dest_cycles", "noc_mc_n1_col_cycles",
                                                     "noc_mc_n1_colout_cycles", "noc_mc_n1_rect_cycles"]
    for k in cost:
        if k in t:
            t[k] = max(1, int(round(int(t[k]) * s)))
    for k in ("noc_bytes_per_cycle", "noc_link_bytes_per_cycle", "tt_pack_dest_bytes_per_cycle",
              "tt_unpack_dest_bytes_per_cycle"):
        if k in t and int(t[k]):
            t[k] = max(1, int(round(int(t[k]) / s)))
    return t


class MultiChip:
    """Every chip of a capture under orrery, joined by its links."""

    def __init__(self, cap: Capture, timing: dict | None = None, threads: int = 1, window: int | None = None,
                 dram_risc: bool = False, chip_mhz: dict | None = None, ref_mhz: float = 1350.0):
        """chip_mhz: {chip id: its AI clock in MHz} for the chips that do not run at ref_mhz (clock_scaled; default
        none: every chip at the reference)."""
        if timing is None:
            timing = default_timing()
        self.cap = cap
        self.timing = timing
        self.runs: list[Run] = []
        self.tile_of: list[dict] = []        # per chip: (virtual x, y) -> tile, for the modelled cores
        self.live: list[set] = []            # per chip: the tiles booted (worker cores, active Ethernet cores)
        self.workers: list[dict] = []        # per chip: logical (x, y) -> tile
        self.workers_phys: list[dict] = []   # per chip: logical (x, y) -> physical (x, y)
        self.v2p: list = []                  # per chip: its virtual_to_physical
        self.reset_shadow: list[dict] = []   # per chip: tile -> SOFT_RESET_0 as the host left it
        self.eth_tiles: list[list] = []      # per chip: the active Ethernet tiles
        self.eth_unbooted: list = []         # (device, virtual (x, y)): active Ethernet cores without an image, idle
        self.chip_mhz = dict(chip_mhz or {})
        for c in cap.spec.chips:
            mhz = float(self.chip_mhz.get(c.id, ref_mhz))
            t_chip = clock_scaled(timing, ref_mhz / mhz)
            if (timing or {}).get("chip_jitter") or (timing or {}).get("chip_jitter_static"):
                t_chip = dict(t_chip, chip_jitter_index=len(self.runs) if hasattr(self, "runs") else 0)
            r = Run(c.harvest, t_chip)
            self.runs.append(r)
        self._load_images()
        self.dedup()  # (the chips' images: the same pages, shared)
        if dram_risc:  # (the DRAM tiles' RISCs, orrery.drisc: made before the engines start)
            from .drisc import add_tiles  # noqa: PLC0415
            for r in self.runs:
                add_tiles(r)
        for r in self.runs:
            r.start()
        lat = int(timing.get("eth_latency", 600))
        if int(timing.get("eth_reg_latency", 0)):  # (a register write's own latency: the window no longer than either)
            lat = min(lat, int(timing["eth_reg_latency"]))
        self.sys = System(self.runs, cap.spec, window or lat, threads)

    # ---- boot
    def _any_program(self) -> Program:
        return self.cap.bundle.programs[0]

    def _profiler_ids(self):
        """boot_profiler_ids: (the numbering {(x, y) physical on the reference chip: FLAT_ID}, the reference chip's
        coordinate map, the cores a bank holds) as the host makes them. None: off.

        The host numbers the first chip of the board type (tt_cluster.cpp generate_virtual_to_profiler_flat_id_mapping)
        and gives every chip's core at the same virtual coordinate that number, so the numbering depends on that
        chip's harvested column. Which chip it was is not in the capture: the reference is the chip of the lowest
        device id whose numbering gives the captured probe cores (a Tensix one's, an active Ethernet one's) the
        FLAT_IDs they hold; with none, the lowest device id (warned: a few ids then differ by one column's cores,
        each core keeps an id of its own)."""
        if not int((self.timing or {}).get("boot_profiler_ids", 0)):
            return None
        from .launch import (_FW_RESET_TO, _warn_profiler_once, find_profiler_control,  # noqa: PLC0415
                             profiler_control, profiler_flat_ids)
        devs = self.cap.system.get("devices") or [{"id": c.id, "harvesting_mask": c.harvest} for c in self.cap.spec.chips]
        devs = sorted(devs, key=lambda v: v["id"])
        plo = self._any_program().hal("PROFILER")[0]
        probes = []  # (virtual (x, y), the FLAT_ID it holds in the capture)
        ids0, per_bank = profiler_flat_ids(int(devs[0]["harvesting_mask"]))
        for c in self.cap.spec.chips:
            img = self.cap.l1_init.get(c.id)
            fw = profiler_control(img, plo, per_bank) if img is not None else None
            if fw is None:
                continue
            flat_at = lambda b, lo: struct.unpack_from("<I", b, lo + 4 * (fw + _FW_RESET_TO["flat_id"]))[0]  # noqa: E731
            if "0,0" in c.extra.get("workers", {}):  # (the init image is the logical (0, 0) core's)
                probes.append((tuple(c.extra["workers"]["0,0"]), flat_at(img, plo)))
            e = self.cap.l1_init_eth.get(c.id)
            if e is not None:
                elo = find_profiler_control(e[0], e[1]["core_info"], e[1]["core_info"] + 1024, img[plo:plo + 256], fw)
                if elo is not None:
                    probes.append((tuple(e[1]["virtual"]), flat_at(e[0], elo)))
            break
        maps = {}
        for v in devs:
            hv = int(v["harvesting_mask"])
            if hv not in maps:
                maps[hv] = (profiler_flat_ids(hv)[0], Run(hv))
            ids, m = maps[hv]
            if all(ids.get(tuple(m.virtual_to_physical(*vxy))) == got for vxy, got in probes):
                return ids, m, per_bank
        ids, m = maps[int(devs[0]["harvesting_mask"])]
        _warn_profiler_once(f"boot_profiler_ids: no chip's numbering gives the probe cores their captured FLAT_IDs "
                            f"{probes}: the lowest device id's ({devs[0]['id']}) is used")
        return ids, m, per_bank

    def _load_images(self) -> None:
        from .launch import (_FW_RESET_TO, _warn_profiler_once, find_profiler_control, patch_profiler_ids,  # noqa: PLC0415
                             profiler_control)
        prog = self._any_program()
        core_info = prog.hal("CORE_INFO")
        plo = prog.hal("PROFILER")[0]
        pids = self._profiler_ids()
        for i, c in enumerate(self.cap.spec.chips):
            r = self.runs[i]
            dev = c.id
            tiles, live, workers, wphys = {}, set(), {}, {}
            img = self.cap.l1_init.get(dev)
            if img is None:
                raise ValueError(f"no Tensix init image for device {dev}")
            fw = profiler_control(img, plo, pids[2]) if pids is not None else None
            if pids is not None and fw is None and any(img[plo:plo + 256]):  # (all 0: the profiler was off)
                _warn_profiler_once(f"boot_profiler_ids: device {dev}'s init image has no profiler CORE_COUNT_PER_DRAM "
                                    f"{pids[2]} in a known layout: its cores keep the probe core's FLAT_ID")

            def flat_of(vx, vy, what):
                p = pids[1].virtual_to_physical(vx, vy)
                if tuple(p) not in pids[0]:
                    raise ValueError(f"boot_profiler_ids: device {dev}: {what} virtual ({vx},{vy}) is {p} on the "
                                     f"reference chip, not a core of its numbering")
                return pids[0][tuple(p)]

            for key, (vx, vy) in c.extra.get("workers", {}).items():
                lx, ly = map(int, key.split(","))
                px, py = r.virtual_to_physical(vx, vy)
                t = r.tile_at(px | (py << 6))
                if t < 0:
                    raise ValueError(f"device {dev}: worker {key} virtual ({vx},{vy}) -> ({px},{py}) is not a tile")
                im = bytearray(img)
                _patch_core_info(im, core_info, (0, 0), (lx, ly), (17, 12))
                if fw is not None:
                    if (lx, ly) == (0, 0):
                        got = struct.unpack_from("<I", img, plo + 4 * (fw + _FW_RESET_TO["flat_id"]))[0]
                        if got != flat_of(vx, vy, "worker"):
                            _warn_profiler_once(f"boot_profiler_ids: the probe core has FLAT_ID {got} in the capture,"
                                                f" {flat_of(vx, vy, 'worker')} by the numbering")
                    patch_profiler_ids(im, plo, fw, flat_of(vx, vy, f"worker {key}"), (px, py))
                r.l1_write(t, 0, bytes(im))
                tiles[(vx, vy)] = t
                live.add(t)
                workers[(lx, ly)] = t
                wphys[(lx, ly)] = (px, py)
            eth = []
            e_img = self.cap.l1_init_eth.get(dev)
            chan_of = {tuple(e["virtual"]): e["chan"] for e in c.extra.get("eth", [])}
            for e in c.extra.get("active_eth", []):
                vx, vy = e["virtual"]
                px, py = r.virtual_to_physical(vx, vy)
                t = r.tile_at(px | (py << 6))
                if t < 0 or tile_info(r, t)[1] != "E":
                    raise ValueError(f"device {dev}: active eth core virtual ({vx},{vy}) -> ({px},{py}) is not an Ethernet tile")
                if (vx, vy) in chan_of and tile_info(r, t)[2] != chan_of[(vx, vy)]:
                    raise ValueError(f"device {dev}: eth core virtual ({vx},{vy}) is channel {chan_of[(vx, vy)]} on the "
                                     f"device, channel {tile_info(r, t)[2]} in orrery (the chip's Ethernet harvesting differs)")
                if e_img is None:
                    if self.cap.l1_init_eth:
                        raise ValueError(f"no Ethernet init image for device {dev}")
                    # (a no-device capture with no Ethernet image at all, e.g. a mock of a system with fabric links:
                    # its active Ethernet cores are not booted; programs off the fabric run as on the device, one
                    # that talks over the fabric waits for ever: assemble a system part first, orrery_assemble.py)
                    self.eth_unbooted.append((dev, (vx, vy)))
                    continue
                im = bytearray(e_img[0])
                meta = e_img[1]
                _patch_core_info(im, (meta["core_info"], 512), tuple(meta["logical"]), tuple(e["logical"]), (17, 12))
                if fw is not None:  # (its control vector: where the Tensix one's host settings are, near its core_info)
                    elo = find_profiler_control(im, meta["core_info"], meta["core_info"] + 1024,
                                                img[plo:plo + 256], fw)
                    if elo is None:
                        _warn_profiler_once(f"boot_profiler_ids: device {dev}: no single profiler control vector "
                                            f"near the Ethernet image's core_info; its FLAT_ID stays")
                    else:
                        patch_profiler_ids(im, elo, fw, flat_of(vx, vy, "eth core"), (px, py))
                # (the host zeroes ncrisc_halt before the firmware's launch; the image was read after it)
                from .launch import _chip_json  # noqa: PLC0415
                mb = _chip_json()["eth"]["fw_mailbox"]
                im[mb:mb + 8] = bytes(8)
                r.l1_write(t, 0, bytes(im))
                tiles[(vx, vy)] = t
                live.add(t)
                eth.append((t, meta))
            self.tile_of.append(tiles)
            self.live.append(live)
            self.workers.append(workers)
            self.workers_phys.append(wphys)
            self.v2p.append(r.virtual_to_physical)
            self.eth_tiles.append(eth)
            self.reset_shadow.append({t: SOFT_RESET_ALL for t in live})
            # (each chip's images shared with the chips' before it as they are written: the 32 chips' whole images,
            # about 630 MB before a dedup, were all held at once, and the page pool kept that much)
            self.dedup(fresh=True)

    def start_eth_firmware(self) -> None:
        """Each active Ethernet core's ERISC0 into its firmware (the base firmware's jump, which the log does not
        have: it happened before the image was read); ERISC1 stays in reset until the firmware releases it."""
        from .launch import _chip_json  # noqa: PLC0415
        harts = _chip_json()["eth"]["harts"]
        e0 = harts[0]

        # The base firmware calls into it on its own stack, with its global pointer and its own local data
        # (active_erisc-crt0.cc keeps sp and gp; base firmware functions run from the metal firmware's context switch).
        # The device's copy: the local memory enter_reset saved (fw_lmem_save), its frame (gp at stack_save + 52), and
        # the stack pointer at _start: stack_save + enter_reset's frame + main's + _start's (the firmware's disasm).
        eth = _chip_json()["eth"]
        save, mb = eth["fw_lmem_save"], eth["fw_mailbox"]
        frames = _fw_frames(self.cap.root)
        for i, ts in enumerate(self.eth_tiles):
            r = self.runs[i]
            for t, meta in ts:
                img = self.cap.l1_init_eth[self.cap.spec.chips[i].id][0]
                stack_save = struct.unpack_from("<I", img, mb + 4)[0]
                lmem = img[save:save + e0["local_mem"]]
                local = 0xFFB00000
                if local <= stack_save < local + e0["local_mem"]:
                    # (without the capture's disasm, _start's and main's frames are not known: the stack then starts
                    # right above enter_reset's frame, `frames` bytes lower than on the device (dead stack either way:
                    # _start is entered afresh). The global pointer and the local data come from the saved copy, not
                    # from the disasm; with the base firmware replaced by its stub (docs/capture.md, section 7) the
                    # base firmware's local data and stack, the frame's gp included, are zeros: no code runs that
                    # needs them)
                    if not frames:
                        _warn_eth_no_disasm(self.cap.root)
                    gp = struct.unpack_from("<I", lmem, stack_save - local + 52)[0]
                    sp = stack_save + 64 + frames
                    lmem_write(r, t, e0["slot"], 0, lmem)
                    hart_set_reg(r, t, e0["slot"], 3, gp)
                else:  # (no saved frame: the top of the local memory, no base firmware data)
                    sp = local + e0["local_mem"]
                mmio_write(r, t, e0["reset_pc_reg"], meta["fw_launch"])
                v = SOFT_RESET_ALL & ~e0["soft_reset_bit"]
                mmio_write(r, t, SOFT_RESET_0, v)
                hart_set_reg(r, t, e0["slot"], 2, sp)
                self.reset_shadow[i][t] = v

    def _reset_bits(self, run: Run, tile: int, umd: int) -> int:
        _, kind, _ = tile_info(run, tile)
        if kind == "T":
            bits = 0
            for b, v in _UMD_TENSIX.items():
                if umd >> b & 1:
                    bits |= v
            return bits
        from .launch import _chip_json  # noqa: PLC0415
        harts = _chip_json()["eth"]["harts"]
        bits = 0
        if umd & 1:  # ALL
            bits |= harts[0]["soft_reset_bit"] | harts[1]["soft_reset_bit"]
        if umd >> 2 & 1:  # ALL_DATA_MOVEMENT
            bits |= harts[0]["soft_reset_bit"] | harts[1]["soft_reset_bit"]
        if umd >> 3 & 1:  # ERISC0 (= BRISC)
            bits |= harts[0]["soft_reset_bit"]
        if umd >> 4 & 1:  # ERISC1 (= TRISC0)
            bits |= harts[1]["soft_reset_bit"]
        return bits

    def _eth_release_bits(self, run: Run, tile: int, bits: int, st: "ReplayStats") -> int:
        """An Ethernet core's harts the host lets out of reset, less those whose reset PC register holds 0: one the
        host set no reset PC for (on an active Ethernet core in tt-metal's single-ERISC mode the host releases ERISC1
        with ERISC0 though no firmware is placed for it; the device's base firmware leaves it parked) would run from
        address 0. orrery keeps such a hart in reset (counted: eth_harts_parked)."""
        from .launch import _chip_json  # noqa: PLC0415
        for h in _chip_json()["eth"]["harts"]:
            if bits & h["soft_reset_bit"] and mmio_read(run, tile, h["reset_pc_reg"]) == 0:
                bits &= ~h["soft_reset_bit"]
                st.eth_harts_parked += 1
        return bits

    def replay(self, wait_budget: int = 5_000_000, verbose: bool = False) -> ReplayStats:
        """The host's setup, in order: its writes (memory and registers), resets, and the reads it waited on (each a
        wait until the word holds what the host read, at most `wait_budget` cycles; a read whose value never comes is
        listed). Accesses to cores orrery does not boot (dispatch, idle Ethernet, DRAM, PCIe, ARC) are skipped."""
        st = ReplayStats()
        t0 = time.perf_counter()
        log = self.cap.hostlog
        # consecutive reads of one word are a poll: only the last read (the value the host waited for) counts
        recs = []
        for k, rec in enumerate(log):
            if rec.op in (OP_READ, OP_REG_READ) and k + 1 < len(log):
                nx = log[k + 1]
                if nx.op == rec.op and (nx.chip, nx.x, nx.y, nx.addr) == (rec.chip, rec.x, rec.y, rec.addr):
                    continue
            recs.append(rec)
        idx = {c.id: i for i, c in enumerate(self.cap.spec.chips)}

        def skip(why):
            st.skipped[why] = st.skipped.get(why, 0) + 1

        logged = {rec.chip for rec in log}
        for i, c in enumerate(self.cap.spec.chips):
            if c.id not in logged:
                self._boot_unlogged(i, wait_budget, st)

        for rec in recs:
            if rec.chip not in idx:
                skip("chip not in the system")
                continue
            i = idx[rec.chip]
            r = self.runs[i]
            t = self.tile_of[i].get((rec.x, rec.y))
            if t is None:
                skip(f"core kind {rec.kind} not booted")
                continue
            if rec.op in (OP_ASSERT, OP_DEASSERT):
                umd = struct.unpack_from("<Q", rec.data)[0] if rec.data else 0
                bits = self._reset_bits(r, t, umd)
                if rec.op == OP_DEASSERT and rec.kind == "E":
                    bits = self._eth_release_bits(r, t, bits, st)
                v = self.reset_shadow[i][t]
                v = v | bits if rec.op == OP_ASSERT else v & ~bits
                self.reset_shadow[i][t] = v
                self._host_now()
                mmio_write(r, t, SOFT_RESET_0, v)
                st.resets += 1
            elif rec.op in (OP_WRITE, OP_REG_WRITE):
                if rec.data is None:
                    skip("write without data")
                    continue
                self._host_now()
                if rec.addr < 0xFF000000:
                    r.l1_write(t, rec.addr, rec.data)
                    st.writes += 1
                else:
                    for k in range(0, len(rec.data) - 3, 4):
                        mmio_write(r, t, rec.addr + k, struct.unpack_from("<I", rec.data, k)[0])
                    st.reg_writes += 1
            elif rec.op in (OP_READ, OP_REG_READ):
                if rec.data is None or rec.addr >= 0xFF000000 or len(rec.data) > 8:
                    skip("read not waited on (large, register or without data)")
                    continue
                want = struct.unpack_from("<I", rec.data[:4].ljust(4, b"\0"))[0]
                n = len(rec.data)
                mask = 0xFFFFFFFF if n >= 4 else (1 << (8 * n)) - 1
                if (r.l1_word(t, rec.addr & ~3) >> (8 * (rec.addr & 3)) & mask) == want & mask:
                    continue
                st.waits += 1
                now = self.sys.now
                tt, ok = self.sys.wait(i, t, rec.addr & ~3, want << (8 * (rec.addr & 3)),
                                       mask << (8 * (rec.addr & 3)), now + wait_budget)
                if not ok:
                    got = r.l1_word(t, rec.addr & ~3)
                    st.waits_failed.append((rec.chip, (rec.x, rec.y), hex(rec.addr), hex(want), hex(got)))
                    if verbose:
                        print(f"replay: chip {rec.chip} core ({rec.x},{rec.y}) 0x{rec.addr:x}: waited for 0x{want:x}, "
                              f"has 0x{got:x} at {tt}", flush=True)
        st.cycles = self.sys.now
        st.wall_s = time.perf_counter() - t0
        return st

    def _boot_unlogged(self, i: int, wait_budget: int, st: "ReplayStats") -> None:
        """A chip the host log has no record of (a no-device capture: the mock logs none): the host's firmware launch
        as tt-metal makes it (RiscFirmwareInitializer: the init image written, BRISC let out of reset - its firmware
        releases the other RISCs - then the host waits for each core's go message to read RUN_MSG_DONE), on the
        chip's Tensix workers. Its Ethernet cores are left as booted (with no image: idle)."""
        from .launch import BRISC_RESET_BIT  # noqa: PLC0415
        r = self.runs[i]
        go = self._any_program().hal("GO_MSG")[0]
        tiles = sorted(self.workers[i].values())
        for t in tiles:
            v = self.reset_shadow[i][t] & ~BRISC_RESET_BIT
            self.reset_shadow[i][t] = v
            self._host_now()
            mmio_write(r, t, SOFT_RESET_0, v)
            st.resets += 1
        for t in tiles:
            if r.l1_word(t, go) & 0xFF000000 == 0:
                continue
            st.waits += 1
            tt, ok = self.sys.wait(i, t, go, 0, 0xFF000000, self.sys.now + wait_budget)
            if not ok:
                st.waits_failed.append((self.cap.spec.chips[i].id, "worker", hex(go), "0x0", hex(r.l1_word(t, go))))
        st.synth_boots += 1

    def dedup(self, fresh: bool = False) -> int:
        """Shares the memory pages with the same bytes among the chips (and lets go of the pages of only zeros): less
        memory, the same values. Between runs. Returns the pages let go. fresh: the pages made since the last dedup
        only, against the pages it saw (orrery_dedup_fresh: cheap enough to call often)."""
        from .system import _sigs  # noqa: PLC0415
        from .carrier import _ok  # noqa: PLC0415
        import ctypes as C  # noqa: PLC0415
        arr = (C.c_void_p * len(self.runs))(*[r.h for r in self.runs])
        n = C.c_uint64()
        f = _sigs().orrery_dedup_fresh if fresh else _sigs().orrery_dedup
        _ok(f(arr, len(self.runs), C.byref(n)))
        return n.value

    def _host_now(self) -> None:
        from .system import _sigs  # noqa: PLC0415
        from .carrier import _ok  # noqa: PLC0415
        _ok(_sigs().orrery_system_set_now(self.sys.h, self.sys.now))

    # ---- programs
    def run_enqueue(self, entry: dict, run_limit: int = 50_000_000, keep_payload: bool | None = None) -> dict:
        """One enqueue of the capture (a line of seq.jsonl): each range's program on every chip of the range, with
        that enqueue's runtime args (rta_<n>.json), from a go at the same time on every chip; runs until every core
        is DONE. Returns per chip the go and the last core's DONE (cycles)."""
        idx = {c.id: i for i, c in enumerate(self.cap.spec.chips)}
        launched = []
        self._host_now()
        t_go = self.sys.now
        for rg in entry["ranges"]:
            p2 = _seq_program(self.cap, entry, rg)
            for dev in rg["devices"]:
                i = idx[dev]
                launched.append((i, self._launch(i, p2, keep_payload)))
        t_end, done = self.sys.run(t_go + run_limit)
        out = {}
        for i, cores in launched:
            r = self.runs[i]
            times = r.done_times(len(cores))
            out[self.cap.spec.chips[i].id] = {"go": t_go, "end": max(times) if all(times) else None, "done": all(times)}
        for i, _ in launched:
            self.runs[i].set_done([], 0, 0, 0)
        if not done:
            raise RuntimeError(f"enqueue {entry['n']}: not done by {t_end}")
        return out

    def _launch(self, i: int, prog: Program, keep_payload: bool | None) -> list[int]:
        r = self.runs[i]
        base = prog.kernel_config_base
        cores = []
        for g in prog.groups():
            for c in g["core_list"]:
                t = self.workers[i].get(tuple(c))
                if t is None:
                    raise ValueError(f"chip {i}: program {prog.id} core {c} is not a booted worker")
                cbs = [(cb["address"], cb["address"] + cb["size"]) for cb in prog.cbs(c)]
                for lo, hi in cbs + psem_arg_ranges(prog, g, tuple(c), cbs):
                    r.add_payload(t, lo, hi)
                for addr, blob in kernel_config_image(prog, g, c, base):
                    r.l1_write(t, addr, blob)
                lm = LaunchMsg(bytearray(g["launch"].raw))
                lm.set_kernel_config_base(0, base)
                lm.set_mode(DISPATCH_MODE_HOST)
                lm.set_preload(0)
                r.l1_write(t, prog.hal("LAUNCH")[0], bytes(lm.raw))
                cores.append(t)
        # (no read-only range: the engine applies one to every tile, and the Ethernet tiles' L1 there is live)
        go = prog.hal("GO_MSG")[0]
        r.set_done(cores, go, 0xFF000000, 0)
        for t in cores:
            r.l1_write(t, go, bytes([0, 0, 0, RUN_MSG_GO]))
        return cores


def boot(cap: Capture, timing: dict | None = None, threads: int = 1, verbose: bool = False) -> MultiChip:
    """Every chip booted from its images, the Ethernet firmware started, the host's setup replayed."""
    mc = MultiChip(cap, timing, threads)
    mc.start_eth_firmware()
    mc.replay_stats = mc.replay(verbose=verbose)
    return mc


# ---------------------------------------------------------------- a sequence of enqueues, each chip on its own (stage 2)

def snapshot_file(dump: Path, n: int) -> Path | None:
    """dump/snap_<n>.bin, or None when the capture holds no snapshot for enqueue n. A snapshot that is a link whose
    target is gone raises (an assembled or sliced case links its snapshots into the directory it was made from: with
    that directory removed, a run would go on with zeros where the host wrote positions, page tables and routing, and
    its times would still look plausible: a 1M-token-context step's scores op ran at 87 us instead of 222)."""
    sp = dump / f"snap_{n}.bin"
    if sp.exists():
        return sp
    if sp.is_symlink():
        raise FileNotFoundError(f"{sp} links to {os.readlink(sp)}, which is gone: the case's snapshots were removed "
                                "(make the case again, or keep the directory it links into)")
    return None


def read_snapshot(path: Path) -> list[tuple]:
    """snap_<n>.bin: (kind 'D' / 'L', device, x, y, address, bytes) records."""
    raw = path.read_bytes()
    out, i = [], 0
    while i + 20 <= len(raw):
        kind, _, dev, x, y, addr, ln = struct.unpack_from("<BBHHHQI", raw, i)
        i += 20
        out.append((chr(kind), dev, x, y, addr, raw[i:i + ln]))
        i += ln
    return out


def read_snapshot_places(path: Path) -> tuple[list[tuple], list[int]]:
    """read_snapshot's records and each record's bytes' offset in the file (a later reader of one chip's records seeks
    to them: run_sequence's snapshot memo)."""
    raw = path.read_bytes()
    out, offs, i = [], [], 0
    while i + 20 <= len(raw):
        kind, _, dev, x, y, addr, ln = struct.unpack_from("<BBHHHQI", raw, i)
        i += 20
        out.append((chr(kind), dev, x, y, addr, raw[i:i + ln]))
        offs.append(i)
        i += ln
    return out, offs


def _dram_banks(image: bytes, prog: Program, run: Run) -> list[tuple[int, int]]:
    """(channel, offset) of each DRAM bank, from a boot image's bank tables (as launch.dram_pieces)."""
    from .launch import _chip_json  # noqa: PLC0415
    spec = _chip_json()
    cols, groups = spec["dram_columns"], spec["dram_channel_rows"]
    n_banks = len(cols) * len(groups)
    lo = prog.hal("BANK_TO_NOC_SCRATCH")[0]
    xy = struct.unpack_from(f"<{2 * n_banks}H", image, lo)[:n_banks]
    offs = struct.unpack_from(f"<{n_banks}i", image, lo + 4 * n_banks + 4 * spec["firmware_l1_banks"])
    out = []
    for b, v in enumerate(xy):
        px, py = run.virtual_to_physical(v & 63, v >> 6)
        ch = next(k * len(groups) + g for k, c in enumerate(cols) if c == px for g, rows in enumerate(groups) if py in rows)
        out.append((ch, offs[b]))
    return out


ANY_TILE = 0x20000000  # (a blob record's tile flag: an L1 write to any core at the go, engine/src/sim.h kHostAnyTile)


def _blob(ranges: list[tuple[int, int, int]], writes: list[tuple[int, int, bytes | int]]) -> bytes:
    """host.cpp's blob: the payload ranges (tile, lo, hi), then the writes (tile or 0x80000000 | channel, address, bytes;
    or tile, address, a shared image's id: _image_id)."""
    b = bytearray(struct.pack("<I", len(ranges)))
    for t, lo, hi in ranges:
        b += struct.pack("<III", t, lo, hi)
    for t, a, d in writes:
        if isinstance(d, int):
            b += struct.pack("<III", t | 0x40000000, a, d)
        else:
            b += struct.pack("<III", t, a, len(d)) + d
    return bytes(b)


_IMAGES: dict[int, tuple[bytes, int]] = {}  # id(bytes) -> (the bytes, kept alive; the engine's image id)


_IMAGES_BY_CONTENT: dict[bytes, int] = {}  # the bytes -> the engine's image id (a binary the same on every chip's
# program: one image)


def _image_id(data: bytes) -> int:
    """The engine's shared image (orrery_image_add) for a kernel binary, added once per process (and once per content:
    the per-device programs of an enqueue carry the same binaries in their own files)."""
    hit = _IMAGES.get(id(data))
    if hit is not None and hit[0] is data:
        return hit[1]
    i = _IMAGES_BY_CONTENT.get(bytes(data))
    if i is None:
        from .system import _sigs  # noqa: PLC0415
        i = _sigs().orrery_image_add(data, len(data))
        _IMAGES_BY_CONTENT[bytes(data)] = i
    _IMAGES[id(data)] = (data, i)
    return i


_SIG_DROP = ("program_id", "device_id", "devices", "build", "errors")


def _program_sig(prog: Program) -> bytes:
    """What the launch blob of a program takes from it (its json, binaries by content), but its ids: two programs with
    the same signature and the same runtime args write the same bytes at their launch but for the launch message
    (it carries the kernels' ids; written per program)."""
    s = prog.__dict__.get("_orrery_sig")
    if s is not None:
        return s
    import hashlib  # noqa: PLC0415
    d = {k: v for k, v in prog.d.items() if k not in _SIG_DROP}
    d["l1"] = {k: v for k, v in d.get("l1", {}).items() if k != "tensix_harvesting_mask"}
    ks = []
    for k in d.get("kernels", []):
        k = {f: v for f, v in k.items() if f != "binaries"}
        ks.append(k)
    d["kernels"] = ks
    d["bins"] = sorted((kid & 0xFFFF, b, _image_id(v)) for (kid, b), v in prog.bins.items())
    d["kernel_groups"] = [{f: (v if f != "kernel_ids" else [x & 0xFFFF for x in v]) for f, v in g.items()
                           if f != "launch_msg"} for g in d.get("kernel_groups", [])]
    s = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).digest()
    prog.__dict__["_orrery_sig"] = s
    return s


def _seq_program(cap: "Capture", entry: dict, rg: dict, x: dict | None = ...) -> Program:
    """The range's program with this enqueue's runtime args (rta_<n>.json; `x`: its range there, decoded, None if the
    enqueue has none for this program)."""
    prog = cap.program(rg["pid"])
    if x is ...:
        rngs = {r["pid"]: r for r in cap.rta(entry["n"]).get("ranges", [])}
        x = rngs.get(rg["pid"])
    if x is None:
        return prog
    d = dict(prog.d)
    d["kernels"] = [dict(k) for k in prog.d["kernels"]]
    for k in d["kernels"]:
        a = x["kernels"].get(str(k["id"]))
        if a is not None:
            k["runtime_args"] = a["rt"]
            k["common_runtime_args"] = a["crt"]
    if "cfg" in x:  # (the dispatcher's config words, when the capture has them)
        d["cfg"] = x["cfg"]
    return Program(prog.path, d, prog.bins)


HARTS = ("BRISC", "TRISC0", "TRISC1", "TRISC2", "NCRISC")
STILL_WARN_S = 120  # run_sequence: warn once when the engine's time stands still this long (wall seconds)


DIAGS = ((0, "payload_loads"), (1, "dram_beyond"), (2, "noc_zero"), (3, "resp_at_done"), (4, "resp_at_go"),
         (5, "cb_stray"), (6, "mc_cross"), (7, "mc_dram"), (8, "psem_drift"), (9, "psem_bounded"), (10, "l1_fwreg"))
NOT_ALARMS = {"psem_bounded"}  # (recorded in the run's diag, never warned: the design's own form)


def run_diag(mc: "MultiChip", out: dict, warn: bool = True) -> dict:
    """The run's diagnostics per chip (carrier.Run.diag: the cores' loads of payload the run dropped, DRAM accesses
    past the allocatable bank size, NoC transfers of 0 bytes, NoC responses still on their way at a core's DONE and at
    its next go, kernels' L1 writes inside the static CB region but outside every CB), with the enqueue and the kernels running at the first one (at a go: the enqueue before, whose kernels
    left them); warned once a run (warn) when any is non-zero. Nothing in the timing reads them."""
    res = {}

    def name(n):
        e = next((x for x in mc.cap.seq if x["n"] == n), None)
        pid = e["ranges"][0]["pid"] if e else None
        prog = next((p for p in mc.cap.bundle.programs if p.id == pid), None) if pid is not None else None
        return f"enqueue {n} ({'+'.join(prog.kernel_names) if prog else '?'})"

    def where_of(cid, which, t):
        ends = out.get(cid, [])
        for k, (n, go, end) in enumerate(ends):
            if go <= t <= end:
                return name(ends[k - 1][0]) if which == 4 and k else name(n)
            if which == 4 and k + 1 < len(ends) and end < t < ends[k + 1][1]:  # (between: the go's own time)
                return name(n)
        return ""

    # ORRERY_DIAG_LOG (Chip::log_diag): every event of the kinds 2.., grouped by chip, program, core and pc
    logged = {}
    log_path = os.environ.get("ORRERY_DIAG_LOG")
    if log_path and os.path.exists(log_path):
        ids = {mc.runs[i].diag_id(): c.id for i, c in enumerate(mc.cap.spec.chips)} if hasattr(mc.runs[0], "diag_id") else {}
        for line in open(log_path):
            f = line.split()
            if len(f) != 8 or int(f[0]) not in ids:
                continue
            cid, which, tile, hart, pc, t = ids[int(f[0])], int(f[1]), int(f[2]), int(f[3]), int(f[4], 16), int(f[7])
            k = (which, cid, where_of(cid, which, t), hart, pc)
            logged[k] = logged.get(k, 0) + 1

    for i, c in enumerate(mc.cap.spec.chips):
        for which, key in DIAGS:
            d = mc.runs[i].diag(which)
            if not d.get("count"):
                continue
            by = sorted(((w, HARTS[h] if h < 5 else ("landing" if h == 0xFF else h), pc, n)
                         for (wh, cid, w, h, pc), n in logged.items() if wh == which and cid == c.id),
                        key=lambda r: -r[3])
            res.setdefault(key, {})[c.id] = dict(d, where=where_of(c.id, which, d["t"]), by_program=by)
    def by_lines(key, top=8):
        rows = [r for v in res.get(key, {}).values() for r in v.get("by_program", [])]
        if not rows:
            return ""
        return "; by program (ORRERY_DIAG_LOG, all chips): " + ", ".join(
            f"{w or '?'} {h} pc 0x{pc:x} x{n}" for w, h, pc, n in sorted(rows, key=lambda r: -r[3])[:top])

    if warn and set(res) - NOT_ALARMS:
        import warnings  # noqa: PLC0415
        if "payload_loads" in res:
            pl = res["payload_loads"]
            cid, d = next(iter(pl.items()))
            warnings.warn(
                f"{sum(v['count'] for v in pl.values())} core loads on {len(pl)} chip(s) read L1 a NoC transfer or DMA "
                f"landed in without its data (keep_payload off): the kernels steer by what was there before, so the "
                f"control (positions, page tables, ids, routing ...) and the time may be off; run with the payload kept "
                f"(orrery_step.py --keep-payload). The first: chip {cid} tile {d['tile']} {HARTS[d['hart']] if d['hart'] < 5 else d['hart']} "
                f"pc 0x{d['pc']:x} addr 0x{d['addr']:x} at {d['t']} in {d['where'] or '?'}", stacklevel=3)
        if "dram_beyond" in res:
            db = res["dram_beyond"]
            cid, d = next(iter(db.items()))
            warnings.warn(
                f"{sum(v['count'] for v in db.values())} DRAM accesses on {len(db)} chip(s) past the allocatable bank "
                f"size (nothing allocated there: a garbage address, e.g. a page id read past its table; the device "
                f"reads what the memory holds). The first: chip {cid} channel {d['chan']} addr 0x{d['addr']:x} at "
                f"{d['t']} in {d['where'] or '?'}", stacklevel=3)
        if "noc_zero" in res:
            nz = res["noc_zero"]
            cid, d = next(iter(nz.items()))
            kind = ("read", "write", "multicast")[d["chan"] & 0xFF] if (d["chan"] & 0xFF) < 3 else str(d["chan"] & 0xFF)
            warnings.warn(
                f"{sum(v['count'] for v in nz.values())} NoC transfers of 0 bytes on {len(nz)} chip(s) (they run as "
                f"header-only packets and the barriers count them, but no data moves: a size taken from the wrong "
                f"place, e.g. the page size of a CB the core does not have). The first: chip {cid} tile {d['tile']} "
                f"{HARTS[d['hart']] if d['hart'] < 5 else d['hart']} pc 0x{d['pc']:x}, a {kind} on NoC "
                f"{(d['chan'] >> 8) & 0xFF}, far end 0x{(d['chan'] >> 16) & 0xFFF:x} 0x{d['addr']:x}, at {d['t']} in "
                f"{d['where'] or '?'}{by_lines('noc_zero')}", stacklevel=3)
        for key, when in (("resp_at_done", "its DONE (its kernels returned)"),
                          ("resp_at_go", "its next go (the next kernels' firmware reads the NIU's counters: their "
                                         "barriers count one off, passing early or never)")):
            if key not in res:
                continue
            rr = res[key]
            cid, d = next(iter(rr.items()))
            warnings.warn(
                f"{sum(v['count'] for v in rr.values())} times on {len(rr)} chip(s) a core reached {when} with NoC "
                f"responses of its transactions on their way (non-posted atomics, reads and non-posted writes; "
                f"tt-metal asks a kernel to wait for its atomics' responses before it ends). The first: chip {cid} "
                f"tile {d['tile']} at {d['t']}, atomics {d['chan'] >> 20}, reads / writes {(d['chan'] >> 8) & 0xFFF} "
                f"on NoC mask {d['chan'] & 3}; the last such issue {HARTS[d['hart']] if d['hart'] < 5 else d['hart']} "
                f"pc 0x{d['pc']:x} to 0x{d['addr']:x}, in {d['where'] or '?'}{by_lines(key)}", stacklevel=3)
        if "cb_stray" in res:
            cs = res["cb_stray"]
            cid, d = next(iter(cs.items()))
            who = (f"{HARTS[d['hart']]} pc 0x{d['pc']:x}'s store" if d["hart"] < 5 else "a NoC / DMA landing")
            warnings.warn(
                f"{sum(v['count'] for v in cs.values())} L1 writes on {len(cs)} chip(s) by a running program into its "
                f"static CB region but outside every CB (a gap, or running past a CB's end: a page count, size or "
                f"offset off). The first: chip {cid} tile {d['tile']}, "
                f"{'past a CB end' if (d['chan'] & 0xFF) == 2 else 'in no CB'}, {d['chan'] >> 8} bytes at "
                f"0x{d['addr']:x}, {who}, at {d['t']} in {d['where'] or '?'}{by_lines('cb_stray')}", stacklevel=3)
        if "mc_cross" in res:
            mc = res["mc_cross"]
            cid, d = next(iter(mc.items()))
            r = d["addr"] >> 32
            warnings.warn(
                f"{sum(v['count'] for v in mc.values())} times on {len(mc)} chip(s) two senders' linked multicast "
                f"chains on one NoC were in flight together with their routers meeting (the way to the rectangle's "
                f"start corner, or the rectangle; a layout of this kind hung on the device). "
                f"The first: chip {cid} tile {d['tile']} with tile {d['chan'] & 0xFFFF} on NoC {d['chan'] >> 16}, "
                f"{d['addr'] & 0xFFFFFFFF} routers shared, its rectangle ({r & 0xFF}, {(r >> 8) & 0xFF}) .. "
                f"({(r >> 16) & 0xFF}, {r >> 24}), at {d['t']} in {d['where'] or '?'}{by_lines('mc_cross')}",
                stacklevel=3)
        if "mc_dram" in res:
            md = res["mc_dram"]
            cid, d = next(iter(md.items()))
            side = (f"a DRAM read issued by tile {d['tile']} while tile {d['chan'] & 0xFFFF}'s multicast was being sent"
                    if d["chan"] >> 24 else f"tile {d['tile']}'s multicast issued with {d['chan'] & 0xFFFF} tiles' DRAM "
                    f"reads on their way")
            warnings.warn(
                f"{sum(v['count'] for v in md.values())} times on {len(md)} chip(s) a Tensix multicast was being sent "
                f"on a NoC while Tensix DRAM reads of many cores went on the same NoC (the chip's spec: "
                f"noc_mc_dram_read_jam_readers; on Blackhole such ops hung every few thousand steps). The "
                f"first: chip {cid}, {side} on NoC "
                f"{(d['chan'] >> 16) & 0xFF}, at {d['t']} in {d['where'] or '?'}{by_lines('mc_dram')}", stacklevel=3)
        if "psem_drift" in res:
            ps = res["psem_drift"]
            cid, d = next(iter(ps.items()))
            warnings.warn(
                f"{sum(v['count'] for v in ps.values())} L1 words on {len(ps)} chip(s) above a core's static CB region "
                f"(a global semaphore's place) that NoC atomics raise grew at the core's DONEs over three programs in a "
                f"row (a count not set back between calls: its waits then pass on the earlier calls' increments, or it "
                f"overflows; or one that grew past the largest value it was set back from. A growth within that value, "
                f"the next call's increments in early, is psem_bounded, not warned). The first: chip {cid} tile {d['tile']} L1 0x{d['addr']:x}, {d['chan']} at the DONE at "
                f"{d['t']} in {d['where'] or '?'}{by_lines('psem_drift')}", stacklevel=3)
        if "l1_fwreg" in res:
            fr = res["l1_fwreg"]
            cid, d = next(iter(fr.items()))
            side = "a read landing in its own L1" if (d["chan"] & 0xFF) == 1 else "a write into a Tensix core's L1"
            warnings.warn(
                f"{sum(v['count'] for v in fr.values())} NoC transfers on {len(fr)} chip(s) touched a Tensix core's L1 "
                f"below the firmware's region end (ChipSpec l1_read_only_end, tt-metal's MEM_MAP_READ_ONLY_END: the "
                f"watcher stops these, 'Local L1 overwrites mailboxes'; an address taken from the wrong place). The "
                f"first: chip {cid} tile {d['tile']} {HARTS[d['hart']] if d['hart'] < 5 else d['hart']} pc 0x{d['pc']:x}, "
                f"{side} at L1 0x{d['addr'] & 0xFFFFFFFF:x}, {(d['chan'] >> 12) & 0xFFFFF} bytes on NoC {(d['chan'] >> 8) & 0xF}, "
                f"at {d['t']} in {d['where'] or '?'}{by_lines('l1_fwreg')}", stacklevel=3)
    return res


def diag_summary(res: dict) -> dict:
    """run_diag's result in a form for a JSON record (orrery_step.py --out "diag"):
    {key: {count (all chips), chips, first: the first chip's event (tile, RISC, pc, chan, addr, t, where),
    by_program: ORRERY_DIAG_LOG's rows [where, RISC, pc, n] over the chips (the 8 largest), when logged}}. The diagnostics
    are the device's watcher's and hang's kinds (a 0-byte NoC transfer is what the watcher stops on); nothing in the
    timing reads them."""
    out = {}
    for key, per_chip in (res or {}).items():
        if not per_chip:
            continue
        cid, d = next(iter(per_chip.items()))
        first = {k: d.get(k) for k in ("tile", "pc", "chan", "addr", "t", "where")}
        first["chip"] = cid
        h = d.get("hart")
        first["risc"] = HARTS[h] if isinstance(h, int) and h < 5 else ("landing" if h == 0xFF else h)
        rows = sorted((list(r) for v in per_chip.values() for r in v.get("by_program", [])), key=lambda r: -r[3])[:8]
        out[key] = {"count": sum(v.get("count", 0) for v in per_chip.values()), "chips": len(per_chip),
                    "first": first, "by_program": rows}
    return out


def snap_changed_records(records: list, dev: int, last: dict, kinds: str = "") -> list:
    """run_sequence's snap_changed: of a chip's snapshot records (kind, x, y, address, bytes) at an enqueue, those whose
    bytes differ from the chip's last record at the same place (`last`: (dev, kind, x, y, address) -> bytes, updated).
    kinds: only records of these kinds ('D' DRAM, 'L' L1) are filtered so, the others always kept; '': every kind."""
    kept = []
    for rec in records:
        if kinds and rec[0] not in kinds:
            kept.append(rec)
            continue
        k = (dev, rec[0], rec[1], rec[2], rec[3])
        if last.get(k) != rec[4]:
            kept.append(rec)
            last[k] = rec[4]
    return kept


def _p_bytes(p) -> int:
    """a made launch's bytes (run_sequence's prep: its blob and its preload blob)"""
    if p is None:
        return 0
    pre = p[8]
    return len(p[5]) + (len(pre[0]) if pre is not None else 0)


def run_sequence(mc: MultiChip, entries: list[dict], gap=lambda n, chip: 700, until: int = 2_000_000_000,
                 snapshots: bool = True, low: int = 4, batch: int = 16, progress=None,
                 skip_unsupported: bool = False, skip_pids: set | None = None, ring_wait=None, extra=None,
                 dedup_every: int | None = None, images: "collections.OrderedDict | None" = None,
                 ring_bin=None, host_gap=None, snap_changed: bool = False, snap_state: dict | None = None,
                 stall_cycles: int = 0, snap_changed_kinds: str = "") -> dict:
    """Every enqueue in `entries` on every chip of its ranges, each chip's programs one after another: a program's
    go `gap(n, chip)` cycles after the chip's previous program's last DONE (the dispatcher), with the enqueue's
    snapshots written just before its go. Chips run on their own; collectives meet over the links. The
    programs are queued `batch` at a time per chip, more whenever a chip has fewer than `low` left (the engine stops
    for that after a chip's run, the chips then at their own times: System::run_async): the same result as queuing
    all at the start, without holding every launch's image. Returns per chip the (n, go, end) of each program.
    skip_unsupported: leave out (on every chip) a program the capture cannot run (launch.Unsupported), listed in
    "_skipped"; skip_pids: programs to leave out (a part of a system: the collectives with a chip left out).
    ring_wait(n, chip) -> (ago, w cycles) or None: the program's go no earlier than w after the DONE of the program
    `ago` launches before it (the kernel config ring's stall, orrery.dispatch_ring; orrery_dispatch_wait).
    ring_bin(n, chip) -> cycles (0: none): the dispatcher's write of the program's config takes that much more (its
    binaries sent: dispatch_w_bin, orrery.ring.waits' bins; orrery_dispatch_pre_extra; with the preload only).
    host_gap(n, chip) -> cycles (0: none): the host enqueued the program only that long after the chip's previous
    program's last DONE (an eager op behind a host sync or read: orrery_step --host-gap; orrery_dispatch_host_gap): its
    config is not written ahead, the dispatcher writes it from then and its go follows.
    snap_changed: a buffer's snapshot record written again at a later enqueue only when its bytes changed since the
    chip's last record of it (a no-device capture's snapshots are the host's writes as the mock kept them: a buffer a
    device program makes in the run, e.g. a step's positions unpacked from the host's packed row, would be wiped by
    the mock's older copy at every enqueue that points at it; with this the run keeps what its own programs wrote,
    and a buffer the host writes anew is still written). Off: every record at every enqueue.
    snap_state (with snap_changed): the bytes last written per place, kept by the caller across calls on one system (the
    approximate mode's runs, each a call: a run's first enqueue then writes only what changed since that system's last
    write, as in one exact run of the step); None: a new record per call.
    stall_cycles: stop when no program on any chip has finished for this many cycles while some are left (out["_stalled"],
    the stuck programs in out["_stuck"]): a program that waits for a word only another chip's program writes, run on
    a part of the system without it, spins (its RISCs poll, so the engine never runs dry: no deadlock is seen) until
    `until`. The engine is then called in windows of this many cycles. 0: off (one call to `until`).
    snap_changed_kinds (with snap_changed): only records of these kinds ('D' DRAM, 'L' L1) written again only when
    changed, the others at every enqueue; '': every kind (as orrery_step --snap-changed).
    extra(entry, chip) -> [(kind, x, y, address, bytes)]: more records written with the enqueue's snapshots, in
    their form ('D': x the DRAM bank, the bank's address; 'L': the core's logical x, y), e.g. data the capture could
    not keep (orrery.fill); 'A': as 'L' for any core, the program's or not, written at the go with the DRAM
    writes ('L' records of a core outside the program are dropped when the cores go at their own offsets)."""
    from .system import _sigs  # noqa: PLC0415
    from .carrier import _ok  # noqa: PLC0415
    import collections  # noqa: PLC0415
    import ctypes as C  # noqa: PLC0415
    L = _sigs()
    cap = mc.cap
    idx = {c.id: i for i, c in enumerate(cap.spec.chips)}
    banks = {}
    # The launch images by logical core of a range's program with this enqueue's runtime args: made once per content
    # (the program's signature and its runtime args' bytes), shared by every enqueue and chip with that content.
    if images is None:
        images = collections.OrderedDict()

    # dispatch_preload (Timing): the launch messages, kernel config and payload ranges go ahead of the go with the
    # preload flag set (the dispatcher writes them per core once it is free, capi.cpp Run::schedule_next_pre); the
    # launch blob then holds the snapshots and the go only
    preload = bool(mc.timing.get("dispatch_preload", 0))
    gs = int(mc.timing.get("dispatch_go_spread", 0))
    if preload and gs:  # (each core's go at its own offset: 1: engine/data/bh/go_offsets_wallclock.json;
        # 2: go_offsets.json, the same less each core's clock offset; 3: computed from the go multicast's route
        # on each chip, goroute.py)
        if gs != 3:
            gname = "go_offsets.json" if gs == 2 else "go_offsets_wallclock.json"
            goff = {(x, y): o for x, y, o in json.loads(
                (Path(__file__).resolve().parents[1] / "engine" / "data" / "bh" / gname).read_text())["offsets"]}
        for i, run in enumerate(mc.runs):
            if gs == 3:
                from .goroute import chip_offsets  # noqa: PLC0415
                goff = chip_offsets(mc.v2p[i], mc.workers_phys[i], mc.timing)
            pairs = [(t, goff[c]) for c, t in mc.workers[i].items() if c in goff]
            ts = (C.c_uint32 * len(pairs))(*[t for t, _ in pairs])
            os_ = (C.c_uint32 * len(pairs))(*[o for _, o in pairs])
            _ok(L.orrery_dispatch_go_offsets(run.h, ts, os_, len(pairs)))

    def launch_msgs(prog, base, pre=False):
        out = []
        for g in prog.groups():
            lm = LaunchMsg(bytearray(g["launch"].raw))
            lm.set_kernel_config_base(0, base)
            lm.set_mode(DISPATCH_MODE_HOST)
            lm.set_preload(0x80 if pre else 0)  # (DISPATCH_ENABLE_FLAG_PRELOAD)
            out.append(bytes(lm.raw))
        return out

    # dispatch_ring_base (Timing, with dispatch_preload): each chip's programs' kernel config in a ring over the
    # KERNEL_CONFIG region (wrapping to its start when a program does not fit before its end), as the device's trace
    # places them; 0: every program at the region's base, as the capture has them
    # 2: each next program at the other end of the region (bottom, top, bottom, ..): the current and the next program
    # (the dispatcher's two in flight) never clash unless the two do not fit side by side; with orrery_step --ring-log
    # the device's trace allocator's stalls (its beam plan places the configs so that a write clashes only where it
    # logged a stall) come from the log, not from where orrery put the configs
    ring_base = preload and bool(mc.timing.get("dispatch_ring_base", 0))
    w_rects = bool(mc.timing.get("dispatch_w_rects", 0))
    w_rta = bool(mc.timing.get("dispatch_w_rta", 0))  # (dispatch_w_rta: each program's cores with own runtime args)
    rta_memo: dict[int, int] = {}
    # (dispatch_w_cb: each program's CB config write, cycles, added to the dispatcher's write as pre_extra)
    from .ring import CB_KEYS  # noqa: PLC0415

    cb_tm = {k: mc.timing[k] for k in CB_KEYS if k in mc.timing}
    w_cb = bool(int(cb_tm.get("dispatch_w_cb", 0)))
    cb_memo: dict[int, int] = {}

    def cb_of(prog) -> int:
        if prog.id not in cb_memo:
            from .ring import cb_write_cycles  # noqa: PLC0415

            cb_memo[prog.id] = cb_write_cycles(prog, cb_tm)
        return cb_memo[prog.id]

    def rta_of(prog) -> int:
        if prog.id not in rta_memo:
            from .ring import rta_cores  # noqa: PLC0415

            rta_memo[prog.id] = rta_cores(prog)
        return rta_memo[prog.id]
    ring_mode = int(mc.timing.get("dispatch_ring_base", 0)) if ring_base else 0
    ring_ptr = {}
    ring_top = {}

    def config_base(i, own):
        if not ring_base:
            return own.kernel_config_base
        lo, size = own.hal("KERNEL_CONFIG")
        pc = own.d["program_config"]
        need = (pc["kernel_text_offset"] + pc["kernel_text_size"] + 15) & ~15
        if ring_mode == 2:
            top = ring_top.get(i, False)
            ring_top[i] = not top
            return max(lo, (lo + size - need) & ~15) if top else lo
        b = ring_ptr.get(i, lo)
        if b + need > lo + size:
            b = lo
        ring_ptr[i] = b + need
        return b

    def image(entry, rg, base=None):
        """(content key, go, the blob's template: template()). The launch message is filled per program (its kernel
        ids). base: its kernel config's (None: the program's)."""
        n, pid = entry["n"], rg["pid"]
        own = cap.program(pid)
        line = cap.rta_lines(n).get(pid)
        key = (_program_sig(own), line[0] if line else None) + ((base,) if base is not None else ())
        hit = images.get(key)
        if hit is None:
            prog = _seq_program(cap, entry, rg, json.loads(line[1]) if line else None)
            base = prog.kernel_config_base if base is None else base
            go = prog.hal("GO_MSG")[0]
            launch = prog.hal("LAUNCH")[0]
            lms = launch_msgs(prog, base)
            per_core, group_of = [], []
            bins = {id(v) for v in prog.bins.values()}
            for gi, g in enumerate(prog.groups()):
                for c in g["core_list"]:
                    cbs = [(cb["address"], cb["address"] + cb["size"]) for cb in prog.cbs(c)]
                    cbs += psem_arg_ranges(prog, g, tuple(c), cbs)  # (markers: the diagnostics' semaphore owners)
                    # (a kernel binary goes by the engine's shared image: one copy for every core, chip and launch)
                    w = [(a, _image_id(b) if id(b) in bins else bytes(b)) for a, b in kernel_config_image(prog, g, c, base)]
                    w.append((launch, lms[gi]))
                    per_core.append((tuple(c), cbs, w))
                    group_of.append(gi)
            # (only the blob's template is kept: the per-core pieces and the program with this enqueue's args go)
            hit = (key, go, template(key, per_core, group_of))
            images[key] = hit
            while len(images) > 256:
                images.popitem(last=False)
        else:
            images.move_to_end(key)
        return hit

    snaps = {}
    # A semaphore's word (an L1 record of at most 16 bytes: a global semaphore, one per core) is the state of the
    # handshakes themselves, which orrery runs: written once, its first value in the sequence, before the first go (on
    # the device every chip was idle when the snapshot was read). Written again at a later launch it would wipe the
    # increments other chips, already in that op, had sent (an all-gather's ready counts).
    sem_first = {}
    # (and a buffer an enqueue's snapshot holds as zeros although an earlier enqueue had pointed at it: on a capture
    # without launches, TT_METAL_PROGRAM_DUMP_NOLAUNCH, a device op's output never computed; launch.snapshot_steps's warning)
    seen, empty = set(), {}
    if snapshots:
        for entry in entries:
            sp = snapshot_file(cap.root / "dump", entry["n"])
            if sp is None:
                continue
            here = []
            for kind, dv, x, y, addr, data in read_snapshot(sp):
                if kind == "L" and len(data) <= 16:
                    sem_first.setdefault((dv, x, y, addr), data)
                    continue
                k = (kind, dv, x, y, addr)
                if k in seen and not any(data):
                    e = empty.setdefault((kind, dv, addr), [entry["n"], 0])
                    e[1] += len(data)
                here.append(k)
            seen.update(here)
    mc.snapshot_empty = [f"enqueue {n}: chip {dv}'s input at {'DRAM' if kind == 'D' else 'L1'} 0x{addr:x} ({nb} bytes) "
                         f"is all zeros in its snapshot after an earlier enqueue pointed at it (a device op's output "
                         f"never computed if the capture had no launches)" for (kind, dv, addr), (n, nb) in empty.items()]
    if mc.snapshot_empty and (mc.cap.system or {}).get("target") == "simulator":  # (only ttsim captures skip launches)
        import warnings  # noqa: PLC0415
        warnings.warn(f"{len(mc.snapshot_empty)} snapshot buffers all zeros after an earlier enqueue pointed at them "
                      f"(the first: {mc.snapshot_empty[0]}); on a capture without launches the run reads zeros there",
                      stacklevel=2)
    for (dv, x, y, addr), data in sem_first.items():
        i = idx.get(dv)
        t = mc.workers[i].get((x, y)) if i is not None else None
        if t is not None:
            mc.runs[i].l1_write(t, addr, data)

    snap_keep = int(os.environ.get("ORRERY_SNAP_MEMO", "16"))
    # (and at most ORRERY_SNAP_MEMO_MB (1,024) MB of their bytes, the current enqueue's always kept: a no-device capture's
    # enqueue can hold ~230 MB of snapshot writes (a 22 GB capture of a 512-row argmax op test), and 16 of them with
    # the run's own memory went past a 12 GiB memory limit (std::bad_alloc); a miss reads the file again, so the values
    # are the same whatever the limit)
    snap_cap = int(os.environ.get("ORRERY_SNAP_MEMO_MB", "1024")) << 20
    snap_bytes = {}  # n -> the bytes of its kept records
    snap_reads, snap_seen = [0, 0, 0], set()  # (snapshot files read whole, of them again, one chip's part read; _wall)
    # n -> {chip: [(kind, x, y, address, offset, length)]}: where each chip's records are in the file. A chip takes its
    # records once and they leave the memo then; a chip asking after its enqueue left the memo reads its own records
    # alone from these places (rather than the whole file again: op-test captures of 10 MB buffers read 403 of their
    # 417 snapshot files again so, 32-35 s of a 126-150 s run; the values are the same either way)
    snap_idx = {}
    snap_last = {} if snap_state is None else snap_state  # (snap_changed) (dev, kind, x, y, addr) -> the bytes last written
    # (snap_changed) (n, dev) -> the records kept for blob_check's second packing of the launch, dropped then (kept to the
    # run's end, every chip's records of every enqueue ran a 22 GB no-device capture, ~7 MB of changed snapshot records
    # a chip and enqueue, out of a 12 GiB memory limit at RSS 9.2 GB)
    snap_done = {}

    def snap_of(entry, dev):
        """The enqueue's snapshot writes for the chip (the last ORRERY_SNAP_MEMO (16) enqueues' kept, the least recently
        asked for let go first: the chips are queued a few enqueues apart, and 64 kept about 110 MB on a captured 32-chip
        decode step; a miss reads the file again)."""
        n = entry["n"]
        if n in snaps and dev in snaps[n]:
            snaps[n] = snaps.pop(n)
            out = snaps[n].pop(dev)  # (the chip takes its records once: they leave the memo)
            snap_bytes[n] -= sum(len(r[4]) for r in out)
        elif n in snap_idx:  # (the file read before: this chip's records alone, from their places)
            places = snap_idx[n].get(dev, [])
            out = []
            if places:
                ts = time.perf_counter()
                snap_reads[2] += 1
                with open(snapshot_file(cap.root / "dump", n), "rb") as f:
                    for kind, x, y, addr, off, ln in places:
                        f.seek(off)
                        out.append((kind, x, y, addr, f.read(ln)))
                py_t["snap_read"] += time.perf_counter() - ts
        else:
            d, places_n = {}, {}
            sp = snapshot_file(cap.root / "dump", n) if snapshots else None
            if sp is not None:
                ts = time.perf_counter()
                snap_reads[0] += 1
                snap_reads[1] += n in snap_seen  # (a file read whole again: none since the places are kept)
                snap_seen.add(n)
                recs_n, offs_n = read_snapshot_places(sp)
                for (kind, dv, x, y, addr, data), off in zip(recs_n, offs_n):
                    if kind == "L" and len(data) <= 16:
                        continue  # (above)
                    d.setdefault(dv, []).append((kind, x, y, addr, data))
                    places_n.setdefault(dv, []).append((kind, x, y, addr, off, len(data)))
                py_t["snap_read"] += time.perf_counter() - ts
            snap_idx[n] = places_n
            out = d.pop(dev, [])
            snaps[n] = d
            snap_bytes[n] = sum(len(r[4]) for recs in d.values() for r in recs)
            while len(snaps) > snap_keep or (len(snaps) > 1 and sum(snap_bytes.values()) > snap_cap):
                snap_bytes.pop(old := next(iter(snaps)), None)
                snaps.pop(old)
        if n in snaps and not snaps[n]:  # (every chip has taken its records)
            snaps.pop(n)
            snap_bytes.pop(n, None)
        if snap_changed:
            if (n, dev) in snap_done:  # (blob_check's second packing of the same launch: the same records, once)
                out = snap_done.pop((n, dev))
            else:
                out = snap_changed_records(out, dev, snap_last, snap_changed_kinds)
                if blob_check:
                    snap_done[(n, dev)] = out
        return out + extra(entry, dev) if extra is not None else out

    skipped = {}
    # per chip: (n, pid, logical cores, tiles, go) of the programs queued and not yet done (for "_stuck"), and how
    # many were taken off the front
    added = collections.defaultdict(collections.deque)
    # (the system's record of programs done holds every program it ran, an earlier call's too (the approximate mode's
    # runs on one system, its prelude): the count starts there, so that the stall test and "_stuck" name this call's
    # program; from 0, a second call's stuck program would come out as the one that many places later, and a stall
    # with as many programs left as done before it would go unseen)
    added_base = collections.Counter({i: L.orrery_dispatch_done_count(r.h) for i, r in enumerate(mc.runs)})

    # The blob of a launch on a chip (host.cpp) is the range's template with the chip's tiles in it, then the chip's
    # snapshot writes, then the go writes: the template (the payload ranges and the kernel config writes by logical
    # core) is packed once per (n, pid) with each tile field's place noted, and filled per chip with numpy (the same
    # bytes as packing it for each chip: ORRERY_BLOB_CHECK=1 packs both and compares).
    import numpy as np  # noqa: PLC0415
    blob_check = os.environ.get("ORRERY_BLOB_CHECK") == "1"
    tmpls = collections.OrderedDict()
    py_t = collections.Counter()  # the queuing's parts (s): the launch images, the blobs, the engine's add
    tile_maps = {}  # (chip, content key) -> the template's cores' tiles on that chip

    def template(key, per_core, group_of):
        """The blob's ranges and core writes, the tiles left 0 (filled per chip) and the launch messages left as their
        content key's program's (filled per program): (bytes, the tile fields' byte indices, each field's core, its
        flag bits, the launch messages' byte indices (core-major), each core's group, the logical cores)."""
        n_ranges = sum(1 + len(cbs) for _, cbs, _ in per_core)
        b = bytearray(struct.pack("<I", n_ranges))
        offs, ks, flags, lm_offs = [], [], [], []
        for k, (c, cbs, w) in enumerate(per_core):
            offs.append(len(b)); ks.append(k); flags.append(0)
            b += struct.pack("<III", 0, 0, 0)
            for lo, hi in cbs:
                offs.append(len(b)); ks.append(k); flags.append(0)
                b += struct.pack("<III", 0, lo, hi)
        lm_len = len(per_core[0][2][-1][1]) if per_core else 0
        for k, (c, cbs, w) in enumerate(per_core):
            for j, (a, d) in enumerate(w):
                offs.append(len(b)); ks.append(k)
                if isinstance(d, int):
                    flags.append(0x40000000)
                    b += struct.pack("<III", 0, a, d)
                else:
                    flags.append(0)
                    b += struct.pack("<III", 0, a, len(d))
                    if j == len(w) - 1:  # (the launch message)
                        assert len(d) == lm_len
                        lm_offs.append(len(b))
                    b += d
        o = np.asarray(offs, dtype=np.int64)
        lo = np.asarray(lm_offs, dtype=np.int64)
        t = (np.frombuffer(bytes(b), dtype=np.uint8), (o[:, None] + np.arange(4)).ravel(), np.asarray(ks, dtype=np.int64),
             np.asarray(flags, dtype=np.uint32), (lo[:, None] + np.arange(lm_len)).ravel(),
             np.asarray(group_of, dtype=np.int64), [tuple(c) for c, _, _ in per_core])
        return t

    def image_plain(entry, rg, base=None):
        """The range's launch images made from its own program and runtime args (ORRERY_BLOB_CHECK: without the
        content sharing)."""
        prog = _seq_program(cap, entry, rg)
        base = prog.kernel_config_base if base is None else base
        launch = prog.hal("LAUNCH")[0]
        out = []
        bins = {id(v) for v in prog.bins.values()}
        for g, lm in zip(prog.groups(), launch_msgs(prog, base)):
            for c in g["core_list"]:
                cbs = [(cb["address"], cb["address"] + cb["size"]) for cb in prog.cbs(c)]
                cbs += psem_arg_ranges(prog, g, tuple(c), cbs)
                w = [(a, _image_id(b) if id(b) in bins else bytes(b)) for a, b in kernel_config_image(prog, g, c, base)]
                w.append((launch, lm))
                out.append((tuple(c), cbs, w))
        return out

    def prep(i, entry, rg):
        """A launch's blobs for chip i (None: left out): pure Python on the capture, the chip's ring of kernel
        configs (config_base, per chip in its order) and the shared images (orrery_image_add, under its lock), so it can
        run while the engine runs (put: the engine's calls, in the chip's order)."""
        dev = cap.spec.chips[i].id
        r = mc.runs[i]
        if skip_pids and rg["pid"] in skip_pids:
            skipped[(entry["n"], rg["pid"])] = "left out (skip_pids)"
            return None
        ta = time.perf_counter()
        own = cap.program(rg["pid"])
        base = config_base(i, own) if ring_base else None
        try:
            key, go, tmpl = image(entry, rg, base)
        except Unsupported as e:
            if not skip_unsupported:
                raise
            skipped[(entry["n"], rg["pid"])] = str(e)
            return None
        finally:
            py_t["image"] += time.perf_counter() - ta
        if i not in banks:
            banks[i] = _dram_banks(cap.l1_init[dev], cap.program(rg["pid"]), r)
        ta = time.perf_counter()
        arr8, idx4, ks, flags, lm_idx, lm_group, logical = tmpl
        tiles = tile_maps.get((i, key))
        if tiles is None:
            tm = mc.workers[i]
            tiles = np.fromiter((tm[c] for c in logical), dtype=np.uint32, count=len(logical))
            tile_maps[(i, key)] = tiles
        body = arr8.copy()
        body[idx4] = (tiles[ks] | flags).view(np.uint8)
        lkey = ("_orrery_lms_pre" if preload else "_orrery_lms") + (f"_{base}" if base is not None else "")
        lms = own.__dict__.get(lkey)
        if lms is None:
            lms = np.frombuffer(b"".join(launch_msgs(own, own.kernel_config_base if base is None else base, preload)),
                                dtype=np.uint8).reshape(len(own.d["kernel_groups"]), -1)
            own.__dict__[lkey] = lms
        if len(lm_idx):
            body[lm_idx] = lms[lm_group].ravel()
        extra = []
        for kind, x, y, addr, data in snap_of(entry, dev):
            if kind == "D":
                ch, off = banks[i][x]
                extra.append(struct.pack("<III", 0x80000000 | ch, addr + off, len(data)) + data)
            else:
                t = mc.workers[i].get((x, y))
                if t is not None:  # ('A': any core's L1 at the go, with the DRAM writes: engine/src/sim.h kHostAnyTile)
                    extra.append(struct.pack("<III", t | (ANY_TILE if kind == "A" else 0), addr, len(data)) + data)
        gos = np.empty((len(logical), 4), dtype=np.uint32)
        gos[:, 0] = tiles
        gos[:, 1] = go
        gos[:, 2] = 4
        gos[:, 3] = int.from_bytes(bytes([0, 0, 0, RUN_MSG_GO]), "little")
        if preload:
            pre_blob = body.tobytes()
            blob = struct.pack("<I", 0) + b"".join(extra) + gos.tobytes()
        else:
            blob = body.tobytes() + b"".join(extra) + gos.tobytes()
        cores = [int(t) for t in tiles]
        if blob_check:
            ranges, writes = [], []
            per_core_own = image_plain(entry, rg, base)
            for c, cbs, w in per_core_own:
                t = mc.workers[i][c]
                ranges.append((t, 0, 0))
                ranges += [(t, lo, hi) for lo, hi in cbs]
                writes += [(t, a, b) for a, b in w]
            for kind, x, y, addr, data in snap_of(entry, dev):
                if kind == "D":
                    ch, off = banks[i][x]
                    writes.append((0x80000000 | ch, addr + off, data))
                else:
                    t = mc.workers[i].get((x, y))
                    if t is not None:
                        writes.append((t | (ANY_TILE if kind == "A" else 0), addr, data))
            writes += [(t, go, bytes([0, 0, 0, RUN_MSG_GO])) for t in cores]
            if not preload:
                assert _blob(ranges, writes) == blob, f"launch blob differs: enqueue {entry['n']} pid {rg['pid']} chip {dev}"
        rw = ring_wait(entry["n"], dev) if ring_wait is not None else None
        # (dispatch_w_rects: the dispatcher's writes priced by the kernel groups' core rectangles, a multicast each,
        # in place of the groups: a group over several rectangles takes one multicast of its binaries, launch message
        # and config a rectangle; e.g. a 1D matmul's 3 groups over 5 rectangles)
        ngr = (sum(g["cores"].count("[") for g in own.d["kernel_groups"]) if w_rects
               else len(own.d["kernel_groups"]))
        pre = (pre_blob, own.hal("LAUNCH")[0], ngr,
               (int(ring_bin(entry["n"], dev)) if ring_bin is not None else 0) + (cb_of(own) if w_cb else 0),
               rta_of(own) if w_rta else None) if preload else None
        py_t["blob"] += time.perf_counter() - ta
        hg = int(host_gap(entry["n"], dev)) if host_gap is not None else 0
        return (entry["n"], rg["pid"], logical, cores, go, blob, tiles, gap(entry["n"], dev), pre, rw, hg)

    def put(i, p):
        n, pid, logical, cores, go, blob, tiles, gp, pre, rw, hg = p
        r = mc.runs[i]
        added[i].append((n, pid, logical, cores, go))
        put_sizes[i].append(_p_bytes(p))
        tb = time.perf_counter()
        _ok(L.orrery_dispatch_add(r.h, blob, len(blob), tiles.ctypes.data_as(C.POINTER(C.c_uint32)), len(cores), go,
                                gp, n))
        if pre is not None:
            _ok(L.orrery_dispatch_pre(r.h, pre[0], len(pre[0]), pre[1], pre[2]))
            if pre[3]:
                _ok(L.orrery_dispatch_pre_extra(r.h, pre[3]))
            if pre[4] is not None:
                _ok(L.orrery_dispatch_pre_rta(r.h, pre[4]))
        if rw:
            _ok(L.orrery_dispatch_wait(r.h, int(rw[0]), int(rw[1])))
        if hg:
            _ok(L.orrery_dispatch_host_gap(r.h, hg))
        py_t["add_c"] += time.perf_counter() - tb

    pending = {i: collections.deque() for i in range(len(cap.spec.chips))}
    for entry in entries:
        for rg in entry["ranges"]:
            for dev in rg["devices"]:
                pending[idx[dev]].append((entry, rg))
    total = sum(map(len, pending.values()))
    # The launches' blobs made ahead (ORRERY_QUEUE_AHEAD per chip, default `batch`: a top-up from `low` finds them
    # ready; 0: each made when queued, in line): one Python thread makes them, each chip's in its order, while the
    # engine runs (ctypes lets go of the GIL for the engine's calls); the engine's calls (put) stay here, at the same
    # points, with the same blobs.
    ahead_n = int(os.environ.get("ORRERY_QUEUE_AHEAD", str(batch)))
    # The launches' bytes held at once (ORRERY_QUEUE_MB over all chips, default 1,024: a chip's share of it): the blobs
    # queued in the engine and those made ahead here stay below a chip's share, but never fewer than `low` + 1 queued
    # (the engine's next programs: the dispatcher's preload sees the same) and one made. A launch's blob carries its
    # enqueue's snapshots and fill records: a 512-row argmax op test with the device's CB values (7.7 MB of records a
    # chip and launch, the same 448 arrays over and over) held 32 chips x 32 launches of them, past a 12 GiB memory
    # limit (4,096 was not enough). Ordinary steps' blobs never reach it; where
    # it binds the engine stops more often for its programs, at the same points of its time: the values stay.
    qcap = int(float(os.environ.get("ORRERY_QUEUE_MB", "1024")) * (1 << 20)) // max(1, len(pending))
    put_sizes = {i: collections.deque(maxlen=max(batch, low) + 1) for i in pending}
    made_bytes = collections.Counter()

    def queued_bytes(i, q):
        return sum(itertools.islice(reversed(put_sizes[i]), q))
    made = {i: collections.deque() for i in pending}
    busy_n = collections.Counter()
    cv = threading.Condition()
    werr = []
    wstop = [False]
    for i in pending:  # (the chip's DRAM banks, from its boot image: here, before the thread, as the engine is idle)
        if pending[i]:
            e0, rg0 = pending[i][0]
            banks[i] = _dram_banks(cap.l1_init[cap.spec.chips[i].id], cap.program(rg0["pid"]), mc.runs[i])

    def maker():
        try:
            while True:
                with cv:
                    while not wstop[0]:
                        cand = [j for j in pending if pending[j] and len(made[j]) + busy_n[j] < ahead_n
                                and (not made[j] or made_bytes[j] < qcap)]
                        if cand:
                            break
                        cv.wait()
                    if wstop[0]:
                        return
                    i = min(cand, key=lambda j: len(made[j]))
                    entry, rg = pending[i].popleft()
                    busy_n[i] += 1
                p = prep(i, entry, rg)
                with cv:
                    made[i].append(p)
                    made_bytes[i] += _p_bytes(p)
                    busy_n[i] -= 1
                    cv.notify_all()
        except BaseException as e:  # noqa: BLE001  (raised again where the launches are taken)
            with cv:
                werr.append(e)
                cv.notify_all()

    def has_more(i):
        return bool(pending[i] or made[i] or busy_n[i])

    def top_up(i):
        r = mc.runs[i]
        if not ahead_n:
            while pending[i] and (q := L.orrery_dispatch_queued(r.h)) < batch and (q <= low or queued_bytes(i, q) < qcap):
                p = prep(i, *pending[i].popleft())
                if p is not None:  # (a skipped program adds nothing: the loop takes the next)
                    put(i, p)
            L.orrery_dispatch_more(r.h, 1 if pending[i] else 0)
            return
        while (q := L.orrery_dispatch_queued(r.h)) < batch and (q <= low or queued_bytes(i, q) < qcap):
            with cv:
                if not made[i] and (pending[i] or busy_n[i]) and not werr:
                    tw = time.perf_counter()
                    while not made[i] and (pending[i] or busy_n[i]) and not werr:
                        cv.wait()
                    py_t["wait"] += time.perf_counter() - tw
                if werr:
                    raise werr[0]
                if not made[i]:
                    break
                p = made[i].popleft()
                made_bytes[i] -= _p_bytes(p)
                cv.notify_all()
            if p is not None:
                put(i, p)
        with cv:
            more = has_more(i)
        L.orrery_dispatch_more(r.h, 1 if more else 0)

    # each program's kernel span (the device profiler's op time: the earliest *-KERNEL zone start to the latest end),
    # read by the dispatcher from the cores' profiler buffers at their DONE: out["_kspan"]
    from . import zones as _zones  # noqa: PLC0415
    k_ids = sorted(i for i, nm in _zones.elf_zone_ids(cap.root).items() if nm.endswith("-KERNEL"))
    if k_ids:
        arr = (C.c_uint16 * len(k_ids))(*k_ids)
        paddr = cap.bundle.programs[0].hal("PROFILER")[0]
        kdet = bool(os.environ.get("ORRERY_KDETAIL"))  # (also the per-RISC spans and the cores' start spread)
        for r in mc.runs:
            _ok(L.orrery_dispatch_kspan(r.h, paddr, _zones.CONTROL_WORDS, _zones.VECTOR_WORDS, arr, len(k_ids)))
            if kdet:
                _ok(L.orrery_dispatch_kspan_detail(r.h, 1))
            if os.environ.get("ORRERY_KCORES"):  # (each core's each RISC's KERNEL start / end a program: out["_kcore"])
                _ok(L.orrery_dispatch_kcores(r.h, 1))
    t_py0 = time.perf_counter()
    if dedup_every is None:  # (the launches between the pages' sharing: ORRERY_DEDUP_EVERY, unless set 64)
        dedup_every = int(os.environ.get("ORRERY_DEDUP_EVERY", "64"))
    # (each dedup looks at the pages made since the one before only, every ORRERY_DEDUP_FULL_EVERY-th (16) at all of
    # them: the pages written in place since they were seen are looked at again)
    full_every = int(os.environ.get("ORRERY_DEDUP_FULL_EVERY", "16"))
    n_dedup = 0
    if dedup_every:
        mc.dedup()
    next_dedup = dedup_every
    wthread = None
    switch0 = sys.getswitchinterval()
    if ahead_n:
        sys.setswitchinterval(0.0005)  # (this thread takes the GIL back soon after each engine call)
        wthread = threading.Thread(target=maker, name="orrery-queue-ahead", daemon=True)
        wthread.start()
    deadlock, still_warned, stalled = False, False, False
    try:
        for i in pending:
            top_up(i)
        t_c = 0.0  # (the wall time in the engine's dispatch; the rest of the loop is this side's queuing)
        t, done = C.c_uint64(), C.c_int()
        t_last, t_still = None, time.perf_counter()  # (the deadlock check: the time a call came back at, since when)
        nd_prog, t_prog = -1, mc.sys.now  # (stall_cycles: the programs done, and the time that count last moved)
        while True:
            tc = time.perf_counter()
            uc = min(until, t_prog + stall_cycles) if stall_cycles else until
            _ok(L.orrery_system_dispatch_low(mc.sys.h, uc, low, C.byref(t), C.byref(done)))
            t_c += time.perf_counter() - tc
            with cv:
                left = sum(len(pending[i]) + len(made[i]) + busy_n[i] for i in pending)
            if progress:
                progress(t.value, total - left, total)
            if t.value >= until or (done.value and not left):
                break
            if stall_cycles:
                nd_ = sum(L.orrery_dispatch_done_count(mc.runs[i].h) for i in pending)
                if nd_ != nd_prog:
                    nd_prog, t_prog = nd_, t.value
                elif t.value >= t_prog + stall_cycles:
                    # (a stall only with programs queued and none done: with the queues empty the run waits for more
                    # programs, queued below)
                    if any(added_base[i] + len(added[i]) > L.orrery_dispatch_done_count(mc.runs[i].h) for i in pending):
                        stalled = True
                        break
                    t_prog = t.value
            # a call back at the same time: if nothing can move by itself (no event left on any chip, a program
            # running, no chip waiting for programs), it never will - a deadlock (the device would hang); stop and
            # say where (the stuck cores and the words they wait on: out["_stuck"]). Without this check a capture
            # without its host log called the engine for ever (2 h 35 min of CPU at 1.8 us).
            if t.value == t_last and not done.value:
                if hasattr(L, "orrery_system_stalled") and L.orrery_system_stalled(mc.sys.h):
                    deadlock = True
                    break
                if not still_warned and time.perf_counter() - t_still > STILL_WARN_S:
                    import warnings  # noqa: PLC0415
                    still_warned = True
                    warnings.warn(f"run_sequence: the engine's time has stood at {t.value} cycles for "
                                  f"{time.perf_counter() - t_still:.0f} s of wall time ({total - left} / {total} "
                                  f"launches queued)", stacklevel=2)
            else:
                t_last, t_still = t.value, time.perf_counter()
            for i in pending:
                if L.orrery_dispatch_queued(mc.runs[i].h) < low:
                    with cv:
                        more = has_more(i)
                    if more:
                        top_up(i)
            if dedup_every and total - left >= next_dedup:  # (the memory's pages shared again: the values stay)
                next_dedup += dedup_every
                n_dedup += 1
                td = time.perf_counter()
                mc.dedup(fresh=bool(full_every) and n_dedup % full_every != 0)
                py_t["dedup"] += time.perf_counter() - td
            for i in pending:  # (the records of the programs done)
                nd = L.orrery_dispatch_done_count(mc.runs[i].h)
                while added[i] and added_base[i] < nd:
                    added[i].popleft()
                    added_base[i] += 1
    finally:
        if wthread is not None:
            with cv:
                wstop[0] = True
                cv.notify_all()
            wthread.join()
            sys.setswitchinterval(switch0)
    if werr:
        raise werr[0]
    out = {}
    starved = 0
    for i, c in enumerate(cap.spec.chips):
        n = L.orrery_dispatch_done_count(mc.runs[i].h)
        tags, gos, ends = (C.c_int64 * n)(), (C.c_uint64 * n)(), (C.c_uint64 * n)()
        _ok(L.orrery_dispatch_done(mc.runs[i].h, tags, gos, ends, n))
        out[c.id] = [(tags[k], gos[k], ends[k]) for k in range(n)]
        if k_ids:
            klo, khi = (C.c_uint64 * n)(), (C.c_uint64 * n)()
            _ok(L.orrery_dispatch_kspans(mc.runs[i].h, klo, khi, n))
            out.setdefault("_kspan", {})[c.id] = [(klo[k], khi[k]) for k in range(n)]
            if os.environ.get("ORRERY_KDETAIL"):
                kd = (C.c_uint64 * (13 * n))()
                _ok(L.orrery_dispatch_kdetails(mc.runs[i].h, kd, n))
                out.setdefault("_kdetail", {})[c.id] = [list(kd[13 * k:13 * k + 13]) for k in range(n)]
            if os.environ.get("ORRERY_KCORES"):
                m = L.orrery_dispatch_kcore_count(mc.runs[i].h)
                kc = (C.c_uint32 * (6 * m))()
                _ok(L.orrery_dispatch_kcore_rows(mc.runs[i].h, kc, m))
                # (the program's enqueue n (its tag), the core's physical x, y, the RISC, KERNEL start / end from the go)
                out.setdefault("_kcore", {})[c.id] = [(tags[kc[6 * j]] if kc[6 * j] < n else -1,) + tuple(kc[6 * j + 1:6 * j + 6])
                                                      for j in range(m)]
        starved += L.orrery_dispatch_starved(mc.runs[i].h)
    out["_wall"] = ({"engine_s": t_c, "queuing_s": time.perf_counter() - t_py0 - t_c} | {k + "_s": v for k, v in py_t.items()}
                    | {"snap_files": snap_reads[0], "snap_rereads": snap_reads[1], "snap_parts": snap_reads[2]})
    out["_done"] = bool(done.value) and not any(has_more(i) for i in pending)
    # the run's end: the last DONE when every program is done (simulated times only: the same at any thread count or
    # speed); else where the run stopped (`until`; a deadlock or a stop not done: there, by per-chip horizons, the time
    # the threads stopped at, for the message only). _t: the system's time after the run (by per-chip horizons the last
    # DONE + System::lead(), deterministic too; the windows: a window's end).
    out["_t"] = t.value
    last_done = max((v[-1][2] for k, v in out.items() if not str(k).startswith("_") and v), default=0)
    out["_end"] = last_done if out["_done"] and last_done else t.value
    out["_deadlock"] = deadlock
    out["_stalled"] = stalled
    out["_starved"] = starved
    out["_skipped"] = skipped
    out["_diag"] = run_diag(mc, out)
    # where each chip is when not done: its current program, the cores not DONE, their cores' state
    stuck, stuck_waits = {}, {}
    for i, c in enumerate(cap.spec.chips):
        k = len(out[c.id])
        if k - added_base[i] >= len(added[i]):
            continue
        n, pid, logical, tiles, go = added[i][k - added_base[i]]
        r = mc.runs[i]
        left = []
        for lc, t in zip(logical, tiles):
            if r.l1_word(t, go) >> 24:
                hs = [r.hart(t, rv) for rv in range(5)]
                left.append((lc, [(h.state, h.pc) for h in hs]))
                if True:  # (what each parked core waits on: (RISC, pc, [(word, the value it saw)]); none: all off)
                    stuck_waits.setdefault(c.id, []).append(
                        (lc, [(HARTS[rv], hs[rv].pc, r.hart_watched(t, rv)) for rv in range(5) if hs[rv].state == "parked"]))
        stuck[c.id] = {"n": n, "pid": pid, "done": k, "queued": added_base[i] + len(added[i]), "cores_left": left}
        hangs = mailbox_hangs(r, [(lc, t) for lc, t in zip(logical, tiles)])
        if hangs:
            stuck[c.id]["mailbox_hangs"] = hangs
        if c.id in stuck_waits:
            stuck[c.id]["waits"] = stuck_waits[c.id]
    out["_stuck"] = stuck
    if deadlock:
        import warnings  # noqa: PLC0415
        cid, st = next(iter(sorted(stuck.items()))) if stuck else (None, None)
        where = ""
        if st:
            p = cap.program(st["pid"])
            w = st.get("waits", [])[:2]
            where = (f"; chip {cid} enqueue {st['n']} ({'+'.join(sorted(set(p.kernel_names)))[:80]}), "
                     f"{len(st['cores_left'])} cores not DONE, e.g. "
                     + "; ".join(f"core {lc}: " + (", ".join(f"{rv} pc 0x{pc:x} waits on "
                                                             + (", ".join(f"0x{a:x} (saw {v})" if a else "an MMIO register"
                                                                          for a, v in ws) or "?")
                                                             for rv, pc, ws in hs)
                                                   or "every RISC off (never let out of reset: the host log's deassert "
                                                      "releases them; is the host log there?)") for lc, hs in w))
        warnings.warn(f"run_sequence: DEADLOCK at {out['_end']} cycles - no event is left on any chip while programs run "
                      f"(every core not DONE is parked on a word nobody will write; the device would hang){where}. "
                      f"out['_stuck'] has every chip's cores and the words they wait on", stacklevel=2)
    return out
