"""A capture bundle: what tt-metal's program dump (TT_METAL_PROGRAM_DUMP) and orrery_collect.py wrote for one op run.

    <case>/dump/program_<id>.json   the program as dispatch sends it (see capture/tt-metal/program-dump.patch,
                                    program_dump.hpp)
    <case>/dump/bin_<pid>_<kernel>_<binary>.bin   packed kernel images
    <case>/dump/l1_static_<device>.bin            one core's L1 below the kernel config region
    <case>/prof/profile_log_device_<i>.csv.gz     the device profile, the dumped chip's rows
    <case>/manifest.json
"""

from __future__ import annotations

import gzip
import collections
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

# kernel_config_msg_t (tt_metal/hw/inc/hostdev/dev_msgs.h), Blackhole: packed, 144 bytes
LAUNCH_SIZE = 144
RUN_MSG_GO, RUN_MSG_DONE = 0x80, 0x00
DISPATCH_MODE_DEV, DISPATCH_MODE_HOST = 0, 1


@dataclass
class LaunchMsg:
    raw: bytearray

    def _u(self, fmt: str, off: int):
        return struct.unpack_from("<" + fmt, self.raw, off)

    def _p(self, fmt: str, off: int, *v):
        struct.pack_into("<" + fmt, self.raw, off, *v)

    @property
    def kernel_config_base(self) -> list[int]:
        return list(self._u("4I", 0))

    def set_kernel_config_base(self, core_type: int, base: int) -> None:
        self._p("I", 4 * core_type, base)

    @property
    def sem_offset(self) -> list[int]:
        return list(self._u("4H", 16))

    @property
    def local_cb_offset(self) -> int:
        return self._u("H", 24)[0]

    @property
    def remote_cb_offset(self) -> int:
        return self._u("H", 26)[0]

    @property
    def rta_offset(self) -> list[tuple[int, int]]:
        v = self._u("10H", 28)
        return [(v[2 * i], v[2 * i + 1]) for i in range(5)]

    @property
    def mode(self) -> int:
        return self.raw[48]

    def set_mode(self, m: int) -> None:
        self.raw[48] = m

    @property
    def kernel_text_offset(self) -> list[int]:
        return list(self._u("5I", 52))

    @property
    def kernel_text_size(self) -> list[int]:
        return list(self._u("5I", 72))

    @property
    def local_cb_mask(self) -> int:
        return self._u("Q", 96)[0]

    @property
    def brisc_noc_id(self) -> int:
        return self.raw[104]

    @property
    def brisc_noc_mode(self) -> int:
        return self.raw[105]

    @property
    def min_remote_cb_start_index(self) -> int:
        return self.raw[106]

    @property
    def host_assigned_id(self) -> int:
        return self._u("I", 108)[0]

    @property
    def enables(self) -> int:
        return self._u("I", 112)[0]

    @property
    def sub_device_origin(self) -> tuple[int, int]:
        return self.raw[132], self.raw[133]

    @property
    def preload(self) -> int:
        return self.raw[143]

    def set_preload(self, v: int) -> None:
        self.raw[143] = v

    def summary(self) -> dict:
        return {"kernel_config_base": self.kernel_config_base, "sem_offset": self.sem_offset,
                "local_cb_offset": self.local_cb_offset, "remote_cb_offset": self.remote_cb_offset,
                "rta_offset": self.rta_offset, "mode": self.mode, "kernel_text_offset": self.kernel_text_offset,
                "kernel_text_size": self.kernel_text_size, "local_cb_mask": hex(self.local_cb_mask),
                "brisc_noc_id": self.brisc_noc_id, "brisc_noc_mode": self.brisc_noc_mode,
                "enables": hex(self.enables), "sub_device_origin": self.sub_device_origin, "preload": self.preload}


def parse_core_ranges(s: str) -> list[tuple[int, int]]:
    """'{[(x=0,y=0) - (x=7,y=1)], [(x=0,y=2) - (x=3,y=2)]}' -> the logical cores."""
    cores = []
    for m in re.finditer(r"\[(\d+)-(\d+)\s*-\s*(\d+)-(\d+)\]", s):  # tt-metal's CoreRangeSet::str(): [x0-y0 - x1-y1]
        x0, y0, x1, y1 = map(int, m.groups())
        cores += [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    for m in re.finditer(r"\(x=(\d+),y=(\d+)\)\s*-\s*\(x=(\d+),y=(\d+)\)", s):
        x0, y0, x1, y1 = map(int, m.groups())
        cores += [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    if not cores:
        for m in re.finditer(r"\(x=(\d+),y=(\d+)\)", s):
            cores.append(tuple(map(int, m.groups())))
    return cores


_PARSED = collections.OrderedDict()  # lazy programs holding their parsed json, the most recently used last
_PARSED_MAX = 96


class Program:
    """A dumped program: its json (`d`), its kernel binaries. A lazy one (a capture's many programs) keeps its json
    parsed only while among the most recently used (_PARSED_MAX): it reads the file again when asked after that (the
    file does not change; the values are the same)."""

    def __init__(self, path: Path, d: dict | None, bins: dict | None = None, lazy: bool = False):
        self.path = path
        self._d = d
        self.bins = {} if bins is None else bins  # (kernel id, binary index) -> bytes
        self._lazy = lazy
        # parsed once (the json is not changed after loading; a lazy program's are dropped with its json)
        self._kernels = None
        self._groups = None
        self._sems = None
        self._id = d["program_id"] if d is not None else None
        self.kernel_names = tuple(k["name"] for k in d.get("kernels", [])) if d is not None else ()
        if lazy and d is not None:
            self._touch()

    def _touch(self) -> None:
        _PARSED[id(self)] = self
        _PARSED.move_to_end(id(self))
        while len(_PARSED) > _PARSED_MAX:
            _, old = _PARSED.popitem(last=False)
            old._d = old._kernels = old._groups = None

    @property
    def d(self) -> dict:
        if self._d is None:
            self._d = json.loads(self.path.read_text())
            self._touch()
        elif self._lazy:
            _PARSED.move_to_end(id(self))
        return self._d

    @d.setter
    def d(self, value: dict) -> None:  # (a program given its json: kept, not read again)
        self._d = value
        self._lazy = False
        self._kernels = self._groups = self._sems = None
        _PARSED.pop(id(self), None)

    @property
    def id(self) -> int:
        if self._id is None:
            self._id = self.d["program_id"]
        return self._id

    @property
    def device_id(self) -> int:
        return self.d["device_id"]

    @property
    def errors(self) -> list[str]:
        return self.d.get("errors", [])

    def hal(self, name: str) -> tuple[int, int]:
        return tuple(self.d["hal_l1"][name])

    @property
    def kernel_config_base(self) -> int:
        return self.hal("KERNEL_CONFIG")[0]

    def kernels(self) -> dict[int, dict]:
        if self._kernels is None:
            self._kernels = {k["id"]: k for k in self.d["kernels"]}
        return self._kernels

    def groups(self) -> list[dict]:
        """The kernel groups, each with its launch message (a fresh LaunchMsg: callers may change it) and its cores."""
        if self._groups is None:
            self._groups = [(g, bytes.fromhex(g["launch_msg"]), tuple(parse_core_ranges(g["cores"])))
                            for g in self.d["kernel_groups"]]
        out = []
        for g, raw, cores in self._groups:
            g = dict(g)
            g["launch"] = LaunchMsg(bytearray(raw))
            g["core_list"] = list(cores)
            out.append(g)
        return out

    def semaphores(self) -> list[tuple[int, int, frozenset]]:
        """(offset, initial value, the cores) of each semaphore, in order."""
        if self._sems is None:
            self._sems = [(s["offset"], s["initial_value"], frozenset(parse_core_ranges(s["cores"])))
                          for s in self.d.get("semaphores", [])]
        return self._sems

    def virtual(self, core: tuple[int, int]) -> tuple[int, int]:
        v = self.d["virtual_cores"][f"{core[0]},{core[1]}"]
        return v[0], v[1]

    def cbs(self, core: tuple[int, int]) -> list[dict]:
        return self.d["circular_buffers"].get(f"{core[0]},{core[1]}", [])

    def harvest_mask(self) -> int:
        return self.d["l1"]["tensix_harvesting_mask"]

    def arg_values(self) -> set[int]:
        """Every runtime and common runtime argument value of the program's kernels (to find the buffers it reads)."""
        vals = set()
        for k in self.d.get("kernels", []):
            vals.update(k.get("common_runtime_args", []))
            for v in (k.get("runtime_args") or {}).values():
                vals.update(v)
        return vals


_INDEX_V = 1


def _index_file(root: Path):
    """ORRERY_CACHE_DIR/<the capture's key>/bundle_index.json (the key as orrery.capture.Capture._orrery_cache_dir
    makes it), or None: ORRERY_CACHE_DIR unset (the default)."""
    import hashlib  # noqa: PLC0415
    import os  # noqa: PLC0415
    base = os.environ.get("ORRERY_CACHE_DIR", "")
    if not base:
        return None
    d = Path(base) / hashlib.blake2b(str(Path(root).resolve()).encode(), digest_size=8).hexdigest()
    d.mkdir(parents=True, exist_ok=True)
    return d / "bundle_index.json"


@dataclass
class Bundle:
    root: Path
    programs: list[Program]
    l1_static: dict[int, bytes]
    manifest: dict
    l1_init: dict = field(default_factory=dict)  # device -> L1 [0, unreserved) at init
    # DRAM tensors whose contents steer the program's control (e.g. the experts op's routing), each
    # {"meta": the test's json (address, shape, memory config, ...), "rows": raw float32 rows [n, 32]}
    dram: list = field(default_factory=list)

    @classmethod
    def load(cls, root: str | Path, lazy: bool = False) -> "Bundle":
        """lazy: the programs keep their json parsed only while recently used (Program; a capture of many programs)."""
        root = Path(root)
        dump = root / "dump"
        progs = []
        # (lazy, with ORRERY_CACHE_DIR: each program's id, kernel names and binaries' files from the index a process
        # before this one kept, where the json's size and time are the same: the same programs without parsing them)
        idx_f = _index_file(root) if lazy else None
        idx = {}
        if idx_f is not None and idx_f.exists():
            try:
                idx = json.loads(idx_f.read_text())
            except (OSError, ValueError):
                idx = {}
            if idx.get("v") != _INDEX_V:
                idx = {}
        rows = idx.setdefault("progs", {})
        idx["v"] = _INDEX_V
        new_rows = 0
        for p in sorted(dump.glob("program_*.json"), key=lambda q: int(q.stem.split("_")[1])):
            st = p.stat() if idx_f is not None else None
            row = rows.get(p.name) if st is not None else None
            if row is not None and row[0] == [st.st_size, st.st_mtime_ns]:
                prog = Program(p, None)
                prog._id = row[1]
                prog.kernel_names = tuple(row[2])
                for kid, b, binf in row[3]:
                    bp = dump / binf
                    if bp.exists():
                        prog.bins[(kid, b)] = bp.read_bytes()
                prog._lazy = True
                progs.append(prog)
                continue
            d = json.loads(p.read_text())
            prog = Program(p, d)
            bl = []
            for k in d.get("kernels", []):
                for b, info in enumerate(k.get("binaries", [])):
                    bp = dump / info["bin"]
                    bl.append([k["id"], b, info["bin"]])
                    if bp.exists():
                        prog.bins[(k["id"], b)] = bp.read_bytes()
            prog.kernel_names = tuple(k["name"] for k in d.get("kernels", []))
            if st is not None:
                rows[p.name] = [[st.st_size, st.st_mtime_ns], d["program_id"], list(prog.kernel_names), bl]
                new_rows += 1
            if lazy:
                prog._lazy = True
                prog._d = None
            progs.append(prog)
        if idx_f is not None and new_rows:
            import os  # noqa: PLC0415
            tmp = idx_f.with_suffix(f".{os.getpid()}")
            tmp.write_text(json.dumps(idx))
            os.replace(tmp, idx_f)
        l1 = {int(p.stem.split("_")[-1]): p.read_bytes() for p in dump.glob("l1_static_*.bin")}
        init = {int(p.stem.split("_")[-1]): p.read_bytes() for p in dump.glob("l1_init_[0-9]*.bin")}  # (not _eth_)
        man = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}
        dram = [{"meta": json.loads(m.read_text()), "rows": m.with_suffix(".bin").read_bytes(), "name": m.stem}
                for m in sorted(dump.glob("dram_*.json")) if m.with_suffix(".bin").exists()]
        return cls(root, progs, l1, man, init, dram)

    def report_rows(self) -> list[dict]:
        """The device perf report rows (one per op run), as dicts with the CSV's column names."""
        rows = []
        for p in sorted((self.root / "prof").glob("cpp_device_perf_report*.csv.gz")):
            with gzip.open(p, "rt") as f:
                header = None
                for line in f:
                    cells = [c.strip() for c in line.rstrip("\n").split(",")]
                    if header is None:
                        header = cells
                        continue
                    rows.append(dict(zip(header, cells)))
        return rows

    def op_runs(self, op_name: str | None = None) -> list[str]:
        """The run host IDs of an op's runs in the perf report (by default the op that ran most often)."""
        rows = self.report_rows()
        if not rows:
            return []
        if op_name is None:
            from collections import Counter  # noqa: PLC0415
            op_name = Counter(r["OP NAME"] for r in rows).most_common(1)[0][0]
        return [r["GLOBAL CALL COUNT"] for r in rows if r["OP NAME"] == op_name]

    def profile_rows(self) -> list[dict]:
        """The device profile rows (all profile files), as dicts with the CSV's column names."""
        rows = []
        for p in sorted((self.root / "prof").glob("profile_log_device_*.csv.gz")):
            with gzip.open(p, "rt") as f:
                header = None
                for line in f:
                    cells = [c.strip() for c in line.rstrip("\n").split(",")]
                    if header is None:
                        if "PCIe slot" in cells:
                            header = cells
                        continue
                    rows.append(dict(zip(header, cells)))
        return rows
