"""Zones: the device profile's (from the capture) and orrery's (the same profiler code ran in the simulated cores, so
their L1 profiler buffers hold markers with simulated wall-clock stamps), in one form for comparison.

Marker layout (tt_metal/hw/inc/hostdev/profiler_common.h): two words; H = valid(31) | timer id(30:12) | ts high(11:0),
L = ts low; timer id = packet type(18:16) | static id(15:0); packet types ZONE_START 0, ZONE_END 1.
Per RISC buffer: guaranteed markers at word 4..11 (start/end pairs), custom markers from word 12.
"""

from __future__ import annotations

import statistics
import struct
from collections import defaultdict

RISCS = ("BRISC", "NCRISC", "TRISC_0", "TRISC_1", "TRISC_2")
CONTROL_WORDS = 64
VECTOR_WORDS = (250 + 4 + 2) * 2
CUSTOM_MARKERS = 12


def device_zones(rows: list[dict], program_ids: set | None = None) -> dict:
    """{(logical x, logical y, risc): {zone: [durations in cycles, one per occurrence]}} from the device CSV rows
    (core_x / core_y when the CSV has no logical columns); only the runs of `program_ids` (run host ID) if given."""
    open_ = {}
    out: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if program_ids is not None and r.get("run host ID", "") not in program_ids:
            continue
        try:
            if r.get("logical_x", "") != "":
                key = (int(r["logical_x"]), int(r["logical_y"]), r["RISC processor type"])
            else:
                key = (int(r["core_x"]), int(r["core_y"]), r["RISC processor type"])
            name, kind, t = r["zone name"], r["type"], int(r["time[cycles since reset]"])
        except (KeyError, ValueError):
            continue
        k2 = key + (name, r.get("run host ID", ""))
        if kind == "ZONE_START":
            open_[k2] = t
        elif kind == "ZONE_END" and k2 in open_:
            out[key][name].append(t - open_.pop(k2))
    return out


def program_label(prog) -> str:
    """A program as printed beside every device comparison: its id, kernels, cores and (the experts op) its tokens."""
    names = sorted({k["name"] for k in prog.d["kernels"]})
    cores = set()
    for k in prog.d["kernels"]:
        cores |= set(k.get("runtime_args", {}))
    tok = ""
    gu = next((k for k in prog.d["kernels"] if k["name"] == "gu_ctrl"), None)
    if gu is not None and len(gu.get("compile_time_args", [])) > 22:
        tok = f", {32 * gu['compile_time_args'][22]} tokens (gu_ctrl's tile rows x 32)"
    more = " .." if len(names) > 4 else ""
    return f"program {prog.d['program_id']} ({', '.join(names[:4])}{more}; {len(cores)} cores{tok})"


def match_runs(rows: list[dict], cores: set, sim_names: set) -> list[str]:
    """The device runs (run host IDs) of a program: those whose profiled cores are exactly the program's (physical NoC 0
    coordinates, as orrery's cores) and whose zones include every zone orrery saw but the firmware's / kernel's. A profile
    holds other programs' runs too (e.g. the experts op at 256 and 512 tokens, 104 / 112 cores, and other ops): the
    middle run of all, or the median over all of them, would compare one program's device times with another's."""
    per: dict = defaultdict(lambda: (set(), set()))
    for r in rows:
        try:
            c = (int(r["core_x"]), int(r["core_y"]))
        except (KeyError, ValueError):
            continue
        per[r.get("run host ID", "")][0].add(c)
        per[r.get("run host ID", "")][1].add(r.get("zone name", ""))
    want = {n for n in sim_names if not n.endswith("-FW") and not n.endswith("-KERNEL")}
    hits = [rid for rid, (c, n) in per.items() if c == set(cores) and want <= n]
    if not hits:
        near = sorted(per, key=lambda rid: len(per[rid][0] ^ set(cores)))[:4]
        raise ValueError(f"no device run with the program's {len(cores)} cores and zones; nearest runs "
                         f"{[(rid, len(per[rid][0])) for rid in near]}: give runs= explicitly")
    return sorted(hits, key=lambda rid: int(rid) if rid.isdigit() else 0)


def runs_label(report: list[dict], runs) -> str:
    """Device runs as printed beside every comparison: each one's ID, cores and kernel time from the perf report."""
    by = {r.get("GLOBAL CALL COUNT", ""): r for r in report}
    out = []
    for rid in runs:
        r = by.get(rid)
        if r is None:
            out.append(f"{rid} (not in the perf report)")
            continue
        try:
            us = float(r["DEVICE KERNEL DURATION [ns]"]) / 1000
        except (KeyError, ValueError):
            us = float("nan")
        out.append(f"{rid} ({r.get('CORE COUNT', '?')} cores, {us:.1f} us)")
    return ", ".join(out)


def device_zone_ids(rows: list[dict]) -> dict[int, str]:
    """static timer id -> zone name, from the device CSV."""
    ids = {}
    for r in rows:
        try:
            ids[int(r["timer_id"]) & 0xFFFF] = r["zone name"]
        except (KeyError, ValueError):
            pass
    return ids


def _hash16(s: str) -> int:
    """kernel_profiler::Hash16_CT: FNV-1a 32 folded to 16 bits."""
    h = 2166136261
    for c in s.encode():
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return ((h & 0xFFFF) ^ (h >> 16)) & 0xFFFF


def elf_zone_ids(bundle_root) -> dict[int, str]:
    """static id -> zone name from the build logs next to the ELFs (each zone's '#pragma message: NAME,FILE,LINE,
    KERNEL_PROFILER' is what its id hashes; kernel_profiler.hpp's SrcLocNameToHash): the names without a device
    profile, e.g. for a blind prediction."""
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import os  # noqa: PLC0415

    pat = re.compile(r"#pragma message: ([^']*?,KERNEL_PROFILER)'")
    ids = {}
    # (os.walk with followlinks: an assembled case's elf/ is links into the device capture's, which rglob does not
    # enter before Python 3.13)
    logs = [Path(d, f) for d, _, fs in os.walk(Path(bundle_root, "elf"), followlinks=True) for f in fs if f.endswith(".log")]
    for log in sorted(logs):
        for m in pat.finditer(log.read_text(errors="replace")):
            msg = m.group(1)
            ids[_hash16(msg)] = msg.split(",", 1)[0]
    # (a capture shipped without its build logs keeps their ids as elf/zone_names.json: {"id": name})
    names = Path(bundle_root, "elf", "zone_names.json")
    if names.exists():
        import json  # noqa: PLC0415

        ids.update({int(k): v for k, v in json.loads(names.read_text()).items()})
    return ids


def sim_markers(buf: bytes) -> list[tuple[int, int, int]]:
    """(static id, packet type, timestamp) of the valid markers in one RISC's profiler buffer."""
    words = struct.unpack(f"<{len(buf) // 4}I", buf)
    out = []
    for i in list(range(4, CUSTOM_MARKERS, 2)) + list(range(CUSTOM_MARKERS, len(words) - 1, 2)):
        h, low = words[i], words[i + 1]
        if not (h >> 31):
            continue
        tid = (h >> 12) & 0x7FFFF
        out.append((tid & 0xFFFF, (tid >> 16) & 7, ((h & 0xFFF) << 32) | low))
    return out


def sim_zones(read_l1, tile: int, profiler_addr: int, names: dict[int, str]) -> dict:
    """{risc: {zone: [durations]}} of one simulated core; read_l1(tile, addr, n) -> bytes."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for rv, risc in enumerate(RISCS):
        addr = profiler_addr + 4 * CONTROL_WORDS + rv * 4 * VECTOR_WORDS
        open_ = {}
        for sid, typ, ts in sim_markers(read_l1(tile, addr, 4 * VECTOR_WORDS)):
            name = names.get(sid, f"id{sid}")
            if typ == 0:
                open_[name] = ts
            elif typ == 1 and name in open_:
                out[risc][name].append(ts - open_.pop(name))
    return out


def summarize(zones_by_core: dict) -> dict[tuple[str, str], dict]:
    """(risc, zone) -> {n, median, max} over cores and occurrences."""
    acc = defaultdict(list)
    for key, zs in zones_by_core.items():
        risc = key[2] if isinstance(key, tuple) and len(key) == 3 else key
        for name, ds in zs.items():
            acc[(risc, name)] += ds
    return {k: {"n": len(v), "median": statistics.median(v), "max": max(v)} for k, v in acc.items() if v}


CSV_HEADER = ("PCIe slot, core_x, core_y, RISC processor type, timer_id, time[cycles since reset], data, run host ID, "
              "trace id, trace id counter, zone name, type, source line, source file, meta data")


def sim_csv(path: str, read_l1, cores, profiler_addr: int, names: dict[int, str], *, device: int = 0,
            run_id: int = 1, freq_mhz: int = 1350) -> int:
    """orrery's markers of one run as the device profiler's CSV (profile_log_device.csv), so a tool written for device
    profiles reads them the same way. cores: (physical x, physical y, tile) (the device CSV's core_x / core_y are
    physical NoC 0 coordinates on BH). Returns the rows written."""
    n = 0
    with open(path, "w") as f:
        f.write(f"ARCH: blackhole, CHIP_FREQ[MHz]: {freq_mhz}, Max Compute Cores: 130\n{CSV_HEADER}\n")
        for x, y, tile in cores:
            for rv, risc in enumerate(RISCS):
                addr = profiler_addr + 4 * CONTROL_WORDS + rv * 4 * VECTOR_WORDS
                for sid, typ, ts in sorted(sim_markers(read_l1(tile, addr, 4 * VECTOR_WORDS)), key=lambda m: m[2]):
                    if typ not in (0, 1):
                        continue
                    name = names.get(sid, f"id{sid}")
                    kind = "ZONE_START" if typ == 0 else "ZONE_END"
                    f.write(f"{device},{x},{y},{risc},{(typ << 16) | sid},{ts},0,{run_id},,,{name},{kind},0,,\n")
                    n += 1
    return n



def pragma_zone_ids(log) -> dict:
    """{zone id: name} from a compile log's '#pragma message: NAME,FILE,LINE,KERNEL_PROFILER' lines (e.g. a no-device
    capture's run log, which keeps the JIT build's notes): names for the zones of kernels whose build logs are not
    next to the capture's ELFs (elf_zone_ids then finds none)"""
    import re  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    pat = re.compile(r"#pragma message: ([^'\"]*?,KERNEL_PROFILER)")
    return {_hash16(m.group(1)): m.group(1).split(",", 1)[0] for m in pat.finditer(Path(log).read_text(errors="replace"))}
