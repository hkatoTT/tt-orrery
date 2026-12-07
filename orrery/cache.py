"""Per-op results cached by what determines them. Changing one op then costs one op simulation; the step engine
composes the rest from the cache.

program_key is exact: it covers every input of the run (reuse.script: the host's calls and every byte the host
writes, the boot image and the DRAM tensors that steer control included, and the orrery build). A key of the
program's json, binaries, timing and harvest alone misses the DRAM tensors (the experts op's routing: the same key,
737,010 against 736,440 cycles with the routing's expert ids moved by one) and the boot image. reuse.ReuseCache also
reuses a result for inputs that differ only in bytes the run never read (another chip's boot image, ...).
"""

from __future__ import annotations

import json
from pathlib import Path

from .bundle import Program

_DATA = Path(__file__).resolve().parents[1] / "engine" / "data" / "bh"
_TIMING = _DATA / "timing.json"


def named_timing(name: str) -> dict[str, int]:
    """A timing set: "" or "default" is the default set (engine/data/bh/timing.json); a name with a "/" or ending in
    ".json" is a file's path (e.g. a set the calibration suite fitted); any other name is engine/data/bh/timing_<name>.json
    (a set kept next to the default)."""
    if "/" in name or name.endswith(".json"):
        path = Path(name)
    else:
        path = _TIMING if name in ("", "default") else _DATA / f"timing_{name}.json"
    d = json.loads(path.read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def default_timing() -> dict[str, int]:
    """The default set, or the set ORRERY_TIMING names (named_timing: e.g. ORRERY_TIMING=my-timing.json); then each
    name=value of ORRERY_TIMING_SET (comma separated, e.g. host_poll=1000,rv_load_commit=1: a switch tried on any tool)."""
    import os  # noqa: PLC0415

    tm = named_timing(os.environ.get("ORRERY_TIMING", ""))
    for kv in filter(None, os.environ.get("ORRERY_TIMING_SET", "").split(",")):
        k, v = kv.split("=")
        tm[k.strip()] = int(v, 0)
    return tm


def program_key(bundle, prog: Program, timing: dict, harvest: int | None = None, **opts) -> str:
    """The run's every input (reuse.script(...).full): equal keys, equal results. opts: run_program's keep_payload,
    boot_limit, run_limit, settle."""
    from . import reuse  # noqa: PLC0415

    return reuse.script(bundle, prog, timing, harvest=harvest, **opts).full.hex()


class Cache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> dict | None:
        p = self.root / f"{key}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, key: str, value: dict) -> None:
        (self.root / f"{key}.json").write_text(json.dumps(value))
