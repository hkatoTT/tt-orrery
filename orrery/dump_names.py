"""The capture's switch names: tt-metal's program dump (TT_METAL_PROGRAM_DUMP*, capture/tt-metal/program-dump.patch,
tt_metal/impl/program/program_dump.md). The dump writes dump/program_<id>.json, seq.jsonl, rta_<n>.json, snap_<n>.bin,
hostlog.bin, l1_init_*.bin, system.json and env.json; env.json records the switches the capture ran with.

The program dump records in env.json only the TT_METAL_* / TTNN_* variables and those of the prefixes listed in
TT_METAL_PROGRAM_DUMP_ENV. A capture that needs a model's variables (e.g. the GLM-5.3-Flash W1 landing's
GLM53_W1_LATE, orrery.drisc.w1_late) is started with TT_METAL_PROGRAM_DUMP_ENV=GLM53_
(`capture_env(..., env_prefixes="GLM53_")`); `recorded(env, prefix)` says whether a record holds a prefix's variables.
"""

from __future__ import annotations

DUMP = "TT_METAL_PROGRAM_DUMP"
SWITCH = DUMP + "_"


def flag(env: dict | None, name: str, default=None):
    """A capture switch's value in a record (env.json)."""
    if not env:
        return default
    return env.get(name, default)


def is_capture_record(env: dict | None) -> str:
    """'program_dump' when env.json is a program dump's record, else ''."""
    return "program_dump" if env and DUMP in env else ""


def recorded(env: dict | None, prefix: str) -> bool:
    """Whether a capture's env.json holds the variables of `prefix` (GLM53_ ...): the program dump records
    TT_METAL_* / TTNN_* and TT_METAL_PROGRAM_DUMP_ENV's prefixes; a record of another kind, whatever it holds."""
    if not env:
        return False
    if prefix in ("TT_METAL_", "TTNN_"):
        return True
    if is_capture_record(env):
        return any(prefix.startswith(p) for p in str(env.get(SWITCH + "ENV", "")).split(",") if p)
    return any(k.startswith(prefix) for k in env)


def capture_env(directory: str, env_prefixes: str = "", **switches) -> dict[str, str]:
    """The environment that starts a capture into `directory`: each switch (`seq=1, snap=1, hostlog=1, on=1, snap_kb=64,
    ..`: the part after the prefix, any case), and TT_METAL_PROGRAM_DUMP_ENV for the variables the record should hold
    besides TT_METAL_* / TTNN_*."""
    out = {DUMP: str(directory)}
    for k, v in switches.items():
        if v is None:
            continue
        out[SWITCH + k.upper()] = str(v)
    if env_prefixes:
        out[SWITCH + "ENV"] = env_prefixes
    return out


def all_names() -> list[str]:
    """Every switch name (for tools that clear them before a run)."""
    tails = ["SEQ", "SNAP", "ON", "MATCH", "MAX", "ALLDEV", "NOLAUNCH", "HOSTLOG", "HOSTLOG_MB", "HOSTLOG_MAX_KB",
             "SNAP_KB", "SNAP_MATCH", "SNAP_MATCH_KB", "SNAP_INTERIOR", "SNAP_LOG", "SNAP_LOG_DETAIL",
             "SNAP_MIN_FREE_MB", "RTA_LOG", "RTA_TRACE"]
    return [DUMP, SWITCH + "ENV"] + [SWITCH + t for t in tails]
