"""Tensix opcode -> mnemonic, from the chip's ISA table (engine/data/<chip>/tensix_isa.json)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _table() -> dict[int, str]:
    d = json.loads((Path(__file__).resolve().parents[1] / "engine" / "data" / "bh" / "tensix_isa.json").read_text())
    out = {}
    items = d.items() if isinstance(d, dict) else ((x.get("name"), x) for x in d)
    for name, info in items:
        if isinstance(info, dict) and "opcode" in info:
            op = info["opcode"]
            out[int(op, 0) if isinstance(op, str) else int(op)] = name
    return out


def opcode_name(op: int) -> str:
    return _table().get(op, f"op{op:#x}")
