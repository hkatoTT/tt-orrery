"""orrery.dump_names: the program dump's switch names (no orrery run)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "orrery" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dn = _load("dump_names")


def test_records() -> None:
    new = {"TT_METAL_PROGRAM_DUMP": "/x", "TT_METAL_PROGRAM_DUMP_SNAP_KB": "128", "TT_METAL_PROGRAM_DUMP_ENV": "GLM53_"}
    bare = {"TT_METAL_PROGRAM_DUMP": "/x"}
    assert dn.flag(new, "TT_METAL_PROGRAM_DUMP_SNAP_KB") == "128" and dn.recorded(new, "GLM53_")
    assert dn.is_capture_record(new) == "program_dump" and dn.is_capture_record({"X": "1"}) == ""
    assert not dn.recorded(bare, "GLM53_") and dn.recorded(bare, "TT_METAL_")
    assert dn.flag(None, "TT_METAL_PROGRAM_DUMP_SEQ", "0") == "0"
    assert "TT_METAL_PROGRAM_DUMP_SEQ" in dn.all_names() and all(n.startswith("TT_METAL_PROGRAM_DUMP") for n in dn.all_names())


def test_capture_env() -> None:
    e = dn.capture_env("/d", env_prefixes="GLM53_", seq=1, snap=1, on=1)
    assert e == {"TT_METAL_PROGRAM_DUMP": "/d", "TT_METAL_PROGRAM_DUMP_SEQ": "1", "TT_METAL_PROGRAM_DUMP_SNAP": "1",
                 "TT_METAL_PROGRAM_DUMP_ON": "1", "TT_METAL_PROGRAM_DUMP_ENV": "GLM53_"}


def test_w1_late_says_when_a_new_capture_left_the_model_out(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from orrery import drisc  # noqa: PLC0415

    (tmp_path / "dump").mkdir()
    rec = tmp_path / "w1.json"
    rec.write_text("{}")
    (tmp_path / "dump" / "env.json").write_text(json.dumps({"TT_METAL_PROGRAM_DUMP": "/x"}))
    v, why = drisc.w1_late(rec, {})
    assert v == 0 and why.startswith("not recorded")
    (tmp_path / "dump" / "env.json").write_text(json.dumps({"TT_METAL_PROGRAM_DUMP": "/x", "TT_METAL_PROGRAM_DUMP_ENV": "GLM53_",
                                                            "GLM53_W1_LATE": "10"}))
    assert drisc.w1_late(rec, {}) == (10, "the capture's environment (GLM53_W1_LATE)")
