"""orrery.ring.capture_env on an assembled capture: orrery_assemble.py
does not link dump/env.json, so the trace allocator's record (TT_METAL_TRACE_ALLOC_BEAM) is read from the no-device
capture named by assembled.json's programs_from, only with ORRERY_RING_ENV_SOURCE=1."""

import json

from orrery import ring


def _cases(tmp_path):
    cap = tmp_path / "cap"
    c = cap / "c_x" / "dump"
    c.mkdir(parents=True)
    (c / "env.json").write_text(json.dumps({"TT_METAL_TRACE_ALLOC_BEAM": "64"}))
    d = cap / "d_x"
    (d / "dump").mkdir(parents=True)
    (d / "assembled.json").write_text(json.dumps({"programs_from": "cap/c_x", "system_from": "cap/syn/step"}))
    return d


def test_assembled_env_off_by_default(tmp_path, monkeypatch):
    d = _cases(tmp_path)
    monkeypatch.delenv("ORRERY_RING_ENV_SOURCE", raising=False)
    assert ring.capture_env(d) is None
    t, msg = ring.resolve_allocator(type("C", (), {"root": d})(), {})
    assert "dispatch_ring_beam" not in t and "WARNING" in msg


def test_assembled_env_followed(tmp_path, monkeypatch):
    d = _cases(tmp_path)
    monkeypatch.setenv("ORRERY_RING_ENV_SOURCE", "1")
    assert ring.capture_env(d) == {"TT_METAL_TRACE_ALLOC_BEAM": "64"}
    t, msg = ring.resolve_allocator(type("C", (), {"root": d})(), {})
    assert t["dispatch_ring_beam"] == 64
    t2, _ = ring.resolve_allocator(type("C", (), {"root": d})(), {"dispatch_ring_beam": 8})
    assert t2["dispatch_ring_beam"] == 8  # (an explicit value is kept)


def test_own_env_first(tmp_path, monkeypatch):
    d = _cases(tmp_path)
    (d / "dump" / "env.json").write_text(json.dumps({"TT_METAL_TRACE_ALLOC_BEAM": "8"}))
    monkeypatch.setenv("ORRERY_RING_ENV_SOURCE", "1")
    assert ring.capture_env(d)["TT_METAL_TRACE_ALLOC_BEAM"] == "8"
