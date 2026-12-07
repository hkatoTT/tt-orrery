"""tools/orrery_window.py: the window's choice by kernel names and its per-enqueue times (no orrery run)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import orrery_window as kw  # noqa: E402


def _case(tmp_path: Path, seq: list[list[int]], progs: dict[int, list[str]]) -> Path:
    d = tmp_path / "dump"
    d.mkdir()
    for pid, ks in progs.items():
        (d / f"program_{pid}.json").write_text(json.dumps({"program_id": pid, "kernels": [{"name": k} for k in ks]}))
    lines = [json.dumps({"n": i, "ranges": [{"pid": p, "devices": [0]} for p in pids]}) for i, pids in enumerate(seq)]
    (d / "seq.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path


def test_window_by_names(tmp_path: Path) -> None:
    progs = {1: ["rt_compute", "rt_reader"], 2: ["mp_plan_count"], 3: ["col_row_add_compute", "mp_cb_reader"], 4: ["a2a"]}
    case = _case(tmp_path, [[1], [2], [3], [4], [1], [2], [3], [4]], progs)
    names = kw.enqueue_names(case)
    assert names[2] == "col_row_add_compute+mp_cb_reader" and names[0] == "rt_compute+rt_reader"
    assert kw.find_window(names, "col_row_add") == (2, 2)
    assert kw.find_window(names, "col_row_add", nth=2, start="^rt_compute", after=1) == (4, 7)
    assert kw.find_window(names, "col_row_add", nth=-1, start="^rt_compute") == (4, 6)
    with pytest.raises(ValueError):
        kw.find_window(names, "col_row_add", nth=3)
    with pytest.raises(ValueError):
        kw.find_window(names, "a2a", start="nothing")


def test_per_enqueue_times_and_span(tmp_path: Path) -> None:
    js = tmp_path / "w.json"
    js.write_text(json.dumps({"progs": {"0": [[4, 1350, 2700], [5, 2700, 6750]],
                                        "1": [[4, 1350, 4050], [5, 4050, 5400]]}}))
    times, span = kw.per_enqueue(js, 4, 5, 1350.0)
    assert times[4] == (2.0, 1.5) and times[5] == (3.0, 2.0)
    assert span == pytest.approx(4.0)


def test_prelude_by_names(tmp_path: Path) -> None:
    progs = {1: ["unpack"], 2: ["rt_compute"], 3: ["all_gather"], 4: ["col_row_add_compute"], 5: ["a2a"]}
    # 0 unpack, 1 rt, 2 gather (w), 3 gather (mask), 4 crr, 5 a2a, 6 rt, 7 gather (w), 8 crr, 9 a2a
    case = _case(tmp_path, [[1], [2], [3], [3], [4], [5], [2], [3], [4], [5]], progs)
    names = kw.enqueue_names(case)
    first, last = kw.find_window(names, "col_row_add", nth=2, start="^rt_compute")
    assert (first, last) == (6, 8)
    assert kw.find_window(names, "col_row_add", nth=2, start_after="a2a") == (6, 8)
    assert kw.find_window(names, "a2a", nth=2, start_after="a2a") == (6, 9)
    with pytest.raises(ValueError):
        kw.find_window(names, "a2a", nth=1, start_after="a2a")
    assert kw.find_prelude(names, "^unpack", first) == [0]
    assert kw.find_prelude(names, "^unpack,all_gather@2", first) == [0, 3]
    assert kw.find_prelude(names, "all_gather@-1, 0", first) == [0, 3]
    assert kw.find_prelude(names, "2,all_gather@1", first) == [2]
    with pytest.raises(ValueError):
        kw.find_prelude(names, "a2a@3", first)
    with pytest.raises(ValueError):
        kw.find_prelude(names, "7", first)
