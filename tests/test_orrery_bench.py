"""The accuracy benchmark's scorer (tools/orrery_bench.py): metrics from a orrery_step --out JSON, THE RULE for deltas,
the manifest's checks. Pure Python, no orrery run."""

import importlib.util
import math
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("orrery_bench", HERE / "tools" / "orrery_bench.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

OUT = {
    "steps_us": {"0": 10.0, "4": 12.0},
    "progs": {"0": [[5, 1350, 2700], [6, 2800, 5500], [7, 5600, 6950]],
              "4": [[5, 1350, 4050], [6, 4100, 6800], [7, 6900, 8250]]},
    "ops": {"gate_up+reader": [[1.0, 2.0, 1.5, 2.5], []], "row_ar": [[0.5, 0.5], []]},
}


def test_metrics():
    assert B.metric_value(OUT, {"kind": "prog", "enq": 6, "chips": [0]}) == pytest.approx(2.0)
    assert B.metric_value(OUT, {"kind": "prog", "enq": 5}) == pytest.approx(2.0)  # max over chips 0 / 4
    assert B.metric_value(OUT, {"kind": "prog", "enq": 5, "agg": "mean"}) == pytest.approx(1.5)
    assert B.metric_value(OUT, {"kind": "span", "from": 6, "to": 7, "chips": [4]}) == pytest.approx((8250 - 4100) / 1350)
    assert B.metric_value(OUT, {"kind": "span"}) == pytest.approx((8250 - 1350) / 1350)
    assert B.metric_value(OUT, {"kind": "progs", "enqs": [5, 7], "chips": [0]}) == pytest.approx(2.0)
    assert B.metric_value(OUT, {"kind": "op", "match": "gate_up"}) == pytest.approx(7.0 / 2)
    # the ops' lists are chip-major: chip 0's calls [1.0, 2.0], chip 4's [1.5, 2.5]
    assert B.metric_value(OUT, {"kind": "op", "name": "gate_up+reader", "calls": [1]}) == pytest.approx(2.25)
    assert B.metric_value(OUT, {"kind": "op", "name": "gate_up+reader", "calls": [0], "chips": [4]}) == pytest.approx(1.5)
    assert B.metric_value(OUT, {"kind": "op", "name": "gate_up+reader", "stat": "mean", "agg": "max"}) == pytest.approx(2.0)
    assert B.metric_value(OUT, {"kind": "sum", "of": [{"kind": "op", "name": "row_ar"},
                                                      {"kind": "prog", "enq": 6, "chips": [0]}]}) == pytest.approx(2.5)
    assert B.metric_value(OUT, {"kind": "prog", "nth": 1, "agg": "median"}) == pytest.approx(2.0)
    assert B.metric_value(OUT, {"kind": "ringmin", "nth": 0, "rows": [[0, 4]]}) == pytest.approx(1.0)
    # a constant inside a sum: the host's gap a program; progs with the median over chips
    assert B.metric_value(OUT, {"kind": "sum", "of": [{"kind": "progs", "enqs": [5, 6], "stat": "mean", "agg": "median"},
                                                      {"kind": "const", "us": 2.0}]}) == pytest.approx(1.75 + 2.0)
    with pytest.raises(ValueError):
        B.metric_value(OUT, {"kind": "op", "match": "nothing"})
    with pytest.raises(ValueError):
        B.metric_value(OUT, {"kind": "prog", "enq": 99})


def test_rule():
    # above the device's spread: 20 % of the delta wins over 2 s
    r = B.score_delta(-55.0, -67.5, 1.0)
    assert r["group"] == "above" and r["w"] == pytest.approx(13.5) and r["hit"] and r["direction"]
    r = B.score_delta(-50.0, -67.5, 1.0)
    assert not r["hit"] and r["direction"]
    r = B.score_delta(+5.0, -67.5, 1.0)
    assert not r["hit"] and r["direction"] is False
    # within: the device's delta is inside 2 s; hit when orrery is too
    r = B.score_delta(0.08, 0.043, 0.126)
    assert r["group"] == "within" and r["hit"] and r["direction"] is None
    r = B.score_delta(-0.40, 0.043, 0.126)
    assert not r["hit"]
    # floor
    assert B.score_delta(0.0, 0.0, 0.0, floor=1.0)["hit"]


def test_manifest_and_score(tmp_path):
    case = {"id": "x.d", "type": "delta", "family": "f", "tag": "heldout", "subset": ["quick"], "unit": "us",
            "source": "test", "device": {"delta": 1.0, "spread": 0.1},
            "arms": {"a": {"cap": "cap/a", "metric": {"kind": "prog", "enq": 5, "chips": [0]}},
                     "b": {"cap": "cap/b", "metric": {"kind": "prog", "enq": 6, "chips": [0]}}}}
    m = {"version": 1, "cases": [case, {**case, "id": "x.a", "type": "abs", "device": {"value": 1.0, "spread": 0.0},
                                        "arms": {"a": case["arms"]["a"]}}]}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    mm = B.load_manifest(p)
    assert [c["id"] for c in B.select(mm, "quick", None)] == ["x.d", "x.a"]
    d = tmp_path / "runs" / "L"
    d.mkdir(parents=True)
    for arm in case["arms"].values():
        B.arm_out(tmp_path, "L", arm).write_text(json.dumps(OUT))
    assert len(list(d.iterdir())) == 2  # the abs case shares arm a's run
    rows = B.score_cases(mm["cases"], tmp_path, "L")
    assert rows[0]["orrery"] == pytest.approx(1.0) and rows[0]["group"] == "above" and rows[0]["hit"]
    assert rows[1]["log"] == pytest.approx(0.0)
    lines, summ = B.board(rows)
    assert summ["heldout_above"] == "1/1" and summ["heldout_abs_n"] == 1
    bad = dict(case, arms={"a": case["arms"]["a"]})
    p.write_text(json.dumps({"version": 1, "cases": [bad]}))
    with pytest.raises(SystemExit):
        B.load_manifest(p)


def _apx_case(cid, typ, a="cap/da", b="cap/db"):
    arms = {"a": {"cap": a, "metric": {"kind": "span"}, "env": {"ORRERY_SNAP_EARLY": "1"}}}
    if typ == "delta":
        arms["b"] = {"cap": b, "metric": {"kind": "span"}, "env": {"ORRERY_SNAP_EARLY": "1"}}
    dev = {"value": 41000.0, "spread": 100.0} if typ == "abs" else {"delta": -100.0, "spread": 20.0}
    return {"id": cid, "type": typ, "family": "decode_step", "tag": "heldout", "subset": ["full"], "unit": "us",
            "source": "test", "device": dev, "arms": arms, "approx": {"users": "32", "routing": "syn"}}


def test_approx_mode(tmp_path):
    d = _apx_case("x.d", "delta")
    ab = _apx_case("x.a", "abs")
    op = {"id": "x.op", "type": "abs", "family": "f", "tag": "heldout", "subset": ["full"], "unit": "us",
          "source": "test", "device": {"value": 2.0, "spread": 0.0},
          "arms": {"a": {"cap": "cap/op", "metric": {"kind": "prog", "enq": 5, "chips": [0]}}}}
    for c in (d, ab, op):
        B.check_case(c)
    with pytest.raises(SystemExit):  # an approx case's arms share one env
        B.check_case({**d, "arms": {"a": d["arms"]["a"], "b": {**d["arms"]["b"], "env": {}}}})
    with pytest.raises(SystemExit):
        B.check_case({**d, "approx": {"users": "16", "routing": "syn"}})
    # the abs case on arm a takes the pair's a_ms (no run of its own)
    srcs = B.apx_sources(ab, [d, ab, op])
    assert srcs[0]["b"] == "cap/da" and srcs[1]["b"] == "cap/db"
    lab = tmp_path / "runs" / "A"
    lab.mkdir(parents=True)
    (lab / "run.json").write_text(json.dumps({"mode": "approx", "members": 3, "timing": "default"}))
    B.apx_out(tmp_path, "A", B.apx_spec(d), 3).write_text(json.dumps(
        {"a_ms": 41.2, "diff_us": -90.0, "se_us": 12.0, "members": [0, 1, 2]}))
    B.arm_out(tmp_path, "A", op["arms"]["a"]).write_text(json.dumps(OUT))
    rows = B.score_cases([d, ab, op], tmp_path, "A")
    assert rows[0]["mode"] == "approx" and rows[0]["orrery"] == pytest.approx(-90.0) and rows[0]["hit"]
    assert rows[0]["ka"] == pytest.approx(41200.0) and rows[0]["se"] == pytest.approx(12.0)
    assert rows[1]["mode"] == "approx" and rows[1]["orrery"] == pytest.approx(41200.0)
    assert rows[2]["mode"] == "exact" and rows[2]["orrery"] == pytest.approx(1.0)
    # the exact label of the same cases, and the comparison
    lab2 = tmp_path / "runs" / "E"
    lab2.mkdir(parents=True)
    (lab2 / "run.json").write_text(json.dumps({"mode": "exact", "timing": "default"}))
    for arm, prog in ((d["arms"]["a"], [[1, 0, 41000 * 1350]]), (d["arms"]["b"], [[1, 0, 40880 * 1350]])):
        B.arm_out(tmp_path, "E", arm).write_text(json.dumps({"progs": {"0": prog}}))
    B.arm_out(tmp_path, "E", op["arms"]["a"]).write_text(json.dumps(OUT))
    ref = B.score_cases([d, ab, op], tmp_path, "E")
    assert ref[0]["mode"] == "exact" and ref[0]["orrery"] == pytest.approx(-120.0)
    lines, cs = B.compare_rows(rows, ref, [d, ab, op])
    per = {e["id"]: e for e in cs["per"]}
    assert per["x.d"]["diff"] == pytest.approx(30.0) and per["x.d"]["within"]  # w = max(40, 20)
    assert per["x.a"]["log"] == pytest.approx(math.log(41.2 / 41.0))
    assert per["x.op"]["log"] == pytest.approx(0.0) and cs["changed"] == 2


def test_yardstick_case():
    y = {"id": "Y.x", "type": "yardstick", "family": "decision_yardstick", "tag": "decision", "subset": ["decision"],
         "unit": "-", "source": "test", "device": {"cap": "cap/p", "classic": "cap/y/c.csv", "sessions": {"r0": 1, "r1": 2}},
         "arms": {f"r{r}": {"cap": "cap/a", "args": ["--fill-l1-from", f"cap/y/b_rep{r}.npz"], "metric": {"kind": "yard"}}
                  for r in range(2)}}
    B.check_case(y)
    with pytest.raises(SystemExit):
        B.check_case({**y, "tag": "heldout"})
    with pytest.raises(SystemExit):
        B.check_case({**y, "device": {**y["device"], "sessions": {"r0": 1}}})
    # the board: the yardstick's four numbers on their own line and in the summary
    rows = [{"id": "Y.x", "type": "yardstick", "family": "decision_yardstick", "tag": "decision", "unit": "-",
             "kind": 0.0053, "shape": 0.0079, "program": 0.0101, "chip": 0.0134, "opsum": 1.0015}]
    lines, summ = B.board(rows)
    assert summ["decision"] == "0.0053/0.0079/0.0101/0.0134" and any("0.0053 / 0.0079" in ln for ln in lines)
    # its arm arguments under the bench root are resolved like captures
    cmd, env, out = B.arm_cmd(y, "r1", y["arms"]["r1"], Path("/R"), "L", Path("/T"), "", "default", "", "py")
    assert "/R/cap/y/b_rep1.npz" in cmd and cmd[cmd.index("tools/orrery_step.py") + 1] == "/R/cap/a"


def test_family_mean():
    """The held-out headline also as the families' means averaged (each family once)."""
    rows = [{"id": f"a{i}", "family": "big", "tag": "heldout", "type": "abs", "log": 0.1} for i in range(9)]
    rows.append({"id": "b0", "family": "small", "tag": "heldout", "type": "abs", "log": -0.3})
    rows.append({"id": "f0", "family": "big", "tag": "fit", "type": "abs", "log": 1.0})
    lines, summ = B.board(rows)
    assert summ["heldout_abs_mean_log"] == pytest.approx(0.12)
    assert summ["heldout_abs_family_mean"] == pytest.approx(0.2)
    assert "by family 0.2" in lines[-1]


def test_modes_skip(tmp_path):
    """A case with modes ["exact"] is skipped (not run, not counted) under an approximate label."""
    c = {"id": "op.x", "type": "abs", "family": "f", "tag": "heldout", "subset": ["full"], "unit": "us",
         "source": "t", "modes": ["exact"], "device": {"value": 1.0, "spread": 0.0},
         "arms": {"a": {"cap": "cap/a", "metric": {"kind": "prog", "enq": 5, "chips": [0]}}}}
    B.check_case(c)
    (tmp_path / "runs" / "A").mkdir(parents=True)
    (tmp_path / "runs" / "A" / "run.json").write_text(json.dumps({"mode": "approx"}))
    rows = B.score_cases([c], tmp_path, "A")
    assert rows[0].get("skipped") == "approx" and "error" not in rows[0]
    lines, summ = B.board(rows)
    assert summ["errors"] == 0 and "1 cases skipped" in lines[-1]
    with pytest.raises(SystemExit):
        B.check_case(dict(c, modes=["fast"]))


def test_approx_only_set(tmp_path):
    """--approx-set / --approx-extra reach the approximate runs only; the exact runs of the label do not
    carry them (dry run of the commands)."""
    import argparse
    case = _apx_case("x.d", "delta")
    op = {"id": "op.1", "type": "abs", "family": "f", "tag": "heldout", "subset": ["full"], "unit": "us",
          "source": "t", "device": {"value": 1.0, "spread": 0.0},
          "arms": {"a": {"cap": "cap/op", "metric": {"kind": "prog", "enq": 5}}}}
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps({"version": 1, "cases": [case, op]}))
    p = B.build_parser()
    a = p.parse_args(["run", "--manifest", str(mp), "--root", str(tmp_path), "--label", "L", "--mode", "approx",
                      "--timing-set", "a=1", "--approx-set", "noc_l1_net_coarse=3", "--approx-extra", "--rounds 4",
                      "--subset", "full", "--dry-run"])
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        a.fn(a)
    lines = buf.getvalue().splitlines()
    apx = [ln for ln in lines if "orrery_pair.py" in ln]
    ex = [ln for ln in lines if "orrery_step.py" in ln]
    assert apx and ex
    assert "ORRERY_TIMING_SET=a=1,noc_l1_net_coarse=3" in apx[0] and "--rounds 4" in apx[0]
    assert "noc_l1_net_coarse" not in ex[0] and "ORRERY_TIMING_SET=a=1" in ex[0] and "--rounds" not in ex[0]


def test_side_tables():
    """Several labels side by side on the same cases: the summary a label, each family, and the cases that
    move (a delta whose verdict differs or whose orrery value moves by half its band, an abs moving 0.01 in |log|)."""
    cases = [{"id": "d1", "type": "delta"}, {"id": "d2", "type": "delta"}, {"id": "a1", "type": "abs"}]
    def rows(k1, k2, lg):
        return [{"id": "d1", "family": "f", "tag": "heldout", "type": "delta", "orrery": k1, "device": 10.0, "w": 2.0,
                 "group": "above", "hit": abs(k1 - 10.0) <= 2.0, "direction": k1 > 0},
                {"id": "d2", "family": "f", "tag": "heldout", "type": "delta", "orrery": k2, "device": 10.0, "w": 2.0,
                 "group": "above", "hit": abs(k2 - 10.0) <= 2.0, "direction": k2 > 0},
                {"id": "a1", "family": "g", "tag": "heldout", "type": "abs", "log": lg}]
    out = B.side_tables(cases, [("x", rows(9.0, 10.0, 0.05), {"cpu_h": 1.0, "wall_h": 0.5}),
                                ("y", rows(5.0, 11.5, 0.052), {"cpu_h": 2.0, "wall_h": 0.7, "fit": "0.1170"})])
    text = "\n".join(out)
    hits = [ln for ln in out if ln.startswith("deltas above spread")][0]
    assert "2/2" in hits and "1/2" in hits
    assert "0.1170" in text and "1.00" in text and "2.00" in text
    moved = text.split("cases that move")[1]
    assert "d1" in moved and "x +9.00 HIT" in moved and "y +5.00 miss" in moved
    assert "d2" in moved  # (same verdict, the orrery value moved 1.5 >= w / 2)
    assert "a1" not in moved  # (|log| moved 0.002 only)


def test_groups_and_trend(tmp_path):
    """The side table's groups (families pooled by what they exercise) and the trend view: history rows with
    machine / orrery main inferred, labels re-scored on the cases every label has."""
    g = B.case_group
    assert g({"id": "B.decode.snr.32c", "family": "decode_step"}) == "decode_step"
    assert g({"id": "B.decode.thin_rec.x", "family": "data_scan_rec", "group": "data_scan"}) == "data_scan"
    assert g({"id": "A.decode.op.kda_rec.128c", "family": "decode_op_window"}) == "decode_op"
    assert g({"id": "B.kda.op_pair.fused.32u", "family": "kda_op_pair"}) == "decode_op"
    assert g({"id": "B.prefill.talt.x", "family": "crr_talt"}) == "ccl"
    assert g({"id": "A.prefill.crr.x", "family": "ccl_ring_crr"}) == "ccl"
    assert g({"id": "A.prefill.wmj.x", "family": "dram_read_wm"}) == "dram_wm"
    assert g({"id": "B.prefill.ur.512", "family": "fused_small_op"}) == "prefill_op"
    assert g({"id": "A.qwen4.op.x", "family": "qwen4_op"}) == "qwen4"
    assert g({"id": "A.ccl.probe.matmul", "family": "matmul"}) == "other"
    cases = [{"id": "B.decode.x", "family": "decode_step", "type": "delta"},
             {"id": "A.prefill.y", "family": "dram_read_wm", "type": "abs"}]
    rows = [{"id": "B.decode.x", "family": "decode_step", "tag": "heldout", "type": "delta", "orrery": 9.0,
             "device": 10.0, "w": 2.0, "group": "above", "hit": True, "direction": True},
            {"id": "A.prefill.y", "family": "dram_read_wm", "tag": "heldout", "type": "abs", "log": 0.05}]
    text = "\n".join(B.side_tables(cases, [("x", rows, {"cpu_h": 1.0, "wall_h": 0.5})]))
    grp = text.split("by group")[1].split("cases that move")[0]
    assert "decode_step" in grp and "1/1(1)" in grp and "dram_wm" in grp and "0.0500(1)" in grp
    # the trend: an old history row (no machine / orrery_main) and a new one
    root = tmp_path
    (root / "runs" / "default_m1234abc").mkdir(parents=True)
    (root / "runs" / "default_m1234abc" / "run.json").write_text(json.dumps(
        {"label": "default_m1234abc", "timing": "default", "tree": "/r/trees/m1234abc/orrery", "mode": "exact"}))
    hdr = B.HIST_HDR.split("\t")[:-2]
    old = ["2026-12-04T16:36Z", "default_m1234abc", "1", "quick", "default", "", "/r/lib/liborrery_m1234abc_kb.so", "exact",
           "46", "1.26", "0.43", "33", "0.0784", "6/11", "10/11", "2/2", "0", "", "", ""]
    mac = ["2026-12-05T11:03Z", "mac_default", "8", "quick", "default", "", "/Users/x/orrery-kb4/build/liborrery.dylib",
           "exact", "40", "0.24", "0.10", "27", "0.0665", "5/11", "9/11", "2/2", "0", "", "", "0.0482"]
    (root / "history.tsv").write_text("\t".join(hdr) + "\n" + "\t".join(old) + "\n" + "\t".join(mac) + "\n")
    h = B.read_history(root)
    assert h[0]["machine"] == "linux" and h[0]["orrery_main"] == "1234abc"
    assert h[1]["machine"] == "mac" and h[1]["orrery_main"] == "orrery-kb4"
    assert B.label_main(root, "default_m1234abc") == "1234abc"


def test_scale_and_script():
    """A metric's "scale" multiplies it (a prefill wave's other layers from a 5-layer window); an arm's
    "script" (a wrapper under the root) enters its key only when given, so arms without one keep their keys."""
    out = {"progs": {"0": [[10, 0, 1350], [11, 1350, 4050], [12, 4050, 5400]],
                     "1": [[10, 0, 2700], [11, 2700, 5400], [12, 5400, 6750]]}}
    whole = {"kind": "span", "agg": "median"}
    lay = {"kind": "span", "from": 11, "to": 11, "agg": "median", "scale": 10}
    assert B.metric_value(out, whole) == pytest.approx(4.5)
    assert B.metric_value(out, lay) == pytest.approx(20.0)
    assert B.metric_value(out, {"kind": "sum", "of": [whole, lay]}) == pytest.approx(24.5)
    a = {"cap": "cap/x", "args": ["--threads", "4"], "env": {"WAVE_T": "1024"}}
    b = dict(a, script="wrap/orrery_step_wave.py")
    assert B.arm_key(a) != B.arm_key(b)
    assert B.arm_key(a) == B.arm_key(dict(a))


def test_spread_and_needs(tmp_path):
    """The opspread metric (an op's per-call spread over the chips), a spread case's score apart from abs /
    delta, and a case that needs a orrery feature skipped unless the label was run with it."""
    # 2 chips x 3 calls: chip 0 [1, 2, 3], chip 1 [3, 2, 1] -> call means 2, 2, 2; deviations chip 0 [-1, 0, 1],
    # chip 1 [1, 0, -1]: total sd sqrt(4 / 6), chip means 0 / 0 (fixed 0), call part = total
    out = {"progs": {"0": [], "1": []}, "ops": {"mhc_stream_write+x": [[1.0, 2.0, 3.0, 3.0, 2.0, 1.0], []]}}
    m = {"kind": "opspread", "match": "mhc_stream_write"}
    assert B.metric_value(out, m) == pytest.approx(math.sqrt(4 / 6))
    assert B.metric_value(out, dict(m, part="fixed")) == pytest.approx(0.0)
    assert B.metric_value(out, dict(m, part="total")) == pytest.approx(math.sqrt(4 / 6))
    # a fixed per-chip offset: chip 1 = chip 0 + 1 -> fixed 0.5, call part 0
    out2 = {"progs": {"0": [], "1": []}, "ops": {"k": [[1.0, 2.0, 2.0, 3.0], []]}}
    assert B.metric_value(out2, {"kind": "opspread", "match": "k", "part": "fixed"}) == pytest.approx(0.5)
    assert B.metric_value(out2, {"kind": "opspread", "match": "k"}) == pytest.approx(0.0)
    sc = B.score_spread(0.16, 1.2, 0.01)
    assert sc["w"] == pytest.approx(0.24) and not sc["hit"] and sc["log"] == pytest.approx(math.log(0.21 / 1.25))
    assert B.score_spread(1.1, 1.2, 0.01)["hit"]
    c = {"id": "S.x", "type": "spread", "family": "call_spread", "tag": "heldout", "subset": ["full"], "unit": "us",
         "source": "t", "device": {"value": 1.2, "spread": 0.05},
         "arms": {"a": {"cap": "cap/a", "metric": {"kind": "opspread", "match": "mhc_stream_write"}}}}
    B.check_case(c)
    with pytest.raises(SystemExit):
        B.check_case(dict(c, arms={"a": {"cap": "cap/a", "metric": {"kind": "span"}}}))
    j = {"id": "B.j", "type": "delta", "family": "jitter_price", "tag": "heldout", "subset": ["full"], "unit": "us",
         "source": "t", "needs": ["jitter"], "device": {"delta": -250.0, "spread": 30.0},
         "arms": {"a": {"cap": "cap/a", "env": {"ORRERY_JITTER": "1"}, "metric": {"kind": "span"}},
                  "b": {"cap": "cap/a", "metric": {"kind": "span"}}}}
    B.check_case(j)
    with pytest.raises(SystemExit):
        B.check_case(dict(j, needs="jitter"))
    lab = tmp_path / "runs" / "L"
    lab.mkdir(parents=True)
    (lab / "run.json").write_text(json.dumps({"mode": "exact"}))
    a = c["arms"]["a"]
    B.arm_out(tmp_path, "L", a).write_text(json.dumps(out))
    rows = B.score_cases([c, j], tmp_path, "L")
    assert rows[1].get("skipped") == "needs jitter"
    assert rows[0]["orrery"] == pytest.approx(math.sqrt(4 / 6)) and rows[0]["hit"] is False
    lines, summ = B.board(rows)
    assert summ["heldout_abs_n"] == 0 and summ["heldout_above"] == "0/0" and summ["heldout_spread"].startswith("0/1")
    assert any("spread n 1" in x for x in lines) and "1 cases skipped" in lines[-1]
    assert any("sprd" in x for x in B.case_lines(rows)) and any("needs jitter" in x for x in B.case_lines(rows))
    side = B.side_tables([c, j], [("L", rows, {"mode": "exact"})])
    assert any(x.startswith("spread cases") for x in side)
