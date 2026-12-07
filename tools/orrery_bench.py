"""orrery's accuracy benchmark: device answers with their spread, re-run and scored for a chosen orrery build.

A manifest lists cases: each is one value measured on the device (an op's time, a whole step, the difference a change
made) with the device's own spread, and the orrery runs ("arms") that reproduce it from captures. A label names one
orrery configuration (a tree, an engine lib, a timing set and a mode, kept in ROOT/runs/LABEL/run.json): `run`
simulates the chosen cases' arms under a label, `score` scores them against the device, the other commands compare
labels.

    python3 tools/orrery_bench.py list   [--manifest M] [--subset quick|full] [--tag heldout|fit|decision]
    python3 tools/orrery_bench.py run    --label L [--timing default|FILE.json] [--timing-set K=V,..] [--tree T] [--lib L]
                                         [--subset quick] [--cases ID,..] [--jobs 2] [--root R] [--dry-run]
                                         [--mode exact|approx] [--members 3]
    python3 tools/orrery_bench.py score  --label L [--subset quick] [--cases ID,..] [--root R] [--history]
                                         [--vs LABEL]   each case against another label's run (e.g. approx vs exact)
    python3 tools/orrery_bench.py fit    --label L      the calibration suite under the label's timing (below)
    python3 tools/orrery_bench.py table  [--root R]                      the history file, one line a scored run
    python3 tools/orrery_bench.py side   --labels L1,L2,.. [--names N1,..] [--subset quick] [--cases ID,..]
                                         several labels on the same cases side by side: the held-out summary, each
                                         family, each group, the cases whose verdict differs (e.g. to choose between
                                         timing sets)
    python3 tools/orrery_bench.py trend  [--labels L1,..] [--names N1,..] [--timings T1,..] [--subset full]
                                         the history over time by timing set and orrery main (machine, mode), and the
                                         labels re-scored on the cases they all have
    python3 tools/orrery_bench.py check  CASE.json|DIR [--root R]        a new case (or a dir of them): fields,
                                         captures under the root, ids not in the manifest yet

Files: --manifest (default bench/manifest.json, which you write: see bench/README.md) is the case list. --root (default the repository, env
ORRERY_BENCH_ROOT) holds the captures the cases name by relative path, ROOT/runs/LABEL/ (an arm's output JSON, its log and
.meta.json (exit code, wall and CPU time); run.json; score_*.json) and ROOT/history.tsv (one line a `score --history`).

The manifest is {"version": N, "cases": [case, ..]}. A case's fields:
  "id"      unique; its second dot-separated word names the domain (e.g. "B.decode.x": decode), see case_group
  "type"    abs / delta / spread / yardstick (below)
  "family"  a set of like cases (a row of the board)
  "tag"     heldout (not used to fit any timing value: the headline numbers), fit (a calibration bench) or decision
            (a yardstick case)
  "subset"  the subsets the case belongs to (e.g. ["quick", "full"]), chosen with --subset
  "unit"    the device value's unit (us for times)
  "device"  the device's answer: "value" (abs / spread) or "delta" (delta), and "spread" (one sigma: the se of paired
            repeats, or half the range of re-runs); a yardstick's is described below
  "arms"    {name: arm}: "a" for abs / spread, "a" and "b" for delta (the delta is b - a), one arm a replay for a
            yardstick
  "source"  where the device answer comes from (free text)
  optional: "floor" (a delta's band floor, in the case's unit, default 0), "group" (its side-table group, one of
            GROUPS), "needs", "modes", "approx" (below), "lane": "short" (with "short_slots" / "short_cpu": the arms'
            env carries ORRERY_LANE / ORRERY_SHORT_SLOTS / ORRERY_SHORT_CPU, for a slot wrapper's short lane)
An arm: "cap" (a capture dir, relative to the root unless absolute), "args" (orrery_step.py's arguments but --out; an
argument starting with cap/, m/, sys/ or dev/ is a path under the root), "script" (optional: a wrapper under the root
run instead of the tree's tools/orrery_step.py, same arguments), "env" (extra env: ORRERY_TIMING_SET here is put before
the run's), "metric" (how the value is read from the --out JSON, below). Cases whose arms have the same capture,
arguments, env and script share that arm's run.

Case types and their scores:
  type "abs":   one arm; the device's value of the case's metric (and its spread). Error = ln(orrery / device); "in
                band" when |orrery - device| <= 2 s.
  type "delta": two arms a, b; the device's b - a (and its spread). Scored by THE RULE below.
  type "spread": one arm a; the device's per-call spread of an op ("value": an sd in us, read by the metric
                "opspread") and the uncertainty of that sd ("spread", e.g. half the range over processes). Scored apart
                from abs / delta (never in their summary): r = ln((orrery + 0.05) / (device + 0.05)) (0.05 us keeps a
                zero orrery spread finite) and "in band" when |orrery - device| <= max(2 s, 0.2 device). orrery has no
                per-call jitter of its own; its deterministic spread is scored as it is.
  type "yardstick" (tag decision): one whole-step capture run once per device replay's routing (arms r0, r1, ..),
                scored by bench/kd64.py against the device's replays ("device": the capture the replays align to
                "cap", the device's per-program times "classic" (one clock), "sessions" {arm: session}): the
                device-time-weighted mean |log(orrery / device)| by kind / shape / program / (program, chip).

THE RULE (delta cases):
  s = the device's own spread of the delta (one sigma: the se of paired repeats, or half the range of re-runs),
  w = max(2 s, 0.2 |device delta|, floor), floor from the case (default 0, in the case's unit);
  hit   when |orrery delta - device delta| <= w;
  group "above" when |device delta| > 2 s (the device saw the change), else "within" (the device's own spread hides
  it). The two groups' hit rates are always reported apart. A direction hit (same sign) is shown for the "above" group.
The board (`score`) has a line a family and tag (abs n, mean |log|, mean log, above-spread hits and directions,
within-spread hits) and a held-out summary: the held-out abs cases' mean |log| (also as the families' means averaged,
each family once), the above / within hit counts and the cases with errors.

A case may say "needs": orrery features it needs that orrery may not have (e.g. ["jitter"]: a per-call jitter
mechanism, off by default). Such a case is run only by `run --needs` naming them all (the label's run.json keeps the
names) and scored only for such a label; otherwise its row says "skipped (needs ...)" and is not counted.
The fit row (the calibration suite, tools/orrery_calib.py eval, under the label's timing and set) comes from
    python3 tools/orrery_bench.py fit --label L        (runs/L/fit.json; score then prints it with the label's rows)

Modes (run --mode; a label is one mode):
  exact   every arm a orrery_step.py run (the exact mode), as above.
  approx  a case with an "approx" field ({"users": "32" | "128" | "8" | "64" | "any", "routing": "syn" | "real"}, the
          decode form of its whole-step captures as tools/orrery_pair.py takes them; optional "members" and "extra")
          runs through orrery's approximate mode: tools/orrery_pair.py on its arms (a and b; an abs case a against
          itself), --members N (default 3) members, the members' runs in runs/LABEL/apxwork. The value is the step
          itself, not the arm's metric: an abs case the members' mean step of a (orrery_pair's a_ms), a delta case the
          members' mean b - a (diff_us); the members' standard error is shown. Cases without the field (single ops,
          collectives: nothing to sample) run exactly as in the exact mode, so a timing set given to the label (e.g. a
          switch meant for the approximate mode) still reaches them; each row says which mode gave it. A case with
          "modes" (e.g. ["exact"]) is skipped in the other modes (not run, its row says so, not counted): per-op values
          read from a whole step's exact run have nothing to read in an approximate run.
          --env K=V,..: env for every arm of the label (e.g. ORRERY_RING_ENV_SOURCE=1), kept in run.json.
          --approx-set K=V,.. / --approx-extra "ARGS": a timing set and orrery_pair --extra arguments for the
          approximate runs ONLY (e.g. a switch meant for the approximate mode, or "--rounds 4"); the label's exact
          runs (single ops, collectives, exact-only cases) take --timing-set alone, so with --reuse <the exact label>
          they are that label's runs and the row compares the approximate mode with exact.
Metrics (times in us; programs are [enqueue, go, end] cycles at 1,350 MHz in the JSON's "progs"):
  {"kind": "span", "from": n0, "to": n1}   first go at enqueue >= n0 .. last end at enqueue <= n1 (both optional)
  {"kind": "prog", "enq": n}               one program's end - go ("nth": i instead: the chip's i-th enqueue)
  {"kind": "ringmin", "nth": i, "rows": [[id, ..], ..]}  the i-th enqueue's time, each row's (ring's) shortest chip,
                                           the median over the rows (as the collective benches read a ring's time)
  {"kind": "progs", "enqs": [n, ..]}       the programs' end - go summed ("stat": "mean": their mean)
  {"kind": "op", "match": "text"}          the op kinds (the JSON's "ops") whose name holds the text ("name": the
                                           kind's name exactly, cut at 60 as the JSON keeps it), "calls": [i, ..] the
                                           i-th programs of the kind a chip (default all): summed a chip ("stat": "mean":
                                           their mean), then "agg" over the chips (default mean here)
  {"kind": "opspread", "match": "text", "part": "call"}  (the spread cases) an op kind's per-call spread over the
                                           chips: each call's duration minus the chips' mean of that call, then "total"
                                           the population sd of all those deviations, "fixed" the sd of each chip's mean
                                           deviation, "call" (default) the sd once each chip's mean is taken out;
                                           "name" / "calls" / "chips" as for "op" (no "agg")
  {"kind": "sum", "of": [metric, ..]}      the metrics summed
  "scale": x on any metric multiplies its value (e.g. a prefill wave's other layers estimated from a 5-layer window)
  {"kind": "const", "us": x}               a constant (inside a sum: e.g. the host's dispatch gap a program, when the
                                           device's value is a host-timed call and orrery gives program times)
and "chips" (list of device ids, default all the run's chips) with "agg" over the chips: max (default), median, mean.

Runs: every arm and approximate run is timed by ORRERY_BENCH_TIME (default /usr/bin/time, GNU time's -f). When env
ORRERY_BENCH_SLOT names a slot wrapper script (bash SLOT CMD..: it runs CMD once the machine has a free slot, so that heavy
runs do not overcommit it), each arm runs through it and an approximate run passes it to orrery_pair (--slot) for its
engine runs; run --jobs arms at once. --py (env ORRERY_BENCH_PY, default this Python) runs the tools.

Pure Python 3 (no numpy) except a yardstick case's scorer bench/kd64.py, which imports orrery (numpy).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as _dt
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

CLK_MHZ = 1350.0
HERE = Path(__file__).resolve().parents[1]
DEF_MANIFEST = HERE / "bench" / "manifest.json"
DEF_ROOT = Path(os.environ.get("ORRERY_BENCH_ROOT", str(HERE)))
DEF_PY = os.environ.get("ORRERY_BENCH_PY", sys.executable)
SLOT = os.environ.get("ORRERY_BENCH_SLOT", "")  # a slot wrapper script (bash SLOT CMD..), '' for none
# (GNU time's -f; on a machine without it, e.g. macOS, a stand-in that takes "-f FMT CMD.." and prints the same
# "ORRERY TIME peak_rss_kb .. user_s .. wall_s .." line)
TIME = os.environ.get("ORRERY_BENCH_TIME", "/usr/bin/time")
ROOT_REL = ("cap/", "m/", "sys/", "dev/")  # an arm's argument starting so is a path under the bench root (--drisc files,
# the yardstick's --fill-l1-from routes)
APX_MEMBERS = 3  # the approximate mode's members a case (orrery_screen's own default for the decode forms)


# ---------------------------------------------------------------- manifest

def load_manifest(path: Path) -> dict:
    m = json.loads(Path(path).read_text())
    ids = [c["id"] for c in m["cases"]]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit(f"manifest: duplicate case ids {sorted(dup)}")
    for c in m["cases"]:
        check_case(c)
    return m


def check_case(c: dict) -> None:
    need = {"id", "type", "family", "tag", "subset", "unit", "arms", "device", "source"}
    miss = need - set(c)
    if miss:
        raise SystemExit(f"case {c.get('id')}: missing {sorted(miss)}")
    if c["type"] not in ("abs", "delta", "yardstick", "spread"):
        raise SystemExit(f"case {c['id']}: type {c['type']}")
    if c["tag"] not in ("heldout", "fit", "decision"):
        raise SystemExit(f"case {c['id']}: tag {c['tag']}")
    d = c["device"]
    if c["type"] == "yardstick":
        if c["tag"] != "decision" or not c["arms"] or not all(k in d for k in ("cap", "classic", "sessions")) \
                or sorted(d["sessions"]) != sorted(c["arms"]):
            raise SystemExit(f"case {c['id']}: a yardstick is tagged decision, its device names cap, classic and "
                             f"a session per arm")
        return
    want = ["a"] if c["type"] in ("abs", "spread") else ["a", "b"]
    if sorted(c["arms"]) != want:
        raise SystemExit(f"case {c['id']}: arms {sorted(c['arms'])}, want {want}")
    key = "delta" if c["type"] == "delta" else "value"
    if key not in d or "spread" not in d:
        raise SystemExit(f"case {c['id']}: device needs {key} and spread")
    for a in c["arms"].values():
        if "cap" not in a or "metric" not in a:
            raise SystemExit(f"case {c['id']}: an arm needs cap and metric")
    if c.get("group") is not None and c["group"] not in GROUPS:
        raise SystemExit(f"case {c['id']}: group one of {', '.join(GROUPS)}")
    nd = c.get("needs")
    if nd is not None and (not isinstance(nd, list) or not nd or not all(isinstance(x, str) and x for x in nd)):
        raise SystemExit(f"case {c['id']}: needs a non-empty list of feature names")
    if c["type"] == "spread" and c["arms"]["a"]["metric"].get("kind") != "opspread":
        raise SystemExit(f"case {c['id']}: a spread case reads an opspread metric")
    md = c.get("modes")
    if md is not None and (not isinstance(md, list) or not md or any(x not in ("exact", "approx") for x in md)):
        raise SystemExit(f"case {c['id']}: modes a non-empty list of exact / approx")
    ap = c.get("approx")
    if ap is not None:
        if not isinstance(ap, dict) or ap.get("users") not in ("8", "32", "64", "128", "any") \
                or ap.get("routing") not in ("syn", "real"):
            raise SystemExit(f"case {c['id']}: approx needs users (8 / 32 / 64 / 128 / any) and routing (syn / real)")
        if "members" in ap and not (isinstance(ap["members"], int) and ap["members"] > 0):
            raise SystemExit(f"case {c['id']}: approx members a positive integer")
        if c["unit"] != "us":
            raise SystemExit(f"case {c['id']}: an approx case's unit is us (the approximate step is read in us)")
        envs = {json.dumps(a.get("env", {}), sort_keys=True) for a in c["arms"].values()}
        if len(envs) > 1:
            raise SystemExit(f"case {c['id']}: an approx case's arms need the same env (one orrery_pair run)")


def select(m: dict, subset: str | None, cases: str | None, tag: str | None = None) -> list[dict]:
    out = []
    want = {x for x in (cases or "").split(",") if x}
    for c in m["cases"]:
        if want and c["id"] not in want:
            continue
        if not want and subset and subset not in c["subset"]:
            continue
        if tag and c["tag"] != tag:
            continue
        out.append(c)
    if want - {c["id"] for c in out}:
        raise SystemExit(f"unknown cases {sorted(want - {c['id'] for c in out})}")
    return out


# ---------------------------------------------------------------- metrics

def _agg(vals: list[float], how: str) -> float:
    if not vals:
        raise ValueError("no value (no chip ran the programs)")
    if how == "max":
        return max(vals)
    if how == "median":
        return statistics.median(vals)
    if how == "mean":
        return sum(vals) / len(vals)
    raise ValueError(f"agg {how}")


def metric_value(out: dict, metric: dict) -> float:
    """The arm's value (us) from a orrery_step.py --out JSON; "scale" (any kind) multiplies it, e.g. one
    layer's span counted for the wave's other layers of the same kind (the prefill waves' 5-layer windows)."""
    if "scale" in metric:
        return float(metric["scale"]) * metric_value(out, {k: v for k, v in metric.items() if k != "scale"})
    kind = metric["kind"]
    how = metric.get("agg", "max")
    if kind == "const":
        return float(metric["us"])
    if kind == "sum":
        return sum(metric_value(out, m) for m in metric["of"])
    if kind == "opspread":
        return op_spread(out, metric)
    if kind == "op":
        order = list(out["progs"])  # the chips in the order orrery_step.py appended the ops' times
        nch = len(order)
        names = [n for n in out["ops"] if (n == metric["name"][:60] if "name" in metric else metric["match"] in n)]
        if not names:
            raise ValueError(f"no op kind {metric.get('name', metric.get('match'))!r}")
        idx = [order.index(str(c)) for c in metric["chips"]] if metric.get("chips") else range(nch)
        per_chip = [0.0] * nch
        for n in names:
            t = out["ops"][n][0]
            if len(t) % nch:
                raise ValueError(f"op kind {n!r}: {len(t)} programs over {nch} chips")
            per = len(t) // nch
            calls = metric.get("calls", list(range(per)))
            for c in range(nch):
                xs = [t[c * per + i] for i in calls]
                per_chip[c] += sum(xs) / len(xs) if metric.get("stat", "sum") == "mean" else sum(xs)
        return _agg([per_chip[c] for c in idx], metric.get("agg", "mean"))
    progs = out["progs"]
    if kind == "ringmin":
        # as the collective benches read a ring's time: each ring's (mesh row's) shortest chip, the median over rings
        def dur(ch):
            ps = progs[str(ch)]
            enq = sorted({p[0] for p in ps})[metric["nth"]]
            p = [q for q in ps if q[0] == enq][-1]
            return (p[2] - p[1]) / CLK_MHZ
        return statistics.median(min(dur(c) for c in row if str(c) in progs) for row in metric["rows"])
    chips = [str(x) for x in metric.get("chips", [])] or sorted(progs, key=lambda x: int(x))
    vals = []
    for ch in chips:
        ps = progs.get(ch) or []
        if not ps:
            continue
        if kind == "span":
            lo = metric.get("from", -1)
            hi = metric.get("to", 1 << 60)
            sel = [p for p in ps if lo <= p[0] <= hi]
            if not sel:
                continue
            vals.append((max(p[2] for p in sel) - min(p[1] for p in sel)) / CLK_MHZ)
        elif kind == "prog":
            enq = sorted({p[0] for p in ps})[metric["nth"]] if "nth" in metric else metric["enq"]
            sel = [p for p in ps if p[0] == enq]
            if sel:
                vals.append((sel[-1][2] - sel[-1][1]) / CLK_MHZ)
        elif kind == "progs":
            want = set(metric["enqs"])
            sel = [p for p in ps if p[0] in want]
            if len({p[0] for p in sel}) == len(want):
                tot = sum(p[2] - p[1] for p in sel) / CLK_MHZ
                vals.append(tot / len(sel) if metric.get("stat", "sum") == "mean" else tot)
        else:
            raise ValueError(f"metric kind {kind}")
    return _agg(vals, how)


def op_spread(out: dict, metric: dict) -> float:
    """The opspread metric (module docstring): an op kind's per-call spread over the chips, from the JSON's "ops"."""
    order = list(out["progs"])
    nch = len(order)
    names = [n for n in out["ops"] if (n == metric["name"][:60] if "name" in metric else metric["match"] in n)]
    if len(names) != 1:
        raise ValueError(f"opspread: {len(names)} op kinds match {metric.get('name', metric.get('match'))!r} (want 1)")
    t = out["ops"][names[0]][0]
    if len(t) % nch:
        raise ValueError(f"op kind {names[0]!r}: {len(t)} programs over {nch} chips")
    per = len(t) // nch
    calls = metric.get("calls", list(range(per)))
    idx = [order.index(str(c)) for c in metric["chips"]] if metric.get("chips") else list(range(nch))
    if len(calls) < 2 or len(idx) < 2:
        raise ValueError("opspread: needs 2 calls and 2 chips at least")
    dev = []  # dev[i][k]: call i, chip k: the duration minus the chips' mean of that call
    for i in calls:
        v = [t[c * per + i] for c in idx]
        m = sum(v) / len(v)
        dev.append([x - m for x in v])
    part = metric.get("part", "call")
    if part == "total":
        return statistics.pstdev([x for r in dev for x in r])
    chm = [sum(r[k] for r in dev) / len(dev) for k in range(len(idx))]
    if part == "fixed":
        return statistics.pstdev(chm)
    if part == "call":
        return statistics.pstdev([r[k] - chm[k] for r in dev for k in range(len(idx))])
    raise ValueError(f"opspread part {part}")


# ---------------------------------------------------------------- scoring

def score_delta(k_delta: float, d_delta: float, spread: float, floor: float = 0.0) -> dict:
    """THE RULE (module docstring)."""
    w = max(2.0 * spread, 0.2 * abs(d_delta), floor)
    group = "above" if abs(d_delta) > 2.0 * spread else "within"
    hit = abs(k_delta - d_delta) <= w
    direction = None
    if group == "above":
        direction = (k_delta > 0) == (d_delta > 0) and k_delta != 0
    return {"w": w, "group": group, "hit": hit, "direction": direction}


def score_abs(k: float, d: float, spread: float) -> dict:
    return {"log": math.log(k / d), "in_band": abs(k - d) <= max(2.0 * spread, 0.0)}


SPREAD_FLOOR = 0.05  # us: a spread case's log ratio floor (a zero orrery spread scores finitely)


def score_spread(k: float, d: float, spread: float) -> dict:
    """A spread case (module docstring): the log ratio with the floor and the band max(2 s, 0.2 device)."""
    w = max(2.0 * spread, 0.2 * abs(d))
    return {"log": math.log((k + SPREAD_FLOOR) / (d + SPREAD_FLOOR)), "w": w, "hit": abs(k - d) <= w}


def arm_key(arm: dict) -> str:
    """One run of orrery a distinct (capture, arguments, env): cases sharing an arm share its run."""
    import hashlib
    key = {"cap": arm["cap"], "args": [str(x) for x in arm.get("args", [])], "env": arm.get("env", {})}
    if arm.get("script"):  # (only an arm with a wrapper script names it: arms without one keep their keys)
        key["script"] = arm["script"]
    k = json.dumps(key, sort_keys=True)
    return f"{Path(arm['cap']).name}_{hashlib.sha1(k.encode()).hexdigest()[:10]}"


def arm_out(root: Path, label: str, arm: dict) -> Path:
    return root / "runs" / label / f"{arm_key(arm)}.json"


def run_info(root: Path, label: str) -> dict:
    p = root / "runs" / label / "run.json"
    return json.loads(p.read_text()) if p.exists() else {}


def apx_spec(c: dict) -> dict | None:
    """The approximate run a case needs in the approx mode (None: the case runs exactly): orrery_pair on (a, b), an abs
    case's a against itself."""
    ap = c.get("approx")
    if not ap:
        return None
    a = c["arms"]["a"]
    b = c["arms"].get("b", a)
    sp = {"a": a["cap"], "b": b["cap"], "users": ap["users"], "routing": ap["routing"],
          "extra": ap.get("extra", ""), "env": a.get("env", {})}
    if ap.get("members"):  # (a 1-chip step: orrery_screen's members are the same run, so one)
        sp["members"] = ap["members"]
    return sp


def apx_key(spec: dict, members: int) -> str:
    import hashlib
    k = json.dumps({**spec, "members": spec.get("members", members)}, sort_keys=True)
    return f"apx_{Path(spec['a']).name}__{Path(spec['b']).name}_{hashlib.sha1(k.encode()).hexdigest()[:10]}"


def apx_out(root: Path, label: str, spec: dict, members: int) -> Path:
    return root / "runs" / label / f"{apx_key(spec, members)}.json"


def apx_sources(c: dict, pool: list[dict]) -> list[dict]:
    """The approximate runs that give a case's value, in order of preference: its own; for an abs case also any pair
    whose arm a is the case's arm (the same capture, form and env: orrery_pair's a_ms is that arm's step)."""
    spec = apx_spec(c)
    out = [spec]
    if c["type"] == "abs":
        for o in pool:
            so = apx_spec(o) if o["type"] == "delta" else None
            if so and all(so[k] == spec[k] for k in ("a", "users", "routing", "extra", "env")) and so not in out:
                out.append(so)
    return out


def case_value(c: dict, root: Path, label: str, pool: list[dict] | None = None) -> dict:
    """The case's orrery value(s) under the label's mode: {"mode", "orrery", and for a delta "ka", "kb"; "se" (the
    approximate members' standard error, us) when the approximate mode gave it}. Raises when a run is missing."""
    info = run_info(root, label)
    if info.get("mode") == "approx" and apx_spec(c):
        p = case_outs(root, label, c, pool)[0]
        if not p.exists():
            raise FileNotFoundError(str(p))
        j = json.loads(p.read_text())
        ka = j["a_ms"] * 1e3
        if c["type"] == "abs":
            return {"mode": "approx", "orrery": ka, "se": None, "members": len(j.get("members", []))}
        se = j.get("se_us")
        se = None if se is None or se != se else se  # (one member: no standard error)
        return {"mode": "approx", "orrery": j["diff_us"], "ka": ka, "kb": ka + j["diff_us"], "se": se,
                "members": len(j.get("members", []))}
    vals = {}
    for an, a in c["arms"].items():
        p = arm_out(root, label, a)
        if not p.exists():
            raise FileNotFoundError(str(p))
        vals[an] = metric_value(json.loads(p.read_text()), a["metric"])
    if c["type"] in ("abs", "spread"):
        return {"mode": "exact", "orrery": vals["a"]}
    return {"mode": "exact", "orrery": vals["b"] - vals["a"], "ka": vals["a"], "kb": vals["b"]}


def kd64_path() -> Path:
    here = Path(__file__).resolve().parent / "kd64.py"  # (a copy of the bench with kd64.py beside this file)
    return here if here.exists() else HERE / "bench" / "kd64.py"


def yard_value(c: dict, root: Path, label: str) -> dict:
    """A yardstick case's score (bench/kd64.py, the label's tree on PYTHONPATH for its orrery_calib_step): the
    replays' runs joined against the device's sessions, one clock."""
    runs = []
    for an in sorted(c["arms"]):
        p = arm_out(root, label, c["arms"][an])
        if not p.exists():
            raise FileNotFoundError(str(p))
        runs.append(str(p))
    d = c["device"]
    rp = lambda x: str(x if Path(x).is_absolute() else root / x)  # noqa: E731
    tree = run_info(root, label).get("tree") or str(HERE)
    py = DEF_PY if Path(DEF_PY).exists() else sys.executable  # (its imports reach orrery: numpy)
    cmd = [py, str(kd64_path()), "--cap", rp(d["cap"]), "--classic", rp(d["classic"]),
           "--sessions", ",".join(str(d["sessions"][an]) for an in sorted(c["arms"])), "+".join(runs)]
    pr = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": tree}, check=False)
    if pr.returncode:
        raise ValueError(f"kd64: {(pr.stdout + pr.stderr)[-300:]}")
    f = pr.stdout.strip().splitlines()[-1].split()
    # run progs dev_ms orrery_ms opsum kind shape prog chip
    return {"mode": "exact", "progs": int(f[1]), "dev_ms": float(f[2]), "orrery_ms": float(f[3]), "opsum": float(f[4]),
            "kind": float(f[5]), "shape": float(f[6]), "program": float(f[7]), "chip": float(f[8])}


def score_cases(cases: list[dict], root: Path, label: str, pool: list[dict] | None = None) -> list[dict]:
    rows = []
    for c in cases:
        r = {"id": c["id"], "type": c["type"], "family": c["family"], "tag": c["tag"], "unit": c["unit"]}
        info = run_info(root, label)
        lmode = info.get("mode", "exact")
        if lmode not in c.get("modes", [lmode]):
            r["skipped"] = lmode
            rows.append(r)
            continue
        miss = [x for x in c.get("needs", []) if x not in info.get("needs", [])]
        if miss:
            r["skipped"] = "needs " + ",".join(miss)
            rows.append(r)
            continue
        if c["type"] == "yardstick":
            try:
                r.update(yard_value(c, root, label))
            except (FileNotFoundError, ValueError, IndexError) as e:
                r["error"] = f"{type(e).__name__}: {e}"
            rows.append(r)
            continue
        try:
            v = case_value(c, root, label, pool or cases)
            d = c["device"]
            r.update(v)
            if c["type"] == "abs":
                r.update(device=d["value"], spread=d["spread"], **score_abs(v["orrery"], d["value"], d["spread"]))
            elif c["type"] == "spread":
                r.update(device=d["value"], spread=d["spread"], **score_spread(v["orrery"], d["value"], d["spread"]))
            else:
                r.update(device=d["delta"], spread=d["spread"],
                         **score_delta(v["orrery"], d["delta"], d["spread"], c.get("floor", 0.0)))
        except (FileNotFoundError, ValueError, KeyError) as e:
            r["error"] = f"{type(e).__name__}: {e}"
        rows.append(r)
    return rows


def compare_rows(rows: list[dict], ref: list[dict], cases: list[dict]) -> tuple[list[str], dict]:
    """Each case against another label's value (e.g. the approximate mode against the exact): abs ln(this / ref),
    delta this - ref and whether it is within the case's band w (THE RULE's w from the device's delta and spread)."""
    by = {r["id"]: r for r in ref}
    lines = [f"{'family':28s} {'tag':8s} {'abs n':>5s} {'mean|ln(x/ref)|':>16s} {'max':>8s}  {'delta n':>7s} "
             f"{'within w':>8s} {'mean|d-dref|':>12s}"]
    per = []
    for r in rows:
        q = by.get(r["id"])
        if "error" in r or "skipped" in r or q is None or "error" in q or "skipped" in q or r["type"] == "yardstick":
            continue
        e = {"id": r["id"], "family": r["family"], "tag": r["tag"], "type": r["type"], "mode": r.get("mode"),
             "ref_mode": q.get("mode")}
        if r["type"] == "abs":
            e["log"] = math.log(r["orrery"] / q["orrery"])
        elif r["type"] == "spread":
            e["log"] = math.log((r["orrery"] + SPREAD_FLOOR) / (q["orrery"] + SPREAD_FLOOR))
        else:
            e["diff"] = r["orrery"] - q["orrery"]
            e["within"] = abs(e["diff"]) <= r["w"]
        per.append(e)
    summ = {"n": len(per), "changed": sum(1 for e in per if e.get("log", e.get("diff")) != 0)}
    for tag in ("heldout", "fit", "decision"):
        for f in sorted({e["family"] for e in per}):
            ee = [e for e in per if e["family"] == f and e["tag"] == tag]
            if not ee:
                continue
            ab = [e for e in ee if e["type"] in ("abs", "spread")]
            dl = [e for e in ee if e["type"] == "delta"]
            ml = f"{sum(abs(e['log']) for e in ab) / len(ab):.4f}" if ab else "-"
            mx = f"{max((e['log'] for e in ab), key=abs):+.4f}" if ab else "-"
            wi = f"{sum(e['within'] for e in dl)}/{len(dl)}" if dl else "-"
            md = f"{sum(abs(e['diff']) for e in dl) / len(dl):.2f}" if dl else "-"
            lines.append(f"{f:28s} {tag:8s} {len(ab):5d} {ml:>16s} {mx:>8s}  {len(dl):7d} {wi:>8s} {md:>12s}")
    modes = sorted({(e["mode"], e["ref_mode"]) for e in per})
    lines.append(f"compared {summ['n']} cases ({', '.join(f'{m} vs {q}' for m, q in modes)}); "
                 f"{summ['changed']} differ from the reference")
    return lines, {"per": per, **summ}


def board(rows: list[dict]) -> tuple[list[str], dict]:
    """The scoreboard lines and the summary (for the history line)."""
    lines = []
    summ = {}
    fams = sorted({r["family"] for r in rows})
    lines.append(f"{'family':28s} {'tag':8s} {'abs n':>5s} {'mean|log|':>9s} {'mean log':>9s}  "
                 f"{'above hit':>9s} {'dir':>5s}  {'within hit':>10s}")
    tot = {"abs_n": 0, "abs_sum": 0.0, "ab_n": 0, "ab_hit": 0, "ab_dir": 0, "wi_n": 0, "wi_hit": 0, "err": 0,
           "fam_means": []}
    for tag in ("heldout", "fit", "decision"):
        for f in fams:
            rr = [r for r in rows if r["family"] == f and r["tag"] == tag and "error" not in r and "skipped" not in r]
            yy = [r for r in rr if r["type"] == "yardstick"]
            for r in yy:  # (a yardstick case: its own four numbers)
                lines.append(f"{f:28s} {tag:8s} kind / shape / program / chip {r['kind']:.4f} / {r['shape']:.4f} / "
                             f"{r['program']:.4f} / {r['chip']:.4f} (op sum orrery / device {r['opsum']:.4f})")
                summ["decision"] = f"{r['kind']:.4f}/{r['shape']:.4f}/{r['program']:.4f}/{r['chip']:.4f}"
            sp = [r for r in rr if r["type"] == "spread"]
            if sp:  # (the spread cases, apart from abs / delta)
                lines.append(f"{f:28s} {tag:8s} spread n {len(sp)}: mean|ln r| "
                             f"{sum(abs(r['log']) for r in sp) / len(sp):.4f}, mean ln r "
                             f"{sum(r['log'] for r in sp) / len(sp):+.4f}, in band {sum(r['hit'] for r in sp)}/{len(sp)}")
                if tag == "heldout":
                    tot.setdefault("sp", []).extend(sp)
            rr = [r for r in rr if r["type"] not in ("yardstick", "spread")]
            if not rr:
                continue
            ab = [r for r in rr if r["type"] == "abs"]
            ad = [r for r in rr if r["type"] == "delta" and r["group"] == "above"]
            wi = [r for r in rr if r["type"] == "delta" and r["group"] == "within"]
            ml = f"{sum(abs(r['log']) for r in ab) / len(ab):.4f}" if ab else "-"
            sl = f"{sum(r['log'] for r in ab) / len(ab):+.4f}" if ab else "-"
            ah = f"{sum(1 for r in ad if r['hit'])}/{len(ad)}" if ad else "-"
            adr = f"{sum(1 for r in ad if r['direction'])}/{len(ad)}" if ad else "-"
            wh = f"{sum(1 for r in wi if r['hit'])}/{len(wi)}" if wi else "-"
            lines.append(f"{f:28s} {tag:8s} {len(ab):5d} {ml:>9s} {sl:>9s}  {ah:>9s} {adr:>5s}  {wh:>10s}")
            if tag == "heldout":
                tot["abs_n"] += len(ab)
                tot["abs_sum"] += sum(abs(r["log"]) for r in ab)
                if ab:
                    tot["fam_means"].append(sum(abs(r["log"]) for r in ab) / len(ab))
                tot["ab_n"] += len(ad)
                tot["ab_hit"] += sum(r["hit"] for r in ad)
                tot["ab_dir"] += sum(1 for r in ad if r["direction"])
                tot["wi_n"] += len(wi)
                tot["wi_hit"] += sum(r["hit"] for r in wi)
    tot["err"] = sum(1 for r in rows if "error" in r)
    nskip = sum(1 for r in rows if "skipped" in r)
    summ = {**summ,
        "heldout_abs_n": tot["abs_n"],
        "heldout_abs_mean_log": round(tot["abs_sum"] / tot["abs_n"], 4) if tot["abs_n"] else None,
        # (the families' means averaged, each family once: cases grow unevenly by family, e.g. 21 ring
        # reduce-scatter arms from two benches, and the plain mean follows whichever family has the most cases)
        "heldout_abs_family_mean": round(sum(tot["fam_means"]) / len(tot["fam_means"]), 4) if tot["fam_means"] else None,
        "heldout_above": f"{tot['ab_hit']}/{tot['ab_n']}",
        "heldout_above_dir": f"{tot['ab_dir']}/{tot['ab_n']}",
        "heldout_within": f"{tot['wi_hit']}/{tot['wi_n']}",
        "errors": tot["err"],
    }
    sp = tot.get("sp", [])
    if sp:
        summ["heldout_spread"] = (f"{sum(r['hit'] for r in sp)}/{len(sp)} in band, mean|ln r| "
                                  f"{sum(abs(r['log']) for r in sp) / len(sp):.3f}")
        lines.append(f"held-out spread cases (per-call sd; never in the abs / delta numbers): {summ['heldout_spread']}")
    lines.append(f"held-out: abs n {summ['heldout_abs_n']} mean|log| {summ['heldout_abs_mean_log']} (by family "
                 f"{summ['heldout_abs_family_mean']}); "
                 f"deltas above the device's spread {summ['heldout_above']} (direction {summ['heldout_above_dir']}), "
                 f"within it {summ['heldout_within']}; cases with errors {tot['err']}"
                 + (f"; {nskip} cases skipped (not in this mode, or needing a feature the label lacks)"
                    if nskip else ""))
    return lines, summ


def case_lines(rows: list[dict]) -> list[str]:
    out = []
    for r in rows:
        if "error" in r:
            out.append(f"  {r['id']:40s} ERROR {r['error'][:110]}")
        elif "skipped" in r:
            out.append(f"  {r['id']:40s} skip  ({r['skipped'] if r['skipped'].startswith('needs') else 'not a case of the ' + r['skipped'] + ' mode'})")
        elif r["type"] == "spread":
            out.append(f"  {r['id']:40s} sprd  orrery {r['orrery']:10.3f} dev {r['device']:10.3f} {r['unit']:3s} "
                       f"ln r {r['log']:+.3f} (w {r['w']:.3f}) {'in band' if r['hit'] else 'out'}")
        elif r["type"] == "yardstick":
            out.append(f"  {r['id']:40s} yard  {r['progs']} programs, device {r['dev_ms']:.3f} ms, orrery {r['orrery_ms']:.3f} "
                       f"ms: {r['kind']:.4f} / {r['shape']:.4f} / {r['program']:.4f} / {r['chip']:.4f}")
        elif r["type"] == "abs":
            out.append(f"  {r['id']:40s} abs   orrery {r['orrery']:10.2f} dev {r['device']:10.2f} {r['unit']:3s} "
                       f"log {r['log']:+.4f}{'  [approx]' if r.get('mode') == 'approx' else ''}")
        else:
            se = f" +- {r['se']:.1f}" if r.get("se") is not None else ""
            out.append(f"  {r['id']:40s} delta orrery {r['orrery']:+10.2f}{se} dev {r['device']:+10.2f} {r['unit']:3s} "
                       f"(w {r['w']:.2f}, {r['group']}) {'HIT' if r['hit'] else 'miss'}"
                       f"{'' if r['direction'] is None else (' dir ok' if r['direction'] else ' dir WRONG')}"
                       f"{'  [approx]' if r.get('mode') == 'approx' else ''}")
    return out


# ---------------------------------------------------------------- runs

def run_env(arm_env: dict, lib: str, timing: str, timing_set: str) -> dict:
    # (TTSIM_SLOT_WAIT: the longest a slot wrapper waits for a slot, s; ignored without one)
    env = {"PYTHONPATH": ".", "ORRERY_TIMING": timing, "TTSIM_SLOT_WAIT": "7200"}
    if lib:
        env["ORRERY_LIB"] = lib
    sets = [s for s in (arm_env.get("ORRERY_TIMING_SET", ""), timing_set) if s]
    for k, v in arm_env.items():
        if k != "ORRERY_TIMING_SET":
            env[k] = str(v)
    if sets:
        env["ORRERY_TIMING_SET"] = ",".join(sets)
    return env


def apx_cmd(spec: dict, members: int, root: Path, label: str, lib: str, timing: str, timing_set: str,
            py: str, lab_extra: str = "") -> tuple[list[str], dict, Path, Path]:
    """orrery_pair on the case's arms (not itself in a slot: its engine runs go through the slot wrapper, if any, one
    at a time; TIME counts their CPU, as orrery_pair waits for them)."""
    caps = [Path(spec[k]) if Path(spec[k]).is_absolute() else root / spec[k] for k in ("a", "b")]
    out = apx_out(root, label, spec, members)
    work = root / "runs" / label / "apxwork"
    env = run_env(spec["env"], lib, timing, timing_set)
    name = out.stem
    cmd = [TIME, "-f", "ORRERY TIME peak_rss_kb %M user_s %U wall_s %e", py, "tools/orrery_pair.py",
           str(caps[0]), str(caps[1]), "--users", spec["users"], "--routing", spec["routing"],
           "--members", str(spec.get("members", members)),
           "--work", str(work), "--name", name, "--standing", "none", "--slot", SLOT, "--short-lane", "--jobs", "1",
           "--threads", "4"]
    ex = " ".join(x for x in (spec["extra"], lab_extra) if x)  # (the label's --approx-extra after the case's own;
    # the run's file keeps the case's key: one label, one --approx-extra, recorded in its run.json)
    cmd += [f"--extra={ex}"] if ex else []
    return cmd, env, out, work / f"pair-{name}.json"


def arm_cmd(c: dict, an: str, a: dict, root: Path, label: str, tree: Path, lib: str, timing: str,
            timing_set: str, py: str) -> tuple[list[str], dict, Path]:
    cap = Path(a["cap"])
    cap = cap if cap.is_absolute() else root / cap
    out = arm_out(root, label, a)
    env = run_env(a.get("env", {}), lib, timing, timing_set)
    if c.get("lane") == "short":
        env.update(ORRERY_LANE="short", ORRERY_SHORT_SLOTS=str(c.get("short_slots", 3)),
                   ORRERY_SHORT_CPU=str(c.get("short_cpu", 3600)))
    args = [str(root / x) if str(x).startswith(ROOT_REL) else str(x) for x in a.get("args", [])]
    # "script": a wrapper kept under the root (e.g. a variant of orrery_step.py for a prefill wave) run instead of the
    # tree's tools/orrery_step.py, from the tree (it runs that script itself), with the same arguments
    script = str(root / a["script"]) if a.get("script") else "tools/orrery_step.py"
    cmd = (["bash", SLOT] if SLOT else []) + [
        TIME, "-f", "ORRERY TIME peak_rss_kb %M user_s %U wall_s %e", py, script, str(cap), *args, "--out", str(out)]
    return cmd, env, out


def run_arm(job) -> str:
    cmd, env, out, tree, dry, made = job  # made: the file the command writes (copied to out), None: out itself
    log = out.with_suffix(".log")
    if out.exists():
        return f"exists {out.name}"
    shown = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())) + " " + " ".join(map(shlex.quote, cmd))
    if dry:
        return f"(cd {tree} && {shown} > {log})"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        f.write(f"# {shown}\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=tree, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    if made is not None and rc == 0 and made.exists():
        out.write_text(made.read_text())
    meta = {"rc": rc, "wall_s": round(wall, 1), "cmd": shown, "finished": _dt.datetime.utcnow().isoformat() + "Z"}
    try:
        for ln in log.read_text(errors="replace").splitlines():
            if ln.startswith("ORRERY TIME"):
                p = ln.split()
                meta.update({p[i]: float(p[i + 1]) for i in range(2, len(p) - 1, 2)})
    except OSError:
        pass
    out.with_suffix(".meta.json").write_text(json.dumps(meta))
    return f"rc {rc} {wall:.0f}s {out.name}"


def cmd_run(a) -> None:
    lenv = dict(kv.split("=", 1) for kv in a.env.split(",") if kv)  # (the label's own env, e.g. an orrery switch)
    m = load_manifest(a.manifest)
    cases = select(m, a.subset, a.cases)
    root = Path(a.root)
    tree = Path(a.tree)
    rdir = root / "runs" / a.label
    if not a.dry_run:
        rdir.mkdir(parents=True, exist_ok=True)
        info = {"label": a.label, "timing": a.timing, "timing_set": a.timing_set, "tree": str(tree), "lib": a.lib,
                "mode": a.mode, "started": _dt.datetime.utcnow().isoformat() + "Z"}
        if a.mode == "approx":
            info["members"] = a.members
            if a.approx_set:
                info["approx_set"] = a.approx_set
            if a.approx_extra:
                info["approx_extra"] = a.approx_extra
        if a.reuse:
            info["reused_exact_from"] = a.reuse
        if lenv:
            info["env"] = lenv
        needs = sorted(x for x in a.needs.split(",") if x)
        ip = rdir / "run.json"
        if ip.exists():
            old = json.loads(ip.read_text())
            for k in ("timing", "timing_set", "tree", "lib", "mode", "members", "approx_set", "approx_extra", "env"):
                if old.get(k, "exact" if k == "mode" else None) != info.get(k):
                    raise SystemExit(f"{ip}: label {a.label} was run with {k}={old.get(k)!r}, not {info.get(k)!r}")
            if needs and sorted(set(old.get("needs", [])) | set(needs)) != old.get("needs", []):
                old["needs"] = sorted(set(old.get("needs", [])) | set(needs))
                ip.write_text(json.dumps(old, indent=1))
        else:
            if needs:
                info["needs"] = needs
            ip.write_text(json.dumps(info, indent=1))
    jobs = []
    seen = set()
    pairs = {}  # the approximate runs: delta cases' pairs first, then abs cases whose arm a no pair covers
    if (a.approx_set or a.approx_extra) and a.mode != "approx":
        raise SystemExit("--approx-set / --approx-extra are for --mode approx")
    if a.mode == "approx":
        for c in sorted((c for c in cases if apx_spec(c)), key=lambda c: c["type"] != "delta"):
            srcs = apx_sources(c, cases)
            if any(apx_key(sp, a.members) in pairs for sp in srcs):
                continue
            pairs[apx_key(srcs[0], a.members)] = srcs[0]
        aset = ",".join(x for x in (a.timing_set, a.approx_set) if x)
        for sp in pairs.values():
            cmd, env, out, made = apx_cmd(sp, a.members, root, a.label, a.lib, a.timing, aset, a.py, a.approx_extra)
            jobs.append((cmd, env, out, tree, a.dry_run, made))
    reuse = run_info(root, a.reuse) if a.reuse else None
    if a.reuse and (not reuse or any(reuse.get(k) != v for k, v in (("timing", a.timing), ("timing_set", a.timing_set),
                                                                     ("mode", "exact")))):
        raise SystemExit(f"--reuse {a.reuse}: not an exact label of timing {a.timing} set '{a.timing_set}'")
    for c in cases:
        if a.mode == "approx" and apx_spec(c):
            continue
        if a.mode not in c.get("modes", [a.mode]):
            continue
        if any(x not in a.needs.split(",") for x in c.get("needs", [])):
            continue  # (a case needing an orrery feature runs only with run --needs naming it)
        for an, arm in sorted(c["arms"].items()):
            cmd, env, out = arm_cmd(c, an, arm, root, a.label, tree, a.lib, a.timing, a.timing_set, a.py)
            if out.name in seen:
                continue
            seen.add(out.name)
            old = arm_out(root, a.reuse, arm) if reuse else None
            if old is not None and old.exists() and not out.exists() and not a.dry_run:
                # (an exact arm of the same timing and set already run under another label: hard links, no run; the
                # label's run.json says so. Only for libs of the same C++, which the caller vouches for)
                for suf in (".json", ".meta.json"):
                    if old.with_suffix(suf).exists():
                        os.link(old.with_suffix(suf), out.with_suffix(suf))
                continue
            jobs.append((cmd, env, out, tree, a.dry_run, None))
    for j in jobs:  # (--env reaches every arm and approximate run; an arm's own env keeps its keys)
        for k, v in lenv.items():
            j[1].setdefault(k, v)
    if a.dry_run:
        for j in jobs:
            print(run_arm(j))
        return
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for msg in ex.map(run_arm, jobs):
            print(_dt.datetime.utcnow().strftime("%H:%M:%S"), msg, flush=True)


def case_outs(root: Path, label: str, c: dict, pool: list[dict] | None = None) -> list[Path]:
    """The run files a case's value comes from under the label's mode (the approximate run found first)."""
    info = run_info(root, label)
    if info.get("mode") == "approx" and apx_spec(c):
        mem = info.get("members", APX_MEMBERS)
        for sp in apx_sources(c, pool or [c]):
            p = apx_out(root, label, sp, mem)
            if p.exists():
                return [p]
        return [apx_out(root, label, apx_spec(c), mem)]
    return [arm_out(root, label, a) for a in c["arms"].values()]


def run_cost(root: Path, label: str, cases: list[dict]) -> tuple[float, float]:
    cpu = wall = 0.0
    seen = set()
    for c in cases:
        for p0 in case_outs(root, label, c, cases):
            p = p0.with_suffix(".meta.json")
            if p.name in seen:
                continue
            seen.add(p.name)
            if p.exists():
                mm = json.loads(p.read_text())
                cpu += mm.get("user_s", 0.0)
                wall += mm.get("wall_s", 0.0)
    return cpu, wall


HIST_HDR = ("when\tlabel\tmanifest\tsubset\ttiming\ttiming_set\tlib\tmode\tcases\tcpu_h\twall_h\t"
            "heldout_abs_n\theldout_abs_mean_log\theldout_above\theldout_above_dir\theldout_within\terrors\t"
            "fit_suite\tdecision\theldout_abs_family_mean\tmachine\torrery_main\n")
# (machine and orrery_main are the last columns; a row of a file without them leaves them empty and the trend view
# infers both from the lib path and the label)


def this_machine() -> str:
    """mac on macOS, else the host's short name."""
    if sys.platform == "darwin":
        return "mac"
    import socket
    return socket.gethostname().split(".")[0]


def label_main(root: Path, label: str, lib: str = "") -> str:
    """The orrery main a label's runs came from: the bench tree's name (trees/m<hash>), a lib named after it
    (liborrery_m<hash>), the label's own suffix (_m<hash>), else the tree's directory; a merged label (run.json's
    "merged_from": its source labels) names its sources' mains joined by '+'. '' when nothing says."""
    import re
    info = run_info(root, label) if (root / "runs" / label / "run.json").exists() else {}
    if info.get("merged_from"):
        ms = []
        for src in info["merged_from"]:
            m_ = label_main(root, src)
            if m_ and m_ not in ms:
                ms.append(m_)
        return "+".join(ms)
    for s_ in (info.get("tree", ""), info.get("lib", ""), lib, label):
        m_ = re.search(r"(?:/trees/m|liborrery_m|_m)([0-9a-f]{7})(?![0-9a-f])", s_ or "")
        if m_:
            return m_.group(1)
    for s_ in (info.get("tree", ""), lib or info.get("lib", "")):
        if s_:
            parts = Path(s_).parts
            for q in parts[::-1]:
                if q.startswith(("orrery-", "w1", "f1", "kb")) or q in ("sp",):
                    return q
    return ""


def cmd_score(a) -> None:
    m = load_manifest(a.manifest)
    cases = select(m, a.subset, a.cases)
    root = Path(a.root)
    rows = score_cases(cases, root, a.label, m["cases"])
    lines, summ = board(rows)
    print(f"label {a.label}  manifest v{m['version']}  cases {len(cases)} ({a.subset or 'chosen'})")
    info = run_info(root, a.label)
    cpu, wall = run_cost(root, a.label, cases)
    mode = info.get("mode", "exact")
    split = ""
    if mode == "approx":
        ac = [c for c in cases if apx_spec(c)]
        ca, wa = run_cost(root, a.label, ac)
        split = (f" (approximate runs of {len(ac)} cases, {info.get('members', APX_MEMBERS)} members: CPU "
                 f"{ca / 3600:.2f} h, wall {wa / 3600:.2f} h; the other {len(cases) - len(ac)} cases exact: CPU "
                 f"{(cpu - ca) / 3600:.2f} h, wall {(wall - wa) / 3600:.2f} h)")
    if info.get("approx_set") or info.get("approx_extra"):
        split += (f"; the approximate runs only: set '{info.get('approx_set', '')}' extra "
                  f"'{info.get('approx_extra', '')}'")
    print(f"orrery: timing {info.get('timing')} set '{info.get('timing_set', '')}' lib {info.get('lib')} "
          f"mode {mode}; arms' CPU {cpu / 3600:.2f} h, arms' wall summed {wall / 3600:.2f} h{split}")
    fitp = root / "runs" / a.label / "fit.json"
    fit = json.loads(fitp.read_text()) if fitp.exists() else None
    if fit:
        lines.append(f"fit: the calibration suite ({fit['benches']} benches, tools/orrery_calib.py eval): mean "
                     f"{fit['mean']:.4f} (wall {fit['wall_s']:.0f} s, CPU {fit.get('user_s')} s)")
    print("\n".join(lines))
    if a.rows:
        print("\n".join(case_lines(rows)))
    (root / "runs" / a.label / f"score_{a.subset or 'chosen'}.json").write_text(json.dumps(rows, indent=1))
    if a.vs:
        ref = score_cases(cases, root, a.vs, m["cases"])
        cl, cs = compare_rows(rows, ref, cases)
        ri = run_info(root, a.vs)
        print(f"\nagainst label {a.vs} (mode {ri.get('mode', 'exact')}, timing {ri.get('timing')} set "
              f"'{ri.get('timing_set', '')}'):")
        print("\n".join(cl))
        if a.rows:
            for e in cs["per"]:
                v = f"ln {e['log']:+.4f}" if e["type"] == "abs" else \
                    f"d - dref {e['diff']:+.2f} ({'within' if e['within'] else 'OUTSIDE'} w)"
                print(f"  {e['id']:40s} {e['mode']:6s} vs {e['ref_mode']:6s} {v}")
        (root / "runs" / a.label / f"vs_{a.vs}_{a.subset or 'chosen'}.json").write_text(json.dumps(cs, indent=1))
    if a.history:
        h = root / "history.tsv"
        hdr = HIST_HDR
        if h.exists():  # (a file with a narrower, older header gets the current one; its rows keep their fields)
            old = h.read_text().splitlines(keepends=True)
            if old and old[0] != hdr:
                h.write_text(hdr + "".join(old[1:]))
        new = not h.exists()
        with open(h, "a") as f:
            if new:
                f.write(hdr)
            f.write("\t".join(str(x) for x in (
                _dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"), a.label, m["version"], a.subset or "chosen",
                info.get("timing"), info.get("timing_set", "") + (f" [approx only: {info['approx_set']}]" if
                                                                  info.get("approx_set") else "")
                + (f" [approx extra: {info['approx_extra']}]" if info.get("approx_extra") else ""),
                info.get("lib"), info.get("mode", "exact"),
                len(cases), f"{cpu / 3600:.2f}", f"{wall / 3600:.2f}", summ["heldout_abs_n"],
                summ["heldout_abs_mean_log"], summ["heldout_above"], summ["heldout_above_dir"],
                summ["heldout_within"], summ["errors"], fit["mean"] if fit else "", summ.get("decision", ""),
                summ["heldout_abs_family_mean"], this_machine(), label_main(root, a.label))) + "\n")
        print(f"history: {h}")


def cmd_fit(a) -> None:
    """The fit row: the calibration suite (tools/orrery_calib.py eval in the label's tree, its lib, its timing; a timing
    set goes in as a timing file, as the suite's comparators take ORRERY_TIMING only) -> runs/LABEL/fit.json (each
    bench's mean |log(orrery / device)| and their mean)."""
    root = Path(a.root)
    info = run_info(root, a.label)
    if not info:
        raise SystemExit(f"no runs/{a.label}/run.json: run the label first (its tree, lib and timing)")
    tree = Path(info["tree"])
    rdir = root / "runs" / a.label
    timing = info["timing"]
    if info.get("timing_set"):
        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from orrery import cache; "
                "t = cache.named_timing(sys.argv[2]); "
                "t.update({k.strip(): int(v, 0) for k, v in (kv.split('=') for kv in sys.argv[3].split(',') if kv)}); "
                "open(sys.argv[4], 'w').write(json.dumps(t, indent=1, sort_keys=True))")
        tf = rdir / "fit_timing.json"
        subprocess.run([a.py, "-c", code, str(tree), timing, info["timing_set"], str(tf)], check=True)
        timing = str(tf)
    env = {**os.environ, "PYTHONPATH": str(tree)}
    if info.get("lib"):
        env["ORRERY_LIB"] = info["lib"]
    cmd = [a.py, "tools/orrery_calib.py", "eval", "--timing", timing, "--workers", str(a.workers)]
    if a.slot:
        cmd = ["bash", a.slot] + cmd
    import resource
    t0 = time.time()
    u0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    pr = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, check=False)
    user = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - u0, 1)  # (the suite's comparators included)
    (rdir / "fit_suite.txt").write_text(pr.stdout + pr.stderr)
    if pr.returncode:
        raise SystemExit(f"orrery_calib.py eval failed ({pr.returncode}), {rdir / 'fit_suite.txt'}")
    per = {}
    for ln in pr.stdout.splitlines():
        f = ln.split()
        if len(f) >= 3 and f[1].isdigit():
            try:
                per[f[0]] = (int(f[1]), float(f[2]))
            except ValueError:
                pass
    if not per:
        # (the suite runs no bench when calib/data/bh-galaxy.json's captures and device answers, under $J / $C, are
        # not on this machine)
        raise SystemExit(f"orrery_calib.py eval ran no bench ({rdir / 'fit_suite.txt'}): the calibration data's paths "
                         "($J / $C in calib/data/bh-galaxy.json, env ORRERY_CALIB_J / ORRERY_CALIB_C) do not exist on "
                         "this machine; set them, or run the fit row on a machine that has the suite's data")
    out = {"benches": len(per), "mean": round(sum(v for _, v in per.values()) / len(per), 4), "per": per,
           "timing": timing, "wall_s": round(time.time() - t0, 1), "user_s": user}
    (rdir / "fit.json").write_text(json.dumps(out, indent=1))
    print(f"fit: the calibration suite, {out['benches']} benches, mean of their mean |log| {out['mean']:.4f} "
          f"({out['wall_s']:.0f} s, CPU {user} s); {rdir / 'fit.json'}")


def cmd_list(a) -> None:
    m = load_manifest(a.manifest)
    cases = select(m, a.subset, a.cases, a.tag)
    for c in cases:
        d = c["device"]
        if c["type"] == "yardstick":
            print(f"{c['id']:40s} yard  {c['tag']:8s} {c['family']:24s} {','.join(c['subset']):10s} "
                  f"{len(c['arms'])} replays vs {d['classic']}")
            continue
        v = d.get("value", d.get("delta"))
        print(f"{c['id']:40s} {c['type']:5s} {c['tag']:8s} {c['family']:24s} {','.join(c['subset']):10s} "
              f"dev {v:+.2f} ±{d['spread']:.2f} {c['unit']}"
              + (f"  approx {c['approx']['users']}" if c.get("approx") else ""))
    by = {}
    for c in cases:
        by.setdefault((c["tag"], c["type"]), 0)
        by[(c["tag"], c["type"])] += 1
    print("counts:", ", ".join(f"{t}/{ty} {n}" for (t, ty), n in sorted(by.items())))


GROUPS = ("decode_op", "decode_step", "prefill_op", "prefill_wave", "ccl", "dram_wm", "data_scan", "qwen4", "other")


def case_group(c: dict) -> str:
    """A coarse group of a case for the side table: what part of a model it exercises. A case may say its
    own ("group"); else from the family and the id's second word (A.<domain>.., B.<domain>..):
      decode_step  whole GLM-5.3-Flash decode steps (family decode_step)
      data_scan    value-driven scans (family data_scan)
      decode_op    GLM-5.3-Flash decode ops: the rest of the decode / kda domain (op windows, per-op times of a step,
                   op pairs)
      ccl          the collectives (families ccl_*), whichever domain measured them
      dram_wm      1D weight matmuls of a prefill on DRAM / L1 / strided weights (family dram_read_wm)
      prefill_op   GLM-5.3-Flash prefill ops: the rest of the prefill domain (NoC read positions, 2D matmul splits,
                   fabric ...)
      prefill_wave whole prefill waves (family prefill_wave: 45 layers estimated from a 5-layer window)
      qwen4        Qwen4 ops and steps (domain qwen4)
      other        anything else (e.g. a one-chip matmul)."""
    if c.get("group"):
        return c["group"]
    fam = c.get("family", "")
    dom = c["id"].split(".")[1] if c["id"].count(".") >= 1 else ""
    if fam in ("decode_step", "data_scan", "prefill_wave"):
        return fam
    if fam.startswith("ccl_") or fam == "crr_talt":  # (crr_talt: ColRowRS, the ring collective of ccl_ring_crr)
        return "ccl"
    if fam == "dram_read_wm":
        return "dram_wm"
    if dom in ("decode", "kda"):
        return "decode_op"
    if dom == "prefill":
        return "prefill_op"
    if dom == "qwen4":
        return "qwen4"
    return "other"


def side_tables(cases: list[dict], runs: list[tuple[str, list[dict], dict]]) -> list[str]:
    """Several labels' scored rows side by side on the same cases (e.g. to choose between timing sets or modes): the
    held-out summary a label, then each family's numbers a label, then the cases whose verdict differs.
    runs: (name, rows, info) with info {"cpu_h", "wall_h", "mode", "fit", "decision"}."""
    names = [n for n, _, _ in runs]
    w = max(10, *(len(n) for n in names))
    out = []
    out.append(f"{'':34s}" + "".join(f" {n:>{w}s}" for n in names))
    summ = [board(rows)[1] for _, rows, _ in runs]
    def line(title, vals):
        out.append(f"{title:34s}" + "".join(f" {str(v):>{w}s}" for v in vals))
    line("mode", [i.get("mode", "exact") for _, _, i in runs])
    line("held-out abs n", [s["heldout_abs_n"] for s in summ])
    line("held-out abs mean|log|", [s["heldout_abs_mean_log"] for s in summ])
    line("  by family (mean of families)", [s["heldout_abs_family_mean"] for s in summ])
    line("deltas above spread: hits", [s["heldout_above"] for s in summ])
    line("  direction", [s["heldout_above_dir"] for s in summ])
    line("deltas within spread: hits", [s["heldout_within"] for s in summ])
    line("cases with errors", [s["errors"] for s in summ])
    if any("heldout_spread" in s for s in summ):
        line("spread cases (per-call sd)", [s.get("heldout_spread", "-").split(",")[0] for s in summ])
    line("fit suite (calib, mean |log|)", [i.get("fit", "-") for _, _, i in runs])
    line("decision yardstick", [i.get("decision", s.get("decision", "-")) for (_, _, i), s in zip(runs, summ)])
    line("arms' CPU h", [f"{i.get('cpu_h', float('nan')):.2f}" for _, _, i in runs])
    line("arms' wall h (summed)", [f"{i.get('wall_h', float('nan')):.2f}" for _, _, i in runs])
    out.append("")
    out.append("by family (held-out): abs mean|log| (n) / above-spread hits / within-spread hits")
    fams = sorted({r["family"] for _, rows, _ in runs for r in rows if r["tag"] == "heldout"})
    for f in fams:
        cells = []
        for _, rows, _ in runs:
            rr = [r for r in rows if r["family"] == f and r["tag"] == "heldout" and "error" not in r
                  and "skipped" not in r and r["type"] != "yardstick"]
            sp = [r for r in rr if r["type"] == "spread"]
            if sp:  # (a spread family's cell: in band / n and mean |ln r|)
                cells.append(f"sp {sum(r['hit'] for r in sp)}/{len(sp)} {sum(abs(r['log']) for r in sp) / len(sp):.3f}")
                continue
            ab = [r for r in rr if r["type"] == "abs"]
            ad = [r for r in rr if r["type"] == "delta" and r["group"] == "above"]
            wi = [r for r in rr if r["type"] == "delta" and r["group"] == "within"]
            a_ = f"{sum(abs(r['log']) for r in ab) / len(ab):.4f}({len(ab)})" if ab else "-"
            h_ = f"{sum(r['hit'] for r in ad)}/{len(ad)}" if ad else "-"
            i_ = f"{sum(r['hit'] for r in wi)}/{len(wi)}" if wi else "-"
            cells.append(f"{a_} {h_} {i_}")
        cw = max(len(c) for c in cells)
        out.append(f"  {f:32s}" + "".join(f" {c:>{max(w, cw)}s}" for c in cells))
    out.append("")
    out.append("by group (held-out; the families pooled by what they exercise, see case_group): "
               "abs mean|log| (n) / above-spread hits (direction) / within-spread hits")
    by_c = {c["id"]: c for c in cases}
    for g in GROUPS:
        cells = []
        for _, rows, _ in runs:
            rr = [r for r in rows if r["tag"] == "heldout" and "error" not in r and "skipped" not in r
                  and r["type"] not in ("yardstick", "spread") and r["id"] in by_c and case_group(by_c[r["id"]]) == g]
            ab = [r for r in rr if r["type"] == "abs"]
            ad = [r for r in rr if r["type"] == "delta" and r["group"] == "above"]
            wi = [r for r in rr if r["type"] == "delta" and r["group"] == "within"]
            if not rr:
                cells.append("-")
                continue
            a_ = f"{sum(abs(r['log']) for r in ab) / len(ab):.4f}({len(ab)})" if ab else "-"
            h_ = f"{sum(r['hit'] for r in ad)}/{len(ad)}({sum(1 for r in ad if r['direction'])})" if ad else "-"
            i_ = f"{sum(r['hit'] for r in wi)}/{len(wi)}" if wi else "-"
            cells.append(f"{a_} {h_} {i_}")
        if all(c == "-" for c in cells):
            continue
        cw = max(len(c) for c in cells)
        out.append(f"  {g:32s}" + "".join(f" {c:>{max(w, cw)}s}" for c in cells))
    out.append("")
    out.append("cases that move (delta: the verdict differs or the orrery delta moves by half the band w or more; abs: "
               "|log| moving by 0.01 or more):")
    by = [{r["id"]: r for r in rows} for _, rows, _ in runs]
    nd = 0
    for c in cases:
        rs = [b.get(c["id"]) for b in by]
        if any(r is None or "error" in r or "skipped" in r or r["type"] in ("yardstick", "spread") for r in rs):
            continue
        if c["type"] == "delta":
            ks = [r["orrery"] for r in rs]
            if len({r["hit"] for r in rs}) > 1 or max(ks) - min(ks) >= rs[0]["w"] / 2:
                # (the verdict differs, or the orrery delta moves by half the case's band or more with the same verdict)
                nd += 1
                out.append(f"  {c['id']:44s} dev {rs[0]['device']:+9.2f} (w {rs[0]['w']:.2f}, {rs[0]['group']}): "
                           + ", ".join(f"{n} {r['orrery']:+.2f} {'HIT' if r['hit'] else 'miss'}" for n, r in zip(names, rs)))
        else:
            ls = [abs(r["log"]) for r in rs]
            if max(ls) - min(ls) >= 0.01:
                nd += 1
                out.append(f"  {c['id']:44s} abs log " + ", ".join(f"{n} {r['log']:+.4f}" for n, r in zip(names, rs)))
    if not nd:
        out.append("  (none)")
    return out


def cmd_side(a) -> None:
    m = load_manifest(a.manifest)
    cases = select(m, a.subset, a.cases)
    root = Path(a.root)
    labels = a.labels.split(",")
    names = a.names.split(",") if a.names else labels
    if len(names) != len(labels):
        raise SystemExit("--names: one name a label")
    runs = []
    for lab, nm in zip(labels, names):
        rows = score_cases(cases, root, lab, m["cases"])
        info = run_info(root, lab)
        cpu, wall = run_cost(root, lab, cases)
        fitp = root / "runs" / lab / "fit.json"
        ex = {"mode": info.get("mode", "exact"), "cpu_h": cpu / 3600, "wall_h": wall / 3600}
        if fitp.exists():
            ex["fit"] = f"{json.loads(fitp.read_text())['mean']:.4f}"
        runs.append((nm, rows, ex))
    print(f"manifest v{m['version']}, {len(cases)} cases ({a.subset or 'chosen'}); labels: "
          + "; ".join(f"{nm} = {lab} (timing {run_info(root, lab).get('timing')} set "
                      f"'{run_info(root, lab).get('timing_set', '')}')" for lab, nm in zip(labels, names)))
    print("\n".join(side_tables(cases, runs)))


def has_outputs(root: Path, label: str, c: dict, pool: list[dict]) -> bool:
    """Every run file the case's value needs under the label exists and ran (rc 0)."""
    for p0 in case_outs(root, label, c, pool):
        if not p0.exists():
            return False
        mp = p0.with_suffix(".meta.json")
        if mp.exists() and json.loads(mp.read_text()).get("rc", 0) != 0:
            return False
    return True


def read_history(root: Path) -> list[dict]:
    h = root / "history.tsv"
    if not h.exists():
        return []
    lines = h.read_text().splitlines()
    keys = lines[0].split("\t")
    out = []
    for ln in lines[1:]:
        v = ln.split("\t")
        r = dict(zip(keys, v + [""] * (len(keys) - len(v))))
        if not r.get("machine"):
            r["machine"] = "mac" if r.get("lib", "").startswith("/Users/") else "linux"
        if not r.get("orrery_main"):
            r["orrery_main"] = label_main(root, r["label"], r.get("lib", ""))
        out.append(r)
    return out


def cmd_trend(a) -> None:
    """The bench's scores over time: (1) every history row (one scored run) by timing set and orrery main,
    with its machine and mode; (2) with --labels, the labels re-scored on the cases they all have outputs for (the
    current manifest's device answers), so timing sets and orrery mains compare on the same cases."""
    root = Path(a.root)
    hist = read_history(root)
    tims = {x for x in (a.timings or "").split(",") if x}
    print(f"history: {root / 'history.tsv'} ({len(hist)} rows; machine and orrery main inferred from the lib path and the "
          f"label where a row predates those columns)")
    hd = (f"{'when':17s} {'label':24s} {'machine':7s} {'orrery':15s} {'timing':8s} {'mode':6s} {'man':>3s} {'subset':6s} "
          f"{'cases':>5s} {'abs n':>5s} {'abs':>7s} {'family':>7s} {'above':>7s} {'dir':>7s} {'within':>6s} "
          f"{'fit':>6s} {'cpu h':>6s}")
    print(hd)
    for r in sorted(hist, key=lambda r: (r["timing"], r["when"])):
        if tims and r["timing"] not in tims:
            continue
        ts = r.get("timing_set", "")
        tm = r["timing"] + ("*" if ts else "")
        fit = r.get("fit_suite", "")
        fit = f"{float(fit):.4f}" if fit else "-"
        print(f"{r['when']:17s} {r['label'][:24]:24s} {r['machine']:7s} {r['orrery_main'][:15]:15s} {tm:8s} "
              f"{r['mode']:6s} {r['manifest']:>3s} {r['subset'][:6]:6s} {r['cases']:>5s} {r['heldout_abs_n']:>5s} "
              f"{r['heldout_abs_mean_log']:>7s} {(r.get('heldout_abs_family_mean') or '-'):>7s} "
              f"{r['heldout_above']:>7s} {r['heldout_above_dir']:>7s} {r['heldout_within']:>6s} {fit:>6s} "
              f"{r['cpu_h']:>6s}")
    print("(timing*: with a timing set on top; scores as run, each on its own cases and manifest version: rows of "
          "different case counts do not compare)")
    if not a.labels:
        return
    m = load_manifest(a.manifest)
    pool = m["cases"]
    cases = select(m, a.subset or "full", a.cases)
    labels = a.labels.split(",")
    names = a.names.split(",") if a.names else labels
    common_ = [c for c in cases if all(has_outputs(root, lab, c, pool) for lab in labels)]
    miss = {lab: sum(1 for c in cases if not has_outputs(root, lab, c, pool)) for lab in labels}
    print(f"\nthe same cases: manifest v{m['version']}, {len(common_)} of {len(cases)} {a.subset or 'full'} cases that "
          f"every label has (missing by label: {miss})")
    first = {}
    for r in sorted(hist, key=lambda r: r["when"]):
        first.setdefault(r["label"], r["when"])
    print(f"{'name':12s} {'label':24s} {'first scored':17s} {'orrery':17s} {'timing':16s} {'mode':6s} {'mac arms':>8s} "
          f"{'abs n':>5s} {'abs':>7s} {'family':>7s} {'above':>8s} {'dir':>8s} {'within':>7s} {'cpu h':>6s}")
    for lab, nm in zip(labels, names):
        info = run_info(root, lab)
        rows = score_cases(common_, root, lab, pool)
        sm = board(rows)[1]
        cpu, _ = run_cost(root, lab, common_)
        srcs = info.get("merged_from") or [lab]  # (a merged label: its sources' first runs and macOS arms)
        fs = [first[x] for x in srcs if x in first]
        first.setdefault(lab, min(fs) if fs else "-")
        macs = set()  # (runs/LABEL/mac_arms.txt: one line an arm placed from a macOS copy, "<when> <arm key> ..")
        for x in srcs:
            macf = root / "runs" / x / "mac_arms.txt"
            if macf.exists():
                macs |= {ln.split()[1] for ln in macf.read_text().splitlines() if len(ln.split()) > 1}
        nmac = len(macs)
        tm = info.get("timing", "") + (f"+{info['timing_set']}" if info.get("timing_set") else "")
        print(f"{nm[:12]:12s} {lab[:24]:24s} {first.get(lab, '-'):17s} {label_main(root, lab)[:17]:17s} "
              f"{tm[:16]:16s} {info.get('mode', 'exact'):6s} {nmac:8d} {sm['heldout_abs_n']:5d} "
              f"{str(sm['heldout_abs_mean_log']):>7s} {str(sm['heldout_abs_family_mean']):>7s} "
              f"{sm['heldout_above']:>8s} {sm['heldout_above_dir']:>8s} {sm['heldout_within']:>7s} {cpu / 3600:6.2f}")
    print("(re-scored now on the same cases with the manifest's device answers; mac arms = arm outputs placed from a "
          "macOS copy of the bench, the same values as the Linux runs)")


def cmd_table(a) -> None:
    h = Path(a.root) / "history.tsv"
    print(h.read_text() if h.exists() else f"(no {h})")


def cmd_check(a) -> None:
    m = load_manifest(a.manifest)
    have = {c["id"] for c in m["cases"]}
    p = Path(a.path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    bad = 0
    for f in files:
        try:
            cs = json.loads(f.read_text())
            for c in (cs if isinstance(cs, list) else [cs]):
                check_case(c)
                if c["id"] in have:
                    raise SystemExit(f"case {c['id']}: the id is in the manifest already")
                for an, arm in c["arms"].items():
                    cap = Path(arm["cap"])
                    cap = cap if cap.is_absolute() else Path(a.root) / cap
                    if not (cap / "dump").is_dir():
                        raise SystemExit(f"case {c['id']} arm {an}: no capture at {cap} (keep it under the root)")
                print(f"ok {f.name}: {c['id']} ({c['type']}, {c['tag']}, {c['family']})")
        except (SystemExit, ValueError, KeyError) as e:
            bad += 1
            print(f"BAD {f.name}: {e}")
    if bad:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--manifest", type=Path, default=DEF_MANIFEST)
        p.add_argument("--root", default=str(DEF_ROOT))
        p.add_argument("--subset", default=None)
        p.add_argument("--cases", default=None)

    p = sub.add_parser("list")
    common(p)
    p.add_argument("--tag", default=None)
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("run")
    common(p)
    p.add_argument("--label", required=True)
    p.add_argument("--timing", default="default")
    p.add_argument("--timing-set", default="")
    p.add_argument("--tree", default=str(HERE))
    p.add_argument("--lib", default="")
    p.add_argument("--py", default=DEF_PY)
    p.add_argument("--jobs", type=int, default=2, help="arms at once (each waits for a slot when env ORRERY_BENCH_SLOT "
                   "names a slot wrapper)")
    p.add_argument("--mode", choices=["exact", "approx"], default="exact", help="approx: cases with an approx field "
                   "through orrery's approximate mode (orrery_pair.py), the rest exactly (module docstring)")
    p.add_argument("--members", type=int, default=APX_MEMBERS, help="the approximate mode's members a case")
    p.add_argument("--approx-set", default="", help="K=V,..: a timing set for the approximate runs only (the exact "
                   "runs of the label take --timing-set alone)")
    p.add_argument("--approx-extra", default="", help="orrery_pair --extra arguments for the approximate runs only "
                   "(e.g. '--rounds 4')")
    p.add_argument("--reuse", default="", help="an exact label of the same timing and set whose exact arms are taken "
                   "as they are (hard links; e.g. an approx label's single ops; the libs must be of the same C++)")
    p.add_argument("--env", default="", help="K=V,..: env for every arm of the label (e.g. an orrery switch such as "
                   "ORRERY_RING_ENV_SOURCE=1); kept in the label's run.json, a label is one env")
    p.add_argument("--needs", default="", help="F1,..: also run the cases that need these orrery features (case field "
                   "'needs', e.g. jitter); the label's run.json keeps them and only such a label scores those cases")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("score")
    common(p)
    p.add_argument("--label", required=True)
    p.add_argument("--rows", action="store_true")
    p.add_argument("--history", action="store_true")
    p.add_argument("--vs", default="", help="another label to compare each case with (e.g. the exact run of the same "
                   "timing for an approx label)")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("fit")
    p.add_argument("--label", required=True)
    p.add_argument("--root", default=str(DEF_ROOT))
    p.add_argument("--py", default=DEF_PY)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--slot", default=SLOT if Path(SLOT).exists() else "", help="a slot wrapper script to run the "
                   "suite through (bash SLOT CMD..; default env ORRERY_BENCH_SLOT)")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("check")
    p.add_argument("path")
    p.add_argument("--manifest", type=Path, default=DEF_MANIFEST)
    p.add_argument("--root", default=str(DEF_ROOT))
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("table")
    p.add_argument("--root", default=str(DEF_ROOT))
    p.set_defaults(fn=cmd_table)
    p = sub.add_parser("trend")
    common(p)
    p.add_argument("--labels", default="", help="L1,..: labels re-scored on the cases they all have")
    p.add_argument("--names", default="", help="N1,..: a short name a label")
    p.add_argument("--timings", default="", help="T1,..: history rows of these timing sets only")
    p.set_defaults(fn=cmd_trend)
    p = sub.add_parser("side")
    common(p)
    p.add_argument("--labels", required=True, help="L1,L2,..: labels scored on the same cases, side by side")
    p.add_argument("--names", default="", help="N1,N2,..: a column name a label (default the labels)")
    p.set_defaults(fn=cmd_side)
    return ap


def main() -> None:
    a = build_parser().parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
