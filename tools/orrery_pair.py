"""One step's two arms (a: the fixed point, b: the same step with a candidate's change; e.g. two assembled captures
NAME_a, NAME_b) -> the step's difference b - a on orrery's approximate mode, in minutes, with the error band its kind
of change showed against the exact mode.

    PYTHONPATH=<orrery tree> python tools/orrery_pair.py A B --users 32 [--routing syn|real] [--members N] \
        [--work DIR] [--slot WRAPPER] [--exact-a A.json --exact-b B.json]

It runs orrery_screen (the approximate forms, the base's runs kept in --work) and keeps the arms a it has run as
STANDING bases (--work/standing.json), so that the next candidate on the same fixed point pays only its own design runs:
  - a standing base with A's very enqueues (kind, runtime args, snapshot bytes; W1's DRAM-core files): B is screened
    against it (local kinds: seconds a member; the experts op / W1 window: minutes a member);
  - a standing base A differs from by local kinds or collectives only (e.g. a newer tree's fixed point): A and B are
    both screened against it and paired member by member (b - a: the base's runs and samples cancel);
  - none: A becomes the base (its runs first: 32 users about 6 min a member on 4 threads, 128 users 4, 8 users 4) and
    is kept as a standing base.
No engine runs of its own: every run goes through orrery_screen (--slot, --jobs, its wait for other heavy processes).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCREEN = ROOT / "tools" / "orrery_screen.py"

# the error band per kind of change, from designs that have both an approximate and an exact answer (the approximate:
# means over the members; the exact's own run-to-run spread is 35-63 us on a design's difference at 32 / 128 users)
BANDS = {
    "local": ("local kinds only (the base's local sequence, windows again), pairs against their exact pairs: a head "
              "scan change at 32 users without W1 -64.8 against -69.1 us (-6 %), a KDA decode prepare change at 128 users "
              "+392 +- 4 against +375 us (+5 %), a fused KDA finish at 128 users with real routing -166 +- 16 against "
              "-169.3 us (-2 %). The base within 0.1 % of the exact"),
    "collective": ("collectives changed (no experts op): a 1M-context step, 64 users K = 7, a change to the DSA indexer's "
                   "split and pool scores (nearly all of it the local scores op) -1,768 +- 8 us (3 members) against the "
                   "exact's two runs -1,788 / -1,775 us (-0.8 %), the base +0.22 %; the form's floor 0.02 %"),
    "system": ("the experts op (or what runs in W1's window after it) changed: 32 users real routing, a down ring depth "
               "change +423 +- 31 against the exact's two-run mean +440 +- 17 us (-4 %), a gate | up ring split change "
               "+582 +- 27 against +594 us (-2 %); 128 users, a W1 DRISC DMA change -192 +- 25 against -175 +- 32 us "
               "(+9 %); the exact itself moves 35-63 us a run"),
    "full": ("W1's DRAM-core files differ (each arm's mock has its own W1 epoch, or another DRISC image / table / "
             "landing): each arm a full run. A head scan change at 32 users with W1 -63.3 against the exact's -67.5 us "
             "(-6 %); a W1 DRISC image change at 32 users +611 +- 18 against +627 us (-2.5 %); 128 users, W1's landing "
             "from 5 to 9 slots (decode only) -1,162 +- 89 (3 members) against the exact's -1,216 us (-4 %)"),
}


def _screen_mod():
    spec = importlib.util.spec_from_file_location("orrery_screen", SCREEN)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _routing_of(case: Path) -> str | None:
    """syn for captures assembled on the synthetic-routing system capture (named in system_from), else None."""
    rec = case / "assembled.json"
    if rec.exists():
        try:
            j = json.loads(rec.read_text())
            src = " ".join(str(j.get(k) or "") for k in ("system_from", "snaps_from"))
            if "synthetic" in src and not j.get("snaps_from"):
                return "syn"
        except (OSError, ValueError):
            pass
    return None


def _drisc_digest(sm, case: Path):
    files = sm.find_drisc(case)
    if not files:
        return None
    import hashlib  # noqa: PLC0415
    return [hashlib.blake2b(Path(f).read_bytes(), digest_size=8).hexdigest() for f in files]


def _screen(args, base: Path, design: Path, name: str, log: Path, dry: bool = False, lane: str = "") -> dict | str:
    cmd = [sys.executable, str(SCREEN), "--base", str(base), "--design", str(design), "--users", args.users,
           "--routing", args.routing, "--work", str(args.work), "--name", name, "--threads", str(args.threads),
           "--jobs", str(args.jobs), "--nice", str(args.nice)]
    if args.members:
        cmd += ["--members", str(args.members)]
    if args.slot:
        cmd += ["--slot", args.slot]
    if args.extra:
        cmd += ["--extra=" + args.extra]
    if args.full:
        cmd += ["--full"]
    if getattr(args, "w1x", False) and not args.no_w1x_stretch:  # (a W1X arm: both arms' forms hold the whole stretch)
        cmd += ["--w1x-stretch"]
    if args.no_w1x_stretch:
        cmd += ["--no-w1x-stretch"]
    if dry:
        cmd += ["--dry-run"]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if lane:
        env["ORRERY_LANE"] = lane
    if dry:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if p.returncode:
            raise SystemExit(f"orrery_pair: orrery_screen --dry-run failed:\n{(p.stdout + p.stderr)[-3000:]}")
        return p.stdout
    with open(log, "w") as f:  # (the screen's lines as they come: the base's members take minutes)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1)
        for ln in p.stdout:
            f.write(ln)
            f.flush()
            if ln.startswith(("plan:", "result:", "base m", "time:", "WARNING")) or (ln[:1] == "m" and ln[1:2].isdigit()):
                print(f"  [{name}] {ln.rstrip()[:200]}", flush=True)
        p.wait()
    text = log.read_text()
    if p.returncode:
        raise SystemExit(f"orrery_pair: orrery_screen failed (exit {p.returncode}), {log}:\n" + "\n".join(text.splitlines()[-15:]))
    res = sorted(args.work.glob(f"design-{name}-*/result.json"), key=lambda p: p.stat().st_mtime)
    if not res:
        raise SystemExit(f"orrery_pair: no result.json for {name} under {args.work}")
    return json.loads(res[-1].read_text())


def _kind(plan_text: str) -> tuple[str, bool]:
    """The plan's kind (local / collective / system / full) and whether the base's runs are all there."""
    kind = "local"
    for ln in plan_text.splitlines():
        if "--full" in ln and ln.startswith("plan: --full") or "W1 DRAM-core files differ" in ln:
            kind = "full"
        elif ln.startswith("plan:") and "whole system's runs again" in ln and kind != "full":
            kind = "system"
        elif ln.startswith("plan: collectives") and kind == "local":
            kind = "collective"
    return kind, "base's runs missing" not in plan_text


def _ops(res: dict) -> dict:
    return {r["op"]: r["diff_ms"] for r in res.get("op_diffs", [])}


def _op_sds(res: dict) -> dict:
    """Each op kind's members' standard deviation of its difference, ms (orrery_screen's op_diffs rows that carry it)."""
    return {r["op"]: r["sd_ms"] for r in res.get("op_diffs", []) if r.get("sd_ms") is not None}


def _exact_step(js: str | None) -> float | None:
    if not js:
        return None
    d = json.loads(Path(js).read_text())
    if isinstance(d.get("steps_us"), dict) and d["steps_us"]:  # (orrery_step --out: each chip's step, their median as orrery_pred_cmp.py)
        return statistics.median(d["steps_us"].values()) / 1e3
    for k in ("step_ms", "exact_ms"):
        if isinstance(d.get(k), (int, float)):
            return float(d[k])
    st = d.get("step") or {}
    for k in ("exact_ms", "ms", "step_ms"):
        if isinstance(st.get(k), (int, float)):
            return float(st[k])
    return None


def _enq_per_chip(d: dict) -> float | None:
    """The median over chips of the enqueues a record composed or ran on a chip (orrery_step --out / approx_step --json:
    "progs" by chip, each [n, go, end] rows), None without them."""
    pr = d.get("progs")
    if not isinstance(pr, dict) or not pr:
        return None
    return statistics.median(len(v) for v in pr.values())


def count_note(exacts: list, members: list) -> str:
    """A warning when an exact record ran more enqueues a chip than the approximate members composed: the two ran
    different copies of the capture (e.g. a copy of a 32-chip decode step made without the dispatcher's config words lacks the
    dataflow buffers' cfg of 73 programs, so the approximate mode (and any run on that copy) leaves out 198 enqueues a
    chip, 1.7 ms, while an exact record on a complete copy runs them: the approximate base looks 4.2 % short)."""
    ne = [x for x in (_enq_per_chip(json.loads(Path(j).read_text())) for j in exacts if j) if x]
    na, unsup = [], 0
    for m in members:
        try:
            d = json.loads(Path(m).read_text())
        except (OSError, ValueError):
            continue
        x = _enq_per_chip(d)
        if x:
            na.append(x)
        unsup = max(unsup, int(((d.get("approx") or {}).get("unsupported") or {}).get("programs", 0) or 0))
    if not ne or not na or max(ne) <= min(na):
        return ""
    return (f"WARNING: the exact record(s) ran {max(ne):.0f} enqueues a chip, the approximate members composed "
            f"{min(na):.0f}" + (f" ({unsup} programs this capture copy cannot run, e.g. dataflow buffers without the rta "
            f"records' cfg: refresh the copy from the device capture)" if unsup else "")
            + ": not the same capture, so the approximate − exact difference is not the approximation's")


def _exact_snapc(js: str | None):
    """The snapshot mode an exact record says it ran with (orrery_step's "snap_changed"), else None."""
    if not js:
        return None
    try:
        v = json.loads(Path(js).read_text()).get("snap_changed")
    except (OSError, ValueError):
        return None
    return v if isinstance(v, bool) else None


def snapc_note(form: list, exacts: list) -> str:
    """A note when the exact records' snapshot mode is not the approximate form's (or not said): a mock's every record at
    every enqueue against only the changed ones moves the base by about 0.5 % and the ops that read what the mock's
    old copies overwrite (e.g. a 128-user decode step with W1: the exact 46.596 / 46.635 ms)."""
    approx_sc = "--snap-changed" in (form or [])
    modes = [_exact_snapc(j) for j in exacts if j]
    if not modes:
        return ""
    if any(m is None for m in modes):
        if not approx_sc:
            return ""
        return ("note: the exact records do not say their snapshot mode (older records); the approximate form wrote "
                "a mock's snapshots only when changed (--snap-changed, orrery_step's default for a mock): an exact from "
                "an older orrery_step wrote them at every enqueue. The same mode as such a record: "
                "--extra=--no-snap-changed")
    if any(m != approx_sc for m in modes):
        return (f"note: the exact records' snapshot mode ({'changed only' if not approx_sc else 'every enqueue'}) is "
                f"not the approximate form's ({'changed only' if approx_sc else 'every enqueue'}): "
                f"--extra={'--snap-changed' if not approx_sc else '--no-snap-changed'} for the same")
    return ""


def main() -> None:
    sm = _screen_mod()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="arm a: the fixed point's step capture (assembled or a device capture)")
    ap.add_argument("b", type=Path, help="arm b: the same step with the candidate's change")
    ap.add_argument("--users", type=sm.users_arg, required=True, help="the mesh's users (8 / 32 / 128: "
                    "the GLM-5.3-Flash decode forms; 64: 64 users K = 7, the 128-user form, 64 tokens a mesh row; any: another "
                    "step; auto or another seat count (16, 48, 72, ..): the form from the arms' experts op, its tokens a "
                    "mesh row: orrery_screen.resolve_users)")
    ap.add_argument("--routing", choices=["syn", "real"], default=None, help="default: syn for captures assembled on "
                    "the synthetic-routing system capture, else required")
    ap.add_argument("--members", type=int, default=0, help="orrery_screen's members (default its own: 3, 6 for 32 users "
                    "real routing when the experts op changes)")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("ORRERY_SCREEN_DIR", "screen_runs")))
    ap.add_argument("--name", default="", help="the pair's name (default: b's directory name)")
    ap.add_argument("--standing", default="auto", help="auto (look in --work/standing.json), none (A is the base, and "
                    "is not kept), or a standing base capture to use")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--slot", default=os.environ.get("ORRERY_SLOT", ""))
    ap.add_argument("--short-lane", action="store_true", help="the design runs with ORRERY_LANE=short (for a --slot "
                    "wrapper with a short lane) when the base's runs are there and the change is local or collectives only")
    ap.add_argument("--extra", default="", help="more approx_step flags (as orrery_screen --extra)")
    ap.add_argument("--full", action="store_true", help="the arms' full runs (as orrery_screen --full)")
    ap.add_argument("--no-w1x-stretch", action="store_true", help="a W1X pair with the W1 forms' --post-context 4 (as "
                    "orrery_screen --no-w1x-stretch; by default a pair with a W1X arm holds the whole stretch to the next "
                    "experts op in each round)")
    ap.add_argument("--exact-a", nargs="+", default=[], help="arm a's exact record(s) (orrery_step --out json; two runs, e.g. "
                    "the dispatcher's go 125 and 126, give the exact's own spread): the absolute error too")
    ap.add_argument("--exact-b", nargs="+", default=[], help="arm b's exact record(s), paired with --exact-a's in order: "
                    "the approximate difference against the exact's (their mean and spread)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    A, B = a.a.resolve(), a.b.resolve()
    for c in (A, B):
        gaps = sm.bundle_gaps(c)
        if gaps:
            raise SystemExit(f"orrery_pair: {c} cannot run as it is ({gaps[-1]}): pass assembled captures or device "
                             f"captures")
    if a.users == "prefill":
        raise SystemExit("orrery_pair: --users prefill: a prefill chunk's pair goes to orrery_screen itself")
    a.users = sm.resolve_users(a.users, A, B, out=lambda m: print(m, flush=True), tag="orrery_pair")
    if a.routing is None:
        a.routing = _routing_of(A)
        if a.routing is None:
            raise SystemExit("orrery_pair: --routing syn|real (the arms are not assembled on the synthetic-routing system)")
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    name = a.name or (B.name if B.name not in ("step", "wstep") else B.parent.name)
    reg_p = a.work / "standing.json"
    reg = json.loads(reg_p.read_text()) if reg_p.exists() else []
    w1 = _drisc_digest(sm, A)
    # (W1X in either arm: orrery_screen's forms then hold the whole stretch to the next experts op, both arms and the
    # standing base alike; a standing base of the other form is not taken)
    a.w1x = any(sm.has_w1x(c / "w1.json") for c in (A, B) if (c / "w1.json").exists())

    # a standing base for A
    from orrery import approx  # noqa: PLC0415
    from orrery.capture import Capture  # noqa: PLC0415
    level = "noargs" if w1 else "program"
    S, mode, why = A, "fresh", "no standing base of this form"
    if a.standing not in ("auto", "none"):
        S, mode, why = Path(a.standing).resolve(), "near", "given"
    elif a.standing == "auto":
        cands = [r for r in reg if r["users"] == a.users and r["routing"] == a.routing and bool(r.get("w1")) == bool(w1)
                 and r.get("extra", "") == a.extra and bool(r.get("w1x")) == (a.w1x and not a.no_w1x_stretch)
                 and Path(r["capture"]).exists() and Path(r["capture"]) != A]
        if any(Path(r["capture"]) == A for r in reg):
            S, mode, why = A, "same", "A is a standing base"
        for r in cands if mode == "fresh" else []:
            sc = Path(r["capture"])
            t = time.perf_counter()
            cl = sm.classify(sc, A, level, 0)
            st = cl["stats"]
            changed = st["design"] - st["mapped"] + st["other_args_or_snap"] + (st["base"] - st["mapped"])
            same_w1 = (w1 or None) == (r.get("w1") or None)
            print(f"orrery_pair: standing base {sc}: A differs in {changed} enqueues ({cl['kind']}; W1 files "
                  f"{'same' if same_w1 else 'differ'}) ({time.perf_counter() - t:.0f} s)", flush=True)
            if changed == 0 and same_w1:
                S, mode, why = sc, "same", "A has its very enqueues"
                break
            if same_w1 and cl["kind"] in ("local", "collective") and changed <= max(8, st["design"] // 20):
                S, mode, why = sc, "near", f"A differs in {changed} {cl['kind']} enqueues"
    print(f"orrery_pair: {name}: {'base A' if mode == 'fresh' else f'standing base {S}'} ({why}); {a.users} users, "
          f"routing {a.routing}{', W1' if w1 else ''}", flush=True)

    plan = _screen(a, S, B, name + "-b", a.work / f"pair-{name}-b.log", dry=True)
    kind, have_base = _kind(plan)
    for ln in plan.splitlines():
        if ln.startswith(("plan:", "  changed", "  dropped")):
            print("  " + ln[:200], flush=True)
    lane = "short" if a.short_lane and have_base and kind in ("local", "collective") else ""
    if a.dry_run:
        print(f"orrery_pair: kind {kind}; base runs {'there' if have_base else 'to make'}; lane {lane or 'normal'}")
        return
    rb = _screen(a, S, B, name + "-b", a.work / f"pair-{name}-b.log", lane=lane)
    rows_b = {r["member"]: r for r in rb["members"]}
    if mode == "near":
        pa = _screen(a, S, A, name + "-a", a.work / f"pair-{name}-a.log", dry=True)
        ka, ha = _kind(pa)
        ra = _screen(a, S, A, name + "-a", a.work / f"pair-{name}-a.log",
                     lane="short" if a.short_lane and ha and ka in ("local", "collective") else "")
        rows_a = {r["member"]: r for r in ra["members"]}
        kind = max(kind, ka, key=["local", "collective", "system", "full"].index)
    else:
        rows_a = {k: {"design_ms": r["base_ms"], "base_ms": r["base_ms"]} for k, r in rows_b.items()}
        ra = None
    ms = sorted(set(rows_a) & set(rows_b))
    diffs = [(rows_b[k]["design_ms"] - rows_a[k]["design_ms"]) * 1e3 for k in ms]
    a_ms = statistics.mean(rows_a[k]["design_ms"] for k in ms)
    m = statistics.mean(diffs)
    se = statistics.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else float("nan")
    ob, oa = _ops(rb), (_ops(ra) if ra else {})
    ops = sorted(((op, ob.get(op, 0.0) - oa.get(op, 0.0)) for op in set(ob) | set(oa)), key=lambda x: -abs(x[1]))[:8]
    print(f"result: {name}: b - a = {m:+.1f} +- {se:.1f} us ({m / a_ms / 10:+.3f} % of a's {a_ms:.3f} ms; "
          f"{len(ms)} members: {', '.join(f'{d:+.1f}' for d in diffs)}); kind {kind}; "
          f"{'paired against the standing base' if mode == 'near' else 'against ' + ('the standing base' if mode == 'same' else 'A as the base')}",
          flush=True)
    sds = _op_sds(rb) if not oa else {}  # (paired against a standing base: the sd of b's design runs less A's is not b's)
    for op, d in ops:
        sd = f" (members sd {sds[op] * 1e3:.1f})" if op in sds else ""
        print(f"  op {d * 1e3:+9.1f} us a chip{sd}  {op[:90]}", flush=True)
    eas = [x for x in (_exact_step(j) for j in a.exact_a) if x]
    ebs = [x for x in (_exact_step(j) for j in a.exact_b) if x]
    ea = statistics.mean(eas) if eas else None
    eb = statistics.mean(ebs) if ebs else None
    eds = [(y - x) * 1e3 for x, y in zip(eas, ebs)]
    if ea:
        ed = statistics.mean(eds) if eds else None
        print(f"exact: a {ea:.3f} ms ({len(eas)} run{'s' if len(eas) > 1 else ''}: "
              + ", ".join(f"{x:.3f}" for x in eas) + f"; the approximate a {(a_ms / ea - 1) * 100:+.2f} %)"
              + (f", b - a {ed:+.1f} us" + (f" (runs {', '.join(f'{d:+.1f}' for d in eds)})" if len(eds) > 1 else "")
                 + f" (the approximate {m - ed:+.1f} us off, {(m / ed - 1) * 100:+.1f} %)" if ed else ""),
              flush=True)
    nt = snapc_note(rb.get("form"), list(a.exact_a) + list(a.exact_b)) if ea else ""
    if nt:
        print(nt, flush=True)
    if ea:  # (the exact records against the members' compositions: the same capture copy?)
        mj = sorted(str(p_) for p_ in a.work.glob(f"design-{name}-*/m*.json"))
        cn = count_note(list(a.exact_b) or (list(a.exact_a) if A.resolve() == B.resolve() else []), mj)  # (b's)
        if cn:
            print(cn, flush=True)
    print(f"band: {BANDS[kind]}", flush=True)
    if mode == "fresh" and a.standing == "auto":
        reg = [r for r in reg if Path(r["capture"]) != A] + [
            {"capture": str(A), "users": a.users, "routing": a.routing, "w1": w1, "extra": a.extra,
             "w1x": a.w1x and not a.no_w1x_stretch,
             "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}]
        reg_p.write_text(json.dumps(reg, indent=1))
        print(f"orrery_pair: {A} kept as a standing base ({reg_p})", flush=True)
    out = a.work / f"pair-{name}.json"
    out.write_text(json.dumps({"a": str(A), "b": str(B), "base": str(S), "mode": mode, "kind": kind, "users": a.users,
                               "routing": a.routing, "w1": bool(w1), "members": ms, "diffs_us": diffs, "diff_us": m,
                               "se_us": se, "a_ms": a_ms, "ops_ms": ops, "exact_a_ms": ea, "exact_b_ms": eb,
                               "exact_a_runs_ms": eas, "exact_b_runs_ms": ebs, "exact_diffs_us": eds,
                               "wall_s": time.perf_counter() - t0}, indent=1))
    print(f"time: {time.perf_counter() - t0:.0f} s ({out})", flush=True)


if __name__ == "__main__":
    main()
