"""orrery's calibration suite (calib/README.md): the benches, their errors under a timing set, and the fit of the timing
values from the benches' device answers.

    PYTHONPATH=. python tools/orrery_calib.py list [--md]                  the benches (what, values, jobs, minutes)
    PYTHONPATH=. python tools/orrery_calib.py check --data calib/data/bh-galaxy.json
                                                                            which captures / device answers are there
    PYTHONPATH=. python tools/orrery_calib.py eval --data D [--timing default|FILE.json] [--benches a,b] [--rows]
                                                                            each bench's mean |log(orrery / device)|
    PYTHONPATH=. python tools/orrery_calib.py reproduce --data D [--base default|FILE.json] [--groups a,b] [--out r.json]
        each group fitted alone from its start values (the older defaults / the switches off), the other values the
        base's: do the benches lead back to the base's values? (the base's value equal to the fit, or on its plateau)
    PYTHONPATH=. python tools/orrery_calib.py fit --data D [--base default|FILE.json] [--groups a,b] [--start] --out timing.json
        the groups in order, each one's fitted values kept for the next; --start begins every group from its start
        values (as for a new machine), else from the base's values; writes a timing file (ORRERY_TIMING=<path> uses it)

--workers N runs N comparators at once (default 2), --cache F keeps the runs' results between calls. The comparators run
as subprocesses with ORRERY_TIMING / ORRERY_TIMING_SET. A set is "default" (the default of --timing and
--base: engine/data/bh/timing.json) or a timing file's path (e.g. the output of fit).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orrery.calib import fit as F  # noqa: E402
from orrery.calib import suite as S  # noqa: E402

STATE = {"core": "core value", "check": "check", "post": "after core", "info": "info", "op": "op / step"}


def cmd_list(a) -> None:
    if a.md:
        print("| bench | device runs / captures | measures | values set | device minutes | comparator | kind |")
        print("|---|---|---|---|---|---|---|")
        for b in S.BENCHES:
            print(f"| {b.name} | {b.jobs} | {b.what} | {', '.join(b.sets)} | {b.minutes:g} | "
                  f"{('`' + b.script + '`') if b.script else '—'} | {STATE[b.state]} |")
        tot = sum(b.minutes for b in S.BENCHES if b.state in ("core", "check"))
        print(f"\n(device minutes of the core and check benches: {tot:g} min)")
        return
    for b in S.BENCHES:
        print(f"{b.name:12s} {STATE[b.state]:8s} {b.minutes:4g} min  {b.script or '-':24s} {b.jobs}")
        print(f"{'':12s} sets: {', '.join(b.sets)}")


def cmd_check(a) -> None:
    d = S.Data(a.data)
    for b in S.BENCHES:
        runs = d.runs(b.name)
        if not runs:
            print(f"{b.name:12s} -- (not in {d.path.name})")
            continue
        miss = d.missing(b.name)
        print(f"{b.name:12s} {len(runs)} run(s) {'OK' if not miss else 'MISSING ' + ', '.join(miss)}"
              f"{'' if b.evaluable else '  (no comparator here)'}")


def _benches(a, d: S.Data) -> list[str]:
    names = [n for n in a.benches.split(",") if n] if a.benches else [b.name for b in S.BENCHES]
    return [n for n in names if S.BY_NAME[n].evaluable and d.runs(n) and not d.missing(n)]


def cmd_eval(a) -> None:
    d = S.Data(a.data)
    out = {}
    for t in a.timing.split(","):
        f = F.Fitter(d, base=F.resolve_base(t), workers=a.workers, cache=a.cache)
        t0 = time.time()
        for n in _benches(a, d):
            rows = f.rows(n, {})
            e = statistics.mean(r.err for r in rows) if rows else float("nan")
            worst = max(rows, key=lambda r: r.err) if rows else None
            out.setdefault(n, {})[t] = (e, len(rows), worst)
            if a.rows:
                for r in rows:
                    print(f"  {t:8s} {n:10s} {r.case:52s} orrery {r.orrery:10.2f} device {r.dev:10.2f} k/d {r.orrery / r.dev:5.2f}")
        f.save()
        print(f"# timing {t}: {f.runs} runs, {time.time() - t0:.0f} s", file=sys.stderr)
    ts = a.timing.split(",")
    print(f"{'bench':12s} {'rows':>5s} " + " ".join(f"{F.base_label(t)[:14]:>14s}" for t in ts)
          + "   worst row (the last timing)")
    for n, per in out.items():
        e, cnt, w = per[ts[-1]]
        ws = f"{w.case[:48]} {w.orrery / w.dev:.2f}" if w else ""
        print(f"{n:12s} {cnt:5d} " + " ".join(f"{per[t][0]:14.4f}" for t in ts) + f"   {ws}")


def _report_group(r: dict, base: dict[str, int], g: F.Group) -> list[str]:
    lines = [f"## {g.name}: {g.what} (benches {', '.join(g.benches)})",
             f"error (the benches' mean of mean |log|): start values {r['before']:.4f} -> fitted {r['after']:.4f}"
             f" (base values {r.get('base_err', float('nan')):.4f})", "",
             "| value | start | fitted | base (--base, else the C++ default) | error at the base value (above the best) | plateau (within 1 % of the best) | verdict |", "|---|---|---|---|---|---|---|"]
    for p in g.params:
        v = r["values"][p.key]
        bv = base.get(p.keys[0], F.CPP_DEFAULTS.get(p.keys[0]))
        pl = r["plateau"][p.key]["values"]
        rngs = _ranges(pl)
        if bv is None:
            verdict = "no base value"
        elif v == bv:
            verdict = "**same**"
        elif bv in pl:
            verdict = "base on the plateau"
        else:
            verdict = "**differs**"
        if len(pl) == len(r["plateau"][p.key]["scan"]):
            verdict += " (no effect on these benches)"
        sc = r["plateau"][p.key]["scan"]
        best = r["plateau"][p.key]["best"]
        be = sc.get(str(bv))
        bes = f"{be:.4f} (+{be - best:.4f})" if be is not None else "—"
        lines.append(f"| {p.key if '+' not in p.key else p.keys[0] + ' plus ' + str(len(p.keys) - 1)} | {p.start} | {v} "
                     f"| {bv} | {bes} | {rngs} | {verdict} |")
    for name, (va, vb, e) in r.get("joint_base", {}).items():
        lines.append(f"| (pair) {name} | | ({r['values'][name.split(' x ')[0]]}, {r['values'][name.split(' x ')[1]]}) "
                     f"| ({va}, {vb}) | {e:.4f} (+{e - r['after']:.4f}) | | a pair (the two trade off) |")
    return lines


def _ranges(vals: list[int]) -> str:
    if not vals:
        return "-"
    if len(vals) <= 4:
        return ", ".join(map(str, vals))
    return f"{vals[0]}-{vals[-1]} ({len(vals)} points)"


def cmd_reproduce(a) -> None:
    d = S.Data(a.data)
    f = F.Fitter(d, base=F.resolve_base(a.base), workers=a.workers, cache=a.cache)
    base = F.timing_file(a.base)
    groups = [F.GROUP[n] for n in a.groups.split(",")] if a.groups else F.GROUPS
    res, md = [], [f"# Reproducing the base values ({d.machine}, base {F.base_label(a.base)})", ""]
    t0 = time.time()
    for g in groups:
        miss = [b for b in g.benches if not d.runs(b) or d.missing(b)]
        if miss:
            print(f"[{g.name}] skipped: no data for {miss}")
            continue
        print(f"[{g.name}] {g.what}: benches {g.benches}", flush=True)
        r = f.fit_group(g, {}, passes=a.passes, tol=a.tol, also={**F.CPP_DEFAULTS, **base})
        r["base_err"] = f.group_err(g.benches, {})
        res.append(r)
        md += _report_group(r, base, g) + [""]
        print("\n".join(_report_group(r, base, g)), flush=True)
    md.append(f"(orrery comparisons: {f.runs} runs, {f.run_s:.0f} s of runs, wall clock {time.time() - t0:.0f} s)")
    f.save()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
        print(f"wrote {a.out} and {Path(a.out).with_suffix('.md')}")


def cmd_fit(a) -> None:
    d = S.Data(a.data)
    f = F.Fitter(d, base=F.resolve_base(a.base), workers=a.workers, cache=a.cache)
    base = F.timing_file(a.base)
    groups = [F.GROUP[n] for n in a.groups.split(",")] if a.groups else F.GROUPS
    cur: dict[str, int] = {}
    if not a.start:
        for g in groups:
            for p in g.params:
                for k in p.keys:
                    if k in base:
                        cur[k] = base[k]
    res = []
    for g in groups:
        if any(not d.runs(b) or d.missing(b) for b in g.benches):
            print(f"[{g.name}] skipped (no data)")
            continue
        print(f"[{g.name}] {g.what}", flush=True)
        r = f.fit_group(g, cur, passes=a.passes, tol=a.tol, also={**F.CPP_DEFAULTS, **base})
        cur = r["cur"]
        if not a.no_keep_base:  # a value whose plateau holds the base's value keeps it (the prior where the benches
            for p in g.params:  # cannot tell)
                bv = base.get(p.keys[0], F.CPP_DEFAULTS.get(p.keys[0]))
                if bv is not None and bv in r["plateau"][p.key]["values"] and cur[p.keys[0]] != bv:
                    for k in p.keys:
                        cur[k] = bv
                    r["values"][p.key] = bv
            for name, (va, vb, e) in r.get("joint_base", {}).items():  # a pair that trades: the base's pair if as good
                ka, kb = name.split(" x ")
                if e <= r["after"] * (1 + a.tol) + 1e-9:
                    for p in g.params:
                        if p.key in (ka, kb):
                            for k in p.keys:
                                cur[k] = va if p.key == ka else vb
                            r["values"][p.key] = va if p.key == ka else vb
            r["after_kept"] = f.group_err(g.benches, cur)
            print(f"  [{g.name}] the base's values kept on their plateaus: error {r['after_kept']:.4f}", flush=True)
        res.append(r)
        print("\n".join(_report_group(r, base, g)), flush=True)
    f.save()
    out = dict(base)
    out.update(cur)
    ref = {**F.CPP_DEFAULTS, **base}
    changed = {k: (ref.get(k), v) for k, v in cur.items() if ref.get(k) != v}
    note = (f"Fitted by tools/orrery_calib.py fit on {d.machine} (base {a.base}, groups "
            f"{','.join(r['group'] for r in res)}, start {'the groups start values' if a.start else 'the base values'}). "
            f"Changed from the base: " + (", ".join(f"{k} {b} -> {v}" for k, (b, v) in sorted(changed.items())) or "none"))
    Path(a.out).write_text(json.dumps({"_comment": note, **out}, indent=1) + "\n")
    print(f"wrote {a.out}: {len(changed)} values differ from the base")


def cmd_stepfit(a) -> None:
    """The step stage: from the base, take the fitted values (one unit at a time: a value, or a pair the groups scan
    together) in the order of their bench gain, keeping a unit when the benches' error falls and the step stays within
    its limit (constraint: the step's weighted |log| by kind no worse than the base's x (1 + tol); weight: the benches'
    error + w x the step's falls)."""
    d = S.Data(a.data)
    if not d.step:
        sys.exit(f"{a.data} has no step entry")
    base = {**F.CPP_DEFAULTS, **F.timing_file(a.base)}
    fitted = {k: v for k, v in json.loads(Path(a.fitted).read_text()).items() if not k.startswith("_")}
    diff = {k: v for k, v in fitted.items() if base.get(k) != v}
    pairs = [j for g in F.GROUPS for j in g.joint]
    units: list[dict[str, int]] = []
    seen = set()
    for ka, kb in pairs:
        ks = [k for k in diff if k in (ka, kb)]
        if ks:
            units.append({k: diff[k] for k in ks})
            seen.update(ks)
    units += [{k: v} for k, v in diff.items() if k not in seen]
    f = F.Fitter(d, base=F.resolve_base(a.base), workers=a.workers, cache=a.cache)
    benches = [b.name for b in S.BENCHES if b.state == "core" and b.evaluable and d.runs(b.name) and not d.missing(b.name)]

    def bench_err(ov: dict[str, int]) -> float:
        return statistics.mean(f.bench_err(b, ov) for b in benches)

    st = F.StepCheck(d.step["cap"], d.step["dev"], d.step.get("chips", "0"), cache_dir=a.step_cache)

    def step(ov: dict[str, int]) -> float:
        return st.run({**base, **ov})["kind"]

    b0, s0 = bench_err({}), step({})
    lim = s0 * (1 + a.tol)
    print(f"base {a.base}: benches {b0:.4f}, step kind {s0:.4f} (limit {lim:.4f}); fitted all: benches "
          f"{bench_err(diff):.4f}; {len(units)} units, benches {', '.join(benches)}", flush=True)
    gains = sorted(((b0 - bench_err(u), i) for i, u in enumerate(units)), reverse=True)
    cur: dict[str, int] = {}
    bc, sc = b0, s0
    rows = []
    for gain, i in gains:
        u = units[i]
        if gain <= 0:
            rows.append((u, gain, None, None, "bench gain <= 0"))
            continue
        cand = {**cur, **u}
        bn, sn = bench_err(cand), step(cand)
        if a.mode == "constraint":
            ok = sn <= lim and bn < bc
        else:
            ok = bn + a.w * sn < bc + a.w * sc
        rows.append((u, gain, bn, sn, "taken" if ok else "left"))
        print(f"  {'TAKE' if ok else 'leave'} {u}: benches {bn:.4f} (alone gain {gain:+.4f}), step {sn:.4f}", flush=True)
        if ok:
            cur, bc, sc = cand, bn, sn
    f.save()
    out = {**{k: v for k, v in F.timing_file(a.base).items()}, **cur}
    note = (f"orrery_calib.py stepfit ({a.mode}{'' if a.mode == 'constraint' else f', w {a.w}'}, tol {a.tol}) of "
            f"{a.fitted} on {d.machine}, base {a.base}: taken " + (", ".join(f"{k} {base.get(k)} -> {v}" for k, v in
                                                                         sorted(cur.items())) or "none") +
            f"; benches {b0:.4f} -> {bc:.4f}, step kind {s0:.4f} -> {sc:.4f}")
    Path(a.out).write_text(json.dumps({"_comment": note, **out}, indent=1) + "\n")
    md = [f"| unit | benches' gain alone | benches after taking it | step (kind) | verdict |", "|---|---|---|---|---|"]
    for u, g, bn, sn, why in rows:
        md.append(f"| {', '.join(f'{k} {base.get(k)} -> {v}' for k, v in u.items())} | {g:+.4f} | "
                  f"{'' if bn is None else f'{bn:.4f}'} | {'' if sn is None else f'{sn:.4f}'} | {why} |")
    Path(a.out).with_suffix(".md").write_text("\n".join([note, ""] + md) + "\n")
    print(note)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--md", action="store_true")
    for name in ("check", "eval", "reproduce", "fit", "stepfit"):
        p = sub.add_parser(name)
        p.add_argument("--data", default=str(S.REPO / "calib/data/bh-galaxy.json"))
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--cache", default="")
        if name == "eval":
            p.add_argument("--timing", default=F.DEFAULT,
                           help="comma separated: default (timing.json) or timing files")
            p.add_argument("--benches", default="")
            p.add_argument("--rows", action="store_true")
        if name in ("reproduce", "fit"):
            p.add_argument("--base", default=F.DEFAULT, help="default (timing.json) or a timing file")
            p.add_argument("--groups", default="")
            p.add_argument("--passes", type=int, default=3)
            p.add_argument("--tol", type=float, default=0.01)
            p.add_argument("--out", default="" if name == "reproduce" else None, required=name == "fit")
        if name == "stepfit":
            p.add_argument("--base", default=F.DEFAULT, help="default (timing.json) or a timing file")
            p.add_argument("--fitted", required=True, help="a timing file from fit")
            p.add_argument("--mode", choices=["constraint", "weight"], default="constraint")
            p.add_argument("--tol", type=float, default=0.0, help="constraint: the step may be worse by this fraction")
            p.add_argument("--w", type=float, default=1.0, help="weight: the step's weight against the benches' mean")
            p.add_argument("--step-cache", default=str(S.REPO / "calib" / ".step_cache"))
            p.add_argument("--out", required=True)
        if name == "fit":
            p.add_argument("--start", action="store_true")
            p.add_argument("--no-keep-base", action="store_true",
                           help="keep the fitted value even where the base's value is on its plateau")
    return ap


def main() -> None:
    a = build_parser().parse_args()
    {"list": cmd_list, "check": cmd_check, "eval": cmd_eval, "reproduce": cmd_reproduce, "fit": cmd_fit,
     "stepfit": cmd_stepfit}[a.cmd](a)


if __name__ == "__main__":
    main()
