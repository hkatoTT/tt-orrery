"""approx_step with perfect samples: the composition's own error, without any sample run.

    PYTHONPATH=. python tools/orrery_approx_oracle.py EXACT.json SEED.pkl OUT.pkl -- - <capture> <approx_step form ..> \
        --strat-member K --runs-cache OUT.pkl --cache-only --json OUT.json

The experts op's sample runs (the kind approx_step samples in rounds, --routing-fit strat / samples) are not simulated:
each chip of a sampled enqueue goes at 0 and ends at the exact record's tail there (its end less its mesh column's last
go, the load group approx_step's routing uses). With --post-context the enqueues after the round's sample are made from
the exact's runs after that layer: a local one keeps the exact's distance of its go from the chip's own experts-op end
and its duration, a fabric one keeps that distance of its go and its tail after its mesh row's last go (the row
all-reduce). Every other run (the reduced sequence, the local system's, the message log) comes from SEED, a runs cache
of the same capture and form (any member: they do not depend on the member; a timing design's own, for its timing),
or, without --cache-only, is simulated as usual when SEED does not hold it (a form whose other runs differ).
DRISC tables are not written (nothing runs). Composing a design and its base this way for many members (--strat-member
0, 1, .., e.g. 21 for 8 rounds of 42 layers) against their exact records gives the composition's bias for that design:
the form's error that no better sample run can remove. A census (--rounds = the kind's enqueues) gives back the exact
within a few tenths of a percent (the local kinds' and collectives' own runs). The sample runs' part of the error is
then the real screen's less this one."""
import collections
import json
import pickle
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
i = sys.argv.index("--")
ex_path, seed, out = sys.argv[1:i]
rest = sys.argv[i + 1:]
sys.argv = [str(Path(__file__).resolve().parent / "orrery_approx_step.py")] + rest
from orrery import approx  # noqa: E402
from orrery.capture import Capture  # noqa: E402

cap = Capture.load(rest[1])
col = {c.id: c.coord[1] for c in cap.spec.chips}
row = {c.id: c.coord[0] for c in cap.spec.chips}
samp_n = {e["n"] for e in cap.seq if any("gu_compute" in k for rg in e["ranges"] for k in cap.program(rg["pid"]).kernel_names)}
fab_n = {e["n"] for e in cap.seq if approx.is_fabric(cap, e)}
EX = collections.defaultdict(dict)
for c, v in json.loads(Path(ex_path).read_text())["progs"].items():
    for n, g, e in v:
        EX[n][int(c)] = (g, e)
etail = {}
for n in samp_n:
    lg = collections.defaultdict(int)
    for c, (g, e) in EX[n].items():
        lg[col[c]] = max(lg[col[c]], g)
    for c, (g, e) in EX[n].items():
        etail[(n, c)] = e - lg[col[c]]
with open(seed, "rb") as f:
    cache = pickle.load(f)
cache = {k: v for k, v in cache.items() if not (isinstance(k, tuple) and k and k[0] == "sys" and {e[0] for e in k[2]} & samp_n)}
with open(out, "wb") as f:
    pickle.dump(cache, f)
made = [0]


def oracle_run(m, es, **kw):
    """A round's run made from the exact (see the module's docstring)."""
    main = [e for e in es if e["n"] in samp_n]
    sc = m.__dict__.get("_snapc") if hasattr(m, "__dict__") else None
    if sc is not None and es is sc["prelude"]:  # (--snap-changed's prelude: it only sets the device state for the
        # live runs that follow, and nothing here runs live; its records are not used)
        return {"_wall": {"engine_s": 0.0}, "_done": True, "_skipped": {}}
    if not main:  # (another run the seed does not hold: simulated as usual; with --cache-only that fails as usual)
        return _sim_run(m, es, **kw)
    k0 = next(i for i, e in enumerate(es) if e["n"] in samp_n)
    if any(e["n"] not in samp_n for e in es[k0:k0 + len(main)]):
        raise RuntimeError("approx_oracle: the round's sample enqueues are not together")
    ctx, es = es[:k0], es[k0:]
    o, own = collections.defaultdict(list), {}
    # (--sample-context: the enqueues before the sample keep the exact's go and end relative to the sample's go on
    # each chip, before 0; the composition takes the sample's and the post context's records)
    for e in ctx:
        n = e["n"]
        for rg in e["ranges"]:
            for c in rg["devices"]:
                if n in EX and c in EX[n] and c in EX[main[0]["n"]]:
                    g0 = EX[main[0]["n"]][c][0]
                    o[c].append((n, EX[n][c][0] - g0, EX[n][c][1] - g0))
    for e in main:
        for rg in e["ranges"]:
            for c in rg["devices"]:
                o[c].append((e["n"], 0, etail[(e["n"], c)]))
                own[c] = e["n"]
    trig = {c: EX[main[0]["n"]][c][1] for c in EX[main[0]["n"]]}
    fend = {c: etail[(own[c], c)] for c in own}
    for e in es[len(main):]:
        n = e["n"]
        chips = [c for rg in e["ranges"] for c in rg["devices"]]
        go = {c: fend[c] + (EX[n][c][0] - trig[c]) for c in chips}
        if n in fab_n:
            lg_e, lg_f = collections.defaultdict(int), collections.defaultdict(int)
            for c in chips:
                lg_e[row[c]] = max(lg_e[row[c]], EX[n][c][0])
                lg_f[row[c]] = max(lg_f[row[c]], go[c])
            for c in chips:
                o[c].append((n, go[c], lg_f[row[c]] + (EX[n][c][1] - lg_e[row[c]])))
        else:
            for c in chips:
                o[c].append((n, go[c], go[c] + (EX[n][c][1] - EX[n][c][0])))
    made[0] += 1
    return {**o, "_wall": {"engine_s": 0.0}, "_done": True, "_skipped": {}}


_sim_run = approx._run_sequence
approx._run_sequence = oracle_run
_run_approx = approx.run_approx


def _no_prep(*a, **k):  # (the DRISC tables are not written: the samples are made, not run)
    k["samp_prep"] = None
    return _run_approx(*a, **k)


approx.run_approx = _no_prep
runpy.run_path(sys.argv[0], run_name="__main__")
print(f"approx_oracle: {made[0]} sample runs made from {ex_path}")
