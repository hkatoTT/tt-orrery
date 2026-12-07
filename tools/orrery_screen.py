"""Design screening with orrery's approximate mode: a design
capture (or a timing change of the local kinds) against a base capture of the same step, the step's difference with its
standard error over the ensemble members, in one command.

    PYTHONPATH=<worktree> python tools/orrery_screen.py --base <base capture> --design <design capture> --users 128 \
        [--routing syn|real] [--members 3] [--work DIR] [--threads 4] [--dry-run]
    PYTHONPATH=<worktree> python tools/orrery_screen.py --base <capture> --local-set tt_scale_pct=99 --users 32

- The base's runs (one approximate run a member, approx_step --runs-cache) are made once and kept under --work (keyed by
  the base capture, the form and the timing): the first design pays them (128 users W1: about 4 minutes a member on 4
  threads; 32 users: about 6; 8 users: about 2), every later design reuses them.
- A design run takes from the base every run whose enqueues are the same (kind, runtime args, snapshot; approx_step
  --base-runs). A design of local kinds only (no fabric kernel, not the experts op) runs only windows of the local
  sequence: seconds a member, no sampling noise of its own. A design that changes the experts op or a collective runs
  the whole system's runs again (the samples): minutes a member (the plan line says how long, from the base's run).
- The result: per member the design's step against the base's (the same samples' layers), the rounds' paired
  differences, and over the members the mean difference ± its standard error (decide on >= 3 members).
- The form per step shape (--users, --routing): values fitted on exact records of GLM-5.3-Flash decode and prefill
  steps (FORMS).
  W1 captures (the DRAM cores' program): --drisc RECORD IMAGES IMAGE_RECORD, or found in the capture directory
  (w1.json with one drisc-l1-*.bin and one w1-*.json beside it). The
  design takes its own w1.json (its W1 record: tables, addresses) with the base's images unless it has all three
  (--design-drisc to name them).
- No exact record is needed (approx_step's exact "-"); --exact gives the base's absolute error too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# the approximate forms per step shape (GLM-5.3-Flash decode steps, and its prefill chunk). Common to the decode forms:
# the experts op sampled per mesh column from its own layers, the local kinds on one chip of each harvest, collectives
# as barriers among the chips they tie, with the exact runs' fills (orrery_step's --fill-l1 --ring-gaps defaults).
# --routing-wbytes auto: the experts op's load counts the weight bytes it reads (BFP4 / the progressive form's base 576
# of BFP8's 1088 a tile, and the progressive form's corrections by route_build's budget); the BFP8 weights give the same
# figure as without it. A 32-user step with the progressive form (F 0.5) against the BFP8 weights: -23.47 +- 0.02 %
# against the exact's -23.66 % (-23.24 % without it; the same runs composed again)
COMMON = ("--local harvest --local-apart --routing 1 --routing-fit strat --routing-load eff --routing-wbytes auto "
          "--sync groups --fill-logits --fill-l1 --ring-gaps --round-split --gap 700")
FORMS = {
    # 32 users K = 7, synthetic weights and routing (exact 42.878 ms): every value fitted on that shape's exact record,
    # the absolute error of the base over 3 members; a DRAM timing design (dram_dma_bytes_per_cycle 42 -> 48, "dram48"
    # below) -0.69 +- 0.13 % against the exact's -0.760 %. (--fill-state: as the exact.) coll-skew is left out: it moves
    # every base 0.3-0.4 % low, as the collectives run back to back there (--coll-context with coll-skew puts their
    # tails right but does not beat these forms on design differences). --strat-same --routing-feats split
    # --feats-within keep (as the 32-user real form): with perfect samples (tools/orrery_approx_oracle.py, 21 members)
    # dram48 -304 +- 12 us against the exact's -298.2, the row all-reduce after the op -15 +- 4 against -16; with real
    # samples (6 members of each form) the design differences are the same, the members' spread about half and the
    # absolute time closer (dram48 -253 +- 15 us, base +0.04 %; a progressive-form design -9,978 +- 12 us against the
    # exact's -9,950.6). 4 rounds, not 8: the step +0.3 % from the exact, a pair's CPU -41 %.
    ("32", "syn"): ("--fill-state --rounds 4 --local-spread 3 --spread-samples 3 --routing-eff 2.78 --routing-slope 6601 "
                    "--strat-same --routing-feats split --feats-within keep"),
    # 32 users K = 7, real routing (real weights, random token ids, the progressive form F 0.5, no W1): the columns'
    # experts op tails follow their active experts (R^2 ~0.91); with --routing-wbytes auto the load is the weight read
    # in BFP8 experts (the BFP4 base: 0.53 x active), eff 1.60, slope 5662 a BFP8 expert's read. --spread-at mid: the
    # local / fabric spread runs at the middles of the step's parts and the kind's first left out of the pool (the KDA
    # recurrent step's first and last layers are atypical). --strat-same (a round's columns one layer) and
    # --routing-feats split (the samples fit on the weight reads and the items apart, the layer's mean by that line and
    # each column's deviation from it by a fit within the rounds: within a layer the columns part steeper, and the row
    # all-reduce after the experts op waits on the mesh's last arrival) take 3 members' spread to about 6 members'
    # without them. --feats-within keep: the within fit carries a sample's columns to another layer's loads but keeps
    # the sample's other reasons for its columns' spread, so a layer not sampled has its loads from one layer and the
    # rest from another, and a design's change of the columns' spread comes out short (the row all-reduce after the op).
    # With perfect samples (tools/orrery_approx_oracle.py: the exact's own tails at the sampled places), 21 members, fit
    # -> keep: a down ring design +431 +- 12 -> +453 +- 15 us (exact +466.4; the all-reduce +56 -> +73, exact +72), a
    # gate | up ring design +568 -> +589 (+594.4), a W1 DRISC DMA design -329 -> -321 (-321.2), a W1 DRISC image design
    # +600 -> +630 (+626.6). Real samples, 12 members: +411 +- 23 -> +425 +- 27 / +583 -> +582 us; the base +0.09 ->
    # +0.11 %. The 2-pass form (--skew-pass 1 --skew-pass0-rounds 1) puts the base closer (+0.02 against +0.17 %) but
    # not the designs, and --sample-context 2 gives the same differences: neither taken.
    ("32", "real"): ("--fill-state --rounds 4 --local-spread 3 --spread-samples 3 --routing-eff 1.60 --routing-slope 5662 "
                     "--spread-at mid --strat-same --routing-feats split --feats-within keep"),
    # 8 users K = 7 (1 user a row, W1 with a 12-slot landing; no --fill-state, ORRERY_TIMING_SET dispatch_ring_beam=8 as
    # the device run's). The experts op here follows the layer more than its load (531 -> 424 k cycles from the first
    # MoE layer to the last, its active experts 80 -> 65; the first MoE layer reads 36-50 experts a column yet takes the
    # full time): the 32-user values (eff 2.78, slope 6601) carry the first layer's sample to the others +2.7 % high, so
    # the load is the weight reads alone with a small slope. The members spread +-1 % (the experts op's 6 % per column
    # and layer that no load explains): decide designs on 3 members or more. --strat-order spread --strat-pool near
    # --rounds 16: the rounds take the experts op's layers evenly spread over the step (a member's phase), every column
    # the same layer (as the step's columns run one), and each layer the sample of its stratum: the layer-to-layer fall
    # is followed and a layer's columns stay tied. --load-split shrink: within a layer the columns' times do not follow
    # their loads (corr 0.08, 0.41 across the layers), so a per-column slope adds noise to the columns' ends (the mesh's
    # last end less its mean 5.5 k cycles a layer over the exact's, the col_row after the op +109 us); the slope moves
    # the layer's mean and each column's deviation a within slope shrunk by its t (here 0). With W1 (orrery_screen adds
    # --post-context 4 --post-pool sample; exact 33.030 ms): the base +0.17 +- 0.08 %, dram48 -239 +- 18 us against the
    # exact's -248.5, a W1 DRISC DMA design (42 -> 28 bytes a cycle) -89 +- 19 us against -68.7 (with --post-pool mean
    # +79 +- 21: the copy left at the mHC's go parts the chips, and the experts op after them waits for its column's
    # last). 8 rounds (the 16 rounds' even / odd halves): the base -0.30 / +0.38 +- 0.2 %, the DMA design +20 / -132 us:
    # 16 rounds stay. A member about 250 s (3 threads).
    ("8", "syn"): ("--rounds 16 --local-spread 3 --spread-samples 3 --routing-eff 0 --routing-slope 1779 "
                   "--strat-order spread --strat-pool near --load-split shrink"),
    # (real routing: the same values, not checked against a real-routing exact)
    ("8", "real"): ("--rounds 16 --local-spread 3 --spread-samples 3 --routing-eff 0 --routing-slope 1779 "
                    "--strat-order spread --strat-pool near --load-split shrink"),
    # 128 users K = 3, synthetic (uniform) routing, W1 (a 5-slot landing): every column 73 experts, 10 items (the load
    # and slope do not matter here); base +0.04 +- 0.05 % (one pass; two passes -0.08 %). coll-skew 0.15,9000: the
    # exact's row all-reduce tail shortens with the arrival spread (slope -0.15), the approximate one does not: the base
    # +0.42 -> +0.30 %, the W1 designs' differences unchanged. A W1 capture gets --post-context 4 --post-pool sample
    # here too (rounds without --strat-same: the first column's enqueues after the op on every chip). On the W1 form
    # with the experts op's H1 row relay (exact 47.960 ms): base +0.43 %, a W1 DRISC DMA design -214 +- 7 us against
    # -187.2 (+14 %: the row all-reduce after the op -30 against -8), dram48 -265 +- 32 us against -263.7. --strat-same
    # (4 layers sampled): +0.33 %, -95 +- 50 / -175 +- 45 us; the 2-pass form (--skew-pass 1 --skew-pass0-rounds 1):
    # +0.05 % but -47 +- 25 / -155 +- 32 us: this form stays, the 2-pass form for absolute times only.
    ("128", "syn"): "--rounds 4 --routing-eff 3.47 --routing-slope 3623 --coll-skew 0.15,9000",
    # 128 users K = 3, real routing (exact 52.396 ms, --fill-state): the 2-pass form and the local kinds timed after
    # their true predecessors (--local-context 2: under the kernel config ring a local op's wait depends on the programs
    # before it); the first pass (its composition only gives the second pass its offsets) with one round of samples
    # (--skew-pass0-rounds 1: the base run's CPU -27..-34 %, the base +0.047 +- 0.008 % against four rounds); base +0.13
    # +- 0.27 %; dram48 -0.449 +- 0.032 % against the exact's -0.440 % (four rounds in the first pass). --strat-same
    # --routing-feats split, as the 32-user real-routing form: the row all-reduce after the experts op waits on the
    # mesh's last arrival, which the within-layer fit carries. --feats-within keep is not taken here: with perfect
    # samples (tools/orrery_approx_oracle.py, 21 members, a KDA finish design, exact -169.3 us) fit gives the base -0.13
    # % and -139 +- 6 us, keep -0.01 % and -142 +- 8 us, but a member's base spreads 3 times as much (sd 0.42 against
    # 0.13 ms): with 4 rounds a member carries only 4 layers' whole column patterns, and 128 users' layers part their
    # columns very differently.
    ("128", "real"): ("--fill-state --rounds 4 --routing-eff 4.59 --routing-slope 5882 --skew-pass 1 --skew-pass0-rounds 1 "
                      "--local-context 2 --strat-same --routing-feats split"),
    # any other step (another model, without the GLM-5.3-Flash experts op: every kind its run, no load samples): the
    # local kinds each from 3 runs spread over the step. A small dense model's 1-chip decode (758-972 enqueues): the
    # step within -0.07..+0.11 % of the exact, an rms_norm-sharded design -11.53 % against the exact's -11.37 %, a
    # DRAM-sharded one +43.10 % against +43.27 %; 7-10 s against the exact's 22 s (1 thread)
    ("any", "syn"): "--rounds 1 --local-spread 3",
    ("any", "real"): "--rounds 1 --local-spread 3",
    # any step on 2 chips or more (its collectives tie the chips): the local kinds from 6 runs. A small dense model's
    # 2-chip TP decode: its exact is chaotic, HiFi2 less HiFi4 +0.06 .. +0.63 % under the dispatcher's go 122 .. 128
    # (+0.351 +- 0.091 %, 7 runs; the 1-chip step moves <= 0.04 %); this form +0.408 +- 0.015 % over 5 members perturbed
    # so (3 runs: +0.582 +- 0.085 %, 12: +0.279 +- 0.041 %, every enqueue: +0.224 %); the collectives' tails after their
    # programs before them (--coll-context 1: the reduce_scatter's 9.25 us tail is 8.8-9.1 in the exact) put the base
    # from +0.10 to +0.02 % of the exact over the same gos (design +0.432 +- 0.014 %, 3 members); 13 s a member against
    # the exact's 57 s (2 threads). GLM-5.3-Flash's prefill chunk: its own form, not COMMON's decode one: every chip
    # local (the chunk's ops differ by chip: the MoE's gate | up / down by each chip's routing), the MoE ops' times from
    # a least squares fit on each (chip, layer)'s seg page (tile rows, active experts; 4 runs spread over the chunk)
    # with the runs' residuals by turns (the collective after them waits for the slowest chip: the fit alone gives 0.86
    # of the exact's arrival spread), the collectives timed after their 13 programs before them (back to the layer's
    # router: the combine's work follows the routing the router wrote, ColRowRS's tail 1.22 -> 1.60 M cycles against the
    # exact's 1.59 M) and the L1 fill of the exact (the router's top-k on U(0, 1) scores). On a 1,634-enqueue chunk:
    # exact 303.52 ms (4.7 h on 4 threads), this form 299.72 ms (-1.25 %; without the residuals -2.73 %, without the
    # context and the fill -7.1 %, every op on its first run -12.3 %), 22.7 min on 4 threads. One member (no strat
    # sampling); a design's difference not checked against an exact pair. The MoE's combine as its own local program
    # (GLM53_CRR_CARRY=0, mp_cb_*: a gather by the tpair table the layer's mp_plan writes from the route its router, the
    # route's all-gather and untilize wrote; no snapshot carries the route or the table) runs after its layer's router
    # on the whole system (--local-context-kinds mp_cb:6): run apart it reads an empty table (9.2 ms a combine), after
    # mp_plan only (mp_cb:3) a table from a stale route (0.17 ms); from the router 0.51 ms as the exact's. A capture
    # with the combine carried in ColRowRS (the default) has no such local kind: the same values.
    ("prefill", "syn"): ("--local all --local-apart --sync groups --fill-logits --fill-l1 --ring-gaps --gap 700 "
                         "--local-loads orrery/prefill_loads.py:features --local-spread-loads 4 "
                         "--local-load-resid turns --coll-context 13 --local-context-kinds mp_cb:6"),
    ("prefill", "real"): ("--local all --local-apart --sync groups --fill-logits --fill-l1 --ring-gaps --gap 700 "
                          "--local-loads orrery/prefill_loads.py:features --local-spread-loads 4 "
                          "--local-load-resid turns --coll-context 13 --local-context-kinds mp_cb:6"),
    ("any-multi", "syn"): "--rounds 1 --local-spread 6 --coll-context 1",
    ("any-multi", "real"): "--rounds 1 --local-spread 6 --coll-context 1",
}
# W1's window (--post-context D with a DRISC capture and a --strat-same form): the D enqueues after each experts op. 4:
# the copy can outlast the mHC (a slower DRISC DMA: the window 94 k -> 120 k cycles), then the decode_matmuls after it
# are slowed too. A 32-user W1 step, DRISC DMA 42 -> 28 bytes a cycle: the exact -294 us; D 2 -394 +- 37 us (the
# decode_matmuls +0 against +45 us), D 4 -313 +- 59 us; the base +0.29 -> +0.16 % of 36.620 ms
POST_CONTEXT = 4
HEAVY = ("orrery_step", "approx_step", "golden.py", "orrery_oracle", "rank32", "step_golden")


def heavy_count() -> int:
    try:
        out = subprocess.run(["ps", "axo", "args"], capture_output=True, text=True, check=False).stdout
    except OSError:
        return 0
    # (the engines only: a python process running one of them, not its time / env / nice wrappers)
    return sum(1 for line in out.splitlines() if "python" in line.split(" ", 1)[0].lower()
               and any(h in line for h in HEAVY) and "orrery_screen" not in line)


def own_snapshots(case: Path) -> bool:
    """An assembled capture whose snapshots are the no-device capture's own (assembled.json snaps_from null: a mock
    assembled on a device capture's system parts only). A mock runs no kernel, so its snapshots hold no routing: the
    experts op's landing (route_build's w_all, written by the router op before it) is empty there, and a sample run
    of the op from that snapshot does almost nothing (32 users: 63 against the exact's 349 us a call)."""
    rec = case / "assembled.json"
    if not rec.exists():
        return False
    try:
        return not json.loads(rec.read_text()).get("snaps_from")
    except (OSError, ValueError):
        return False


def capture_traits(case: Path) -> dict:
    """What the capture's step programs are (the programs its enqueues run, each read once): "mock", every one made by a
    mock (a no-device capture, or one assembled from it: the program records' 'target'; orrery_step.mock_capture's rule,
    whose default --snap-changed follows it); "picks", one runs a kernel that reads a sparse attention's top-k picks
    (orrery.fill PICKS_READERS: GLM-5.3-Flash's long-context DSA, shard_cand / select_tokens)."""
    from orrery import fill  # noqa: PLC0415
    memo = capture_traits.__dict__.setdefault("memo", {})
    if case in memo:
        return memo[case]
    out = {"mock": False, "picks": False}
    try:
        pids = set()
        with open(case / "dump" / "seq.jsonl") as f:
            for line in f:
                pids.update(rg["pid"] for rg in json.loads(line).get("ranges", []))
        targets, names = set(), set()
        for pid in pids:
            d = json.loads((case / "dump" / f"program_{pid}.json").read_text())
            targets.add(d.get("target"))
            names.update(k.get("name") for k in d.get("kernels", []))
        out = {"mock": bool(pids) and targets == {"mock"}, "picks": bool(names & set(fill.PICKS_READERS))}
    except (OSError, ValueError, KeyError):
        pass
    memo[case] = out
    return out


def op_stretch(case: Path) -> int:
    """The most enqueues between two consecutive experts ops of the capture's step (the programs with gu_compute,
    GLM-5.3-Flash's decode experts op): a --post-context that large holds in each round the whole stretch to the next
    op (the W1X DRISC copies run beside it); 0 when the step has fewer than two."""
    memo = op_stretch.__dict__.setdefault("memo", {})
    if case in memo:
        return memo[case]
    out = 0
    try:
        names, pos = {}, []
        with open(case / "dump" / "seq.jsonl") as f:
            for i, line in enumerate(f):
                for pid in {rg["pid"] for rg in json.loads(line).get("ranges", [])}:
                    if pid not in names:
                        d = json.loads((case / "dump" / f"program_{pid}.json").read_text())
                        names[pid] = any("gu_compute" in (k.get("name") or "") for k in d.get("kernels", []))
                    if names[pid]:
                        pos.append(i)
                        break
        out = max((b - a - 1 for a, b in zip(pos, pos[1:])), default=0)
    except (OSError, ValueError, KeyError):
        pass
    memo[case] = out
    return out


def auto_snap_changed(traits: dict, form: list) -> bool:
    """Whether orrery_screen gives the form --snap-changed: every no-device (mock) base (capture_traits' "mock", each
    program its enqueues run made by a mock: orrery_step.mock_capture's rule), as orrery_step's default for one, unless the
    form already says either way (--extra=--snap-changed / --no-snap-changed). A mock's snapshots are its old copies of
    host writes: each system's runs write a buffer again only when its bytes changed, and the step's input stage runs
    first on each system (approx_step --prelude auto), so the positions its input unpack makes stay (a long-context
    step's DSA ops read them: the 1M scores at position 0, 39 against 382 us; its split waits for the QSEND's landing,
    and with every record at every enqueue its context run never ends).
    - A mock with its own snapshots (assembled.json snaps_from null): on a 128-user W1 step the exact's two runs, every
      record 46.596 / changed only 46.635 ms, the approximate +0.53 / +0.26 %.
    - A mock assembled on a device capture's snapshots (the device's bytes where the device had a record, the mock's own
      copies elsewhere, e.g. 36,352 of 1,758,720 records, a buffer a design makes among them): on a 32-user W1 step the
      exact every record 36.682 / changed only 36.674 ms, a DRISC DMA design (42 -> 28 bytes a cycle) -309.4 / -280.6 us
      (the exact's run-to-run spread 35-63 us); the approximate 3 members 36.859 (+0.48 %) / 36.843 ms (+0.46 %), the
      DMA design -239 +- 42 / -246 +- 46 us. The two forms agree there, and changed-only is orrery_step's own default
      for such a capture.
      --extra=--no-snap-changed: every record at every enqueue. A device base keeps every record at every enqueue, its
      mock designs too (the form follows the base)."""
    return bool(traits.get("mock")) and "--snap-changed" not in form and "--no-snap-changed" not in form


def find_drisc(case: Path):
    w1 = case / "w1.json"
    bins = sorted(case.glob("drisc-l1-*.bin"))
    recs = sorted(p for p in case.glob("w1-*.json"))
    if w1.exists() and len(bins) == 1 and len(recs) == 1:
        return [str(w1), str(bins[0]), str(recs[0])]
    return None


def has_w1x(record) -> bool:
    """A W1 record (w1.json) whose tables carry W1X's X table (the model's GLM53_W1X: orrery.drisc.w1x_region): its
    approximate runs take --w1x-seals (the x_proj readers' seals as the step's DRAM cores leave them)."""
    from orrery import drisc as _d  # noqa: PLC0415
    try:
        rec = json.loads(Path(record).read_text())
    except (OSError, ValueError):
        return False
    return any(_d.w1x_region(t) for t in rec.get("tables", []))


def w1x_seal0(record) -> bool:
    """A W1X record whose windows wait for the x region's seal to be 0 (orrery.drisc.w1x_waits_any: the DRAM-core
    program's seal-0 form): approx_step's rounds then wait for the first reader after the op whatever its seal tag.
    Such a base's key carries it."""
    from orrery import drisc as _d  # noqa: PLC0415
    try:
        rec = json.loads(Path(record).read_text())
    except (OSError, ValueError):
        return False
    for t in rec.get("tables", []):
        lay = _d.w1x_layout([int(x) for x in t])
        if lay is not None and any(_d.w1x_waits_any([int(x) for x in t], r) for r in lay["regions"]):
            return True
    return False


def design_w1_only(base: Path, design, drisc, design_drisc=None, no_drisc: bool = False,
                   design_no_drisc: bool = False):
    """The design's W1 DRAM-core files (record, images, image record) when the base has none and the design does (a
    landing the base's form lacks; --design-drisc or its directory's three), else None (the base's own, or neither, or
    --no-drisc / --design-no-drisc). A design with a w1.json but no images of its own, on such a base, has no DRAM-core
    image to run: None, with a warning (its landing would never fill)."""
    if drisc or design is None or no_drisc or design_no_drisc:
        return None
    dd = list(design_drisc) if design_drisc else find_drisc(design)
    if dd is None and (design / "w1.json").exists():
        print(f"WARNING: the design {design} has a W1 record (w1.json) but no DRAM-core image beside it "
              "(drisc-l1-*.bin, w1-*.json) and the base none: its landing runs unfilled; give --design-drisc", flush=True)
    return dd


def drisc_differs(base_files, design_files, design_no_drisc: bool = False) -> bool:
    """Whether a design's W1 DRAM-core files (record, images, image record) differ from the base's by content (none of
    its own: the base's are taken, the same), or the design runs without them (--design-no-drisc)."""
    if design_no_drisc:
        return True
    if not design_files:
        return False

    def digests(files):
        return [hashlib.blake2b(Path(f).read_bytes(), digest_size=8).hexdigest() for f in files]
    return digests(design_files) != digests(base_files)


def lib_stamp() -> str:
    lib = os.environ.get("ORRERY_LIB") or ""
    if not lib:
        for p in (ROOT / "engine" / "build" / "liborrery.so", ROOT / "engine" / "build" / "liborrery.dylib"):
            if p.exists():
                lib = str(p)
                break
    try:
        st = Path(lib).stat()
        return f"{lib}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return lib


def timing_stamp() -> str:
    from orrery.cache import default_timing  # noqa: PLC0415
    return hashlib.blake2b(json.dumps(default_timing(), sort_keys=True).encode(), digest_size=8).hexdigest()


def classify(base: Path, design: Path, level: str, post: int = POST_CONTEXT) -> dict:
    """What the design changes (approx.base_plan): its enqueues without a base counterpart, by kind, and whether any
    of them (or a base enqueue it dropped) is a fabric kind or the experts op (the whole system's runs again)."""
    from orrery import approx  # noqa: PLC0415
    from orrery.capture import Capture  # noqa: PLC0415
    approx.load_local_waits()
    bc, dc = Capture.load(base), Capture.load(design)
    plan = approx.base_plan(bc, dc, level)
    mp = plan["map"]
    used = set(mp.values())

    def name(c, e):
        return "+".join(sorted({k for rg in e["ranges"] for k in c.program(rg["pid"]).kernel_names}))[:70]

    def expert(c, e):
        return any("gu_compute" in k for rg in e["ranges"] for k in c.program(rg["pid"]).kernel_names)
    changed, dropped, fabric, experts = {}, {}, False, False
    for c, seq, keep in ((dc, dc.seq, set(mp)), (bc, bc.seq, used)):
        for e in seq:
            if e["n"] not in keep:
                nm = name(c, e)
                (changed if c is dc else dropped)[nm] = (changed if c is dc else dropped).get(nm, 0) + 1
                experts = experts or expert(c, e)
                # (a kind timed by its context run, approx.WAIT_KINDS: that whole-system run again, as a collective's)
                fabric = fabric or approx.is_fabric(c, e) or approx.kind_key(c, e) in approx.WAIT_KINDS
    # (post_context: a changed enqueue within post places after an experts op runs in the rounds' whole-system runs)
    after_op, last = set(), None
    for i, e in enumerate(dc.seq):
        if expert(dc, e):
            last = i
        elif last is not None and i - last <= post and e["n"] not in mp:
            after_op.add(e["n"])
    # (kernels whose fabric use cannot be read: no disassembly, no ELF; a copy of an assembled mock whose links were
    # followed lost its own kernels' ELFs, and a collective among them taken as local never ends there)
    unk = sorted({k for c in (bc, dc) for e in c.seq for rg in e["ranges"]
                  for k in approx.prog_facts(c, c.program(rg["pid"])).get("dunk", ())})
    return {"stats": plan["stats"], "changed": changed, "dropped": dropped, "system": fabric or experts,
            "after_op": len(after_op), "unknown": unk, "preludes": (prelude_ns(bc), prelude_ns(dc)),
            "kind": "system" if experts else ("collective" if fabric else "local")}


def prelude_ns(c) -> tuple:
    """A capture's --snap-changed prelude (approx_step --prelude auto): its enqueues before its first fabric one, by
    number. A design whose prelude is not the base's cannot take the base's runs (approx.run_approx refuses a runs
    cache made with another prelude: the snapshots' marker), so it runs on its own."""
    from orrery import approx  # noqa: PLC0415
    out = []
    for e in c.seq:
        if approx.is_fabric(c, e):
            break
        out.append(e["n"])
    return tuple(out)


SLOT = []  # (--slot) an optional wrapper command each engine run goes through: ["bash", the script], set in main


_START = threading.Lock()  # (--jobs: one member at a time passes the heavy-process check and starts)


def run_one(cmd: list, log: Path, wait_heavy: int, nice: int, env: dict) -> float:
    cmd = SLOT + list(cmd)
    with _START:
        if wait_heavy:
            while heavy_count() >= wait_heavy:
                time.sleep(30)
        t = time.perf_counter()
        f = open(log, "w")
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, preexec_fn=(lambda: os.nice(nice)) if nice else None,
                             env=env)
        if wait_heavy:
            time.sleep(5)  # (until the engine's process shows in ps for the next member's check)
    with f:
        p.wait()
    if p.returncode:
        tail = log.read_text().splitlines()[-15:]
        raise SystemExit(f"orrery_screen: {' '.join(cmd[:4])} .. failed (exit {p.returncode}), {log}:\n" + "\n".join(tail))
    return time.perf_counter() - t


def step_of(js: Path) -> tuple[float, dict]:
    d = json.loads(js.read_text())
    rs = {x["round"]: x["approx_ms"] for x in d["approx"].get("round_split", [])}
    return d["step"]["approx_ms"], rs


# where orrery_assemble.py (a no-device capture's programs on a device capture's system parts and snapshots) is looked
# for: --assembler, ORRERY_ASSEMBLER, then this
ASSEMBLERS = (ROOT / "capture" / "orrery_assemble.py",)


def bundle_gaps(case: Path) -> list:
    """What a capture lacks for orrery's multichip loader (orrery.capture.Capture), from its files alone (no
    engine, a second): [] when it can run. A no-device capture (the mock 8 x 4 or ttsim) has the programs and the Tensix
    init images but not the active Ethernet cores' init images (nor their firmware's disasm / elf), which only a device
    capture of the same system gives: such a capture is assembled on one first (orrery_assemble.py)."""
    dump = case / "dump"
    if not (dump / "system.json").exists():
        return [f"no {dump / 'system.json'} (not a orrery capture directory: give the directory that holds dump/)"]
    gaps = []
    if not (dump / "seq.jsonl").exists():
        gaps.append("no dump/seq.jsonl (the enqueue order)")
    try:
        devices = json.loads((dump / "system.json").read_text()).get("devices", [])
    except (OSError, ValueError) as ex:
        return [f"dump/system.json unreadable ({ex})"]
    tensix = [str(d.get("id")) for d in devices if not (dump / f"l1_init_{d.get('id')}.bin").exists()]
    eth = [str(d.get("id")) for d in devices if d.get("active_eth") and not (
        (dump / f"l1_init_eth_{d.get('id')}.bin").exists() and (dump / f"l1_init_eth_{d.get('id')}.json").exists())]
    if tensix:
        gaps.append(f"no Tensix init image for devices {','.join(tensix[:6])}{'..' if len(tensix) > 6 else ''}")
    if eth:
        gaps.append(f"no Ethernet init image for devices {','.join(eth[:6])}{'..' if len(eth) > 6 else ''} (a no-device "
                    f"capture: the mock gives no Ethernet cores)")
    return gaps


def needs_assembly(gaps: list) -> bool:
    return bool(gaps) and all("Ethernet init image" in g for g in gaps)


def find_assembler(given: str):
    for p in ([Path(given)] if given else []) + ([Path(os.environ["ORRERY_ASSEMBLER"])] if os.environ.get(
            "ORRERY_ASSEMBLER") else []) + list(ASSEMBLERS):
        if p.exists():
            return p
    return None


def device_parts(base: Path):
    """The device capture a no-device design is assembled on, from the base: an assembled base's own sources
    (assembled.json system_from / snaps_from, relative to the base's directory's parent), else the base itself (a device capture). None when neither is there."""
    rec = base / "assembled.json"
    if rec.exists():
        try:
            j = json.loads(rec.read_text())
            sysp = Path(j["system_from"])
            sysp = sysp if sysp.is_absolute() else base.parent / sysp
            if not j.get("snaps_from"):  # (the base kept its mock's own snapshots: so does the design)
                return (sysp.resolve(), None) if not bundle_gaps(sysp) else None
            snp = Path(j["snaps_from"])
            snp = snp if snp.is_absolute() else base.parent / snp
            if not bundle_gaps(sysp):
                return sysp.resolve(), snp.resolve()
        except (OSError, ValueError, KeyError):
            pass
        return None
    return (base, base) if not bundle_gaps(base) else None


def assemble(mock: Path, sysp: Path, snp: Path, work: Path, assembler: Path, nice: int) -> Path:
    """mock's programs on sysp's system parts and snp's snapshots (orrery_assemble.py), into work/assembled/: kept
    and reused (its assembled.json names the three); W1's files of the mock's directory beside it (w1.json,
    drisc-l1-*.bin, w1-*.json: find_drisc); the snapshots equal to snp's become links to them. Pure Python, no engine: a
    few minutes, outside any --slot wrapper."""
    import filecmp  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    out = work / "assembled" / f"{mock.name}-{mock.parent.name}-on-{sysp.parent.name}-{sysp.name}"
    rec = out / "assembled.json"
    if rec.exists() and not bundle_gaps(out):
        try:
            j = json.loads(rec.read_text())
            if Path(j.get("programs_from", "")).resolve() == mock and Path(j.get("system_from", "")).resolve() == sysp:
                print(f"orrery_screen: {mock} assembled before: {out}", flush=True)
                return out
        except (OSError, ValueError):
            pass
    free = shutil.disk_usage(work if work.exists() else work.parent).free
    if free < 10 << 30:
        raise SystemExit(f"orrery_screen: {work} has {free >> 30} GB free (< 10 GB): not assembling {mock} there (its "
                         f"snapshots take ~1-3 GB before they are linked); free some space or pass --work elsewhere")
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"orrery_screen: {mock} is a no-device capture: assembling it on {sysp} (system) / {snp or 'its own'} (snapshots) "
          f"into {out} (a few minutes, no orrery run)", flush=True)
    t = time.perf_counter()
    p = subprocess.run([sys.executable, str(assembler), "--programs", str(mock), "--system", str(sysp)]
                       + (["--snaps", str(snp)] if snp else []) + ["--out", str(out)], capture_output=True, text=True, check=False,
                       preexec_fn=(lambda: os.nice(nice)) if nice else None)
    if p.returncode or bundle_gaps(out):
        raise SystemExit(f"orrery_screen: assembling {mock} failed (exit {p.returncode}); {assembler}:\n"
                         + "\n".join((p.stdout + p.stderr).splitlines()[-15:]) + "\n" + "\n".join(bundle_gaps(out)))
    for f in [mock / "w1.json", *mock.glob("drisc-l1-*.bin"), *mock.glob("w1-*.json")]:
        if f.exists() and not (out / f.name).exists():
            shutil.copy2(f, out / f.name)
    linked = 0
    for f in (out / "dump").glob("snap_*.bin") if snp else []:
        g = snp / "dump" / f.name
        if not f.is_symlink() and g.exists() and filecmp.cmp(f, g, shallow=False):
            f.unlink()
            f.symlink_to(os.path.relpath(g.resolve(), f.parent))
            linked += 1
    print(f"orrery_screen: assembled in {time.perf_counter() - t:.0f} s ({linked} snapshots linked to {snp.name if snp else 'none'}'s); "
          f"{(p.stdout.strip().splitlines() or [''])[-1][:160]}", flush=True)
    return out


def under_slot() -> bool:
    """Whether this process runs inside a --slot wrapper named orrery_slot.sh (Linux /proc only): an ancestor is a flock
    on orrery_slot.lock (as such a wrapper execs it) or the script itself (as its first or second argument, not a string
    that names it)."""
    pid = os.getppid()
    for _ in range(12):
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
            if (argv and argv[0].endswith("flock") and len(argv) > 1 and argv[1].endswith("orrery_slot.lock")) or any(
                    x == "orrery_slot.sh" or x.endswith("/orrery_slot.sh") for x in argv[:2]):
                return True
            st = Path(f"/proc/{pid}/stat").read_text()
            pid = int(st.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return False
        if pid <= 1:
            return False
    return False


def chips_used(case: Path) -> int | None:
    """The chips the capture's enqueues run on (its seq.jsonl ranges), None when it cannot be read."""
    try:
        devs = set()
        with open(case / "dump" / "seq.jsonl") as f:
            for line in f:
                for rg in json.loads(line).get("ranges", []):
                    devs.update(rg.get("devices", []))
        return len(devs) or None
    except (OSError, ValueError):
        return None


# The fitted decode forms by the tokens a mesh row their captures' experts op ran at (8 users K = 7: one user x 8 tokens a
# row; 32 users K = 7: 4 x 8; 128 users K = 3: 16 x 4, and 64 users K = 7, 8 x 8, the same shape).
# --users auto (or a seat count outside them: 16, 48, 72, ..) takes the form from the captures (resolve_users).
FORM_TOKENS = (("8", 8), ("32", 32), ("128", 64))
USERS_FIXED = ("8", "32", "64", "128", "any", "prefill")
TILE_ROWS = 32  # (a tile's rows: route_build counts a column's tokens in tile rows)


def users_arg(v: str) -> str:
    """--users: a fitted form (USERS_FIXED), auto, or a seat count (a positive integer) whose form the captures give."""
    if v in USERS_FIXED or v == "auto" or (v.isdigit() and int(v) > 0):
        return v
    raise argparse.ArgumentTypeError(f"{v}: one of {', '.join(USERS_FIXED)}, auto, or a seat count")


def experts_tokens(case) -> int | None:
    """The tokens a mesh row the capture's decode experts op runs at (its form, any padding included): route_build's
    compile-time arg 1 (the column's tile rows of tokens, orrery.moe_routing.tile_rows) times a tile's rows over the
    column's chips in that enqueue; None when the capture has no such op (another model, a prefill chunk) or cannot be
    read. Reads the step's programs up to the first one with it (as op_stretch)."""
    if case is None:
        return None
    memo = experts_tokens.__dict__.setdefault("memo", {})
    if case in memo:
        return memo[case]
    out = None
    try:
        import collections  # noqa: PLC0415
        from orrery.system import SystemSpec  # noqa: PLC0415
        col = {c.id: c.coord[1] for c in SystemSpec.from_capture(case / "dump" / "system.json").chips}
        seen = set()
        with open(case / "dump" / "seq.jsonl") as f:
            for line in f:
                e = json.loads(line)
                for pid in {rg["pid"] for rg in e.get("ranges", [])} - seen:
                    seen.add(pid)
                    d = json.loads((case / "dump" / f"program_{pid}.json").read_text())
                    k = next((k for k in d.get("kernels", []) if k.get("name") == "route_build"), None)
                    if k is None:
                        continue
                    rows = collections.Counter(col[dv] for rg in e["ranges"] for dv in rg.get("devices", []) if dv in col)
                    out = int(k["compile_time_args"][1]) * TILE_ROWS // max(rows.values())
                    break
                if out is not None:
                    break
    except (OSError, ValueError, KeyError, IndexError):
        out = None
    memo[case] = out
    return out


def form_for_tokens(t: int) -> str:
    """The fitted form nearest at or above t tokens a mesh row (above them all: the largest)."""
    return next((f for f, n in FORM_TOKENS if t <= n), FORM_TOKENS[-1][0])


def resolve_users(users: str, base, design=None, out=print, tag: str = "orrery_screen") -> str:
    """--users auto or a seat count outside the fitted forms (16, 48, 72, ..): the fitted decode form nearest at or above
    the tokens a mesh row the experts op runs at (experts_tokens; the larger of the base's and the design's: H1 padding,
    for one, changes the op's form in one arm); "any" when neither capture has the op. A fitted form given stays as it
    is, with a note when the captures' op runs at another form's tokens. Off-H1 seat counts (e.g. GLM-5.3-Flash's 16
    seats at 16 tokens a row without H1 padding to 32, 48 seats at 24, 72 at 36, the plain decode at 12) so take the
    32 / 128-user forms without a stand-in --users."""
    tb, td = experts_tokens(base), experts_tokens(design)
    ts = [t for t in (tb, td) if t]
    both = f"{tb} tokens a mesh row in the base" + (f", {td} in the design" if design is not None and td != tb else "")
    if users in USERS_FIXED:
        if users in ("8", "32", "64", "128") and ts:
            f, own = form_for_tokens(max(ts)), "128" if users == "64" else users
            if f != own:
                out(f"{tag}: note: --users {users}, but the experts op runs {both}: the {f}-user form's shape "
                    f"(--users auto takes it)")
        return users
    if not ts:
        out(f"{tag}: --users {users}: the captures have no decode experts op (route_build): the form for any other step")
        return "any"
    f = form_for_tokens(max(ts))
    out(f"{tag}: --users {users}: the experts op runs {both} (route_build's tile rows over a column's chips): the "
        f"{f}-user form ({dict(FORM_TOKENS)[f]} tokens a mesh row)")
    return f


def default_members(users: str, routing: str, kind: str | None, one_chip: bool) -> int:
    """The ensemble's members when --members is not given (kind: the plan's, None before it is known). A 1-chip step
    and a prefill chunk 1 (not chaotic / no samples), else 3 (with the forms' --strat-same --routing-feats, 3 members
    of the 32-user real-routing form spread about as 6 members without them)."""
    if one_chip or users == "prefill":
        return 1
    return 3


def members_note(bases: list, given: bool, limit: float = 0.5) -> str:
    """A note when the members' base steps spread more than `limit` % (their standard deviation over their mean) and
    the member count was the default: each member builds the layers it did not sample from its R rounds' samples, so
    a form whose layers differ a lot moves by member (a 32-user W1 step: the experts op's slowest chip 25 +- 15 us
    behind the median a layer, 2.5 times the 32 users without W1; 3 members 36.679 / 36.471 / 37.379 ms, the oracle's
    21 members 0.57 % a member, their mean -0.02 % against the exact) and the design difference with it (a DRISC DMA
    design against the exact's -280.6 / -309.4 us: 48.7 us a member with the oracle's samples, 119 with real ones, as
    each sample run's own phase noise is copied too). With more members every layer gets sampled (8 rounds x 6
    members over 42 layers): 6 members +0.24 %, -324 +- 49 us; 12 members +0.14 %, -321.6 +- 29.6 us (most of a
    member's spread is its sample runs' own errors, set by the rounds' order, which no
    composition rule removes; the samples' bias, about +10 % of the exact's difference, stays with more members). ''
    otherwise."""
    if given or len(bases) < 2:
        return ""
    sd = statistics.stdev(bases) / statistics.mean(bases) * 100
    if sd <= limit:
        return ""
    return (f"note: the members' base steps spread {sd:.2f} % (more than {limit} %): this capture's layers differ a lot "
            f"and each member copies its rounds' samples to the other layers; for a design difference's error band of "
            f"about 15 % take --members 6, about 10 % (+-30 us on W1's 32 users) --members 12; the samples' own bias "
            f"(about +10 % there) stays")


def perturbs(p: int, k: int) -> int:
    """Member k's change of the dispatcher's go (cycles): 0, +p, -p, +2p, -2p, .. (member 0 none)."""
    return 0 if not p or not k else (k + 1) // 2 * p * (1 if k % 2 else -1)


# the design kinds whose later members start from member 0's local runs (seed_from_member0)
SEED_KINDS = ("local", "collective")


def seed_from_member0(c0: dict, whole: bool = False) -> dict:
    """A later design member's runs cache from member 0's: its local-system runs (the local windows: the design's
    windows on its local system and the base's stretches on the base's, "local" and "basewin" keys; their inputs are the
    design capture and the base's local run, which every base member takes from member 0), with the cache's timing and
    snapshot-mode and fills stamps (approx.run_approx refuses a cache of tuple keys without the snapshot mode or the
    fills mark it runs under).
    whole (a design of collectives, --base-sys partial): also member 0's own whole-system runs (its main run, the
    context runs) and their message log, when member 0 simulated none of its samples (they all came from the base:
    approx's "live_sys"): those runs then ran after nothing but each other, as they would in any member, whose samples
    are its base member's. run_approx takes them only when every whole-system run of the member comes from them or
    its base ("seed_sys"; else it drops them and runs live as without them). The samples are never taken: they follow
    the member."""
    out = {k: v for k, v in c0.items() if (isinstance(k, tuple) and k[0] in ("local", "basewin")) or
           k in ("timing", "snapc", "fills")}
    ls = c0.get("live_sys")
    if whole and ls and ls[0] and not ls[1] and all(k in c0 for k in ls[0]):
        out.update({k: c0[k] for k in ls[0]})
        log = "msgs" in c0 and "msgs_for" in c0
        if log:
            out["msgs"], out["msgs_for"] = c0["msgs"], c0["msgs_for"]
        out["seed_sys"] = (tuple(ls[0]), log)
    return out


def full_seed_args(k: int, m0: Path, design: Path, dform: list, extra: str, p: int) -> list:
    """A full design's member k > 0 (--full: e.g. an arm whose own W1 epoch makes every design full) takes its
    member 0's runs as a base's later members take theirs (base_member: --base-runs member 0, the same capture as the
    base case): the runs whose enqueues are all member 0's (its local-system runs) come from it, the samples and the
    runs after them live, which saves the local system's runs (at 128 users 41-44 s of a member's 225-260 s). The
    values as the member's own run. [] for member 0, a
    perturbed member (its own runs) or no member 0 cache yet."""
    if not k or not m0.exists() or perturbs(p, k):
        return []
    out = ["--base-runs", str(m0), "--base-case", str(design)]
    if "--skew-pass" in dform and "--skew-offsets" not in extra:
        out += ["--skew-offsets", "own"]  # (as base_member: member k's samples are its own, so are its pass offsets)
    return out


def member_env(env: dict, p: int, k: int) -> dict:
    """The env of member k's runs (base and design alike) under --perturb p: ORRERY_TIMING_SET with dispatch_go_mc /
    dispatch_go_uc moved by perturbs(p, k) from their values there (else orrery's 125). With the chips' jitter on
    (chip_jitter or chip_jitter_static in ORRERY_TIMING_SET) and no chip_jitter_seed there, member k's seed is k + 1: the
    base's and the design's runs of a member draw the same jitter, so their difference is the design's, and the members
    see different draws."""
    d = perturbs(p, k)
    ts = env.get("ORRERY_TIMING_SET", "")
    vals = dict(x.split("=", 1) for x in ts.split(",") if "=" in x)
    add = [f"{n}={int(vals.get(n, 125)) + d}" for n in ("dispatch_go_mc", "dispatch_go_uc")] if d else []
    if (int(vals.get("chip_jitter", 0) or 0) or int(vals.get("chip_jitter_static", 0) or 0)) and "chip_jitter_seed" not in vals:
        add.append(f"chip_jitter_seed={k + 1}")
    if not add:
        return env
    return dict(env, ORRERY_TIMING_SET=",".join(x for x in (ts, ",".join(add)) if x))


def op_diffs(pairs: list, top: int = 8) -> list:
    """The ops whose time changed most, design less base, over the members: each op kind's (approx_step's "ops" rows,
    by its kernels) summed time over the step a chip (sum_approx_ms over the chips / the chips), the members' mean; a
    kind only one side has counts from 0 on the other (an op added or dropped). [(op, n base, n design, base ms, design
    ms, the difference ms, the members' standard deviation of the difference ms (None with one member))], the largest
    |difference| first. The deviation shows which kinds carry the members' spread (on GLM-5.3-Flash's W1X pairs the
    experts op, the row all-reduce after it and the mHC, the chain the sample rounds' layers carry; the local
    kinds within a few us)."""
    acc, per = {}, {}
    for i, (bjs, djs) in enumerate(pairs):
        for side, js in ((0, bjs), (1, djs)):
            d = json.loads(js.read_text())
            chips = max(1, len(d.get("progs", {})) or 1)
            for r in d.get("ops", []):
                a = acc.setdefault(r["op"], [[0, 0], [0.0, 0.0]])
                a[0][side] += r["n"] / chips / len(pairs)
                a[1][side] += r["sum_approx_ms"] / chips / len(pairs)
                per.setdefault(r["op"], [0.0] * len(pairs))[i] += r["sum_approx_ms"] / chips * (1 if side else -1)
    rows = [(op, n[0], n[1], t[0], t[1], t[1] - t[0], statistics.stdev(per[op]) if len(pairs) > 1 else None)
            for op, (n, t) in acc.items()]
    return sorted(rows, key=lambda r: -abs(r[5]))[:top]


def skew_estimate(bjs: Path, djs: Path) -> float | None:
    """The 2-pass form with the base's offsets (local designs) or fixed offsets: the design's own column spreads differ
    from the base's, which those offsets leave out. A linear estimate of that part (%): the base's 2-pass gain (its last
    step less its pass-0 composition's) x (the design's spread / the base's - 1), the pass-0 spreads with the base's
    offsets, the last compositions' with fixed ones."""
    b, d = json.loads(bjs.read_text()), json.loads(djs.read_text())
    bp, dp = b["approx"].get("skew_passes"), d["approx"].get("skew_passes")
    if not bp or not dp or not (dp[0].get("offsets_from") or {}).get("from"):
        return None
    gain = b["step"]["approx_ms"] - bp[0]["step"]["approx_ms"]
    if dp[0]["pass"] == "fixed":
        sb, sd = b["approx"].get("skew_final_spread"), d["approx"].get("skew_final_spread")
    else:
        sb, sd = bp[0].get("spread_mean"), dp[0].get("spread_mean")
    if not sb or not sd:
        return None
    return gain * (sd / sb - 1) / b["step"]["approx_ms"] * 100


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from orrery.thp import reexec_for_thp  # noqa: PLC0415

    reexec_for_thp()  # (Linux: glibc's malloc in huge pages, orrery/thp.py; ORRERY_THP=0: off)
    from orrery import carrier, treestamp  # noqa: PLC0415

    try:  # (the tree's code and library, before any wait: an exported tree whole, its library from its C++; treestamp)
        carrier.lib()
    except treestamp.TreeMismatch as e:
        raise SystemExit(f"orrery_screen: {e}") from None
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", type=Path, required=True, help="the base capture (a orrery step capture directory)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--design", type=Path, help="the design's capture of the same step")
    g.add_argument("--local-set", default="", help="name=value,..: a timing change of the local kinds only (approx_step "
                   "--local-timing-set: the whole system's runs from the base, the local run again)")
    g.add_argument("--timing-set", default="", help="name=value,..: a timing change of every kind (ORRERY_TIMING_SET for the "
                   "design's runs: nothing taken from the base, a full approximate run a member; e.g. a orrery timing study)")
    ap.add_argument("--users", type=users_arg, required=True, help="the step's users "
                    "(the form, FORMS): 8 / 32 / 128 for the GLM-5.3-Flash speculative decode step (64: 64 users K = 7, 64 "
                    "tokens a mesh row as 128 users K = 3: the 128-user form); prefill: GLM-5.3-Flash's prefill chunk "
                    "(its own form); any: another step or model (no experts op samples); auto or another seat count "
                    "(16, 48, 72, ..): the form from the captures' experts op (its tokens a mesh row: resolve_users)")
    ap.add_argument("--routing", choices=["syn", "real"], default="syn", help="synthetic (uniform) or real weights' routing")
    ap.add_argument("--members", type=int, default=0, help="the ensemble's members (default 3; with --users any on a "
                    "1-chip step 1: its step is not chaotic, a small model's exact moved <= 0.04 %% under the go +-1: "
                    "default_members)")
    ap.add_argument("--perturb", type=int, default=-1, help="member k (k >= 1) runs base and design with the dispatcher's "
                    "go moved by 0, +P, -P, +2P, .. cycles (ORRERY_TIMING_SET dispatch_go_mc / _uc), a null change: a small "
                    "step answers it chaotically (a small model's 2-chip TP exact, HiFi2 less HiFi4: +0.17 / +0.33 / +0.63 %% at "
                    "go -1 / 0 / +1), so the members' spread shows that; member 0 unmoved. Default (-1): 1 with --users "
                    "any on a step of 2 chips or more, 0 (off) otherwise (the GLM-5.3-Flash forms: the members differ by "
                    "their experts op samples)")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("ORRERY_SCREEN_DIR", "screen_runs")),
                    help="where the base's runs are kept (and the designs' outputs): ORRERY_SCREEN_DIR or ./screen_runs")
    ap.add_argument("--name", default="", help="the design's name in --work (default from its capture path)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=1, help="members run at once (each with --threads): the base's members "
                    "after member 0 and the design's (each through --slot's wrapper on its own; the heavy-process rule still "
                    "holds, --wait-heavy)")
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--wait-heavy", type=int, default=2 if sys.platform == "darwin" else 0,
                    help="start a run only when fewer heavy orrery processes run (default 2 on macOS, a small-memory host; 0 off)")
    ap.add_argument("--drisc", nargs=3, metavar=("RECORD", "IMAGES", "IMAGE_RECORD"), help="W1's DRAM cores (as "
                    "orrery_step --drisc; default: found in the base capture directory)")
    ap.add_argument("--design-drisc", nargs=3, metavar=("RECORD", "IMAGES", "IMAGE_RECORD"), help="the design's (default: "
                    "its directory's three, else its w1.json with the base's images, else the base's)")
    ap.add_argument("--no-drisc", action="store_true", help="do not look for W1's files in the capture directory")
    ap.add_argument("--no-w1x-seals", action="store_true", help="a W1X capture's runs without --w1x-seals (approx_step: "
                    "the x_proj readers then find no seal on the local system and read DRAM)")
    ap.add_argument("--no-w1x-hold", action="store_true", help="a W1X capture's runs with --w1x-seals but without "
                    "--w1x-hold (approx_step: a sample round goes before the DRISCs' x copy of the round before is done)")
    ap.add_argument("--w1x-stretch", action="store_true", help="the whole stretch's --post-context though neither arm "
                    "here has a W1X record (orrery_pair gives it when one of its two arms has: a standing base's form then "
                    "matches both arms')")
    ap.add_argument("--no-w1x-stretch", action="store_true", help="a W1X pair with the W1 forms' --post-context 4, not "
                    "the whole stretch to the next experts op)")
    ap.add_argument("--design-no-drisc", action="store_true", help="the design has no W1 (W1 off): "
                    "its runs without DRAM cores (by default a design without its own W1 files runs the base's)")
    ap.add_argument("--exact", type=Path, help="the base's exact record: its absolute error printed too")
    ap.add_argument("--extra", default="", help="more approx_step flags for both the base and the design (a different "
                    "form: then the base's runs are made again under another key)")
    ap.add_argument("--dry-run", action="store_true", help="the plan (what the design changes, the time) only")
    ap.add_argument("--full", action="store_true", help="the design's approximate run in full, nothing taken from the "
                    "base's runs (a design that changes most of the step, e.g. many enqueues added: the local windows' "
                    "joins add up; a small model's rms_norm sharded, 579 of 952 enqueues changed: windows -11.81 %%, full -11.53 %%, "
                    "the exact -11.37 %%)")
    ap.add_argument("--no-partial", action="store_true", help="a design of collectives only: run the samples again too "
                    "(as one that changes the experts op), not --base-sys partial")
    ap.add_argument("--base-seed", default="", help="a runs cache per member to start the base's runs from (a path with "
                    "{k}: runs made before with the same form and timing, e.g. to check this tool against a table)")
    ap.add_argument("--design-seed", default="", help="the same for the design's runs (with --timing-set)")
    ap.add_argument("--slot", default=os.environ.get("ORRERY_SLOT", ""), help="an optional wrapper command (a script) "
                    "each engine run goes through (default ORRERY_SLOT, else none): run orrery_screen itself outside it, "
                    "so the inputs are checked (and a no-device design assembled) before any wait in the wrapper; each "
                    "run goes through it on its own (other runs go between). Not used when orrery_screen already runs "
                    "inside a wrapper named orrery_slot.sh (it would wait for itself)")
    ap.add_argument("--assemble-on", type=Path, help="a device capture of the same step to assemble a no-device "
                    "(mock / ttsim) base or design on (its system parts and snapshots; orrery_assemble.py). Default for "
                    "a no-device design: the base's own device parts (an assembled base's assembled.json sources, or "
                    "the base when it is a device capture)")
    ap.add_argument("--assembler", default="", help="orrery_assemble.py (default: ORRERY_ASSEMBLER, then "
                    + ", ".join(str(p) for p in ASSEMBLERS) + ")")
    a = ap.parse_args()
    # (the runs' cache dir, this process's too: the local kinds learned to wait for another chip's program, approx
    # local_waits.json, steer classify's plan as they steer the runs)
    os.environ.setdefault("ORRERY_CACHE_DIR", str((a.work / "cache").resolve()))
    # (the inputs first, before any wait: a no-device capture cannot run until it is assembled on a device capture's
    # Ethernet cores, host log and snapshots; orrery would stop at its first enqueue, after the slot's wait)
    in_slot = under_slot()
    if a.slot and in_slot:
        print("orrery_screen: inside orrery_slot already: --slot not used (the inputs were checked after its wait; run "
              "orrery_screen outside orrery_slot with --slot to have them checked first)", flush=True)
    elif a.slot:
        if not Path(a.slot).exists():
            raise SystemExit(f"orrery_screen: --slot {a.slot}: no such file")
        SLOT[:] = ["bash", a.slot]
    for role in ("base", "design"):
        case = getattr(a, role)
        if case is None:
            continue
        case = case.resolve()
        gaps = bundle_gaps(case)
        if not gaps:
            continue
        if not needs_assembly(gaps):
            raise SystemExit(f"orrery_screen: the {role} {case} cannot run: " + "; ".join(gaps))
        parts = ((a.assemble_on.resolve(), a.assemble_on.resolve()) if a.assemble_on
                 else device_parts(a.base.resolve()) if role == "design" else None)
        asm = find_assembler(a.assembler)
        if parts is None or asm is None or (a.assemble_on and bundle_gaps(parts[0])):
            raise SystemExit(
                f"orrery_screen: the {role} {case} is a no-device capture (mock / ttsim: {gaps[-1]}). It runs only once "
                f"assembled on a device capture of the same step (its Ethernet cores, host log and snapshots):\n"
                f"  orrery_screen .. --assemble-on <device capture>   (assembles it here, then screens)\n"
                f"  or by hand: python3 capture/orrery_assemble.py --programs {case} --system <device capture> "
                f"--snaps <device capture> --out <dir>, then pass <dir>\n"
                + ("" if asm else "  (orrery_assemble.py not found: --assembler or ORRERY_ASSEMBLER)\n")
                + (f"  (--assemble-on {a.assemble_on}: " + "; ".join(bundle_gaps(parts[0])) + ")\n"
                   if a.assemble_on and parts and bundle_gaps(parts[0]) else ""))
        setattr(a, role, assemble(case, parts[0], parts[1], a.work.resolve(), asm, a.nice))
    a.users = resolve_users(a.users, a.base.resolve(), a.design.resolve() if a.design else None,
                            out=lambda m: print(m, flush=True))
    one_chip = a.users == "any" and chips_used(a.base.resolve()) == 1
    members_given = a.members > 0
    if not members_given:
        a.members = default_members(a.users, a.routing, None, one_chip)
    if a.perturb < 0:
        a.perturb = 1 if a.users == "any" and not one_chip else 0
    t_all = time.perf_counter()
    base = a.base.resolve()
    drisc = a.drisc or (None if a.no_drisc else find_drisc(base))
    # (a design with W1 on a base without it: a landing where the base's form has none, e.g. a 9-slot landing at the
    # (8, 8) shape. Without its own W1 files such a design would run its landing's programs with no DRAM cores: the
    # landing never fills and the experts op waits on it. So the design takes its own (both forms W1's: the base runs
    # without DRAM cores)
    dd_only = design_w1_only(a.base.resolve(), a.design.resolve() if a.design else None, drisc, a.design_drisc,
                             a.no_drisc, a.design_no_drisc)
    w1_pair = drisc or dd_only
    level = "noargs" if w1_pair else "program"
    # (64 users K = 7: 8 users x 8 tokens a mesh row, the experts op's shape of 128 users K = 3, 16 x 4: that form)
    shape = "any-multi" if a.users == "any" and not one_chip else "128" if a.users == "64" else a.users
    common_ = "" if shape == "prefill" else COMMON  # (the prefill chunk's form is whole: COMMON is the decode step's)
    form = f"--level {level} {common_} {FORMS[(shape, a.routing)]} {a.extra}".split()
    rounds_form = any(form[i] == "--routing-fit" and form[i + 1] in ("samples", "strat") for i in range(len(form) - 1))
    if rounds_form and own_snapshots(base) and "--sample-context" not in form:
        # (a no-device step's own snapshots carry no routing: each experts-op sample runs after the enqueue before it,
        # the layer's router + routing op, which writes the landing from --fill-l1's values as the exact run does.
        # A 32-user mock: base 19.05 -> 31.06 ms against the exact's 30.87, the experts op 62.8 -> 348.6 us against
        # 348.6)
        if a.routing == "real":
            raise SystemExit(f"orrery_screen: {base} has its no-device capture's own snapshots (assembled.json snaps_from "
                             "null): they hold no routing, so --routing real has nothing to read. Assemble it on a real "
                             "weights' device capture with its snapshots (orrery_assemble.py --snaps), or --routing syn")
        if "--skew-pass" in form:
            raise SystemExit(f"orrery_screen: {base} has its no-device capture's own snapshots: the experts op's samples "
                             "need their router before them (--sample-context 1), which the 2-pass form does not take")
        form += ["--sample-context", "1"]
        print("orrery_screen: note: the base has its no-device capture's own snapshots (no routing in them): each "
              "experts-op sample runs after its router (--sample-context 1)", flush=True)
    tr = capture_traits(base)
    if auto_snap_changed(tr, form):
        form += ["--snap-changed"]
        print("orrery_screen: note: a no-device (mock) base: written again only when changed, the step's input stage "
              "first on each system (--snap-changed, as orrery_step's default for a mock)", flush=True)
    # ("--no-snap-changed" / "--no-snap-catchup" stay in the form: approx_step takes them, and it gives a mock both flags
    # by itself when neither is said)
    if "--snap-changed" in form and "--snap-catchup" not in form and "--no-snap-catchup" not in form:
        # (a mock records a buffer once, at its first reader; a round or a local run that starts after it reads zeros
        # there: the routing's local base page, so the rounds' experts op has no shared expert and a 120 / 128-user MTP
        # or plain decode base comes out 1.0-1.4 % short)
        form += ["--snap-catchup"]
        print("orrery_screen: note: each run that starts in the middle of the step first gets the earlier enqueues' DRAM "
              "snapshot records its system has not written (--snap-catchup)", flush=True)
    if capture_traits(base)["picks"] and "--fill-picks" not in form:
        # (a long-context step's sparse attention: orrery computes no top-k, its picks are the capture's (zeros on a
        # mock), the candidates then all one key and a 1M step's later reads stop (as orrery_step --fill-picks))
        form += ["--fill-picks"]
        print("orrery_screen: note: the step reads a sparse attention's top-k picks: --fill-picks (as the exact's "
              "long-context runs)", flush=True)
    if capture_traits(base)["picks"] and "--local-stall" not in form:
        # (a long-context step's DSA split waits for the QSEND of its query from the other chips: on a local system
        # it stalls, and the first run of the capture learns it (approx local_waits.json) and runs again; its whole-
        # system context run stalls twice more before it reaches the indexer's first send. A decode op is at most
        # 0.52 M cycles (the 1M pool scores): 5 M without a program done is a stall, 6 times sooner than the default)
        form += ["--local-stall", "5000000"]
    if w1_pair and rounds_form and "--post-context" not in form:
        # (W1: the DRISCs copy the next layer's weights in the experts op's end window, and what runs after the op (its
        # row all-reduce, then the mHC, then the decode_matmuls) while the copy goes on is slowed by how much of it is
        # left; the local system has no DRISC: the POST_CONTEXT enqueues after each sample run in its round on the whole
        # system, and the local ones there take the rounds' time at their distance from the op's end. Every form that
        # samples the experts op in rounds, with --strat-same or not (a round's columns at other layers: the first
        # column's enqueues after it on every chip, each chip's DRISC table at its own column's next layer).
        # --post-pool turns: each chip keeps its own deviation of the rounds' runs there, round by round (what the copy
        # left differs by chip; the collective after it waits on the slowest): W1 32 users, a DRISC DMA design -350 ->
        # -305 us against the exact's -321, a DRISC image design +563 -> +639 us against +627. --post-pool sample: the
        # round a layer's enqueues there take is the round whose run gave the layer's experts-op sample (turns takes
        # round j mod R, another round's run than the op's own with --strat-pool near, and the kinds after the op differ
        # by layer): 8 users dram48 -205 -> -239 us against -248.5, the DMA design -41 -> -89 against -68.7; 32 users the
        # same within their errors (the DMA design -305 -> -296, the image +639 -> +611 against -321 / +627)
        form += ["--post-context", str(POST_CONTEXT), "--post-pool", "sample"]
    elif w1_pair and "--post-context" not in form:
        print("orrery_screen: note: this form does not sample the experts op in rounds, so the W1 copy's slowing of "
              "the programs after the op is not taken", flush=True)
    dform = list(form)
    dd = None
    if drisc:
        form += ["--drisc", *drisc]
        if a.design:
            dd = a.design_drisc or find_drisc(a.design.resolve())
            if dd is None and (a.design.resolve() / "w1.json").exists():
                dd = [str(a.design.resolve() / "w1.json"), drisc[1], drisc[2]]
        if not a.design_no_drisc:
            if dd is None and a.design:
                print("orrery_screen: note: the design has no W1 files of its own: its runs take the base's DRAM cores "
                      "(--design-no-drisc for a design without W1)", flush=True)
            dform += ["--drisc", *(dd or drisc)]
    elif dd_only:
        dd = dd_only
        print("orrery_screen: note: the base has no W1 files and the design has (a landing the base's form lacks): the "
              "design's runs take its DRAM cores, the base's none", flush=True)
        dform += ["--drisc", *dd]
    bx = "--drisc" in form and has_w1x(form[form.index("--drisc") + 1])
    dx = "--drisc" in dform and has_w1x(dform[dform.index("--drisc") + 1])
    if not a.no_w1x_seals:  # (W1X's x region sealed before its readers, both arms by their record)
        if bx:
            form += ["--w1x-seals"] + ([] if a.no_w1x_hold else ["--w1x-hold"])
        if dx:
            dform += ["--w1x-seals"] + ([] if a.no_w1x_hold else ["--w1x-hold"])
    if (bx or dx or a.w1x_stretch) and not a.no_w1x_stretch and "--post-context" in form and "--post-context" in dform:
        # (W1X: the DRISCs' x_proj (and o_proj, GLM53_W1X_O) copies run beside the attention after the op; a big copy
        # (e.g. 3.9 MB a DRISC at 32 users) reaches the recurrence, finish and o_proj, local kinds whose local runs have no
        # DRISC beside them (with post context 4: base -1.21 %, the recurrence -161 and the decode_matmuls -160 us): each
        # round holds the whole stretch to the next experts op (both arms, so that their forms match)
        st_ = op_stretch(base)
        for f_ in (form, dform):
            i_ = f_.index("--post-context") + 1
            if int(f_[i_]) == POST_CONTEXT and st_ > POST_CONTEXT:
                f_[i_] = str(st_)
        print(f"orrery_screen: note: a W1X record: --post-context {form[form.index('--post-context') + 1]} (the whole "
              f"stretch to the next experts op; --no-w1x-stretch for {POST_CONTEXT})", flush=True)
    key = hashlib.blake2b("\n".join([str(base), " ".join(form), timing_stamp(), lib_stamp(),
                                     os.environ.get("ORRERY_TIMING", ""), os.environ.get("ORRERY_TIMING_SET", "")]
                                    + ([f"perturb {a.perturb}"] if a.perturb else [])
                                    # (a W1X base whose windows wait for the seal's 0: its runs wait for the reader
                                    # after the op)
                                    + (["w1x seal 0"] if bx and "--w1x-seals" in form
                                       and w1x_seal0(form[form.index("--drisc") + 1]) else [])
                                    # (W1's DRISC mailbox writes word 11, the late slots: a base made with an older
                                    # DRAM-core program copied every slot in the window before; ORRERY_W1_LATE overrides it)
                                    + ([f"drisc mailbox {os.environ.get('ORRERY_W1_LATE', '')}"]
                                       if "--drisc" in form else [])).encode(),
                          digest_size=6).hexdigest()
    bdir = a.work / f"base-{base.name}-{base.parent.name}-{key}"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "form.json").write_text(json.dumps({"base": str(base), "form": form, "timing": timing_stamp(),
                                                "lib": lib_stamp()}, indent=1))
    env = dict(os.environ)
    env.setdefault("ORRERY_CACHE_DIR", str((a.work / "cache").resolve()))
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    step_py = [sys.executable, str(ROOT / "tools" / "orrery_approx_step.py")]
    # (a device base keeps every record at every enqueue, its mock designs too: approx_step, which gives a mock
    # --snap-changed --snap-catchup by itself, is told so on the command line only, the form and the base keys unchanged)
    keep_all = [] if tr.get("mock") or "--snap-changed" in form or "--no-snap-changed" in form else ["--no-snap-changed"]
    common = ["--chips", "", "--threads", str(a.threads)] + form + keep_all
    dcommon = ["--chips", "", "--threads", str(a.threads)] + dform + keep_all
    members = list(range(a.members))
    print(f"orrery_screen: base {base} ({a.users} users, routing {a.routing}{', W1' if drisc else ', W1 in the design only' if dd_only else ''}; {a.members} members"
          f"{f' (perturbed: go {[perturbs(a.perturb, k) for k in members]})' if a.perturb else ''}; "
          f"runs in {bdir})", flush=True)
    btime = [json.loads((bdir / f"m{k}.json").read_text()).get("wall_s") for k in members if (bdir / f"m{k}.json").exists()]

    # what the design changes, and the time it takes
    if a.design:
        design = a.design.resolve()
        cl = classify(base, design, level,
                      int(form[form.index("--post-context") + 1]) if "--post-context" in form else 0)
        st = cl["stats"]
        if cl.get("unknown"):
            print(f"WARNING: {len(cl['unknown'])} kernels with neither a disassembly nor an ELF in the captures (their "
                  f"fabric use unknown, taken as local: a collective among them runs on the local system and never "
                  f"ends): {', '.join(cl['unknown'][:12])}. A copy of an assembled no-device capture needs its mock's "
                  f"elf/kernels (the programs_from capture's) beside the system part's", flush=True)
        print(f"plan: design {st['design']} enqueues, base {st['base']}; the same {st['mapped']} (of them runtime args "
              f"or snapshot differ: {st['other_args_or_snap']} taken as changed)", flush=True)
        for nm, c in sorted(cl["changed"].items(), key=lambda x: -x[1])[:12]:
            print(f"  changed {c:4d} x {nm}")
        for nm, c in sorted(cl["dropped"].items(), key=lambda x: -x[1])[:6]:
            print(f"  dropped {c:4d} x {nm}")
        kind = cl["kind"] if not (a.no_partial and cl["kind"] == "collective") else "system"
        if dd_only and not a.full:
            print("plan: the design has W1 DRAM-core files and the base none: its own full run a member (the base's "
                  "runs do not see the DRAM cores)", flush=True)
            a.full = True
        if drisc and not a.full:
            # (W1's DRAM-core files of the design other than the base's, or none: the copies run in the whole-system
            # runs, which approx_step's base mode takes from the base by their enqueues alone (sys_from_base), so the
            # design runs on its own (--full), e.g. another kernel image or W1 table on the same capture. Otherwise such
            # a design would take every run of the base and come out +0.000 %)
            if drisc_differs(drisc, dd, a.design_no_drisc):
                print("plan: the design's W1 DRAM-core files differ from the base's: its own full run a member "
                      "(the base's runs do not see the DRAM cores)", flush=True)
                a.full = True
        if "--snap-changed" in form and not a.full and cl["preludes"][0] != cl["preludes"][1]:
            # (the design's own runs: the base's were made with another prelude, which approx_step's --base-runs
            # refuses after the base's runs: e.g. a base of 2,564 enqueues against the design's 765)
            print(f"plan: the design's --snap-changed prelude (its enqueues before its first fabric one, "
                  f"{len(cl['preludes'][1])} from {cl['preludes'][1][0] if cl['preludes'][1] else '-'}) is not the "
                  f"base's ({len(cl['preludes'][0])} from {cl['preludes'][0][0] if cl['preludes'][0] else '-'}): "
                  "its own full run a member (the base's runs were made with the base's prelude)", flush=True)
            a.full = True
        if kind != "system" and "--post-context" in form and cl["after_op"]:
            print(f"plan: {cl['after_op']} changed enqueue(s) right after an experts op: with W1's --post-context they run "
                  f"in the rounds' whole-system runs, so those run again", flush=True)
            kind = "system"
    else:
        design, cl, kind = base, None, ("timing-set" if a.timing_set else "local-set")
        if kind == "local-set" and "--local-context" in form:
            raise SystemExit("orrery_screen: --local-set takes the base's whole-system runs (approx_step --cache-system), "
                             "which --local-context's runs need live; this form (" + f"{a.users} users, {a.routing}) has it: "
                             "make the local change as a design capture instead (its local kinds run in windows against "
                             "the base, --local-context included)")
    if not members_given and default_members(a.users, a.routing, kind, one_chip) != a.members:
        a.members = default_members(a.users, a.routing, kind, one_chip)
        members = list(range(a.members))
        btime = [json.loads((bdir / f"m{k}.json").read_text()).get("wall_s") for k in members
                 if (bdir / f"m{k}.json").exists()]
        print(f"plan: {a.members} members (32 users, real routing, the experts op changed: over 3 members such a "
              f"difference moves +-15..25 %; --members N to choose)", flush=True)
    sys_s = statistics.mean(btime) if btime else None
    if a.full and a.design:
        kind = "full"
        print(f"plan: --full: the design's whole approximate run a member (about {(sys_s or 300) / 60:.1f} min)", flush=True)
    if kind == "system":
        two = "--skew-pass" in form
        fx = two and "--skew-offsets" not in a.extra
        est = (f"about {sys_s * (0.55 if fx else 0.75) / 60:.1f} min a member ({'one pass at the base offsets' if fx else '3/4 of the base run'})"
               if sys_s else "about 2-5 min a member (no base run yet to time it)")
        what = "the experts op changed" if not cl or cl["kind"] == "system" else "the rounds' runs changed (W1)"
        print(f"plan: {what}: the whole system's runs again ({est}"
              f"{'; the 2-pass form: the samples once at the base last offsets, --skew-offsets fixed' if fx else ''}); "
              f"the local runs from the base", flush=True)
    elif kind == "collective":
        print("plan: collectives (fabric kinds) changed, not the experts op: the design's collectives run again, the samples "
              "from the base (--base-sys partial" + (", the base's skew offsets" if "--skew-pass" in form else "") +
              "; member 0 about 0.5-1.5 min, the later ones compose from its runs in seconds when it simulated none of "
              "its samples)", flush=True)
    elif kind == "local":
        print("plan: local kinds only: windows of the local sequence again, the rest from the base (about 15-60 s a "
              "member)", flush=True)
        if a.design and not a.full and st["design"] and (st["design"] - st["mapped"] + st["other_args_or_snap"]) > st["design"] / 2:
            print("plan: note: more than half of the design's enqueues changed: the windows' joins add up; --full runs "
                  "the design whole (as long as the base's run)", flush=True)
    elif kind == "timing-set":
        print(f"plan: timing {a.timing_set} for every kind: a full approximate run a member (about "
              f"{(sys_s or 300) / 60:.1f} min)", flush=True)
    elif kind == "full":
        pass
    else:
        print(f"plan: local timing {a.local_set}: the local run again, the whole system's from the base (about 1 min a "
              f"member)", flush=True)
    missing = [k for k in members if not (bdir / f"m{k}.pkl").exists() or not (bdir / f"m{k}.json").exists()]
    if missing:
        print(f"plan: the base's runs missing for members {missing}: made first (about "
              f"{'6' if a.users == '32' else '4' if a.users in ('128', '64') else '4' if a.users == '8' else '20' if a.users == 'prefill' else 'a fraction of a'} min a member on 4 threads{', twice that for the 2-pass form' if '--skew-pass' in form else ''})",
              flush=True)
    if a.dry_run:
        return

    # the base's runs (member 0 first: the later members take its local runs, the gap moves nothing under preload; with
    # --jobs N the later members N at once, as the design's: each its own runs cache and json, the same values)
    def base_member(k):
        if a.base_seed and not (bdir / f"m{k}.pkl.tmp").exists():
            import shutil  # noqa: PLC0415
            shutil.copy(a.base_seed.format(k=k), bdir / f"m{k}.pkl.tmp")
        cmd = step_py + [str(a.exact) if a.exact else "-", str(base), *common, "--strat-member", str(k),
                         "--runs-cache", str(bdir / f"m{k}.pkl.tmp"), "--json", str(bdir / f"m{k}.json.tmp")]
        if k and (bdir / "m0.pkl").exists() and not perturbs(a.perturb, k):  # (a perturbed member: its own runs)
            cmd += ["--base-runs", str(bdir / "m0.pkl"), "--base-case", str(base)]
            if "--skew-pass" in form and "--skew-offsets" not in a.extra:
                # (member k's samples differ from member 0's, so its passes take their own offsets either way; said so,
                # a first pass of fewer rounds, --skew-pass0-rounds, applies to every member's base run)
                cmd += ["--skew-offsets", "own"]
        w = run_one(cmd, bdir / f"m{k}.log", a.wait_heavy, a.nice, member_env(env, a.perturb, k))
        if k and not (bdir / f"m{k}.pkl.tmp").exists() and (bdir / "m0.pkl").exists():
            # (a member that made no run of its own, every run taken from member 0's, writes no runs cache: its runs are
            # member 0's; e.g. a one-chip step of users any at member 1)
            import shutil  # noqa: PLC0415
            shutil.copy(bdir / "m0.pkl", bdir / f"m{k}.pkl.tmp")
        os.replace(bdir / f"m{k}.pkl.tmp", bdir / f"m{k}.pkl")
        js = json.loads((bdir / f"m{k}.json.tmp").read_text())
        js["wall_s"] = w
        (bdir / f"m{k}.json").write_text(json.dumps(js))
        os.remove(bdir / f"m{k}.json.tmp")
        print(f"base m{k}: {js['step'].get('approx_ms', 0):.3f} ms ({w:.0f} s)", flush=True)
        lo = (js.get("approx") or {}).get("left_out") or {}
        if lo:  # (a chip's enqueues the composition did not reach: the step comes out short)
            print(f"WARNING: base m{k} left {max(lo.values())} enqueues a chip out of the composition ({len(lo)} chips): "
                  f"a fabric kind taken as local (its kernels: approx.FABRIC_KERNELS, ORRERY_APPROX_FABRIC=name,..)? "
                  f"the step is short; see {bdir / f'm{k}.log'}", flush=True)
    first = [k for k in missing if k == 0]
    later = [k for k in missing if k != 0]
    for k in first:
        base_member(k)
    if a.jobs > 1 and len(later) > 1:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(base_member, later))
    else:
        for k in later:
            base_member(k)

    # the design, member by member
    if a.name:
        name = a.name
    elif a.design:
        name = design.name if design.name not in ("step", "wstep") else design.parent.name
    else:
        name = ("timing-" if a.timing_set else "local-") + hashlib.blake2b((a.timing_set or a.local_set).encode(),
                                                                          digest_size=4).hexdigest()
    ddir = a.work / f"design-{name}-{key}"
    ddir.mkdir(parents=True, exist_ok=True)
    def prep(k):  # (each design run starts from a fresh runs cache: the keys name enqueue numbers, not contents)
        out = ddir / f"m{k}"
        for suf in (".pkl", ".json"):
            if os.path.exists(str(out) + suf):
                os.remove(str(out) + suf)
        if a.design and a.full:  # (the design's own full run, its members as the base's)
            more = full_seed_args(k, ddir / "m0.pkl", design, dform, a.extra, a.perturb)
            return step_py + ["-", str(design), *dcommon, "--strat-member", str(k), "--runs-cache", str(out) + ".pkl",
                              "--json", str(out) + ".json", *more]
        if a.design:
            if k and kind in SEED_KINDS and (ddir / "m0.pkl").exists() and not perturbs(a.perturb, k):
                # (member 0's local windows: the same runs for every member, the base's local runs being one for all
                # members (the later base members take member 0's); values as a run of its own. No file: member 0
                # simulated nothing, every run the base's. Also for a design of collectives (its own whole-system runs
                # and context runs still per member: they follow the member's samples in the system), with the cache's
                # stamps (a --snap-changed form refuses the seed without them): seed_from_member0)
                with open(ddir / "m0.pkl", "rb") as f:
                    c0 = pickle.load(f)
                with open(str(out) + ".pkl", "wb") as f:
                    pickle.dump(seed_from_member0(c0, whole=kind == "collective"), f)
            more = []
            # (the 2-pass form: the design's samples once at the base's last offsets, --skew-offsets fixed, unless --extra
            # names --skew-offsets; 128 users real routing, dram48 against the exact -0.547 %: fixed -0.473 +- 0.075 %,
            # a fresh 2-pass -0.636 +- 0.135 % over 6 members, at 2.0 against 3.6 min a member)
            fixed = ["--skew-offsets", "fixed"] if "--skew-pass" in dcommon and "--skew-offsets" not in a.extra else []
            if kind == "collective":
                more = ["--base-sys", "partial"] + fixed
            elif kind == "system":
                more = fixed
            return step_py + ["-", str(design), *dcommon, "--strat-member", str(k), "--base-runs", str(bdir / f"m{k}.pkl"),
                              "--base-case", str(base), "--runs-cache", str(out) + ".pkl", "--json", str(out) + ".json",
                              *more]
        if kind == "timing-set":  # (a full run under the timing change)
            if a.design_seed:
                import shutil  # noqa: PLC0415
                shutil.copy(a.design_seed.format(k=k), str(out) + ".pkl")
            more = (["--base-runs", str(ddir / "m0.pkl"), "--base-case", str(base)]
                    if k and not a.design_seed and not perturbs(a.perturb, k) else [])
            return step_py + ["-", str(base), *common, "--strat-member", str(k), "--runs-cache", str(out) + ".pkl",
                              "--json", str(out) + ".json", *more]  # (members 1..: member 0's local runs)
        # (the base's runs without the local ones; the local run again under the timing change, member 0's for the rest)
        with open(bdir / f"m{k}.pkl", "rb") as f:
            c = pickle.load(f)
        c = {kk: v for kk, v in c.items() if not (isinstance(kk, tuple) and kk[0] in ("local", "basewin"))}
        if k and not perturbs(a.perturb, k):
            with open(ddir / "m0.pkl", "rb") as f:
                c0 = pickle.load(f)
            c.update({kk: v for kk, v in c0.items() if isinstance(kk, tuple) and kk[0] == "local"})
        with open(str(out) + ".pkl", "wb") as f:
            pickle.dump(c, f)
        return step_py + ["-", str(base), *common, "--strat-member", str(k), "--cache-system", "--local-timing-set",
                          a.local_set, "--runs-cache", str(out) + ".pkl", "--json", str(out) + ".json"]

    denv = dict(env)
    if a.timing_set:
        denv["ORRERY_TIMING_SET"] = ",".join(x for x in (env.get("ORRERY_TIMING_SET", ""), a.timing_set) if x)
    t_d = time.perf_counter()
    run_one(prep(0), ddir / "m0.log", a.wait_heavy, a.nice, member_env(denv, a.perturb, 0))  # (member 0 first: the others may take its local runs)
    rest = [(k, ddir / f"m{k}.log") for k in members[1:]]
    if a.jobs > 1 and rest:
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415
        cmds = [(prep(k), log, k) for k, log in rest]
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(lambda x: run_one(x[0], x[1], a.wait_heavy, a.nice, member_env(denv, a.perturb, x[2])), cmds))
    else:
        for k, log in rest:
            run_one(prep(k), log, a.wait_heavy, a.nice, member_env(denv, a.perturb, k))
    t_d = time.perf_counter() - t_d

    # the differences
    fulls, pooled, rows = [], [], []
    for k in members:
        fb, rb = step_of(bdir / f"m{k}.json")
        fd_, rd_ = step_of(ddir / f"m{k}.json")
        d = (fd_ / fb - 1) * 100
        rd = [(rd_[j] / rb[j] - 1) * 100 for j in sorted(rd_) if j in rb]
        fulls.append(d)
        pooled += rd
        se = statistics.stdev(rd) / len(rd) ** 0.5 if len(rd) > 1 else float("nan")
        lg = (ddir / f"m{k}.log").read_text()
        bl = next((ln for ln in lg.splitlines() if ln.startswith("base:")), "")
        sk = skew_estimate(bdir / f"m{k}.json", ddir / f"m{k}.json")
        rows.append({"member": k, "base_ms": fb, "design_ms": fd_, "diff_pct": d, "rounds": rd, "rounds_se_pct": se,
                     "skew_estimate_pct": sk})
        print(f"m{k}: design {fd_:.3f} ms, base {fb:.3f} ms: {d:+.3f} %; rounds {statistics.mean(rd) if rd else float('nan'):+.3f} "
              f"± {se:.3f} % ({len(rd)}){'  [' + bl[:110] + ']' if bl and k == 0 else ''}", flush=True)
    m = statistics.mean(fulls)
    se_m = statistics.stdev(fulls) / len(fulls) ** 0.5 if len(fulls) > 1 else float("nan")
    se_r = statistics.stdev(pooled) / len(pooled) ** 0.5 if len(pooled) > 1 else float("nan")
    base_ms = statistics.mean(r["base_ms"] for r in rows)
    floor, floor_lo = {"local": ("0.01 %", 0.01), "local-set": ("0.01 %", 0.01), "collective": ("0.02 %", 0.02),
                       "system": ("0.05-0.1 %", 0.05),
                       "timing-set": ("0.05-0.1 %", 0.05), "full": ("0.05-0.1 %", 0.05)}[kind]
    if shape == "any-multi":  # (the exact itself moves by about 0.24 % a run on a multi-chip step: a small model's 2-chip TP)
        floor, floor_lo = "0.15 % (a multi-chip step's exact moves about 0.24 % under a null change)", 0.15
    se_ok = se_m if se_m == se_m else 0.0
    verdict = "resolved" if abs(m) > 2 * se_ok and abs(m) > floor_lo else \
        "not resolved (within 2 standard errors or the form's floor)"
    print(f"result: design - base = {m:+.3f} % ± {se_m:.3f} % ({len(fulls)} members; {m / 100 * base_ms * 1e3:+.1f} us "
          f"of {base_ms:.3f} ms); the rounds pooled {statistics.mean(pooled) if pooled else float('nan'):+.3f} ± {se_r:.3f} % "
          f"({len(pooled)}); the form's floor about {floor}: {verdict}", flush=True)
    note = members_note([r["base_ms"] for r in rows], members_given)
    if note:
        print(note, flush=True)
    sks = [r["skew_estimate_pct"] for r in rows if r["skew_estimate_pct"] is not None]
    if sks:
        print(f"skew: the samples' offsets were the base's; the design's own column spreads would move the step by about "
              f"{statistics.mean(sks):+.3f} % (linear estimate, not in the result; --extra \"--skew-offsets own\" runs "
              f"them, with the samples' noise)", flush=True)
    try:
        od = op_diffs([(bdir / f"m{k}.json", ddir / f"m{k}.json") for k in members])
    except (OSError, KeyError, ValueError):
        od = []
    for op, nb, nd, tb, td, dt, sd in od:  # (a chip: the op's summed time over the step, the members' mean)
        print(f"op: {dt:+8.3f} ms a chip  {tb:8.3f} -> {td:8.3f} ms, n {nb:.0f} -> {nd:.0f}"
              + ("" if sd is None else f", members sd {sd:.3f}") + f"  {op[:70]}", flush=True)
    print(f"time: designs {t_d:.0f} s, all {time.perf_counter() - t_all:.0f} s", flush=True)
    (ddir / "result.json").write_text(json.dumps({"base": str(base), "design": str(design), "local_set": a.local_set,
                                                  "timing_set": a.timing_set,
                                                  "kind": kind, "plan": cl, "form": form, "members": rows,
                                                  "diff_pct": m, "se_pct": se_m, "rounds_pooled_se_pct": se_r,
                                                  "floor": floor, "designs_s": t_d,
                                                  "op_diffs": [{"op": r[0], "n_base": r[1], "n_design": r[2],
                                                                "base_ms": r[3], "design_ms": r[4], "diff_ms": r[5],
                                                                "sd_ms": r[6]}
                                                               for r in od]}, indent=1, default=str))


if __name__ == "__main__":
    main()
