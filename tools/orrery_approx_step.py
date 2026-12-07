"""The approximate mode of a captured step against an exact record (checks/step_golden.py record): per op and step.

    PYTHONPATH=<worktree> python tools/orrery_approx_step.py <exact record.json> <case> [--chips 0] [--count N]
        [--threads T] [--level program|args] [--json out.json]

The form for design differences: the experts op sampled on each mesh column
from its own layers, several rounds, a fixed load slope, the local kinds on one chip of each harvest averaged over a
few of their enqueues, e.g.
    --local harvest --local-apart --routing 1 --routing-fit strat --rounds 8 --routing-load eff --routing-slope 5300
    --sync groups --local-spread 3 --spread-samples 3
(--strat-member k for the k-th run of an ensemble; --runs-cache keeps the runs, --cache-only composes them again.)
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

from orrery import approx
from orrery.cache import default_timing
from orrery.capture import Capture, MultiChip
from orrery.thp import reexec_for_thp

reexec_for_thp()  # (Linux: glibc's malloc in huge pages, orrery/thp.py; ORRERY_THP=0: off)


def _on_local_waits(et, ev, tb):
    """A run that stalled (approx.LocalWaits, --local-stall): its kinds wait for a program they do not run with, so
    they are timed by context runs from now on (approx.WAIT_KINDS, kept in ORRERY_CACHE_DIR's local_waits.json; a
    context run that stalled reaches one fabric enqueue further back) and this run starts again (the process exec'd
    anew, at most 8 times)."""
    import os as _os  # noqa: PLC0415
    tries = int(_os.environ.get("ORRERY_APPROX_WAITS_TRIES", "0"))
    if isinstance(ev, approx.LocalWaits) and tries < 8:
        approx.save_local_waits(ev.kinds, ev.names)
        ks = dict(approx.WAIT_KINDS)
        for k_, v_ in ev.kinds.items():
            ks[k_] = max(v_, ks.get(k_, 0))
        print(f"kinds that wait for a program they do not run with (a run stalled{ev.where}): {ev.names}, depth "
              f"{sorted(set(ev.kinds.values()))}; timed by context runs from now on (ORRERY_CACHE_DIR local_waits.json), "
              f"the run again", flush=True)
        _os.execve(sys.executable, [sys.executable] + sys.argv,
                   dict(_os.environ, ORRERY_APPROX_WAITS=";".join(f"{k_}:{v_}" for k_, v_ in sorted(ks.items())),
                        ORRERY_APPROX_WAITS_TRIES=str(tries + 1)))
    sys.__excepthook__(et, ev, tb)


sys.excepthook = _on_local_waits

ap = argparse.ArgumentParser()
ap.add_argument("exact", help="the exact record (step_golden record / orrery_step --out), or - for none (the approximate "
                "step alone: a design screened against its base, tools/orrery_screen.py)")
ap.add_argument("case", type=Path, help="the step's capture")
ap.add_argument("--chips", default="0")
ap.add_argument("--count", type=int, default=0)
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--level", default="program")
ap.add_argument("--json", type=Path)
ap.add_argument("--routing", type=int, default=0, help="the experts op's kind by its routing's load (--routing-load of "
                "the chip's mesh column): with --routing-fit line, this many layers sampled and the rest on the line "
                "through them per chip; with slope (any N > 0), one more layer and one slope over the chips")
ap.add_argument("--routing-fit", choices=["spread", "slope", "line", "samples", "first", "strat"], default="spread",
                help="spread: no more layer run, the one run is the layer whose columns' loads spread most and the "
                     "slope comes from its chips; slope: one more layer, one slope over the chips; line: --routing "
                     "layers and a line per chip; samples: --rounds runs of every mesh column, each its own layer, "
                     "each later layer's column one of the samples (approx.run_approx load_fit samples)")
ap.add_argument("--routing-alternate", action="store_true", help="with --routing-fit slope: each later layer's "
                "columns take the first or the second run by turns (approx.run_approx alternate)")
ap.add_argument("--local-samples", type=int, default=1, help="a kind without fabric kernels: its first this many "
                "enqueues run, every other one their mean (approx.run_approx local_samples)")
ap.add_argument("--spread-samples", type=int, default=1, help="a fabric kind without a load fit: this many of its "
                "enqueues run, spread over the sequence (first, last, between), every other one their mean "
                "(approx.run_approx spread_samples)")
ap.add_argument("--spread-at", choices=["ends", "mid"], default="ends", help="where --local-spread / --spread-samples "
                "take a kind's runs: its first and last enqueues and evenly between (ends), or the middles of "
                "equal parts (mid: the often atypical first and last left out; approx.run_approx spread_at)")
ap.add_argument("--local-spread", type=int, default=1, help="a kind without fabric kernels: this many of its "
                "enqueues run on the local chips, spread over the sequence, every other one their mean "
                "(approx.run_approx local_spread)")
ap.add_argument("--runs-cache", help="a pickle of the runs: read when it has them, else written (approx.run_approx; a cache "
                "keeps the timing it was made under and stops a run under another: approx.check_timing)")
ap.add_argument("--rounds", type=int, default=2, help="with --routing-fit samples / strat: the runs (each a sample a column); "
                "0: the census, one round for every enqueue of the sampled kind (each layer its own sample, no round split)")
ap.add_argument("--strat-member", type=int, default=0, help="with --routing-fit strat: the ensemble member (its layers "
                "per column: places member x rounds .. of a fixed order per column, approx.run_approx strat_member)")
ap.add_argument("--strat-seed", type=int, default=1, help="with --routing-fit strat: the seed of the columns' orders")
ap.add_argument("--strat-pool", choices=["own", "all", "near", "mean"], default="own", help="with --routing-fit strat: a "
                "later layer's column takes its own column's samples by turns, or every column's, or (near) its own "
                "column's sample nearest in the sequence, or (mean) the mean of its own column's samples, each moved to "
                "the layer's loads / parts as the one taken by turns is (it changes the approximate mode's "
                "values)")
ap.add_argument("--strat-order", choices=["random", "spread"], default="random", help="with --routing-fit strat: the "
                "rounds' layers in a pseudo-random order per column, or evenly spread over the step, every "
                "column the same layer, by member a phase (approx.run_approx strat_order; with --strat-pool near: a "
                "stratified sample of a kind whose time drifts along the step)")
ap.add_argument("--routing-slope", type=float, default=None, help="one slope (cycles per active expert) instead of "
                "fitting it (approx.run_approx slope_value; e.g. 10835, an exact 32-chip decode step record's)")
ap.add_argument("--gap", type=int, default=700, help="the dispatcher's gap (a null change: 701 moves nothing but the "
                "order of equal-time steps; the spread of the step over such runs is the form's resolution)")
ap.add_argument("--routing-eff", type=float, default=3.47, help="with --routing-load eff: the load is active + this x "
                "items (items = the units, a unit up to 32 tokens of an expert, in groups of --routing-group: the op's "
                "work items; an exact 32-chip decode step's column times: 18.4 k cycles an item, 5.3 k an active expert)")
ap.add_argument("--routing-group", type=int, default=8, help="units an item (64 / the intermediate tiles a chip: 8)")
ap.add_argument("--routing-wbytes", choices=["off", "auto"], default="off",
                help="auto: the load's active experts counted as the weight bytes the experts op reads, in BFP8 experts' "
                     "worth (moe_routing.weight_reads: each active expert in the weights' format, 576 / 1088 for BFP4 or the "
                     "progressive form's base, plus the progressive form's corrections by route_build's budget); the "
                     "plain BFP8 weights give the same figure as off")
ap.add_argument("--routing-prog-f", type=float, default=None,
                help="with --routing-wbytes auto: the progressive form's F (GLM53_MOE_PROG_F) when the capture's run log "
                     "has no build of route_build to read it from (default: the log's, else the plain form)")
ap.add_argument("--routing-load", choices=["active", "picks", "rows", "items", "eff"], default="active",
                help="the load figure: active = the column's experts with any token (on a 32-chip decode step the "
                     "experts op's time per chip follows it, corr +0.94; the picks do not, +0.16), picks = the tokens' "
                     "picks, rows = the tile rows (an expert past 32 tokens counts twice)")
ap.add_argument("--sync", choices=["none", "groups", "collectives", "replay", "after"], default="none",
                help="groups: a collective (a fabric kind without a load) is a barrier among the chips it ties (from "
                     "the system's message log); replay: every collective run, in calls between the kinds with loads, "
                     "each chip's gap before it the composed local work since its previous one (with --routing-fit samples)")
ap.add_argument("--routing-subset", action="store_true",
                help="with --routing-fit spread: the experts op's one run on two mesh columns only (the least and the "
                     "most active in it), the other chips from their row's chip there (approx.run_approx load_groups)")
ap.add_argument("--fill-logits", action="store_true", help="as orrery_step.py --fill-logits (orrery.fill)")
ap.add_argument("--fill-l1", action="store_true", help="as orrery_step.py --fill-l1 (orrery.fill.l1; orrery_step's "
                "default: give it here to compare with such exact runs)")
ap.add_argument("--fill-state", action="store_true", help="as orrery_step.py --fill-state (orrery.fill.state)")
ap.add_argument("--fill-l1-from", type=Path, help="as orrery_step.py --fill-l1-from (orrery.fill.l1_from, after "
                "--fill-l1: another device step's values, e.g. a traced replay's routing from tools/orrery_route_fill.py); "
                "--routing's loads then read its route_build w_all records over the snapshot's, and the runs cache "
                "keeps the file's digest)")
ap.add_argument("--w1x-seals", action="store_true", help="with --drisc whose W1 table has W1X's X table (the "
                "model's GLM53_W1X): W1X's x region sealed just before each x_proj reader's go, as the step's DRAM cores leave it "
                "(orrery.fill.x_seals): the local kinds run on a system without DRAM cores, where the reader would "
                "find no seal and read DRAM; the runs cache keeps the mark (orrery_screen gives it to a W1X capture's "
                "form)")
ap.add_argument("--w1x-hold", action="store_true", help="with --w1x-seals: each sample round goes only once every "
                "DRISC's window part before it (its W1X x copy included: mailbox word 10) is done, as in a step whose "
                "attention between two experts ops is long enough for the copy (no x copy cut). Without it the copy left "
                "after the round's post-context enqueues runs beside the next round's router and the op's start (a round "
                "is the op's stretch, not the step's ~180 us of attention after the reader), and the next round's seals "
                "race the copy's own (orrery_screen gives it with --w1x-seals)")
ap.add_argument("--fill-picks", action="store_true", help="as orrery_step.py --fill-picks (orrery.fill.picks: a sparse "
                "attention's top-k picks, which a long-context step's DSA ops read; without them a 1M step stops)")
ap.add_argument("--picks-seed", type=int, default=0, help="with --fill-picks: the picks' seed (as orrery_step.py)")
ap.add_argument("--snap-changed", nargs="?", const="all", default=None, choices=["all", "dram"],
                help="(all, or dram: the DRAM records only, the L1 ones at every enqueue) a buffer's snapshot written again only when its bytes "
                "changed since the system's last write of it, the record kept per system across the runs, and --prelude "
                "run on each system before its first live run (approx.run_approx snap_changed; as orrery_step.py "
                "--snap-changed, its default for a no-device capture: the mock's snapshots are its old copies of host "
                "writes, which wipe what the step's own programs made, e.g. a long-context step's positions). Off: every "
                "record at every enqueue")
ap.add_argument("--no-snap-changed", action="store_true", help="every snapshot record at every enqueue also for a "
                "no-device (mock) capture, whose default here is --snap-changed --snap-catchup as orrery_step's (its "
                "--snap-changed) and orrery_screen's (both flags): the mock's snapshots are its old copies of host writes, "
                "and a member run without the policy puts them over the positions the step's input stage makes (a "
                "32-chip decode step's mock: the drafter's SDPA decode at 0.55 x and the KDA prepare at 1.06 x of the "
                "exact, the per-op errors twice the exact's)")
ap.add_argument("--no-snap-catchup", action="store_true", help="with a mock's default --snap-changed: no --snap-catchup")
ap.add_argument("--snap-catchup", action="store_true", help="with --snap-changed: a run that starts in the middle of the "
                "step first writes, on each chip, the DRAM snapshot records of the earlier enqueues its system has not "
                "written (approx.run_approx snap_catchup: a no-device capture records a buffer once, at its first reader; "
                "without them the rounds' routing has no shared expert). Off: none")
ap.add_argument("--local-stall", type=int, default=approx.LOCAL_STALL, help="cycles without a program done on a local "
                "system (or in a context run): the run stops and its stuck kinds are timed by context runs from then on "
                "(they wait for a program they do not run with), the run again (approx.run_approx local_stall). 0: off (such a run "
                "spins to its until, its programs left out of the composition)")
ap.add_argument("--prelude", default="auto", help="with --snap-changed: the enqueues (indices into the capture's) each "
                "system runs once before its first live run, the programs whose writes the step's later ones read (the "
                "positions from the input unpack). auto: the step's enqueues before its first fabric one (its input "
                "stage); '': none; I,..: these")
ap.add_argument("--ring-gaps", action="store_true", help="the kernel config ring's stalls in the composition "
                "(orrery.ring.waits over the step, as orrery_step.py --ring-gaps, its default)")
ap.add_argument("--local-timing-set", default="", help="name=value,..: timing changes for the local system only (a "
                "design that changes the kinds without fabric kernels alone, e.g. tt_scale_pct=99 there: its system runs "
                "are the base's, from a --runs-cache made without the local runs)")
ap.add_argument("--coll-skew", default="", help="s,cap: a collective's tail shortens by s a cycle of its group's "
                "arrival spread up to cap (with --sync groups / after; e.g. 0.27,9000 from an exact 32-chip decode step's row all-reduce: "
                "approx.run_approx coll_skew)")
ap.add_argument("--cache-system", action="store_true", help="the whole system not booted: its runs come from "
                "--runs-cache (a form that changes only the local kinds' runs, e.g. --local, tried on a form's cache); "
                "the local system (--local-apart) is booted and runs")
ap.add_argument("--cache-only", action="store_true", help="no system booted: every run comes from --runs-cache (a "
                "composition tried on runs made before, in seconds and little memory; a run missing from it fails)")
ap.add_argument("--local-apart", action="store_true", help="the local kinds on a system of the local chips alone")
ap.add_argument("--use-rounds", default="", help="with --routing-fit samples / strat: only these rounds' samples "
                "(comma list of round indices) in the composition, every round run or taken from --runs-cache "
                "(approx.run_approx use_rounds: one R-round run composed again as R one-round members, --cache-only)")
ap.add_argument("--round-split", action="store_true", help="with --routing-fit samples / strat and --rounds R > 1: "
                "after the composition, compose again once per round from the runs (each round's samples alone: R "
                "one-round members sharing the other runs) and report their steps, mean and standard error "
                "(\"round_split\" in the json)")
ap.add_argument("--preload-gaps", choices=["auto", "on", "off"], default="auto", help="the composition's go under the "
                "timing's dispatch_preload: the dispatcher's (previous DONE + dispatch_go_mc, no sooner than the "
                "previous go + the program's preload; approx.run_approx dispatch) instead of --gap after the previous end; "
                "auto: on when dispatch_preload is (the go is then dispatch_go_mc, 125 cycles, after the DONE, not 700)")
ap.add_argument("--drisc", nargs=3, metavar=("RECORD", "IMAGES", "IMAGE_RECORD"), help="as orrery_step --drisc: W1's "
                "landing on the DRAM cores (orrery.drisc). With --routing-fit samples / strat, before each round "
                "of samples the op cores' landing holds the sampled layer's experts (the seals the window before writes "
                "in the step: approx.run_approx samp_prep); the DRISCs then run beside the samples as in the step")
ap.add_argument("--drisc-log", type=Path, help="with --drisc: each DRAM core's DMA reads and NoC commands with their "
                "cycles in the whole system's run (the sample rounds) into this .npz, with each round's programs "
                "(orrery.drisc.log_dump, a diagnostic: no value changes; tools/orrery_drisc_windows.py)")
ap.add_argument("--skew-pass", type=int, default=0, help="with --routing-fit samples / strat: this many more passes, "
                "each running the experts op's samples again with each column's chips starting at their go offsets in "
                "the composition before (approx.run_approx samp_offsets: 128 users' samples "
                "started together come out 2.4 %% short), the other runs from the runs cache (in memory without "
                "--runs-cache). The offsets used are kept in --runs-cache (\"skew_offsets\")")
ap.add_argument("--skew-offsets", choices=["base", "fixed", "own"], default="base", help="with --skew-pass and kept "
                "offsets (--base-runs, --cache-system, --skew-offsets-from): base = a pass whose whole-system runs all "
                "came from the base's runs takes the base's offsets (under the design's numbers), so its samples come "
                "from the base too (a design of local kinds only: its own offsets differ by a few cycles, reported); "
                "fixed = one pass at the base's last offsets from the start (a design that changes the experts op runs "
                "its samples once, not twice; the composition's own offsets reported against them); own = always the "
                "offsets of this composition")
ap.add_argument("--skew-pass0-rounds", type=int, default=0, help="with --skew-pass and no kept offsets: the first pass "
                "(whose composition only gives the next pass its offsets) with this many rounds of samples instead of "
                "--rounds, the offsets then taken for every experts-op enqueue of the composition (not only its samples): "
                "fewer sample runs in a base run of the 2-pass form (0: --rounds)")
ap.add_argument("--skew-offsets-from", help="a runs cache whose kept offsets (\"skew_offsets\") --skew-offsets base / "
                "fixed takes (default: --base-runs, or --runs-cache with --cache-system / --cache-only)")
ap.add_argument("--local", default=None, help="kinds without fabric kernels run on these chips only (comma list; "
                "'harvest': one chip of each harvest; 'all': every chip, each taking its own time)")
ap.add_argument("--local-pool", choices=["mean", "turns"], default="mean", help="with --local-spread / --local-samples: "
                "a local kind's other enqueues take the mean of its runs per chip, or by turns one run (every chip the "
                "same one: a kind whose work differs by chip keeps a run's spread over the chips; approx.run_approx "
                "local_pool)")
ap.add_argument("--local-loads", default="", help="FILE:FUNC, FUNC(capture, entry) -> {chip: (x1, ..)} or None: a "
                "local kind whose enqueues all give features takes time = a + b . x fitted on its runs (approx.run_approx "
                "local_load_fn; e.g. orrery/prefill_loads.py:features, a prefill chunk's MoE ops by their routing "
                "tables)")
ap.add_argument("--local-load-resid", choices=["off", "turns"], default="off", help="with --local-loads: each other "
                "enqueue also takes, by chip, the residual (time less fit) of the kind's runs by turns (the slowest "
                "chip's wait after it; approx.run_approx local_load_resid)")
ap.add_argument("--local-spread-loads", type=int, default=0, help="S: with --local-loads, the kinds with features run S "
                "enqueues spread over the step (their fits' points), the other local kinds --local-spread")
ap.add_argument("--local-context", type=int, default=0, help="N: each (kind before, kind) group of N local enqueues "
                "or more takes the time of its first one run after --local-context-depth enqueues before it (a local "
                "program's time depends on the one before it: approx.run_approx local_context; 0 off)")
ap.add_argument("--local-context-depth", type=int, default=1)
ap.add_argument("--routing-feats", nargs="?", const="line", choices=["line", "split"], default=None,
                help="with --routing-fit strat and --routing-load eff: the samples' tails fit on the weight reads and "
                "the items apart (a line with an intercept from the run's own samples), each layer's chips moved by "
                "that fit at their own parts instead of --routing-slope times the load's difference (line, the bare "
                "flag; approx.run_approx load_feats_fn). split (with --strat-same): the "
                "layer's mean by that line, each chip's deviation from it by a second fit within the rounds "
                "(approx.run_approx feats_split)")
ap.add_argument("--coll-by-prev", action="store_true", help="a fabric kind's enqueues apart by the kind before each "
                "(the row all-reduce after the experts op apart from the one after an attention op): each its own run, "
                "tail and groups (approx.run_approx coll_by_prev)")
ap.add_argument("--local-context-kinds", default="", help="s:D[:S],..: every local kind whose kernels' names contain s takes "
                "the time of its first enqueue run after the D enqueues before it (on the whole system when they hold a "
                "fabric kind; S > 1: S of its enqueues spread over the step run so, the j-th taking run j mod S): a kind "
                "whose time depends on data another op writes and no snapshot carries, e.g. a "
                "gather by an index table a collective made (approx.run_approx local_context_kinds; default none)")
ap.add_argument("--coll-context", type=int, default=0, help="D: each collective's simulated enqueues (first and spread "
                "samples) run again after their D enqueues before them on the whole system, its tails from there (with "
                "--sync groups; approx.run_approx coll_context; 0 off)")
ap.add_argument("--strat-same", action="store_true", help="with --routing-fit strat: every mesh column samples the same "
                "layers (a round's columns run one layer; approx.run_approx strat_same)")
ap.add_argument("--post-context", type=int, default=0, help="D: with --routing-fit samples / strat, "
                "each round of samples also runs the D enqueues after its sampled enqueue on every chip (without "
                "--strat-same: the round's first column's; each chip timed from its own column's sample), and the local "
                "kinds at those places after every experts-op enqueue take the rounds' time at the same distance from "
                "the experts op's end on the chip (an engine the experts op starts, W1's DRISC copy in its end window, "
                "slows what runs after it; approx.run_approx post_context; 0 off)")
ap.add_argument("--post-pool", choices=["mean", "turns", "sample"], default="mean", help="with --post-context: the local "
                "kinds after the sampled kind take the K nearest runs' mean at the chip's distance (mean), "
                "or also each chip's residual from that mean in round j mod R (turns: the chips' spread an engine left "
                "running gives them; sample: the same from the round whose run gave the layer's own sample of the "
                "op; approx.run_approx post_pool)")
ap.add_argument("--load-split", choices=["off", "shrink"], default="off", help="with --routing-fit strat and a slope "
                "(no --routing-feats): off (each column its sample's tail + the slope x its own load's "
                "difference), or shrink: the slope moves the layer's mean, each column's deviation from it a within "
                "slope fitted within the rounds and shrunk by its t (approx.run_approx load_split)")
ap.add_argument("--feats-within", choices=["fit", "keep"], default="fit", help="with --routing-feats split: fit "
                "(each column's deviation from its layer's mean moved by the within fit at its parts less the "
                "sample's), or keep: only the layer's mean moves (the line), each column keeps its sample's deviation "
                "(approx.run_approx feats_within)")
ap.add_argument("--sample-context", type=lambda v: -1 if v == "gap" else int(v), default=0, help="D: each experts-op "
                "sample after the D enqueues before it in the sequence on its column's chips (its layer's router and mHC "
                "read; approx.run_approx sample_context); gap: after the enqueues between its kind's enqueue before it "
                "(less its --post-context enqueues) and itself, the step's stretch between two layers' ops (an engine "
                "the op leaves running, W1's copy, then has the step's time before the next round)")
ap.add_argument("--base-runs", help="a base design's runs cache (--runs-cache of a run of the same form on --base-case): "
                "the runs whose enqueues are the same as the base's (kind, runtime args, snapshot) are taken from it, the "
                "rest simulated (the local run in windows around the changed enqueues; approx.run_approx base). "
                "The systems are booted only when something has to run")
ap.add_argument("--base-case", type=Path, help="with --base-runs: the base design's capture")
ap.add_argument("--base-window", default="4,4", help="with --base-runs: w,v enqueues before and after a changed one in "
                "its local window")
ap.add_argument("--base-sys", choices=["all", "partial"], default="all", help="with --base-runs: the whole system's runs "
                "all from the base or all simulated (all), or the samples whose enqueues are the base's from the base while "
                "the rest (collectives) is simulated (partial: a design of collectives only; with --skew-pass use "
                "--skew-offsets fixed)")
ap.add_argument("--base-loose", action="store_true", help="with --base-runs: an enqueue of an unchanged kind maps to "
                "the base's even when its runtime args or snapshot differ")
a = ap.parse_args()
if a.routing_subset and "ORRERY_SNAP_EARLY" not in __import__("os").environ:
    # (the experts op run on two mesh columns only: its H1 records from the columns left out never come, and the
    # snapshot's (taken after every chip ran) stands for them; with the fabric-first snapshots (ORRERY_SNAP_EARLY 1) the
    # running columns' early writes are kept and the op waits for the rest to the until: on a 32-chip decode step 1,472
    # programs left out, 12 minutes. So the subset run takes the snapshot's values)
    __import__("os").environ["ORRERY_SNAP_EARLY"] = "0"
    print("--routing-subset: ORRERY_SNAP_EARLY=0 (the subset run of the experts op takes the snapshot for the columns left "
          "out; set ORRERY_SNAP_EARLY to override)", flush=True)
t0 = time.perf_counter()
full = Capture.load(a.case)
cap = full
skip = set()
chips = [int(x) for x in a.chips.split(",")] if a.chips else []
if chips:
    cap = full.subset(chips)
    fab = ("worker_writer", "multicast_writer", "tt_fabric_mux", "head_pick2_col", "h1_send")
    skip = {p.id for p in cap.bundle.programs if any(k in fab for k in p.kernel_names)}
class _NoSystem:  # (--cache-only: the runs come from the cache; anything that would simulate fails)
    def __init__(self, cap_):
        self.cap = cap_
        self.sys = self
        self.now = 0

    def __getattr__(self, name):
        raise RuntimeError(f"--cache-only: {name} needs a system (a run missing from --runs-cache)")


class _Lazy:  # (--base-runs: a system booted at its first use; nothing booted when every run comes from the base)
    def __init__(self, cap_, make, name):
        self.cap = cap_
        self._make = make
        self._name = name
        self._m = None

    @property
    def booted(self):
        return self._m is not None

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_m", "_make", "_name"):
            raise AttributeError(name)
        if self._m is None:
            t_ = time.perf_counter()
            self._m = self._make()
            print(f"booted the {self._name} system ({time.perf_counter() - t_:.1f} s)", flush=True)
        return getattr(self._m, name)


drisc_started, w1 = None, None
phases = {}  # (diagnostics: where the wall time goes, seconds; printed as "phases:" and kept in the json)


_in_call = [False]  # (a lazy system booted inside a run_approx call: its boot is inside that call's time too)


def _ph(name, t_):
    if _in_call[0]:
        name += " (in a call)"
    phases[name] = phases.get(name, 0.0) + time.perf_counter() - t_


calls = []  # (diagnostics: each run_approx call's wall time and the runs it simulated: count, wall, engine)


def _note(label, r_):
    _in_call[0] = False
    ax_ = r_.get("_approx", {})
    lv = ax_.get("live", {})
    calls.append({"call": label, "wall_s": round(ax_.get("wall_s", 0.0), 2), "runs": lv.get("runs", 0),
                  "runs_wall_s": round(lv.get("wall_s", 0.0), 2), "runs_engine_s": round(lv.get("engine_s", 0.0), 2)})
    return r_


def _call(label, f_):  # (a run_approx call, timed: _note)
    _in_call[0] = True
    return _note(label, f_())


def _boot_whole():
    global drisc_started, w1
    t_b = time.perf_counter()
    m = MultiChip(cap, default_timing(), threads=a.threads, dram_risc=bool(a.drisc))
    for r in m.runs:
        r.keep_payload(True)
    if chips:
        m.sys.drop_unlinked(True)
    m.start_eth_firmware()
    m.replay(wait_budget=200_000 if chips else 5_000_000)
    if a.drisc:  # (as orrery_step --drisc: W1's DRISCs booted, then go)
        from orrery import drisc as _drisc  # noqa: PLC0415
        _go_t = _drisc.go_addr_from(cap.bundle.programs[0].hal("GO_MSG")[0])
        _cols = [int(c.coord[-1]) if c.coord else i % 4 for i, c in enumerate(cap.spec.chips)]
        _launch = _drisc.w1_launch(a.drisc[0], a.drisc[1], a.drisc[2], _go_t, _cols)
        drisc_started = _drisc.add_to_multichip(m, _launch)
        if a.drisc_log:
            _drisc.log_on(m, 2)
        m.sys.run(m.sys.now + _launch.boot_cycles)
        _drisc.go(m, drisc_started)
        print(f"DRISC: {sum(map(len, drisc_started))} DRAM cores booted, go at {m.sys.now}", flush=True)
    _ph("boot_whole", t_b)
    return m


if a.drisc:
    w1 = json.loads(Path(a.drisc[0]).read_text())
if a.cache_only or a.cache_system:
    mc = _NoSystem(cap)
elif a.base_runs:
    mc = _Lazy(cap, _boot_whole, "whole")
else:
    mc = _boot_whole()
entries = cap.seq[:a.count] if a.count else cap.seq
facts = approx.load_facts(full)  # (every program's facts from one parse each, or from ORRERY_CACHE_DIR)
print(f"program facts: {facts['cached']} from the cache dir, {facts['parsed']} parsed ({facts['s']:.1f} s)", flush=True)
_unk = sorted({k for e_ in (cap.seq[:a.count] if a.count else cap.seq) for rg in e_["ranges"]
               for k in approx.prog_facts(full, full.program(rg["pid"])).get("dunk", ())})
if _unk:  # (e.g. a copy of an assembled mock with its links followed: its new kernels' ELFs left out)
    print(f"WARNING: {len(_unk)} kernels with neither a disassembly nor an ELF in the capture (their fabric use unknown, "
          f"taken as local: a collective among them would run on the local system and never end): {', '.join(_unk[:12])}"
          f"{' ..' if len(_unk) > 12 else ''}. A copy of an assembled no-device capture needs its mock's elf/kernels "
          f"(the programs_from capture's) beside the system part's", flush=True)
t1 = time.perf_counter()
_pre_t1 = sum(phases.values())  # (a whole system booted before t1: inside "load")
local = None
if a.local == "harvest":
    seen = {}
    for c in cap.spec.chips:
        seen.setdefault(c.harvest, c.id)
    local = list(seen.values())
elif a.local == "all":  # (every chip its own local run: kinds whose work differs by chip, e.g. a prefill's MoE ops)
    local = [c.id for c in cap.spec.chips]
elif a.local:
    local = [int(x) for x in a.local.split(",")]
local_mc = None
if local and a.local_apart and a.cache_only:
    local_mc = _NoSystem(cap.subset(local))
elif local and a.local_apart:
    ltm = default_timing()
    for kv in filter(None, a.local_timing_set.split(",")):
        k_, v_ = kv.split("=")
        ltm[k_.strip()] = int(v_, 0)

    def _boot_local(c_=cap):
        t_b = time.perf_counter()
        m = MultiChip(c_.subset(local), ltm, threads=a.threads)  # (the threads do not change the values)
        for r in m.runs:
            r.keep_payload(True)
        m.sys.drop_unlinked(True)
        m.start_eth_firmware()
        m.replay(wait_budget=200_000)
        _ph("boot_local", t_b)
        return m
    local_mc = _Lazy(cap.subset(local), _boot_local, "local") if a.base_runs else _boot_local()
load_fn = None
load_feats_fn = None
if a.routing:
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parent))
    from orrery import moe_routing as routing  # noqa: E402
    coord = {c.id: c.coord for c in cap.spec.chips}
    cache_r = {}
    # (the routing summaries kept under ORRERY_CACHE_DIR between processes, each stamped with its snapshot's size and time)
    _rdir = full._orrery_cache_dir()
    _rfile = _rdir / "routing.json" if _rdir else None
    _rdisk = json.loads(_rfile.read_text()) if _rfile and _rfile.exists() else {}
    _rnew = [0]

    _over = None
    if a.fill_l1_from:  # (the experts op's routing from the file's w_all, as its runs read it)
        from orrery import fill as _fill0  # noqa: E402
        _over = _fill0.l1_from_dram(full, a.fill_l1_from, "route_build")
        _st0 = Path(a.fill_l1_from).stat()
        _over_stamp = [str(Path(a.fill_l1_from).resolve()), _st0.st_size, _st0.st_mtime_ns]
        print(f"routing loads from {a.fill_l1_from}: {len(_over)} experts ops' w_all", flush=True)

    def _summary(n):
        st_ = (full.root / "dump" / f"snap_{n}.bin").stat()
        stamp = [st_.st_size, st_.st_mtime_ns] + ([_over_stamp] if _over is not None else [])
        hit = _rdisk.get(str(n))
        if hit and hit["stamp"] == stamp and (a.routing_wbytes == "off" or all("routed" in v for v in hit["s"].values())):
            return {int(k): v for k, v in hit["s"].items()}
        s_ = routing.summary(full, n, over=_over.get(n) if _over is not None else None)
        _rdisk[str(n)] = {"stamp": stamp, "s": {str(k): v for k, v in s_.items()}}
        _rnew[0] += 1
        return s_

    _prog_f = [None]
    if a.routing_wbytes == "auto":
        _pf_src = "given"
        if a.routing_prog_f is not None:
            _prog_f[0] = a.routing_prog_f
        else:
            _prog_f[0], _pf_src = routing.prog_f_source(full)
        print(f"routing weight reads: the progressive form's F {_prog_f[0]}"
              + (f" (from {_pf_src})" if _pf_src else " (none in the run log or an env.json: the plain form)"),
              flush=True)

    def load_fn(e):
        if not any("gu_compute" in k for rg in e["ranges"] for k in cap.program(rg["pid"]).kernel_names):
            return None
        if e["n"] not in cache_r:
            s_ = _summary(e["n"])
            def items(v):
                return -(-sum(-(-x // 32) for x in v["counts"]) // a.routing_group)
            if a.routing_wbytes == "auto":
                wr = routing.weight_reads(full, e["n"], s_, _prog_f[0])
                act = {c: wr[c] for c in s_}
            else:
                act = {c: v["active"] for c, v in s_.items()}
            fig = {"active": lambda c, v: act[c], "picks": lambda c, v: v["picks"],
                   "rows": lambda c, v: sum(-(-x // 32) for x in v["counts"]), "items": lambda c, v: items(v),
                   "eff": lambda c, v: act[c] + a.routing_eff * items(v)}[a.routing_load]
            cache_r[e["n"]] = {d: float(fig(coord[d][1], s_[coord[d][1]])) if coord[d][1] in s_ else 0.0
                               for rg in e["ranges"] for d in rg["devices"]}
            cache_f[e["n"]] = {d: (float(act[coord[d][1]]), float(items(s_[coord[d][1]])))
                               for rg in e["ranges"] for d in rg["devices"] if coord[d][1] in s_}
        return cache_r[e["n"]]

    cache_f = {}

    def _feats(e):
        return cache_f.get(e["n"]) if load_fn(e) is not None else None
    if a.routing_feats:
        if a.routing_load != "eff" or a.routing_fit != "strat":
            raise SystemExit("approx_step: --routing-feats goes with --routing-load eff --routing-fit strat")
        load_feats_fn = _feats
extra = None
t_fill = time.perf_counter()
if a.fill_logits:
    from orrery import fill as _fill  # noqa: E402
    extra = _fill.logits(full)
if a.fill_state:
    from orrery import fill as _fill  # noqa: E402
    extra = _fill.state(full, inner=extra)
if a.fill_picks:  # (orrery_step's order: logits, state, picks, l1)
    from orrery import fill as _fill  # noqa: E402
    extra = _fill.picks(full, inner=extra, seed=a.picks_seed)
if a.fill_l1:
    from orrery import fill as _fill  # noqa: E402
    extra = _fill.l1(full, inner=extra)
fills_mark = None
if a.fill_l1_from:
    from orrery import fill as _fill  # noqa: E402
    extra = _fill.l1_from(full, a.fill_l1_from, inner=extra)
    fills_mark = f"l1_from:{_fill.file_mark(a.fill_l1_from)}"
    print(f"L1 values from {a.fill_l1_from} ({fills_mark})", flush=True)
_ph("fills", t_fill)
x_seals = None
if a.w1x_hold and not a.w1x_seals:
    raise SystemExit("approx_step: --w1x-hold goes with --w1x-seals")
if a.w1x_seals:
    if not a.drisc:
        raise SystemExit("approx_step: --w1x-seals goes with --drisc (the W1 record's X table)")
    from orrery import drisc as _drisc_x, fill as _fill  # noqa: E402
    _xr = [r_ for r_ in (_drisc_x.w1x_region(t_) for t_ in w1["tables"]) if r_]
    if not _xr:
        print("W1X x seals: the W1 record has no X table (x_on 0): none written", flush=True)
    else:
        if len({r_[0] for r_ in _xr}) != 1:
            raise SystemExit(f"approx_step: the W1 tables' x regions differ: {sorted({r_[0] for r_ in _xr})}")
        _xreg, _xtags = _xr[0][0], set().union(*(r_[1] for r_ in _xr))
        # (the regions by the kernel's layout: x_proj's, and o_proj's with GLM53_W1X_O; the seal's xor for the tests'
        # GLM53_W1X_TEST seal no reader takes)
        _xlay = _drisc_x.w1x_layout(w1["tables"][0])
        if _xlay is not None and any([r_["addr"] for r_ in (_drisc_x.w1x_layout(t_) or {"regions": []})["regions"]]
                                     != [r_["addr"] for r_ in _xlay["regions"]] for t_ in w1["tables"]):
            raise SystemExit("approx_step: the W1 tables' W1X regions differ")
        _xregs = ([(r_["addr"], _xtags, _xlay["xor"]) for r_ in _xlay["regions"]] if _xlay is not None
                  else [(_xreg, _xtags, 0)])
        extra = x_seals = _fill.x_seals(full, _xregs, None, inner=extra)
        fills_mark = (fills_mark + "+" if fills_mark else "") + f"w1x_seals:{_xreg:#x}" + "".join(
            f",{r_['name']}:{r_['addr']:#x}" for r_ in (_xlay["regions"][1:] if _xlay else ())) + (
            f"^{_xlay['xor']:#x}" if _xlay and _xlay["xor"] else "")
        if a.w1x_hold:
            fills_mark += "+hold"
        print(f"W1X x seals: the regions {', '.join(f'{r_:#x}' for r_, _, _ in _xregs)} sealed before each reader that "
              f"asks for them{' (the seals xor ' + hex(_xlay['xor']) + ': the tests seal no reader takes)' if _xlay and _xlay['xor'] else ''} "
              f"({fills_mark}){'' if _xlay else '; the X table has no known layout: the x region only'}", flush=True)
t_ring = time.perf_counter()
ring_wait = None
if a.ring_gaps:
    from orrery import ring as _ring  # noqa: E402
    ring_wait = approx.ring_waits(full, default_timing())  # (ring.waits over the step, kept under ORRERY_CACHE_DIR)
_ph("ring_waits", t_ring)
_tm = default_timing()
dispatch = None
if a.preload_gaps == "on" or (a.preload_gaps == "auto" and _tm.get("dispatch_preload", 0)):
    dispatch = approx.dispatch_model(dict(_tm, dispatch_preload=1))
    print(f"preload gaps: {dispatch}", flush=True)
if load_fn is not None:  # (every load figure now, so that the routing summaries made here go to the cache dir)
    for e_ in entries:
        load_fn(e_)
    if _rfile and _rnew[0]:
        _tmp = _rfile.with_suffix(f".{__import__('os').getpid()}")
        _tmp.write_text(json.dumps(_rdisk))
        __import__("os").replace(_tmp, _rfile)
samp_prep = None
if w1 is not None and a.routing_fit in ("samples", "strat"):
    import struct as _struct  # noqa: E402

    from orrery import drisc as _drisc_mod  # noqa: E402
    _exp_ns = [e["n"] for e in full.seq if any("gu_compute" in k for rg in e["ranges"]
                                              for k in cap.program(rg["pid"]).kernel_names)]
    def _rt_ints(n_):  # (an enqueue's runtime args' ints, every range's: the W1 tag of an armed experts op among them)
        out_ = set()

        def walk_(o_):
            if isinstance(o_, int):
                out_.add(o_)
            elif isinstance(o_, (list, dict)):
                for v_ in (o_.values() if isinstance(o_, dict) else o_):
                    walk_(v_)
        for _dg, line_ in full.rta_lines(n_).values():
            walk_(json.loads(line_).get("kernels", {}))
        return out_
    _layer = _drisc_mod.w1_layers(_exp_ns, w1["tables"], {n_: _rt_ints(n_) for n_ in _exp_ns})
    if len(_layer) != len(_exp_ns):
        print(f"W1: {len(_exp_ns) - len(_layer)} of {len(_exp_ns)} experts ops not armed (no W1 tag in their runtime "
              f"args: no table entry, no seals; e.g. MTP's)", flush=True)
    _cidx = {c.id: i for i, c in enumerate(cap.spec.chips)}
    _wcols = [int(c.coord[-1]) if c.coord else i % 4 for i, c in enumerate(cap.spec.chips)]  # (as _boot_whole's)
    # (W1X, --w1x-seals: per experts op, the x_proj reader right after it whose tag is the op's window's tag to wait
    # off, and its seal records: the step leaves that reader's region sealed by the window before, so the op's window
    # waits until that reader has taken it, then copies during the attention)
    _x_next = {}  # (per experts op: the seal records of the readers after it, every W1X region's)
    _x_copy = {}  # (--w1x-hold: per experts op, whether its window's x part copies within the round: its copy address
    # set, and no reader to wait for or that reader inside the round's post context)
    if x_seals is not None:
        _xt = w1["tables"][0]
        _xlay_t = _drisc_mod.w1x_layout(_xt)
        _xrs = _xlay_t["regions"] if _xlay_t else []
        _pos = {e["n"]: i for i, e in enumerate(full.seq)}
        _exp_pos = sorted(_pos[n_] for n_ in _exp_ns)
        _xany = [_drisc_mod.w1x_waits_any(_xt, r_) for r_ in _xrs]
        for _n in [n_ for n_ in _exp_ns if n_ in _layer] if _xrs else ():  # (the armed ops: w1_layers)
            _j = _layer[_n]
            _end = next((q_ for q_ in _exp_pos if q_ > _pos[_n]), len(full.seq))
            for _ri, _rg in enumerate(_xrs):
                _wait = int(_xt[_rg["rw"] + 3 * _j])
                _base = int(_xt[_rg["rw"] + 3 * _j + 2])
                _off = None
                if _wait != 0 and _base != 0:
                    for _q in range(_pos[_n] + 1, _end):
                        _r = [r_ for r_ in x_seals.records(full.seq[_q]) if r_[3] == _rg["addr"]]
                        if _r:
                            # (the window waits for the first reader after the op: the one whose seal tag is its wait
                            # word, or with the seal-0 form (drisc.w1x_waits_any) whichever
                            # reader comes first, as it clears the seal)
                            if _xany[_ri] or _struct.unpack("<I", _r[0][4][:4])[0] >> 16 == _wait:
                                _x_next.setdefault(_n, []).extend(_r)
                                _off = _q - _pos[_n]
                            break
                if _ri == 0:
                    _x_copy[_n] = _base != 0 and (_wait == 0 or (_off is not None and _off <= (a.post_context or 0)))
        _no = sum(1 for n_ in _x_next if any(r_[3] != _xrs[0]["addr"] for r_ in _x_next[n_]))
        print(f"W1X x seals: {len(_x_next)} experts ops' windows wait for the reader after them (the sample rounds seal "
              f"its region at the round's start)" + (f"; {_no} of them for o_proj's region too" if _no else "")
              + ("; the windows wait for the seal's 0 (the reader after the op clears it)" if any(_xany) else ""),
              flush=True)

    _img_rec = json.loads(Path(a.drisc[2]).read_text())
    _table_at = sorted({int(w1["table"]), int(_img_rec["table"])})  # (w1_launch writes the table at both)
    _prep_next = [{}]  # (post_context) per group: the layer the last live round's window was set to copy (the round after)

    def _x_src(rnd):  # (W1X: the round's enqueue whose post-context enqueues, its reader among them, run on every chip:
        # approx.run_approx post_src, the first group's; so every chip's X windows and reader seal are that layer's)
        return next(iter(rnd.values())) if rnd else None

    _xh = {"rounds": 0, "late": 0, "driscs": 0, "waits": [], "timeouts": 0, "expect": {}, "prev": None,
           "pairs": []}  # (--w1x-hold's record; pairs: (the round's op, how long the round after it waited))
    _XH_CAP = 1_356_300  # (--w1x-hold: a DRISC waited for 1 ms at most)
    _xbank = []  # (--w1x-hold: each DRISC's x list length, by its bank: w1_launch starts bank b of rec["rt"] b-th)
    if a.w1x_hold and x_seals is not None and _xlay_t is not None:
        for _k in range(len(w1["rt"])):
            _bk = _xlay_t["banks"].index(int(w1["rt"][_k][1])) if int(w1["rt"][_k][1]) in _xlay_t["banks"] else None
            _xbank.append(0 if _bk is None else len(_drisc_mod.w1x_bank_list(_xt, _xlay_t, _xrs[0], _bk)))

    def _x_hold():  # (--w1x-hold: the round goes once every DRISC has sealed the x region's cores its window before
        # copies to (mailbox word 15 counts them; the o part, GLM53_W1X_O, runs on as the rounds allow: its reader and
        # the step's stretch it copies beside lie after the post context)
        mb_, t0_, late_ = int(w1["mailbox"]), mc.sys.now, 0
        for (i_, t_), want_ in _xh["expect"].items():
            _xh["driscs"] += 1
            if _struct.unpack("<I", mc.runs[i_].l1_read(t_, mb_ + 60, 4))[0] >= want_:
                continue
            late_ += 1
            if not mc.sys.wait(i_, t_, mb_ + 60, want_, until=t0_ + _XH_CAP)[1]:
                _xh["timeouts"] += 1
        _xh["rounds"] += 1
        _xh["late"] += late_
        _xh["waits"].append(mc.sys.now - t0_)
        if _xh["prev"] is not None:
            _xh["pairs"].append((_xh["prev"], mc.sys.now - t0_))
        if __import__("os").environ.get("ORRERY_W1X_HOLD_VERBOSE") == "1":
            print(f"  W1X hold: round {_xh['rounds']}: {late_} of {len(_xh['expect'])} DRISCs still copying, waited "
                  f"{(mc.sys.now - t0_) / 1356.3:.1f} us", flush=True)

    def _x_expect(rnd):  # (--w1x-hold: what each DRISC's word 15 reaches once this round's window's x part is done)
        n_ = _x_src(rnd)
        _xh["expect"], _xh["prev"] = {}, None
        if not _x_copy.get(n_):
            return
        _xh["prev"] = n_
        mb_ = int(w1["mailbox"])
        for i_, lst_ in enumerate(drisc_started or []):
            for k_, (t_, _) in enumerate(lst_):
                if k_ < len(_xbank) and _xbank[k_]:
                    c_ = _struct.unpack("<I", mc.runs[i_].l1_read(t_, mb_ + 60, 4))[0]
                    _xh["expect"][(i_, t_)] = c_ + _xbank[k_]

    def samp_prep(rnd, nxt=None):  # (each sampled column's op cores: the seals of its layer, as the step's window before
        # left them. post_context (nxt: the round after this one, {} after the last): each chip's DRISC table set so that
        # this round's window, which runs beside the enqueues after the op as in the step, copies its group's layer in
        # the next round as the step's window copies the next layer (every layer's entry that layer's: the DRISC's own
        # count of windows does not follow the rounds' layers), its late slots (GLM53_W1_LATE) then at the next round's
        # start; a group whose layer the window before was set to copy is not sealed here, the window's copy (or its cut)
        # as left. With strat_same every group one layer; without it each its own: the tables are per chip)
        if a.w1x_hold and x_seals is not None:
            _x_hold()
        tabs, cw, slot, block, at = w1["tables"], w1["c"], w1["slot"], w1["block"], w1["addr"]
        skip_seal = set()
        if nxt is not None:
            prev, _prep_next[0] = _prep_next[0], {}
            skip_seal = {g for g, n in rnd.items() if _layer.get(n) is not None and prev.get(g) == _layer.get(n)}
            src = nxt or rnd
            for i, lst in enumerate(drisc_started or []):
                g = coord[cap.spec.chips[i].id][1]
                L_n = _layer.get(src.get(g))
                if L_n is None:
                    continue
                t = tabs[_wcols[i] % len(tabs)]
                # (every layer's entry this layer's; the header and a W1X X table after the entries kept: drisc.py)
                words = _drisc_mod.w1_table_one_layer(t, L_n)
                if x_seals is not None and _layer.get(_x_src(rnd)) is not None:  # (W1X: every X window the round's op's)
                    words = _drisc_mod.w1x_table_one_window(words, _layer[_x_src(rnd)])
                raw = _struct.pack(f"<{len(words)}I", *[w & 0xFFFFFFFF for w in words])
                for tile, _ in lst:
                    for addr in _table_at:
                        mc.runs[i].l1_write(tile, addr, raw)
                _prep_next[0][g] = L_n
        for g, n in rnd.items():
            L = _layer.get(n)
            if L is None or g in skip_seal:
                continue
            for c in cap.spec.chips:
                if coord[c.id][1] != g:
                    continue
                t = tabs[int(g) % len(tabs)]
                stride = _drisc_mod.w1_table_stride(t)
                tag, experts = t[5 + stride * L], t[5 + stride * L + 3:5 + stride * L + 3 + cw]
                i = _cidx[c.id]
                for s_ in range(cw):
                    seal = _struct.pack("<I", (tag | (experts[s_] << 16)) & 0xFFFFFFFF) + bytes(60)
                    cores = [(x, y) for x in range(4, 12) for y in range(8)] + [(q % 4, q // 4) for q in range(32)]
                    for xy in cores:
                        tl = mc.workers[i].get(xy)
                        if tl is not None:
                            mc.runs[i].l1_write(tl, at + s_ * slot + block, seal)
        n = _x_src(rnd)  # (W1X: the reader after the op sealed as the window before left it)
        for g in rnd:
            for c in cap.spec.chips if n in _x_next else ():
                if coord[c.id][1] != g:
                    continue
                i = _cidx[c.id]
                for _, x_, y_, addr_, seal_ in _x_next[n]:
                    tl = mc.workers[i].get((x_, y_))
                    if tl is not None:
                        mc.runs[i].l1_write(tl, addr_, seal_)
        if a.w1x_hold and x_seals is not None:
            _x_expect(rnd)
local_load_fn = None
if a.local_loads:
    import importlib.util as _ilu  # noqa: E402
    _lf, _ln = a.local_loads.rsplit(":", 1)
    _sp = _ilu.spec_from_file_location("orrery_local_loads", _lf)
    _lm = _ilu.module_from_spec(_sp)
    _sp.loader.exec_module(_lm)
    local_load_fn = (lambda f_: (lambda e: f_(full, e)))(getattr(_lm, _ln))
if a.rounds == 0:  # (the census: every enqueue of the sampled kind its own sample)
    if load_fn is None or a.routing_fit not in ("samples", "strat"):
        raise SystemExit("approx_step: --rounds 0 (the census) goes with --routing and --routing-fit samples / strat")
    a.rounds = sum(1 for e in entries if load_fn(e) is not None)
    a.round_split = False  # (one round a layer: a round alone says nothing of the step)
    print(f"census: --rounds {a.rounds} (every enqueue of the sampled kind runs as its own sample; no round split)",
          flush=True)
run_kw = dict(level=a.level, ring_wait=ring_wait, dispatch=dispatch, samp_prep=samp_prep,
              coll_skew=tuple(float(x) for x in a.coll_skew.split(",")) if a.coll_skew else None, local_chips=local,
              local_mc=local_mc, load_fn=load_fn, samples=a.routing or 3, load_fit=a.routing_fit, sync=a.sync,
              load_groups=(lambda c: (coord[c][1], coord[c][0])) if a.routing and (a.routing_subset or
                                                                           a.routing_fit in ("samples", "strat") or
                                                                           a.routing_alternate) else None,
              alternate=a.routing_alternate, strat_member=a.strat_member, strat_seed=a.strat_seed,
              strat_pool=a.strat_pool, slope_value=a.routing_slope,
              rounds=a.rounds, gap=a.gap, runs_cache=a.runs_cache or ({} if a.skew_pass or a.round_split else None),
              local_samples=a.local_samples, spread_samples=a.spread_samples, local_spread=a.local_spread,
              local_pool=a.local_pool, local_load_fn=local_load_fn, local_spread_loads=a.local_spread_loads,
              extra=extra, skip_unsupported=True, skip_pids=skip,
              use_rounds={int(x) for x in a.use_rounds.split(",")} if a.use_rounds else None,
              local_context=a.local_context, local_context_depth=a.local_context_depth, coll_by_prev=a.coll_by_prev,
              load_feats_fn=load_feats_fn, feats_split=a.routing_feats == "split",
              local_context_kinds=tuple((x.split(":")[0],) + tuple(int(v) for v in x.split(":")[1:])
                                        for x in a.local_context_kinds.split(",") if x),
              sample_context=a.sample_context, strat_same=a.strat_same, coll_context=a.coll_context,
              strat_order=a.strat_order, spread_at=a.spread_at,
              local_load_resid=a.local_load_resid, post_context=a.post_context, post_pool=a.post_pool,
              load_split=a.load_split, feats_within=a.feats_within, **({"fills_mark": fills_mark} if fills_mark else {}))


def prelude_of(c_):
    """--prelude as enqueue numbers of capture c_ (its full seq): auto, its enqueues before its first fabric one."""
    if not a.snap_changed or not a.prelude:
        return ()
    if a.prelude == "auto":
        out_ = []
        for e_ in c_.seq:
            if approx.is_fabric(c_, e_):
                break
            out_.append(e_["n"])
        return tuple(out_)
    return tuple(c_.seq[int(i)]["n"] for i in a.prelude.split(",") if i != "")


run_kw["local_stall"] = a.local_stall
_waits = approx.load_local_waits()
if approx.WAIT_KINDS:
    print(f"kinds timed by context runs (they wait for a program they do not run with; learned: local_waits.json, "
          f"ORRERY_APPROX_WAITS): {len(approx.WAIT_KINDS)}, depths {sorted(set(approx.WAIT_KINDS.values()))}", flush=True)
_seq_used = cap.seq[:a.count] if a.count else cap.seq
_pids_used = {rg["pid"] for e_ in _seq_used for rg in e_.get("ranges", [])}
if (a.snap_changed is None and not a.no_snap_changed and _pids_used
        and all(full.program(p_).d.get("target") == "mock" for p_ in _pids_used)):
    a.snap_changed = "all"  # (a mock: orrery_step's default; orrery_screen gives a mock base both flags)
    a.snap_catchup = a.snap_catchup or not a.no_snap_catchup
    print("approx_step: a no-device (mock) capture: --snap-changed" + (" --snap-catchup" if a.snap_catchup else "")
          + " (as orrery_step / orrery_screen; --no-snap-changed: every record at every enqueue)", flush=True)
if a.snap_catchup and not a.snap_changed:
    raise SystemExit("approx_step: --snap-catchup goes with --snap-changed")
if a.snap_changed:
    run_kw["snap_changed"] = a.snap_changed
    run_kw["prelude"] = prelude_of(full)
    if a.snap_catchup:
        run_kw["snap_catchup"] = True
    print(f"snapshots: written again only when changed (--snap-changed), the prelude {list(run_kw['prelude'])} on each "
          f"system first", flush=True)
if a.base_runs:  # (a design against a base design's runs: approx.run_approx base)
    import pickle  # noqa: E402
    if not (a.base_case and local and a.local_apart):
        raise SystemExit("--base-runs needs --base-case, --local and --local-apart")
    _tb = time.perf_counter()
    bcap = Capture.load(a.base_case)
    plan = approx.base_plan(bcap, full, a.level, strict=not a.base_loose)
    with open(a.base_runs, "rb") as f_:
        bcache = pickle.load(f_)
    bextra = None
    if a.fill_logits:
        bextra = _fill.logits(bcap)
    if a.fill_state:
        bextra = _fill.state(bcap, inner=bextra)
    if a.fill_picks:
        bextra = _fill.picks(bcap, inner=bextra, seed=a.picks_seed)
    if a.fill_l1:
        bextra = _fill.l1(bcap, inner=bextra)
    if x_seals is not None:
        bextra = _fill.x_seals(bcap, _xreg, _xtags, inner=bextra)
    run_kw["base"] = dict(plan, cache=bcache, window=tuple(int(x) for x in a.base_window.split(",")),
                          local_mc=_Lazy(bcap.subset(local), lambda: _boot_local(bcap), "base's local"), extra=bextra,
                          until_after=400_000_000, sys_partial=a.base_sys == "partial", prelude=prelude_of(bcap))
    run_kw["until_after"] = 400_000_000
    print(f"base: {plan['stats']} ({time.perf_counter() - _tb:.1f} s)", flush=True)
stored_offs = None  # (--skew-offsets base / fixed: the kept offsets of the base, under this capture's numbers)
if a.skew_pass and a.skew_offsets in ("base", "fixed"):
    import pickle  # noqa: E402
    if a.skew_offsets_from:
        with open(a.skew_offsets_from, "rb") as f_:
            stored_offs = pickle.load(f_).get("skew_offsets", [])
        if a.base_runs:
            stored_offs = [approx.translate_offsets(o_, run_kw["base"]) for o_ in stored_offs]
    elif a.base_runs:
        stored_offs = [approx.translate_offsets(o_, run_kw["base"]) for o_ in bcache.get("skew_offsets", [])]
    elif (a.cache_system or a.cache_only) and a.runs_cache:
        with open(a.runs_cache, "rb") as f_:
            stored_offs = pickle.load(f_).get("skew_offsets", [])
    if not stored_offs:
        stored_offs = None
stored_final = None  # (the base's own offsets of its last composition: fixed's reference)
if stored_offs is not None:
    import pickle  # noqa: E402
    _src = a.skew_offsets_from or a.base_runs or a.runs_cache
    with open(_src, "rb") as f_:
        stored_final = pickle.load(f_).get("skew_offsets_final")
    if stored_final and a.base_runs:
        stored_final = approx.translate_offsets(stored_final, run_kw["base"])
fixed = a.skew_pass and a.skew_offsets == "fixed" and stored_offs is not None
_until = (lambda: None) if a.base_runs else (lambda: mc.sys.now + 400_000_000)
relived = []


def _nosys(c_):
    return {k_: v_ for k_, v_ in c_.items()
            if not (isinstance(k_, tuple) and k_[0] == "sys") and k_ not in ("msgs", "msgs_for")}


def run_pass(offs_, prev="skip"):
    """run_approx at the offsets offs_; when its sample runs have to be simulated on chips that ran nothing in this
    system (approx.NeedLive: the runs before them came from a cache), the whole system's runs again, live, from a cache
    without them: the pass before (prev: its offsets, None for none, "skip" for no pass before) and then this one, as a
    fresh run of the passes would have run them (the same values: the engine is deterministic)."""
    global run_kw
    try:
        return approx.run_approx(mc, entries, until=_until(), samp_offsets=offs_, **run_kw)
    except approx.NeedLive as ex_:
        import os as _o  # noqa: E402
        import pickle  # noqa: E402
        rc = run_kw["runs_cache"]
        D = rc if isinstance(rc, dict) else (pickle.load(open(rc, "rb")) if rc and _o.path.exists(rc) else {})
        Dn = _nosys(D)
        kw2 = dict(run_kw, runs_cache=Dn)
        if "base" in kw2:
            kw2["base"] = dict(kw2["base"], cache=_nosys(kw2["base"]["cache"]))
        print(f"relive: {ex_}; the whole system's runs again from a cache without them", flush=True)
        t_ = time.perf_counter()
        if prev != "skip":  # (the pass before: with --skew-pass0-rounds the first one's rounds)
            approx.run_approx(mc, entries, until=_until(), samp_offsets=prev,
                              **(dict(kw2, rounds=p0r) if prev is None and p0r else kw2))
        r_ = approx.run_approx(mc, entries, until=_until(), samp_offsets=offs_, **kw2)
        relived.append(time.perf_counter() - t_)
        if isinstance(rc, dict):
            rc.clear()
            rc.update(Dn)
        elif rc:
            tmp_ = f"{rc}.{_o.getpid()}"
            with open(tmp_, "wb") as f__:
                pickle.dump(Dn, f__)
            _o.replace(tmp_, rc)
        run_kw = kw2 if "base" not in run_kw else dict(run_kw, base=kw2["base"])
        return r_


p0r = approx.skew_first_rounds(a.skew_pass, fixed, a.skew_pass0_rounds, a.rounds)
exp_ns = [e["n"] for e in entries if load_fn is not None and load_fn(e)] if p0r else []
res = _call("first", lambda: run_pass(stored_offs[-1]) if fixed else
            approx.run_approx(mc, entries, until=_until(), **(dict(run_kw, rounds=p0r) if p0r else run_kw)))
if a.exact == "-":
    exact = None
else:
    d = json.loads(Path(a.exact).read_text())
    exact = d.get("programs") or {str(k): v for k, v in d["progs"].items()}  # (or orrery_step --out's progs)
passes = []
offs = None
kept_offs = []  # (the offsets of each pass, kept in --runs-cache as "skew_offsets")


def own_offsets(res_, every=False):  # (each sample's column chips: their go less the column's first go, in the
    # composition res_; every: every experts-op enqueue's, on each mesh column, the spreads still the samples')
    o_, sp_ = {}, []
    if every:
        cols = sorted({str(coord[c.id][1]) for c in cap.spec.chips})
        for n_ in exp_ns:
            for g_ in cols:
                gos = {c.id: go for c in cap.spec.chips if str(coord[c.id][1]) == g_
                       for m_, go, _e in res_.get(c.id, []) if m_ == n_}
                if gos:
                    g0 = min(gos.values())
                    o_.update({(n_, c_): go - g0 for c_, go in gos.items()})
        return o_, own_offsets(res_)[1]
    for v in res_["_approx"].get("samples", {}).values():
        for n_, g_, _ in v:
            gos = {c.id: go for c in cap.spec.chips if str(coord[c.id][1]) == g_
                   for m_, go, _e in res_.get(c.id, []) if m_ == n_}
            if gos:
                g0 = min(gos.values())
                o_.update({(n_, c_): go - g0 for c_, go in gos.items()})
                sp_.append(max(gos.values()) - g0)
    return o_, sp_


def offs_diff(own_, used_):
    dif = [abs(own_.get(k_, 0) - o_) for k_, o_ in used_.items()]
    return {"offsets": len(used_), "own_mean_abs_diff": sum(dif) / max(1, len(dif)), "own_max_abs_diff": max(dif, default=0)}


if fixed:  # (one pass at the base's last offsets: the composition's own offsets reported against the base's own
    # offsets of its last composition, "skew_offsets_final")
    offs = stored_offs[-1]
    own_, spreads = own_offsets(res)
    took = dict(offs_diff(own_, stored_final if stored_final else offs), **{"from": "base (fixed)"})
    kept_offs = list(stored_offs)
    passes.append({"pass": "fixed", "offsets": len(offs), "offsets_from": took, "engine_s": res["_approx"]["engine_s"],
                   "spread_mean": sum(spreads) / max(1, len(spreads))})
    print(f"skew offsets fixed at the base's ({len(offs)}); this composition's own differ by mean "
          f"{took['own_mean_abs_diff']:.1f}, largest {took['own_max_abs_diff']} cycles", flush=True)
for p_ in range(0 if fixed else a.skew_pass):  # (the samples again, each column's chips at the composition's go offsets)
    st_ = approx.compare(cap, exact, {str(k): v for k, v in res.items() if not str(k).startswith("_")})["step"]
    offs, spreads = own_offsets(res, every=bool(p0r) and p_ == 0)
    took = None
    sys_base = res["_approx"].get("base", {}).get("sys_same_as_base", False) if a.base_runs else True
    if stored_offs is not None and len(stored_offs) > p_ and sys_base:
        own_, offs = offs, stored_offs[p_]
        took = dict(offs_diff(own_, offs), **{"from": "base"})
        print(f"pass {p_}: the base's offsets ({len(offs)}); this composition's own differ by mean "
              f"{took['own_mean_abs_diff']:.1f}, largest {took['own_max_abs_diff']} cycles", flush=True)
    kept_offs.append(offs)
    passes.append({"pass": p_, "step": st_, "offsets": len(offs), "offsets_from": took,
                   "spread_mean": sum(spreads) / max(1, len(spreads)), "engine_s": res["_approx"]["engine_s"],
                   "sample_tails": res["_approx"].get("sample_tails"),
                   "offsets_by_sample": {f"{n_}:{c_}": o_ for (n_, c_), o_ in offs.items()}})
    print(f"pass {p_}: step approx {st_.get('approx_ms', 0):.3f} ms, error median {st_.get('err_med_pct', 0):+.2f} %; "
          f"the samples' column spreads mean {passes[-1]['spread_mean']:.0f} cycles ({len(spreads)} samples)", flush=True)
    res = _call(f"pass {p_ + 1}", lambda: run_pass(offs, prev=kept_offs[-2] if len(kept_offs) > 1 else None))
if kept_offs and a.runs_cache and Path(a.runs_cache).exists():  # (the offsets with the runs: a later design's
    # --skew-offsets base / fixed reads them; no file: nothing simulated, every run the base's)
    import os as _os  # noqa: E402
    import pickle  # noqa: E402
    with open(a.runs_cache, "rb") as f_:
        _c = pickle.load(f_)
    _final = own_offsets(res)[0]
    if _c.get("skew_offsets") != kept_offs or _c.get("skew_offsets_final") != _final:
        _c["skew_offsets"] = kept_offs
        _c["skew_offsets_final"] = _final
        _tmp = f"{a.runs_cache}.{_os.getpid()}"
        with open(_tmp, "wb") as f_:
            pickle.dump(_c, f_)
        _os.replace(_tmp, a.runs_cache)
split = []
if a.round_split and a.routing_fit in ("samples", "strat") and a.rounds > 1:
    for j in range(a.rounds):  # (every run from the cache: each round's samples alone in the composition)
        rj = _call(f"round {j}", lambda: approx.run_approx(mc, entries, until=None if a.base_runs else mc.sys.now + 400_000_000,
                                                           samp_offsets=offs, **dict(run_kw, use_rounds={j})))
        sj = approx.compare(cap, exact, {str(k): v for k, v in rj.items() if not str(k).startswith("_")})["step"]
        split.append({"round": j, "approx_ms": sj.get("approx_ms", 0), "err_med_pct": sj.get("err_med_pct", 0),
                      "cache_runs": rj["_approx"]["cache_runs"]})
if x_seals is not None:
    print(f"W1X x seals: {x_seals.used[0]} written (cores x enqueues x chips, this run's live runs)", flush=True)
if a.w1x_hold and samp_prep is not None and _xh["rounds"]:
    _wu = [w_ / 1356.3 for w_ in _xh["waits"]]
    print(f"W1X hold: {_xh['rounds']} rounds; a DRISC still in its window part at a round's start {_xh['late']} of "
          f"{_xh['driscs']} times; waited mean {sum(_wu) / len(_wu):.1f} / max {max(_wu):.1f} us; timeouts "
          f"{_xh['timeouts']}", flush=True)
    # (the step's own stretch from the post context's end to the next experts op's go, in the composed step: a wait
    # longer than it is a copy the step would cut at that op's start, which the hold lets finish instead)
    _over, _strs = 0, []
    for _n, _w in _xh["pairs"]:
        _p = _pos[_n]
        _nx = next((q_ for q_ in _exp_pos if q_ > _p), None)
        _lp = _p + int(a.post_context or 0)
        if not _w or _nx is None or _lp >= _nx:
            continue
        _ln, _nn = full.seq[_lp]["n"], full.seq[_nx]["n"]
        _ss = []
        for _c, _rows in res.items():
            if str(_c).startswith("_"):
                continue
            _at = {r_[0]: r_ for r_ in _rows}
            if _ln in _at and _nn in _at:
                _ss.append(_at[_nn][1] - _at[_ln][2])
        if _ss:
            _st = sum(_ss) / len(_ss)
            _strs.append((_w, _st))
            _over += _w > _st
    if _strs:
        print(f"W1X hold: {len(_strs)} rounds waited, longest {max(w_ for w_, _ in _strs) / 1356.3:.1f} us; the step's "
              f"stretch after the post context there {min(s_ for _, s_ in _strs) / 1356.3:.1f}.."
              f"{max(s_ for _, s_ in _strs) / 1356.3:.1f} us; waits longer than it (a copy the step would cut at the next "
              f"op's start, let finish here) {_over}", flush=True)
if drisc_started:  # (the DRISCs' mailbox, as orrery_step prints it: windows, skipped, cut; the op cores' landing counts)
    import struct as _struct  # noqa: E402
    _mb = w1["mailbox"]
    _w = [_struct.unpack("<528I", mc.runs[i].l1_read(t, _mb, 528 * 4)) for i, lst in enumerate(drisc_started)
          for t, _ in lst]
    _at = w1["addr"] + w1["c"] * w1["slot"] + 2048
    _cnt = [0, 0, 0, 0]
    for i, c in enumerate(cap.spec.chips):
        for (lx, ly), t in mc.workers[i].items():
            if ly < 8 and lx < 12:
                hit, again = _struct.unpack("<2I", mc.runs[i].l1_read(t, _at, 8))
                k = 0 if lx >= 4 else 2
                _cnt[k] += hit
                _cnt[k + 1] += again
    print(f"DRISC: windows {min(b[1] for b in _w)}..{max(b[1] for b in _w)}, skipped {max(b[8] for b in _w)}, cut "
          f"{max(b[13] for b in _w)}"
          + (f", x regions sealed {sum(b[15] for b in _w)} (all chips; W1X, mailbox word 15)" if any(b[15] for b in _w) else "")
          + f"; every chip's gate | up blocks from the landing {_cnt[0]}, read again {_cnt[1]}; "
          f"down halves from the landing {_cnt[2]}, read again {_cnt[3]}", flush=True)
wall = time.perf_counter() - t1
cmp = approx.compare(cap, exact, {str(k): v for k, v in res.items() if not str(k).startswith("_")})
ax = res["_approx"]
if passes:
    ax["skew_passes"] = passes
    _fs = own_offsets(res)[1]  # (the last composition's column spreads: orrery_screen's linear skew estimate)
    ax["skew_final_spread"] = sum(_fs) / max(1, len(_fs))
if split:
    import statistics as _st  # noqa: E402
    v_ = [x["approx_ms"] for x in split]
    ax["round_split"] = split
    print(f"round split: {' '.join(f'{x:.3f}' for x in v_)} ms; mean {_st.mean(v_):.3f}, sd {_st.stdev(v_) / _st.mean(v_) * 100:.3f} %, "
          f"standard error {_st.stdev(v_) / len(v_) ** 0.5 / _st.mean(v_) * 100:.3f} % (runs simulated again: "
          f"{sum(x['cache_runs'] for x in split)})")
print(f"approx ({a.level}, local {a.local}): {len(entries)} enqueues, {ax['kinds']} kinds ({ax['local']} local), {ax['run']} run; {wall:.1f} s (engine "
      f"{ax['engine_s']:.1f}); load {t1 - t0:.1f} s; maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024) / 1e9:.2f} GB")
print(f"engine: the whole system {ax['engine_system_s']:.1f} s (of it the part-of-the-chips runs "
      f"{ax.get('engine_subset_s', 0):.1f} s), the local system {ax['engine_local_s']:.1f} s ({ax['run']} enqueues run, "
      f"{ax['local']} of them local)")
if ax.get("local_context"):
    print("local context:", ax["local_context"])
if ax.get("coll_context"):
    print("collective context:", ax["coll_context"])
_wall_all = time.perf_counter() - t0
_calls_s = sum(c_["wall_s"] for c_ in calls)
_runs_s = sum(c_["runs_wall_s"] for c_ in calls)
print(f"phases: all {_wall_all:.1f} s = load {t1 - t0 - _pre_t1:.1f} + " + " + ".join(f"{k_} {v_:.1f}" for k_, v_ in phases.items()) +
      f" + run_approx calls {_calls_s:.1f} (of them the runs simulated {_runs_s:.1f}, their engine "
      f"{sum(c_['runs_engine_s'] for c_ in calls):.1f}; {sum(c_['runs'] for c_ in calls)} runs) + other "
      f"{_wall_all - (t1 - t0 - _pre_t1) - sum(v_ for k_, v_ in phases.items() if 'in a call' not in k_) - _calls_s:.1f}; calls: " +
      ", ".join(f"{c_['call']} {c_['wall_s']:.1f} s ({c_['runs']} runs {c_['runs_wall_s']:.1f} s)" for c_ in calls), flush=True)
if ax.get("base"):
    print("base:", ax["base"], f"(base window runs simulated: {run_kw['base'].get('new_runs', 0)})")
if ax.get("sync_groups"):
    print("sync groups (chips' groups per collective kind, by its first enqueue):", ax["sync_groups"])
if ax.get("replay"):
    print("replay:", ax["replay"])
if ax.get("subset"):
    print("the experts op run on chips (by its run enqueue):", ax["subset"])
if ax.get("slopes"):
    print("slopes (cycles per load unit, by the kind's first enqueue):", {k: round(v, 1) for k, v in ax["slopes"].items()})
if ax.get("local_load_fits"):
    print("local load fits (time = a + b . x, by the kind's first enqueue):", ax["local_load_fits"])
_cu_n = sum((getattr(m_, "__dict__", {}).get("_snapc") or {}).get("catchup_records", 0)
            for m_ in (mc, local_mc) if m_ is not None)
if a.snap_catchup:
    print(f"snapshot catch-up (--snap-catchup): {_cu_n} DRAM records of earlier enqueues written before the runs that "
          f"start after them", flush=True)
if ax.get("unsupported"):  # (programs the capture cannot run: left out of every chip, as orrery_step --skip-unsupported)
    print(f"WARNING: {ax['unsupported']['programs']} programs the capture cannot run (unsupported, e.g. dataflow "
          f"buffers without the rta records' cfg) left out, {ax['unsupported']['enqueue_chips_not_run']} enqueue-chips, as "
          f"orrery_step --skip-unsupported leaves them out: the step lacks their time; compare only with an exact run on "
          f"this same copy (a copy with the dispatcher's config words runs them)", flush=True)
if ax.get("left_out"):
    lo = ax["left_out"]
    print(f"WARNING: {sum(lo.values())} programs left out of the composition on {len(lo)} chips (e.g. chip "
          f"{min(lo)}: {lo[min(lo)]}): a fabric kind taken as local (approx.FABRIC_KERNELS, ORRERY_APPROX_FABRIC)?",
          flush=True)
st = cmp["step"]
print(f"step: exact {st.get('exact_ms', 0):.3f} ms, approx {st.get('approx_ms', 0):.3f} ms; error median "
      f"{st.get('err_med_pct', 0):+.2f} %, largest {st.get('err_max_pct', 0):+.2f} % ({st['chips']} chips)")
print(f"{'op':60s} {'n':>5s} {'exact us':>9s} {'approx us':>9s} {'err med':>8s} {'err max':>8s} {'sum ex ms':>9s} {'sum ap ms':>9s}")
for r in cmp["ops"][:30]:
    print(f"{r['op']:60s} {r['n']:5d} {r['exact_us']:9.2f} {r['approx_us']:9.2f} {r['err_med_pct']:+7.2f}% "
          f"{r['err_max_pct']:+7.2f}% {r['sum_exact_ms']:9.3f} {r['sum_approx_ms']:9.3f}")
if a.drisc_log and drisc_started and (not isinstance(mc, _Lazy) or mc.booted):
    from orrery import drisc as _drisc_l  # noqa: E402
    _nl = _drisc_l.log_dump(mc._m if isinstance(mc, _Lazy) else mc, drisc_started, a.drisc_log, meta={
        "source": "approx_step", "capture": str(a.case),
        "rounds": mc.__dict__.get("_approx_rounds", []), "chips": [c.id for c in cap.spec.chips]})
    print(f"DRISC log: {_nl} records -> {a.drisc_log}", flush=True)
if a.json:
    a.json.write_text(json.dumps({"approx": ax, "step": st, "ops": cmp["ops"], "wall_s": wall,
                                  "phases": dict(phases, calls=calls),
                                  "progs": {str(k): v for k, v in res.items() if not str(k).startswith("_")}}))
