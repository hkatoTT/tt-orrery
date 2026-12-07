# The accuracy benchmark

The calibration benches (`calib/`) set the engine's timing parameters, so they cannot tell how well the engine
*predicts*. The accuracy benchmark does: a manifest of **held-out** cases, each a time measured on the device (an op,
a whole step, or the difference a design change made) with the device's own spread, and the engine runs ("arms") that
reproduce it from captures. No timing parameter is fitted to a held-out case. `tools/orrery_bench.py` runs the arms
under a *label* (an engine build, a timing set and a mode), scores them, and compares labels.

```mermaid
flowchart LR
    man["bench/manifest.json<br/>cases: captures + device answer + spread"] --> run["orrery_bench.py run --label L"]
    run --> outs["runs/L/<br/>each arm's orrery_step.py --out JSON"]
    outs --> score["orrery_bench.py score --label L"]
    score --> board["board: per family and group<br/>abs error, delta hits and direction"]
    board --> side["side / trend: labels compared<br/>on the same cases"]
```

## Scoring

- **abs** cases (one arm): error e = ln(orrery / device); a family reports the mean |e| and the mean e (the bias).
- **delta** cases (two arms, the delta is b − a): with the device's delta Δd, its spread s (one sigma: the standard
  error of paired repeats, or half the range of re-runs) and the engine's delta Δk, the band is
  w = max(2 s, 0.2 |Δd|, floor), and the case is a **hit** when |Δk − Δd| ≤ w. Cases with |Δd| > 2 s (the device saw
  the change) and the others (the change is within the device's spread) are always counted apart; for the first kind
  the direction (the sign of Δk against Δd) is reported too.
- **spread** cases (one arm): the device's per-call spread of an op against the engine's (the engine has no per-call
  jitter yet, so this family shows that limit).
- Every number is reported per family and per group (decode ops, decode steps, prefill ops, collectives, DRAM and NoC
  patterns, ...), and the headline numbers use only `"tag": "heldout"` cases.

## The manifest

`bench/manifest.json` (or `--manifest FILE`) is `{"version": N, "cases": [case, ...]}`; captures are named relative to
`--root` (default: the repository; `ORRERY_BENCH_ROOT`). A case:

```text
{
  "id": "A.ccl.fab_ar.f1",              unique; its second word names the group (here: collectives)
  "type": "abs",                         abs / delta / spread
  "family": "fabric_hops",               a set of like cases (a row of the board)
  "tag": "heldout",                      heldout / fit / decision
  "subset": ["quick", "full"],
  "unit": "us",
  "device": {"value": <device time>, "spread": <one sigma>},        for a delta: {"delta": ..., "spread": ...}
  "arms": {"a": {"cap": "examples/captures/fab_ar",
                 "args": ["--threads", "4", "--keep-payload"],       tools/orrery_step.py's arguments (but --out)
                 "metric": {"kind": "prog", "nth": 3, "chips": [0, 1, 2, 3], "agg": "median"}}},
  "source": "where the device answer comes from"
}
```

Metrics read the arm's `tools/orrery_step.py --out` JSON: `span` (first go to last DONE over chosen enqueues and
chips), `prog` / `progs` (one or several enqueues' go-to-DONE), `op` (an op name's calls, summed or averaged),
`ringmin` (each mesh row's shortest chip, the median over rows), `sum` and `const`. `python3 tools/orrery_bench.py
check CASE.json` validates a new case. The full field list is in the docstring of `tools/orrery_bench.py`.

## Commands

```bash
python3 tools/orrery_bench.py list  --manifest bench/manifest.json
python3 tools/orrery_bench.py run   --label base --jobs 2                       # every arm, the default timing set
python3 tools/orrery_bench.py run   --label mine --timing my-timing.json       # the same cases under another set
python3 tools/orrery_bench.py score --label base [--history]                   # the board
python3 tools/orrery_bench.py side  --labels base,mine                         # two timing sets on the same cases
python3 tools/orrery_bench.py run   --label base_apx --mode approx             # cases with an "approx" field
```

## The latest results

The cases and captures the timing sets were judged with are internal and do not ship (their captures take many GB).
On the latest full table (exact mode, 297 cases), the default timing set scored: absolute cases (147) mean
|ln(orrery / device)| 0.055; deltas larger than the device's spread: 61 of 131 hits, direction right in 114; deltas
within the spread: 12 of 17 hits. See the main README for the context of these numbers.
