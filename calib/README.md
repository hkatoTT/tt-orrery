# Calibration

Every timing parameter of the engine (about 190, in `engine/data/bh/timing_*.json`) comes from device
microbenchmarks: small programs that each isolate one mechanism of the Blackhole chip or of the Galaxy, run on a device
and captured with the same binaries. This directory holds the benches and their data; the Python side is
`orrery/calib/` (the registry of benches and the fit) and the comparator tools `tools/orrery_*.py`.

```mermaid
flowchart LR
    mb["calib/device: the benches<br/>(pytest tests + kernels)"] -->|"run_bench.sh on a device:<br/>watcher arm, timed arm"| ans["device answers (JSON / CSV)"]
    mb -->|"the timed arm's binaries,<br/>program dump"| caps["bench captures"]
    ans --> data["calib/data/&lt;machine&gt;.json<br/>(make_data.py)"]
    caps --> data
    data --> eval["tools/orrery_calib.py eval<br/>each bench's comparator under a timing set"]
    eval --> fit["tools/orrery_calib.py fit<br/>groups of parameters, in order"]
    fit --> ts["a timing set (JSON)"]
```

## Layout

| path | what |
|---|---|
| `device/` | the benches to run on a device: tests, kernels, `benches.json`, `install.py`, `run_bench.sh`, `make_data.py` ([device/README.md](device/README.md)) |
| `data/bh-galaxy.json` | the machine data file of the Blackhole Galaxy the default set was fitted on: for every bench, its runs (a capture and the device's answer each) under `$ORRERY_CALIB_CAPTURES` |
| `data/bh-galaxy-clock.json`, `data/bh-galaxy-clock-phys.json` | each worker core's clock offset on that Galaxy (from the clock skew bench), used to put per-core device records on one clock |
| `results/bh-galaxy.csv.gz` | every case of every bench: the device's value and the default timing set's value |

The captures and device answers behind `data/bh-galaxy.json` take several GB and do not ship; the file shows the
format and names every run.

## Using the suite

```bash
PYTHONPATH=. python3 tools/orrery_calib.py list [--md]           # the benches: what each measures, the parameters it sets
PYTHONPATH=. python3 tools/orrery_calib.py check --data calib/data/<machine>.json   # which captures / answers are there
PYTHONPATH=. python3 tools/orrery_calib.py eval --data calib/data/<machine>.json [--timing default|FILE.json] \
    [--benches a,b] [--rows]                                       # each bench's mean |ln(orrery / device)|
PYTHONPATH=. python3 tools/orrery_calib.py fit --data calib/data/<machine>.json --start --out timing.json
ORRERY_TIMING=$PWD/timing.json PYTHONPATH=. python3 tools/orrery_step.py <capture>   # use the fitted set
```

- A bench's **comparator** runs its capture on the engine under the timing set and prints the engine's value next to
  the device's for every case; the suite parses that print into rows (case, engine, device). A bench's error is the
  mean |ln(engine / device)| over its rows.
- **core** benches set the values a new machine fits first (RISC-V costs, branches, instruction cache, Tensix
  costs, NoC latency and multicast, DRAM channels, dispatch); **after core** benches set the values that depend on
  them; **check** benches confirm values set elsewhere.
- `fit --start` begins every group of parameters from its start values (as for a new machine); without it, from the
  base set's values. Each group is fitted to its own benches with the values of the groups before it kept.

### A new machine

1. Run the core benches on the device (`device/README.md`: about 89 device minutes in 11 jobs of up to 10 minutes),
   with the program dump patch applied to the tt-metal tree so each timed arm also writes its capture.
2. `python3 calib/device/make_data.py <outputs> <machine>` writes `calib/data/<machine>.json`.
3. `tools/orrery_calib.py fit --data calib/data/<machine>.json --start --out <machine>-timing.json`, then the other
   benches with `eval` to see what the core values leave.

## Results of the default timing set on the Blackhole Galaxy

66 benches, 6,611 cases. Over all cases: median |ln(orrery / device)| 0.030, 76 % of cases within 10 %, 87 % within 25 %.
These benches set the parameters, so they measure the fit, not prediction; the held-out accuracy benchmark is in
[../bench/README.md](../bench/README.md).

| bench | cases | mean \|ln(orrery / device)\| |
|---|---|---|
| cpidiv | 128 | 0.010 |
| cpidiv-stores | 150 | 0.025 |
| rvlsq | 152 | 0.148 |
| rvloop | 202 | 0.031 |
| brbench | 190 | 0.012 |
| icache | 392 | 0.012 |
| lsu | 24 | 0.020 |
| tensix | 29 | 0.055 |
| tensixseq | 12 | 0.008 |
| tensixpipe | 16 | 0.061 |
| guh | 19 | 0.078 |
| tensixdest | 10 | 0.050 |
| tensixfmt | 28 | 0.133 |
| tdest | 4 | 0.586 |
| ttpush | 54 | 0.009 |
| noclat | 88 | 0.043 |
| nocstream | 144 | 0.054 |
| nocself | 40 | 0.007 |
| nochold | 110 | 0.006 |
| nochold2 | 64 | 0.012 |
| nocmc | 90 | 0.022 |
| nocmc5 | 86 | 0.027 |
| nocmcx | 27 | 0.202 |
| nochops | 78 | 0.019 |
| mcwrap | 21 | 0.175 |
| xchg | 9 | 0.051 |
| intake | 37 | 0.040 |
| dramrows | 54 | 0.021 |
| ring | 9 | 0.058 |
| chan | 95 | 0.069 |
| dramrw | 66 | 0.203 |
| gsplit | 162 | 0.065 |
| drisc | 81 | 0.096 |
| dramstride3 | 112 | 0.098 |
| dramstride4 | 36 | 0.121 |
| dramwall | 226 | 0.084 |
| dramrows2 | 94 | 0.065 |
| dramws | 80 | 0.473 |
| drammany | 112 | 0.215 |
| dramsize | 104 | 0.027 |
| dramaddr | 164 | 0.063 |
| dramloc | 655 | 0.076 |
| dmform | 78 | 0.027 |
| dramchain | 101 | 0.220 |
| launchfloor | 18 | 0.477 |
| l1sr | 60 | 0.137 |
| l1df | 20 | 0.056 |
| nreq | 77 | 0.078 |
| nreq2 | 120 | 0.222 |
| nvc | 108 | 0.309 |
| nport | 50 | 0.312 |
| nload | 56 | 0.311 |
| nthru | 36 | 0.330 |
| rwov | 154 | 0.056 |
| rawr | 140 | 0.031 |
| rthru | 109 | 0.067 |
| rback | 108 | 0.196 |
| rbk2 | 250 | 0.198 |
| rpk | 263 | 0.317 |
| mwr | 196 | 0.274 |
| mwr2 | 164 | 0.249 |
| dprobe | 107 | 0.104 |
| icl1 | 12 | 0.039 |
| mread | 91 | 0.057 |
| fabar | 20 | 0.076 |
| ops | 19 | 0.017 |
