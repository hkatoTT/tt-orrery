# tt-orrery

tt-orrery is an independent project: it is not an official Tenstorrent product and is not supported by Tenstorrent.

**tt-orrery** is a timing-only simulator of Tenstorrent Blackhole chips and of a Blackhole Galaxy (32 chips). It runs
the real device programs of a tt-metal workload, the RISC-V firmware and kernels, the Tensix instruction streams, the
data movement on both NoCs, the DRAM traffic, the dispatcher and the Ethernet fabric between chips, and reports
*when* every program, core and transfer would start and finish. It does not compute tensor values.

Its main use is optimizing efficiently when the hardware is hard to keep at hand. Blackhole Galaxies, and
superclusters of several Galaxies, are scarce and shared: with tt-orrery most of the work (exploring placements and
redesigns, ranking optimizations, understanding where the time goes) happens offline, and device time is spent in
short windows on calibration and final checks.

![One working day of optimization: device only, and with tt-orrery (illustrative counts)](docs/figures/optimization_loop.svg)

**At a glance (provisional).** Measured on an Apple M4 Pro laptop and a Linux server; the numbers will move as the
engine and the timing set change. Definitions and more numbers: [Accuracy and speed, as
measured](#accuracy-and-speed-as-measured).

| speed: what is simulated | simulated device time | time to simulate | machine | source |
|---|---|---|---|---|
| one program on one chip: a decode matrix multiply on 120 cores | 62.3 µs | 0.23 s | laptop | bundled example, run for this README |
| one op on one chip, two programs (that matmul's two variants) | 62.3 + 68.4 µs | 0.45 s (0.7 s for the whole script, chip boot included) | laptop | bundled example, run for this README |
| one larger program: a MoE experts op, 256 tokens on 104 cores | 553 µs | 1.9 s | laptop | bundled example, run for this README |
| 32 chips: the fabric example (54 enqueues, 1,728 programs) | 3.90 ms | 13 s at 4 threads (48 CPU-s) | laptop | bundled example, run for this README |
| a whole 32-chip MoE decode step, exact mode (868 enqueues) | 42.9 ms | 43 min at 4 threads (about 10,000 CPU-s) | server | the project's speed records, an earlier timing set |
| two designs of such a step compared in approximate mode (three sampled members each) | each step within +0.2 to +0.3 % of the exact mode | about 33 min (6,100 to 6,500 CPU-s) | server | the project's speed records, an earlier timing set |

| accuracy: held-out cases (no timing parameter was fitted to them) | value | source |
|---|---|---|
| op and step times, 147 cases: mean \|ln(orrery / device)\| | 0.055 (about 5.7 % mean absolute error) | the accuracy benchmark's latest full table |
| design deltas larger than the device's run-to-run spread (131 cases) | direction right in 114 (87 %); size within the tolerance in 61 (47 %) | the same table |
| whole 32-chip decode steps (4 cases) | mean \|ln\| 0.015 (about 1.5 %) | an earlier, 281-case table |
| replay of past optimization decisions, deciding by the simulator's blind predictions alone | kept about 92 % of the step-level gain of the device-guided decisions (decode about 97 %, prefill about 83 %); optimistic, as the records only hold changes that reached a device measurement | the project's decision records |

An orrery is a clockwork model of the solar system: gears reproduce the motions and the timing of many bodies without
computing any physics. tt-orrery does the same for many chips: it reproduces their timing without computing their
data.

```text
captured tt-metal run  ──►  engine (C++)  ──►  per chip, per program: go / DONE times, per-core profiler zones,
(programs, runtime args,                        NoC transactions, a Perfetto trace; compared with the device
 host setup, enqueue order)                     profile of the same run when the capture has one
```

The engine is internally a C++ library (`engine/`, built as `liborrery`), driven from a Python package (`orrery/`)
and command-line tools (`tools/orrery_*.py`).

A note on words: in this repository **simulated timings** are what the simulator outputs (start and end times, cycle
counts, step times, waits). **Values** means only data values (such as the recorded router choices fed to
data-dependent control flow) or the parameter values of a timing set; the simulator never computes tensor values.

## Contents

- [Why a timing-only simulator](#why-a-timing-only-simulator)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Capturing your own workload](#capturing-your-own-workload)
- [Reading the results](#reading-the-results)
- [Timing sets and calibration](#timing-sets-and-calibration)
- [Timing regression checks and tests](#timing-regression-checks-and-tests)
- [Accuracy and speed, as measured](#accuracy-and-speed-as-measured)
- [Repository layout](#repository-layout)
- [Limitations and roadmap](#limitations-and-roadmap)
- [License and attribution](#license-and-attribution)

## Why a timing-only simulator

tt-orrery is for performance work on any workload that runs across Blackhole chips, from one chip to a Galaxy of 32
chips in an 8 x 4 torus: bringing up a new model, choosing how to split it over the chips, and optimizing its ops and
collectives. On a Galaxy, one step of a large model is thousands of programs on every chip, tied together by
collectives over the Ethernet fabric between them. Work at that scale raises questions a device alone answers slowly:

- **Redesigns cost days to build.** Before building a different placement of the weights over the chips, a fused op,
  or another pipeline of collectives, you want to know what it would gain, against the bound and against the other
  options.
- **Device time is scarce and shared.** A Galaxy serves many people; every measurement waits for a slot, and a
  measurement of a whole model step takes minutes of setup for a few milliseconds of work.
- **Small optimizations need many measurements.** A change worth 0.2 % of a step is smaller than the device's own
  run-to-run spread; telling it apart needs repeated, controlled runs, and many such changes are tried in a day.
- **The device does not explain itself.** A profile says that an op took 560 µs; it does not say which core waited
  for which DRAM bank, NoC link or semaphore.

The answer tt-orrery gives is to move most of the optimization work off the hardware. Placements, redesigns and
candidate optimizations are explored, ranked and understood in the simulator, offline, on a laptop or a server, as
many times as needed, deterministically and with full visibility; the scarce device time goes to short windows of
calibration microbenchmarks and to the final measurement of the changes that the simulator ranked first. In a replay of
past optimization decisions that had both a blind simulator prediction and a device measurement, deciding by the
simulator's predictions alone would have kept about 92 % of the step-level gain that the device-guided decisions
kept (decode steps about 97 %, prefill about 83 %); the records only include changes that reached a device
measurement, so this number is optimistic.

Because the device's own programs run unchanged, the simulator follows the real control flow: the same firmware boot,
the same kernel loops, the same semaphore handshakes and multicast patterns, the same dispatcher order.

What tt-orrery is **not**:

- **Not a functional simulator.** It does not compute tensor values (use ttsim, Tenstorrent's open-source functional
  simulator, or the device for that). Where a program's control flow depends on data (a MoE router's expert choice, a
  top-k), the values are fed from records of a real run, or the run takes zeros.
- **Not cycle-exact RTL.** The cores, units, NoCs and DRAM are modelled by their architectural behaviour and by
  timing parameters fitted to device microbenchmarks, not by the hardware's design. Expect a few per cent of error on
  ops and whole steps (see [Accuracy and speed](#accuracy-and-speed-as-measured)), and look at it as a tool to rank and
  understand designs, with the device as the final judge.
- **Not general to every Tenstorrent chip yet.** The hardware description is data (`engine/data/bh/`), but today only
  Blackhole (p150 chips, single chips to one Galaxy) is described and calibrated.

## How it works

### From a tt-metal run to simulated timing

```mermaid
flowchart LR
    subgraph capture["1. Capture (with tt-metal)"]
        A["your tt-metal / ttnn workload<br/>on a device, on a mock cluster,<br/>or under ttsim"] -->|"program dump patch<br/>TT_METAL_PROGRAM_DUMP=dir"| B["dump/<br/>programs, binaries, runtime args,<br/>enqueue order, firmware L1 images,<br/>host setup log, small input snapshots"]
        B --> C["capture/orrery_collect.py<br/>+ ELFs, SoC descriptor,<br/>device profile"]
    end
    subgraph assemble["2. Assemble (optional)"]
        C --> D["capture/orrery_assemble.py<br/>a no-device capture's programs<br/>+ a device capture's system parts"]
    end
    subgraph sim["3. Simulate (orrery)"]
        C --> E["engine: every chip booted,<br/>host setup replayed,<br/>programs run in captured order"]
        D --> E
        E --> F["results: go / DONE per program and chip,<br/>profiler zones, NoC log, Perfetto trace,<br/>comparison with the device profile"]
    end
```

1. **Capture.** A small patch to tt-metal (`capture/tt-metal/program-dump.patch`, off unless `TT_METAL_PROGRAM_DUMP`
   is set) writes what the host sends to the cores: every program as the dispatcher is about to send it (kernel
   binaries, runtime args, circular buffer and semaphore configs, core ranges), the order of the enqueues, each
   enqueue's runtime args, the firmware's initial L1 images, the host's setup accesses (fabric routing tables, the
   fabric routers' launch), and snapshots of the small buffers runtime args point at. The run can be on a device, on
   tt-metal's mock cluster (no device at all), or under ttsim. `capture/orrery_collect.py` then adds the ELFs, the SoC
   descriptor and the device profile.
2. **Assemble (optional).** A capture taken without a device has no Ethernet firmware images or host setup log for the
   real system; `capture/orrery_assemble.py` combines its programs with those parts of a device capture of the same
   system, so a design can be captured and simulated without touching a device.
3. **Simulate.** The engine boots every chip as the capture recorded it, replays the host's setup (the fabric routers
   start and report ready), then runs the captured enqueues in order on every chip.

### What the engine models

![What the engine models](docs/figures/model.svg)

- **Every RISC-V core runs real code.** The five RISC-V cores of each Tensix core (BRISC, NCRISC and the three TRISCs
  that drive unpack, math and pack), the DRAM cores' RISCs and the Ethernet cores execute the captured firmware and
  kernel binaries instruction by instruction (RV32IM with the F subset and Blackhole's extensions), with a pipeline, instruction cache
  and branch predictor model. Each core keeps its own clock and runs ahead on its own registers and local memory.
- **Shared state changes in time order.** A core is held at an access to anything shared (L1 of another core, NoC
  registers, mailboxes, semaphores) until no other core or pending effect is earlier. A core that polls memory that
  does not change is parked until a location it reads is written, so waiting costs nothing to simulate.
- **The Tensix engine is a timing model.** Tensix instructions from the TRISCs occupy their unit (unpacker, matrix
  FPU, SFPU, packer, configuration) for a cost from a table; the control state (source valid bits, semaphores, mutexes,
  configuration registers, GPRs, MOPs) is kept exactly; tile data is not computed.
- **NoC and DRAM are flows.** Reads, writes, multicasts and atomics on NoC 0 and NoC 1 go through servers (each core's
  NIU in and out, each DRAM channel) with hop latencies, queues and credits; reads of DRAM and of other cores' L1 cross
  a flit-level router network. Their effects (data landing, counters, semaphore increments) arrive as events.
- **The dispatcher is a model.** Programs launch in the captured order; the kernel config writes, the go signal and
  the stalls on the kernel config ring are modelled (`orrery/dispatch_ring.py` is a port of tt-metal's trace
  allocator).
- **Chips run together without losing determinism.** Each chip has its own engine; chips touch each other only
  through Ethernet links, and a message lands no sooner than the link's latency. Each chip runs ahead to its horizon
  (the earliest time a message from a neighbour could reach it), on as many threads as given, and messages are handed
  over in a fixed order: every simulated timing is the same whatever the number of threads or how runs are cut (the
  timing regression checks verify this).
- **Data-dependent control flow is fed from records.** Kernels whose control flow reads computed data values (a MoE
  router's choice of experts, a top-k bound) can be given the data values of a real run (`tools/orrery_route_fill.py`,
  `tools/orrery_cbrec_fill.py` with `capture/cbrec_plugin.py`); otherwise they read what the capture snapshot holds or
  zeros.

### Exact and approximate modes

```mermaid
flowchart TB
    cap["a captured multi-chip step"] --> exact["exact mode<br/>(tools/orrery_step.py)<br/>every program on every chip"]
    cap --> approx["approximate mode<br/>(tools/orrery_approx_step.py)<br/>sampled runs composed into the step"]
    exact --> r1["the step, per chip and per program"]
    approx --> s1["the MoE experts op sampled per mesh column<br/>from its own layers, a few rounds"]
    approx --> s2["local ops run on one chip per harvest pattern"]
    s1 --> comp["composition: dispatch gaps,<br/>collective waits, per-column skew"]
    s2 --> comp
    comp --> r2["the step and per-op times,<br/>with the members' spread"]
    r2 -.->|"checked against"| r1
```

The **exact mode** simulates every program of every chip. The **approximate mode** composes a whole step from sampled
runs: the expert op of each mesh column is sampled from a few of its own layers, ops that only touch one chip run on
one chip per harvesting pattern, and the step is assembled with the dispatch gaps and collective waits. It is
specialised to MoE decode and prefill steps shaped like GLM-5.3-Flash's on a Galaxy, and it is used to screen design
changes (`tools/orrery_screen.py`, `tools/orrery_pair.py`) before running the exact mode or the device.

### Timing sets and calibration

```mermaid
flowchart LR
    mb["device microbenchmarks<br/>calib/device (pytest + kernels)"] -->|"timed runs"| ans["device answers"]
    mb -->|"same binaries,<br/>program dump"| caps["bench captures"]
    caps --> cmp["comparator tools<br/>tools/orrery_*.py<br/>(the engine under a timing set)"]
    ans --> cmp
    cmp --> err["per-case error<br/>|ln(orrery / device)|"]
    err --> fit["orrery_calib.py fit<br/>(groups of parameters, in order)"]
    fit --> ts["timing set<br/>engine/data/bh/timing_vNN.json"]
    ts --> cmp
```

Every cost the engine uses (RISC-V instruction latencies and caches, Tensix unit costs, NoC hop latency, link and
endpoint rates and queue depths, DRAM channel rates and turnarounds, dispatcher costs, Ethernet latency: about 190
parameters) is data, in a **timing set**. Their values come only from our own device microbenchmarks: small kernels that
isolate one mechanism (a DRAM channel under many readers, a multicast to a rectangle, back-to-back NoC writes, a
branch-heavy RISC-V loop, ...), run on the device and captured with the same binaries. A comparator runs each bench's
capture on the engine and prints the engine's value next to the device's for every case; the fit adjusts one group of
parameters at a time to the benches that set it. See [calib/README.md](calib/README.md).

### The accuracy benchmark

```mermaid
flowchart LR
    man["manifest: held-out cases<br/>(captures + device answer + device spread)"] --> run["orrery_bench.py run<br/>--label L --timing vNN"]
    run --> outs["runs/L/: each arm's result"]
    outs --> score["orrery_bench.py score"]
    score --> abs["abs cases:<br/>|ln(orrery / device)|"]
    score --> delta["delta cases (design B - design A):<br/>hit if within max(2 s, 0.2 |device delta|);<br/>direction; split by whether the device<br/>delta exceeds its spread"]
    score --> board["board / trend across labels"]
```

Calibration benches are fitted, so they cannot tell how well the engine predicts. The accuracy benchmark
(`tools/orrery_bench.py`) holds **held-out** cases with device answers that no timing parameter was fitted to: absolute
times of ops and whole steps, and *deltas* between two designs (the change an optimization makes). A delta case is a
hit when the engine's delta is within max(2 s, 0.2 |device delta|) of the device's (s: the device's spread), and hits
are always reported separately for deltas larger than the device's spread (the device saw the change) and deltas
within it. See [bench/README.md](bench/README.md).

## Quick start

### Requirements

- macOS (Apple clang, from the Xcode command line tools) or Linux (clang or GCC with C++20). Profile-guided
  optimization is used with clang (macOS: `xcrun llvm-profdata`; Linux: `CXX=clang++-NN` and its `llvm-profdata-NN`);
  other compilers build without it (only slower).
- Python 3.9 or later with `numpy`; `pytest` for the tests.
- About 1 GB of memory for the 32-chip example (peak resident set on macOS); much less for single-chip runs.

### Build

```bash
git clone <this repository> tt-orrery
cd tt-orrery
python3 -m pip install numpy pytest     # or use a virtual environment
make -C engine -j4                      # builds engine/build/liborrery.{dylib,so} and the unit tests
make -C engine test                     # the engine's unit tests: "PASS (0 failures)"
```

The Python tools find the library at `engine/build/` (override with `ORRERY_LIB`). Run them from the repository root
with `PYTHONPATH=.`.

### Run the bundled examples

Three captures ship in `examples/captures/` (taken on a Blackhole Galaxy with the program dump patch):

| capture | what it is |
|---|---|
| `decode_matmul_x_proj` | one chip, two programs of a decode matrix multiply (a GLM-5.3-Flash KDA layer's input projection, 120 cores), with the device profile |
| `moe_experts_256` | one chip, one program of the MoE experts op (routing, gate / up and down projections, 256 tokens, 104 cores) |
| `fab_ar` | 32 chips: a fabric microbenchmark (packets sent one and two hops along each mesh row's ring, multicasts, both directions), with the device's answer |

The Ethernet cores' images in `fab_ar` do not contain Tenstorrent's Ethernet base firmware: it is replaced by a stub
whose calls return at once ([docs/capture.md](docs/capture.md#7-the-ethernet-base-firmware-is-not-shipped)).

A single chip: boot it, run each captured program, compare with the device's kernel time.

```bash
PYTHONPATH=. python3 examples/run_program.py examples/captures/decode_matmul_x_proj
```

```text
program 0 (decode_matmul_compute, decode_matmul_ctrl, decode_matmul_weights): 84099 cycles = 62.30 us on 120 cores (simulated in 0.23 s)
program 1 (decode_matmul_compute, decode_matmul_ctrl, decode_matmul_weights): 92319 cycles = 68.38 us on 120 cores (simulated in 0.21 s)
device: DecodeMatmulDeviceOperation: 8 runs, kernel median 68.19 us (min 62.95, max 68.68)
...
```

(Program 0 is the variant that reads its weights on both NoCs: one device run of 62.95 µs; program 1 reads on NoC 0
only: seven device runs of 67.6 to 68.7 µs. Wall times in this README are from an Apple M4 Pro laptop.)

32 chips: the fabric benchmark, every case next to the device's answer.

```bash
PYTHONPATH=. python3 tools/orrery_fabar.py examples/captures/fab_ar --device examples/captures/fab_ar/device.csv.gz \
    --threads 4 --cases f1@1,f2@1,f1,f2,fm,bm,bm2,bml2,f1n,f2n,f1@64,f1@1:64,f2@1:64
```

```text
...
f1@1 period: orrery 1.540 / device 1.410 us
f2@1 period: orrery 2.733 / device 2.525 us
f1 period: orrery 6.788 / device 6.544 us
f2 period: orrery 12.765 / device 13.286 us
...
mean |log| of the periods over 13 cases: 0.0574
```

The whole capture through the multi-chip runner (32 chips, 54 enqueues, about 13 s at 4 threads):

```bash
PYTHONPATH=. python3 tools/orrery_step.py examples/captures/fab_ar --threads 4 --out fab_ar_step.json
```

A Perfetto timeline of one program (a process per core, a track per RISC; open it in ui.perfetto.dev):

```bash
PYTHONPATH=. python3 tools/orrery_trace.py examples/captures/decode_matmul_x_proj x_proj_trace.json
```

## Capturing your own workload

See [docs/capture.md](docs/capture.md) for the details. In short:

1. Apply `capture/tt-metal/program-dump.patch` to a tt-metal tree (tested on tt-metal `c757b30122`) and build it.
   With `TT_METAL_PROGRAM_DUMP` unset, nothing changes (the kernels and firmware are the same either way).
2. Run your workload with the dump on:
   ```bash
   export TT_METAL_PROGRAM_DUMP=$OUT/dump TT_METAL_PROGRAM_DUMP_SEQ=1 TT_METAL_PROGRAM_DUMP_HOSTLOG=1 \
          TT_METAL_PROGRAM_DUMP_SNAP=1
   export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=$OUT/prof     # optional: the device's answer
   python -m pytest your_test.py                                          # or any tt-metal / ttnn program
   python3 capture/orrery_collect.py $OUT $TT_METAL_HOME
   ```
   On a machine without the device, run under tt-metal's mock cluster (`TT_METAL_MOCK_CLUSTER_DESC_PATH`, with
   `capture/mock_plugin.py` for pytest) or under ttsim, then assemble with a device capture of the same system
   (`capture/orrery_assemble.py`).
   Both tools replace the Ethernet base firmware in the capture's Ethernet images by a stub, as in the examples
   ([docs/capture.md](docs/capture.md#7-the-ethernet-base-firmware-is-not-shipped)), so a capture can be shared.
3. Simulate: `tools/orrery_step.py $OUT` (multi-chip, the enqueues in order) or `orrery.launch.run_program` for one
   program on one chip (as `examples/run_program.py` does).

## Reading the results

- `tools/orrery_step.py CAPTURE --out run.json` prints the step per chip (first go to last DONE), an op-by-op table
  against the device profile when the capture has one, and writes `run.json`: `progs` (per chip, every program as
  `[enqueue, go, DONE]` in cycles at 1.35 GHz), `ops` (per op name, the time of each call), `kspans` (each program's
  kernel span as the device profiler would report it), and the wall time.
- `--zones-csv FILE` writes the simulated profiler zones in the device profiler's CSV format, so device tooling and
  `tools/orrery_zones.py` / `tools/orrery_zones_at.py` can compare them zone by zone with the device.
- `--noc-log FILE` writes every NoC transaction (issue and done cycles, core, kind, NoC, length, addresses).
- `tools/orrery_window.py` runs a window of enqueues inside a large capture (from one kernel to another) and compares
  it with the same window of another capture: the quick way to time one op inside a model step.
- `tools/orrery_trace.py` writes a Chrome / Perfetto trace of a program: every wait with the event that woke it, every
  Tensix unit's busy intervals, every NoC transaction.

## Timing sets and calibration

One timing set ships: **the default timing set**, `engine/data/bh/timing.json`, fitted to a Blackhole Galaxy.

| how to select | what it is |
|---|---|
| nothing (or `ORRERY_TIMING=default`) | the default timing set |
| `ORRERY_TIMING=/path/to/timing.json` | any set file, e.g. the output of a calibration fit |
| `ORRERY_TIMING_SET=name=value,name=value` | parameters changed on top of the selected set |

The calibration suite lists, evaluates and fits the benches:

```bash
PYTHONPATH=. python3 tools/orrery_calib.py list --md                     # the benches: what each measures and sets
PYTHONPATH=. python3 tools/orrery_calib.py eval --data calib/data/<machine>.json      # each bench's error
PYTHONPATH=. python3 tools/orrery_calib.py fit --data calib/data/<machine>.json --start --out my-timing.json
```

The benches' captures and device answers are large and do not ship; `calib/results/bh-galaxy.csv.gz` holds every
case's device value and the default set's value, and [calib/README.md](calib/README.md) and
[calib/device/README.md](calib/device/README.md) describe how to run the benches on a new machine.

## Timing regression checks and tests

```bash
PYTHONPATH=. python3 -m pytest -q tests      # the Python unit tests
bash checks/verify.sh                        # the timing regression checks (about 1.5 minutes)
```

`checks/verify.sh` checks that a change to the engine or the package keeps every simulated timing the same: the
unit tests; the golden timing records of the single-chip examples (cycles, every core's DONE time, every profiler
marker, every hart's final registers, hashes of the NoC log and the trace) under the default set
(`checks/golden.json`); the 32-chip example's every program on every chip, run five times at 4 threads, twice with
every run cut into short pieces (`checks/step_fab_ar.json`); and the boot cut and
uncut. Optional parts check against unmodified ttsim (`make -C engine oracle TTSIM=<ttsim source>`) and the PGO
profile's staleness. A change that is meant to change simulated timings records new golden files with
`checks/golden.py record` and `checks/step_golden.py record`.

## Accuracy and speed, as measured

All numbers are the default timing set unless stated. Sources: the accuracy benchmark's latest full table and
the calibration suite run for this release (the captures behind them are internal and do not ship).

**Held-out accuracy benchmark** (exact mode, 297 cases on GLM-5.3-Flash ops and steps, collective benchmarks, DRAM
and NoC patterns, and a second MoE model's single-chip steps, each with a device answer and the device's spread; no
timing parameter was fitted to them):

| measure | value |
|---|---|
| absolute cases (147): mean \|ln(orrery / device)\| | 0.055 (about 5.7 % mean absolute error) |
| design deltas larger than the device's spread (131): hits within the tolerance | 61 (47 %) |
| the same deltas: direction (sign) right | 114 (87 %) |
| design deltas within the device's spread (17): hits | 12 |
| whole 32-chip decode steps, absolute (4 cases, from the 281-case table): mean \|ln\| | 0.015 (about 1.5 %) |

The hit rate on deltas is the hard measure: a delta is a hit only within max(2 s, 0.2 |device delta|), and many
deltas are tens of microseconds on steps of tens of milliseconds. The engine's direction is right far more often than
its size.

**Calibration benches** (66 benches, 6,611 cases; the timing parameters are fitted to them, so they are not held
out): the median case is within about 3 % of the device (median |ln(orrery / device)| 0.030); 76 % of cases are within 10 %, 87 % within 25 %; the
mean over benches of each bench's mean |ln| is 0.118. Per case: `calib/results/bh-galaxy.csv.gz`.

**Speed.** One single-chip program of the examples simulates in 0.2 s (a 62 µs decode matmul on 120 cores) to 1.9 s
(a 553 µs MoE experts op) on an Apple M4 Pro laptop; the 32-chip fabric example (54 enqueues, 1,728 programs) in about
13 s at 4 threads. An exact whole 32-chip GLM-5.3-Flash decode step (868 enqueues, about 43 ms of device time) took
about 10,000 CPU-seconds, 43 minutes at 4 threads, on a Linux server (with a slightly earlier timing set). The approximate mode composes the
same step within +0.3 % (32 users) and +0.2 % (128 users) of the exact step; a design comparison with it (base and
design, three sampled members each) took about 6,100 to 6,500 CPU-seconds on the same server.

## Repository layout

```text
engine/          the C++ engine: src/ (the chip, the cores, the timing engine, the system, the C API), tests/ (unit
                 tests), data/bh/ (the Blackhole chip description, ISA and register tables, timing sets), data/systems/
                 (system files), pgo/ (the PGO profiles and training scripts), oracle/ (the ttsim reference), Makefile
orrery/          the Python package: carrier (the ctypes binding), bundle / launch (one program on one chip), capture
                 (multi-chip captures, run_sequence), system, dispatch_ring / ring (the kernel config ring), fill
                 (data-dependent inputs), zones / trace, approx (the approximate mode), calib/ (the calibration suite)
tools/           command-line tools: orrery_step (a captured step), orrery_window, orrery_system, orrery_trace,
                 orrery_zones*, orrery_approx_step / orrery_screen / orrery_pair (the approximate mode), orrery_bench
                 (the accuracy benchmark), orrery_calib (the calibration suite) and one comparator per calibration bench
capture/         the capture side: the tt-metal program dump patch, orrery_collect.py, orrery_assemble.py, pytest
                 plugins (mock cluster, CB value records)
calib/           the calibration benches: device/ (tests and kernels to run on a device), data/ (a machine's data file,
                 clock tables), results/ (every case's device and default-set values)
bench/           the accuracy benchmark's format and how to write cases
checks/          the timing regression checks (verify.sh) and their golden records
examples/        three small captures and run_program.py
tests/           the Python unit tests
docs/            capture.md, figures/
```

## Limitations and roadmap

- **No per-call jitter yet.** The engine is deterministic: the same capture gives the same cycles every time, while
  the device varies from call to call (DRAM refresh, clock domain crossings, the host). Cases that measure the device's
  spread show the engine's spread far smaller than the device's.
- **Data-dependent load needs real values.** The time of a MoE step depends on which experts the router picks; with
  synthetic weights or without records of a real run the load is not the real one. Feed recorded routing
  (`tools/orrery_route_fill.py`) or CB values (`capture/cbrec_plugin.py`, `tools/orrery_cbrec_fill.py`) for such ops.
- **One Galaxy today; superclusters in progress.** Single chips, small systems (`engine/data/systems/`: p150 x4,
  p300 x2) and one 32-chip Galaxy are supported. Support for superclusters of several Galaxies (for example 4) is in
  progress: captures from several hosts, the links between Galaxies as their own link class, and more than one wiring
  of the Galaxy-to-Galaxy links. Wormhole chips are planned (they need their own hardware data and a calibration on
  that hardware).
- **The approximate mode is specialised** to MoE steps shaped like GLM-5.3-Flash's on a Galaxy, and its speed-up over
  the exact mode has shrunk since the NoC model became flit-level; making it general and fast again is planned.
- **Capturing needs the program dump patch** in tt-metal; it is not upstream. Some calibration benches use parts of
  the tree they were written in (for example the DRAM-core DMA bench), noted in `calib/device/README.md`.
- **The calibration and accuracy captures do not ship** (several GB); the formats, the tools and the measured values do.

## License and attribution

Apache License 2.0 (`LICENSE`). Parts are ported from or derived from ttsim and tt-metal (both Apache-2.0): the RV32
semantics, the tile MMIO model and the register / ISA tables follow ttsim; the dispatcher's kernel config ring is a port
of tt-metal's trace allocator; the capture patch is a patch to tt-metal. Details in `NOTICE`.
