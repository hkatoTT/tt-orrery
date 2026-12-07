# orrery calibration suite: the device side

The device side of orrery's calibration suite: microbenchmarks that measure the Blackhole timing facts orrery's timing
values come from (the RISC-V cores' instruction costs, branches, loads / stores and instruction cache, the Tensix
threads and instructions, NoC latency, streams, multicasts and request paths, DRAM channels, reads beside writes and
small reads, the dispatcher, DRISC contention, the cores' clock offsets, the fabric). Each bench is a pytest device test
with its kernels; it writes its answers as JSON, and the same run can dump its programs as an orrery capture. The fitting
side, `tools/orrery_calib.py`, compares orrery with those answers and fits the timing values.

The benches are not part of tt-metal: a job puts them into a tt-metal tree, runs them, and takes them out again.

| file | role |
|---|---|
| `files/` | the benches' tests (`test_*.py`) and kernels (`kernels/`). `calib_common.py` opens the mesh (mesh, fabric and L1 settings, overridable from the environment); `_trace.py` holds the tests' error-path helpers |
| `benches.json` | how each bench runs: its files, the pytest node, the environment of the watcher arm and of the timed arm(s), its outputs, the kernel name for the capture, its estimated device minutes |
| `install.py` | puts benches into a tree / takes them out (see below) |
| `run_bench.sh` | one device job: install, watcher arm, timed arm(s) with the capture of the same binaries, removal |
| `make_data.py` | turns `run_bench.sh`'s outputs into the fitting side's data file (`calib/data/<machine>.json`) |

## Installing

```
python3 calib/device/install.py <tt-metal tree> [--dir tests/orrery_calib] [--benches cpidiv,noclat|all]
python3 calib/device/install.py <tt-metal tree> --check      # what would be written; nothing written
python3 calib/device/install.py <tt-metal tree> --remove
```

The tests are written for the default install directory, `tests/orrery_calib` (the package `tests.orrery_calib`, with
`calib_common.py` for the mesh settings and `_trace.py`). On the way in, `install.py` makes two rewrites and nothing
else: another `--dir` replaces that path and package name in the files, and the fixed output directory becomes
`$ORRERY_CALIB_OUT` (default `/tmp/orrery_calib`). No C++ and no build. A manifest (`<dir>/.orrery_calib_manifest.json`) records every file written with its digest; `--remove` deletes
only the files whose content is unchanged (a file changed since the install is kept and named), and an install stops
on a file at a destination that has other content and is not in the manifest.

## Running

Set up the tree's environment (venv, `PYTHONPATH`, `TT_METAL_HOME`, mesh descriptor) first, or name a script that does
it in `ORRERY_CALIB_ENV`. Then:

```
export ORRERY_CALIB_TREE=<tt-metal tree> ORRERY_CALIB_OUT=<output dir>
export ORRERY_CALIB_ENV=<script that sets the tree's environment>      # optional
export ORRERY_CALIB_PYTEST="mpirun -np 1 --bind-to none --tag-output --wdir $ORRERY_CALIB_TREE python3 -m pytest"  # optional
bash calib/device/run_bench.sh cpidiv noclat nochops                  # the benches of one job

# then, on the machine that runs orrery (with a copy of $ORRERY_CALIB_OUT):
python3 calib/device/make_data.py <copy of ORRERY_CALIB_OUT> <machine>
PYTHONPATH=. python tools/orrery_calib.py fit --data calib/data/<machine>.json --start --out <machine>-timing.json
```

One job, in order: `install.py` puts the named benches into `$ORRERY_CALIB_TREE/tests/orrery_calib/`; for each bench a
watcher arm (few iterations, `TT_METAL_WATCHER=1`; a bench whose watcher arm is not clean gets no timed arm and prints
`GUARD STOP`), then its timed arm(s); at the end `install.py --remove` (from a `trap`, so it also runs when the job stops
early). `run_bench.sh` exits non-zero only on a device timeout or a failed install / removal.

Environment of `run_bench.sh`:

| variable | meaning |
|---|---|
| `ORRERY_CALIB_TREE` | the tt-metal tree (built, with its Python environment); required |
| `ORRERY_CALIB_OUT` | the output directory; required |
| `ORRERY_CALIB_DIR` | the install directory under the tree (default `tests/orrery_calib`) |
| `ORRERY_CALIB_ENV` | a script sourced first, with `ORRERY_CALIB_TREE` exported |
| `ORRERY_CALIB_PYTEST` | the pytest command (default `python3 -m pytest`) |
| `ORRERY_CALIB_CAPTURE` | `timed` (default): dump the timed arms' programs for orrery, no extra device time; `none`: no capture |
| `ORRERY_CALIB_WATCHER` | `1` (default): the watcher arm first; `0`: timed arms only |
| `ORRERY_CALIB_PY` | the Python that runs `install.py` and reads `benches.json` (default `python3`) |
| `ORRERY_CALIB_MESH`, `_FABRIC`, `_PAYLOAD`, `_L1_SMALL`, `_WORKER_L1`, `_TRACE_MB` | how the benches open the mesh (`files/calib_common.py`) |

`run_bench.sh` also sets `ORRERY_DEVICE_TEST=1` (the tests skip without it) and `TT_METAL_OPERATION_TIMEOUT_SECONDS=30`.

The mesh defaults are the conditions of the shipped device answers (a 32-chip Blackhole Galaxy): an 8 x 4 mesh, the
TorusXY fabric with 8 KB packets, a 32 KB L1_SMALL region, `worker_l1_size` 1,436,288 (a dispatcher kernel config ring
24 KB larger than tt-metal's default) and a 256 MB trace region. Set the `ORRERY_CALIB_*` variables above for another
machine.

## Outputs

`$ORRERY_CALIB_OUT/<bench>/` holds:

- the answers (`outs` in `benches.json`, e.g. `cpidiv.json`, `dramrw.json.gz`);
- the logs: `w.log.gz` (watcher arm, its outputs in `arm_w/`) and `run<i>.log.gz` (timed run i);
- the capture of timed run i in `capture<i>/dump` (when the bench names a capture kernel);
- for the benches run with the device profiler (`"profiler": true`, e.g. `chan`), the profile's BRISC / NCRISC
  `*-KERNEL` rows as `kernel-all.csv.gz`.

The last line for each bench, `RESULT <bench>: ...`, lists the files and the number of captured programs.

## Captures

With `ORRERY_CALIB_CAPTURE=timed`, the timed arm runs with the program dump switched on: `TT_METAL_PROGRAM_DUMP=<dir>`,
`TT_METAL_PROGRAM_DUMP_MATCH=<kernel>` and `TT_METAL_PROGRAM_DUMP_MAX=<programs>` from the bench's `capture` entry. The
dump needs a tt-metal tree with the program dump patch (`capture/tt-metal/program-dump.patch` in this repository).
With a tree without the patch, set
`ORRERY_CALIB_CAPTURE=none` and take the captures from another tree, or without a device under ttsim with the pytest
plugin `capture/mock_plugin.py`.

`make_data.py` maps each bench's answers and captures to the suite's benches (`brbench` feeds `brbench` and `icache`,
`tensixpipe` feeds `tensixpipe` and `guh`, `nocmc` feeds `nocmc` and `nocmc5`; `xchg`'s `XCHG_SMALL` run gets a copy
with its arms renamed for `tools/orrery_xchg.py`) and names any bench whose files are missing. The data file refers to
the output directory through `$R` (`${env:ORRERY_CALIB_R:<dir>}`), so a moved copy can be named by `ORRERY_CALIB_R`.

## The core set for a new machine

Sixteen benches set the timing values that a new machine refits: `cpidiv`, `brbench`, `tensix`, `tensixseq`,
`tensixpipe`, `noclat`, `nocstream`, `nocmc`, `nochops`, `xchg`, `chan`, `dramrw`, `gsplit`, `dispatch`, `drisc`,
`clockskew` (about 89 device minutes in total). In jobs of about 10 minutes each:

| job | benches | minutes (estimate) |
|---|---|---|
| 1 | cpidiv, noclat | 10 |
| 2 | brbench, nochops | 9 |
| 3 | tensix | 6 |
| 4 | tensixseq | 5 |
| 5 | tensixpipe | 7 |
| 6 | nocstream | 6 |
| 7 | nocmc | 8 |
| 8 | xchg, gsplit | 11 |
| 9 | chan | 7 |
| 10 | dramrw, dispatch, drisc | 15 (or dramrw / dispatch + drisc) |
| 11 | clockskew | 5 |

Each bench opens the mesh twice (watcher arm and timed arm; `run_bench.sh` calls pytest once per arm), so the minutes
of the benches in one job add up. The estimates are the `minutes` of `benches.json` (both arms, the mesh opened twice);
the other benches in `benches.json` measure further details beyond the core set.

## Status

Checked without a device: `install.py` puts every bench into a stand-in tree and the rewritten tests compile, no model
import or path is left in code, `--remove` takes everything out and keeps (and names) a file changed after the install;
`run_bench.sh` with a stand-in pytest runs the arms in order with the right environment, output places and removal;
`make_data.py` on existing device answers gives the fitting side the same `eval` values.

Not checked: running the benches through these scripts on a device; importing `tests/orrery_calib` as a package in a
tt-metal tree other than the one the tests were written in (they use the root `conftest.py`'s `mesh_device` /
`device_params` fixtures); `ORRERY_CALIB_FABRIC` values other than `torus_xy`; whether each bench's capture `max` covers
its programs; whether `tools/orrery_nocmc.py` reads every arm of `nocmc` as one capture and `tools/orrery_chan.py` the
`chan` capture as one (the fit used captures split by arm).

The suite's `drisc` bench (DRAM-core DMA reads against Tensix DRAM reads) has no device side here: it needs DRAM-core
DMA support that upstream tt-metal does not have. The benches here use public tt-metal APIs.
