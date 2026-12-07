#!/bin/bash
# The timing regression checks: every change to the engine or the Python package must keep every simulated timing
# the same (start and end times, cycle counts, hashes of the NoC log and the trace).
# Run from the repository root after building the engine (make -C engine). About 1.5 minutes on an Apple M4 Pro.
#
#  1. The engine's unit tests (make -C engine test).
#  2. The single-chip golden timing records: every simulated timing of the three programs of examples/captures/decode_matmul_x_proj and
#     examples/captures/moe_experts_256 (cycles,
#     every core's DONE time, every profiler marker, NoC counters, every hart's registers, hashes of the NoC log and
#     of the trace) under the default timing set (checks/golden.json).
#  3. The multi-chip golden timing record: the 32-chip capture examples/captures/fab_ar (54 enqueues on every chip, 4 threads)
#     against checks/step_fab_ar.json, five times: twice as it is (the threads decide which chip runs when), once
#     with short runs everywhere and the fill rule (ORRERY_SYS_WANT=1 ORRERY_SYS_FILL=1), and twice with every run cut
#     into pieces of 37 / 300 cycles (ORRERY_SPLIT_RUN) with the turn check (ORRERY_TURN_CHECK=1: every global step,
#     a NoC command or a DRAM tile's DMA read, at its turn).
#  4. The single-chip golden timing records cut into pieces of 37 cycles with the turn check, and the boot's state cut and uncut
#     (checks/boot_split.py).
#  5. Optional, the ttsim oracle: with ORRERY_TTSIM_ORACLE_LIB=<engine/build/libttsim_oracle.dylib|so> (built with
#     `make -C engine oracle TTSIM=<ttsim source tree with _out/release_bh built>`), the program counters every RISC
#     executes on the engine and on unmodified ttsim, for one captured program.
#  6. Optional, the PGO profile (VERIFY_PGO=1; macOS clang or Linux clang with llvm-profdata): whether a hot function
#     lost its profile (engine/pgo/stale.sh) and whether the profile's counts are consistent (engine/pgo/weights.sh).
#     A stale profile costs speed, never changes a simulated timing.
set -e
PY=${PYTHON:-python3}
export PYTHONPATH=.
make -C engine -j"${JOBS:-2}" >/dev/null
make -C engine test 2>&1 | tail -1
quiet() { grep -v -E "events, .* both runs|UserWarning|^  res2? = "; }
echo "single-chip records: $($PY checks/golden.py check checks/golden.json 2>&1 | quiet | tail -1)"
DET=0
for e in X=1 X=1 "ORRERY_SYS_WANT=1 ORRERY_SYS_FILL=1" "ORRERY_SPLIT_RUN=37 ORRERY_TURN_CHECK=1" \
         "ORRERY_SPLIT_RUN=300 ORRERY_SYS_FILL=1 ORRERY_TURN_CHECK=1"; do
    env $e $PY checks/step_golden.py check checks/step_fab_ar.json --threads 4 2>&1 | grep -q "^STEP SAME" \
        && DET=$((DET + 1))
done
echo "multi-chip record (32 chips x 54 enqueues at 4 threads, 5 runs, 2 of them cut): $DET of 5 STEP SAME"
echo "records cut at 37, turn check: $(ORRERY_SPLIT_RUN=37 ORRERY_TURN_CHECK=1 $PY checks/golden.py check \
    checks/golden.json 2>&1 | quiet | tail -1)"
echo "$($PY checks/boot_split.py 37 2>&1 | tail -1)"
if [ -n "${ORRERY_TTSIM_ORACLE_LIB:-}" ]; then
    T=$(mktemp -d)
    TTSIM_ORACLE_LIB=$ORRERY_TTSIM_ORACLE_LIB $PY tools/orrery_oracle.py examples/captures/decode_matmul_x_proj \
        --program 1 --out "$T/oracle_ttsim.json" 2>&1 | tail -3
    rm -rf "$T"
else
    echo "ttsim oracle: skipped (set ORRERY_TTSIM_ORACLE_LIB)"
fi
if [ "${VERIFY_PGO:-0}" = 1 ]; then
    T=$(mktemp -d)
    (cd engine && NAMES=1 HOT=2000000 bash pgo/stale.sh > "$T/stale.txt" 2>&1 && echo "pgo: no hot function lost its profile" \
        || { echo "pgo: PGO STALE (hot functions without their profile):"; grep -A6 "functions whose" "$T/stale.txt"; })
    (cd engine && bash pgo/weights.sh > "$T/weights.txt" 2>&1 \
        && echo "pgo: counts consistent ($(head -1 "$T/weights.txt" | cut -d' ' -f1) functions with an underflowed weight)" \
        || { echo "pgo: PGO COUNTS (branch weights of underflowed counts):"; head -8 "$T/weights.txt"; })
    rm -rf "$T"
else
    echo "pgo checks: skipped (VERIFY_PGO=1)"
fi
