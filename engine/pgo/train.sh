#!/bin/bash
# Retrains pgo/orrery.proftext, the profile the library is optimized with (see the Makefile): builds the library with
# counters (build/pgo-gen), runs captured programs on it, merges the counts as text. Run from engine/ (make pgo-train).
#   ORRERY_BUNDLES  the capture bundles' directory (default: ../examples/captures, the example captures)
#   ORRERY_PGO_TIMINGS the timings trained, each an ORRERY_TIMING name or file (default "default": the default set;
#                 a timing left out gets no counts on the core paths only it takes, which are then optimized as cold)
#   ORRERY_PGO_STEP a multi-chip step capture whose first enqueues are run too (default: none; unset or empty: none),
#                 ORRERY_PGO_STEP_COUNT how many (default 8)
#   ORRERY_PGO_OPS  chips:count of the same step run as a part of the system (default empty: none). E.g. 0,4,12,8:80 for a
#                 decode step whose first 80 enqueues hold every op kind (its first 8: input, embedding, tilize); it
#                 gave nothing on macOS or Linux
#   ORRERY_PGO_UPDATE how the instrumented library adds to its counters (clang's -fprofile-update; default atomic). The
#                 step runs on 2 threads, and plain counters (single) lose some increments there: the counts then
#                 break the flow (a counter below one it must be at least), clang's differences of counts go below
#                 zero and wrap, and the branches behind them get the weights (2^32 - 1 : 1), so whole hot loops
#                 compiled as cold (the cores' block loop on Linux: +5 %). pgo/weights.sh
#                 checks a profile for that. Atomic counters make the training slower (the step's part most).
#   PYTHON        a Python with numpy (default: python3)
# Retrain after changing the hot paths (sim.cpp, tensix.cpp, rv32.cpp, chip.cpp): a stale profile is only slower.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${ORRERY_BUNDLES:-../examples/captures}
PY=${PYTHON:-python3}
GEN=build/pgo-gen
RAW=$GEN/raw
rm -rf "$GEN"
make -j8 BUILD="$GEN" PGO=0 CXXFLAGS="-std=c++20 -O3 -flto -g -fPIC -fprofile-instr-generate -fprofile-update=${ORRERY_PGO_UPDATE:-atomic} -Wno-unused-parameter" \
    LIBLDFLAGS=-fprofile-instr-generate "$GEN/liborrery.dylib" >/dev/null
mkdir -p "$RAW"
# the experts op (256 tokens) and a decode_matmul (x_proj): one run each from a booted chip, with
# the tile batches and without (ORRERY_TILE_BATCH=0: the engine's form on a chip with a dispatcher, Sim::tile_batch_off)
for tn in ${ORRERY_PGO_TIMINGS-default}; do
TN=$tn; [ "$tn" = default ] && TN=
for tb in 1 0; do
for t in moe_experts_256 decode_matmul_x_proj; do
    ORRERY_TIMING=$TN ORRERY_TILE_BATCH=$tb LLVM_PROFILE_FILE="$RAW/%p.profraw" ORRERY_LIB="$PWD/$GEN/liborrery.dylib" PYTHONPATH=.. "$PY" -c "
import sys
from orrery import cache, launch
from orrery.bundle import Bundle
b = Bundle.load(sys.argv[1])
r = launch.run_program(b, b.programs[0], cache.default_timing())
print(sys.argv[1], r.cycles, 'cycles')
" "$B/$t"
done
done
done
# a multi-chip step's first enqueues through the dispatcher on 2 threads (tools/orrery_step.py, as a whole step runs):
# the system's paths (System::run_chip / run_async, the workers, the Ethernet links, the dispatcher, launch_next)
# get counts too; without them those count 0 and clang optimizes them as cold. Left out when ORRERY_PGO_STEP is unset.
STEP=${ORRERY_PGO_STEP-}
if [ -n "$STEP" ]; then
for tn in ${ORRERY_PGO_TIMINGS-default}; do
    TN=$tn; X=; EV=(); [ "$tn" = default ] && TN=
    env ${EV[@]+"${EV[@]}"} ORRERY_TIMING=$TN ORRERY_THP=0 LLVM_PROFILE_FILE="$RAW/%p.profraw" ORRERY_LIB="$PWD/$GEN/liborrery.dylib" PYTHONPATH=.. "$PY" ../tools/orrery_step.py \
        "$STEP" --count ${ORRERY_PGO_STEP_COUNT:-8} --threads 2 --keep-payload --skip-unsupported --fill-logits $X | grep -E "^(ran|step):"
    OPS=${ORRERY_PGO_OPS-}
    if [ -n "$OPS" ]; then
    env ${EV[@]+"${EV[@]}"} ORRERY_TIMING=$TN ORRERY_THP=0 LLVM_PROFILE_FILE="$RAW/%p.profraw" ORRERY_LIB="$PWD/$GEN/liborrery.dylib" PYTHONPATH=.. "$PY" \
        ../tools/orrery_step.py "$STEP" --chips "${OPS%%:*}" --count "${OPS##*:}" --threads 2 --keep-payload --skip-unsupported \
        --fill-logits $X | grep -E "^(ran|step):"
    fi
done
fi
xcrun llvm-profdata merge --text -o pgo/orrery.proftext "$RAW"/*.profraw
echo "pgo/orrery.proftext: $(wc -c < pgo/orrery.proftext) bytes"
