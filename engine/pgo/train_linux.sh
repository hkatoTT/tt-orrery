#!/bin/bash
# pgo/train.sh for Linux with clang (the Makefile's PGO there, pgo/orrery_linux.proftext): builds the library with
# counters (build/pgo-gen), runs the same captured programs on it, merges the counts as text. Run from engine/.
#   CXX           clang of the build (default clang++-20); its llvm-profdata merges (clang++-20 -> llvm-profdata-20)
#   ORRERY_BUNDLES  the capture bundles' directory (default: ../examples/captures, the example captures)
#   ORRERY_PGO_TIMINGS the timings trained, each an ORRERY_TIMING name or file (default "default": the default set;
#                 a timing left out gets no counts on the core paths only it takes, which are then optimized as cold)
#   ORRERY_PGO_STEP a multi-chip step capture whose first enqueues are run too (default: none; unset or empty: none),
#                 ORRERY_PGO_STEP_COUNT how many (default 60: a captured decode step's first 60 enqueues carry counts
#                 more like a whole step's than the one-chip programs' and the first 8's)
#   ORRERY_PGO_DROP the functions whose records are left out of the profile (a regex on the record's name; default the
#                 cores' block loop: run_step_one|exec_block|post_cls; empty: none; they then compile as unprofiled,
#                 the code's own [[likely]]). With their records the x86 build ran 5 % slower; most of that was
#                 the plain counters' broken counts (ORRERY_PGO_UPDATE below), but with atomic counters the records are
#                 still worth nothing on the defaults (4 x 80 of a captured decode step: +-0.5 %; another step: -0.4 /
#                 -0.8 %) and cost 2 to 3 % on an older timing set (4 x 80, 1 thread: every pair slower than without
#                 them). Why that loop compiles worse with its profile is not known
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
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-clang++-20}
PROF=$(echo "$(basename "$CXX")" | sed 's/clang++/llvm-profdata/')
B=${ORRERY_BUNDLES:-../examples/captures}
PY=${PYTHON:-python3}
GEN=build/pgo-gen
RAW=$GEN/raw
rm -rf "$GEN"
make -j8 CXX="$CXX" BUILD="$GEN" PGO=0 CXXFLAGS="-std=c++20 -O3 -flto -g -fPIC -fprofile-instr-generate -fprofile-update=${ORRERY_PGO_UPDATE:-atomic} -Wno-unused-parameter" \
    LIBLDFLAGS=-fprofile-instr-generate "$GEN/liborrery.so" >/dev/null
mkdir -p "$RAW"
# (with the tile batches and without, ORRERY_TILE_BATCH=0: as pgo/train.sh)
for tn in ${ORRERY_PGO_TIMINGS-default}; do
TN=$tn; [ "$tn" = default ] && TN=
for tb in 1 0; do
for t in moe_experts_256 decode_matmul_x_proj; do
    ORRERY_TIMING=$TN ORRERY_TILE_BATCH=$tb LLVM_PROFILE_FILE="$RAW/%p.profraw" ORRERY_LIB="$PWD/$GEN/liborrery.so" PYTHONPATH=.. "$PY" -c "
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
    env ${EV[@]+"${EV[@]}"} ORRERY_TIMING=$TN ORRERY_THP=0 LLVM_PROFILE_FILE="$RAW/%p.profraw" ORRERY_LIB="$PWD/$GEN/liborrery.so" PYTHONPATH=.. "$PY" ../tools/orrery_step.py \
        "$STEP" --count ${ORRERY_PGO_STEP_COUNT:-60} --threads 2 --keep-payload --skip-unsupported --fill-logits $X | grep -E "^(ran|step):"
    OPS=${ORRERY_PGO_OPS-}
    if [ -n "$OPS" ]; then
    env ${EV[@]+"${EV[@]}"} ORRERY_TIMING=$TN ORRERY_THP=0 LLVM_PROFILE_FILE="$RAW/%p.profraw" ORRERY_LIB="$PWD/$GEN/liborrery.so" PYTHONPATH=.. "$PY" \
        ../tools/orrery_step.py "$STEP" --chips "${OPS%%:*}" --count "${OPS##*:}" --threads 2 --keep-payload --skip-unsupported \
        --fill-logits $X | grep -E "^(ran|step):"
    fi
done
fi
"$PROF" merge --text -o pgo/orrery_linux.proftext "$RAW"/*.profraw
DROP=${ORRERY_PGO_DROP-run_step_one|exec_block|post_cls}
if [ -n "$DROP" ]; then
"$PY" - pgo/orrery_linux.proftext "$DROP" <<'EOF'
import re, sys
p, rx = sys.argv[1], re.compile(sys.argv[2])
lines, out, i, n = open(p).read().split("\n"), [], 0, 0
while i < len(lines):  # (a record: its name, "# Func Hash:", the hash, "# Num Counters:", n, "# Counter Values:", ...)
    if lines[i] and lines[i][0] not in "#:" and i + 1 < len(lines) and lines[i + 1].startswith("# Func Hash"):
        j = i + 6 + int(lines[i + 4])
        while j < len(lines) and lines[j].strip():
            j += 1
        if rx.search(lines[i]):
            n += 1
        else:
            out += lines[i:j] + [""]
        i = j + 1
    else:
        out.append(lines[i])
        i += 1
open(p, "w").write("\n".join(out))
print(f"ORRERY_PGO_DROP: left out {n} functions' records")
EOF
fi
echo "pgo/orrery_linux.proftext: $(wc -c < pgo/orrery_linux.proftext) bytes"
