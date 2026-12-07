#!/bin/bash
# How stale the PGO profile is for this code: per source file, how many functions' control flow no longer matches
# the profile (clang then compiles them without it: as if cold, less inlined). Run from engine/ after a build (it reads
# build/orrery.profdata, the Makefile's merge of pgo/orrery.proftext, or pgo/orrery_linux.proftext on Linux).
#   bash pgo/stale.sh            the counts (a file with none is not listed)
#   NAMES=1 bash pgo/stale.sh    also the functions: builds the library with counters (build/pgo-stale, about a
#                                minute), loads it once (no program run: every function's record is written with its
#                                hash) and lists those whose hash differs from the profile's, with their count there
#   NAMES=1 HOT=N bash pgo/stale.sh   and exits 1 when one of them has a count of N or more there (checks/verify.sh:
#                                a hot function that lost its profile)
# Values are never touched (nothing runs on the simulator). A function changed on purpose loses its profile until
# pgo/train.sh (train_linux.sh) is run again; a test added to a hot function's body costs that too (tests of
# tt_dest_raw made run_thread and tt_execute lose theirs: +2.5 % host instructions on a chip's step with the model
# off), so such tests go into a small inline function the hot one calls.
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-$( [ "$(uname)" = Darwin ] && echo c++ || echo clang++-20 )}
PD=build/orrery.profdata
[ -f "$PD" ] || { echo "no $PD: build first (make)"; exit 1; }
for f in src/*.cpp; do
    r=$("$CXX" -std=c++20 -O1 -g0 -fPIC -Wno-unused-parameter -fprofile-instr-use="$PD" -Wprofile-instr-out-of-date \
        -Isrc -Ibuild/gen/bh -S -o /dev/null "$f" 2>&1 | grep -oE "of [0-9]+ functions, [0-9]+ (has|have)" || true)
    [ -n "$r" ] && echo "$f: $r mismatched data (ignored)"
done
[ "${NAMES:-0}" = 1 ] || exit 0
TEXT=pgo/orrery.proftext; [ "$(uname)" = Darwin ] || TEXT=pgo/orrery_linux.proftext
GEN=build/pgo-stale
EXT=$( [ "$(uname)" = Darwin ] && echo dylib || echo so )
TOOL=$( [ "$(uname)" = Darwin ] && echo "xcrun llvm-profdata" || echo "$(basename "$CXX" | sed 's/clang++/llvm-profdata/')" )
make -j8 CXX="$CXX" BUILD="$GEN" PGO=0 CXXFLAGS="-std=c++20 -O1 -fPIC -fprofile-instr-generate -Wno-unused-parameter" \
    LIBLDFLAGS=-fprofile-instr-generate "$GEN/liborrery.$EXT" >/dev/null
rm -f "$GEN"/*.profraw
LLVM_PROFILE_FILE="$GEN/%p.profraw" python3 -c "import ctypes, sys; ctypes.CDLL(sys.argv[1])" "$GEN/liborrery.$EXT"
$TOOL merge -text -o "$GEN/now.proftext" "$GEN"/*.profraw
python3 - "$TEXT" "$GEN/now.proftext" "${HOT:-0}" <<'EOF'
import subprocess, sys
def load(p):
    lines, d, i = open(p).read().split("\n"), {}, 0
    while i + 4 < len(lines):
        if lines[i] and lines[i][0] not in "#:" and lines[i + 1].startswith("# Func Hash"):
            n = int(lines[i + 4])
            d[lines[i]] = (lines[i + 2], sum(int(x) for x in lines[i + 6:i + 6 + n] if x.strip().isdigit()))
            i += 6 + n
        else:
            i += 1
    return d
old, now = load(sys.argv[1]), load(sys.argv[2])
rows = sorted(((old[k][1], k) for k in old if k in now and old[k][0] != now[k][0]), reverse=True)
names = subprocess.run(["c++filt"], input="\n".join(k.split(":")[-1] for _, k in rows), capture_output=True,
                       text=True).stdout.split("\n")
print(f"{len(rows)} functions whose control flow changed since the profile (its count there, the hottest first):")
for (c, _), n in zip(rows, names):
    print(f"  {c:>14,}  {n[:110]}")
hot = int(sys.argv[3])
if hot and rows and rows[0][0] >= hot:
    print(f"PGO STALE: {sum(c >= hot for c, _ in rows)} function(s) with a count of {hot:,} or more lost their profile "
          f"(move the new tests into a small inline function the hot one calls, or retrain: pgo/train.sh)")
    sys.exit(1)
EOF
