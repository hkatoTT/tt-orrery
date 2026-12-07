#!/bin/bash
# Whether the PGO profile's counts are consistent: per source file, clang's own code with the profile (no LLVM
# passes) and the branches whose weights look like an underflowed count. Clang computes some branches' counts as a
# difference (the left side of a || is "the count reaching it minus the right side's"); when the profile breaks the
# flow (a counter below one it must be at least), the difference goes below zero, wraps in 64 bits, and the branch
# gets the weights (2^32 - 1 : 1): BFI then sees the code behind it as never reached and optimizes it as cold. That
# is what made the cores' block loop (run_step_one) slower with its records on Linux: its first test, k >= max, looked
# always true. A profile trained with plain counters on 2 threads (orrery_step.py
# --threads 2) loses some increments and gives such weights; pgo/train.sh and train_linux.sh count atomically
# (-fprofile-update=atomic, ORRERY_PGO_UPDATE). Run from engine/ after a build (it reads build/orrery.profdata, or
# PD=<file>: another profile's merge).
#   bash pgo/weights.sh          the functions with such a branch (how many), each file's count
#   MAX=N bash pgo/weights.sh    and exits 1 when more than N functions have one
# Values are never touched (nothing runs on the simulator). A few can be clang's own (a ?: inside a branch's
# condition), not the profile's: the default MAX allows them.
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-$( [ "$(uname)" = Darwin ] && echo c++ || echo clang++-20 )}
PD=${PD:-build/orrery.profdata}
[ -f "$PD" ] || { echo "no $PD: build first (make)"; exit 1; }
O=build/pgo-weights
rm -rf "$O" && mkdir -p "$O"
for f in src/*.cpp; do
    "$CXX" -std=c++20 -O3 -g0 -fPIC -Wno-unused-parameter -fprofile-instr-use="$PD" -Wno-profile-instr-out-of-date \
        -Wno-profile-instr-unprofiled -Wno-profile-instr-missing -Isrc -Ibuild/gen/bh -S -emit-llvm \
        -Xclang -disable-llvm-passes -o "$O/$(basename "$f" .cpp).ll" "$f" &
done
wait
python3 - "$O" "${MAX:-3}" <<'EOF'
import glob, re, subprocess, sys
rows = []
for p in sorted(glob.glob(sys.argv[1] + "/*.ll")):
    t = open(p).read()
    md = dict(re.findall(r"\n(![0-9]+) = (?:distinct )?(![^\n]*)", t))
    bad = set()
    for k, v in md.items():
        m = re.match(r'!\{!"branch_weights",(.*)\}', v)
        if m and any((int(x) & 0xffffffff) >= 2**32 - 300 for x in re.findall(r"i32 (-?\d+)", m.group(1))):
            bad.add(k)
    for fm in re.finditer(r"\ndefine [^\n]*?@([^\s(]+)\([^\n]*\{\n(.*?)\n\}\n", t, re.S):
        n = sum(1 for r in re.findall(r"!prof (![0-9]+)", fm.group(2)) if r in bad)
        if n:
            rows.append((p.split("/")[-1][:-3], n, fm.group(1)))
names = subprocess.run(["c++filt"], input="\n".join(r[2] for r in rows), capture_output=True,
                       text=True).stdout.split("\n")
print(f"{len(rows)} functions with a branch weight of an underflowed count (file, branches, function):")
for (f, n, _), d in zip(rows, names):
    print(f"  {f:8s} {n:3d}  {d[:110]}")
if len(rows) > int(sys.argv[2]):
    print(f"PGO COUNTS: {len(rows)} functions (more than {sys.argv[2]}): the profile breaks the flow (counters lost "
          f"increments?): retrain with atomic counters (pgo/train.sh, ORRERY_PGO_UPDATE=atomic)")
    sys.exit(1)
EOF
