#!/bin/bash
# One calibration bench as one device job (calib/device/README.md): put the bench into the tree, the watcher arm, the
# timed arm(s) (optionally with the orrery capture of the same binaries), take the bench out again.
#
#   ORRERY_CALIB_TREE=<tt-metal tree> ORRERY_CALIB_OUT=<dir> bash calib/device/run_bench.sh <bench> [<bench> ..]
#
# The environment (set it before, or name a script to source in ORRERY_CALIB_ENV):
#   ORRERY_CALIB_TREE     the tt-metal tree (built; python_env); the benches go to $ORRERY_CALIB_TREE/$ORRERY_CALIB_DIR
#   ORRERY_CALIB_DIR      tests/orrery_calib (default)
#   ORRERY_CALIB_OUT      the answers: $ORRERY_CALIB_OUT/<bench>/ (the JSONs, logs); timed run i's capture in <bench>/capture<i>/dump
#   ORRERY_CALIB_ENV      a script that sets the tree's environment (venv, PYTHONPATH, TT_METAL_HOME, mesh descriptor ..);
#                       it is sourced with ORRERY_CALIB_TREE exported
#   ORRERY_CALIB_PYTEST   the pytest command (default "python3 -m pytest"; through MPI, e.g. "mpirun -np 1 --bind-to none
#                       --tag-output --wdir $TT_METAL_HOME python3 -m pytest")
#   ORRERY_CALIB_PY       the python that runs install.py and reads benches.json (default python3)
#   ORRERY_CALIB_CAPTURE  timed (default): dump the timed arm's programs for orrery (a tt-metal tree with the program dump
#                       patch, capture/tt-metal/program-dump.patch: TT_METAL_PROGRAM_DUMP), no extra device time;
#                       none: no capture
#   ORRERY_CALIB_WATCHER  1 (default): the watcher arm first, and no timed arm unless it is clean
#   the mesh: ORRERY_CALIB_MESH / _FABRIC / _PAYLOAD / _L1_SMALL / _WORKER_L1 / _TRACE_MB (files/calib_common.py)
# Exit 0 unless a device timeout or a failed install / removal (a job runner can stop on a non-zero exit).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${ORRERY_CALIB_TREE:?the tt-metal tree}"; : "${ORRERY_CALIB_OUT:?the output dir}"
DIR=${ORRERY_CALIB_DIR:-tests/orrery_calib}
[ -n "${ORRERY_CALIB_ENV:-}" ] && { export ORRERY_CALIB_TREE; source "$ORRERY_CALIB_ENV"; }
export TT_METAL_HOME=${TT_METAL_HOME:-$ORRERY_CALIB_TREE} PYTHONPATH=${PYTHONPATH:-$ORRERY_CALIB_TREE}
export ORRERY_DEVICE_TEST=1 ORRERY_CALIB_OUT
PYTEST=${ORRERY_CALIB_PYTEST:-python3 -m pytest}
CAPTURE=${ORRERY_CALIB_CAPTURE:-timed}
PY=${ORRERY_CALIB_PY:-python3}
NAMES=$(IFS=,; echo "$*")
spec() { $PY - "$HERE/benches.json" "$1" "$2" "${3:-}" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))["benches"][sys.argv[2]]
what, arg = sys.argv[3], sys.argv[4]
if what == "node": print(s["node"])
elif what == "watcher": print(" ".join(f"{k}={v}" for k, v in s.get("watcher", {}).items()))
elif what == "ntimed": print(len(s["timed"]))
elif what == "timed": print(" ".join(f"{k}={v}" for k, v in s["timed"][int(arg)].items()))
elif what == "profiler": print(1 if s.get("profiler") else 0)
elif what == "cmatch": print(s.get("capture", {}).get("match", ""))
elif what == "cmax": print(s.get("capture", {}).get("max", 8))
EOF
}
cd "$ORRERY_CALIB_TREE" || exit 1
$PY "$HERE/install.py" "$ORRERY_CALIB_TREE" --dir "$DIR" --benches "$NAMES" || { echo "INSTALL FAILED"; exit 1; }
trap '$PY "$HERE/install.py" "$ORRERY_CALIB_TREE" --dir "$DIR" --remove || echo "REMOVE FAILED: $ORRERY_CALIB_TREE/$DIR"' EXIT
clean() { sed "s/^\[1,0\]<std...>: //"; }
timeout_in() { grep -a -q -E "TIMEOUT|Timeout detected|device timeout|potential hang" "$1"; }
unset_all() { unset TT_METAL_WATCHER TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_CPP_POST_PROCESS TTNN_OP_PROFILER \
  TT_METAL_PROFILER_DIR TT_METAL_PROGRAM_DUMP TT_METAL_PROGRAM_DUMP_MATCH TT_METAL_PROGRAM_DUMP_MAX; }
rc=0
for B in "$@"; do
  O=$ORRERY_CALIB_OUT/$B; mkdir -p "$O"
  NODE=$DIR/$(spec "$B" node)
  echo "== $B: $NODE (tree $(git -C "$ORRERY_CALIB_TREE" log --oneline -1 2>/dev/null | cut -c1-50))"
  if [ "${ORRERY_CALIB_WATCHER:-1}" = 1 ]; then
    W=$O/w.log
    (unset_all; export TT_METAL_OPERATION_TIMEOUT_SECONDS=30 ORRERY_CALIB_OUT=$O/arm_w
     mkdir -p "$O/arm_w"
     export TT_METAL_WATCHER=1 TT_METAL_WATCHER_DISABLE_ETH=1 TT_METAL_WATCHER_DISABLE_ASSERT=1 TT_METAL_WATCHER_NOINLINE=1
     for kv in $(spec "$B" watcher); do export "$kv"; done
     $PYTEST "$NODE" -s) > "$W" 2>&1
    if timeout_in "$W"; then echo "$B: a device timeout in the watcher arm"; gzip -f "$W"; exit 1; fi
    OTHER=$(grep -a -i "watcher" "$W" | grep -a -v "g++ compile cmd:\|Watcher log file:\|Watcher server initialized\|Watcher thread stopped watching" | grep -a -c .)
    PASS=$(grep -a -c " passed" "$W"); TB=$(grep -a -c "Traceback\|SOFT-FAIL" "$W")
    echo "$B watcher arm: passed $PASS, other watcher lines $OTHER, tracebacks $TB"
    gzip -f "$W"
    if [ "$PASS" -lt 1 ] || [ "$OTHER" != 0 ] || [ "$TB" != 0 ]; then
      echo "GUARD STOP $B: the watcher arm is not clean ($W.gz): no timed arm"; rc=0; continue; fi
  fi
  N=$(spec "$B" ntimed)
  for i in $(seq 0 $((N - 1))); do
    R=$O/run$i.log
    (unset_all; export TT_METAL_OPERATION_TIMEOUT_SECONDS=30 ORRERY_CALIB_OUT=$O
     for kv in $(spec "$B" timed "$i"); do export "${kv//\{out\}/$O}"; done
     if [ "$(spec "$B" profiler)" = 1 ]; then
       mkdir -p "$O/prof"; export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 TTNN_OP_PROFILER=1
       export TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 TT_METAL_PROFILER_DIR=$O/prof; fi
     M=$(spec "$B" cmatch)
     if [ "$CAPTURE" = timed ] && [ -n "$M" ]; then
       # (tt-metal's program dump, TT_METAL_PROGRAM_DUMP*)
       mkdir -p "$O/capture$i/dump"; export TT_METAL_PROGRAM_DUMP=$O/capture$i/dump TT_METAL_PROGRAM_DUMP_MATCH=$M TT_METAL_PROGRAM_DUMP_MAX=$(spec "$B" cmax); fi
     $PYTEST "$NODE" -s) > "$R" 2>&1
    grep -a -E "RESULT|passed|failed|Traceback|TIMEOUT" "$R" | grep -a -v "pragma message\|note:\|g++ compile cmd:" | clean | cut -c1-200 | head -8
    if timeout_in "$R"; then echo "$B: a device timeout in timed run $i"; gzip -f "$R"; exit 1; fi
    gzip -f "$R"
  done
  if [ "$(spec "$B" profiler)" = 1 ]; then
    F=$(find "$O/prof" -name profile_log_device.csv 2>/dev/null | head -1)
    [ -n "$F" ] && { head -2 "$F"; grep -a -E ",(BRISC|NCRISC)-KERNEL," "$F"; } | gzip > "$O/kernel-all.csv.gz"
    find "$O/prof" -mindepth 1 -maxdepth 1 ! -name "*.csv.gz" -exec rm -rf {} +
  fi
  echo "RESULT $B: $(ls "$O" | grep -v -E '\.log\.gz$|^prof$|^capture[0-9]+$|^arm_w$' | tr '\n' ' ')$(for c in "$O"/capture*/dump; do [ -d "$c" ] && echo -n "; $(basename "$(dirname "$c")") $(ls "$c" | grep -c '^program_') programs"; done)"
done
exit $rc
