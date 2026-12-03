#!/usr/bin/env bash
# verify.sh -- prove star-sandbox still works by driving the real App headless.
#
# usage: verify.sh [--quick|--full] [--numba|--no-numba|--both] [--out DIR] [--repo DIR] [--perf]
#   --quick (default)  doctor; per kernel path: smoke 20 s, 19 functional flows + golden,
#                      scenario events + golden, screenshots; then numba-vs-numpy comparison.
#   --full             same, smoke 120 s, plus an x11 smoke under xvfb-run (if installed,
#                      30 s, numba path) and the pytest suite (serial).
#   --both (default) | --numba | --no-numba   which kernel paths (numba on; STARSANDBOX_NO_NUMBA=1)
#   --out DIR          evidence dir (default $VERIFY_OUT, else /tmp/star-sandbox-verify/<timestamp>)
#   --repo DIR         tree under test (default: git toplevel containing this script)
#   --perf             also a tiny perf sample (perf.py --quick --runs 1 --ns 15); never default
# env: VERIFY_PY (python), SMOKE_SECONDS (override smoke length), STEP_TIMEOUT (per step, 600 s)
# Exit 0 only if every check PASSed (SKIP rows are listed, and only arise for xvfb missing).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODE=quick; PATHS=both; OUT=${VERIFY_OUT:-}; REPO=""; PERF=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE=quick ;;
    --full) MODE=full ;;
    --numba) PATHS=numba ;;
    --no-numba) PATHS=numpy ;;
    --both) PATHS=both ;;
    --out) OUT=$2; shift ;;
    --repo) REPO=$2; shift ;;
    --perf) PERF=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "verify.sh: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$REPO" ] || REPO=$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null) || { echo "verify.sh: no --repo and not in git" >&2; exit 2; }
REPO=$(cd "$REPO" && pwd)
OUT=${OUT:-/tmp/star-sandbox-verify/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT/logs" && OUT=$(cd "$OUT" && pwd)
if [ -n "${VERIFY_PY:-}" ]; then PY=$VERIFY_PY
elif [ -x "$REPO/.venv/bin/python" ]; then PY=$REPO/.venv/bin/python
else PY=$(command -v python3); fi
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONUNBUFFERED=1
unset STARSANDBOX_NO_NUMBA
if [ "$MODE" = full ]; then SMOKE=${SMOKE_SECONDS:-120}; else SMOKE=${SMOKE_SECONDS:-20}; fi
# Per-step ceiling: a step that never returns (a hang on quit, say) is a FAIL, not a stuck run.
STEP_TIMEOUT=${STEP_TIMEOUT:-600}
case "$PATHS" in both) PLIST="numba numpy" ;; *) PLIST=$PATHS ;; esac

RES="$OUT/results.tsv"; : > "$RES"; : > "$OUT/pids"
echo "verify: mode=$MODE paths=$PLIST repo=$REPO py=$PY out=$OUT"
T_ALL=$(date +%s.%N)
cleanup() { "$HERE/cleanup.sh" "$OUT" >/dev/null 2>&1; }
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

# run_step NAME PATH LOG -- cmd...   (cmd runs in the background so its pid is recorded)
run_step() {
  local name=$1 path=$2 log=$3; shift 4
  local t0 t1 rc
  t0=$(date +%s.%N)
  timeout --kill-after=10 "$STEP_TIMEOUT" "$@" > "$log" 2>&1 &
  local pid=$!
  echo "$pid" >> "$OUT/pids"
  wait "$pid"; rc=$?
  t1=$(date +%s.%N)
  local st=PASS; [ $rc -eq 0 ] || st=FAIL
  [ $rc -eq 124 ] || [ $rc -eq 137 ] && echo "TIMEOUT: step exceeded ${STEP_TIMEOUT}s (rc $rc)" >> "$log"
  local secs; secs=$(awk "BEGIN{printf \"%.1f\", $t1-$t0}")
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$path" "$st" "$secs" "${log#$OUT/}" >> "$RES"
  printf '  %-18s %-6s %-4s %6ss  %s\n' "$name" "$path" "$st" "$secs" "$(tail -n 1 "$log" | cut -c1-90)"
}
skip_step() { printf '%s\t%s\tSKIP\t0\t%s\n' "$1" "$2" "$3" >> "$RES"; printf '  %-18s %-6s SKIP  %s\n' "$1" "$2" "$3"; }

saves_fp() { if [ -d "$REPO/saves" ]; then find "$REPO/saves" -type f -printf '%P %s %T@\n' | sort | sha1sum | cut -c1-12; else echo absent; fi; }
SAVES_BEFORE=$(saves_fp)

run_step doctor - "$OUT/logs/doctor.log" -- "$PY" "$HERE/doctor.py" --repo "$REPO" --out "$OUT/doctor.json"

for P in $PLIST; do
  D="$OUT/$P"; mkdir -p "$D"
  if [ "$P" = numpy ]; then ENVP="env STARSANDBOX_NO_NUMBA=1"; else ENVP="env"; fi
  echo "== kernel path: $P"
  run_step smoke "$P" "$OUT/logs/smoke_$P.log" -- $ENVP "$PY" "$HERE/smoke.py" --repo "$REPO" \
    --out "$D/smoke.json" --saves "$D/smoke_saves" --driver dummy --seconds "$SMOKE"
  run_step functional "$P" "$OUT/logs/functional_$P.log" -- $ENVP "$PY" "$HERE/functional.py" \
    --repo "$REPO" --out "$D/functional.json" --saves "$D/saves"
  run_step golden-functional "$P" "$OUT/logs/golden_functional_$P.log" -- "$PY" "$HERE/golden.py" \
    check "$D/functional.json" --out "$D/golden_functional.json"
  run_step events+golden "$P" "$OUT/logs/events_$P.log" -- $ENVP "$PY" "$HERE/events.py" \
    --repo "$REPO" --out "$D/events.json" --golden "$HERE/golden/events.json"
  run_step screens "$P" "$OUT/logs/screens_$P.log" -- $ENVP "$PY" "$HERE/screens.py" \
    --repo "$REPO" --outdir "$D/screens"
done

if [ "$PATHS" = both ]; then
  echo "== numba vs numpy"
  C="$OUT/compare"; mkdir -p "$C"
  run_step cmp-functional both "$OUT/logs/cmp_functional.log" -- "$PY" "$HERE/funccmp.py" \
    "$OUT/numba/functional.json" "$OUT/numpy/functional.json" --rtol 1e-9 --out "$C/funccmp.json"
  run_step cmp-events both "$OUT/logs/cmp_events.log" -- "$PY" "$HERE/eventscmp.py" \
    "$OUT/numba/events.json" "$OUT/numpy/events.json"
  run_step cmp-screens both "$OUT/logs/cmp_screens.log" -- "$PY" "$HERE/screendiff.py" \
    "$OUT/numba/screens" "$OUT/numpy/screens" --diffdir "$C/screen_diffs" --out "$C/screendiff.json"
fi

if [ "$MODE" = full ]; then
  echo "== full extras"
  if command -v xvfb-run >/dev/null 2>&1; then
    run_step smoke-xvfb numba "$OUT/logs/smoke_xvfb.log" -- env SDL_VIDEODRIVER=x11 xvfb-run -a \
      -s "-screen 0 1280x800x24" "$PY" "$HERE/smoke.py" --repo "$REPO" --out "$OUT/numba/smoke_xvfb.json" \
      --saves "$OUT/numba/smoke_xvfb_saves" --driver xvfb --seconds 30
  else
    skip_step smoke-xvfb numba "xvfb-run not installed"
  fi
  run_step pytest - "$OUT/logs/pytest.log" -- "$HERE/pytest.sh" "$REPO" "$PY"
fi

if [ "$PERF" = 1 ]; then
  run_step perf numba "$OUT/logs/perf.log" -- "$PY" "$HERE/perf.py" --repo "$REPO" --out "$OUT/perf.json" \
    --runs 1 --quick --ns 15
fi

SAVES_AFTER=$(saves_fp)
if [ "$SAVES_BEFORE" = "$SAVES_AFTER" ]; then
  printf 'repo-saves-untouched\t-\tPASS\t0\tsaves/ fingerprint %s\n' "$SAVES_AFTER" >> "$RES"
else
  printf 'repo-saves-untouched\t-\tFAIL\t0\tsaves/ changed %s -> %s\n' "$SAVES_BEFORE" "$SAVES_AFTER" >> "$RES"
fi
T_END=$(date +%s.%N)
"$PY" "$HERE/summary.py" "$OUT" --mode "$MODE" --paths "$PLIST" --repo "$REPO" \
  --wall "$(awk "BEGIN{printf \"%.1f\", $T_END-$T_ALL}")"
