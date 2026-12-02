#!/usr/bin/env bash
# cleanup.sh OUT -- stop processes a verify.sh run started, and nothing else.
#
# verify.sh appends the pid of every step it launches to OUT/pids (a `timeout` wrapper whose
# command line names this scripts dir).  For each such pid still alive -- re-checked against
# /proc/<pid>/cmdline, so a recycled pid is never touched -- the whole descendant tree
# (python driver, xvfb-run, its Xvfb, pytest) gets SIGTERM, then SIGKILL after 2 s.
# Evidence in OUT is never deleted.  Safe to run twice; verify.sh runs it on exit.
set -u
OUT=${1:?usage: cleanup.sh OUT}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$OUT/pids" ] || { echo "cleanup: no $OUT/pids"; exit 0; }
ours() { [ -r "/proc/$1/cmdline" ] && tr '\0' ' ' < "/proc/$1/cmdline" | grep -q -- "$HERE"; }
tree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do tree "$c"; done; echo "$1"; }
targets=""
for pid in $(cat "$OUT/pids"); do
  ours "$pid" && targets="$targets $(tree "$pid")"
done
n=0
for p in $targets; do kill -TERM "$p" 2>/dev/null && n=$((n + 1)); done
if [ $n -gt 0 ]; then
  sleep 2
  for p in $targets; do kill -KILL "$p" 2>/dev/null; done
fi
echo "cleanup: signalled $n process(es) started by $OUT; evidence kept in $OUT"
