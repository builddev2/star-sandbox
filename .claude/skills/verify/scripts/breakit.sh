#!/usr/bin/env bash
# breakit.sh -- prove verify.sh catches real breakage.  Never touches the real tree.
#
# usage: breakit.sh [--repo DIR] [--out DIR] [--only name1,name2]
# For "clean" and each mutation below: copy the repo (minus .git and saves/, keeping
# src/__pycache__ so numba's cache is reused) into OUT/<name>/tree, apply the edit there,
# run `verify.sh --quick --repo <copy>`, and record which checks FAILed.
# Expected: clean -> PASS, every mutation -> FAIL.  Exit 0 only if all expectations hold.
# env: VERIFY_PY as for verify.sh.  ~90 s per case on an idle 8-core box.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=""; OUT=""; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --repo) REPO=$2; shift ;;
    --out) OUT=$2; shift ;;
    --only) ONLY=$2; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "breakit.sh: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$REPO" ] || REPO=$(git -C "$HERE" rev-parse --show-toplevel)
REPO=$(cd "$REPO" && pwd)
OUT=${OUT:-/tmp/star-sandbox-breakit/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
if [ -n "${VERIFY_PY:-}" ]; then PY=$VERIFY_PY
elif [ -x "$REPO/.venv/bin/python" ]; then PY=$REPO/.venv/bin/python
else PY=$(command -v python3); fi
export VERIFY_PY=$PY

# ---- the mutation table: name | file | exact old text | new text   (\n = newline) ----------
# Each old text must occur exactly once in the file, or the case is an ERROR (source moved:
# re-read it and update the row).  Add a row to add a mutation.
MUTATIONS=(
# (1) tool flow: the Del/Backspace key path stops deleting the selected body
"tool-del-key-noop|src/app/input.py|elif key in (pygame.K_DELETE, pygame.K_BACKSPACE):\n        state.delete_selected()|elif key in (pygame.K_DELETE, pygame.K_BACKSPACE):\n        pass"
# (2) collision path: an impact that should accrete (merge) is resolved as a graze instead
"collision-no-accrete|src/collisions.py|        return DISRUPT\n    return ACCRETE\n|        return DISRUPT\n    return GRAZE\n"
# (3) numba-only: the compiled gravity kernel scales every acceleration by 1+1e-6; the numpy
#     twin (src/integrator.py) is untouched, so only the two paths' agreement can see it
"numba-gravity-skew|src/_jitkernels.py|        out[i, 0] *= g\n        out[i, 1] *= g\n|        out[i, 0] *= g * 1.000001\n        out[i, 1] *= g * 1.000001\n"
# (4) save/load: a body's look (its surface art) is dropped on save; from_data treats a missing
#     look as None, so the file still loads -- Jupiter just comes back as a generic gas giant
"save-drops-look|src/save.py|            \"look\": b.look,\n|"
)

copy_tree() {  # copy_tree DEST
  mkdir -p "$1"
  tar -C "$REPO" --exclude=./.git --exclude=./saves --exclude=./.pytest_cache \
      --exclude=./.hypothesis --exclude=./.venv -cf - . | tar -C "$1" -xpf -
}

apply_mutation() {  # apply_mutation TREE FILE OLD NEW
  "$PY" - "$@" <<'PYEOF'
import sys
tree, rel, old, new = sys.argv[1:5]
old, new = old.replace("\\n", "\n"), new.replace("\\n", "\n")
path = tree + "/" + rel
s = open(path).read()
n = s.count(old)
if n != 1:
    sys.exit("pattern occurs %d times in %s (want 1): %r" % (n, rel, old[:80]))
open(path, "w").write(s.replace(old, new))
print("applied to", rel)
PYEOF
}

TABLE="$OUT/breakit.tsv"; : > "$TABLE"
overall=0
run_case() {  # run_case NAME EXPECT [FILE OLD NEW]
  local name=$1 expect=$2; shift 2
  if [ -n "$ONLY" ] && [[ ",$ONLY," != *",$name,"* ]]; then return; fi
  local dir="$OUT/$name"; rm -rf "$dir"; mkdir -p "$dir"
  copy_tree "$dir/tree"
  if [ $# -gt 0 ]; then
    if ! apply_mutation "$dir/tree" "$@" > "$dir/apply.log" 2>&1; then
      printf '%s\t%s\tERROR\t-\t%s\n' "$name" "$expect" "$(tail -1 "$dir/apply.log")" >> "$TABLE"
      echo "== $name: ERROR applying mutation: $(tail -1 "$dir/apply.log")"; overall=1; return
    fi
    ( cd "$dir/tree" && diff -u "$REPO/$1" "$1" ) > "$dir/mutation.diff"
  fi
  local t0 t1 rc got caught
  t0=$(date +%s)
  "$HERE/verify.sh" --quick --repo "$dir/tree" --out "$dir/evidence" > "$dir/verify.log" 2>&1; rc=$?
  t1=$(date +%s)
  "$HERE/cleanup.sh" "$dir/evidence" > /dev/null 2>&1
  got=PASS; [ $rc -eq 0 ] || got=FAIL
  caught=$(awk -F'\t' '$3=="FAIL"{printf "%s%s[%s]", sep, $1, $2; sep=", "}' "$dir/evidence/results.tsv" 2>/dev/null)
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$expect" "$got" "$((t1 - t0))" "${caught:--}" >> "$TABLE"
  local verdict=ok; [ "$got" = "$expect" ] || { verdict=UNEXPECTED; overall=1; }
  echo "== $name: expected $expect, got $got ($((t1 - t0)) s) $verdict; failed checks: ${caught:--}"
  # the tree copy is big and reproducible; keep the evidence, diff and log
  rm -rf "$dir/tree"
}

echo "breakit: repo=$REPO out=$OUT py=$PY"
run_case clean PASS
for row in "${MUTATIONS[@]}"; do
  IFS='|' read -r name file old new <<< "$row"
  run_case "$name" FAIL "$file" "$old" "$new"
done

echo
echo "| case | expected | got | s | checks that failed |"
echo "|---|---|---|---|---|"
awk -F'\t' '{printf "| %s | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5}' "$TABLE"
echo
echo "breakit: $([ $overall = 0 ] && echo 'ALL EXPECTATIONS MET' || echo 'EXPECTATION FAILED') -> $OUT"
exit $overall
