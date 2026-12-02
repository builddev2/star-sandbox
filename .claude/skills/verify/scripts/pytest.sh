#!/usr/bin/env bash
# pytest.sh REPO PY -- the repo's whole test suite, serial (what `python selftest.py` runs),
# without writing .pytest_cache.  ~1:30 on an idle machine; give the caller a 300 s budget.
set -u
REPO=${1:?usage: pytest.sh REPO PY}; PY=${2:-python3}
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
cd "$REPO" && exec "$PY" -m pytest -q tests -p no:cacheprovider --durations=5
