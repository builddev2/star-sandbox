---
name: verify
description: Prove star-sandbox (the pygame desktop solar-system game, python -m src.app.main) still works by driving the real App headless the way a player does -- pygame key/mouse events through App.step_once -- on both the numba and STARSANDBOX_NO_NUMBA=1 kernel paths, with screenshots, scenario event logs and JSON observations as evidence. Reach for it after any change under src/ (physics, kernels, tools, UI, saves) before calling the work done, when a reviewer asks "does the game still run", or to check a numba-path change against the numpy twin.
---

# verify: drive star-sandbox headless and prove it works

One command answers "does the game still work?":

```bash
VERIFY_PY=/path/to/venv/bin/python .claude/skills/verify/scripts/verify.sh --quick   # ~90 s, default
.claude/skills/verify/scripts/verify.sh --full          # + 120 s smokes, x11 smoke, pytest (~7 min)
.claude/skills/verify/scripts/breakit.sh                # proves verify.sh catches 4 real breakages (~8 min)
```
CI (`.github/workflows/ci.yml`), on every push to main and every pull request: `verify.sh --quick`
(both kernel paths), evidence uploaded as the `verify-evidence` artifact (7 days), plus a
`tests-no-numba` job running pytest with `STARSANDBOX_NO_NUMBA=1`. CI does not run `--full`,
the xvfb smoke or `breakit.sh`.

Exit 0 only if every row of the summary table is PASS. Read `<out>/summary.md` first; a FAIL
row carries the failing lines of its log. Feature-by-feature detail: `features/README.md`.

## Launch

- Interpreter: `$VERIFY_PY`, else `./.venv/bin/python` (made by `run.command`), else `python3`.
  Needs pygame-ce, numpy, numba (optional), pytest, hypothesis (`requirements*.txt`).
- Headless always: `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy` (verify.sh exports both).
  `python -m src.app.main` with those set runs forever with nobody to click: do not launch it
  bare. Launch the real `App` in-process and step it:
  ```python
  import sys; sys.path.insert(0, ".claude/skills/verify/scripts"); import _harness as H
  H.use_repo("."); app = H.make_app(saves_dir="/tmp/x_saves")   # pins kernel path, builds App
  H.step(app, 1)                                                 # READY: App built + first frame stepped
  H.click_control(app, "start.new")                              # leave the start menu as a player
  ```
  `make_app(deterministic=True)` (default) installs a 16 ms virtual clock for `clock.tick` and
  `pygame.time.get_ticks` and an unlimited physics budget, so runs are reproducible;
  `deterministic=False` (smoke) keeps the real clock and budget.
- Ready = `App(...)` returned (start dialog up, `app.state.dialog.kind == "start"`) and one
  `step_once()` ran. Teardown = `app.state.running = False; app.run()` (or two `app.quit`
  clicks) -- `run()` steps only while `running` is still True: once when the second quit press
  was posted with frames=0, not at all after the setter or two default clicks; then it closes
  the window, calls `pygame.quit()`, returns 0.

## Doctor

`"${VERIFY_PY:-python3}" scripts/doctor.py --repo .` -- read-only; verify.sh runs it first. Checks python, deps
(pygame must be **-ce**), SDL dummy driver, App constructs + steps, numba path
(`fastkernels.warm_up()` -> `ready`, in a child), numpy path (`STARSANDBOX_NO_NUMBA=1` ->
`disabled`), numba cache present (`src/__pycache__/_jitkernels.*.nbi`; cold = several s of
compile), xvfb-run, git clean-ish (WARN only). Last line: `kernel paths available: numba,numpy`.
FAIL if a dep, SDL or the App is broken or neither kernel path works.

## Drive

Everything is posted pygame events + `app.step_once()` (`_harness.key / click / drag /
click_control`). Real handles (ids from `src/app/ui.py` and `src/app/tools.py`):

| what | control id (click) | key |
|---|---|---|
| start menu | `start.new`, `start.load`, `start.quit` | N / L / Q (in dialog) |
| scenario / restart | `scenario.cycle` (Solar <-> Hole), `sim.reset` | F5 |
| time | `time.slower`, `time.faster`, `time.pause` | `[` `]` Space |
| tools | `tool.look/throw/edit/fly/measure` | 1 2 3 4 5 |
| bodies | `panel.bodies`, `select.body` (payload id), `list.scroll`, `body.delete`, `body.stop`, `body.follow`, `body.flyto` | B, Tab, Del, 0, F |
| throw | `throw.preset` (payload 0..5), `throw.circular`, `throw.target`, drag in space to aim | 2..6 inside Throw, Shift, X |
| edit | `edit.step` (payload (field, +-notches), e.g. `("mass", 3)`), `edit.field`, `edit.lock` (payload field), `edit.unlock_all`, `edit.collapse` | Left/Right (Up/Down pick the row), K, U, C |
| fly | `fly.launch`, `fly.when` / `fly.prograde` / `fly.radial` steppers (payload +-1), `fly.target`, `fly.hohmann`, `fly.direct`, `fly.clear`, `fly.refuel` | X, M, A, N, Up/Down + Left/Right |
| view | `view.trails`, `view.labels`, `view.sizes`, `view.explain`, `view.help`, `view.home`, `view.zoom` (payload +-1), `view.zoom_slider`, `view.grid`, `view.window`, `view.fullscreen` | T, L, R, Y, ?, H, + -, (drag), G, W, Cmd+F; wheel zooms |
| panels | `explain.close`, `explain.maths`, `inspector.expand`, `panel.bodies.close` | Esc closes help |
| measure | `measure.target`, `measure.time`, `measure.stop` | X then click, P |
| saves | `game.saves`, `slot.save` / `slot.load` / `slot.rename` (payload 1..3), `dialog.close` | S, Esc |
| quit | `app.quit` (press twice; Esc disarms) | Cmd+Q, window close |

`click_control` raises if the control is not on screen or disabled -- that is a finding, not
something to work around with a setter. Body screen position: `H.body_screen(app, index)`.

## Evidence

Default dir `$VERIFY_OUT`, else `/tmp/star-sandbox-verify/<YYYYmmdd-HHMMSS>` (`--out DIR`).
Layout: `summary.md|json`, `results.tsv`, `doctor.json`, `logs/<step>_<path>.log`,
`<path>/{smoke.json, functional.json, golden_functional.json, events.json, screens/*.png +
screens.json, saves/slot1.json}` for path in `numba`, `numpy`; `compare/{funccmp.json,
screendiff.json, screen_diffs/}`; `pids` (for cleanup).

Proof standards:
- **The user's path, not setters.** Inside a flow only events are posted. The between-flow
  reset (`functional.py home()`) and `screens.py` scenario switching use state setters and are
  setup, not proof. A new check that calls `state.something()` proves nothing about the UI.
- **Action and resulting state.** Record what was pressed and what changed (n, kinds,
  outcomes, tool name, time index) -- `functional.json` `obs` per flow.
- **Side effects.** Save writes `slot1.json` into the scratch dir (checked); load restores
  pos/vel/mass/time bit-exactly, every body attribute and the view settings; `repo-saves-untouched`
  checks the repo's real `saves/` fingerprint is unchanged. Never pass `saves_dir=None`.
- **References** are internal to the run: numba vs numpy (`funccmp` rtol 1e-9 on floats, exact
  otherwise; event outcome sequences identical; screenshots pixel-exact -- measured 0 differing
  pixels on 0aa4077, so no tolerance) and committed goldens in `scripts/golden/` (counts,
  kinds, outcome sequences; never floats).
- Never weaken an assertion or regenerate a golden to get green. Golden regeneration is only
  for an intentional behaviour change, from a clean tree, both paths agreeing (see Helpers).

## Cleanup

verify.sh records each step's pid in `<out>/pids` and on exit/interrupt runs
`scripts/cleanup.sh <out>`: it signals only those pids (re-checked by command line) and their
descendants (python, xvfb-run, Xvfb). Run it by hand after killing a run. It never deletes
evidence; delete `/tmp/star-sandbox-verify/*` yourself when done. Never `pkill python`/`Xvfb`:
the machine runs other people's processes.

## Helpers (all in `scripts/`, all take the tree as `--repo`, default git toplevel)

Run the `.py` helpers through the interpreter (`"${VERIFY_PY:-python3}" scripts/X.py`): their
`#!/usr/bin/env python` shebang fails with `env: 'python': No such file or directory` on a host
that has only `python3`, and a bare system python lacks pygame anyway.

| script | invocation | does |
|---|---|---|
| `verify.sh` | `verify.sh [--quick\|--full] [--numba\|--no-numba\|--both] [--out D] [--repo R] [--perf]` | the entry point above; env `SMOKE_SECONDS`, `STEP_TIMEOUT` (600) |
| `breakit.sh` | `breakit.sh [--only a,b] [--out D]` | copies repo to OUT/<case>/tree, applies each mutation in its table, expects verify FAIL (clean copy: PASS); prints which checks caught it |
| `doctor.py` | `doctor.py --repo R [--out F]` | preflight above |
| `smoke.py` | `[STARSANDBOX_NO_NUMBA=1] smoke.py --repo R --out F --saves D [--driver dummy\|xvfb] [--seconds 20]` | real clock; every scenario x speeds 1 hr/s..10 yr/s, tool hotkeys 1-4 (not Measure), a throw per scenario; finite + `invariants.check_world`; quits via `pygame.QUIT` + `App.run()` |
| `functional.py` | `[STARSANDBOX_NO_NUMBA=1] functional.py --repo R --out F --saves D` | 19 flows with in-script asserts (list in `features/README.md`) |
| `golden.py` | `golden.py check F.json` / `golden.py write F.json` | discrete facts of functional.json vs `golden/functional.json` |
| `events.py` | `[STARSANDBOX_NO_NUMBA=1] events.py --repo R --out F [--golden golden/events.json] [--write-golden F]` | black_hole 40 d, solar_system 365 d, two_body 3650 d, no UI |
| `screens.py` | `screens.py --repo R --outdir D [--frames 0,30,120,300]` | PNG per scenario per frame mark; fails on a blank frame |
| `funccmp.py` / `eventscmp.py` / `screendiff.py` | `funccmp.py A B --rtol 1e-9`, `eventscmp.py A B`, `screendiff.py DA DB --diffdir D` | numba-vs-numpy comparisons |
| `pytest.sh` | `pytest.sh REPO PY` | `pytest -q tests` serial (= `python selftest.py`), ~1:30 |
| `perf.py` | `perf.py --repo R --out F --runs 1 --quick --ns 15` | tiny timing sample; only via `--perf` |
| `cleanup.sh` | `cleanup.sh OUT` | see Cleanup |
| `summary.py` | `summary.py OUT` | results.tsv -> summary.md/json, exit code |

Regenerating goldens after an intentional change (never to silence a failure):
`functional.py ... --out f.json && golden.py write f.json`, `events.py ... --write-golden
golden/events.json`, then `verify.sh --quick` must pass on both paths; commit with the reason.

## Gotchas

- Wall-time spikes on this host: 4 of ~100 steps in development took 150-435 s of wall time for
  20-90 s of work (pytest: 240 s step, pytest's own clock 89.8 s) (e.g. numpy smoke: `[harness] ... exit (+205.7 s)` but smoke.json `wall_s`
  32.3, one segment frozen ~10 s). PSI and cgroup `cpu.stat` showed no pressure or
  throttling, so treat it as a host freeze, not a product hang: compare the log's
  `[harness] exit (+N s)` with the driver's own `wall_s` before blaming the code. A quick run
  is ~95 s without a spike; `STEP_TIMEOUT` (600 s) turns a real hang into a FAIL.
- The app loads numba on a background thread whenever it likes; the scripts instead call
  `fastkernels.warm_up()` before building the App and re-check `fastkernels.state` at the
  end (a kernel that raises falls back to numpy silently -- that is a FAIL here).
- First numba run on a fresh checkout compiles (several s); breakit copies `src/__pycache__`
  with mtimes so only a mutated `_jitkernels.py` recompiles.
- numpy path is ~5x slower in functional (~23 s vs ~5 s); quick budget is dominated by the two
  20 s smokes.
- `smoke` is wall-clock driven: frame counts differ run to run; never compare them.
- Everything runs under SDL's dummy driver (xvfb in `--full`): a Mac's real display (Retina
  scale, `view.grid`, which dummy draws disabled), real-window launch timing and first-frame
  latency are not verified here. Say so rather than claiming them.
- Absolute asserts alone miss numba-only drift: breakit's `numba-gravity-skew` (accelerations
  x(1+1e-6) in the compiled kernel) passed every functional flow and pixel-identical screens;
  only `golden-*` and `cmp-functional` / `cmp-events` caught it. Keep running `--both`.
