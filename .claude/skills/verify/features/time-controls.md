# Time controls (speed, pause, restart)

## Sub-features

- Speed ladder `TIME_SCALES` / `TIME_LABELS` in `src/app/state.py`: 10 steps from "1 hr/s" to
  "10 yr/s", default index `DEFAULT_TIME_INDEX = 5` ("1 month/s"); `AppState.nudge_time`
  clamps at both ends.
- Slower / faster: `time.slower` / `[`, `time.faster` / `]` (`_build_transport`,
  `src/app/ui.py`); readout `time.readout`.
- Pause / play: Space or `time.pause` (label "Pause" / "Play") -> `AppState.toggle_pause`;
  `Simulation.advance` does nothing while `sim.paused` (`src/sim.py`).
- Restart: `sim.reset` / F5 -> `AppState.reset` -> `Simulation.reset(scenario)`; drops
  selection, follow, explain report, orbit timer.
- Frame advance: `App.step_once` advances `days_per_second * frame_dt` under a wall-clock
  budget (`DEFAULT_BUDGET_S`, `src/sim.py`) that degrades to slow motion.

## How to get to it (user POV)

Bottom transport bar: scenario label, Restart (F5), `<<`, the speed readout, `>>`, Pause.
Keys `[` and `]` step the speed, Space pauses, F5 restarts the chosen scenario.

## Driving it with the verify harness

- `time_speed`: `] ] [`, `time.faster`, `time.slower` x2, then 15x `]` and 15x `[`; asserts the
  index sequence `[5, 6, 7, 6, 7, 6, 5, 9, 0]` (golden too); records days advanced in 10
  frames at the slowest speed.
- `pause_unpause`: Space -> paused, 20 frames, sim time unchanged (exact); `time.pause`
  (Play) -> time advances.
- `restart_f5`: throw a body, run 30 frames, F5 -> original body set and exactly one frame of
  physics (`days_per_second * 0.016`).
- smoke.py sets speeds 1 hr/s, 1 month/s, 1 yr/s, 10 yr/s with `[`/`]` per scenario under the
  real clock and budget, checking finiteness each frame and `invariants.check_world` every 10.

## Gotchas

- The harness's deterministic mode replaces `Simulation.advance` with an unlimited budget
  (`_harness.make_deterministic_budget`); it assumes the signature
  `advance(self, days, budget_s=...)`. If that changes, every deterministic flow breaks.
- Only smoke.py runs the real budget, so slow-motion degradation is exercised only there,
  and its frame counts vary run to run.
- A save made while running loads running (`AppState._session` stores the pause the saves
  dialog found); see save-load.md.
