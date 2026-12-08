# Collisions and destruction

## Sub-features

- Detection: swept, per substep, `find_collisions` in `src/collisions.py` (compiled twin
  `swept_hits` / `run_substeps` in `src/_jitkernels.py`, switched by `src/fastkernels.py`);
  uses `World.contact_radius` (refreshed each frame in `App.step_once` from what is drawn).
- Outcomes (`classify`): `accrete` (merge into the larger body, maybe ejecta), `graze`
  (both bodies deflected, a sliver of mass scraped from the smaller onto the larger; no new
  bodies), `disrupt` (`shatter` -> debris); a black hole always accretes and the event is
  reported as `swallow` (`CollisionResolver._build_event`).
- Destruction without contact: tides from attractors and heat from stars
  (`src/destruction.py` `apply`, outcomes `tidal` and `vaporise`); compiled `worst_tide`.
- Every event is an `ImpactEvent` drained into `state.effects` (`src/render/effects.py`).
- Kinds follow mass on every path (`src/kinds.py` `assign`); a fragment of stellar mass is a
  star; `invariants.check_world` must hold after every event.

## How to get to it (user POV)

Throw (2), pick a preset, drag: a slow lob into a big body merges; a fast head-on throw
shatters into debris. Or switch the scenario to "Hole" and Restart: the hole eats "Doomed".

## Driving it with the verify harness

- `merge_slow`: Gas giant placed at rest (click), Asteroid dragged slowly at it -> exactly
  `["accrete"]`, n-1, mass conserved to 1e-12. Golden pins `frames_to_impact` (183).
- `disrupt_fast`: Rocky planet at rest on the Sun's axis, another dragged 300 px straight at
  it -> `disrupt` first, debris > 0 (golden pins the exact 15 outcomes: `disrupt`, `accrete`,
  then `graze` x13; `frames_to_impact` 73; n 17 -> 21).
- `black_hole_scenario`: Hole + Restart, 300 frames -> `swallow`, n drops.
- events.py (no UI): black_hole 40 d -> n 111, 49 events, outcome sequence of
  accrete/graze/tidal (pinned in `scripts/golden/events.json`); solar_system 365 d and
  two_body 3650 d -> 0 events. `cmp-events` requires numba and numpy to produce the identical
  sequence at identical times.
- Every functional flow ends with `invariants.check_world` and a finiteness check (the
  `flow` decorator in functional.py); events.py checks only finiteness and the kernel path.

## Gotchas

- events.py's black_hole run produces no `swallow` because it drives `Simulation` without
  the App: `World.contact_radius` stays the true radius (horizon ~2e-7 AU), so Doomed (period
  ~19 d, first periapsis ~day 10) crosses its tidal radius and is shredded (`tidal`). In the
  App, `App.step_once` refreshes contact radii from the drawn size (`scale.contact_radii_au`,
  ~0.22 AU for the hole), so Doomed is swallowed at frame 19 (~9 d). Hence `swallow` is
  asserted by the functional flow, not events.py.
- Outcome choice is sensitive to the last float bit near thresholds; numba and numpy agree on
  0aa4077 (max relative position difference ~2e-9 after 40 d of black_hole), which is why
  their event sequences are compared exactly but positions with a tolerance.
- breakit's `collision-no-accrete` (final `return ACCRETE` -> `GRAZE` in `classify`) and
  `numba-gravity-skew` show which checks see collision changes; keep both caught.
